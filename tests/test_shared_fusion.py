import asyncio
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_fusion_probe import _measure, _prepare, run_shared_fusion_probe
from pllm.runtime.shared_fusion import ExactProductRescale
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_session import SessionStatus


@pytest.mark.parametrize(("rewrite", "coefficients", "shifts"), [
    ("fuse", (8, 4, 2, 1, 0), [6]),
    ("fuse", (8, 8, 0, 8, 0), [3]),
    ("fuse", (0, 0, 0, 0, 0), [3]),
    ("cancel", (8, -4, 12, 0, 4), [3, 1]),
    ("cancel", (8, -8, 16, 0, 24), [3]),
])
def test_rewrite_matches_nested_signed_floor_at_both_sides_of_each_boundary(
    rewrite, coefficients, shifts,
):
    words = range(-65, 66)
    left = np.array([[x] * 5 for x in words], dtype=np.int64)
    right = np.ones_like(left)
    expected = np.array([[(x // 8) * c // 8 for c in coefficients] for x in words])
    plan = ExactProductRescale(left.shape, 8, 65, 1, coefficients, rewrite)
    arm = asyncio.run(_measure(plan, "beaver", left, right, expected))
    assert arm["shift_widths"] == shifts
    assert arm["material_per_party"]["core_triples"] == left.size


def test_wide_fusion_preserves_floor_with_tree_carries():
    scale = 256
    left = np.array([[-65_537, -65_535, -1, 0, 65_537]], dtype=np.int64)
    right = np.array([[1]], dtype=np.int64)
    coeff = (1, 1, 2, 256, 4)
    plan = ExactProductRescale(left.shape, scale, 65_537, 1, coeff, "fuse", broadcast_right=True)
    expected = np.array([[x // scale * c // scale for x, c in zip(left[0].tolist(), coeff, strict=True)]])
    arm = asyncio.run(_measure(plan, "hybrid_tree", left, right, expected))
    assert arm["shift_widths"] == [16]
    assert arm["material_per_party"]["carry_triples"] > 0


@pytest.mark.parametrize(("coefficients", "x"), [((-4,), 1), ((6,), 11), ((16,), 7)])
def test_rejects_general_coefficients_where_moving_floor_changes_result(coefficients, x):
    (c,) = coefficients
    assert ((x // 8) * c) // 8 != x * c // 64
    with pytest.raises(SharedMPCError, match="positive dyadic"):
        ExactProductRescale((1,), 8, 16, 16, coefficients, "fuse")


def test_rejects_no_gain_cancellation_and_both_original_and_rewritten_bound_violations():
    with pytest.raises(SharedMPCError, match="no common dyadic factor"):
        ExactProductRescale((1,), 8, 1, 1, (1,), "cancel")
    with pytest.raises(SharedMPCError, match="original.*signed gap"):
        ExactProductRescale((1,), 8, 1 << 61, 2, (8,), "cancel")
    with pytest.raises(SharedMPCError, match="original.*signed gap"):
        ExactProductRescale((1,), 8, 16, 1, (1 << 61,), "cancel")
    with pytest.raises(SharedMPCError, match="rewritten.*signed gap"):
        ExactProductRescale((2,), 8, 1 << 59, 2, (8, 1), "fuse")
    with pytest.raises(SharedMPCError, match="shift capacity"):
        ExactProductRescale((1,), 1 << 32, 1, 1, (1,), "fuse")


@pytest.mark.parametrize(("refusal", "error"), [
    ("shape", "input or exact admission"),
    ("other-plan", "floors differ from exact admission"),
    ("kernel", "floor kernel differs from exact admission"),
    ("probabilistic", "input or exact admission"),
    ("peer-limit", "opening exceeds peer limit"),
    ("replay", "matching exact truncation mask is unavailable"),
])
def test_refusal_aborts_without_new_online_frames(refusal, error):
    async def check():
        plan = ExactProductRescale((1, 2), 8, 3, 5, (4, 8), "fuse", broadcast_right=True)
        dealer, parties, _, _ = _prepare(plan, "beaver")
        left = dealer.split([[-1, 2]], "left", scale=8)
        right = dealer.split([[3, 3]] if refusal == "shape" else [[3]], "right", scale=8)
        party = parties[0]
        try:
            if refusal == "replay":
                await asyncio.gather(*(plan.run(p, left[i], right[i]) for i, p in enumerate(parties)))
            elif refusal == "other-plan":
                plan = replace(plan, prefix="unadmitted")
            elif refusal == "kernel":
                party.truncation_method = "fss"
            elif refusal == "probabilistic":
                party.truncation_method = "probabilistic"
            elif refusal == "peer-limit":
                party.peer.max_payload_bytes = 1
            sent = party.peer.stats.sent_frames
            with pytest.raises(SharedMPCError, match=error):
                await plan.run(party, left[0], right[0])
            assert party.preprocessing.remaining == 0
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.peer.stats.sent_frames == sent
        finally:
            for p in parties:
                p.preprocessing.cancel()
                await p.peer.close()

    asyncio.run(check())


@pytest.mark.parametrize("failure", [OSError, asyncio.CancelledError])
def test_post_beaver_failure_burns_used_material_and_retires_unused_carries(monkeypatch, failure):
    async def check():
        plan = ExactProductRescale((1, 2), 8, 3, 5, (4, 8), "fuse", broadcast_right=True)
        dealer, parties, _, _ = _prepare(plan, "beaver")
        left = dealer.split([[-1, 2]], "left", scale=8)
        right = dealer.split([[3]], "right", scale=8)
        first, second = parties
        exchanges = []

        def inject(party):
            exchange = party.peer.exchange

            async def fail_after_multiply(kind, operation_id, payload):
                exchanges.append((party.runtime.party, kind))
                if kind == "truncate.exact.open":
                    raise failure("injected floor failure")
                return await exchange(kind, operation_id, payload)

            monkeypatch.setattr(party.peer, "exchange", fail_after_multiply)

        for p in parties:
            inject(p)
        try:
            results = await asyncio.gather(
                plan.run(first, left[0], right[0]),
                plan.run(second, left[1], right[1]), return_exceptions=True,
            )
            assert all(isinstance(result, failure) for result in results)
            assert sorted(exchanges) == [
                (0, "multiply.open"), (0, "truncate.exact.open"),
                (1, "multiply.open"), (1, "truncate.exact.open"),
            ]
            for p in parties:
                assert p.preprocessing.remaining == 0
                assert p.peer.state.status is SessionStatus.ABORTED
                assert p.peer.stats.sent_frames == 1
                assert p.runtime.stats.multiplication_rounds == 1
                assert p.runtime.stats.opened_elements == 4  # masked Beaver operands only
                rt = p.runtime
                (floor_id, _, _), = plan.schedule()[0]
                with pytest.raises(SharedMPCError, match="already consumed"):
                    rt._burn_ledger.burn(rt.session_id, rt.party, "multiplication", plan.product_id)
                with pytest.raises(SharedMPCError, match="already consumed"):
                    rt._burn_ledger.burn(rt.session_id, rt.party, "truncation", floor_id)
        finally:
            for p in parties:
                await p.peer.close()

    asyncio.run(check())


def test_local_report_distinguishes_round_win_from_preparation_only_win():
    dyadic, mixed = asyncio.run(run_shared_fusion_probe())["cases"]
    assert [r["dependent_duplex_rounds"] for r in dyadic["arms"]] == [17, 11, 5, 3]
    assert [r["dependent_duplex_rounds"] for r in mixed["arms"]] == [17, 13, 5, 5]
    assert (mixed["arms"][2]["online_peer_frame_bytes_by_party"]
            == mixed["arms"][3]["online_peer_frame_bytes_by_party"])
    assert mixed["arms"][2]["material_per_party"]["body_bytes"] > mixed["arms"][3]["material_per_party"]["body_bytes"]
