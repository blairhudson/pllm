import asyncio
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest

from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct, ring_opening_payload_bytes
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_score_lookup import ScoreLookup
from test_shared_reciprocal import _local


def _legacy_contribution(raw, scale, coefficient, *, visible=True):
    dot = raw // scale
    score = dot * coefficient // scale if visible else 0
    square = score**2 // scale
    half = square * (scale // 2) // scale
    return scale * visible + score + half


@pytest.mark.parametrize("method", ["raw", "after_first_floor"])
@pytest.mark.parametrize(("scale", "coefficient", "bound"), [
    (2, 1, 1), (16, 11, 120), (32, 18, 443), (256, 181, 882), (256, 181, 1250),
])
def test_exhaustive_integer_oracle(scale, coefficient, bound, method):
    lookup = ScoreLookup((1, 1, 1, 1), scale, coefficient, bound, method)
    changes, previous = [], None
    for raw in range(-bound, bound + 1):
        expected = _legacy_contribution(raw, scale, coefficient)
        if previous is not None and expected != previous:
            changes.append(raw if method == "raw" else raw // scale)
        previous = expected
        word = raw if method == "raw" else raw // scale
        gaps = [word - threshold for threshold in lookup.thresholds]
        assert all(abs(gap) <= lookup.comparison_bound for gap in gaps)
        floors = [gap // (1 << lookup.comparison_bits) for gap in gaps]
        assert all(floor in (-1, 0) for floor in floors)
        actual = lookup.last + sum(d * f for d, f in zip(lookup.differences, floors, strict=True))
        assert actual == expected
    assert lookup.thresholds == tuple(changes)


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "scale", "coefficient", "bound", "backend", "rounds"), [
    ("raw", 16, 11, 120, "beaver", 8),
    ("raw", 16, 11, 120, "fss", 2),
    ("raw", 256, 181, 882, "hybrid_tree", 4),
    ("raw", 256, 181, 1250, "hybrid_tree", 5),
    ("after_first_floor", 256, 181, 882, "fss", 4),
    ("after_first_floor", 256, 181, 1250, "hybrid_tree", 4),
])
async def test_peers_keep_causal_and_signed_floor_semantics(mode, scale, coefficient, bound, backend, rounds):
    shape = (3, 2, 2, 3)
    lookup = ScoreLookup(shape, scale, coefficient, bound, mode)
    thresholds = [t if mode == "raw" else t * scale for t in lookup.thresholds]
    boundary_words = sorted({
        -bound, bound, 0,
        *(t + offset for t in thresholds for offset in (-1, 0, 1) if -bound <= t + offset <= bound),
    })
    visible = np.broadcast_to([[True, True, False], [True, True, True]], shape)
    assert len(boundary_words) <= int(visible.sum())
    raw = np.full(shape, -bound, dtype=np.int64)
    raw[visible] = np.resize(boundary_words, int(visible.sum()))
    expected = np.fromiter(
        (_legacy_contribution(int(x), scale, coefficient, visible=bool(m))
         for x, m in zip(raw.flat, visible.flat, strict=True)),
        dtype=np.int64,
    ).reshape(shape)
    schedule = lookup.exact_truncation_schedule(prefix="attention")
    assert schedule[-1][1] == (3, 2, 5, len(thresholds))
    async with _local([(schedule, {})], backend) as (dealer, parties, scheduled_rounds, material, _):
        shares = dealer.split(raw, "raw", scale=scale)
        outputs = await asyncio.gather(*(
            lookup.evaluate(party, share, prefix="attention")
            for party, share in zip(parties, shares, strict=True)
        ))
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        slots, carries = exact_probe_schedule(schedule, backend)
        opened = sum(prod(slot.shape) for slot in slots) + 2 * sum(map(prod, carries.values()))
        assert material > 0
        assert scheduled_rounds == rounds
        for output, party in zip(outputs, parties, strict=True):
            assert output.scale == scale and output.shape == shape
            assert not np.any(output.values[~visible])
            assert party.runtime.stats.opened_elements == opened
            assert party.peer.stats.sent_frames == party.peer.stats.received_frames == rounds
            assert party.preprocessing.remaining == 0


@pytest.mark.parametrize(("bound", "shift", "changes", "raw_rounds", "raw_bytes", "staged_bytes"), [
    (882, 11, 5, 4, 11_280, 5_528),
    (1250, 12, 6, 5, 15_072, 7_152),
])
def test_tight_feedback_score_stage_cost(bound, shift, changes, raw_rounds, raw_bytes, staged_bytes):
    # Two lookahead branches, two heads, one query over two cached/current keys.
    shape = (2, 2, 1, 2)
    legacy = (
        ("attention.score_truncate", shape, 8),
        ("attention.scale_truncate", shape, 8),
        ("attention.half_truncate", shape, 9),
    )
    direct = ScoreLookup(shape, 256, 181, bound, "raw").exact_truncation_schedule(prefix="attention")
    staged = ScoreLookup(shape, 256, 181, bound, "after_first_floor").exact_truncation_schedule(
        prefix="attention",
    )
    assert direct == (("attention.score_lookup", (2, 2, 2, changes), shift),)
    assert staged == (
        ("attention.score_truncate", (2, 2, 2), 8),
        ("attention.score_lookup", (2, 2, 2, changes), shift - 8),
    )

    def cost(schedule, backend, *, square=False):
        slots, carries = exact_probe_schedule(schedule, backend)
        admission = ReferenceDealer("cost", opened_element_budget=16_384).admit_exact_session(
            "0" * 64, slots,
        )
        square_elements = prod(shape) if square else 0
        rounds = len(carries) + sum(1 if slot.method == "beaver" else 2 for slot in slots) + square
        return rounds, admission.per_party_material_body_bytes + 24 * square_elements

    assert cost(legacy, "hybrid_tree", square=True) == (7, 4_792)
    assert cost(direct, "hybrid_tree") == (raw_rounds, raw_bytes)
    assert cost(staged, "hybrid_tree") == cost(staged, "fss") == (4, staged_bytes)
    assert cost(legacy, "beaver", square=True)[0] == 26
    assert cost(direct, "beaver")[0] == cost(staged, "beaver")[0] == shift


@pytest.mark.parametrize(("overrides", "error"), [
    ({"shape": (1, 1, 3, 2)}, "causal geometry"),
    ({"shape": (16_385, 1, 1, 1)}, "shape is too large"),
    ({"shape": (4_000, 1, 1, 1)}, "shape is too large"),  # Comparison tensor only.
    ({"raw_bound": 1 << 62}, "strict signed gap"),
    ({"raw_bound": 1 << 30}, "public grid limit"),
    ({"raw_bound": 50_000}, "polynomial approximation range"),
    ({"scale": 41}, "power of two"),
    ({"coefficient": True}, "coefficient"),
    ({"method": "approximate"}, "method"),
])
def test_rejects_unsupported_public_contracts(overrides, error):
    fields = dict(shape=(1, 1, 1, 1), scale=256, coefficient=181, raw_bound=882)
    with pytest.raises(SharedMPCError, match=error):
        ScoreLookup(**(fields | overrides))


def test_rejects_probabilistic_and_wide_pure_fss():
    lookup = ScoreLookup((1, 1, 1, 1), 256, 181, 1250)
    with pytest.raises(SharedMPCError, match="requires exact truncation"):
        lookup.check_peer(SimpleNamespace(truncation_method="probabilistic"), prefix="attention")
    with pytest.raises(SharedMPCError, match="pure FSS comparison width"):
        lookup.check_peer(SimpleNamespace(truncation_method="fss"), prefix="attention")


@pytest.mark.asyncio
async def test_refuses_bad_inputs_and_carry_payload_before_opening():
    shape = (1, 2, 1, 2)
    lookup = ScoreLookup(shape, 256, 181, 1250)
    schedule = lookup.exact_truncation_schedule(prefix="attention")
    _, open_shape, _ = schedule[0]
    async with _local([(schedule, {})], "hybrid_tree") as (dealer, parties, _, _, sockets):
        first, second = parties
        words = np.zeros(shape, dtype=np.int64)
        wrong_scale, _ = dealer.split(words, "wrong_scale", scale=128)
        shares = dealer.split(words, "raw", scale=256)
        with pytest.raises(SharedMPCError, match="input differs"):
            await lookup.evaluate(first, wrong_scale, prefix="attention")
        with pytest.raises(SharedMPCError, match="input differs"):
            await lookup.evaluate(second, shares[0], prefix="attention")
        with pytest.raises(SharedMPCError, match="differs from exact session admission"):
            await lookup.evaluate(first, shares[0], prefix="wrong_prefix")
        first.peer.max_payload_bytes = ring_opening_payload_bytes(
            dealer.session_id, schedule[0][0], 0, open_shape, multiply=False,
        )
        remaining = first.preprocessing.remaining
        with pytest.raises(SharedMPCError, match="peer opening limit"):
            await lookup.evaluate(first, shares[0], prefix="attention")
        assert first.preprocessing.remaining == remaining
        assert sockets[0].uploaded_bytes == 0
