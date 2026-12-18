import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from pllm.metrics.shared_fusion_probe import _prepare
from pllm.metrics.shared_width_probe import width_admission_sweep
from pllm.runtime.shared_mpc import reconstruct
from pllm.runtime.shared_norm_projection import ExactNormTail


@pytest.mark.parametrize(("bound", "words", "gamma", "factor", "geometry"), [
    (65, range(-65, 66), (8, -16, 4, -4, 2, -2, -6, 6, 0), 2,
     ((4, 3), (2, 2), (2, 4), (2, 5))),
    ((1 << 62) - 1, (-(1 << 62) + 1, -1, 0, 1, (1 << 62) - 1), (1, -1), 1,
     ((1, 3), (1, 3), (1, 6))),
])
def test_norm_tail_signed_floors_match_on_shared_boundary_words(bound, words, gamma, factor, geometry):
    async def check():
        raw = np.broadcast_to(np.array(list(words), dtype=np.int64)[None, :, None], (1, len(words), len(gamma)))
        tail = ExactNormTail(raw.shape, 8, bound, gamma, "norm", weight_factor=factor)
        floors = tail.schedule()
        assert tuple((shape[-1], bits) for _, shape, bits in floors) == geometry
        plan = SimpleNamespace(shape=raw.shape, digest="1" * 64, schedule=lambda: (floors, {"product": raw.shape}))
        dealer, parties, _, rounds = _prepare(plan, "fss")
        try:
            left = dealer.split(raw, "left", scale=8)
            right = dealer.split(np.ones_like(raw), "right", scale=8)

            async def execute(party, x, y):
                return await tail.run(party, await party.multiply(x, y, "product"))

            outputs = await asyncio.gather(*(execute(p, x, y) for p, x, y in zip(parties, left, right, strict=True)))
            expected = np.array([[[((int(x) // 8) * g) // 8 for g in gamma] for x in words]], dtype=np.int64)
            np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
            assert all(out.scale == 8 for out in outputs)
            assert all(p.preprocessing.remaining == 0 and p.peer.stats.sent_frames == rounds for p in parties)
        finally:
            for p in parties:
                p.preprocessing.cancel()
                await p.peer.close()

    asyncio.run(check())


def test_norm_tail_zero_and_integral_weights_need_no_gamma_floors():
    assert ExactNormTail((3, 2), 8, 31, (0, 0), "norm").schedule() == ()
    assert ExactNormTail((3, 3), 8, 31, (16, 0, -8), "norm").schedule() == (
        ("norm.normalize_truncate", (3, 2), 3),
    )


def test_width_sweep_keeps_budgets_fixed_and_reports_largest_shorter_pair():
    cases = {(case["width"], case["decisions"]): case["arms"] for case in width_admission_sweep()}
    assert cases.keys() == {(width, decisions) for width in (4, 8, 16, 32) for decisions in (16, 32)}
    for arms in cases.values():
        for row in arms.values():
            quote = row["at_target"]
            assert quote["limits"] == dict(floor_elements=16_384, key_bytes=2 << 20, body_bytes=8 << 20)
            assert sum(quote["floor_elements_by_operation"].values()) == quote["baseline_demand"]["floor_elements"]
            if quote["status"] == "refused":
                assert row["at_largest"]["status"] == "quoted"
                assert row["next_larger"]["status"] == "refused"
    assert [cases[32, 16][name]["at_target"]["baseline_demand"]["floor_elements"] for name in
            ("baseline", "fused_norm_tail")] == [29_296, 27_760]
    for name, row in cases[32, 16].items():
        assert row["at_target"]["first_binding"] == "floor_elements", name
        assert row["largest_admitted_decisions"] == 8
    assert all(row["largest_admitted_decisions"] == 16 for row in cases[16, 16].values())
