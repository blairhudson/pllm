import asyncio
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_kv_probe import _run_arm, attention_oracle
from pllm.metrics.shared_layer_probe import _fixture, _oracle, measure_shared_steps
from pllm.runtime.shared_attention import SharedKVAttentionPlan
from pllm.runtime.shared_layer import NetworkSharedLayer
from pllm.runtime.shared_mpc import PublicQuantizedMatrix, reconstruct


def test_reduced_round_q10_schedule_keeps_pure_fss_shift_widths():
    baseline, _ = _fixture(True)
    plan = replace(baseline.attention, scale=1 << 10, probability_scale=1 << 10, reduced_rounds=True)
    operations = plan.operations("layer", batch=1, query_tokens=2, key_tokens=2)
    shifts = {op.operation_id.rsplit(".", 1)[-1]: op.shift for op in operations if op.shift}
    assert shifts["square_truncate"] == shifts["half_truncate"] == max(shifts.values()) == 10
    assert not any(op.operation_id.endswith("inverse_refine_0.product") for op in operations)


@pytest.mark.asyncio
async def test_reduced_round_layer_matches_oracle_with_mixed_causal_counts():
    baseline, hidden = _fixture(True)
    reduced = replace(baseline, attention=replace(baseline.attention, reduced_rounds=True))
    expected, keys, values = _oracle(baseline, hidden)
    positions = ((0, 1), (1, 3), (3, 4))

    async def measure(plan):
        runners = []
        prior_cache = []

        def prepare(dealer, index):
            start, stop = positions[index]
            return dealer.split(hidden[:, start:stop], f"input.{stop}", scale=plan.attention.scale)

        async def execute(parties, index, shares):
            start, _ = positions[index]
            if index == 0:
                runners.extend(NetworkSharedLayer(party, plan, prefix="layer") for party in parties)
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(runner.run(share, position=start))
                    for runner, share in zip(runners, shares, strict=True)
                ]
            return [task.result() for task in tasks]

        def verify(index, results):
            start, stop = positions[index]
            clear = reconstruct(*results).view(np.int64)
            np.testing.assert_array_equal(clear, expected[:, start:stop])
            cache = [runner.attention.cache_tensors() for runner in runners]
            for pair, reference in zip(zip(*cache, strict=True), (keys, values), strict=True):
                np.testing.assert_array_equal(reconstruct(*pair).view(np.int64), reference[:, :, :stop])
            for old_pair, new_pair in zip(prior_cache, cache):
                for old, new in zip(old_pair, new_pair, strict=True):
                    np.testing.assert_array_equal(old.values, new.values[:, :, :start])
            assert [runner.attention.projected_rows for runner in runners] == [stop, stop]
            prior_cache[:] = cache
            return {}

        schedules = [plan.schedule("layer", start, stop) for start, stop in positions]
        graph = json.dumps([asdict(plan), positions], sort_keys=True, default=np.ndarray.tolist)
        report = await measure_shared_steps(
            LinkConditions(latency_ms=0.5), graph, schedules, "hybrid", prepare, execute, verify,
        )
        return report["steps"]

    old, new = await measure(baseline), await measure(reduced)
    # Counts [1] elide both initial floors; [2, 3] elides neither; [4] elides the first.
    for before, after, rounds, masks, triples in zip(
        old, new, (16, 4, 6), (6, 12, 10), (4, 8, 4), strict=True,
    ):
        assert before["dependent_duplex_rounds"] - after["dependent_duplex_rounds"] == rounds
        old_material = before["material_per_party"]
        new_material = after["material_per_party"]
        assert old_material["masks"] - new_material["masks"] == masks
        assert old_material["core_triples"] - new_material["core_triples"] == triples
        assert new_material["body_bytes"] < old_material["body_bytes"]


@pytest.mark.asyncio
async def test_reduced_round_kv_keeps_nonzero_square_terms_and_signed_values():
    # Q7, width one: products of ±88 give signed scores 60/-61, each with a
    # nonzero half-square. Opposed value signs make the square affect outputs.
    projection = PublicQuantizedMatrix(np.eye(3, dtype=np.int8), np.ones(3, dtype=np.int64), 1)
    baseline = SharedKVAttentionPlan(projection, 1, 1, 1, 128, 1 << 16, key_tile_size=2)
    reduced = replace(baseline, reduced_rounds=True)
    hidden = np.array([[[88, 88, 88], [88, -88, -88],
                        [-88, 88, 88], [-88, -88, -88]]], dtype=np.int64)
    clear = attention_oracle(baseline, hidden)
    assert clear[0][0, 0, 1, 0] == 37
    assert clear[0][0, 0, 2, 0] < 0
    old = await _run_arm(baseline, hidden, clear, prefill=2, resident=True)
    new = await _run_arm(reduced, hidden, clear, prefill=2, resident=True)
    for before, after, saved in zip(old["steps"], new["steps"], (15, 8, 15), strict=True):
        assert before["output_digest"] == after["output_digest"]
        assert before["dependent_duplex_rounds"] - after["dependent_duplex_rounds"] == saved
        assert after["opened_words_per_party"] < before["opened_words_per_party"]
        assert after["fresh_material"]["attention_bytes"] < before["fresh_material"]["attention_bytes"]
