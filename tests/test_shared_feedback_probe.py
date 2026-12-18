from dataclasses import replace

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_feedback_probe import _feedback_arm, _feedback_fixture, _oracle, run_shared_feedback_probe
from pllm.runtime.shared_layer import NetworkSharedLayer
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_party import SharedComputeParty
from pllm.runtime.shared_session import SessionStatus


@pytest.mark.asyncio
@pytest.mark.parametrize(("row", "expected"), [
    ([80, 24, 0, -23], [1, 0]),
    ([52, 37, 52, -45], [0, 1]),
])
async def test_branch_commit_matches_serial_tokens_and_both_layers_including_tie(row, expected):
    plan, _ = _feedback_fixture()
    prompt = np.array([[row]], dtype=np.int64)
    if expected[0] == 0:
        hidden = prompt
        for layer in plan.layers:
            hidden = _oracle(layer, hidden, check_decode=False)[0]
        assert hidden[0, 0, plan.logits[0]] == hidden[0, 0, plan.logits[1]]
    link = LinkConditions(latency_ms=0.5)
    serial, tree = [
        (await _feedback_arm(link, plan, prompt, parallel, "beaver"))["steps"][0]
        for parallel in (False, True)
    ]
    assert serial["tokens"] == tree["tokens"] == expected
    assert serial["kv_words"] == tree["kv_words"] == 16
    assert serial["kv_sha256"] == tree["kv_sha256"]
    assert tree["dependent_duplex_rounds"] < serial["dependent_duplex_rounds"]
    assert tree["material_per_party"]["body_bytes"] > serial["material_per_party"]["body_bytes"]


@pytest.mark.asyncio
async def test_reduced_round_feedback_matches_serial_replay_and_both_caches():
    report = await run_shared_feedback_probe(rtt_ms=1, compare_rounds=True)
    steps = [arm["steps"][0] for arm in report["arms"]]
    assert all(s["tokens"] == [0, 1] and s["kv_words"] == 16 for s in steps)
    assert len({s["kv_sha256"] for s in steps}) == 1
    assert [s["dependent_duplex_rounds"] for s in steps] == [554, 278, 348, 181]
    for before, after in zip(steps[:2], steps[2:], strict=True):
        assert after["rows_per_layer"] == before["rows_per_layer"]
        assert after["material_per_party"]["body_bytes"] > before["material_per_party"]["body_bytes"]
        assert sum(after["directed_tcp_bytes"]) < sum(before["directed_tcp_bytes"])


@pytest.mark.asyncio
async def test_lookup_and_compact_packets_preserve_selected_state_and_charge_ready_storage():
    report = await run_shared_feedback_probe(rtt_ms=1, compare_lookup=True)
    steps = [arm["steps"][0] for arm in report["arms"]]
    assert all(s["tokens"] == [0, 1] and s["kv_words"] == 16 for s in steps)
    assert len({s["kv_sha256"] for s in steps}) == 1
    newton, lookup, tight, prefix, serial, cancelled, dense, packed = steps
    assert [s["dependent_duplex_rounds"] for s in steps] == [181, 113, 111, 111, 220, 111, 111, 111]
    assert [s["lookup_comparisons"] for s in steps] == [0, 2556, 132, 132, 66, 132, 132, 132]
    assert [s["rows_per_layer"] for s in (tight, prefix, serial)] == [4, 3, 2]
    sizes = [s["material_per_party"]["body_bytes"] for s in (lookup, newton, tight, prefix, cancelled)]
    assert all(a > b for a, b in zip(sizes, sizes[1:]))
    assert sizes[-2] - sizes[-1] == 68 * 4 * 3 * 2 * 2  # lanes × rows × norms × layers
    for key in ("directed_tcp_bytes", "material_per_party"):
        assert cancelled[key] == dense[key] == packed[key]
    a, b = dense["packet"], packed["packet"]
    assert sum(b["encoded_bytes"]) < sum(a["encoded_bytes"])
    assert a["ready_bytes_per_party"] == b["ready_bytes_per_party"] > sizes[-1]


def test_feedback_rejects_invalid_cross_layer_bound_and_out_of_range_embedding():
    plan, _ = _feedback_fixture()
    first, second = plan.layers
    with pytest.raises(SharedMPCError, match="transition"):
        replace(plan, layers=(first, replace(second, input_bound=first.output_bound - 1)))
    embeddings = plan.embeddings.copy()
    embeddings[0, 0] = first.input_bound + 1
    with pytest.raises(SharedMPCError, match="embedding"):
        replace(plan, embeddings=embeddings)


@pytest.mark.asyncio
async def test_failed_branch_commit_retires_all_layer_caches_and_material(monkeypatch):
    layers = []
    run = NetworkSharedLayer.run
    multiply = SharedComputeParty.multiply

    async def track(layer, *args, **kwargs):
        layers.append(layer)
        return await run(layer, *args, **kwargs)

    async def fail_commit(party, left, right, operation_id):
        if operation_id == "commit":
            assert party.preprocessing.remaining == 1
            raise RuntimeError("injected branch commit failure")
        return await multiply(party, left, right, operation_id)

    monkeypatch.setattr(NetworkSharedLayer, "run", track)
    monkeypatch.setattr(SharedComputeParty, "multiply", fail_commit)
    plan, prompt = _feedback_fixture()
    with pytest.raises(ExceptionGroup) as exc:
        await _feedback_arm(LinkConditions(latency_ms=0.5), plan, prompt, True, "beaver")
    assert any(str(e) == "injected branch commit failure" for e in exc.value.exceptions)
    assert len(layers) == 4
    for layer in layers:
        assert layer.party.peer.state.status is SessionStatus.ABORTED
        assert layer.party.preprocessing.remaining == 0
        with pytest.raises(SharedMPCError, match="inactive"):
            layer.attention.cache_tensors()
