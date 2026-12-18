import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from pllm.metrics.shared_feedback_probe import _feedback_fixture, _feedback_oracle
from pllm.metrics.shared_layer_probe import _fixture, _oracle
from pllm.runtime.shared_attention import NetworkSharedAttention, NetworkSharedKVAttention
from pllm.runtime.shared_feedback import run_binary_feedback
from pllm.runtime.shared_layer import NetworkSharedLayer
from pllm.runtime.shared_mpc import (
    PartyRuntime,
    PreprocessingBurnLedger,
    ReferenceDealer,
    SharedMPCError,
    reconstruct,
)
from pllm.runtime.shared_norm_probe import (
    _digest,
    _LocalSocket,
    exact_probe_schedule,
    party_truncation,
    prepare_exact_probe,
)
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_reciprocal import ReciprocalLookup
from pllm.runtime.shared_session import (
    SessionStatus,
    SharedPeerConnection,
    SharedSessionCommitment,
    SharedSessionState,
)


@asynccontextmanager
async def _local(schedules, method="hybrid_tree", *, opening_limit=16_384):
    session = uuid4().hex
    digest = _digest(repr((method, schedules)))
    floors = [slot for floor_slots, _ in schedules for slot in floor_slots]
    products = {op: shape for _, core in schedules for op, shape in core.items()}
    slots, carries = exact_probe_schedule(floors, method)
    entries = len(slots) + len(carries) + len(products)
    rounds = entries + sum(slot.method != "beaver" for slot in slots)
    dealer = ReferenceDealer(session, opened_element_budget=16_384)
    admission = dealer.admit_exact_session(digest, slots, max_key_bytes_per_party=2 << 20)
    inventories = tuple(
        LocalPreprocessingInventory(session, i, capacity=entries, max_fss_key_bytes=2 << 20) for i in (0, 1)
    )
    materials = prepare_exact_probe(dealer, inventories, slots, products, carries)
    assert materials[0] == materials[1]
    for inventory in inventories:
        inventory.bind_exact_admission(admission)
    fingerprints = (_digest("reciprocal-first"), _digest("reciprocal-second"))
    commitment = SharedSessionCommitment(
        session, "reciprocal-test", digest, digest, digest, fingerprints, rounds, admission.schedule_digest,
    )
    left, right = asyncio.Queue(), asyncio.Queue()
    sockets = (_LocalSocket(left, right), _LocalSocket(right, left))
    peers = tuple(SharedPeerConnection(
        SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=128 << 10,
        authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
    ) for i in (0, 1))
    parties = tuple(SharedComputeParty(
        PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=entries)), peers[i],
        inventories[i], max_opening_elements=opening_limit, truncation=party_truncation(method),
    ) for i in (0, 1))
    try:
        yield dealer, parties, rounds, materials[0].body_bytes, sockets
    finally:
        for inventory in inventories:
            inventory.cancel()
        for peer in peers:
            await peer.close()


def _run_metrics(parties, rounds, material_bytes, sockets):
    assert all(p.peer.stats.sent_frames == p.peer.stats.received_frames == rounds for p in parties)
    assert all(p.preprocessing.remaining == 0 for p in parties)
    return rounds, material_bytes, sum(socket.uploaded_bytes for socket in sockets)


def _lookup(**kwargs):
    defaults = dict(batch=1, heads=1, query_tokens=3, key_tokens=4, scale=16, probability_scale=64,
                    offset_min=-4, offset_max=5, exponential_bound=24)
    return ReciprocalLookup.build(**(defaults | kwargs))


def _newton(denominator, count, scale, probability_scale):
    inverse = int(np.rint(probability_scale / np.float64(count)))
    for _ in range(4):
        product = (denominator * inverse) // scale
        inverse = (inverse * (2 * probability_scale - product)) // probability_scale
    return inverse


@pytest.mark.parametrize("scale,probability_scale,key_tokens,query_tokens", [
    (16, 16, 4, 4), (16, 64, 4, 3), (32, 512, 7, 7), (64, 1024, 7, 1),
])
def test_every_public_denominator(scale, probability_scale, key_tokens, query_tokens):
    low = -scale // 4
    high = scale // 4
    table = _lookup(
        query_tokens=query_tokens, key_tokens=key_tokens, scale=scale, probability_scale=probability_scale,
        offset_min=low, offset_max=high, exponential_bound=2 * scale,
    )
    for count, row in enumerate(table.rows, key_tokens - query_tokens + 1):
        for d in range(count * (scale + low), count * (scale + high) + 1):
            actual = row.last + sum(
                delta * ((d - threshold) >> table.bits)
                for threshold, delta in zip(row.thresholds, row.differences, strict=True)
            )
            assert actual == _newton(d, count, scale, probability_scale)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["beaver", "fss", "hybrid_tree"])
async def test_secret_lookup_covers_all_denominators_in_batch(method):
    batch = 37
    table = _lookup(batch=batch, heads=2)
    values = np.array([
        [count * 12 + (i % (count * 9 + 1)) for count in (2, 3, 4)]
        for i in range(batch)
    ], dtype=np.int64)[:, None, :, None].repeat(2, axis=1)
    expected = np.empty_like(values)
    for row, count in enumerate((2, 3, 4)):
        expected[:, :, row, 0] = [
            [_newton(int(d), count, 16, 64) for d in heads] for heads in values[:, :, row, 0]
        ]
    async with _local([([("test.inverse_lookup", table.shape, table.bits)], {})], method) as local:
        dealer, parties, rounds, material, sockets = local
        shares = dealer.split(values, "denominator", scale=16)
        outputs = await asyncio.gather(*(
            table.evaluate(party, share, prefix="test") for party, share in zip(parties, shares, strict=True)
        ))
        assert all(output.scale == 64 for output in outputs)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        assert _run_metrics(parties, rounds, material, sockets)[0] == (table.bits if method == "beaver" else 2)


def _kv_schedule(plan, prefix, *, bound, query_tokens=2, key_tokens=2):
    ops = plan.operations(prefix, batch=1, query_tokens=query_tokens, key_tokens=key_tokens, hidden_bound=bound)
    return [(op.operation_id, op.shape, op.shift) for op in ops if op.shift], {
        op.operation_id: op.shape for op in ops if not op.shift
    }


@pytest.mark.asyncio
async def test_constant_rows_use_no_comparison_material():
    table = _lookup(offset_min=0, offset_max=0)
    assert table.shape == (1, 1, 0)
    dealer = ReferenceDealer("constant")
    shares = dealer.split(np.array([[[[32], [48], [64]]]], dtype=np.int64), "denominator", scale=16)
    outputs = await asyncio.gather(*(
        table.evaluate(SimpleNamespace(runtime=PartyRuntime("constant", share.party)), share, prefix="test")
        for share in shares
    ))
    expected = np.array([_newton(16 * count, count, 16, 64) for count in (2, 3, 4)]).reshape(1, 1, 3, 1)
    np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)


@pytest.mark.asyncio
async def test_layer_fixture_lookup_parity():
    baseline, inputs = _fixture(True, reduced_attention=True, staircase_norm=True)
    positions = [(0, 3), (3, 4)]
    expected, keys, values = _oracle(baseline, inputs)
    metrics = []
    for method in ("newton", "lookup"):
        plan = replace(baseline, attention=replace(baseline.attention, reciprocal_method=method))
        schedules = [plan.schedule("layer", start, stop) for start, stop in positions]
        async with _local(schedules) as (dealer, parties, rounds, material, sockets):
            runners = [NetworkSharedLayer(p, plan, prefix="layer") for p in parties]
            for start, stop in positions:
                shares = dealer.split(inputs[:, start:stop], f"hidden.{stop}", scale=plan.attention.scale)
                outputs = await asyncio.gather(*(
                    r.run(x, position=start) for r, x in zip(runners, shares, strict=True)
                ))
                np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected[:, start:stop])
                tensors = [r.attention.cache_tensors() for r in runners]
                for pair, oracle in zip(zip(*tensors, strict=True), (keys, values), strict=True):
                    np.testing.assert_array_equal(reconstruct(*pair).view(np.int64), oracle[:, :, :stop])
            metrics.append(_run_metrics(parties, rounds, material, sockets))
    print(f"local layer (rounds, material/party, peer bytes): {metrics[0]} -> {metrics[1]}")
    assert metrics[1][0] < metrics[0][0]


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_feedback_fixture_lookup_parity(parallel):
    baseline, prompt = _feedback_fixture(reduced_rounds=True)
    tokens, cache = _feedback_oracle(baseline, prompt)
    metrics = []
    for method in ("newton", "lookup"):
        plan = replace(baseline, layers=tuple(
            replace(layer, attention=replace(layer.attention, reciprocal_method=method))
            for layer in baseline.layers
        ))
        async with _local([plan.schedule(parallel)]) as (dealer, parties, rounds, material, sockets):
            inputs = dealer.split(prompt, "prompt", scale=plan.layers[0].attention.scale)
            first, second = await asyncio.gather(*(
                run_binary_feedback(p, plan, x, parallel=parallel) for p, x in zip(parties, inputs, strict=True)
            ))
            np.testing.assert_array_equal(reconstruct(first.tokens, second.tokens).view(np.int64), [tokens])
            for a, b, expected in zip(first.kv, second.kv, cache, strict=True):
                np.testing.assert_array_equal(reconstruct(a, b).view(np.int64), expected)
            metrics.append(_run_metrics(parties, rounds, material, sockets))
    print(f"local feedback parallel={parallel} (rounds, material/party, peer bytes): {metrics[0]} -> {metrics[1]}")
    assert metrics[1][0] < metrics[0][0]


def test_lookup_refuses_unsupported_contracts():
    plan = replace(_fixture(True)[0].attention, reciprocal_method="lookup")
    with pytest.raises(ValueError, match="four Newton refinements"):
        replace(plan, reciprocal_iterations=3)
    with pytest.raises(SharedMPCError, match="positive hidden and KV bounds"):
        plan.operations("layer", batch=1, query_tokens=1, key_tokens=1)
    with pytest.raises(SharedMPCError, match="shape is too large"):
        plan.operations("layer", batch=8193, query_tokens=1, key_tokens=1, hidden_bound=80)
    with pytest.raises(SharedMPCError, match="polynomial approximation range"):
        _kv_schedule(plan, "layer", bound=1024)
    with pytest.raises(SharedMPCError, match="comparison width"):
        _lookup(query_tokens=1, key_tokens=128, probability_scale=256)
    with pytest.raises(SharedMPCError, match="enumeration limit"):
        _lookup(query_tokens=110, key_tokens=110, probability_scale=256)
    with pytest.raises(SharedMPCError, match="comparison shape"):
        _lookup(batch=400, heads=3)
    with pytest.raises(SharedMPCError, match="strict signed gap"):
        _lookup(probability_scale=1 << 32)
    with pytest.raises(SharedMPCError, match="requires exact truncation"):
        NetworkSharedAttention(
            SimpleNamespace(truncation_method="probabilistic"), scale=256, prefix="test",
            reciprocal_method="lookup",
        )


@pytest.mark.asyncio
async def test_lookup_refuses_peer_limit_before_opening():
    table = _lookup()
    floors = [("test.inverse_lookup", table.shape, table.bits)]
    async with _local([(floors, {})], opening_limit=table.shape[-1] - 1) as local:
        dealer, parties, _, _, sockets = local
        shares = dealer.split(np.zeros((1, 1, 3, 1), dtype=np.int64), "denominator", scale=16)
        with pytest.raises(SharedMPCError, match="peer opening limit"):
            await table.evaluate(parties[0], shares[0], prefix="test")
        assert sockets[0].uploaded_bytes == 0
        assert parties[0].preprocessing.remaining == 1


@pytest.mark.asyncio
async def test_failed_lookup_burns_material_and_retires_kv(monkeypatch):
    plan, hidden = _fixture(True)
    plan = replace(plan.attention, reciprocal_method="lookup")
    schedule = _kv_schedule(plan, "kv", bound=80)
    lookup = "kv.2.attention.inverse_lookup"
    exchange = SharedPeerConnection.exchange

    async def fail_lookup(peer, kind, operation_id, payload):
        if operation_id == lookup:
            assert kind == "truncate.fss.open"
            raise RuntimeError("injected lookup opening failure")
        return await exchange(peer, kind, operation_id, payload)

    monkeypatch.setattr(SharedPeerConnection, "exchange", fail_lookup)
    async with _local([schedule]) as (dealer, parties, _, _, _):
        runners = [NetworkSharedKVAttention(p, plan, prefix="kv", maximum_tokens=2) for p in parties]
        shares = dealer.split(hidden[:, :2], "hidden", scale=plan.scale)
        results = await asyncio.gather(*(
            r.run(x, position=0, hidden_bound=80) for r, x in zip(runners, shares, strict=True)
        ), return_exceptions=True)
        assert [str(error) for error in results] == ["injected lookup opening failure"] * 2
        for runner, party, share in zip(runners, parties, shares, strict=True):
            assert lookup in party.runtime._burned_masks
            assert party.peer.state.status is SessionStatus.ABORTED
            assert party.preprocessing.remaining == 0
            with pytest.raises(SharedMPCError, match="inactive"):
                runner.cache_tensors()
            with pytest.raises(SharedMPCError, match="inactive"):
                await runner.run(share, position=0, hidden_bound=80)
