import asyncio
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import os
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_share_handoff as handoff
from examples.benchmarks import qwen_bumblebee_trained_key as key
from pllm.runtime.framing import decode_frame, encode_frame
from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, reconstruct
from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState


@pytest.fixture
def plan():
    return handoff.KeyPlan(
        b"p" * 32, b"s" * 32, b"r" * 32, "decode", 4,
        ((2, Fraction(1, 2)),) * key.DIM + ((8, Fraction(1, 4)),) * key.DIM,
        Fraction(1, 2), 4,
    )


@pytest.mark.parametrize("role", [0, 1])
def test_local_key_handoff_binds_every_lane_and_keeps_full_ring_words(plan, role):
    residues = np.arange(key.CHANNELS, dtype=key.linear.SHARE_DTYPE).reshape(key.KEY_SHAPE) + role * 1000
    lanes = []

    async def lift(local_role, local_residue, modulus, factor, shift, context):
        lane = len(lanes)
        assert local_role == role and local_residue == int(residues.ravel()[lane])
        assert (modulus, factor, shift) == (key.MODULUS, 16 if lane < key.DIM else 8, 4)
        assert context == {
            "plan": plan.plan, "session": plan.session, "operation": plan.operation(),
            "first_tensor_index": lane,
        }
        lanes.append(lane)
        return (1 << 63) + lane + role

    consumer = handoff.KeyHandoff(plan, role)
    frame = handoff.key_frame(plan, role, residues)
    row = asyncio.run(consumer.consume(frame, lift))
    assert row.binding == plan and row.role == role
    assert row.kv_row().shape == key.KEY_SHAPE and not row.kv_row().flags.writeable
    assert row.kv_row().ravel().tolist() == [(1 << 63) + lane + role for lane in range(key.CHANNELS)]
    assert lanes == list(range(key.CHANNELS))
    with pytest.raises(ValueError, match="already consumed"):
        asyncio.run(consumer.consume(frame, lift))


@pytest.mark.parametrize(
    "fault", ["plan", "session", "request", "position", "scale", "bound", "role", "bool role", "length", "residue"],
)
def test_misbound_frame_fails_before_any_lift_and_burns_consumer(plan, fault):
    residues = np.zeros(key.KEY_SHAPE, dtype=key.linear.SHARE_DTYPE)
    frame = handoff.key_frame(plan, 0, residues)
    if fault in ("plan", "session", "request"):
        altered = handoff.key_frame(replace(plan, **{fault: b"x" * 32}), 0, residues)
    elif fault == "position":
        altered = handoff.key_frame(replace(plan, phase="prefill", position=0), 0, residues)
    elif fault == "scale":
        # Ratio rounds to the same factor; its exact unit must still be bound.
        altered = handoff.key_frame(replace(plan, lanes=((2, Fraction(501, 1000)),) + plan.lanes[1:]), 0, residues)
    elif fault == "bound":
        altered = handoff.key_frame(replace(plan, lanes=((3, plan.lanes[0][1]),) + plan.lanes[1:]), 0, residues)
    elif fault == "role":
        altered = handoff.key_frame(plan, 1, residues)
    else:
        decoded = decode_frame(frame)
        if fault == "bool role":
            decoded.header["role"] = False
        elif fault == "length":
            decoded.payload = decoded.payload[:-4]
        else:
            residues.flat[-1] = key.MODULUS
            decoded.payload = residues.tobytes()
        altered = encode_frame(decoded.header, decoded.payload)

    async def refuse_lift(*_):
        pytest.fail("invalid local frame reached centered lift")

    consumer = handoff.KeyHandoff(plan, 0)
    with pytest.raises(ValueError, match="binding differs|noncanonical"):
        asyncio.run(consumer.consume(altered, refuse_lift))
    with pytest.raises(ValueError, match="already consumed"):
        asyncio.run(consumer.consume(frame, refuse_lift))


def test_transport_failure_burns_row_without_partial_kv_output(plan):
    frame = handoff.key_frame(plan, 1, np.zeros(key.KEY_SHAPE, dtype=key.linear.SHARE_DTYPE))
    seen = []

    async def fail(*args):
        lane = args[-1]["first_tensor_index"]
        seen.append(lane)
        if lane == 2:
            raise RuntimeError("peer rejected circuit frame")
        return 0

    consumer = handoff.KeyHandoff(plan, 1)
    with pytest.raises(RuntimeError, match="peer rejected"):
        asyncio.run(consumer.consume(frame, fail))
    assert seen == [0, 1, 2]
    with pytest.raises(ValueError, match="already consumed"):
        asyncio.run(consumer.consume(frame, fail))


def test_public_gqa_bounds_match_per_head_kv_geometry(plan):
    query = tuple(((head + 1, Fraction(1, 2)),) * key.DIM for head in range(14))
    certificates = plan.quote_query_heads(query, accumulator_bits=32)
    assert [code for code, _, _ in certificates] == [
        (head + 1) * key.DIM * (2 if head < 7 else 4) for head in range(14)
    ]
    with pytest.raises(ValueError, match="query geometry"):
        plan.quote_query_heads(query[:-1], accumulator_bits=32)
    with pytest.raises(ValueError, match="accumulator bound"):
        plan.quote_query_heads(query, accumulator_bits=2)
    with pytest.raises(ValueError, match="invalid generated K binding"):
        replace(plan, lanes=plan.lanes[:-1])


def test_query_plan_binds_full_k_schedule_and_exact_q_units(plan):
    keys = tuple(replace(plan, phase=phase, position=position) for phase, position in key.SCHEDULE)
    lanes = ((3, Fraction(1, 4)),) * (14 * key.DIM)
    query = handoff.QueryPlan(keys, lanes, generation=5)
    assert query.aligned_heads() == (((2, Fraction(1, 2)),) * key.DIM,) * 14
    assert query.operation() not in {row.operation() for row in keys}
    adjusted = replace(query, lanes=((3, Fraction(251, 1000)),) + lanes[1:])
    assert adjusted.aligned_heads() == query.aligned_heads()
    assert adjusted.operation() != query.operation()
    changed_key = replace(keys[0], lanes=((3, Fraction(1, 2)),) + keys[0].lanes[1:])
    assert replace(query, keys=(changed_key, *keys[1:])).operation() != query.operation()
    with pytest.raises(ValueError, match="generation"):
        replace(query, generation=4)
    with pytest.raises(ValueError, match="identities"):
        replace(query, keys=(replace(keys[0], request=b"x" * 32), *keys[1:]))
    with pytest.raises(ValueError, match="centered BFV range"):
        replace(query, lanes=((key.MODULUS, Fraction(1, 4)),) + lanes[1:])


def test_query_refuses_uncommitted_resident_generation(plan):
    keys = tuple(replace(plan, phase=phase, position=position) for phase, position in key.SCHEDULE)
    query = handoff.QueryPlan(keys, ((3, Fraction(1, 4)),) * (14 * key.DIM), generation=len(keys))
    events = []

    async def close():
        events.append("close")

    commitment = SimpleNamespace(
        model_fingerprint=plan.plan.hex(), session_id=plan.session.hex(), graph_fingerprint=plan.request.hex(),
        scale_fingerprint=sha256(b"".join(binding.operation() for binding in keys) + query.operation()).hexdigest(),
    )
    owner = handoff.NativeKeyCache(SimpleNamespace(
        peer=SimpleNamespace(state=SimpleNamespace(commitment=commitment, abort=events.append), close=close),
        runtime=SimpleNamespace(session_id=plan.session.hex(), party=0),
        preprocessing=SimpleNamespace(cancel=lambda: events.append("cancel")),
    ), keys, query=query)
    row = np.zeros((1, 14 * key.DIM), dtype=key.linear.SHARE_DTYPE)

    def refuse_endpoint(*_):
        pytest.fail("uncommitted resident generation reached lift")

    with pytest.raises(ValueError, match="resident generation"):
        asyncio.run(owner.consume_query(query, 0, row, refuse_endpoint))
    assert events == ["generated Q join failed", "cancel", "close"]
    with pytest.raises(ValueError, match="owner unavailable"):
        asyncio.run(owner.consume_query(query, 0, row, refuse_endpoint))


class _Socket:
    """Generated authenticated loopback carrier; peers only see opaque frames."""

    def __init__(self, incoming, outgoing):
        self.incoming, self.outgoing = incoming, outgoing
        self.closed = False

    async def send(self, payload):
        assert not self.closed
        await self.outgoing.put(payload)

    async def recv(self, maximum_bytes):
        payload = await self.incoming.get()
        assert payload is not None and len(payload) <= maximum_bytes
        return payload

    async def close(self):
        self.closed = True


@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_NATIVE_LIFT") != "1", reason="opt-in native generated K/KV/QK")
@pytest.mark.parametrize("partial_fault", [False, True], ids=["raw-qk", "partial-lane-fault"])
def test_native_generated_centered_lift_into_kv_and_raw_qk(plan, partial_fault):
    from pllm._native import generated_centered_lift_issue

    shape = (1, 14, 1, len(key.SCHEDULE), key.DIM)
    op = "generated.raw_qk"
    session = plan.session.hex()
    scales = tuple(scale for _, scale in plan.lanes)
    bindings = tuple(replace(plan, phase=phase, position=position) for phase, position in key.SCHEDULE)

    async def run():
        fingerprints = tuple(sha256(bytes([role])).hexdigest() for role in (0, 1))
        queue_a, queue_b = asyncio.Queue(maxsize=1), asyncio.Queue(maxsize=1)
        sockets = (_Socket(queue_a, queue_b), _Socket(queue_b, queue_a))
        commitment = SharedSessionCommitment(
            session, "generated-k", plan.plan.hex(), plan.request.hex(),
            sha256(b"".join(binding.operation() for binding in bindings)).hexdigest(),
            fingerprints, len(bindings) * (2 * key.CHANNELS + 1) + 1,
        )
        dealer = ReferenceDealer(session)
        triples = dealer.multiplication_triples(shape, op)
        computes = []
        for role, socket in enumerate(sockets):
            inventory = LocalPreprocessingInventory(session, role, capacity=1)
            inventory.add_triple(op, triples[role])
            computes.append(SharedComputeParty(
                PartyRuntime(session, role, burn_ledger=PreprocessingBurnLedger(capacity=1)),
                SharedPeerConnection(
                    SharedSessionState(commitment, party=role), socket, max_payload_bytes=1 << 20,
                    authenticated_peer_fingerprint=fingerprints[1 - role], timeout_seconds=3,
                ),
                inventory, max_opening_elements=int(np.prod(shape)),
            ))
        owners = [handoff.NativeKeyCache(compute, bindings) for compute in computes]

        # Logical test dealer: issue at most one lane pair at a time, receive no
        # live residue, and deliver only the requested role's endpoint.
        pending = {}
        issued = set()

        def take_endpoint(role, modulus, factor, shift, context):
            digest = context["operation"]
            lane = context["first_tensor_index"]
            address = (digest, lane)
            if address not in pending:
                assert address not in issued and not pending
                issued.add(address)
                issued_lane = lane + 1 if partial_fault and digest == bindings[1].operation() and lane == 1 else lane
                pending[address] = dict(enumerate(generated_centered_lift_issue(
                    modulus, factor, shift, context["plan"], context["session"], digest, issued_lane,
                )))
            endpoint = pending[address].pop(role)
            if not pending[address]:
                del pending[address]
            return endpoint

        rng = np.random.default_rng(6624)
        expected_rows = []
        previous = None
        output = None
        try:
            for row, binding in enumerate(bindings):
                codes = np.array([(index + row) % (5 if index < key.DIM else 17)
                                  - (2 if index < key.DIM else 8)
                                  for index in range(key.CHANNELS)], dtype=np.int64)
                mask = rng.integers(0, key.MODULUS, key.CHANNELS, dtype=np.int64)
                residues = (mask, (codes - mask) % key.MODULUS)
                frames = tuple(handoff.key_frame(
                    binding, role, residues[role].astype(key.linear.SHARE_DTYPE).reshape(key.KEY_SHAPE),
                ) for role in (0, 1))
                v = dealer.split(np.full(key.KEY_SHAPE, row + 1, dtype=np.int64), f"value.{row}", scale=2)
                appends = [owner.append(binding, frames[role], v[role], take_endpoint)
                           for role, owner in enumerate(owners)]
                if partial_fault and row == 1:
                    failures = await asyncio.gather(*appends, return_exceptions=True)
                    assert all(isinstance(error, ValueError) and "binding differs" in str(error)
                               for error in failures)
                    for role, owner in enumerate(owners):
                        assert owner._next == 1
                        assert all(old is current for old, current in
                                   zip(previous[role], owner._cache.tensors(), strict=True))
                        with pytest.raises(ValueError, match="owner unavailable"):
                            owner.tensors()
                    assert not pending
                    assert len(issued) == key.CHANNELS + 2
                    assert all(socket.closed for socket in sockets)
                    assert all(compute.preprocessing.remaining == 0 for compute in computes)
                    return
                await asyncio.gather(*appends)
                retained = tuple(owner.tensors() for owner in owners)
                for role, (keys, values) in enumerate(retained):
                    assert keys.party == values.party == role
                    assert keys.shape == values.shape == (1, key.HEADS, row + 1, key.DIM)
                    np.testing.assert_array_equal(values.values[:, :, -1:, :], v[role].values)
                    if previous:
                        for current, prior in zip((keys, values), previous[role], strict=True):
                            np.testing.assert_array_equal(current.values[:, :, :-1, :], prior.values)
                previous = retained
                expected_rows.append([round(int(code) * scale / plan.target_scale)
                                      for code, scale in zip(codes, scales, strict=True)])
            assert not pending and len(issued) == len(bindings) * key.CHANNELS
            q = ((np.arange(14 * key.DIM, dtype=np.int64) % 7) - 3).reshape(1, 14, 1, key.DIM)
            q_shares = dealer.split(q, "query", scale=2)
            quote = (((3, Fraction(1, 2)),) * key.DIM,) * 14
            output = await asyncio.gather(*(owner.raw_qk(q_shares[role], quote, operation=op)
                                            for role, owner in enumerate(owners)))
            assert all(compute.preprocessing.remaining == 0 for compute in computes)
            with pytest.raises(ValueError, match="append binding differs"):
                await owners[0].append(bindings[-1], frames[0], v[0], take_endpoint)
            assert not pending and len(issued) == len(bindings) * key.CHANNELS
            with pytest.raises(ValueError, match="owner unavailable"):
                owners[0].tensors()
        finally:
            for pair in pending.values():
                for endpoint in pair.values():
                    endpoint.cancel()
            await asyncio.gather(*(owner.retire() for owner in owners))
        assert all(socket.closed for socket in sockets)
        expected_k = np.array(expected_rows, dtype=np.int64).reshape(len(bindings), key.HEADS, key.DIM)
        expected_k = expected_k.transpose(1, 0, 2)[None, ...]
        np.testing.assert_array_equal(reconstruct(previous[0][0], previous[1][0]).view(np.int64), expected_k)
        expected_qk = [[sum(int(q[0, head, 0, lane]) * int(expected_k[0, head // 7, row, lane])
                            for lane in range(key.DIM)) for row in range(len(bindings))]
                       for head in range(14)]
        assert output[0].scale == output[1].scale == 4
        np.testing.assert_array_equal(reconstruct(*output).view(np.int64), np.array(expected_qk)[None, :, None, :])

    asyncio.run(run())


@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_NATIVE_LIFT") != "1", reason="opt-in native generated K/KV/QK")
@pytest.mark.parametrize("fault", ["role", "replayed-frame"])
def test_native_generated_endpoint_retires_on_fault(plan, fault):
    from pllm._native import generated_centered_lift_issue

    binding = (key.MODULUS, 16, 4, plan.plan, plan.session, plan.operation(), 0)
    a, b = generated_centered_lift_issue(*binding)
    try:
        if fault == "role":
            with pytest.raises(ValueError, match="binding differs"):
                a.start(1, 0, *binding)
        else:
            a.start(0, 0, *binding)
            frame = b.start(1, 0, *binding)
            labels, word = a.advance(frame)
            assert isinstance(labels, bytes) and word is None
            with pytest.raises(ValueError, match="centered lift:"):
                a.advance(frame)
        with pytest.raises(ValueError, match="retired"):
            a.start(0, 0, *binding)
    finally:
        a.cancel()
        b.cancel()
