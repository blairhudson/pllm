from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_share_handoff as handoff
from examples.benchmarks import qwen_bumblebee_trained_key as key
from pllm.runtime.framing import decode_frame, encode_frame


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

    def lift(local_role, local_residue, modulus, factor, shift, context):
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
    row = consumer.consume(frame, lift)
    assert row.binding == plan and row.role == role
    assert row.kv_row().shape == key.KEY_SHAPE and not row.kv_row().flags.writeable
    assert row.kv_row().ravel().tolist() == [(1 << 63) + lane + role for lane in range(key.CHANNELS)]
    assert lanes == list(range(key.CHANNELS))
    with pytest.raises(ValueError, match="already consumed"):
        consumer.consume(frame, lift)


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

    def refuse_lift(*_):
        pytest.fail("invalid local frame reached centered lift")

    consumer = handoff.KeyHandoff(plan, 0)
    with pytest.raises(ValueError, match="binding differs|noncanonical"):
        consumer.consume(altered, refuse_lift)
    with pytest.raises(ValueError, match="already consumed"):
        consumer.consume(frame, refuse_lift)


def test_transport_failure_burns_row_without_partial_kv_output(plan):
    frame = handoff.key_frame(plan, 1, np.zeros(key.KEY_SHAPE, dtype=key.linear.SHARE_DTYPE))
    seen = []

    def fail(*args):
        lane = args[-1]["first_tensor_index"]
        seen.append(lane)
        if lane == 2:
            raise RuntimeError("peer rejected circuit frame")
        return 0

    consumer = handoff.KeyHandoff(plan, 1)
    with pytest.raises(RuntimeError, match="peer rejected"):
        consumer.consume(frame, fail)
    assert seen == [0, 1, 2]
    with pytest.raises(ValueError, match="already consumed"):
        consumer.consume(frame, fail)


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
