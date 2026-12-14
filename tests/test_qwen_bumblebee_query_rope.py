"""Generated Q/RoPE numeric reference and opt-in one-row BFV control."""

import asyncio
from fractions import Fraction
import math
import multiprocessing
import os
from pathlib import Path
import socket
import struct
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_linear as linear
from examples.benchmarks.qwen_bumblebee_share_handoff import QUERY_BLOCKS as BLOCKS
from examples.benchmarks.qwen_bumblebee_share_handoff import _complete_radix_query_reply, _radix_query_input
from examples.benchmarks import qwen_bumblebee_coefficient_pair as coefficient
from pllm.runtime import coefficient_repacking as packing
from pllm.runtime.framing import FrameError, decode_frame, encode_frame
from pllm.runtime.rotary_coefficients import default_rotary_coefficients
from pllm.runtime.shared_attention_bounds import common_scale_factor, common_scale_qk_bound


HEADS, DIM = 14, 64
WIDTH = HEADS * DIM
MODULUS = linear.MODULUS
TARGET, SHIFT = Fraction(1, 4096), 20
DECODE = 4
WIRE_BYTES = dict(zip((None, *BLOCKS), (135265, 135265, 135267, 135267, 135266), strict=True))
WIDE_FRAME_BYTES = 676615
NOISE = struct.Struct("!4I")
ROLE_BYTES = WIDTH * linear.SHARE_DTYPE.itemsize


@pytest.fixture
def generated_query():
    return _generated_query()


def _generated_query():
    rng = np.random.default_rng(519)
    inputs = rng.integers(-127, 128, (5, WIDTH), dtype=np.int64)
    weights = rng.integers(-7, 8, (WIDTH, WIDTH), dtype=np.int64)
    scales = np.ldexp(rng.choice([3, 5, 7], WIDTH).astype(np.float64), -10)
    activation_scales = np.ldexp(np.arange(1, 6, dtype=np.float64), -9)
    bias = np.ldexp(rng.integers(-31, 32, WIDTH).astype(np.float64), -16)
    return inputs, weights, scales, activation_scales, bias


def _plan(weights, scales, activation_scales, bias, positions):
    """Fixture admission for full-width Q; the existing generated K wrapper is narrower."""
    if (weights.shape != (WIDTH, WIDTH) or scales.shape != (WIDTH,)
            or bias.shape != (WIDTH,) or activation_scales.shape != (len(positions),)):
        raise ValueError("invalid generated Q geometry")
    if any(not np.all(np.isfinite(scale) & (scale > 0)) for scale in (scales, activation_scales)):
        raise ValueError("invalid generated Q scale")
    bias_codes = np.rint(bias / (activation_scales[:, None] * scales))
    if not np.all(np.isfinite(bias_codes) & (np.abs(bias_codes) <= MODULUS // 2)):
        raise ValueError("generated Q bias exceeds centered range")
    bias_codes = bias_codes.astype(np.int64)
    cosine, sine = default_rotary_coefficients(np.asarray(positions), DIM, linear.QWEN_THETA)
    cosine, sine = (np.tile(table[0, 0], (1, HEADS)) for table in (cosine, sine))
    rotation, weight_units, _, bits, _ = linear._fixed_point_rotation(weights, scales, cosine, sine, DIM)
    diagonal, cross, partner = rotation
    projection_bounds = 127 * np.abs(weights).sum(axis=1) + np.abs(bias_codes)
    bounds = np.abs(diagonal) * projection_bounds + np.abs(cross) * projection_bounds[:, partner]
    if np.any(2 * bounds >= MODULUS):
        raise ValueError("generated Q RoPE exceeds centered range")
    units = tuple(tuple(Fraction(float(a)) * Fraction(float(w)) for w in weight_units)
                  for a in activation_scales)
    for row in units:
        for unit in row:
            common_scale_factor(unit, TARGET, SHIFT)
    return rotation, bits, bias_codes, bounds, units


def test_generated_query_rope_role_local_integer_parity(generated_query):
    inputs, weights, scales, activation_scales, bias = generated_query
    rng = np.random.default_rng(62)
    offset = 0
    for phase, positions in linear.GENERATED_PHASES.items():
        assert (phase, positions) in (("prefill", (0, 1, 2, 3)), ("decode", (4,)))
        span = slice(offset, offset + len(positions))
        activation = activation_scales[span]
        rotation, bits, bias_codes, bounds, units = _plan(weights, scales, activation, bias, positions)
        projected = inputs[span] @ weights.T
        evaluator = rng.integers(0, MODULUS, projected.shape, dtype=np.int64)
        client = ((projected - evaluator) + bias_codes) % MODULUS
        client_rotated = linear._rotate_codes(client, *rotation)
        evaluator_rotated = linear._rotate_codes(evaluator, *rotation)
        coefficients = weights.tolist()
        for row, (position, input_codes) in enumerate(zip(positions, inputs[span].tolist(), strict=True)):
            for head in range(HEADS):
                query_lanes = []
                aligned_bounds = []
                for lane in range(DIM):
                    channel = head * DIM + lane
                    mate = head * DIM + (lane + DIM // 2) % DIM
                    angle = position / linear.QWEN_THETA ** (2 * (lane % (DIM // 2)) / DIM)
                    trig = math.cos(angle), math.sin(angle) * (-1 if lane < DIM // 2 else 1)
                    pair = channel, mate
                    paired_scale = max(float(scales[index]) for index in pair)
                    factors = [round(t * float(scales[index]) / paired_scale * (1 << bits))
                               for t, index in zip(trig, pair, strict=True)]
                    raw_unit = Fraction(float(activation[row]))
                    expected, bound = 0, 0
                    for factor, index in zip(factors, pair, strict=True):
                        bias_code = round(Fraction(float(bias[index])) / (raw_unit * Fraction(float(scales[index]))))
                        dot = sum(a * w for a, w in zip(input_codes, coefficients[index], strict=True))
                        expected += factor * (dot + bias_code)
                        bound += abs(factor) * (127 * sum(map(abs, coefficients[index])) + abs(bias_code))
                    unit = raw_unit * Fraction(paired_scale) / (1 << bits)
                    assert units[row][channel] == unit
                    assert bounds[row, channel] == bound and abs(expected) <= bound < MODULUS / 2
                    for residue, rotated in ((client, client_rotated), (evaluator, evaluator_rotated)):
                        reference = sum(f * int(residue[row, index]) for f, index in zip(factors, pair, strict=True))
                        assert rotated[row, channel] == reference % MODULUS
                    # Terminal fixture oracle only; no opened value feeds the next row.
                    opened = int(client_rotated[row, channel] + evaluator_rotated[row, channel]) % MODULUS
                    assert opened - MODULUS * (opened > MODULUS // 2) == expected
                    factor = round(unit / TARGET * (1 << SHIFT))
                    assert common_scale_factor(unit, TARGET, SHIFT) == factor
                    query_lanes.append((bound, unit))
                    aligned_bounds.append(round(Fraction(bound * factor, 1 << SHIFT)))
                code_bound, real_bound, _ = common_scale_qk_bound(
                    query_lanes, [(3, TARGET)] * DIM, target_scale=TARGET, shift=SHIFT,
                    source_modulus=MODULUS, accumulator_bits=64,
                )
                assert code_bound == 3 * sum(aligned_bounds)
                assert real_bound == code_bound * TARGET ** 2
        offset += len(positions)
    assert offset == 5


@pytest.mark.parametrize(("field", "replace", "error"), [
    ("weights", lambda a: a[:-1], "geometry"),
    ("scales", lambda a: a[:, None], "geometry"),
    ("bias", lambda a: a[:-1], "geometry"),
    ("activation", lambda a: a[:-1], "geometry"),
    ("scales", lambda a: a * 0, "scale"),
    ("scales", lambda a: a * -1, "scale"),
    ("scales", lambda a: a * np.nan, "scale"),
    ("activation", lambda a: a * np.inf, "scale"),
    ("scales", lambda a: a * (1 << 30), "common-scale ratio"),
    ("bias", lambda a: np.full_like(a, 1e6), "bias exceeds"),
    ("bias", lambda a: np.full_like(a, 32), "RoPE exceeds"),
])
def test_generated_query_admission_rejects_bad_shape_scale_and_wrap(generated_query, field, replace, error):
    _, weights, scales, activation, bias = generated_query
    values = dict(weights=weights, scales=scales, activation=activation, bias=bias)
    values[field] = replace(values[field])
    with pytest.raises(ValueError, match=error):
        _plan(values["weights"], values["scales"], values["activation"], values["bias"], tuple(range(5)))


def _decode_header(block, operation=None):
    first, count = (0, WIDTH) if block is None else block
    return {
        "kind": "q_query" if block is None else "q_reply",
        "position": DECODE, "heads": HEADS, "head_dim": DIM,
        "first_lane": first, "lanes": count, "first_coefficient": 0,
        **({"operation": operation, "phase": "decode"} if operation is not None else {}),
    }


def _decode_payload(wire, block, operation=None):
    frame = decode_frame(wire, max_header=linear.SHARE_HEADER_LIMIT, max_payload=coefficient.CIPHERTEXT_BYTES)
    if ((operation is None and len(wire) != WIRE_BYTES[block])
            or frame.header != _decode_header(block, operation)
            or len(frame.payload) != coefficient.CIPHERTEXT_BYTES):
        raise FrameError(f"generated decode Q block does not match lane interval {block}")
    return frame.payload


def _decode_replies(receive, operation=None):
    # Require the whole framed cohort before decrypting any block. Only masked
    # serialized replies are retained here; native ciphertexts load one at a time.
    wires = []
    for first, _ in BLOCKS:
        try:
            wires.append(receive())
        except EOFError as exc:
            raise EOFError(f"missing generated Q block at lane {first}") from exc
    return [_decode_payload(wire, block, operation) for wire, block in zip(wires, BLOCKS, strict=True)]


def test_generated_wide_q_decode_binding():
    operation = b"q" * 32
    payload = bytes(coefficient.CIPHERTEXT_BYTES)
    wires = [encode_frame(_decode_header(block, operation), payload) for block in BLOCKS]
    assert _decode_replies(iter(wires).__next__, operation) == [payload] * len(BLOCKS)
    with pytest.raises(FrameError, match="lane interval"):
        _decode_replies(iter(wires).__next__, b"r" * 32)
    assert sum(len(wire) for wire in wires) + len(encode_frame(_decode_header(None, operation), payload)) == WIDE_FRAME_BYTES


@pytest.mark.parametrize("fault", [None, "missing", "swapped"])
def test_generated_q_decode_cohort(fault):
    payload = bytes(coefficient.CIPHERTEXT_BYTES)
    wires = [encode_frame(_decode_header(block), payload) for block in BLOCKS]
    assert [len(wire) for wire in wires] == [WIRE_BYTES[block] for block in BLOCKS]
    assert len(encode_frame(_decode_header(None), payload)) == WIRE_BYTES[None]
    assert sum(WIRE_BYTES.values()) == 676330
    assert [packing.geometry(packing.DEGREE, count)[2] for _, count in BLOCKS] == [1279, 1279, 1279, 767]
    assert [lane for first, count in BLOCKS for lane in range(first, first + count)] == list(range(WIDTH))
    assert all(first % DIM == count % DIM == 0 for first, count in BLOCKS)
    if fault == "missing":
        wires.pop()
    elif fault == "swapped":
        wires[-2], wires[-1] = wires[-1], wires[-2]
    queue = iter(wires)

    def receive():
        wire = next(queue, None)
        if wire is None:
            raise EOFError
        return wire

    if fault == "missing":
        with pytest.raises(EOFError, match="lane 768"):
            _decode_replies(receive)
    elif fault == "swapped":
        with pytest.raises(FrameError, match="lane interval"):
            _decode_replies(receive)
    else:
        assert _decode_replies(receive) == [payload] * len(BLOCKS)


def _decode_provider(peer, terminal, weights, rotation, fault, *, consume=None, operation=None,
                     radix_product=None, radix_join=None):
    from tenseal import sealapi as seal
    from pllm import _native as native

    if radix_product is not None:
        if operation is not None:
            raise ValueError("radix Q derives its own block operation")
        operation = radix_product.query_operation(radix_join)
        weights = radix_product.select_weight(radix_product.projection.bfv_weight_planes(weights))
    if operation is not None and (terminal is not None or consume is None):
        raise ValueError("raw Q BFV requires a role-local provider sink")
    with peer, terminal if terminal is not None else nullcontext(), TemporaryDirectory(prefix="bumblebee-q-provider-") as scratch:
        path = Path(scratch)
        parameters = coefficient.load_frame(
            seal.EncryptionParameters(seal.SCHEME_TYPE.BFV), None, coefficient._receive(peer, coefficient.PARAMS_BYTES),
            path / "params", coefficient.PARAMS_BYTES,
        )
        context = coefficient._context(seal, parameters)
        keys = coefficient.load_frame(
            seal.GaloisKeys(), context, coefficient._receive(peer, coefficient.GALOIS_BYTES),
            path / "keys", coefficient.GALOIS_BYTES,
        )
        query = _decode_payload(coefficient._receive(peer, coefficient.CIPHERTEXT_BYTES), None, operation)
        masks = np.empty((1, WIDTH), dtype=np.int64)
        pending = None
        for block in BLOCKS:
            first, count = block
            span = slice(first, first + count)
            packed, masks[:, span] = coefficient._project_and_mask(
                query, seal, native, context, keys, path, weights[span], pack_owned=packing.pack_lwes_owned,
            )
            body = coefficient.save_frame(packed, path / "reply", coefficient.CIPHERTEXT_BYTES)
            del packed
            wire = encode_frame(_decode_header(block, operation), body)
            if fault == "missing" and block == BLOCKS[-1]:
                return
            if fault == "swapped" and block == BLOCKS[-2]:
                pending = wire
                continue
            peer.send_bytes(wire)
            if pending is not None:
                peer.send_bytes(pending)
                return
        if not peer.poll(linear.TIMEOUT) or peer.recv_bytes(1) != b"\x01":
            raise RuntimeError("client did not accept the Q cohort")
        if radix_product is not None:
            _require_radix_q_end(peer)
            _close_radix_q_send(peer)
        rotated = (masks if operation is not None else linear._rotate_codes(masks, *rotation)).astype(linear.SHARE_DTYPE)
        if consume is None:
            terminal.send_bytes(rotated.tobytes())
        elif radix_product is not None:
            return _complete_radix_query_reply(consume, rotated)
        else:
            return consume(rotated)


def _decode_client(peer, terminal, inputs, rotation, bias_codes, fault, *, consume=None, operation=None,
                   radix_product=None, radix_join=None):
    from tenseal import sealapi as seal

    if radix_product is not None:
        if operation is not None:
            raise ValueError("radix Q derives its own block operation")
        operation = radix_product.query_operation(radix_join)
        if inputs.shape != (WIDTH,) or inputs.dtype != np.int8 or np.any(inputs == -128):
            raise ValueError("invalid supervised radix Q activation plane")
    if operation is not None and (terminal is not None or consume is None):
        raise ValueError("raw Q BFV requires a role-local client sink")
    with peer, terminal if terminal is not None else nullcontext(), TemporaryDirectory(prefix="bumblebee-q-client-") as scratch:
        path = Path(scratch)
        parameters = seal.EncryptionParameters(seal.SCHEME_TYPE.BFV)
        parameters.set_poly_modulus_degree(packing.DEGREE)
        parameters.set_coeff_modulus(seal.CoeffModulus.Create(packing.DEGREE, list(coefficient.COEFFICIENT_BITS)))
        parameters.set_plain_modulus(MODULUS)
        context = coefficient._context(seal, parameters)
        keygen = seal.KeyGenerator(context)
        public, keys = seal.PublicKey(), seal.GaloisKeys()
        keygen.create_public_key(public)
        keygen.create_galois_keys(list(coefficient.GALOIS_ELEMENTS), keys)
        query = seal.Ciphertext()
        seal.Encryptor(context, public).encrypt(coefficient._polynomial(seal, inputs), query)
        for owner, name, size in (
            (parameters, "params", coefficient.PARAMS_BYTES),
            (keys, "keys", coefficient.GALOIS_BYTES),
        ):
            peer.send_bytes(coefficient.save_frame(owner, path / name, size))
        body = coefficient.save_frame(query, path / "query", coefficient.CIPHERTEXT_BYTES)
        del query
        peer.send_bytes(encode_frame(_decode_header(None, operation), body))
        try:
            replies = _decode_replies(lambda: coefficient._receive(peer, coefficient.CIPHERTEXT_BYTES), operation)
        except (EOFError, FrameError) as exc:
            if (fault == "missing" and isinstance(exc, EOFError) and str(exc).endswith(f"lane {BLOCKS[-1][0]}")
                    or fault == "swapped" and isinstance(exc, FrameError) and str(exc).endswith(str(BLOCKS[-2]))):
                return
            raise
        if fault:
            raise RuntimeError("invalid Q cohort was accepted")
        shares = np.empty((1, WIDTH), dtype=np.int64)
        decryptor = seal.Decryptor(context, keygen.secret_key())
        noise = []
        for (first, count), payload in zip(BLOCKS, replies, strict=True):
            shares[:, first:first + count], budget = coefficient._decrypt_coefficients(
                payload, seal, context, decryptor, path, count,
            )
            noise.append(budget)
        if operation is not None and min(noise) <= 0:
            raise RuntimeError("generated wide Q BFV reply exhausted its noise budget")
        rotated = (shares if operation is not None else
                   linear._rotate_codes((shares + bias_codes) % MODULUS, *rotation)).astype(linear.SHARE_DTYPE)
        peer.send_bytes(b"\x01")
        if radix_product is not None:
            _close_radix_q_send(peer)
            _require_radix_q_end(peer)
        if consume is None:
            terminal.send_bytes(NOISE.pack(*noise) + rotated.tobytes())
        else:
            if radix_product is not None:
                return _complete_radix_query_reply(consume, rotated, tuple(noise))
            if operation is not None:
                return consume(rotated, tuple(noise))
            return consume(rotated)


def _close_radix_q_send(peer):
    # The existing duplex multiprocessing Pipe uses a socketpair.
    endpoint = socket.socket(fileno=peer.fileno())
    try:
        endpoint.shutdown(socket.SHUT_WR)
    finally:
        endpoint.detach()


def _require_radix_q_end(peer):
    if not peer.poll(linear.TIMEOUT):
        raise TimeoutError("radix Q product did not retire")
    try:
        peer.recv_bytes(1)
    except EOFError:
        return
    except OSError as exc:
        raise ValueError("late radix Q block") from exc
    raise ValueError("late radix Q block")


@pytest.fixture
def radix_q_delivery():
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_trained_key as key
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    rows, gamma, ((matrix, bias), (k_matrix, k_bias)) = precision._fixture()
    book = wide.codebook("radix255", gamma)
    weights = precision._radix_weights(matrix)
    k_weights = precision._radix_weights(k_matrix)
    identity = b"p" * 32, b"s" * 32, b"r" * 32
    projection, _, _ = wide.admit_radix(*identity, weights, bias, key.SCHEDULE[-1], book, heads=HEADS)
    keys = tuple(wide.admit_radix(*identity, k_weights, k_bias, step, book, heads=key.HEADS)[0]
                 for step in key.SCHEDULE)
    digits = tuple(wide._freeze_array(plane) for plane in book.encode(rows[-1:]))
    from examples.benchmarks.qwen_bumblebee_share_handoff import WideQueryPlan

    return WideQueryPlan(keys, projection, len(keys)), weights, digits


@pytest.mark.parametrize("fault", ["missing", "swapped", "replay", "late", None])
def test_generated_radix_q_product_framing(fault, radix_q_delivery):
    join, _, _ = radix_q_delivery
    products = join.projection.bfv_products()
    operations = tuple(product.query_operation(b"j" * 32) for product in products)
    assert len(set(operations)) == 4
    assert products[-1].query_operation(b"k" * 32) != operations[-1]
    assert _radix_q_wire_quote(products, b"j" * 32) > 4 * WIDE_FRAME_BYTES
    payload = bytes(coefficient.CIPHERTEXT_BYTES)
    wires = [encode_frame(_decode_header(block, operations[-1]), payload) for block in BLOCKS]
    if fault == "missing":
        def missing():
            if not wires:
                raise EOFError
            return wires.pop(0)

        wires.pop()
        with pytest.raises(EOFError, match="missing"):
            _decode_replies(missing, operations[-1])
    elif fault in ("swapped", "replay"):
        if fault == "swapped":
            wires[-2], wires[-1] = wires[-1], wires[-2]
        else:
            wires[-1] = encode_frame(_decode_header(BLOCKS[-1], operations[-2]), payload)
        with pytest.raises(FrameError, match="lane interval"):
            _decode_replies(iter(wires).__next__, operations[-1])
    else:
        assert _decode_replies(iter(wires).__next__, operations[-1]) == [payload] * 4
        reader, writer = multiprocessing.Pipe()
        with reader, writer:
            if fault == "late":
                writer.send_bytes(b"x")
                with pytest.raises(ValueError, match="late radix Q"):
                    _require_radix_q_end(reader)
            else:
                _close_radix_q_send(writer)
                _require_radix_q_end(reader)


def _radix_q_wire_quote(products, join):
    # Small multiprocessing Connection messages use a four-byte length.
    setup_and_ack = coefficient.PARAMS_BYTES + coefficient.GALOIS_BYTES + 1 + 3 * 4
    return sum(
        setup_and_ack + sum(
            4 + coefficient.CIPHERTEXT_BYTES + len(encode_frame(_decode_header(block, operation)))
            for block in (None, *BLOCKS)
        )
        for operation in (product.query_operation(join) for product in products)
    )


async def _deliver_radix_query(join, weights, digits, sinks, resources):
    """Use one bounded duplex cohort per product; each share goes straight to its sink."""
    from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection, validate_radix_activation_planes

    if type(join.projection) is not RadixProjection:
        raise ValueError("invalid supervised radix Q projection")
    validate_radix_activation_planes(digits)
    join.projection.bfv_weight_planes(weights)
    products = join.projection.bfv_products()
    operation = join.operation()
    noise, sent = [], [0, 0]

    class CountedPeer:
        def __init__(self, peer, role):
            self.peer, self.role = peer, role

        def __getattr__(self, name):
            return getattr(self.peer, name)

        def __enter__(self):
            self.peer.__enter__()
            return self

        def __exit__(self, *exc):
            return self.peer.__exit__(*exc)

        def send_bytes(self, body):
            self.peer.send_bytes(body)
            sent[self.role] += 4 + len(body)
    for i, product in enumerate(products):
        resources.check()
        consume_client, consume_provider = sinks(product)

        def client_sink(raw, budgets):
            noise.extend(budgets)
            return consume_client(raw)

        client, provider = multiprocessing.Pipe()
        with client, provider:
            result = await asyncio.gather(
                asyncio.to_thread(_decode_client, CountedPeer(client, 0), None,
                                  _radix_query_input(digits, product), None, None, None,
                                  consume=client_sink, radix_product=product, radix_join=operation),
                asyncio.to_thread(_decode_provider, CountedPeer(provider, 1), None, weights, None, None,
                                  consume=consume_provider, radix_product=product, radix_join=operation),
                return_exceptions=True,
            )
        for value in result:
            if isinstance(value, BaseException):
                raise value
        if (len(noise) != (i + 1) * len(BLOCKS) or min(noise) <= 0
                or (i < len(products) - 1 and result != [None, None])):
            raise ValueError("incomplete or premature radix Q projection")
    resources.check()
    wire = sum(sent)
    return result, tuple(noise), wire


@pytest.mark.parametrize("late", [False, True])
def test_generated_radix_q_staged_delivery(monkeypatch, radix_q_delivery, late):
    from types import SimpleNamespace
    import sys

    join, weights, digits = radix_q_delivery
    products = join.projection.bfv_products()
    delivered = [[], []]
    source = np.zeros((1, WIDTH), dtype=linear.SHARE_DTYPE)

    def sink(product, role):
        def consume(raw):
            assert raw is source
            delivered[role].append(product.operation())
            return role if product == products[-1] else None
        return consume

    def client(peer, terminal, plane, rotation, bias, fault, *, consume, radix_product, radix_join):
        assert plane is digits[radix_product.digits[0]]
        if late and radix_product == products[-1]:
            raise ValueError("late radix Q block")
        peer.send_bytes(b"ack")
        return consume(source, (21,) * len(BLOCKS))

    def provider(peer, terminal, public, rotation, fault, *, consume, radix_product, radix_join):
        assert public is weights and radix_join == join.operation()
        if late and radix_product == products[-1]:
            raise EOFError("radix Q cohort refused")
        return consume(source)

    monkeypatch.setattr(sys.modules[__name__], "_decode_client", client)
    monkeypatch.setattr(sys.modules[__name__], "_decode_provider", provider)
    run = _deliver_radix_query(join, weights, digits, lambda p: (sink(p, 0), sink(p, 1)),
                               SimpleNamespace(check=lambda: None))
    if late:
        with pytest.raises(ValueError, match="late radix Q block"):
            asyncio.run(run)
    else:
        results, noise, wire = asyncio.run(run)
        assert results == [0, 1] and noise == (21,) * 16
        assert wire == 4 * (4 + len(b"ack"))
    assert delivered[0] == delivered[1] == [product.operation() for product in products[:3 if late else 4]]


def _scalar_decode(inputs, weights, scales, activation_scale, bias, bits):
    dots = [sum(a * w for a, w in zip(inputs.tolist(), row, strict=True))
            for row in weights.tolist()]
    biased = [dot + round(Fraction(float(b)) / (Fraction(float(activation_scale)) * Fraction(float(scale))))
              for dot, b, scale in zip(dots, bias, scales, strict=True)]
    output = []
    for channel in range(WIDTH):
        head, lane = divmod(channel, DIM)
        mate = head * DIM + (lane + DIM // 2) % DIM
        angle = DECODE / linear.QWEN_THETA ** ((lane % (DIM // 2)) / (DIM // 2))
        scale = max(float(scales[channel]), float(scales[mate]))
        diagonal = round(math.cos(angle) * float(scales[channel]) / scale * (1 << bits))
        sign = -1 if lane < DIM // 2 else 1
        cross = round(sign * math.sin(angle) * float(scales[mate]) / scale * (1 << bits))
        output.append(diagonal * biased[channel] + cross * biased[mate])
    return np.asarray(output, dtype=np.int64)


@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_NATIVE_Q") != "1", reason="opt-in generated native BFV Q")
@pytest.mark.parametrize("fault", [None, "missing", "swapped"])
def test_live_generated_q_decode_owned_blocks(generated_query, fault, record_property):
    inputs, weights, scales, activation, bias = generated_query
    rotation, bits, bias_codes, bounds, _ = _plan(weights, scales, activation[-1:], bias, (DECODE,))
    spawn = multiprocessing.get_context("spawn")
    client, provider = spawn.Pipe()
    client_output, client_sink = spawn.Pipe(duplex=False)
    provider_output, provider_sink = spawn.Pipe(duplex=False)
    roles = (
        spawn.Process(target=_decode_provider, args=(provider, provider_sink, weights, rotation, fault)),
        spawn.Process(target=_decode_client, args=(client, client_sink, inputs[-1], rotation, bias_codes, fault)),
    )
    start = monotonic()
    deadline = start + linear.TIMEOUT
    started = []
    try:
        for role in roles:
            role.start()
            started.append(role)
        for endpoint in (client, provider, client_sink, provider_sink):
            endpoint.close()
        for role in roles:
            role.join(max(0, deadline - monotonic()))
        assert [role.exitcode for role in roles] == [0, 0]
        record_property("role_wall_seconds", monotonic() - start)
        if fault:
            for output in (client_output, provider_output):
                with pytest.raises(EOFError):
                    output.recv_bytes(ROLE_BYTES + NOISE.size)
            return
        client_result = client_output.recv_bytes(ROLE_BYTES + NOISE.size)
        provider_result = provider_output.recv_bytes(ROLE_BYTES)
        assert len(client_result) == ROLE_BYTES + NOISE.size and len(provider_result) == ROLE_BYTES
        noise_budgets = NOISE.unpack_from(client_result)
        assert all(budget > 0 for budget in noise_budgets)
        record_property("reply_noise_bits", ",".join(map(str, noise_budgets)))
        record_property("query_and_reply_frame_bytes", sum(WIRE_BYTES.values()))
        left = np.frombuffer(client_result, dtype=linear.SHARE_DTYPE, offset=NOISE.size).astype(np.int64)
        right = np.frombuffer(provider_result, dtype=linear.SHARE_DTYPE)
        assert np.all(left < MODULUS) and np.all(right < MODULUS)
        opened = (left + right) % MODULUS
        opened[opened > MODULUS // 2] -= MODULUS
        expected = _scalar_decode(inputs[-1], weights, scales, activation[-1], bias, bits)
        assert np.all(np.abs(expected) <= bounds[0])
        np.testing.assert_array_equal(opened, expected)
    finally:
        for role in started:
            if role.is_alive():
                role.kill()
            role.join()
            role.close()
        for endpoint in (client, provider, client_sink, provider_sink, client_output, provider_output):
            endpoint.close()
