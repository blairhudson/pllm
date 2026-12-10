"""Generated residual block framing, packing and terminal addition."""

import io
import json
import struct
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from weakref import ref

import numpy as np
import pytest

from pllm.runtime import ckks_diagonal_chain as chain, ckks_provider as provider, ckks_reference as ckks
from pllm.runtime.framing import Frame, decode_frame, encode_frame


@pytest.mark.parametrize("ordinal", [0, 1])
def test_pack_original_second_block_and_zero_every_other_lane(ordinal):
    rows, _ = chain.SHAPES[ordinal]
    inputs = np.arange(rows * 128, dtype=float).reshape(rows, 128)
    shape = (64, chain.POSITIONS, chain.ROWS)
    client = SimpleNamespace(encoder=SimpleNamespace(slot_count=lambda: 2 * np.prod(shape)))
    expected = np.zeros(shape)
    expected[:, 0, :rows] = inputs[:, 64:128].T
    np.testing.assert_array_equal(
        np.asarray(chain._packed_residual(client, inputs, rows)).reshape(2, *shape),
        np.stack([expected, expected]),
    )
    with pytest.raises(ValueError, match="fixed CKKS residual block"):
        chain._packed_residual(client, inputs[:, 64:], rows)


@pytest.mark.parametrize("fault", [
    "missing", "foreign-session", "foreign-binding", "foreign-request", "foreign-phase",
    "wrong-offset", "wrong-role", "wrong-rows", "padding", "overrun",
])
def test_provider_rejects_bad_residual_before_ciphertext_import(fault, monkeypatch, tmp_path):
    session, binding = b"s" * 32, b"b" * 32
    capacity = 16
    main = ckks._header(session, binding, 0, 0) + b"q" * capacity * 3
    ciphertext = struct.pack("<Q", 2) + b"ct" + b"\x00" * 6
    full = chain.with_residual(session, binding, 0, main, ciphertext)
    if fault == "missing":
        full = main
    elif fault == "foreign-session":
        full = chain.with_residual(b"t" * 32, binding, 0, main, ciphertext)
    elif fault == "foreign-binding":
        full = chain.with_residual(session, b"c" * 32, 0, main, ciphertext)
    elif fault == "foreign-request":
        full = full[:len(main) - 1] + b"x" + full[len(main):]
    elif fault == "foreign-phase":
        full = chain.with_residual(session, binding, 1, main, ciphertext)
    elif fault in ("wrong-offset", "wrong-role", "wrong-rows"):
        index = len(main) + {"wrong-role": 0, "wrong-rows": 16, "wrong-offset": 18}[fault]
        full = full[:index] + b"\xff" + full[index + 1:]
    elif fault == "padding":
        full = chain.with_residual(session, binding, 0, main, ciphertext[:-1] + b"\x01")
    else:
        full += b"\x00"

    frames = iter([
        Frame({"operator": provider.RESIDUAL_DIAGONAL_ATTENTION, "width": chain.POSITIONS,
               "queries": 2, "session": session, "binding": binding}),
        Frame({"operation": "evaluate"}, full),
    ])
    caps = []

    def receive(_channel, *, max_header, max_payload):
        caps.append(max_payload)
        return next(frames)

    receiver = SimpleNamespace(alive=True, next_ordinal=0, evaluate=Mock(), load_input=Mock())
    monkeypatch.setitem(sys.modules, "_sealapi_cpp", object())
    monkeypatch.setattr(provider, "recv_frame", receive)
    monkeypatch.setattr(ckks, "import_provider", lambda *_: receiver)
    monkeypatch.setattr(ckks, "_parameters", lambda *_, **__: {
        "parameters": {"degree": 8, "ciphertext_frame_bytes": capacity},
    })
    with pytest.raises(ValueError, match="invalid CKKS attention frame length|CKKS residual|invalid bounded SEAL frame"):
        provider._serve(Mock(), tmp_path)
    assert caps == [0, len(main) + chain.RESIDUAL_HEADER_BYTES + capacity]
    receiver.evaluate.assert_not_called()
    receiver.load_input.assert_not_called()


def test_residual_frame_returns_a_view_after_binding():
    main, session, binding = b"request", b"s" * 32, b"b" * 32
    ciphertext = struct.pack("<Q", 2) + b"ct\x00"
    full = chain.with_residual(session, binding, 1, main, ciphertext)
    view = chain.checked_residual(session, binding, 1, main, memoryview(full)[len(main):], len(ciphertext))
    assert view == ciphertext and view.obj is full


def test_residual_add_refuses_wrong_projection_depth_before_import():
    load = Mock()
    arithmetic = SimpleNamespace(level=lambda _: 1, add_downswitched=Mock())
    with pytest.raises(ValueError, match="level-zero projection"):
        chain.add_residual(arithmetic, object(), load)
    load.assert_not_called()
    arithmetic.add_downswitched.assert_not_called()


@pytest.mark.he
def test_invalid_serialized_residual_retires_after_projection(monkeypatch, tmp_path):
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm import _native

    # A small real SEAL context suffices to test the provider's ordering and
    # teardown; the six-arm oracle exercises the full projection schedule.
    client, setup, _ = ckks.setup_client(
        seal, _native, tmp_path, depth=1, rotation_steps=(), relinearization=True,
        live_ciphertexts=8, queries=2, binding=b"b" * 32,
    )
    decryptor = Mock(wraps=client.decryptor)
    client.decryptor = decryptor
    capacity = client.parameters["ciphertext_frame_bytes"]
    query = client.request([0.25])
    operand = client.encrypt_frame([0.5])
    anchor = client.encrypt_frame([0.25])
    main = query + operand * 2 + anchor
    # Valid outer length and padding; native header cannot be deserialized.
    invalid = struct.pack("<Q", 16) + bytes(capacity - 8)
    full = chain.with_residual(client.session, client.binding, 0, main, invalid)
    next_query = ckks._header(client.session, client.binding, 1, 0) + query[ckks.HEADER_BYTES:]
    continuation = chain.with_residual(
        client.session, client.binding, 1, next_query + operand * 2, operand,
    )
    next_frame = encode_frame({"operation": "evaluate"}, continuation)
    incoming = io.BytesIO(b"".join([
        encode_frame({
            "operator": provider.RESIDUAL_RESIDENT_ATTENTION, "width": chain.POSITIONS,
            "queries": 2, "session": client.session, "binding": client.binding,
        }),
        *(encode_frame({"key": name}, frame) for name, frame in setup.items()),
        encode_frame({"operation": "evaluate"}, full),
        next_frame,
    ]))
    channel = MagicMock()
    channel.__enter__.return_value = channel
    channel.recv = incoming.read
    replies = []
    resources = []
    events = []
    failures = []
    load_input, retire = ckks.Provider.load_input, ckks.Provider.retire
    negate = ckks.Arithmetic.negate

    def track_negated_anchor(arithmetic, ciphertext):
        anchor = negate(arithmetic, ciphertext)
        resources.append(ref(anchor))
        return anchor

    def project(arithmetic, query, key, value, *, ordinal, nexus, projected, base_correction):
        assert ordinal == 0 and projected and not nexus and base_correction == 1.0
        result = ckks.packed_diagonal_linear(arithmetic, value, ((0, 0.5),))
        assert arithmetic.level(result) == 0
        resources.extend((ref(key), ref(result)))
        events.append("projection")
        return result

    def load(receiver, frame):
        if frame == invalid:
            try:
                return load_input(receiver, frame)
            except RuntimeError as error:
                assert str(error) == "I/O error: input stream ended unexpectedly"
                events.append("late load refused")
                raise
        ciphertext = load_input(receiver, frame)
        resources.append(ref(ciphertext))
        return ciphertext

    def retire_and_check(receiver):
        failures.append(str(sys.exception()))
        retire(receiver)
        assert not receiver.alive and receiver.remaining == receiver.reply_bytes == 0
        assert receiver.next_ordinal == 1
        assert receiver.arithmetic.counts["modulus_switches"] == 0
        assert not (receiver.directory / "request").exists()
        unreachable = Mock()
        for request in (query, next_query):
            with pytest.raises(ValueError, match="session is retired"):
                receiver.evaluate(request, unreachable)
        unreachable.assert_not_called()
        resources.append(ref(receiver.arithmetic))
        events.append("retired")

    def send(data):
        frame = decode_frame(data)
        if frame.header == {"status": "failed"}:
            assert all(resource() is None for resource in resources)
            events.append("released")
        replies.append(frame)

    channel.sendall.side_effect = send
    monkeypatch.setattr(provider, "socket", SimpleNamespace(socket=lambda **_: channel))
    monkeypatch.setattr(ckks, "_parameters", lambda *_, **__: {"parameters": client.parameters})
    monkeypatch.setattr(ckks.Provider, "load_input", load)
    monkeypatch.setattr(ckks.Provider, "retire", retire_and_check)
    monkeypatch.setattr(ckks.Arithmetic, "negate", track_negated_anchor)
    monkeypatch.setattr(chain, "evaluate", project)
    try:
        assert provider._main(-1) == 1
        assert events == ["projection", "late load refused", "retired", "released"], failures
        assert replies == [Frame({"status": "ready"}), Frame({"status": "failed"})]
        channel.__exit__.assert_called_once_with(None, None, None)
        assert incoming.read() == next_frame
        decryptor.decrypt.assert_not_called()
    finally:
        client.retire()


def test_residual_capacity_is_charged_before_key_generation():
    budget = 2 << 30
    p = {"degree": 32768, "ciphertext_frame_bytes": 7868416, "allocation_bytes_estimate": budget}
    native = SimpleNamespace(ckks_attention_parameters=lambda: json.dumps({"parameters": p}))
    options = provider._options(provider.RESIDUAL_NEXUS_ATTENTION, chain.POSITIONS, len(chain.SHAPES))
    options.update(relinearization=True, queries=len(chain.SHAPES), binding=b"b" * 32)
    with pytest.raises(ValueError, match="exceeds the admitted attention allocation estimate"):
        ckks._parameters(native, **options)

    p["allocation_bytes_estimate"] -= 55_079_119
    with pytest.raises(ValueError, match="exceeds the admitted attention allocation estimate"):
        ckks._parameters(native, **options)
    p["allocation_bytes_estimate"] -= 1
    assert ckks._parameters(native, **options)["parameters"]["allocation_bytes_estimate"] == budget
    options["attention_residual"] = False
    assert ckks._parameters(native, **options)["parameters"] == p


def test_shared_downswitch_refuses_scale_or_upward_transition():
    arithmetic = SimpleNamespace(level=lambda x: x.level, switch=Mock(), add=Mock())
    target = SimpleNamespace(level=1, scale=2**40)
    for operand in (SimpleNamespace(level=1, scale=2**39), SimpleNamespace(level=0, scale=2**40)):
        with pytest.raises(ValueError, match="cannot switch down"):
            ckks.Arithmetic.add_downswitched(arithmetic, target, operand)
    arithmetic.switch.assert_not_called()
    arithmetic.add.assert_not_called()
