"""Generated residual block framing, packing and terminal addition."""

import json
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pllm.runtime import ckks_diagonal_chain as chain, ckks_provider as provider, ckks_reference as ckks
from pllm.runtime.framing import Frame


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


def test_residual_capacity_is_charged_before_key_generation():
    budget = 2 << 30
    p = {"degree": 32768, "ciphertext_frame_bytes": 7868416, "allocation_bytes_estimate": budget}
    native = SimpleNamespace(ckks_attention_parameters=lambda: json.dumps({"parameters": p}))
    options = provider._options(provider.RESIDUAL_NEXUS_ATTENTION, chain.POSITIONS, len(chain.SHAPES))
    options.update(relinearization=True, queries=len(chain.SHAPES), binding=b"b" * 32)
    with pytest.raises(ValueError, match="exceeds the admitted attention allocation estimate"):
        ckks._parameters(native, **options)

    p["allocation_bytes_estimate"] -= 40_399_056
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
