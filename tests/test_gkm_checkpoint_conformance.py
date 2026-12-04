"""Independent complete-state GKM conformance, generated and opt-in offline Qwen.

Legacy opt-in: PLLM_RUN_GKM_CHECKPOINT=1. Corrected Hello opt-in separately:
PLLM_RUN_GKM_CORRECTED_PROMPT=1. Canonical conformance separately:
PLLM_RUN_GKM_CANONICAL_CONFORMANCE=1. All new canonical definitions are unrun;
cached-source/native execution requires separate explicit permission.
Use ordinary HF_HUB_CACHE to select existing
cache location. No downloads, wheel builds, or benchmark driver needed.
Use pytest --basetemp=target/gkm-conformance for temporary source/role files.
"""

import copy
import gc
import hashlib
import json
import math
import os
import struct
import threading
import time
import weakref
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from huggingface_hub.constants import HF_HUB_CACHE
from pllm.runtime import benchmark_memory as memory

from gkm_decoder_oracle import (
    AdmittedTensors, ArrayTensors, CONTRACTION_COLUMNS, INPUT_BOUND, ROW_BLOCK, SelectionCommitments,
    assert_complete_result, clear_decoder, corrected_prompt_workspace_estimate,
    encode_activation_q11, encode_weight_q11, exact_contract,
)
from test_delegated_decoder import clear_oracle, config, fixture


PIN = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Hello world"
OUTPUTS = 2
CORRECTED_MEMORY_CAP = 10 * memory.GiB


class _CorrectedPromptDeadline:
    """One cooperative 450s work budget, not a hard completion bound.

    Nominal 150s cleanup headroom below a 600s tool limit is not guaranteed:
    synchronous native/BLAS, hashing and cleanup cannot be preempted here.
    """
    def __init__(self):
        self.expires = time.monotonic() + 450

    def remaining(self):
        remaining = self.expires - time.monotonic()
        if remaining <= 0:
            raise memory.BenchmarkMemoryError("corrected prompt cooperative deadline expired")
        return remaining


def _corrected_prompt_watchdog(report, abort, deadline):
    original = memory.MemoryWatchdog

    class CorrectedPromptWatchdog(original):
        def check(self):
            deadline.remaining()
            super().check()

    return CorrectedPromptWatchdog(report, abort)


def _corrected_prompt_abort(stopped, clients):
    def abort(reason):
        stopped.set()
        for client in clients:
            active = client._core._active
            if active is not None:
                active.cancel()
    return abort


def _corrected_prompt_discover(client, experiment, source, check):
    check()
    listed, = client.models.list()["data"]
    check()
    assert listed["id"] == experiment.resolve().model
    for attribute in ("checkpoint_digest", "source_lock_digest", "tokenizer_digest"):
        assert listed["runtime"][attribute] == getattr(source, attribute)


def _corrected_prompt_dispatch(client, adapter, deadline):
    """Refresh the supported core timeout at the actual adapter boundary."""
    if adapter == "sdk":
        client._core.timeout = deadline.remaining()
        response = client.responses.create(input="Hello", max_output_tokens=OUTPUTS)
        deadline.remaining()
        return response, response.to_dict()
    from fastapi.testclient import TestClient
    from pllm.runtime.sidecar import create_sidecar_app

    assert adapter == "sidecar"
    app = create_sidecar_app(client=client, local_api_key="corrected-audit")
    with TestClient(app) as http:
        client._core.timeout = deadline.remaining()
        response = http.post("/v1/responses",
            headers={"Authorization": "Bearer corrected-audit"},
            json={"model": client._core.default_model, "input": "Hello",
                  "max_output_tokens": OUTPUTS, "temperature": 0})
    assert response.status_code == 200, response.text
    deadline.remaining()
    return response, response.json()


def _decode_source_words(encoded, dtype):
    """Finite source words, independent of NumPy float16/BF16 casts and runtime readers."""
    size = 4 if dtype == "F32" else 2
    assert dtype in {"F32", "F16", "BF16"} and len(encoded) % size == 0
    values = []
    for offset in range(0, len(encoded), size):
        word = int.from_bytes(encoded[offset:offset + size], "little")
        if dtype == "F16":
            sign, exponent, fraction = word >> 15, (word >> 10) & 31, word & 1023
            if exponent == 31:
                raise ValueError("oracle requires finite source words")
            value = (math.ldexp(fraction, -24) if exponent == 0 else
                     math.ldexp(1024 + fraction, exponent - 25))
            value = -value if sign else value  # Preserve negative zero.
        else:
            bits = word << 16 if dtype == "BF16" else word
            value, = struct.unpack("<f", bits.to_bytes(4, "little"))
            if not math.isfinite(value):
                raise ValueError("oracle requires finite source words")
        values.append(value)
    result = np.array(values, dtype="<f4")
    result.setflags(write=False)
    return result


@pytest.mark.parametrize("dtype,words,expected", [
    ("F16", (0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x3c01, 0xbc01),
     (0.0, -0.0, 2**-24, 1023 * 2**-24, 2**-14, 1.0, 1 + 2**-10, -1 - 2**-10)),
    ("BF16", (0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x3f80, 0x3f81, 0xbf81),
     (0.0, -0.0, 2**-133, 127 * 2**-133, 2**-126, 1.0, 1 + 2**-7, -1 - 2**-7)),
    ("F32", (0x00000000, 0x80000000, 0x00000001, 0x007fffff, 0x00800000,
             0x3f800000, 0x3f800001, 0xbf800001),
     (0.0, -0.0, 2**-149, (2**23 - 1) * 2**-149, 2**-126,
      1.0, 1 + 2**-23, -1 - 2**-23)),
])
def test_independent_source_word_decoder_fixed_constants(dtype, words, expected):
    size = 4 if dtype == "F32" else 2
    decoded = _decode_source_words(b"".join(word.to_bytes(size, "little") for word in words), dtype)
    assert decoded.tobytes() == np.array(expected, dtype="<f4").tobytes()
    assert not decoded.flags.writeable and np.signbit(decoded[1])
    nonfinite = {"F16": (0x7c00, 0xfc00, 0x7e01),
                 "BF16": (0x7f80, 0xff80, 0x7fc1),
                 "F32": (0x7f800000, 0xff800000, 0x7fc00001)}
    for word in nonfinite[dtype]:
        with pytest.raises(ValueError, match="finite source words"):
            _decode_source_words(word.to_bytes(size, "little"), dtype)


def python_contract(inputs, weights):
    return np.array([
        [sum(int(x) * int(w) for x, w in zip(row, weight, strict=True))
         for weight in weights] for row in inputs
    ], dtype=np.int64)


def test_q11_nearest_even_original_float32_and_signed_i16_edges():
    scaled = np.array([
        -32768.5, -32768, -32767.5, -2.5, -1.5, -0.5, -0.0,
        0.0, 0.5, 1.5, 2.5, 32766.5, 32767,
    ], dtype=np.float32)
    values = scaled / np.float32(2048)
    expected = np.array([round(float(value) * 2048) for value in values], dtype=np.int16)
    np.testing.assert_array_equal(encode_weight_q11(values), expected)
    for bad in (32767.5 / 2048, -32769 / 2048, np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError):
            encode_weight_q11(np.array([bad], dtype=np.float32))
    with pytest.raises(ValueError, match="original float32"):
        encode_weight_q11(np.array([1.0], dtype=np.float64))


def test_activation_q11_full_domain_ties_and_original_float32_boundary():
    values = np.array([
        -2**20, 2**20, -16.5, 16.5, -2.5 / 2048, -1.5 / 2048,
        -0.5 / 2048, -0.0, 0.0, 0.5 / 2048, 1.5 / 2048, 2.5 / 2048,
    ], dtype=np.float32)
    expected = np.array([round(float(value) * 2048) for value in values], dtype=np.int64)
    actual = encode_activation_q11(values)
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[:2], [-INPUT_BOUND, INPUT_BOUND])
    # Float32 source rounding matters: binary64 values just outside the bound
    # round back to the legal endpoint in binary32, but must not enter as f64.
    for sign in (-1, 1):
        outside64 = sign * (float(2**20) + 0.01)
        assert abs(round(outside64 * 2048)) > INPUT_BOUND
        source32 = np.float32(outside64)
        assert int(encode_activation_q11(np.array([source32]))[0]) == sign * INPUT_BOUND
        with pytest.raises(ValueError, match="original float32"):
            encode_activation_q11(np.array([outside64], dtype=np.float64))
        outside32 = np.nextafter(source32, np.float32(sign * np.inf))
        with pytest.raises(ValueError, match="activation bound"):
            encode_activation_q11(np.array([outside32]))
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite original float32"):
            encode_activation_q11(np.array([bad], dtype=np.float32))
    # Weight and activation contracts intentionally differ.
    assert int(encode_activation_q11(np.array([16.5], dtype=np.float32))[0]) == 33792
    with pytest.raises(ValueError, match="signed i16"):
        encode_weight_q11(np.array([16.5], dtype=np.float32))


@pytest.mark.parametrize("columns", [1, 7, 127, 128, 129, 255, 256, 257, 2048, 8960, 16384])
def test_certified_contractions_match_python_int_with_full_input_and_weight_extremes(columns):
    rng = np.random.default_rng(718)
    inputs = rng.integers(-INPUT_BOUND, INPUT_BOUND + 1, (3, columns), dtype=np.int64)
    weights = rng.integers(-32768, 32768, (5, columns), dtype=np.int16)
    inputs[0] = -INPUT_BOUND
    inputs[1] = INPUT_BOUND
    weights[0] = -32768
    weights[1] = np.resize(np.array([-32768, 32767], dtype=np.int16), columns)
    expected = python_contract(inputs, weights)
    np.testing.assert_array_equal(exact_contract(inputs, weights), expected)
    np.testing.assert_array_equal(exact_contract(inputs[:, ::-1], weights[:, ::-1]), expected)
    # Negative control: float32 contractions lose integer low bits.
    if columns > 1:
        assert np.any((inputs.astype(np.float32) @ weights.astype(np.float32).T) != expected)


def test_contraction_rejects_uncertified_geometry_and_non_integer_inputs():
    with pytest.raises(ValueError, match="rank-two int64 inputs/i16 weights"):
        exact_contract(np.zeros((1, 2), dtype=np.float32), np.zeros((1, 2), dtype=np.int16))
    # Zero-stride views exercise geometry rejection without allocating big data.
    wide = np.broadcast_to(np.int16(0), (1, (1 << 23) + 1))
    with pytest.raises(ValueError, match="bound exceeded"):
        exact_contract(np.broadcast_to(np.int64(0), wide.shape), wide)
    for code in (-INPUT_BOUND - 1, INPUT_BOUND + 1, np.iinfo(np.int64).min):
        with pytest.raises(ValueError, match="activation bound"):
            exact_contract(np.array([[code]], dtype=np.int64), np.ones((1, 1), dtype=np.int16))


def test_complete_integer_sum_precedes_float32_conversion_across_chunks():
    inputs = np.zeros((1, 257), dtype=np.int64)
    inputs[0, [0, 128, 256]] = [2**24, 1, -(2**24)]
    weights = np.ones((1, 257), dtype=np.int16)
    expected = python_contract(inputs, weights)
    assert expected.item() == 1
    np.testing.assert_array_equal(exact_contract(inputs, weights), expected)
    # Converting exact chunks to f32 before completing the integer contraction
    # loses the middle +1. Complete integer accumulation must retain it.
    wrong = np.zeros((1, 1), dtype=np.float32)
    for start in range(0, 257, CONTRACTION_COLUMNS):
        wrong += python_contract(inputs[:, start:start + CONTRACTION_COLUMNS],
                                 weights[:, start:start + CONTRACTION_COLUMNS]).astype(np.float32)
    assert wrong.item() == 0
    actual = exact_contract(inputs, weights).astype(np.float32) / np.float32(4194304)
    assert actual.item() == 1 / 4194304


def test_chunking_preserves_integer_low_bit_beyond_binary64_exact_sum_boundary():
    inputs = np.full((1, 130), -INPUT_BOUND, dtype=np.int64)
    weights = np.full((1, 130), -32768, dtype=np.int16)
    inputs[0, -1], weights[0, -1] = 1, 1
    expected = python_contract(inputs, weights)
    assert expected.item() == 129 * (1 << 46) + 1
    naive_float64 = inputs.astype(np.float64) @ weights.astype(np.float64).T
    assert int(naive_float64.item()) != expected.item()
    np.testing.assert_array_equal(exact_contract(inputs, weights), expected)
    # Cancellation after a large prefix must also retain a low integer bit.
    inputs = np.concatenate((inputs, -inputs[:, :-1]), axis=1)
    weights = np.concatenate((weights, weights[:, :-1]), axis=1)
    assert python_contract(inputs, weights).item() == 1
    assert exact_contract(inputs, weights).item() == 1


def test_full_input_cancellation_and_checked_int64_overflow_endpoints():
    # Every 128-column f64 chunk reaches the proof's 2**53 absolute-sum bound.
    columns = 1 << 17
    inputs = np.full((1, columns), INPUT_BOUND, dtype=np.int64)
    weights = np.full((1, columns), -32768, dtype=np.int16)
    assert exact_contract(inputs, weights).item() == -(1 << 63)
    with pytest.raises(OverflowError, match="int64 accumulation overflow"):
        exact_contract(-inputs, weights)  # +2**63 cannot be represented.
    with pytest.raises(OverflowError, match="int64 accumulation overflow"):
        exact_contract(np.full((1, columns + 1), INPUT_BOUND, dtype=np.int64),
                       np.full((1, columns + 1), -32768, dtype=np.int16))
    inputs[:, 1::2] *= -1
    assert exact_contract(inputs, weights).item() == 0


def test_generated_decoder_accepts_activation_codes_beyond_i16_with_original_weights():
    from pllm.runtime import delegated_decoder as decoder

    cfg = config()
    _, arrays, _ = fixture(cfg)
    # Final norm is a local float32 coefficient, not a delegated i16 weight.
    # Force head input beyond i16 while keeping all source matrices unchanged.
    arrays["model.norm.weight"][:] = np.float32(64)
    source = {name: value.tobytes() for name, value in arrays.items()}
    expected = clear_oracle(cfg, arrays, (0, 4, 9), 2)
    assert clear_decoder(cfg, arrays, (0, 4, 9), 2, row_block=3) == expected
    for seeded in (False, True):
        result = decoder.execute_gkm_reference(
            cfg, source, (0, 4, 9), decode_steps=2, seeded=seeded)
        assert_complete_result(result, expected)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("forced", [False, True])
def test_generated_complete_tensors_match_python_integer_and_native_oracles(family, tied, forced):
    from pllm.runtime import delegated_decoder as decoder

    cfg = config(family, tied)
    _, arrays, source = fixture(cfg)
    continuation = (6, 2) if forced else None
    expected = clear_oracle(cfg, arrays, (0, 4, 9), 2, decode_tokens=continuation)
    assert clear_decoder(cfg, arrays, (0, 4, 9), 2, decode_tokens=continuation,
                         row_block=3) == expected
    for seeded in (False, True):
        if forced:
            # Public reference is greedy-only; the existing quality seam admits
            # fixed continuation without changing any production API.
            contract = json.loads(decoder.decoder_contract(cfg, input_rows=3, decode_steps=2))
            native = decoder._native._GkmDecoderSession(
                json.dumps(cfg).encode(), 3, 2, source, seeded=seeded)
            result = decoder._execute_verified_window(
                native, contract, (0, 4, 9), decode_tokens=continuation)
        else:
            result = decoder.execute_gkm_reference(
                cfg, source, (0, 4, 9), decode_steps=2, seeded=seeded)
        assert_complete_result(result, expected)
        assert result.executed == (0, 4, 9) + (continuation or result.selected[:-1])
        assert len(result.selected) == 3 and result.position == 5


def test_reference_uses_original_lookup_and_bounded_complete_head_rows():
    cfg = config()
    _, arrays, _ = fixture(cfg)
    reads = []

    class Bounded(ArrayTensors):
        def __getitem__(self, name):
            assert len(self.shapes[name]) == 1, "complete matrix materialized"
            return super().__getitem__(name)

        def read_rows(self, name, begin, end):
            assert end - begin <= 3
            reads.append((name, begin, end))
            return super().read_rows(name, begin, end)

    tensors = Bounded(arrays)
    lookup = tensors.read_rows("model.embed_tokens.weight", 0, 1)
    assert lookup.tobytes() == arrays["model.embed_tokens.weight"][:1].tobytes()
    assert np.signbit(lookup[0, 0])
    assert np.any(lookup != encode_weight_q11(lookup).astype(np.float32) / np.float32(2048))
    assert clear_decoder(cfg, tensors, (0, 4, 9), 2, row_block=3) == clear_oracle(
        cfg, arrays, (0, 4, 9), 2)
    table_rows = {row for name, begin, end in reads if name == "model.embed_tokens.weight"
                  for row in range(begin, end)}
    assert table_rows == set(range(cfg["vocab_size"]))


def test_admitted_reader_exact_values_bounded_frames_and_changed_source(tmp_path, monkeypatch):
    from pllm import Model
    from pllm.runtime import delegated_source
    from test_delegated_source import write_source_fixture

    cfg, _, arrays, _ = write_source_fixture(tmp_path / "source")
    source = delegated_source.admit_source(Model.path(str(tmp_path / "source")),
                                           input_rows=3, decode_steps=2)
    reads, checks = [], []
    original = delegated_source._source_float_frame

    def frame(path, identity, offset, count, dtype):
        assert count * 4 <= 64 << 10
        reads.append((offset, count))
        return original(path, identity, offset, count, dtype)

    monkeypatch.setattr(delegated_source, "_source_float_frame", frame)
    tensors = AdmittedTensors(source, check=lambda: checks.append(True))
    assert not reads  # Construction and lock verification do not decode values.
    tensors.verify_lock()
    assert not reads
    assert clear_decoder(cfg, tensors, (0, 4, 9), 2, row_block=3) == clear_oracle(
        cfg, arrays, (0, 4, 9), 2)
    assert reads and checks
    tensors.verify_lock()
    with pytest.raises(ValueError, match="bounded row reads"):
        tensors["model.embed_tokens.weight"]
    with pytest.raises(ValueError, match="row block"):
        tensors.read_rows("model.embed_tokens.weight", 0, ROW_BLOCK + 1)
    path = source.path / "model.safetensors"
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="changed"):
        tensors.verify_lock()
    with pytest.raises(ValueError, match="changed"):
        tensors.read_rows("model.embed_tokens.weight", 0, 1)


@pytest.mark.parametrize("field", ["logits", "kv", "selected", "executed", "position"])
def test_complete_result_comparison_rejects_every_corrupted_state_owner(field):
    cfg = config()
    _, arrays, _ = fixture(cfg)
    expected = clear_decoder(cfg, arrays, (0, 4, 9), 2)
    result = SimpleNamespace(**dict(zip(
        ("logits", "kv", "selected", "executed", "position"), expected, strict=True)))
    assert_complete_result(result, expected)
    if field == "logits":
        first = bytearray(result.logits[0])
        first[0] ^= 1  # A low bit, not merely greedy text/ID disagreement.
        result.logits = (bytes(first),) + result.logits[1:]
    elif field == "kv":
        shape, key, value = result.kv[0]
        result.kv = ((shape, key, bytes([value[0] ^ 1]) + value[1:]),) + result.kv[1:]
    elif field == "selected":
        result.selected = result.selected[:-1] + ((result.selected[-1] + 1) % cfg["vocab_size"],)
    elif field == "executed":
        result.executed = result.executed[:-1]
    else:
        result.position += 1
    with pytest.raises(AssertionError):
        assert_complete_result(result, expected)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
@pytest.mark.parametrize("tied", [False, True])
def test_single_reference_observer_matches_every_selection_and_releases_tensors(family, tied):
    from test_delegated_state_audit import commit, state_hash

    cfg = config(family, tied)
    contract, arrays, _ = fixture(cfg)
    salt = os.urandom(32)
    observer = SelectionCommitments(salt, max_selections=3)
    references = []

    def observe(logits, caches, token, executed, position):
        references.extend(weakref.ref(array) for cache in caches for array in cache)
        observer(logits, caches, token, executed, position)

    final = clear_decoder(cfg, arrays, (0, 4, 9), 2, selection_observer=observe)
    integer_observer = SelectionCommitments(salt, max_selections=3)
    assert clear_oracle(cfg, arrays, (0, 4, 9), 2,
                        selection_observer=integer_observer) == final
    assert observer.expected_record(contract) == integer_observer.expected_record(contract)
    for step, row in enumerate(observer.selections):
        logits, kv, selected, executed, position = clear_oracle(cfg, arrays, (0, 4, 9), step)
        assert row == {
            "logits_and_active_kv": state_hash(logits[-1], kv, salt),
            "position": position, "executed_token_count": position,
            "cache_lengths": [position] * cfg["num_hidden_layers"],
            "executed_history": commit(executed, salt),
            "selected_token": commit(selected[-1], salt),
            "pending_selected_token": commit(selected[-1], salt),
            "checked_values": (len(logits[-1]) + sum(len(k) + len(v) for _, k, v in kv)) // 4,
        }
    gc.collect()
    assert all(reference() is None for reference in references)
    # Salt protects private values; a fresh cohort cannot reuse commitments.
    other = SelectionCommitments(os.urandom(32), max_selections=3)
    clear_decoder(cfg, arrays, (0, 4, 9), 2, selection_observer=other)
    assert other.selections[0]["executed_history"] != observer.selections[0]["executed_history"]
    with pytest.raises(ValueError, match="selection bound"):
        clear_decoder(cfg, arrays, (0,), 0, selection_observer=observer)


@pytest.mark.parametrize("family", ["qwen2", "qwen3", "llama"])
def test_inprocess_audit_matches_single_reference_observer(family):
    from pllm.runtime import benchmark_response_audit as audit, delegated_decoder as decoder

    cfg = config(family)
    contract, arrays, source = fixture(cfg)
    salt = os.urandom(32)
    observer = SelectionCommitments(salt, max_selections=3)
    expected = clear_decoder(cfg, arrays, (0, 4, 9), 2, selection_observer=observer)
    for seeded in (False, True):
        with audit.response_state_audit(salt, runtime_kind="gkm") as records:
            result = decoder.execute_gkm_reference(cfg, source, (0, 4, 9), decode_steps=2, seeded=seeded)
            assert_complete_result(result, expected)
            assert records == []
        assert records == [observer.expected_record(contract)]


@pytest.mark.parametrize("sharing", ["full", "seeded"])
@pytest.mark.parametrize("execution", [None, "source_stage_batch_v1"])
@pytest.mark.parametrize("stored_dtype", ["F32", "F16", "BF16"])
def test_generated_sdk_accepted_result_matches_bounded_checkpoint_reader(tmp_path, sharing, execution,
                                                                        stored_dtype, record_property):
    _generated_accepted_result_matches_bounded_checkpoint_reader(
        tmp_path, sharing, execution, stored_dtype, record_property, adapter="sdk")


def _generated_accepted_result_matches_bounded_checkpoint_reader(
        tmp_path, sharing, execution, stored_dtype, record_property, *, adapter):
    from pllm import OpenAI
    from pllm.runtime import benchmark_response_audit as audit
    from test_delegated_sdk import active_sessions, experiment_fixture
    from test_delegated_source import write_source_fixture

    experiment, cfg, _ = experiment_fixture(tmp_path, family="qwen3", tied=False, sharing=sharing,
                                           execution=execution,
                                           requests=1 if adapter == "sidecar" else 4)
    root = tmp_path / "source"
    _, _, original, _ = write_source_fixture(root, family="qwen3", tied=False,
                                             stored_dtype=stored_dtype)
    # Fixed rounding ties, signed zero, normal/subnormal boundaries and Q11 ties.
    # Only the generator uses casts; the expected decoder never does.
    boundary = np.array([
        -0.0, 2**-25, 3 * 2**-25, 2**-14 - 2**-25,
        1 + 2**-11, 1 + 3 * 2**-11, 1 + 2**-8, 1 + 3 * 2**-8,
        2**-133, 3 * 2**-133, 2**-24, 2**-14,
        0.5 / 2048, 1.5 / 2048, -0.5 / 2048, -1.5 / 2048,
    ], dtype="<f4")
    encoded = bytearray((root / "model.safetensors").read_bytes())
    header_size = int.from_bytes(encoded[:8], "little")
    header = json.loads(encoded[8:8 + header_size])
    payload = 8 + header_size
    itemsize = 4 if stored_dtype == "F32" else 2
    dtype = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"),
             "BF16": np.dtype("bfloat16")}[stored_dtype]
    boundary_bytes = boundary.astype(dtype).tobytes()
    fixed_words = {
        "F16": (0x8000, 0x0000, 0x0002, 0x0400, 0x3c00, 0x3c02, 0x3c04, 0x3c0c,
                0x0000, 0x0000, 0x0001, 0x0400, 0x0c00, 0x1200, 0x8c00, 0x9200),
        "BF16": (0x8000, 0x3300, 0x33c0, 0x3880, 0x3f80, 0x3f80, 0x3f80, 0x3f82,
                 0x0001, 0x0003, 0x3380, 0x3880, 0x3980, 0x3a40, 0xb980, 0xba40),
    }
    if stored_dtype != "F32":
        assert boundary_bytes == b"".join(word.to_bytes(2, "little")
                                           for word in fixed_words[stored_dtype])
    for name, begin, count in (("model.embed_tokens.weight", 16, 16),
                               ("lm_head.weight", 0, 16), ("model.norm.weight", 0, 8)):
        original[name].reshape(-1)[begin:begin + count] = boundary[:count]
        start = payload + header[name]["data_offsets"][0] + begin * itemsize
        encoded[start:start + count * itemsize] = boundary_bytes[:count * itemsize]
    (root / "model.safetensors").write_bytes(encoded)
    frozen_source = (root / "model.safetensors").read_bytes()
    assert frozen_source == bytes(encoded)  # Freeze actual stored words before SDK construction.
    assert header["__metadata__"] == {"format": "pt"}
    arrays, ranges = {}, []
    for name, array in original.items():
        entry = header[name]
        begin, end = entry["data_offsets"]
        assert entry["dtype"] == stored_dtype and entry["shape"] == list(array.shape)
        assert end - begin == array.size * itemsize
        if array.ndim == 2:
            assert end - begin == array.shape[0] * (array.shape[1] * itemsize)
        ranges.append((begin, end))
        words = frozen_source[payload + begin:payload + end]
        arrays[name] = _decode_source_words(words, stored_dtype).reshape(array.shape)
    ranges.sort()
    assert ranges[0][0] == 0 and ranges[-1][1] == len(frozen_source) - payload
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:]))
    table = arrays["model.embed_tokens.weight"]
    assert table[2:4].tobytes() == _decode_source_words(boundary_bytes, stored_dtype).tobytes()
    assert np.signbit(table[2, 0])
    assert np.any(table[2:4] != encode_weight_q11(table[2:4]).astype(np.float32) / np.float32(2048))
    if stored_dtype != "F32":
        assert table[2:4].tobytes() != boundary.tobytes()
        assert np.any(encode_weight_q11(arrays["lm_head.weight"]) !=
                      encode_weight_q11(original["lm_head.weight"]))
        assert arrays["model.norm.weight"].tobytes() != original["model.norm.weight"].tobytes()
    # Literal WordLevel IDs include the ordinary user/assistant boundary. Oracle
    # state and conversion-sensitive changes are established before SDK execution.
    ids = (2, 2, 2, 4, 2, 2)
    salt = os.urandom(32)
    observer = SelectionCommitments(salt, max_selections=OUTPUTS)
    expected = clear_decoder(cfg, arrays, ids, OUTPUTS - 1, row_block=3,
                             selection_observer=observer)
    if stored_dtype != "F32":
        unconverted = clear_decoder(cfg, original, ids, OUTPUTS - 1, row_block=3)
        assert expected[0] != unconverted[0] and expected[1] != unconverted[1]
    captured = []
    with audit.response_state_audit(salt, runtime_kind="gkm") as records:
        audit_owner, caller_thread = audit._GKM_OWNER, threading.get_ident()

        def capture(result):
            assert audit._GKM_OWNER is audit_owner and not audit_owner.closed
            assert (threading.get_ident() == caller_thread) == (adapter == "sdk")
            captured.append(result)

        with OpenAI(experiment=experiment) as client:
            topology = client._owned_topology
            source = client._core._ensure_source()
            tensors = AdmittedTensors(source)
            tensors.verify_lock()
            assert tuple(source.tokenizer().encode(
                "user: Hello world\nassistant:", add_bos=False)) == ids
            client._core._result_hook = capture
            if adapter == "sdk":
                response = client.responses.create(input=PROMPT, max_output_tokens=OUTPUTS)
                value = response.to_dict()
            else:
                from fastapi.testclient import TestClient
                from pllm.runtime.sidecar import create_sidecar_app

                assert adapter == "sidecar"
                app = create_sidecar_app(client=client, local_api_key="generated-audit")
                with TestClient(app) as http:
                    response = http.post("/v1/responses",
                        headers={"Authorization": "Bearer generated-audit"},
                        json={"model": client._core.default_model, "input": PROMPT,
                              "max_output_tokens": OUTPUTS, "temperature": 0})
                assert response.status_code == 200, response.text
                value = response.json()
            result, = captured
            assert_complete_result(result, expected)
            acceptance = json.loads(result.acceptance)
            runtime = source.runtime_contract(experiment, len(ids), OUTPUTS)
            assert acceptance["contract"] == hashlib.sha256(
                b"pllm.gkm.sdk-contract.v1\0" + runtime).hexdigest()
            assert acceptance["sharing"] == sharing
            assert value["status"] == "incomplete"
            assert value["incomplete_details"] == {"reason": "max_output_tokens"}
            assert value["usage"]["input_tokens"] == len(ids)
            assert value["usage"]["output_tokens"] == OUTPUTS
            text = "".join(part["text"] for item in value["output"]
                           for part in item.get("content", []) if part["type"] == "output_text")
            assert text == source.tokenizer().decode(list(result.selected))
            assert active_sessions(client._core) == [0, 0]
            tensors.verify_lock()
            assert records == []
        assert all(not status.running for status in topology.statuses)
        assert records == []
    assert records == [observer.expected_record(source.contract)]
    assert audit_owner.closed and audit._GKM_OWNER is None
    captured.clear()
    record_property("adapter", adapter)
    record_property("sharing", sharing)
    record_property("stored_dtype", stored_dtype)
    record_property("execution", execution or "scalar")
    record_property("input_tokens", len(ids))
    record_property("output_tokens", OUTPUTS)
    record_property("checked_selections", len(observer.selections))
    record_property("checked_selection_float32_values", sum(row["checked_values"] for row in observer.selections))


@pytest.mark.parametrize("sharing", ["full", "seeded"])
def test_generated_template_bos_batch_request_lengths(tmp_path, monkeypatch, sharing):
    from pllm import OpenAI
    from pllm.runtime import delegated_client, delegated_transport as transport, responses
    from pllm.runtime.transformer_client import TokenizersJSONTokenizer
    from test_delegated_sdk import active_sessions, experiment_fixture

    experiment, cfg, arrays = experiment_fixture(
        tmp_path, capacity="decoder", sharing=sharing, execution="source_stage_batch_v1",
        rows=8, requests=2)
    tokenizer_config = tmp_path / "source" / "tokenizer_config.json"
    options = json.loads(tokenizer_config.read_text(encoding="utf-8"))
    options.update(add_bos_token=True, chat_template="world {{ messages[0].content }} world")
    tokenizer_config.write_text(json.dumps(options), encoding="utf-8")
    assert (experiment.budget.max_input_tokens, experiment.budget.max_new_tokens) == (8, 3)
    assert 8 + 3 - 1 <= cfg["max_position_embeddings"] == 32

    # Independent WordLevel/Whitespace IDs: BOS, template prefix, user, suffix.
    # Neither candidate rendering nor tokenization supplies these oracle inputs.
    literal_ids = ((0, 4, 3, 4), (0, 4, 3, 4, 4))
    expected = tuple(clear_decoder(cfg, arrays, ids, decode_steps=1, row_block=3)
                     for ids in literal_ids)
    assert [state[4] for state in expected] == [5, 6]
    assert all(len(state[2]) == 2 for state in expected)
    encoded, consumed, prepared_owners, batches, checked = [], [], [], [], []
    original_encode = TokenizersJSONTokenizer.encode
    original_consume = responses._PreparedPromptUse.consume
    original_lookup = transport._NativeExchange.lookup_batch
    original_linear = transport._NativeExchange.linear_batch
    original_validate = delegated_client.DelegatedClient._validate_result

    def encode(self, text, *, add_bos=False):
        ids = original_encode(self, text, add_bos=add_bos)
        encoded.append((text, add_bos, tuple(ids)))
        return ids

    def consume(self, body, source):
        tokenizer, ids = original_consume(self, body, source)
        assert type(ids) is tuple and all(type(token) is int for token in ids)
        assert ids == literal_ids[len(checked)]
        consumed.append(ids)
        prepared_owners.append(self)
        return tokenizer, ids

    def descriptor_snapshot(descriptor):
        return tuple(descriptor[name] for name in (
            "batch_index", "phase_index", "operation_index", "first_claim", "kind", "stage",
            "rows", "columns", "output_width")) + (
                tuple(descriptor["request_bytes"]), tuple(descriptor["reply_bytes"]))

    def observe(self, descriptor, result, input_bytes):
        rows = len(literal_ids[len(checked)]) if descriptor["phase_index"] == 0 else 1
        if descriptor["kind"] == "linear" and descriptor["stage"] == self.head_stage:
            rows = 1  # Head selects only the last prefill position.
        assert descriptor["rows"] == rows
        assert input_bytes == 4 * rows * descriptor["columns"]
        assert type(result) is bytes and len(result) == 4 * rows * descriptor["output_width"]
        assert all(type(size) is int and size > 0
                   for name in ("request_bytes", "reply_bytes") for size in descriptor[name])
        batches.append(descriptor_snapshot(descriptor))

    def lookup_batch(self, tokens):
        descriptor = self.peers.batch_descriptor("lookup")
        assert len(tokens) == descriptor["rows"]
        if descriptor["phase_index"] == 0:
            assert tokens == literal_ids[len(checked)]
        result = original_lookup(self, tokens)
        observe(self, descriptor, result, 0)
        return result

    def linear_batch(self, stage, values):
        descriptor = self.peers.batch_descriptor("linear", stage)
        input_bytes = len(values)
        # Transfer the argument without keeping an extra payload reference while
        # the original exchange retires its input before native acceptance.
        pending = [values]
        values = None
        result = original_linear(self, stage, pending.pop())
        observe(self, descriptor, result, input_bytes)
        return result

    monkeypatch.setattr(TokenizersJSONTokenizer, "encode", encode)
    monkeypatch.setattr(responses._PreparedPromptUse, "consume", consume)
    monkeypatch.setattr(transport._NativeExchange, "lookup_batch", lookup_batch)
    monkeypatch.setattr(transport._NativeExchange, "linear_batch", linear_batch)
    with OpenAI(experiment=experiment) as client:
        # Direct OpenAI is eager: use its real core and already-owned topology.
        core, topology = client._core, client._owned_topology

        def check_result(core, result, source, ids, count):
            original_validate(core, result, source, ids, count)
            index = len(checked)
            assert_complete_result(result, expected[index])
            assert result.executed == literal_ids[index] + result.selected[:-1]
            assert result.position == (5, 6)[index] and len(result.selected) == 2
            # Reuse the existing SDK acceptance-contract check; no copied binder.
            runtime = core._ensure_source().runtime_contract(experiment, len(literal_ids[index]), 2)
            acceptance = json.loads(result.acceptance)
            assert acceptance["schema_version"] == "pllm.gkm.sdk-acceptance.v1"
            assert acceptance["sharing"] == sharing
            assert acceptance["contract"] == hashlib.sha256(
                b"pllm.gkm.sdk-contract.v1\0" + runtime).hexdigest()
            descriptors = json.loads(runtime)["batch_execution"]["descriptors"]
            assert batches == [descriptor_snapshot(item) for item in descriptors]
            # One batch per QKV, attention output, gate/up and down stage.
            assert len(descriptors) == 2 * (4 * cfg["num_hidden_layers"] + 2)
            assert sum(item["rows"] for item in descriptors) == (
                (4 * cfg["num_hidden_layers"] + 1) * (len(literal_ids[index]) + 1) + 2)
            checked.append(True)  # Never retain accepted state or native owners.

        monkeypatch.setattr(delegated_client.DelegatedClient, "_validate_result", check_result)
        for index, prompt in enumerate(("hello", "hello world")):
            response = client.responses.create(input=prompt, max_output_tokens=2)
            assert response.usage.input_tokens == (4, 5)[index]
            assert response.usage.output_tokens == 2
            assert checked == [True] * (index + 1)
            prepared, = prepared_owners
            assert prepared._closed
            assert prepared._payload is prepared._tokenizer is prepared._metadata_owner is None
            prepared_owners.clear()
            assert consumed == list(literal_ids[:index + 1])
            assert encoded == [(text, True, ids) for text, ids in zip(
                ("world hello world", "world hello world world")[:index + 1],
                literal_ids[:index + 1], strict=True)]
            assert core._active is None and active_sessions(core) == [0, 0]
            batches.clear()
    assert all(not status.running for status in topology.statuses)


def _generated_template_bos_batch_failed_retirement(
        tmp_path, monkeypatch, failure, prompt, literal_ids, position):
    from pllm import OpenAI
    from pllm.deployment import resources
    from pllm.runtime import delegated_transport as transport, responses, tokenizer_admission
    from pllm.runtime.client import ProtocolError
    from pllm.runtime.transformer_client import TokenizersJSONTokenizer
    from test_delegated_sdk import active_sessions, experiment_fixture

    experiment, cfg, arrays = experiment_fixture(
        tmp_path, capacity="decoder", sharing="full", execution="source_stage_batch_v1",
        rows=8, requests=2)
    tokenizer_config = tmp_path / "source" / "tokenizer_config.json"
    options = json.loads(tokenizer_config.read_text(encoding="utf-8"))
    options.update(add_bos_token=True, chat_template="world {{ messages[0].content }} world")
    tokenizer_config.write_text(json.dumps(options), encoding="utf-8")
    assert (experiment.budget.max_input_tokens, experiment.budget.max_new_tokens) == (8, 3)
    assert 8 + 3 - 1 <= cfg["max_position_embeddings"] == 32
    expected = clear_decoder(cfg, arrays, literal_ids, decode_steps=1, row_block=3)
    assert expected[4] == position and len(expected[2]) == 2
    owners, reservations, encoded, batches, checked, failures = [], [], [], [], [], []
    failing = True
    original_reserve = resources.reserve_incremental_memory
    original_exit = resources._MemoryReservation.__exit__
    original_tokenizer_close = tokenizer_admission._PromptTokenizer.close
    original_consume = responses._PreparedPromptUse.consume
    original_encode = TokenizersJSONTokenizer.encode
    original_lookup = transport._NativeExchange.lookup_batch
    original_linear = transport._NativeExchange.linear_batch

    def reserve(amount):
        reservation = original_reserve(amount)
        if amount == tokenizer_admission.DECODER_METADATA_MEMORY_BYTES and not reservations:
            reservations.append(reservation)
        return reservation

    def consume(self, body, source):
        tokenizer, ids = original_consume(self, body, source)
        assert type(ids) is tuple and ids == literal_ids
        assert type(tokenizer) is tokenizer_admission._PromptTokenizer
        assert self._metadata_owner is not None
        # Capture real request custody, not a constructed prepared owner.
        owners.append((self, tokenizer, self._payload, self._metadata_owner))
        return tokenizer, ids

    def encode(self, text, *, add_bos=False):
        ids = original_encode(self, text, add_bos=add_bos)
        encoded.append((text, add_bos, tuple(ids)))
        return ids

    def close_tokenizer(self):
        if failing and failure == "tokenizer" and owners and self is owners[0][1]:
            failures.append("tokenizer")
            raise RuntimeError("generated batch tokenizer retirement failure")
        return original_tokenizer_close(self)

    def exit_metadata(self, *exc):
        if failing and failure == "metadata" and reservations and self is reservations[0]:
            failures.append("metadata")
            raise RuntimeError("generated batch metadata retirement failure")
        return original_exit(self, *exc)

    def observe(self, descriptor):
        rows = len(literal_ids) if descriptor["phase_index"] == 0 else 1
        if descriptor["kind"] == "linear" and descriptor["stage"] == self.head_stage:
            rows = 1
        assert descriptor["rows"] == rows
        batches.append(dict(descriptor))

    def lookup_batch(self, tokens):
        descriptor = self.peers.batch_descriptor("lookup")
        if descriptor["phase_index"] == 0:
            assert tokens == literal_ids
        result = original_lookup(self, tokens)
        observe(self, descriptor)
        return result

    def linear_batch(self, stage, values):
        descriptor = self.peers.batch_descriptor("linear", stage)
        pending = [values]
        values = None
        result = original_linear(self, stage, pending.pop())
        observe(self, descriptor)
        return result

    with OpenAI(experiment=experiment) as client:
        topology, core = client._owned_topology, client._core
        # Startup has its own metadata reservations; inject only after it ends.
        monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
        monkeypatch.setattr(resources._MemoryReservation, "__exit__", exit_metadata)
        monkeypatch.setattr(tokenizer_admission._PromptTokenizer, "close", close_tokenizer)
        monkeypatch.setattr(responses._PreparedPromptUse, "consume", consume)
        monkeypatch.setattr(TokenizersJSONTokenizer, "encode", encode)
        monkeypatch.setattr(transport._NativeExchange, "lookup_batch", lookup_batch)
        monkeypatch.setattr(transport._NativeExchange, "linear_batch", linear_batch)

        def check_result(result):
            assert_complete_result(result, expected)
            assert result.executed == literal_ids + result.selected[:-1]
            assert result.position == position and len(result.selected) == 2
            runtime = core._ensure_source().runtime_contract(experiment, len(literal_ids), 2)
            acceptance = json.loads(result.acceptance)
            assert acceptance["schema_version"] == "pllm.gkm.sdk-acceptance.v1"
            assert acceptance["sharing"] == "full"
            assert acceptance["contract"] == hashlib.sha256(
                b"pllm.gkm.sdk-contract.v1\0" + runtime).hexdigest()
            descriptors = json.loads(runtime)["batch_execution"]["descriptors"]
            assert batches == descriptors
            assert len(descriptors) == 2 * (4 * cfg["num_hidden_layers"] + 2)
            assert sum(item["rows"] for item in descriptors) == (
                (4 * cfg["num_hidden_layers"] + 1) * (len(literal_ids) + 1) + 2)
            checked.append(True)

        core._result_hook = check_result
        body = {"input": prompt, "max_output_tokens": 2, "stream": True}
        attempt = core.events(body)
        try:
            # _produce runs the complete native batch before its first event.
            # Explicit close isolates retirement from __next__'s automatic retry.
            event = next(attempt)
            assert event.type not in {"response.completed", "response.incomplete"}
            assert checked == [True] and failures == []
            assert encoded == [(f"world {prompt} world", True, literal_ids)]
            assert active_sessions(core) == [0, 0]
            prepared, tokenizer, payload, metadata = owners[0]
            reservation, = reservations
            with resources._capacity.lock:
                charged = resources._capacity._owners[reservation._token]
            assert charged == tokenizer_admission.DECODER_METADATA_MEMORY_BYTES
            assert attempt._prepared_prompt is prepared and core._active is attempt

            for retry in range(2):
                with pytest.raises(RuntimeError, match=f"generated batch {failure} retirement failure"):
                    attempt.close()
                assert failures == [failure] * (retry + 1)
                assert not attempt.closed and core._active is attempt
                assert attempt._prepared_prompt is prepared and not prepared._closed
                assert prepared._metadata_owner is metadata
                if failure == "tokenizer":
                    assert prepared._tokenizer is tokenizer and prepared._payload is payload
                    assert tokenizer._inner is not None
                else:
                    assert prepared._tokenizer is None and prepared._payload is None
                    assert tokenizer._inner is None
                with resources._capacity.lock:
                    assert resources._capacity._owners[reservation._token] == charged
                assert not reservation._exited  # Failed retirement is not a refund.
                with pytest.raises(ProtocolError, match="exclusive request"):
                    core.events(body)
                assert checked == [True] and active_sessions(core) == [0, 0]

            failing = False
            attempt.close()
            assert attempt.closed and core._active is None
            assert attempt._prepared_prompt is None and prepared._closed
            assert prepared._tokenizer is prepared._payload is prepared._metadata_owner is None
            assert reservation._exited
            with resources._capacity.lock:
                assert reservation._token not in resources._capacity._owners
            # Refund retires the resource. Prior failed retirement still
            # belongs to this client and prevents another request.
            with pytest.raises(ProtocolError, match="retained request history prevents readmission"):
                core.events(body)
            assert core._active is None and active_sessions(core) == [0, 0]
        finally:
            failing = False
            attempt.close()
            # Keep a failing regression from leaking real admission into other
            # tests. This is teardown, never evidence of production retirement.
            if reservations:
                original_exit(reservations[0], None, None, None)
    assert all(not status.running for status in topology.statuses)


@pytest.mark.parametrize("prompt,literal_ids,position", [
    ("hello", (0, 4, 3, 4), 5), ("hello world", (0, 4, 3, 4, 4), 6),
])
def test_generated_template_bos_batch_tokenizer_close_failure_retains_attempt(
        tmp_path, monkeypatch, prompt, literal_ids, position):
    _generated_template_bos_batch_failed_retirement(
        tmp_path, monkeypatch, "tokenizer", prompt, literal_ids, position)


@pytest.mark.parametrize("prompt,literal_ids,position", [
    ("hello", (0, 4, 3, 4), 5), ("hello world", (0, 4, 3, 4, 4), 6),
])
def test_generated_template_bos_batch_metadata_close_failure_retains_attempt(
        tmp_path, monkeypatch, prompt, literal_ids, position):
    # Required contract: failed metadata callback remains retryable and charged
    # under the SAME attempt until successful close. Current ExitStack pops the
    # callback on failure, so second close can falsely retire without refund.
    # Freeze that regression; production repair needs separate approval.
    _generated_template_bos_batch_failed_retirement(
        tmp_path, monkeypatch, "metadata", prompt, literal_ids, position)


@pytest.mark.slow
@pytest.mark.parametrize("sharing", ["full", "seeded"])
@pytest.mark.parametrize("execution", [None, "source_stage_batch_v1"])
@pytest.mark.skipif(os.getenv("PLLM_RUN_GKM_CHECKPOINT") != "1",
                    reason="opt-in pinned offline GKM historical eight-row refusal")
def test_pinned_qwen_checkpoint_source_template_oversize_refusal(tmp_path, monkeypatch,
                                                              record_property, sharing, execution):
    from pllm import Deployment, ExecutionBudget, Experiment, Model, OpenAI
    from pllm.profiles import OpenWeightVerifiableCpu
    from pllm.protocols import OpenWeightVerifiableOutsourcing
    from pllm.deployment.network import NetworkError
    from pllm.deployment import resources
    from pllm.runtime import benchmark_memory as memory, benchmark_response_audit as audit
    from pllm.runtime import delegated_client, delegated_source, delegated_transport, responses
    from pllm.runtime.safetensors_store import SafeTensorStore

    # Select the existing standard shared cache before pytest's per-test XDG
    # isolation. The optional offline checkpoint must not use an empty scratch cache.
    monkeypatch.setenv("HF_HUB_CACHE", HF_HUB_CACHE)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    snapshot = Path(HF_HUB_CACHE) / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / PIN
    if not snapshot.is_dir():
        pytest.skip(f"missing pinned offline checkpoint cache: {snapshot}; no download/fallback")
    model = Model.hf(MODEL, revision=PIN, local_files_only=True)
    experiment = Experiment(
        "gkm-checkpoint-conformance", OpenWeightVerifiableCpu(model,
            linear=OpenWeightVerifiableOutsourcing(capacity="decoder", sharing=sharing,
                                                   execution=execution)),
        Deployment.local(root=str(tmp_path / "roles")),
        ExecutionBudget(requests=1, max_input_tokens=8, max_new_tokens=OUTPUTS),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("checkpoint values loaded before memory admission")

    # Metadata/hash reads allowed; no tensor value conversion/import until both
    # ordinary role estimate and extra oracle workspace pass shared admission.
    with monkeypatch.context() as early:
        early.setattr(delegated_source, "_source_float_frame", forbidden)
        early.setattr(delegated_source.AdmittedSource, "load_transport", forbidden)
        early.setattr(SafeTensorStore, "get", forbidden)
        early.setattr(delegated_source._AdmittedTensorStore, "get", forbidden)
        report = memory.benchmark_memory(experiment, backend="native")
        estimate = copy.deepcopy(report["estimate"])
        # Preserve the historical admission allowance unchanged. This refusal
        # case no longer constructs tensor-oracle or accepted-state arrays.
        extra = 512 << 20
        estimate["client_peak_bytes"] += extra
        estimate["native_total_peak_bytes"] += extra
        estimate["components"]["independent_oracle_allowance_bytes"] = extra
        report = memory.admit_memory(estimate, memory.host_memory(), backend="native")
        memory.require_admission(report)

    stopped = threading.Event()
    clients = []

    def abort(reason):
        stopped.set()
        for client in clients:
            lease = client.responses._lease
            active = None if lease._client is None else lease._client._core._active
            if active is not None:
                active.cancel()

    guard = memory.MemoryWatchdog(report, abort)

    def check():
        if stopped.is_set():
            raise memory.BenchmarkMemoryError(guard.error or "checkpoint test cancelled")
        guard.check()

    captured, owners, reached = [], [], []
    salt = os.urandom(32)
    guard.start()
    try:
        source = delegated_source.admit_source(experiment)
        assert source.model == model and source.source_lock["commit"] == PIN
        assert source.source_lock_digest == estimate["gkm_admission"]["source_lock_digest"]
        assert source.checkpoint_digest == estimate["gkm_admission"]["checkpoint_digest"]
        # Authored opt-in oracle only: actual Hello world count is not yet
        # observed. Never substitute Hello's corrected 30-token count here.
        ids = _independent_pinned_qwen_prompt(source, PROMPT)
        assert len(ids) > experiment.budget.max_input_tokens == 8
        original_complete = responses._PreparedPromptUse._complete_payload

        def complete(owner, payload):
            result = original_complete(owner, payload)
            # Observe the actual SDK request owner; never inject oracle IDs.
            assert payload.ids == ids
            owners.append((owner, payload.tokenizer, owner._metadata_owner))
            return result

        def trap(name):
            def fail(*args, **kwargs):
                reached.append(name)
                raise AssertionError(f"historical oversized prompt reached {name}")
            return fail

        monkeypatch.setattr(responses._PreparedPromptUse, "_complete_payload", complete)
        monkeypatch.setattr(delegated_source, "_source_float_frame", trap("_source_float_frame"))
        monkeypatch.setattr(delegated_source.AdmittedSource, "load_values", trap("load_values"))
        monkeypatch.setattr(delegated_source.AdmittedSource, "load_transport", trap("load_transport"))
        monkeypatch.setattr(delegated_source._native, "_GkmTransportImport", trap("_GkmTransportImport"))
        monkeypatch.setattr(SafeTensorStore, "get", trap("SafeTensorStore.get"))
        monkeypatch.setattr(delegated_source._AdmittedTensorStore, "get", trap("_AdmittedTensorStore.get"))
        monkeypatch.setattr(delegated_client, "_execute_request", trap("client._execute_request"))
        monkeypatch.setattr(delegated_transport, "execute_request", trap("transport.execute_request"))
        monkeypatch.setattr(delegated_transport._Peers, "start", trap("_Peers.start"))

        def reject_result(*args):
            captured.append(True)
            raise AssertionError("historical oversized prompt reached accepted result validation")

        monkeypatch.setattr(delegated_client.DelegatedClient, "_validate_result", reject_result)
        with (audit.response_state_audit(salt, runtime_kind="gkm") as records,
              OpenAI(experiment=experiment, timeout=3600) as client):
            clients.append(client)
            lease = client.responses._lease
            assert lease._state == "pending" and lease._client is None
            check()
            with pytest.raises(NetworkError, match="request input exceeds selected budget"):
                client.responses.create(input=PROMPT, max_output_tokens=OUTPUTS)
            (owner, tokenizer, metadata), = owners
            assert owner._closed and owner._payload is owner._tokenizer is owner._metadata_owner is None
            assert owner._failure is None and tokenizer._inner is None
            assert metadata is not None and metadata._exited
            with resources._capacity.lock:
                assert metadata._token not in resources._capacity._owners
            assert lease._request_owner is None and not lease._request_busy
            assert lease._state == "closed" and lease._requests == 0
            assert lease._client is None and client._owned_topology is None
            assert reached == captured == records == []
            check()
        assert reached == captured == records == []
        record_property("sharing", sharing)
        record_property("execution", execution or "scalar")
        record_property("source_lock_digest", source.source_lock_digest)
        record_property("checkpoint_digest", source.checkpoint_digest)
        record_property("tokenizer_digest", source.tokenizer_digest)
        record_property("model_revision", PIN)
        record_property("input_tokens", len(ids))
        record_property("requested_output_tokens", OUTPUTS)
        record_property("max_input_tokens", 8)
        record_property("outcome", "source_template_oversize_refusal")
        record_property("oracle_and_audit_allowance_bytes", extra)
        record_property("checked_selections", 0)
    finally:
        guard.close()
    check()
    record_property("maximum_swap_growth_bytes", guard.maximum_swap_growth_bytes)


def test_corrected_prompt_workspace_prices_complete_owners_without_arrays():
    cfg = {"hidden_size": 896, "intermediate_size": 4864,
           "num_attention_heads": 14, "num_key_value_heads": 2,
           "num_hidden_layers": 24, "vocab_size": 151936}
    priced = corrected_prompt_workspace_estimate(cfg)
    # Independent shape/lifetime ledger: literal fixture sizes, not a second
    # transcription of the estimator's algebra. No arrays/model reads needed.
    # Each 128x4864 block: original f32, cast/scale/rint f64, current+old i16;
    # additionally two 64 KiB source/conversion frames can overlap.
    streamed_blocks = {
        "source_f32": 2490368, "cast_f64": 4980736,
        "scaled_f64": 4980736, "rounded_f64": 4980736,
        "current_i16": 1245184, "previous_i16": 1245184,
        "source_frames": 131072,
    }
    assert priced["weight_blocks_bytes"] == sum(streamed_blocks.values()) == 20054016
    # Inputs [30,4864] i64; full head [1,151936] f32; twelve [30,128]
    # i64-equivalent mask/index/accumulation temporaries; two f64 operand sets
    # [30,128] and [128,128]. These must not collapse to last-position pricing.
    contraction_owners = (1167360, 607744, 368640, 323584)
    assert priced["contractions_bytes"] == sum(contraction_owners) == 2467328
    # Live-local envelopes: 32 hidden [30,896], 16 MLP [30,4864],
    # 16 attention [14,30,31], 16 KV projection [30,2,64], all f32.
    activation_owners = (3440640, 9338880, 833280, 245760)
    assert priced["all_position_activations_bytes"] == sum(activation_owners) == 13858560
    # Complete KV [24,2,31,2,64] f32 = 761856; two complete vocabulary
    # selections [2,151936] f32 = 1215488. Four owner-equivalent copies cover
    # expected/accepted bytes, native/returned overlap and cache/concat snapshots.
    # Lifetime envelope is an estimate, not exact simultaneous allocator custody.
    assert priced["complete_state_bytes"] == 4 * (761856 + 1215488) == 7909376
    assert priced["audit_scratch_estimate_bytes"] == 67108864
    assert priced["blas_workspace_estimate_bytes"] == 67108864
    # Tokenizer objects retire before arithmetic, but final decode overlaps
    # results; 384 MiB allowance is NOT proof that retained arenas are reclaimed.
    assert priced["tokenizer_phase_estimate_bytes"] == 402653184 + 7909376 == 410562560
    assert (sum(streamed_blocks.values()) + sum(contraction_owners)
            + sum(activation_owners) + 7909376 + 134217728) == 178507008
    assert priced["required_estimate_bytes"] == 410562560  # Estimated peak: tokenizer + results.
    # Same fixed workload, larger admitted geometry: refuse, never shrink rows
    # or omit state checks to fit the unchanged extra-owner cap.
    assert corrected_prompt_workspace_estimate({**cfg, "intermediate_size": 1 << 20})[
        "required_estimate_bytes"] > 512 << 20
    with pytest.raises(ValueError, match="30 prefill/31 executed"):
        corrected_prompt_workspace_estimate(cfg, prefill=1)


def _corrected_prompt_cohort_binding(experiment, *, cohort_experiment=None,
                                     declared_input_capacity=30):
    """Declaration checks only; neither source admission nor native authority."""
    if cohort_experiment is None:
        assert type(declared_input_capacity) is int and declared_input_capacity == 30
        assert (experiment.budget.requests, experiment.budget.max_input_tokens,
                experiment.budget.max_new_tokens) == (1, 30, OUTPUTS)
        return

    from examples.papers.gkm import benchmark_experiment
    from pllm import Experiment
    from pllm.profiles import resolve_runtime_composition

    canonical = benchmark_experiment()
    assert isinstance(experiment, Experiment) and isinstance(cohort_experiment, Experiment)
    assert type(declared_input_capacity) is int and declared_input_capacity == 32
    assert (experiment.budget.requests, experiment.budget.max_input_tokens,
            experiment.budget.max_new_tokens) == (1, declared_input_capacity, OUTPUTS)
    # Only deployment root may differ for isolated role custody. No alternative
    # model, legacy profile, component set, budget, or numeric declaration passes.
    assert cohort_experiment.configuration_digest() == canonical.configuration_digest()
    assert experiment.deployment.kind == "local"
    assert experiment.with_params(deployment=cohort_experiment.deployment).configuration_digest() == (
        cohort_experiment.configuration_digest())
    assert experiment.pipeline.model == canonical.pipeline.model
    assert experiment.pipeline.digest() == canonical.pipeline.digest()
    assert len(experiment.pipeline.components) == 17
    composition = resolve_runtime_composition(experiment.pipeline)
    assert composition == resolve_runtime_composition(canonical.pipeline)
    assert composition.runtime_kind == "gkm" and composition.client_runtime == "compiled_gkm_v1"
    assert composition.sharing == "full" and composition.delegation_capacity == "decoder"
    assert composition.numeric_profile == (
        "gkm.nearest-even.2048.i16.ring64.signed.f32-before-div22.le-finite-f32.sha256.secp256k1.v1")
    assert composition.local_numeric_profile == (
        "semantic.float32.dense-full-kv.client-bias-after-div22.v1")


def _corrected_prompt_memory_admission(experiment, snapshot, *, audit_bytes=0, check=lambda: None,
                                       cohort_experiment=None, declared_input_capacity=30):
    """Config-only estimate first; provisional bytes never grant source custody."""
    from pllm.runtime import benchmark_memory as memory, delegated_source, tokenizer_admission

    if type(audit_bytes) is not int or audit_bytes not in (0, 32 * memory.MiB):
        raise memory.BenchmarkMemoryError("corrected audit_bytes must be exactly 0 or 32 MiB")
    _corrected_prompt_cohort_binding(experiment, cohort_experiment=cohort_experiment,
                                     declared_input_capacity=declared_input_capacity)
    # Existing approved bounded named-metadata reader ONLY. No HF resolution,
    # tokenizer/index/header/tensor reads or native admission in this precheck.
    check()
    with tokenizer_admission.reserve_decoder_metadata():
        check()
        raw_config, _ = tokenizer_admission._read_named(snapshot, "config.json", 16 << 10)
        check()
        config = tokenizer_admission._json_metadata(raw_config,
            error=memory.BenchmarkMemoryError, label="corrected prompt provisional config")
        check()
        geometry = config.get("text_config") if type(config.get("text_config")) is dict else config
        workspace = corrected_prompt_workspace_estimate(geometry, prefill=30, executed=31,
                                                        selections=OUTPUTS)
        check()
        extra = 512 << 20  # Unchanged allowance cap; NOT a physical/RSS hard limit.
        if workspace["required_estimate_bytes"] > extra:
            raise memory.BenchmarkMemoryError(
                "corrected prompt independent oracle workspace estimate exceeds unchanged cap: "
                f"estimated={workspace['required_estimate_bytes']} cap={extra}; "
                "30 prefill/31 executed, all logits/KV/selection checks retained")

    # These calls may hash checkpoint bodies: never move above the precheck.
    check()
    report = memory.benchmark_memory(experiment, backend="native")
    check()
    estimate = copy.deepcopy(report["estimate"])
    if type(estimate["allocation_slack_percent"]) is not int or estimate["allocation_slack_percent"] != 25:
        raise memory.BenchmarkMemoryError("corrected prompt requires unchanged 25% safety margin")
    check()
    source = delegated_source.admit_source(experiment)
    check()
    assert source.path.resolve() == snapshot.resolve()
    assert source.config_source_bytes == raw_config
    assert corrected_prompt_workspace_estimate(source.config) == workspace
    # Equality after REAL source admission associates provisional geometry with
    # its owner; labels/digests/precheck results cannot mint an admitted owner.
    oracle_charge = memory._slack(extra)
    audit_charge = memory._slack(audit_bytes)
    estimate["client_peak_bytes"] += oracle_charge + audit_charge
    estimate["native_total_peak_bytes"] += oracle_charge + audit_charge
    estimate["components"].update({
        "independent_oracle_allowance_bytes": extra,
        "independent_oracle_margined_bytes": oracle_charge,
        "response_state_audit_bytes": audit_bytes,
        "response_state_audit_margined_bytes": audit_charge,
        "corrected_memory_cap_bytes": CORRECTED_MEMORY_CAP,
    })
    check()
    report = memory.admit_memory(estimate, memory.host_memory(), backend="native",
                                memory_budget_bytes=CORRECTED_MEMORY_CAP)
    memory.require_admission(report)
    check()
    extra = report["estimate"]["components"]["independent_oracle_allowance_bytes"]
    return source, estimate, report, workspace, extra


@pytest.mark.parametrize("audit_bytes", [0, 32 << 20])
@pytest.mark.parametrize("cap_delta", [-1, 0, 1])
@pytest.mark.parametrize("headroom_limited", [False, True])
def test_corrected_prompt_combined_cap_margin(monkeypatch, audit_bytes, cap_delta, headroom_limited,
                                             *, cohort_experiment=None, declared_input_capacity=30):
    from pllm.deployment import resources
    from pllm.runtime import delegated_source, tokenizer_admission
    from pllm.runtime.safetensors_store import SafeTensorStore

    cfg = {"hidden_size": 896, "intermediate_size": 4864,
           "num_attention_heads": 14, "num_key_value_heads": 2,
           "num_hidden_layers": 24, "vocab_size": 151936}
    raw_config = json.dumps(cfg).encode()
    class Snapshot:
        def resolve(self):
            return self

    snapshot = Snapshot()
    source = SimpleNamespace(path=snapshot, config_source_bytes=raw_config, config=cfg)
    experiment = SimpleNamespace(budget=SimpleNamespace(
        requests=1, max_input_tokens=30, max_new_tokens=2))
    if cohort_experiment is not None:
        experiment = cohort_experiment
    cohort = {"cohort_experiment": cohort_experiment,
              "declared_input_capacity": declared_input_capacity}
    raw_oracle = 512 * memory.MiB
    oracle_charge, audit_charge = memory._slack(raw_oracle), memory._slack(audit_bytes)
    assert oracle_charge == 640 * memory.MiB
    assert audit_charge == (40 * memory.MiB if audit_bytes else 0)
    assert memory._slack(1) == 2 and memory._slack(0) == 0
    assert CORRECTED_MEMORY_CAP == 10 * memory.GiB
    effective_admission_budget = CORRECTED_MEMORY_CAP - (memory.GiB if headroom_limited else 0)
    base_total = effective_admission_budget + cap_delta - oracle_charge - audit_charge
    providers = {"worker_a": memory.GiB, "worker_b": memory.GiB}
    quoted = {"allocation_slack_percent": 25, "kernel": "cpu", "runtime_kind": "gkm",
              "limitations": [], "client_peak_bytes": base_total - sum(providers.values()),
              "provider_peak_bytes": providers, "docker_provider_peak_bytes": {},
              "native_total_peak_bytes": base_total,
              "components": {"per_engine_compiled_disk_bytes": 0, "raw_client_bundle_bytes": 0,
                             "source_float32_bytes": 123456},
              "verification_allocation": {"native_allowance_per_role_bytes": 7654321}}
    untouched = copy.deepcopy(quoted)
    host = memory.HostMemory(total=64 * memory.GiB,
                             available=(17 if headroom_limited else 48) * memory.GiB,
                             swap_used=0, disk_free=100 * memory.GiB)
    events, reports, values = [], [], []

    @contextmanager
    def reserve(amount):
        assert amount == 384 * memory.MiB
        events.append("metadata-enter")
        try:
            yield
        finally:
            events.append("metadata-exit")

    def config_only(root, name, limit):
        assert (root, name, limit) == (snapshot, "config.json", 16 << 10)
        events.append("config")
        return raw_config, None

    def quote(selected, **kwargs):
        assert selected is experiment and kwargs == {"backend": "native"}
        assert selected.budget.max_input_tokens == declared_input_capacity
        events.append("quote")
        return {"estimate": quoted}

    def admit_source(*args, **kwargs):
        events.append("source-metadata")
        return source

    original_admit = memory.admit_memory

    def admit(estimate, sampled_host, **kwargs):
        assert sampled_host is host
        assert kwargs == {"backend": "native", "memory_budget_bytes": 10 * memory.GiB}
        result = original_admit(estimate, sampled_host, **kwargs)
        reports.append(result)
        return result

    def forbidden(*args, **kwargs):
        values.append("source-values")
        raise AssertionError("source values before combined cap admission")

    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(tokenizer_admission, "_read_named", config_only)
    monkeypatch.setattr(memory, "benchmark_memory", quote)
    monkeypatch.setattr(memory, "host_memory", lambda: host)
    monkeypatch.setattr(memory, "admit_memory", admit)
    monkeypatch.setattr(delegated_source, "admit_source", admit_source)
    monkeypatch.setattr(delegated_source, "_source_float_frame", forbidden)
    monkeypatch.setattr(delegated_source.AdmittedSource, "load_transport", forbidden)
    monkeypatch.setattr(SafeTensorStore, "get", forbidden)
    monkeypatch.setattr(delegated_source._AdmittedTensorStore, "get", forbidden)
    for invalid in (False, True, -1, 1, 33 << 20):
        with pytest.raises(memory.BenchmarkMemoryError, match="audit_bytes"):
            _corrected_prompt_memory_admission(experiment, snapshot, audit_bytes=invalid, **cohort)
        assert events == [] and reports == [] and values == []
    if cap_delta > 0:
        with pytest.raises(memory.BenchmarkMemoryError, match="exceeds safe headroom"):
            _corrected_prompt_memory_admission(experiment, snapshot, audit_bytes=audit_bytes, **cohort)
    else:
        actual, estimate, report, workspace, extra = _corrected_prompt_memory_admission(
            experiment, snapshot, audit_bytes=audit_bytes, **cohort)
        assert actual is source and extra == raw_oracle
        assert workspace["required_estimate_bytes"] <= extra
        assert report is reports[0] and estimate is report["estimate"]
    report, = reports
    estimate = report["estimate"]
    assert report["admitted"] is (cap_delta <= 0)
    assert report["host"]["admission_budget_bytes"] == effective_admission_budget
    assert effective_admission_budget == min(host.available - host.reserve, CORRECTED_MEMORY_CAP)
    assert report["candidates"]["native"]["required_host_bytes"] == effective_admission_budget + cap_delta
    assert estimate["client_peak_bytes"] == untouched["client_peak_bytes"] + oracle_charge + audit_charge
    assert estimate["native_total_peak_bytes"] == (
        estimate["client_peak_bytes"] + sum(estimate["provider_peak_bytes"].values()))
    assert estimate["provider_peak_bytes"] == untouched["provider_peak_bytes"]
    assert estimate["verification_allocation"] == untouched["verification_allocation"]
    assert estimate["components"] == untouched["components"] | {
        "independent_oracle_allowance_bytes": raw_oracle,
        "independent_oracle_margined_bytes": oracle_charge,
        "response_state_audit_bytes": audit_bytes,
        "response_state_audit_margined_bytes": audit_charge,
        "corrected_memory_cap_bytes": CORRECTED_MEMORY_CAP,
    }
    assert quoted == untouched and values == []
    assert events == ["metadata-enter", "config", "metadata-exit", "quote", "source-metadata"]
    # A different margin is refused, not silently accepted or lowered.
    for invalid_margin in (24, 26, True):
        events.clear()
        quoted["allocation_slack_percent"] = invalid_margin
        with pytest.raises(memory.BenchmarkMemoryError, match="unchanged 25%"):
            _corrected_prompt_memory_admission(experiment, snapshot, audit_bytes=audit_bytes, **cohort)
        assert events == ["metadata-enter", "config", "metadata-exit", "quote"]
    assert len(reports) == 1 and values == []


@pytest.mark.parametrize("budget", [(1, 29, 2), (1, 31, 2), (1, 30, 3), (2, 30, 2)])
def test_corrected_prompt_budget_refuses_before_metadata(monkeypatch, budget):
    from pllm.runtime import benchmark_memory as memory, delegated_source, tokenizer_admission

    events = []

    def forbidden(name):
        def record_and_raise(*args, **kwargs):
            events.append(name)
            raise AssertionError(f"{name} before corrected prompt budget refusal")
        return record_and_raise

    class PoisonSnapshot:
        resolve = forbidden("snapshot.resolve")
        __fspath__ = forbidden("snapshot.__fspath__")
        __str__ = forbidden("snapshot.__str__")

    monkeypatch.setattr(tokenizer_admission, "reserve_decoder_metadata",
                        forbidden("reserve_decoder_metadata"))
    monkeypatch.setattr(tokenizer_admission, "_read_named", forbidden("_read_named"))
    monkeypatch.setattr(memory, "benchmark_memory", forbidden("benchmark_memory"))
    monkeypatch.setattr(delegated_source, "admit_source", forbidden("admit_source"))
    experiment = SimpleNamespace(budget=SimpleNamespace(
        requests=budget[0], max_input_tokens=budget[1], max_new_tokens=budget[2]))

    with pytest.raises(AssertionError) as refusal:
        _corrected_prompt_memory_admission(experiment, PoisonSnapshot())
    assert type(refusal.value) is AssertionError
    assert str(refusal.value).splitlines()[0] == f"assert {budget} == (1, 30, 2)"
    assert events == []


@pytest.mark.parametrize("canonical", [False, True])
def test_canonical_cohort_capacity_binding(tmp_path, canonical):
    """Pure SDK declarations: no resolution, source reads, or native admission."""
    from examples.papers.gkm import benchmark_experiment
    from examples.benchmarks.gkm_corrected_prompt import experiment as legacy
    from pllm import Deployment

    declared = benchmark_experiment() if canonical else legacy
    capacity = 32 if canonical else 30
    selected = declared.with_params(deployment=Deployment.local(root=str(tmp_path / "roles")))
    _corrected_prompt_cohort_binding(
        selected, cohort_experiment=declared if canonical else None,
        declared_input_capacity=capacity)
    assert selected.budget.requests == 1 and selected.budget.max_new_tokens == OUTPUTS
    assert selected.budget.max_input_tokens == capacity
    assert selected.pipeline.model == declared.pipeline.model
    assert selected.pipeline.digest() == declared.pipeline.digest()
    assert selected.with_params(deployment=declared.deployment).configuration_digest() == (
        declared.configuration_digest())
    if canonical:
        assert capacity == 32 and capacity != 30  # Ceiling, not rendered prompt length.
        with pytest.raises(AssertionError):
            _corrected_prompt_cohort_binding(selected, cohort_experiment=declared)


@pytest.mark.parametrize("case", [
    "input30", "input33", "requests2", "outputs3", "capacity30", "capacity_bool",
    "experiment_profile", "cohort_profile", "experiment_model",
])
def test_canonical_unsupported_budget_before_metadata(monkeypatch, case):
    """Authentic declarations; traps test ordering only, not Native admission."""
    from examples.papers.gkm import benchmark_experiment, experiment as legacy_factory
    from pllm import ExecutionBudget, Model
    from pllm.runtime import delegated_source, tokenizer_admission

    cohort = benchmark_experiment()
    selected, capacity = cohort, 32
    budgets = {"input30": (1, 30, 2), "input33": (1, 33, 2),
               "requests2": (2, 32, 2), "outputs3": (1, 32, 3)}
    if case in budgets:
        requests, inputs, outputs = budgets[case]
        selected = benchmark_experiment(budget=ExecutionBudget(
            requests=requests, max_input_tokens=inputs, max_new_tokens=outputs))
    elif case == "capacity30":
        capacity = 30
    elif case == "capacity_bool":
        capacity = True
    elif case == "experiment_profile":
        selected = legacy_factory(budget=cohort.budget)
    elif case == "cohort_profile":
        cohort = legacy_factory(budget=cohort.budget)
    elif case == "experiment_model":
        selected = benchmark_experiment(model=Model.hf(
            MODEL, revision="0" * 40, local_files_only=True))

    events = []

    def forbidden(*args, **kwargs):
        events.append("metadata-or-source")
        raise AssertionError("metadata/source reached before canonical declaration refusal")

    class PoisonSnapshot:
        resolve = __fspath__ = __str__ = forbidden

    monkeypatch.setattr(tokenizer_admission, "reserve_decoder_metadata", forbidden)
    monkeypatch.setattr(tokenizer_admission, "_read_named", forbidden)
    monkeypatch.setattr(memory, "benchmark_memory", forbidden)
    monkeypatch.setattr(delegated_source, "admit_source", forbidden)
    with pytest.raises(AssertionError):
        _corrected_prompt_memory_admission(
            selected, PoisonSnapshot(), cohort_experiment=cohort,
            declared_input_capacity=capacity)
    assert events == []


@pytest.mark.parametrize("audit_bytes", [0, 32 << 20])
@pytest.mark.parametrize("cap_delta", [-1, 0, 1])
@pytest.mark.parametrize("headroom_limited", [False, True])
def test_canonical_combined_cap_preserves_oracle_allowance(
        monkeypatch, audit_bytes, cap_delta, headroom_limited):
    """Real budget/factory + ordinary admit_memory; mocked estimates/order only.

    Synthetic source metadata below is NOT an admitted Native source. These
    boundary controls prove arithmetic/refusal ordering, never model fit or RSS.
    The opt-in path separately obtains genuine source/session custody.
    """
    from examples.papers.gkm import benchmark_experiment

    test_corrected_prompt_combined_cap_margin(
        monkeypatch, audit_bytes, cap_delta, headroom_limited,
        cohort_experiment=benchmark_experiment(), declared_input_capacity=32)


def test_corrected_prompt_oversized_geometry_refuses_before_native_or_checkpoint_body(monkeypatch):
    from pllm.deployment import resources
    from pllm.runtime import benchmark_memory as memory, delegated_source, source_io, tokenizer_admission

    events = []
    cfg = {"hidden_size": 896, "intermediate_size": 1 << 20,
           "num_attention_heads": 14, "num_key_value_heads": 2,
           "num_hidden_layers": 24, "vocab_size": 151936}

    @contextmanager
    def metadata_reservation(amount):
        assert amount == 402653184
        events.append("metadata-enter")
        try:
            yield
        finally:
            events.append("metadata-exit")

    def config_only(root, name, limit):
        assert root == Path("unused-offline-snapshot")
        assert (name, limit) == ("config.json", 16384)
        events.append("config-only")
        return json.dumps(cfg).encode(), None

    def forbidden(*args, **kwargs):
        events.append("forbidden-native-or-body")
        raise AssertionError("native admission/checkpoint access before workspace precheck")

    monkeypatch.setattr(resources, "reserve_incremental_memory", metadata_reservation)
    monkeypatch.setattr(tokenizer_admission, "_read_named", config_only)
    monkeypatch.setattr(memory, "benchmark_memory", forbidden)
    monkeypatch.setattr(delegated_source, "admit_source", forbidden)
    monkeypatch.setattr(delegated_source, "decoder_contract", forbidden)
    for name in ("resolve_experiment", "gkm_decoder_contract", "gkm_runtime_contract",
                 "_GkmTransportImport"):
        monkeypatch.setattr(delegated_source._native, name, forbidden)
    for name in ("_locked", "_store", "_files", "_read_bounded"):
        monkeypatch.setattr(delegated_source, name, forbidden)
    monkeypatch.setattr(source_io, "_FixedReader", forbidden)
    experiment = SimpleNamespace(budget=SimpleNamespace(
        requests=1, max_input_tokens=30, max_new_tokens=2))
    with pytest.raises(memory.BenchmarkMemoryError,
                       match="workspace estimate exceeds unchanged cap: .*30 prefill/31 executed"):
        _corrected_prompt_memory_admission(experiment, Path("unused-offline-snapshot"))
    assert events == ["metadata-enter", "config-only", "metadata-exit"]


@contextmanager
def _corrected_prompt_extra_allowance(extra):
    """Ordinary logical reservation; caller retires payloads before scope exit."""
    from pllm.deployment import resources

    assert 0 < extra <= 512 << 20
    reservation = resources.reserve_incremental_memory(extra)
    try:
        with reservation:
            with resources._capacity.lock:
                assert resources._capacity._owners[reservation._token] == extra
            yield reservation
    finally:
        if reservation._acquired:
            assert reservation._exited
            with resources._capacity.lock:
                assert reservation._token not in resources._capacity._owners
    # Ledger retirement is not evidence of physical allocator reclamation.


@pytest.mark.parametrize("fail_after_acquisition", [False, True])
def test_corrected_prompt_extra_allowance_retires_after_protected_work(
        monkeypatch, fail_after_acquisition):
    from pllm.deployment import resources

    # Small real ledger control, not a substitute workload or cap adjustment.
    extra = 64 << 10
    reservations, references, events = [], [], []
    original_reserve = resources.reserve_incremental_memory
    original_exit = resources._MemoryReservation.__exit__

    def reserve(amount):
        assert amount == extra
        reservation = original_reserve(amount)
        reservations.append(reservation)
        return reservation

    def retire(reservation, *exc):
        try:
            assert reservation is reservations[0]
            assert references and all(reference() is None for reference in references)
            with resources._capacity.lock:
                assert resources._capacity._owners[reservation._token] == extra
            events.append("owners-retired-still-charged")
        finally:
            original_exit(reservation, *exc)
        with resources._capacity.lock:
            assert reservation._token not in resources._capacity._owners
        events.append("allowance-retired")

    monkeypatch.setattr(resources, "reserve_incremental_memory", reserve)
    monkeypatch.setattr(resources._MemoryReservation, "__exit__", retire)

    def protected_work():
        with _corrected_prompt_extra_allowance(extra) as reservation:
            assert reservation is reservations[0]
            with resources._capacity.lock:
                assert resources._capacity._owners[reservation._token] == extra
            events.append("charged-before-arrays")
            array = np.empty(8, dtype=np.float32)
            references.append(weakref.ref(array))
            try:
                events.append("protected-work")
                if fail_after_acquisition:
                    raise RuntimeError("corrected allowance protected work failure")
            finally:
                array = None  # Retire payload on both paths, before reservation exit.

    if fail_after_acquisition:
        with pytest.raises(RuntimeError, match="corrected allowance protected work failure"):
            protected_work()
    else:
        protected_work()
    reservation, = reservations
    assert reservation._exited
    assert events == ["charged-before-arrays", "protected-work",
                      "owners-retired-still-charged", "allowance-retired"]


@pytest.mark.parametrize("case", [
    "success", "listing_error", "checkpoint_digest", "source_lock_digest",
    "tokenizer_digest", "model_id",
])
def test_corrected_prompt_discovery_contract(case):
    """Check discovery ordering, identity gates and context unwind only."""
    events = []
    source = SimpleNamespace(checkpoint_digest="checkpoint", source_lock_digest="source-lock",
                             tokenizer_digest="tokenizer")
    experiment = SimpleNamespace(resolve=lambda: SimpleNamespace(model=MODEL))
    listed = {"id": MODEL, "runtime": {
        attribute: getattr(source, attribute)
        for attribute in ("checkpoint_digest", "source_lock_digest", "tokenizer_digest")
    }}
    if case == "model_id":
        listed["id"] = "wrong-model"
    elif case in listed["runtime"]:
        listed["runtime"][case] = "wrong-digest"
    listing_error = RuntimeError("discovery listing failed")

    class Models:
        def list(self):
            events.append("list")
            if case == "listing_error":
                raise listing_error
            return {"data": [listed]}

    class Client:
        models = Models()

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, *exc):
            events.append("close")

    def check():
        events.append("check")

    def discover_then_dispatch():
        with Client() as client:
            _corrected_prompt_discover(client, experiment, source, check)
            events.append("dispatch_sentinel")

    if case == "success":
        discover_then_dispatch()
        assert events == ["enter", "check", "list", "check", "dispatch_sentinel", "close"]
    elif case == "listing_error":
        with pytest.raises(RuntimeError) as caught:
            discover_then_dispatch()
        assert caught.value is listing_error
        assert events == ["enter", "check", "list", "close"]
    else:
        with pytest.raises(AssertionError):
            discover_then_dispatch()
        assert events == ["enter", "check", "list", "check", "close"]


def _independent_pinned_qwen_prompt(source, prompt):
    """Render pinned source template independently; never call prepared helpers."""
    from jinja2 import StrictUndefined
    from jinja2.sandbox import SandboxedEnvironment
    from tokenizers import Tokenizer

    descriptor = source.tokenizer_descriptor
    assert hashlib.sha256(descriptor["model"]).hexdigest() == source.tokenizer_digest
    assert descriptor["chat_template"], "pinned Qwen chat template missing; no fallback"
    environment = SandboxedEnvironment(undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)

    def refuse(message):
        raise AssertionError(message)

    environment.globals["raise_exception"] = refuse
    rendered = environment.from_string(descriptor["chat_template"]).render(
        messages=[{"role": "user", "content": prompt}], tools=None,
        add_generation_prompt=True, bos_token=descriptor["bos_token"],
        eos_token=descriptor["eos_token"])
    assert rendered == (
        "<|im_start|>system\n"
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        f"<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    tokenizer = Tokenizer.from_buffer(descriptor["model"])
    assert tokenizer.truncation is None and tokenizer.padding is None
    ids = tuple(tokenizer.encode(rendered).ids)
    assert type(descriptor["add_bos_token"]) is bool
    if descriptor["add_bos_token"]:
        ids = (descriptor["bos_token_id"],) + ids
    return ids


def _independent_pinned_qwen_hello(source):
    ids = _independent_pinned_qwen_prompt(source, "Hello")
    assert len(ids) == 30, "pinned source ChatML/BOS/generation rendering must yield 30 tokens"
    return ids


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("PLLM_RUN_GKM_CORRECTED_PROMPT") != "1",
                    reason="opt-in pinned offline GKM corrected Hello complete checkpoint")
def test_pinned_qwen_corrected_prompt(tmp_path, monkeypatch, record_property):
    deadline = _CorrectedPromptDeadline()
    # Two separate one-request topologies, never a stretched one-request lease.
    # Each helper retires its oracle, accepted capture, audit and allowance before
    # the next adapter's admission and source custody begin.
    for adapter in ("sdk", "sidecar"):
        with monkeypatch.context() as scoped:
            _pinned_qwen_corrected_prompt_adapter(
                tmp_path / adapter, scoped,
                lambda key, value: record_property(f"{adapter}.{key}", value),
                adapter=adapter, deadline=deadline)


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("PLLM_RUN_GKM_CANONICAL_CONFORMANCE") != "1",
                    reason="opt-in unrun canonical complete-request definition; separate permission required")
def test_pinned_qwen_canonical_complete_request(tmp_path, monkeypatch, record_property):
    from examples.papers.gkm import benchmark_experiment

    with monkeypatch.context() as scoped:
        _pinned_qwen_corrected_prompt_adapter(
            tmp_path, scoped, record_property, adapter="sdk", deadline=_CorrectedPromptDeadline(),
            cohort_experiment=benchmark_experiment(), declared_input_capacity=32)


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("PLLM_RUN_GKM_CANONICAL_CONFORMANCE") != "1",
                    reason="opt-in unrun canonical final-barrier definition; separate permission required")
def test_pinned_qwen_canonical_final_barrier_failure(tmp_path, monkeypatch, record_property):
    from examples.papers.gkm import benchmark_experiment

    # Fresh admission/client and one-request budget; never spend success's lease.
    with monkeypatch.context() as scoped:
        _pinned_qwen_corrected_prompt_adapter(
            tmp_path, scoped, record_property, adapter="sdk", deadline=_CorrectedPromptDeadline(),
            cohort_experiment=benchmark_experiment(), declared_input_capacity=32,
            final_barrier_failure=True)


def _canonical_failure_note(error, *, guard=None, stopped=None, deadline=None, finished=None):
    """Best-effort scalar diagnostics only; never replace the primary failure."""
    def attribute(owner, name):
        try:
            return getattr(owner, name, None)
        except BaseException:
            return None

    def text(value, limit):
        return value[:limit] if type(value) is str else "unknown"

    def byte_count(value):
        return str(value) if type(value) is int and 0 <= value < 10**32 else "unknown"

    try:
        observation = attribute(guard, "failure_observation")
        if type(observation) is not dict:
            observation = {}
        try:
            cancelled = stopped.is_set()
        except BaseException:
            cancelled = None
        stopped_value = str(cancelled) if type(cancelled) is bool else "unknown"
        remaining = "unknown"
        expires = attribute(deadline, "expires")
        if type(expires) in (int, float):
            try:
                delta = expires - time.monotonic()
                if math.isfinite(expires) and math.isfinite(delta):
                    remaining = format(delta, ".6g")
            except BaseException:
                pass
        finish_count = "unknown"
        if type(finished) is list:
            if not finished:
                finish_count = "0"
            elif (len(finished) == 1 and type(finished[0]) is str
                  and finished[0] == "finished"):
                finish_count = "1"
        note = (
            "canonical_failure: guard.error=" + text(attribute(guard, "error"), 256)
            + "; guard.error_class=" + text(attribute(guard, "error_class"), 64)
            + "; stopped.is_set=" + stopped_value
            + "; pressure=" + text(observation.get("pressure"), 64)
            + "; available_bytes=" + byte_count(observation.get("available_bytes"))
            + "; swap_used_bytes=" + byte_count(observation.get("swap_used_bytes"))
            + "; deadline_remaining_seconds=" + remaining
            + "; native_finish_count=" + finish_count
            + "; peer_cancelled_or_deadline=unknown"
        )
        error.add_note(note[:1024])
    except BaseException:
        pass


def test_canonical_failure_note_preserves_primary_exception():
    primary = RuntimeError("primary")
    with pytest.raises(RuntimeError) as caught:
        try:
            raise primary
        except BaseException as error:
            original_traceback = error.__traceback__
            _canonical_failure_note(error, finished=["finished"])
            assert error.__traceback__ is original_traceback
            raise
    assert caught.value is primary
    assert caught.value.__traceback__ is original_traceback
    assert len(primary.__notes__) == 1
    assert "native_finish_count=1;" in primary.__notes__[0]

    class BrokenNote(RuntimeError):
        def add_note(self, note):
            raise BaseException("diagnostic failure")

    primary = BrokenNote("primary")
    with pytest.raises(BrokenNote) as caught:
        try:
            raise primary
        except BaseException as error:
            _canonical_failure_note(error)
            raise
    assert caught.value is primary


def test_canonical_failure_note_whitelists_and_bounds_values():
    guard = SimpleNamespace(error="e" * 257, error_class="c" * 65,
                            failure_observation={"pressure": "p" * 65,
                                "available_bytes": 123, "swap_used_bytes": 0,
                                "private": "must-not-appear"})
    error = RuntimeError("primary")
    _canonical_failure_note(error, guard=guard, stopped=threading.Event(),
                            deadline=SimpleNamespace(expires=time.monotonic() + 10), finished=[])
    note, = error.__notes__
    assert len(note) <= 1024
    assert "guard.error=" + "e" * 256 + ";" in note
    assert "guard.error_class=" + "c" * 64 + ";" in note
    assert "pressure=" + "p" * 64 + ";" in note
    assert "available_bytes=123; swap_used_bytes=0;" in note
    assert "stopped.is_set=False;" in note and "native_finish_count=0;" in note
    assert "deadline_remaining_seconds=unknown;" not in note
    assert "must-not-appear" not in note and "private" not in note
    for malformed in (True, -1, float("nan"), float("inf"), object()):
        guard.error = guard.error_class = malformed
        guard.failure_observation = dict(pressure=malformed, available_bytes=malformed,
                                         swap_used_bytes=malformed)
        error = RuntimeError("primary")
        _canonical_failure_note(error, guard=guard,
                                deadline=SimpleNamespace(expires=malformed),
                                finished=["finished", "finished"])
        note, = error.__notes__
        for field in ("guard.error", "guard.error_class", "pressure", "available_bytes",
                      "swap_used_bytes", "native_finish_count"):
            assert field + "=unknown;" in note
        if type(malformed) is not int:
            assert "deadline_remaining_seconds=unknown;" in note
    error = RuntimeError("primary")
    _canonical_failure_note(error, guard=SimpleNamespace(failure_observation="unusable"),
                            stopped=SimpleNamespace(is_set=lambda: "not a boolean"),
                            deadline=SimpleNamespace(expires="not a scalar"), finished=[object()])
    note, = error.__notes__
    for field in ("pressure", "available_bytes", "swap_used_bytes", "stopped.is_set",
                  "deadline_remaining_seconds", "native_finish_count"):
        assert field + "=unknown;" in note


def test_canonical_failure_note_missing_state_never_masks_primary():
    class Unusable:
        def __getattribute__(self, name):
            raise BaseException("unusable diagnostic state")

        def __repr__(self):
            raise AssertionError("must not render arbitrary objects")

        def __format__(self, spec):
            raise AssertionError("must not format arbitrary objects")

    for state in (None, Unusable()):
        error = RuntimeError("primary")
        _canonical_failure_note(error, guard=state, stopped=state, deadline=state,
                                finished=state)
        note, = error.__notes__
        assert len(note) <= 1024
        for field in ("guard.error", "guard.error_class", "stopped.is_set", "pressure",
                      "available_bytes", "swap_used_bytes", "deadline_remaining_seconds",
                      "native_finish_count"):
            assert field + "=unknown;" in note
        assert note.endswith("peer_cancelled_or_deadline=unknown")


def test_canonical_failure_note_retains_no_payload_objects():
    class Payload:
        def __repr__(self):
            raise AssertionError("must not render payload")

    payload = Payload()
    reference = weakref.ref(payload)
    guard = SimpleNamespace(error=payload, error_class=payload,
                            failure_observation=dict(pressure=payload, available_bytes=payload,
                                                     swap_used_bytes=payload, private=payload))
    error = RuntimeError("primary")
    _canonical_failure_note(error, guard=guard, finished=[])
    del guard, payload
    assert reference() is None
    note, = error.__notes__
    assert type(note) is str and len(note) <= 1024


def _canonical_final_barrier_request(client, monkeypatch, deadline, captured, records, audit_owner,
                                     finished):
    """Same genuine native post-finish/pre-publication seam as delegated SDK tests."""
    from pllm.runtime.delegated_source import AdmittedSource
    from test_delegated_sdk import active_sessions

    original = AdmittedSource.load_transport
    observed = []

    class FinalBarrier:
        def __init__(self, native):
            self.native = native

        def __getattr__(self, name):
            return getattr(self.native, name)

        def finish(self):
            self.native.finish()  # Real verification; no fabricated core/witness/acceptance.
            finished.append("finished")
            raise ValueError("injected canonical final barrier failure")

    def failed_barrier(source, *args, **kwargs):
        native = original(source, *args, **kwargs)
        return FinalBarrier(native) if kwargs.get("worker") is None else native

    try:
        with monkeypatch.context() as scoped:
            scoped.setattr(AdmittedSource, "load_transport", failed_barrier)
            client._core.timeout = deadline.remaining()
            with pytest.raises(ValueError, match="injected canonical final barrier failure"):
                with client.responses.create(input="Hello", max_output_tokens=OUTPUTS,
                                             stream=True) as stream:
                    for event in stream:
                        observed.append(event)
            deadline.remaining()
            assert finished == ["finished"]
            assert observed == captured == records == []
            assert audit_owner.claimed and audit_owner.accepted is None
            assert not client._core.records and client._core._active is None
            assert client._core.audit.generation_completed_responses == 0
            assert active_sessions(client._core) == [0, 0]
    finally:
        assert AdmittedSource.load_transport is original


def _pinned_qwen_corrected_prompt_adapter(tmp_path, monkeypatch, record_property, *, adapter, deadline,
                                         cohort_experiment=None, declared_input_capacity=30,
                                         final_barrier_failure=False):
    """Separate current-request qualification; legacy checkpoint cohort stays historical.

    Future launch requires explicit permission, coherent wheel and physical
    headroom. Opt-in is not permission to bypass ordinary source/memory admission.
    """
    finished = []
    guard = stopped = None
    # Import candidate configuration ONLY after opt-in. Never construct alternate
    # token-vector requests, pipelines or execution overrides for this cohort.
    if cohort_experiment is None:
        from examples.benchmarks.gkm_corrected_prompt import experiment as saved
    else:
        saved = cohort_experiment
    from pllm import Deployment, OpenAI
    from pllm.runtime import benchmark_memory as memory, benchmark_response_audit as audit, delegated_source
    from pllm.runtime.safetensors_store import SafeTensorStore
    from test_delegated_sdk import active_sessions

    experiment = saved.with_params(deployment=Deployment.local(root=str(tmp_path / "roles")))
    _corrected_prompt_cohort_binding(experiment, cohort_experiment=cohort_experiment,
                                     declared_input_capacity=declared_input_capacity)
    assert not final_barrier_failure or (cohort_experiment is not None and adapter == "sdk")
    cache = Path(HF_HUB_CACHE).expanduser().resolve()
    snapshot = cache / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / PIN
    if not snapshot.is_dir():
        pytest.skip(f"missing pinned offline checkpoint cache: {snapshot}; no download/fallback")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model = experiment.pipeline.model
    assert model == saved.pipeline.model
    assert model.source == MODEL
    assert model.local_files_only and model.revision == PIN
    linear = experiment.pipeline.components["linear"].params
    assert linear["capacity"] == "decoder" and linear["sharing"] == "full"
    assert linear.get("execution") is None
    assert (experiment.budget.requests, experiment.budget.max_input_tokens,
            experiment.budget.max_new_tokens) == (1, declared_input_capacity, OUTPUTS)
    assert experiment.pipeline.digest() == saved.pipeline.digest()

    def forbidden(*args, **kwargs):
        raise AssertionError("corrected checkpoint values loaded before memory admission")

    with monkeypatch.context() as early:
        early.setattr(delegated_source, "_source_float_frame", forbidden)
        early.setattr(delegated_source.AdmittedSource, "load_transport", forbidden)
        early.setattr(SafeTensorStore, "get", forbidden)
        early.setattr(delegated_source._AdmittedTensorStore, "get", forbidden)
        source, estimate, report, workspace, extra = _corrected_prompt_memory_admission(
            experiment, snapshot, check=deadline.remaining, cohort_experiment=cohort_experiment,
            declared_input_capacity=declared_input_capacity)

    pins = estimate["gkm_admission"]
    assert source.model == model and source.source_lock["commit"] == PIN
    for key, value in {
        "source_lock_digest": source.source_lock_digest,
        "checkpoint_digest": source.checkpoint_digest,
        "tokenizer_digest": source.tokenizer_digest,
        "decoder_contract_digest": source.contract_digest,
        "runtime_contract_digest": source.runtime_contract_digest,
        "numeric_profile": source.contract["numeric_profile"],
        "local_numeric_profile": source.contract["local_numeric_profile"],
        "max_input_tokens": declared_input_capacity, "max_output_tokens": OUTPUTS,
    }.items():
        assert pins[key] == value
    assert source.configuration_digest == experiment.configuration_digest()
    assert source.composition_digest == experiment.pipeline.digest()
    assert source.contract["input_rows"] == declared_input_capacity
    assert source.contract["decode_steps"] == 1
    assert source.contract["numeric_profile"] == (
        "gkm.nearest-even.2048.i16.ring64.signed.f32-before-div22.le-finite-f32.sha256.secp256k1.v1")
    assert source.contract["local_numeric_profile"] == (
        "semantic.float32.dense-full-kv.client-bias-after-div22.v1")
    runtime = source.runtime_contract(experiment, 30, OUTPUTS)
    request_contract = json.loads(runtime)["decoder"]
    if cohort_experiment is None:
        assert runtime == source.runtime_contract_bytes
        assert request_contract == source.contract
    else:
        # Admission/session envelope remains 32; real source-rendered request is
        # 30 prefill + one feedback, never padded to the declaration's ceiling.
        assert source.runtime_contract(experiment, declared_input_capacity, OUTPUTS) == (
            source.runtime_contract_bytes)
        assert runtime != source.runtime_contract_bytes
        assert request_contract["input_rows"] == 30 and request_contract["decode_steps"] == 1
        for key in ("numeric_profile", "local_numeric_profile"):
            assert request_contract[key] == source.contract[key]
        assert json.loads(runtime)["configuration"] == experiment.configuration_digest()
        assert json.loads(runtime)["composition"] == experiment.pipeline.digest()

    stopped, clients = threading.Event(), []

    abort = _corrected_prompt_abort(stopped, clients)
    guard = _corrected_prompt_watchdog(report, abort, deadline)

    def check():
        if stopped.is_set():
            raise memory.BenchmarkMemoryError(guard.error or "corrected checkpoint test cancelled")
        guard.check()

    captured, salt = [], os.urandom(32)
    observer = SelectionCommitments(salt, max_selections=OUTPUTS)
    owners = ExitStack()
    try:
        # Reuse process-wide incremental-owner ledger. It accounts the allowance
        # against live capacity, but cannot enforce allocator/BLAS RSS limits.
        allowance = owners.enter_context(_corrected_prompt_extra_allowance(extra))
        guard.start()
        check()
        ids = _independent_pinned_qwen_hello(source)
        check()
        gc.collect()  # Independent tokenizer/template phase retired before arrays.
        check()
        tensors = AdmittedTensors(source, check=check)
        tensors.verify_lock()
        expected = clear_decoder(source.config, tensors, ids, OUTPUTS - 1, check=check,
                                 selection_observer=observer)
        assert [row["position"] for row in observer.selections] == [30, 31]
        cfg = source.config
        head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
        for row, position in zip(observer.selections, (30, 31), strict=True):
            assert row["checked_values"] == (cfg["vocab_size"] + 2 * cfg["num_hidden_layers"]
                                             * position * cfg["num_key_value_heads"] * head_dim)
        tensors.verify_lock()
        with audit.response_state_audit(salt, runtime_kind="gkm") as records:
            audit_owner, caller_thread = audit._GKM_OWNER, threading.get_ident()

            def capture(result):
                assert audit._GKM_OWNER is audit_owner and not audit_owner.closed
                assert (threading.get_ident() == caller_thread) == (adapter == "sdk")
                captured.append(result)

            with OpenAI(experiment=experiment, timeout=deadline.remaining()) as client:
                topology = client._owned_topology
                clients.append(client)
                client._core._result_hook = capture
                _corrected_prompt_discover(client, experiment, source, check)
                # Ordinary one-use preparation remains runtime authority. Oracle
                # IDs never enter request, prepared payload or transport inputs.
                if final_barrier_failure:
                    _canonical_final_barrier_request(
                        client, monkeypatch, deadline, captured, records, audit_owner, finished)
                else:
                    response, value = _corrected_prompt_dispatch(client, adapter, deadline)
                    assert value["status"] == "incomplete"
                    assert value["incomplete_details"] == {"reason": "max_output_tokens"}
                actual = client._core._ensure_source()
                for attribute in ("model", "config_bytes", "contract_bytes", "experiment_bytes",
                                  "runtime_contract_bytes", "source_lock_digest", "checkpoint_digest",
                                  "tokenizer_digest", "configuration_digest", "composition_digest"):
                    assert getattr(actual, attribute) == getattr(source, attribute)
                if not final_barrier_failure:
                    result, = captured
                    assert_complete_result(result, expected)
                    assert result.executed == ids + result.selected[:-1]
                    assert result.position == 31 and len(result.selected) == OUTPUTS
                    acceptance = json.loads(result.acceptance)
                    assert acceptance["schema_version"] == "pllm.gkm.sdk-acceptance.v1"
                    assert acceptance["sharing"] == "full"
                    assert acceptance["contract"] == hashlib.sha256(
                        b"pllm.gkm.sdk-contract.v1\0" + runtime).hexdigest()
                    assert value["usage"]["input_tokens"] == 30
                    assert value["usage"]["output_tokens"] == OUTPUTS
                    text = "".join(part["text"] for item in value["output"]
                                   for part in item.get("content", []) if part["type"] == "output_text")
                    check()
                    assert text == source.tokenizer().decode(list(result.selected))
                    check()
                assert active_sessions(client._core) == [0, 0]
                roles = topology.statuses
                assert {role.role for role in roles} == {"worker_a", "worker_b"}
                assert len({role.pid for role in roles}) == 2
                assert all(role.running and role.pid != os.getpid() for role in roles)
                assert records == []
                check()
            assert all(not status.running for status in topology.statuses)
        tensors.verify_lock()
        if final_barrier_failure:
            assert records == captured == []
        else:
            assert records == [observer.expected_record(request_contract)]
        assert audit_owner.closed and audit._GKM_OWNER is None
        check()
        for key, value in {
            "cohort": ("pinned_qwen_corrected_prompt" if cohort_experiment is None else
                       "pinned_qwen_canonical_final_barrier_failure" if final_barrier_failure else
                       "pinned_qwen_canonical_complete_request"), "model_revision": PIN,
            "configuration_digest": source.configuration_digest,
            "composition_digest": source.composition_digest,
            "config_digest": source.config_digest, **pins,
            "input_tokens": 30, "executed_positions": 31, "output_tokens": OUTPUTS,
            "declared_input_capacity": declared_input_capacity,
            "sharing": "full", "execution": "scalar", "oracle_row_block": ROW_BLOCK,
            "oracle_workspace_estimate": workspace, "oracle_and_audit_allowance_bytes": extra,
            "checked_selections": len(observer.selections),
            "checked_selection_float32_values": sum(row["checked_values"] for row in observer.selections),
        }.items():
            record_property(key, value)
    except BaseException as error:
        _canonical_failure_note(error, guard=guard, stopped=stopped, deadline=deadline,
                                finished=finished)
        from pllm.runtime.delegated_protocol import clear_failure_frames

        # Failed decoder/tokenizer frames must not keep payloads beyond refund.
        clear_failure_frames(error)
        raise
    finally:
        # OpenAI context cancels/joins roles on exceptions; watchdog cancellation
        # also reaches any live attempt. Closing guard never grants new work.
        try:
            guard.close()
        finally:
            try:
                captured.clear()
                clients.clear()
                expected = result = response = client = actual = tensors = source = None
                app = http = value = text = None
                gc.collect()  # Drop references; not proof of physical reclamation.
            finally:
                owners.close()
    assert allowance._exited
    check()
    record_property("maximum_swap_growth_bytes", guard.maximum_swap_growth_bytes)
