import asyncio
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from collections import Counter
from threading import get_ident
from time import perf_counter
from types import SimpleNamespace
from weakref import WeakSet, ref

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_share_handoff as handoff
from examples.benchmarks import qwen_bumblebee_trained_key as trained
from pllm.runtime.benchmark_memory import BenchmarkMemoryError, ResourcePolicyReadings
from pllm.runtime.benchmark_resources import ResourcePolicyViolation
from pllm.runtime.framing import encode_frame
from pllm.runtime.quantization import quantize_activation_per_row, quantize_weight_per_row
from pllm.runtime.host_swap import host_snapshot
from pllm.runtime.safetensors_store import FLOAT_DTYPES, SafeTensorStore


@pytest.fixture
def sparse_staged_source(tmp_path):
    path = tmp_path / "model.safetensors"
    def write(change=None, *, full=False):
        shapes = dict(trained.STAGED_TENSORS)
        if full:
            shapes.update(trained._pinned_tensor_shapes())
        header = {}
        end = 0
        for key, shape in shapes.items():
            start = end
            end += 2 * int(np.prod(shape))
            header[key] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [start, end]}
        entries = json.loads(json.dumps(header))
        if change:
            change(entries)
        encoded = json.dumps(entries, separators=(",", ":")).encode()
        padding = trained.CHECKPOINT_BYTES - end - 8 - len(encoded) if full else -len(encoded) % 8
        assert padding >= 0
        encoded += b" " * padding
        with path.open("wb") as file:
            file.write(struct.pack("<Q", len(encoded)))
            file.write(encoded)
            base = file.tell()
            file.truncate(base + end)
            rng = np.random.default_rng(154)

            def payload(shape):
                data = rng.normal(size=shape).astype(FLOAT_DTYPES["BF16"])
                data.flat[0] = -0.0
                return data.tobytes()

            for key, shape in trained.STAGED_TENSORS.items():
                file.seek(base + header[key]["data_offsets"][0])
                if shape[0] == 151936:
                    for token in trained.TOKENS:
                        file.seek(base + token * trained.WIDTH * 2)
                        file.write(payload((trained.WIDTH,)))
                else:
                    file.write(payload(shape))
        return path, len(encoded)

    return write


@pytest.fixture
def pinned_sparse_source(sparse_staged_source, monkeypatch):
    def create(change=None):
        shard, header_bytes = sparse_staged_source(change, full=True)
        (shard.parent / "config.json").write_text(json.dumps({
            "model_type": "qwen2", "hidden_size": 896, "num_attention_heads": 14,
            "num_key_value_heads": 2, "vocab_size": 151936, "rope_theta": trained.linear.QWEN_THETA,
            "rms_norm_eps": 1e-6, "num_hidden_layers": 24, "intermediate_size": 4864,
            "tie_word_embeddings": True,
        }))
        # Match the installed HF snapshot layout: stable entry and separately
        # checked blob identity.
        blob = shard.with_suffix(".blob")
        shard.rename(blob)
        shard.symlink_to(blob.name)

        def resolve(model, *, revision, local_files_only):
            assert (model, revision, local_files_only) == (trained.linear.MODEL, trained.linear.REVISION, True)
            return SimpleNamespace(path=shard.parent)

        monkeypatch.setattr(trained, "resolve_huggingface_source", resolve)
        return shard, header_bytes

    return create


def _clear_diagnostic_fixture():
    x = np.zeros((5, 896), dtype=np.float32)
    w = np.zeros((128, 896), dtype=np.float32)
    bias = np.zeros(128, dtype=np.float32)
    gamma = np.ones(896, dtype=np.float32)
    x[:, 0] = 1
    w[:, 0] = 1
    return x, w, bias, gamma


def test_clear_precision_profiles_oracle_zero_and_no_fallback():
    from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear

    x, w, bias, gamma = _clear_diagnostic_fixture()
    report = clear.diagnose(x, w, bias, gamma)
    assert report["shape"] == [1, 2, 5, 64]
    assert report["thresholds"] == {"nrmse": 0.05, "max_over_reference_rms": 0.25, "nrmse_delta": 0.01}
    fixed, restricted = report["profiles"].values()
    assert fixed["public_scale_floor"] == .25 and restricted["public_scale_floor"] == 2**-24
    assert fixed["exact_codes"] == restricted["exact_codes"] == 640
    assert min(restricted["fraction_bits"]) >= 5
    assert set(fixed["max_abs_error_parts"]) == {"activation", "weight", "bias", "rotation"}
    x[:, 0] = .125
    profiles = clear.diagnose(x, w, bias, gamma)["profiles"]
    assert profiles["fixed"] == {"status": "accuracy"}
    assert profiles["restricted"]["status"] == "pass"
    x[0, 0] = 2**-24
    assert clear.diagnose(x, w, bias, gamma)["profiles"]["restricted"] == {"status": "underfloor"}
    x.fill(0)
    zero = clear.diagnose(x, w, bias, gamma)
    assert zero["high_precision_q8"] == {"nrmse": 0, "max_over_reference_rms": 0}
    assert all(p["exact_codes"] == 640 for p in zero["profiles"].values())
    np.testing.assert_array_equal(clear._codes(np.array([-1.5, -.5, .5, 1.5]), 1.), [-2, 0, 0, 2])
    with pytest.raises(clear.ProfileRefusal, match="code_range"):
        clear._codes(np.array([127.5]), 1.)
    bias.fill(np.finfo(np.float32).max)
    assert all(p == {"status": "public_wrap"} for p in clear.diagnose(x, w, bias, gamma)["profiles"].values())
    bias.fill(0)
    gamma[0] = 0
    x[0, 0] = 1
    with pytest.raises(ValueError, match="outside RMSNorm domain"):
        clear.diagnose(x, w, bias, gamma)


def test_clear_combined_box_support_matches_extreme_codes():
    import itertools

    weights = np.array([[127, -127], [127, -127]], dtype=np.int8)
    extra = np.array([1, 2])
    cosine = sine = np.array([1., 0.])
    rotation, _, _, _, bound = trained.linear._fixed_point_rotation(
        weights, np.ones(2), cosine, sine, 2,
        extra_bound=extra, combined_support=True,
    )
    diagonal, cross, partner = rotation
    extreme = 0
    for x0, x1, b0, b1 in itertools.product((-127, 127), (-127, 127), (-1, 1), (-2, 2)):
        unrotated = weights.astype(np.int64) @ [x0, x1] + [b0, b1]
        extreme = max(extreme, int(np.max(np.abs(diagonal * unrotated + cross * unrotated[partner]))))
    triangle = np.max(np.abs(diagonal) * (127 * np.abs(weights.astype(np.int64)).sum(axis=1) + extra)
                      + np.abs(cross) * (127 * np.abs(weights[partner].astype(np.int64)).sum(axis=1) + extra[partner]))
    assert extreme == bound == 768
    assert triangle == 16_516_864 and bound < triangle


def test_clear_zero_reference_with_nonzero_q8_publishes_finite_refusals():
    from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear

    x, w, bias, gamma = _clear_diagnostic_fixture()
    w[:, 1] = 2
    bias.fill(-1)
    report = clear.diagnose(x, w, bias, gamma)
    assert report["nrmse_delta_available"] is False
    comparator = report["high_precision_q8"]
    assert comparator["status"] == "zero_reference_mismatch" and comparator["max_abs_error"] > 0
    assert report["profiles"] == {name: {"status": "accuracy"} for name in ("fixed", "restricted")}
    json.dumps(report, allow_nan=False)


def test_clear_source_pin_and_late_oracle_failure_publish_nothing(
        tmp_path, pinned_sparse_source, admitted_darwin, monkeypatch):
    from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear

    shard, _ = pinned_sparse_source()
    pin = _independent_k_source_pin(shard)
    out = tmp_path / "clear-report.json"
    monkeypatch.setattr(trained, "_run_projection", lambda *_a, **_kw: pytest.fail("BFV started"))
    monkeypatch.setattr(sys, "argv", ["clear", "--output", str(out), "--expected-source-sha256", "1" * 64])
    with pytest.raises(ValueError, match="independently supplied pin"):
        clear.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", ["clear", "--output", str(out), "--expected-source-sha256", pin])
    original = clear._scalar_key

    def final_lane(position, lane, *args):
        return original(position, lane, *args) + (position == 4 and lane == 127)

    monkeypatch.setattr(clear, "_scalar_key", final_lane)
    with pytest.raises(RuntimeError, match="integer oracle disagreement"):
        clear.main()
    assert not out.exists() and not list(tmp_path.glob(".clear-report.json*"))
    monkeypatch.setattr(clear, "_scalar_key", original)
    clear.main()
    result = json.loads(out.read_bytes())
    assert result["complete"] and result["source_sha256"] == pin
    assert result["resource_quote"]["launch_available_bytes"] == 3_741_725_288
    assert set(result["profiles"]) == {"fixed", "restricted"}


def test_clear_wide_codebook_boundary_accuracy_and_refusal():
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    x, w, bias, gamma = _clear_diagnostic_fixture()
    x[:, 0] = .125  # Half an INT8 step; radix-255 represents it exactly.
    report = wide.diagnose(x, w, bias, gamma)
    assert report["profiles"]["int8"] == {"status": "accuracy", "exact_codes": 640}
    assert report["profiles"]["radix255"]["status"] == "pass"
    assert report["profiles"]["radix255"]["exact_codes"] == 640
    json.dumps(report, allow_nan=False)
    x[:, 0] = 0
    report = wide.diagnose(x, w, bias, gamma)
    assert not report["nrmse_delta_available"]
    assert all(row["nrmse"] == 0 and row["exact_codes"] == 640 for row in report["profiles"].values())
    bias.fill(np.finfo(np.float32).max)
    assert wide.diagnose(x, w, bias, gamma)["profiles"] == {
        name: {"status": "public_certificate"} for name in wide.PROFILES
    }


def test_pinned_wide_row_preflight(pinned_sparse_source):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    shard, _ = pinned_sparse_source()
    pin = _independent_k_source_pin(shard)
    x, w, bias, accounting, gamma = trained._bounded_checkpoint(
        expected_source_digest=pin, include_norm=True,
    )
    ids = dict(source_sha256=accounting["verified_source_sha256"], session=b"s" * 32, request=b"r" * 32)
    for profile, limb_count in (("int8", 1), ("radix255", 2)):
        weights, rows = wide.prepare_pinned_rows(x, w, bias, gamma, profile=profile, **ids)
        assert not weights.values.flags.writeable and not weights.scales.flags.writeable
        assert [(binding.phase, binding.position) for binding, _, _ in rows] == list(trained.SCHEDULE)
        operations = set()
        for row, (binding, client_bias, digits) in zip(x, rows, strict=True):
            assert len(digits) == len(binding.limbs()) == limb_count
            assert not client_bias.flags.writeable and all(not digit.flags.writeable for digit in digits)
            words = sum(
                (weights.values.astype(np.int64) @ digit.astype(np.int64)) * limb.multiplier
                for digit, limb in zip(digits, binding.limbs(), strict=True)
            )
            signed = binding.wide_row(0, words.astype("<u8"), client_bias).view("<i8").ravel()
            assert signed.tolist() == wide._scalar_oracle(
                row, weights, bias, binding.codebook, binding.position, binding.target_scale,
            )
            operations.update(limb.operation() for limb in binding.limbs())
        assert len(operations) == limb_count * len(trained.SCHEDULE)
        for changed in ({"source_sha256": "1" * 64}, {"session": b"t" * 32}, {"request": b"u" * 32}):
            _, other = wide.prepare_pinned_rows(x, w, bias, gamma, profile=profile, **(ids | changed))
            assert all(limb.operation() not in operations for row, _, _ in other for limb in row.limbs())
    invalid = x.copy()
    invalid[-1, 0] = np.finfo(np.float32).max
    with pytest.raises(ValueError, match="outside RMSNorm domain"):
        wide.prepare_pinned_rows(invalid, w, bias, gamma, profile="int8", **ids)
    with pytest.raises(ValueError, match="invalid public codebook"):
        wide.prepare_pinned_rows(x, w, bias, gamma, profile="auto", **ids)


def test_clear_wide_codebook_pinned_publication_gates(
        tmp_path, pinned_sparse_source, admitted_darwin, monkeypatch):
    from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    shard, _ = pinned_sparse_source()
    pin = _independent_k_source_pin(shard)
    out = tmp_path / "wide-report.json"
    with pytest.raises(ValueError, match="independently supplied pin"):
        clear.publish(out, "1" * 64, wide.diagnose)
    assert not out.exists()
    oracle = wide._scalar_oracle

    def bad_oracle(row, weights, bias, book, position, target):
        codes = oracle(row, weights, bias, book, position, target)
        codes[-1] += position == trained.SCHEDULE[-1][1]
        return codes

    with monkeypatch.context() as scoped:
        scoped.setattr(wide, "_scalar_oracle", bad_oracle)
        with pytest.raises(RuntimeError, match="signed integer oracle disagreement"):
            clear.publish(out, pin, wide.diagnose)
    assert not out.exists()
    snapshot = host_swap.host_snapshot()
    final_observation = trained.ExecutionResourceScope._final_observation
    final_sample = False
    with monkeypatch.context() as scoped:
        def swap_at_final_sample(scope):
            nonlocal final_sample
            stage = scope.publication
            if stage.file_state == "PUBLISHED":
                assert stage.destination.is_file() and stage.destination != out
                assert not out.exists()
                final_sample = True
            return final_observation(scope)

        scoped.setattr(host_swap, "host_snapshot", lambda: {
            **snapshot, "swap_used_bytes": snapshot["swap_used_bytes"] + int(final_sample),
        })
        scoped.setattr(trained.ExecutionResourceScope, "_final_observation", swap_at_final_sample)
        with pytest.raises(ResourcePolicyViolation, match="swap growth"):
            clear.publish(out, pin, wide.diagnose)
    assert final_sample and not out.exists() and not list(tmp_path.glob(".wide-report.json*"))
    clear.publish(out, pin, wide.diagnose)
    report = json.loads(out.read_bytes())
    assert report["complete"] and report["source_sha256"] == pin
    assert report["resource_policy"]["launch_available_bytes"] == 3_741_725_288
    assert set(report["profiles"]) == set(wide.PROFILES)


def _public_rope_fixture():
    weights = np.full((trained.CHANNELS, trained.WIDTH), 127 / 128, dtype=np.float32)
    bias = np.full(trained.CHANNELS, 3_000_000 / 8192, dtype=np.float32)
    activations = np.zeros((len(trained.SCHEDULE), trained.WIDTH), dtype=np.float32)
    activations[:, 0] = 127 / 64
    return activations, weights, bias


def test_public_bias_plan_accepts_old_refusal_without_private_precision():
    from pllm.runtime.quantization import QuantizedActivation

    inputs, fp_weights, bias = _public_rope_fixture()
    weights = trained.QuantizedWeight(np.full(fp_weights.shape, 127, dtype=np.int8),
                                      np.full(trained.CHANNELS, 1 / 128, dtype=np.float32), 8)
    schedule = trained.SCHEDULE[:1]
    setup = trained._public_rope_setup(bias, weights, schedule)
    public, = trained._read_public_rope_setup(setup, weights, schedule)
    with pytest.raises(ValueError, match="no-wrap BFV range"):
        trained._biased_plan(weights, bias, 1 / 64, 0)
    first = trained._biased_plan(weights, bias, 1 / 64, 0, public_plan=public)
    second = trained._biased_plan(weights, bias, 1 / 32, 0, public_plan=public)
    assert first[0] is second[0] and first[2] == second[2] == 4
    assert first[4] == 279_225_344
    assert int(first[3][0]) == 3_000_000 and int(second[3][0]) == 1_500_000
    codes = np.zeros((1, trained.WIDTH), dtype=np.int8)
    codes[0, 0] = 127
    activation = QuantizedActivation(codes, np.array([1 / 64], dtype=np.float32), 8, codes.shape)
    expected = trained._scalar_key_codes([0], activation, weights, bias, [4])
    assert expected.shape == (1, 2, 1, 64)
    assert np.all(expected == (127 * 127 + 3_000_000) * 16)
    assert trained._generated_rope_error(inputs[:1], fp_weights, bias, activation,
                                         weights, schedule, [first]) == dict.fromkeys(
                                             ("activation", "weight", "bias", "rotation"), 0)
    with pytest.raises(ValueError, match="public RoPE floor"):
        trained._biased_plan(weights, bias, np.nextafter(1 / 64, 0), 0, public_plan=public)
    weights.scales[:] = 1 / 64
    for bad in (setup[1:], b"?" + setup[1:], setup[:-1] + bytes([setup[-1] ^ 1]), setup):
        with pytest.raises(ValueError, match="public RoPE setup"):
            trained._read_public_rope_setup(bad, weights, schedule)


@pytest.mark.parametrize("bad", [np.zeros((1, 128), dtype=np.int64), np.zeros(128),
                                 np.full(128, -1), np.full(128, 2**64 - 1, dtype=np.uint64)])
def test_public_rope_rejects_invalid_lane_bounds(bad):
    weights = np.ones((128, 896), dtype=np.int8)
    scales = np.ones(128, dtype=np.float32)
    with pytest.raises(ValueError, match="invalid public RoPE"):
        trained.linear._generated_rotation(weights, scales, (0,), extra_bound=bad)


def test_public_rope_signed_boundary_and_ties():
    weights = trained.QuantizedWeight(np.zeros((128, 896), dtype=np.int8), np.ones(128, dtype=np.float32), 8)
    # Position 0 uses an exact coefficient of 16 at the smallest precision.
    edge = trained.MODULUS // 32
    assert trained.linear._generated_rotation(
        weights.values, weights.scales, (0,), extra_bound=np.full(128, edge)
    )[2] == 4
    with pytest.raises(ValueError, match="signed BFV range"):
        trained.linear._generated_rotation(weights.values, weights.scales, (0,), extra_bound=np.full(128, edge + 1))
    bias = np.full(128, 1.5 / 64, dtype=np.float32)
    schedule = trained.SCHEDULE[:1]
    plan, = trained._read_public_rope_setup(trained._public_rope_setup(bias, weights, schedule), weights, schedule)
    assert np.all(trained._biased_plan(weights, bias, 1 / 64, 0, public_plan=plan)[3] == 2)


def test_public_rope_underfloor_refuses_before_launch(monkeypatch):
    from pllm.runtime.quantization import QuantizedActivation

    inputs, fp_weights, bias = _public_rope_fixture()
    codes = np.zeros(inputs.shape, dtype=np.int8)
    scales = np.full(len(inputs), 1 / 128, dtype=np.float32)
    monkeypatch.setattr(trained, "quantize_activation_per_row", lambda *_a, **_kw:
                        QuantizedActivation(codes, scales, 8, codes.shape))
    monkeypatch.setattr(trained, "quantize_weight_per_row", lambda *_a, **_kw: trained.QuantizedWeight(
        np.full(fp_weights.shape, 127, dtype=np.int8), np.full(128, 1 / 128, dtype=np.float32), 8,
    ))
    monkeypatch.setattr(trained.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("provider launched"))
    with pytest.raises(ValueError, match="public RoPE floor"):
        trained._run_projection(inputs, fp_weights, bias, trained.SCHEDULE, owned=True, generated_public_rope=True)


def test_public_rope_full_schedule_error_budget_and_independent_oracle(tmp_path, admitted_darwin):
    from pllm.runtime.quantization import QuantizedActivation

    inputs, fp_weights, bias = _public_rope_fixture()
    bias[1:] = 0
    x_codes = (inputs * 64).astype(np.int8)
    activation = QuantizedActivation(x_codes, np.full(len(inputs), 1 / 64, dtype=np.float32), 8, inputs.shape)
    weights = trained.QuantizedWeight((fp_weights * 128).astype(np.int8),
                                      np.full(128, 1 / 128, dtype=np.float32), 8)
    schedule = trained.SCHEDULE
    setup = trained._public_rope_setup(bias, weights, schedule)
    public = trained._read_public_rope_setup(setup, weights, schedule)
    positions = [position for _, position in schedule]
    plans = [trained._biased_plan(weights, bias, scale, pos, public_plan=plan)
             for scale, pos, plan in zip(activation.scales, positions, public, strict=True)]
    quote = trained._generated_rope_error(inputs, fp_weights, bias, activation, weights, schedule, plans)
    fixed = []
    base = activation.values.astype(np.int64) @ weights.values.astype(np.int64).T
    for row, (rotation, _, _, bias_codes, _) in enumerate(plans):
        residues = trained.linear._rotate_codes((base[row:row + 1] + bias_codes) % trained.MODULUS, *rotation)
        fixed.append(trained.centered_residues(
            trained._key_layout(residues.astype(trained.linear.SHARE_DTYPE)), trained.MODULUS,
        ))
    key = np.concatenate(fixed, axis=2)
    error = trained._check_oracle(key, positions, activation, weights, bias,
                                  [plan[2] for plan in plans], inputs, fp_weights)
    assert key.shape == (1, 2, 5, 64)
    assert 0 < error <= sum(quote.values()) <= trained.GENERATED_ERROR_BUDGET
    with pytest.raises(ValueError, match="public budget"):
        trained._generated_rope_error(inputs, fp_weights * 64, bias, activation, weights, schedule, plans)
    output = tmp_path / "refused.json"
    key[0, 0, -1, 0] += 1

    def late_oracle(_resources):
        trained._check_oracle(key, positions, activation, weights, bias,
                              [plan[2] for plan in plans], inputs, fp_weights)
        pytest.fail("corrupted decode code reached publication")

    with pytest.raises(RuntimeError, match="disagrees with scalar oracle"):
        trained._controlled_report(output, trained.bounded_resource_policy(), late_oracle)
    assert not list(tmp_path.iterdir())


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PUBLIC_ROPE") != "1", reason="opt-in public bias envelope")
@pytest.mark.parametrize("late_fault", [False, True], ids=["exact", "late-oracle-refusal"])
def test_live_generated_public_bias_rope(tmp_path, monkeypatch, late_fault):
    inputs, weights, bias = _public_rope_fixture()
    bias[1:] = 0
    output = tmp_path / "generated-public-rope.json"
    providers = []
    opened = []
    original_open = trained._open_terminal
    original_launch = trained.ExecutionResourceScope.launch

    def launch(scope, factory, command, *args, **kwargs):
        assert command[3] == "--generated-public-rope-provider"
        proc = original_launch(scope, factory, command, *args, **kwargs)
        providers.append((scope, proc))
        return proc

    def open_retired(*args):
        (scope, proc), = providers
        assert proc.returncode == 0 and scope._scopefull.records["retire"].action_ack
        assert not output.exists()
        row = original_open(*args)
        opened.append(row.size)
        if late_fault and len(opened) == len(trained.SCHEDULE):
            row[0, 0, 0, 0] += 1
        return row

    monkeypatch.setattr(trained.ExecutionResourceScope, "launch", launch)
    monkeypatch.setattr(trained, "_open_terminal", open_retired)

    def run(resources):
        return {"source_kind": "synthetic", **trained._run_projection(
            inputs, weights, bias, trained.SCHEDULE, resources=resources, owned=True, generated_public_rope=True,
        )}

    if late_fault:
        with pytest.raises(RuntimeError, match="disagrees with scalar oracle"):
            trained._controlled_report(output, trained.bounded_resource_policy(), run)
        assert not list(tmp_path.iterdir())
    else:
        trained._controlled_report(output, trained.bounded_resource_policy(), run)
        report = json.loads(output.read_bytes())
        assert report["complete"] and report["exact_terminal_codes_checked"] == 640
        assert report["public_rope_setup_bytes"] == trained.PUBLIC_ROPE_BYTES
        assert report["max_abs_error_vs_float_projection_and_rope"] <= trained.GENERATED_ERROR_BUDGET
        assert all(row["masked_reply_noise_bits"] > 0 for row in report["rows"])
    assert sum(opened) == 640 and all(proc.poll() == 0 for _, proc in providers)


def _independent_k_source_pin(path, *, include_query=False, include_value=False):
    config = (path.parent / "config.json").read_bytes()
    selection = b"kv" if include_value else b"qk" if include_query else b"k"
    data = (
        b"pllm.bumblebee.layer0-" + selection + b".source.v1"
        + b"\0Qwen/Qwen2.5-0.5B-Instruct\0"
        b"7ae557604adf67be50417f59c2c2f167def9a775\0"
        + struct.pack("<QQ", path.stat().st_size, len(config)) + config
    )
    with path.open("rb") as file:
        (header_length,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(header_length))
        base = 8 + header_length
        ranges = [(0, 8), (8, header_length)]
        for tensor, first, count, row_bytes in [
            *(("model.embed_tokens.weight", token, 1, 1792) for token in (9707, 11, 1495, 0, 198)),
            ("model.layers.0.input_layernorm.weight", 0, 1, 1792),
            *(("model.layers.0.self_attn.k_proj.weight", row, 16, 1792) for row in range(0, 128, 16)),
            ("model.layers.0.self_attn.k_proj.bias", 0, 1, 256),
            *([
                *(("model.layers.0.self_attn.q_proj.weight", row, 16, 1792) for row in range(0, 896, 16)),
                ("model.layers.0.self_attn.q_proj.bias", 0, 1, 1792),
            ] if include_query else []),
            *([
                *(("model.layers.0.self_attn.v_proj.weight", row, 16, 1792) for row in range(0, 128, 16)),
                ("model.layers.0.self_attn.v_proj.bias", 0, 1, 256),
            ] if include_value else []),
        ]:
            ranges.append((base + header[tensor]["data_offsets"][0] + first * row_bytes, count * row_bytes))
        digest = sha256(data)
        for offset, size in ranges:
            file.seek(offset)
            digest.update(struct.pack("<QQ", offset, size) + file.read(size))
    return digest.hexdigest()


def _cache_qk_fixture(cache, path):
    repo = cache / "models--Qwen--Qwen2.5-0.5B-Instruct"
    snapshot = repo / "snapshots" / trained.linear.REVISION
    snapshot.mkdir(parents=True)
    blobs = repo / "blobs"
    blobs.mkdir()
    blob = blobs / ("b" * 64)
    path.resolve().rename(blob)
    config_blob = blobs / ("c" * 40)
    (path.parent / "config.json").rename(config_blob)
    (snapshot / "config.json").symlink_to(f"../../blobs/{config_blob.name}")
    shard = snapshot / "model.safetensors"
    shard.symlink_to(f"../../blobs/{blob.name}")
    return shard


@pytest.mark.parametrize("fault", [
    None, "missing", "swapped", "range", "shard_pin", "k_pin", "late_mutation", "late_refusal", "handoff",
])
@pytest.mark.parametrize("radix", [False, True])
def test_clear_qk_source_and_publication(tmp_path, pinned_sparse_source, admitted_darwin, monkeypatch, fault, radix):
    from examples.benchmarks import qwen_bumblebee_clear_qk as audit

    def entries_change(entries):
        q_weight, q_bias = trained.STAGED_QUERY_WEIGHT, trained.STAGED_QUERY_BIAS
        if fault == "missing":
            del entries[q_weight]
        if fault == "range":
            entries[q_weight]["data_offsets"][1] -= 2
        if fault == "swapped":
            entries[q_weight], entries[q_bias] = entries[q_bias], entries[q_weight]

    path, header_length = pinned_sparse_source(entries_change)
    cache = tmp_path / "cache"
    path = _cache_qk_fixture(cache, path)
    stream_pin = sha256(b"generated shard hash stand-in")
    monkeypatch.setattr(trained, "PUBLISHER_CONFIG_SHA256",
                        sha256((path.parent / "config.json").read_bytes()).hexdigest())
    monkeypatch.setattr(trained, "PUBLISHER_SHARD_SHA256",
                        "0" * 64 if fault == "shard_pin" else stream_pin.hexdigest())
    selected = None
    if fault not in {"missing", "range", "swapped"}:
        selected = _independent_k_source_pin(path, include_query=True)
        k_pin = _independent_k_source_pin(path)
        assert selected != k_pin
        if fault == "k_pin":
            selected = k_pin
    elif radix:
        selected = "0" * 64  # Must reach inventory validation with a syntactically valid pin.
    opened = []
    pread = os.pread
    last_offset = None
    if fault == "late_mutation":
        with path.open("rb") as file:
            file.read(8)
            header = json.loads(file.read(header_length))
        last_offset = 8 + header_length + header[trained.STAGED_QUERY_BIAS]["data_offsets"][0]

    def verify(stream, algorithm):
        assert algorithm == "sha256"
        opened.append(stream.fileno())
        return stream_pin

    def read(fd, size, offset):
        assert opened == [fd]
        raw = pread(fd, size, offset)
        if offset == last_offset:
            stamp = path.stat()
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
        return raw

    evaluated = []

    def diagnose(x, gamma, k, q, *, source_sha256):
        with pytest.raises(OSError):
            os.fstat(opened[0])
        assert [x.shape, gamma.shape, *(a.shape for a in (*k, *q))] == [
            (5, 896), (896,), (128, 896), (128,), (896, 896), (896,),
        ]
        assert all(not a.flags.writeable for a in (x, gamma, *k, *q))
        assert source_sha256 == selected
        evaluated.append(True)
        if fault == "late_refusal":
            raise RuntimeError("late signed oracle refusal")
        return {"signed_projection_codes": 1536}

    monkeypatch.setattr(trained, "file_digest", verify)
    monkeypatch.setattr(os, "pread", read)
    monkeypatch.setattr(audit, "diagnose_radix" if radix else "diagnose", diagnose)
    if fault == "handoff":
        def veto(_):
            raise RuntimeError("late resource veto")
        monkeypatch.setattr(trained.ExecutionResourceScope, "_success_handoff", veto)

    output = tmp_path / "audit.json"
    if fault is None:
        audit.publish(output, selected, cache_root=cache, radix=radix)
        report = json.loads(output.read_text())
        assert report["source"]["tensor_read_bytes"] == 1_847_808
        assert report["source"]["largest_tensor_read_bytes"] == 28_672
        assert report["source"]["verified_source_sha256"] == selected
        assert report["profile"] == (audit.RADIX_PROFILE if radix else audit.PROFILE)
        assert report["complete"] and report["signed_projection_codes"] == 1536
    else:
        error = RuntimeError if fault in {"late_refusal", "handoff"} else ValueError
        with pytest.raises(error):
            audit.publish(output, selected, cache_root=cache, radix=radix)
        assert not output.exists()
    assert bool(evaluated) == (fault in {None, "late_refusal", "handoff"})
    assert not list(tmp_path.glob(".audit.json-*"))
    with pytest.raises(OSError):
        os.fstat(opened[0])


@pytest.mark.parametrize("fault", [
    None, "relative_cache", "missing_revision", "snapshot_link", "config_escape", "shard_escape", "blob_link",
])
def test_clear_qk_exact_cache_lookup(tmp_path, pinned_sparse_source, admitted_darwin, monkeypatch, fault):
    from examples.benchmarks import qwen_bumblebee_clear_qk as audit

    cache = tmp_path / "explicit-cache"
    source, _ = pinned_sparse_source()
    shard = _cache_qk_fixture(cache, source)
    snapshot = shard.parent
    config = snapshot / "config.json"
    shadow = tmp_path / "Qwen" / "Qwen2.5-0.5B-Instruct"
    shadow.mkdir(parents=True)
    (shadow / "config.json").write_bytes(b"invalid checkout-relative config")
    monkeypatch.chdir(tmp_path)
    (snapshot / "unrelated.json").write_bytes(b"invalid metadata")
    (snapshot / "model.safetensors.index.json").write_bytes(b"not used by the exact member reader")
    (snapshot.parent.parent / "refs").write_bytes(b"invalid cache metadata")
    if fault in {"missing_revision", "snapshot_link"}:
        other = snapshot.with_name("0" * 40)
        snapshot.rename(other)
        if fault == "snapshot_link":
            snapshot.symlink_to(other, target_is_directory=True)
    if fault in {"config_escape", "shard_escape", "blob_link"}:
        member = config if fault == "config_escape" else shard
        blob = member.resolve()
        if fault == "blob_link":
            outside = tmp_path / "outside-blob"
            blob.rename(outside)
            blob.symlink_to(outside)
        else:
            member.unlink()
            member.symlink_to(shadow / "config.json")

    def unexpected(*args, **kwargs):
        pytest.fail("audit must not use legacy lookup or read on path refusal")

    monkeypatch.setattr(trained, "resolve_huggingface_source", unexpected)
    if fault is None:
        # Stop at the first content read; assert that exact lookup already ran
        # under admission and selected the explicit cache despite the shadow.
        admitted = trained.ExecutionResourceScope.start
        started = []

        def start(scope):
            admitted(scope)
            started.append(True)

        config_target = config.resolve()

        def first_read(path, identity, check_membership):
            assert started == [True]
            assert path == config_target and identity[9] < trained.STAGED_HEADER_LIMIT
            raise RuntimeError("reached pinned config read")

        monkeypatch.setattr(trained.ExecutionResourceScope, "start", start)
        monkeypatch.setattr(trained, "_read_pinned_qk_config", first_read)
        error, match = RuntimeError, "reached pinned config read"
    else:
        monkeypatch.setattr(trained, "_read_pinned_qk_config", unexpected)
        monkeypatch.setattr(trained, "file_digest", unexpected)
        error = FileNotFoundError if fault == "missing_revision" else ValueError
        match = {"relative_cache": "absolute cache", "missing_revision": trained.linear.REVISION,
                 "snapshot_link": "real directories", "config_escape": "repository blob",
                 "shard_escape": "repository blob", "blob_link": "regular file"}[fault]
    output = tmp_path / "audit.json"
    with pytest.raises(error, match=match):
        audit.publish(output, None, cache_root=Path("explicit-cache") if fault == "relative_cache" else cache)
    assert not output.exists()


@pytest.mark.parametrize("replacement", ["fifo", "regular", "membership_after_read"])
def test_clear_qk_config_descriptor_rejects_replacement(
        tmp_path, pinned_sparse_source, admitted_darwin, monkeypatch, replacement):
    from examples.benchmarks import qwen_bumblebee_clear_qk as audit
    from pllm.runtime import source_io

    cache = tmp_path / "cache"
    source, _ = pinned_sparse_source()
    config = _cache_qk_fixture(cache, source).parent / "config.json"
    target = config.resolve()
    raw = target.read_bytes()
    opened = []
    original_open, original_read = os.open, os.read

    def open_config(path, flags, *args, **kwargs):
        if path != target:
            return original_open(path, flags, *args, **kwargs)
        # Assert before opening the FIFO so a blocking-open regression fails
        # rather than hanging this test.
        assert flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW
        if replacement != "membership_after_read":
            target.rename(target.with_name("original-config"))
            if replacement == "fifo":
                os.mkfifo(target)
            else:
                target.write_bytes(raw)
        fd = original_open(path, flags, *args, **kwargs)
        opened.append(fd)
        return fd

    def read_config(fd, size):
        if fd not in opened:
            return original_read(fd, size)
        assert replacement == "membership_after_read"
        content = original_read(fd, size)
        # Same descriptor and bytes, but a different logical snapshot entry.
        config.unlink()
        config.write_bytes(raw)
        return content

    def unexpected(*args, **kwargs):
        pytest.fail("changed config must not be parsed or stage the shard")

    monkeypatch.setattr(os, "open", open_config)
    monkeypatch.setattr(os, "read", read_config)
    monkeypatch.setattr(source_io, "_checkpoint_json", unexpected)
    monkeypatch.setattr(trained, "_stage_source", unexpected)
    output = tmp_path / "audit.json"
    error = "snapshot identity changed" if replacement == "membership_after_read" else "config changed before reading"
    with pytest.raises(ValueError, match=error):
        audit.publish(output, None, cache_root=cache)
    fd, = opened
    with pytest.raises(OSError):
        os.fstat(fd)
    assert not output.exists()
    assert not list(tmp_path.glob(".audit.json-*"))


def test_clear_qk_real_hash_refuses_substituted_query_payload(sparse_staged_source, monkeypatch):
    shapes = {**trained.STAGED_TENSORS, trained.STAGED_EMBEDDING: (5, 896),
              trained.STAGED_QUERY_WEIGHT: (896, 896), trained.STAGED_QUERY_BIAS: (896,)}
    monkeypatch.setattr(trained, "STAGED_TENSORS", shapes)
    monkeypatch.setattr(trained, "TOKENS", tuple(range(5)))
    path, header_len = sparse_staged_source()
    shard_pin = sha256(path.read_bytes()).hexdigest()
    arrays, counters = trained._stage_source(path, shapes, expected_shard_digest=shard_pin, include_query=True)
    assert arrays[-2].shape == (896, 896) and counters["tensor_read_bytes"] == 1_847_808
    with path.open("r+b") as file:
        file.read(8)
        header = json.loads(file.read(header_len))
        file.seek(8 + header_len + header[trained.STAGED_QUERY_WEIGHT]["data_offsets"][0])
        file.write(b"\xff\xff")
    with pytest.raises(ValueError, match="shard differs from publisher"):
        trained._stage_source(path, shapes, expected_shard_digest=shard_pin, include_query=True)


@pytest.mark.parametrize("fault", [None, "publisher", "final-v-mutation", "handoff", "occupied"])
def test_clear_kv_diagnostic_source_and_publication(tmp_path, pinned_sparse_source, admitted_darwin,
                                                    monkeypatch, fault):
    from examples.benchmarks import qwen_bumblebee_clear_kv as audit
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision

    cache = tmp_path / "cache"
    path, header_length = pinned_sparse_source()
    path = _cache_qk_fixture(cache, path)
    _, gamma, (_, (kw, kb)) = precision._fixture()
    # Use materially different K/V weights and units without the generated
    # native case's fixed 8:1 unit relation.
    vw, vb = np.roll(kw, 11, axis=1) * np.float32(3), -kb * np.float32(2)
    with path.open("r+b") as file:
        file.seek(8)
        header = json.loads(file.read(header_length))
        base = 8 + header_length
        for tensor, values in ((trained.STAGED_NORM, gamma), (trained.STAGED_WEIGHT, kw),
                               (trained.STAGED_BIAS, kb), (trained.STAGED_VALUE_WEIGHT, vw),
                               (trained.STAGED_VALUE_BIAS, vb)):
            file.seek(base + header[tensor]["data_offsets"][0])
            file.write(values.astype(FLOAT_DTYPES["BF16"]).tobytes())
    last_offset = base + header[trained.STAGED_VALUE_BIAS]["data_offsets"][0]
    selected = _independent_k_source_pin(path, include_value=True)
    assert selected not in {_independent_k_source_pin(path), _independent_k_source_pin(path, include_query=True)}

    def no_fallback(*_args, **_kwargs):
        pytest.fail("diagnostic must use the exact offline snapshot and CPU-only reader")

    monkeypatch.setattr(trained, "resolve_huggingface_source", no_fallback)
    monkeypatch.setattr(trained, "_run_projection", no_fallback)
    config_pin = sha256((path.parent / "config.json").read_bytes()).hexdigest()
    stream_pin = sha256(b"synthetic sparse K+V stream verifier")
    monkeypatch.setattr(trained, "PUBLISHER_CONFIG_SHA256", config_pin)
    monkeypatch.setattr(trained, "PUBLISHER_SHARD_SHA256",
                        "0" * 64 if fault == "publisher" else stream_pin.hexdigest())
    opened = []
    reads = []
    pread = os.pread

    def verify(stream, algorithm):
        assert algorithm == "sha256" and os.fstat(stream.fileno()).st_size == trained.CHECKPOINT_BYTES
        opened.append(stream.fileno())
        return stream_pin

    def read(fd, size, offset):
        assert opened == [fd]
        reads.append((size, offset))
        result = pread(fd, size, offset)
        if fault == "final-v-mutation" and offset == last_offset:
            stamp = path.stat()
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
        return result

    def checked_diagnose(*args, **kwargs):
        with pytest.raises(OSError):
            os.fstat(opened[0])
        assert kwargs == {"selection_sha256": selected}
        assert all(not array.flags.writeable for array in (*args[:2], *args[2], *args[3]))
        return diagnose(*args, **kwargs)

    diagnose = audit.diagnose
    monkeypatch.setattr(audit, "diagnose", checked_diagnose)
    monkeypatch.setattr(trained, "file_digest", verify)
    monkeypatch.setattr(os, "pread", read)
    if fault == "handoff":
        def veto(_):
            raise RuntimeError("late resource veto")
        monkeypatch.setattr(trained.ExecutionResourceScope, "_success_handoff", veto)

    output = tmp_path / "kv.json"
    if fault == "occupied":
        output.write_bytes(b"prior report")
    errors = {"publisher": (ValueError, "publisher SHA-256"),
              "final-v-mutation": (ValueError, r"K\+V cache snapshot identity changed"),
              "handoff": (RuntimeError, "late resource veto"), "occupied": (FileExistsError, "kv.json")}
    if fault is None:
        audit.publish(output, cache_root=cache)
        report = json.loads(output.read_text())
        assert report["complete"] and report["diagnostic_only"] and report["status"] == "pass"
        assert report["candidate_selection_sha256"] == selected
        assert report["signed_v_codes"] == 640
        assert report["source_accounting"]["tensor_read_bytes"] == 470_016
        assert report["source_accounting"]["largest_tensor_read_bytes"] == 28_672
        assert report["resource_quote"]["launch_available_bytes"] == 4_325_568_968
        assert set(report["fp64"]) == set(audit.SCREENS)
        assert all(report["fp64"][name] <= limit for name, limit in audit.SCREENS.items())
        for certificate in report["certificates"].values():
            assert len(certificate["bfv_dot_bounds_per_product"]) == 4
            assert 2 * max(certificate["bfv_dot_bounds_per_product"]) < trained.MODULUS
            assert certificate["wide_bound"] < 1 << 62
            assert certificate["floor25_bound"] <= 1 << 37
        # Derivation returns a candidate but cannot arm protection implicitly.
        with pytest.raises(ValueError, match="independently supplied selection pin"):
            trained._bounded_checkpoint(include_value=True, cache_root=cache)
    else:
        error, message = errors[fault]
        with pytest.raises(error, match=message):
            audit.publish(output, cache_root=cache)
        if fault == "occupied":
            assert output.read_bytes() == b"prior report" and not opened
        else:
            assert not output.exists()
    assert not list(tmp_path.glob(".kv.json-*"))
    if opened:
        with pytest.raises(OSError):
            os.fstat(opened[0])
    if fault in {None, "handoff", "final-v-mutation"}:
        assert reads[-1] == (256, last_offset)


@pytest.mark.parametrize("fault", [None, "publisher", "mutation", "substitution", "handoff", "occupied"])
def test_independent_kv_attestation(tmp_path, pinned_sparse_source, admitted_darwin, monkeypatch, fault):
    from examples.benchmarks import qwen_bumblebee_attest_kv as attest

    path, header_length = pinned_sparse_source()
    cache = tmp_path / "cache"
    path = _cache_qk_fixture(cache, path)
    with path.open("r+b") as file:
        file.seek(8)
        header = json.loads(file.read(header_length))
        last = 8 + header_length + header[trained.STAGED_VALUE_BIAS]["data_offsets"][0]
        file.seek(last)
        file.write(b"\x80\x3f" * 128)
    expected = _independent_k_source_pin(path, include_value=True)
    config_pin = sha256((path.parent / "config.json").read_bytes()).hexdigest()
    shard_pin = sha256(b"sparse fixture publisher stream")
    monkeypatch.setattr(trained, "PUBLISHER_CONFIG_SHA256", config_pin)
    monkeypatch.setattr(trained, "PUBLISHER_SHARD_SHA256", shard_pin.hexdigest())
    monkeypatch.setattr(trained, "file_digest", lambda *args: shard_pin)
    if fault is None:
        *_, production = trained.derive_kv_diagnostic_source(cache)
        assert production["verified_source_sha256"] == expected
    if fault == "publisher":
        monkeypatch.setattr(trained, "PUBLISHER_SHARD_SHA256", "0" * 64)

    def forbidden(*args, **kwargs):
        pytest.fail("independent attestation must not stage FP32 or use production framing")

    monkeypatch.setattr(trained, "struct", type("NoProductionFraming", (), {"pack": staticmethod(forbidden)}))
    monkeypatch.setattr(trained, "_normalize", forbidden)
    opened = []
    pread = os.pread

    def authenticate(stream, algorithm):
        fd = stream.fileno()
        assert algorithm == "sha256" and os.fstat(fd).st_ino == path.stat().st_ino
        opened.append(fd)
        return shard_pin

    def read(fd, size, offset):
        assert opened == [fd]
        raw = pread(fd, size, offset)
        if offset == last:
            if fault == "mutation":
                with path.open("r+b") as file:
                    file.seek(last)
                    file.write(b"\0\0")
            if fault == "substitution":
                # Different snapshot entry, same previously authenticated target.
                target = os.readlink(path)
                path.unlink()
                path.symlink_to(target)
        return raw

    monkeypatch.setattr(trained, "file_digest", authenticate)
    monkeypatch.setattr(os, "pread", read)
    if fault == "handoff":
        def veto(_):
            raise RuntimeError("late resource veto")

        monkeypatch.setattr(trained.ExecutionResourceScope, "_success_handoff", veto)

    output = tmp_path / "attestation.json"
    if fault == "occupied":
        output.write_bytes(b"prior")
    errors = {"publisher": (ValueError, "shard differs from publisher"),
              "mutation": (ValueError, "snapshot identity changed"),
              "substitution": (ValueError, "snapshot identity changed"),
              "handoff": (RuntimeError, "late resource veto"), "occupied": (FileExistsError, "attestation.json")}
    if fault is None:
        attest.publish(output, cache_root=cache)
        report = json.loads(output.read_text())
        assert report["complete"] and report["attested_selection_sha256"] == expected
        assert report["source_accounting"]["source_retired"]
        assert report["source_accounting"]["retained_fp32_array_bytes"] == 0
        assert report["source_accounting"]["tensor_read_bytes"] == 470_016
        assert report["source_accounting"]["largest_tensor_read_bytes"] == 28_672
        assert report["publisher_config_sha256"] == config_pin
        assert report["publisher_shard_sha256"] == shard_pin.hexdigest()
        assert report["resource_quote"]["launch_available_bytes"] == attest.resource_quote()["launch_available_bytes"]
    else:
        error, message = errors[fault]
        with pytest.raises(error, match=message):
            attest.publish(output, cache_root=cache)
        if fault == "occupied":
            assert output.read_bytes() == b"prior" and not opened
        else:
            assert not output.exists()
    if opened:
        with pytest.raises(OSError):
            os.fstat(opened[0])
    assert not list(tmp_path.glob(".attestation.json-*"))


def test_clear_kv_integer_oracle_floors_negative_half():
    from examples.benchmarks import qwen_bumblebee_clear_kv as audit

    unit = Fraction(1, 1 << 20)
    rows = np.array([[-float(unit)], [float(unit)]], dtype=np.float32)
    matrix = np.array([[32512 * float(unit)]], dtype=np.float32)
    assert audit._scalar_value_codes(rows, matrix, np.zeros(1, dtype=np.float32), unit) == ([[-64], [63]], 1 << 31)


def test_attest_sparse_source_reuses_open_shard_and_range_transcript(pinned_sparse_source, monkeypatch):
    path, _ = pinned_sparse_source()
    pin = _independent_k_source_pin(path)
    config = (path.parent / "config.json").read_bytes()
    fixture_shard = sha256(b"synthetic sparse stream verifier result")
    hashed_fds = []
    pread = os.pread

    def verified(stream, algorithm):
        assert algorithm == "sha256"
        assert os.fstat(stream.fileno()).st_size == trained.CHECKPOINT_BYTES
        hashed_fds.append(stream.fileno())
        return fixture_shard

    def read(fd, count, offset):
        assert hashed_fds == [fd]
        return pread(fd, count, offset)

    monkeypatch.setattr(trained, "file_digest", verified)
    monkeypatch.setattr(os, "pread", read)
    report = trained._bounded_checkpoint(whole_file_pins=(sha256(config).hexdigest(), fixture_shard.hexdigest()))
    assert report["expected_source_sha256"] == pin
    assert report["tensor_read_bytes"] == 240384
    fd, = hashed_fds
    with pytest.raises(OSError):
        os.fstat(fd)
    with pytest.raises(ValueError, match="config differs"):
        trained._bounded_checkpoint(whole_file_pins=("0" * 64, fixture_shard.hexdigest()))
    assert hashed_fds == [fd]


@pytest.mark.parametrize("fault", [None, "bad_digest", "truncate", "substitute", "mutate", "late_mutation"])
def test_attest_compact_stream_rejects_changed_shard(sparse_staged_source, monkeypatch, fault):
    shapes = {**trained.STAGED_TENSORS, trained.STAGED_EMBEDDING: (5, trained.WIDTH)}
    monkeypatch.setattr(trained, "STAGED_TENSORS", shapes)
    monkeypatch.setattr(trained, "TOKENS", tuple(range(5)))
    path, _ = sparse_staged_source()
    fixture_pin = sha256(path.read_bytes()).hexdigest()
    if fault == "bad_digest":
        fixture_pin = "0" * 64
    if fault in {"truncate", "substitute", "mutate"}:
        file_digest = trained.file_digest

        def changed(stream, algorithm):
            result = file_digest(stream, algorithm)
            if fault == "substitute":
                other = path.with_suffix(".replacement")
                other.write_bytes(path.read_bytes())
                other.replace(path)
            else:
                with path.open("r+b") as writable:
                    if fault == "truncate":
                        writable.truncate(path.stat().st_size - 1)
                    else:
                        writable.write(b"\xff")
            return result

        monkeypatch.setattr(trained, "file_digest", changed)
    if fault == "late_mutation":
        pread = os.pread

        def mutate_after_last_read(fd, count, offset):
            result = pread(fd, count, offset)
            if offset + count == path.stat().st_size:
                with path.open("r+b") as writable:
                    writable.write(b"\xff")
            return result

        monkeypatch.setattr(os, "pread", mutate_after_last_read)
    if fault is None:
        _, accounting = trained._stage_source(path, shapes, expected_shard_digest=fixture_pin)
        assert accounting["tensor_read_bytes"] == 240384
    else:
        with pytest.raises(ValueError, match="identity changed|shard differs"):
            trained._stage_source(path, shapes, expected_shard_digest=fixture_pin)


def test_attest_cli_passes_publisher_pins_without_provider(tmp_path, monkeypatch):
    output = tmp_path / "attested.json"
    monkeypatch.setattr(sys, "argv", ["attest", "--attest-source", "--output", str(output)])
    monkeypatch.setattr(trained, "benchmark", lambda *_a, **_kw: pytest.fail("projection started"))
    monkeypatch.setattr(trained, "_bounded_checkpoint", lambda *, whole_file_pins: whole_file_pins)

    def report(path, policy, run):
        assert path == output
        assert policy.launch_available_bytes == 3_722_064_488
        assert policy.ongoing_available_bytes == trained.bounded_resource_policy().ongoing_available_bytes
        assert run(None) == (trained.PUBLISHER_CONFIG_SHA256, trained.PUBLISHER_SHARD_SHA256)

    monkeypatch.setattr(trained, "_controlled_report", report)
    trained.main()


@pytest.mark.parametrize("bind_source", [False, True], ids=["default", "digest-bound"])
def test_bounded_trained_entry_reuses_projection_and_closes_source(pinned_sparse_source, monkeypatch, bind_source):
    path, header_bytes = pinned_sparse_source()
    pin = _independent_k_source_pin(path) if bind_source else None
    expected = trained._checkpoint()
    monkeypatch.setattr(trained, "SafeTensorStore", lambda *_: pytest.fail("candidate used slice fallback"))
    pread = os.pread
    reads = []

    def capture(fd, count, offset):
        reads.append((fd, count, offset))
        return pread(fd, count, offset)

    monkeypatch.setattr(os, "pread", capture)
    resources = SimpleNamespace(observe=lambda: None)

    def project(*args, **kwargs):
        for got, want in zip(args[:3], expected, strict=True):
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        assert args[3] == trained.SCHEDULE and kwargs == {"resources": resources, "owned": True}
        assert len({fd for fd, *_ in reads}) == 1
        with pytest.raises(OSError):
            os.fstat(reads[0][0])
        return {"exact_terminal_codes_checked": 640, "rows": ["same projection/oracle entry"]}

    monkeypatch.setattr(trained, "_run_projection", project)
    report = trained.benchmark(resources, bounded=True, expected_source_digest=pin)
    assert report["exact_terminal_codes_checked"] == 640
    assert report["resource_quote"] == trained.resource_quote()
    assert report["bounded_source_staging"]["metadata_read_bytes"] == 8 + header_bytes
    assert report["bounded_source_staging"]["config_read_bytes"] == (path.parent / "config.json").stat().st_size
    assert report["bounded_source_staging"]["tensor_read_bytes"] == 240384
    assert report["bounded_source_staging"].get("verified_source_sha256") == pin
    assert path.stat().st_size == trained.CHECKPOINT_BYTES
    assert len(trained._pinned_tensor_shapes()) == 290
    base = 8 + header_bytes
    row = 2 * trained.WIDTH
    gamma = base + 151936 * row
    weight = gamma + row
    assert [(count, offset) for _, count, offset in reads] == [
        (8, 0), (header_bytes, 8),
        *((row, base + token * row) for token in trained.TOKENS), (row, gamma),
        *((16 * row, weight + first * row) for first in range(0, trained.CHANNELS, 16)),
        (2 * trained.CHANNELS, weight + trained.CHANNELS * row),
    ]


@pytest.mark.parametrize("fault", ["config", "header", "payload"])
def test_bounded_source_digest_refuses_same_geometry_substitution(pinned_sparse_source, monkeypatch, fault):
    path, length = pinned_sparse_source()
    expected = _independent_k_source_pin(path)
    if fault == "config":
        config = path.parent / "config.json"
        config.write_bytes(config.read_bytes().replace(b", ", b",\n", 1))
    else:
        offset = length + 7 if fault == "header" else 8 + length + 9707 * 1792
        with path.open("r+b") as file:
            file.seek(offset)
            original = file.read(1)
            file.seek(offset)
            if fault == "header":
                assert original == b" "
                file.write(b"\n")
            else:
                file.write(bytes([original[0] ^ 1]))
    monkeypatch.setattr(trained, "_run_projection", lambda *_a, **_kw: pytest.fail("projection started"))
    with pytest.raises(ValueError, match="source digest differs"):
        trained.benchmark(None, bounded=True, expected_source_digest=expected)


@pytest.mark.parametrize("fault", ["wrong accessed", "missing accessed", "unused overlap", "index", "config"])
def test_bounded_trained_entry_fails_before_projection(pinned_sparse_source, monkeypatch, fault):
    def change(entries):
        if fault == "wrong accessed":
            entries[trained.STAGED_BIAS]["dtype"] = "F16"
        elif fault == "missing accessed":
            del entries[trained.STAGED_BIAS]
        elif fault == "unused overlap":
            entries["model.norm.weight"]["data_offsets"] = entries[trained.STAGED_NORM]["data_offsets"]

    path, _ = pinned_sparse_source(change)
    pread = os.pread
    calls = []

    def capture(fd, count, offset):
        calls.append((fd, offset))
        raw = pread(fd, count, offset)
        if offset == 8 and fault == "index":
            (path.parent / "model.safetensors.index.json").write_text("{}")
        if offset == 8 and fault == "config":
            config = path.parent / "config.json"
            config.rename(config.with_suffix(".old"))
            config.write_bytes(config.with_suffix(".old").read_bytes())
        return raw

    monkeypatch.setattr(os, "pread", capture)
    monkeypatch.setattr(trained, "_run_projection", lambda *_a, **_kw: pytest.fail("projection started"))
    with pytest.raises(ValueError, match="requires BF16|gapped|inventory or config identity"):
        trained.benchmark(None, bounded=True)
    assert [offset for _, offset in calls] == [0, 8]
    with pytest.raises(OSError):
        os.fstat(calls[0][0])


@pytest.mark.parametrize(("bounded", "pin"), [(False, None), (True, None), (True, "a" * 64)])
def test_trained_cli_keeps_comparator_default_and_policy(tmp_path, monkeypatch, bounded, pin):
    output = tmp_path / "result.json"
    args = ["benchmark", "--output", str(output)]
    if bounded:
        args.append("--bounded")
    if pin is not None:
        args.extend(["--expected-source-sha256", pin])
    monkeypatch.setattr(sys, "argv", args)
    resources = object()
    calls = []

    def report(path, policy, run):
        assert path == output
        assert policy == (trained.bounded_resource_policy() if bounded else trained.MAPPED_POLICY)
        run(resources)

    def benchmark(scope, *, bounded, expected_source_digest=None):
        calls.append((scope, bounded, expected_source_digest))

    monkeypatch.setattr(trained, "_controlled_report", report)
    monkeypatch.setattr(trained, "benchmark", benchmark)
    trained.main()
    assert calls == [(resources, bounded, pin)]


def test_mapped_benchmark_report_excludes_bounded_quote(monkeypatch):
    monkeypatch.setattr(trained, "_checkpoint", lambda: (None, None, None))
    monkeypatch.setattr(trained, "_run_projection", lambda *_a, **_kw: {})
    report = trained.benchmark(SimpleNamespace(observe=lambda: None))
    assert "resource_quote" not in report
    assert "bounded_source_staging" not in report


@pytest.mark.parametrize("options", [
    ["--expected-source-sha256", "a" * 64],
    ["--bounded", "--expected-source-sha256", "z" * 64],
])
def test_invalid_source_pin_cli_does_not_enter_admission(tmp_path, monkeypatch, options):
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--output", str(output), *options])
    monkeypatch.setattr(trained, "_controlled_report", lambda *_: pytest.fail("entered admission"))
    with pytest.raises(SystemExit, match="2"):
        trained.main()
    assert not output.exists()


def test_staged_source_matches_sparse_slice_route(sparse_staged_source, monkeypatch):
    path, header_bytes = sparse_staged_source()
    store = SafeTensorStore(path.parent)
    embed, *other = trained.STAGED_TENSORS
    expected = [
        np.concatenate([store.get_slice(embed, slice(token, token + 1)) for token in trained.TOKENS]),
        *(store.get_slice(key, slice(None)) for key in other),
    ]
    import safetensors

    def refuse_fallback(*args, **kwargs):
        pytest.fail("bounded control used the SafeTensorStore mmap route")

    monkeypatch.setattr(safetensors, "safe_open", refuse_fallback)
    pread = os.pread
    calls = []

    def capture(fd, count, offset):
        calls.append((fd, count, offset))
        return pread(fd, count, offset)

    monkeypatch.setattr(os, "pread", capture)
    actual, accounting = trained._stage_source(path, trained.STAGED_TENSORS)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))
        assert got.dtype == np.float32 and got.flags.c_contiguous
        assert got.flat[0] == 0 and np.signbit(got.flat[0])
    assert accounting == {
        "metadata_read_bytes": 8 + header_bytes,
        "tensor_read_bytes": 240384,
        "largest_tensor_read_bytes": 28672,
        "retained_fp32_array_bytes": 480768,
        "file_cache_measured": False,
    }
    fd = calls[0][0]
    assert all(call[0] == fd for call in calls)
    base = 8 + header_bytes
    row = 2 * trained.WIDTH
    gamma = base + 151936 * row
    weight = gamma + row
    assert [(count, offset) for _, count, offset in calls] == [
        (8, 0), (header_bytes, 8),
        *((row, base + token * row) for token in trained.TOKENS),
        (row, gamma),
        *((16 * row, weight + first * row) for first in range(0, trained.CHANNELS, 16)),
        (2 * trained.CHANNELS, weight + trained.CHANNELS * row),
    ]
    assert sum(call[1] for call in calls) == accounting["metadata_read_bytes"] + accounting["tensor_read_bytes"]
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("shape", [128, 895], "shape or dtype"),
    ("dtype", "F16", "requires BF16"),
    ("data_offsets", [0, 128 * 896 * 2], "overlapping or gapped"),
    ("data_offsets", [2**64, 2**64 + 128 * 896 * 2], "byte range"),
])
def test_staged_source_rejects_invalid_geometry(sparse_staged_source, monkeypatch, field, value, error):
    key = "model.layers.0.self_attn.k_proj.weight"
    path, _ = sparse_staged_source(lambda entries: entries[key].update({field: value}))
    pread = os.pread
    calls = []

    def capture(fd, count, offset):
        calls.append(offset)
        return pread(fd, count, offset)

    monkeypatch.setattr(os, "pread", capture)
    with pytest.raises(ValueError, match=error):
        trained._stage_source(path, trained.STAGED_TENSORS)
    assert calls == [0, 8]


@pytest.mark.parametrize(("fault", "stop_after"), [
    ("oversized_header", 1), ("short_header", 2), ("short_read", 3),
    ("replaced_path", 3), ("changed_target", 3),
])
def test_staged_source_fails_closed_and_retires_fd(sparse_staged_source, monkeypatch, fault, stop_after):
    path, _ = sparse_staged_source()
    pread = os.pread
    calls = []

    def inject(fd, count, offset):
        calls.append((fd, offset))
        raw = pread(fd, count, offset)
        if offset == 0 and fault == "oversized_header":
            return struct.pack("<Q", trained.STAGED_HEADER_LIMIT + 1)
        if offset == 8 and fault == "short_header":
            return raw[:-1]
        if offset > 8:
            if fault == "short_read":
                return raw[:-1]
            if fault == "replaced_path":
                path.rename(path.with_suffix(".old"))
                sparse_staged_source()
            else:
                with path.open("r+b") as writable:
                    writable.truncate(path.stat().st_size - 1)
        return raw

    monkeypatch.setattr(os, "pread", inject)
    with pytest.raises(ValueError, match="header exceeds|short read|identity changed"):
        trained._stage_source(path, trained.STAGED_TENSORS)
    assert len(calls) == stop_after
    with pytest.raises(OSError):
        os.fstat(calls[0][0])


@pytest.mark.parametrize("channels", [2, 128])
def test_generated_reduction_retirement_preserves_tree(monkeypatch, channels):
    """Symbolic ciphertext bodies; exercise current reducer without SEAL or native code."""
    packing = trained.coefficient.packing
    live = WeakSet()
    expressions = {}
    operations = Counter()
    peak = 0

    class Body:
        def __init__(self):
            nonlocal peak
            live.add(self)
            peak = max(peak, len(live))

    def assign(out, operation, *args):
        expression = (operation, *(arg.expression if isinstance(arg, Body) else arg for arg in args))
        out.expression = expressions.setdefault(expression, len(expressions))
        operations[operation] += 1

    def make(operation, *args):
        out = Body()
        assign(out, operation, *args)
        return out

    class Seal:
        Ciphertext = Body
        Plaintext = str

    class Evaluator:
        @staticmethod
        def multiply_plain(x, exponent, out):
            assign(out, "shift", x, exponent)

        @staticmethod
        def apply_galois(x, element, _keys, out):
            assign(out, "galois", x, element)

        @staticmethod
        def add(x, y, out):
            assign(out, "add", x, y)

        @staticmethod
        def sub(x, y, out):
            assign(out, "sub", x, y)

    def divide(_seal, _native, _context, x, stride, _header, _path):
        return make("divide", x, stride)

    def embed(_seal, _native, _context, x, coefficient, _header, _path):
        return make("embed", x, coefficient)

    monkeypatch.setattr(packing, "_divide", divide)
    monkeypatch.setattr(packing, "_embed_coefficient", embed)

    def current():
        query = make("query")
        products = [make("dot", query, lane) for lane in range(channels)]
        out, addresses, count = packing.pack_lwes(
            Seal, None, None, Evaluator, None, None, products,
            [(lane, 895) for lane in range(channels)], None, None,
        )
        assert addresses == [(0, lane) for lane in range(channels)]
        assert operations["galois"] == count
        return out.expression

    def proposed():
        query = make("query")
        calls = []

        def take(lane):
            nonlocal query
            assert lane == len(calls)
            calls.append(lane)
            product = make("dot", query, lane)
            if lane == channels - 1:
                query = None
            return product

        out, addresses, count = packing.pack_lwes_owned(
            Seal, None, None, Evaluator, None, count=channels, take_product=take,
            coefficient=895, header=None, path=None,
        )
        assert calls == list(range(channels))
        assert addresses == [(0, lane) for lane in range(channels)]
        assert operations["galois"] == count
        return out.expression

    expected = current()
    assert peak == 3 * channels + channels // 2 + 4
    assert not live
    expected_ops = operations.copy()
    operations.clear()
    peak = 0
    assert proposed() == expected
    assert operations == expected_ops
    assert peak == channels + 2
    assert not live


@pytest.mark.parametrize(("count", "coefficient"), [(1, 0), (3, 0), (2, -1), (2, True), (2, 4096)])
def test_owned_repacking_rejects_geometry_before_taking_products(count, coefficient):
    def take(_index):
        pytest.fail("invalid geometry requested a product")

    with pytest.raises(ValueError, match="invalid owned LWE"):
        trained.coefficient.packing.pack_lwes_owned(
            None, None, None, None, None, count=count, take_product=take,
            coefficient=coefficient, header=None, path=None,
        )


def test_owned_repacking_stops_after_leaf_failure(monkeypatch):
    packing = trained.coefficient.packing
    calls = []

    def take(index):
        calls.append(index)
        return object()

    def fail_embed(*_args):
        raise ValueError("invalid coefficient representation")

    monkeypatch.setattr(packing, "_embed_coefficient", fail_embed)
    with pytest.raises(ValueError, match="invalid coefficient representation"):
        packing.pack_lwes_owned(
            None, None, None, None, None, count=4, take_product=take,
            coefficient=0, header=None, path=None,
        )
    assert calls == [0]


def test_existing_embedding_interleave_keeps_padding_and_default_offset(monkeypatch):
    packing = trained.coefficient.packing
    calls = []

    class Seal:
        Ciphertext = object
        Plaintext = str

    class Evaluator:
        def multiply_plain(self, _x, polynomial, _out):
            calls.append(polynomial)

        def negate_inplace(self, _x):
            calls.append("negate")

        def apply_galois(self, _x, element, _keys, _out):
            calls.append(element)

        def add(self, _x, _y, _out):
            pass

        sub = add

    class Encryptor:
        def encrypt_zero(self, _out):
            calls.append("pad")

    def divide(_seal, _native, _context, x, stride, _header, _path):
        calls.append(("divide", stride))
        return x

    monkeypatch.setattr(packing, "_divide", divide)
    inputs = [object() for _ in range(3)]
    result, position, operations = packing.interleave(
        Seal, None, None, Evaluator(), Encryptor(), None, inputs, 8, None, None,
    )
    assert result not in inputs
    assert [position(lane, 15) for lane in range(3)] == [8, 9, 10]
    assert operations == 7
    assert calls == (
        ["1x^4089", "negate", ("divide", 8), 1025] * 3
        + ["pad", ("divide", 8), 1025, "1x^2", 2049, "1x^2", 2049, "1x^1", 4097]
    )
    only, single_position, operations = packing.interleave(
        Seal, None, None, None, None, None, inputs[:1], 8, None, None,
    )
    assert only is inputs[0] and single_position(0, 15) == 15 and operations == 0


@pytest.mark.parametrize("mode", ["complete", "out_of_order", "incomplete"])
def test_owned_projection_transfers_products_and_retires_query(tmp_path, monkeypatch, mode):
    coefficient = trained.coefficient
    query_ref = None
    products = []
    masked = []

    class Ciphertext:
        def size(self):
            return 2

        def parms_id(self):
            return 1

        def is_ntt_form(self):
            return False

        first_parms_id = parms_id

    class Evaluator:
        def __init__(self, _context):
            pass

        def multiply_plain(self, query, weight, out):
            assert query is query_ref()
            assert not products or products[-1]() is None
            products.append(ref(out))
            np.testing.assert_array_equal(weight, [len(products), 1])

        def sub_plain_inplace(self, packed, mask):
            masked.append((packed, len(mask)))

    class Seal:
        pass

    Seal.Ciphertext, Seal.Evaluator = Ciphertext, Evaluator

    def load(query, *_args):
        nonlocal query_ref
        query_ref = ref(query)
        return query

    def pack_owned(*_args, count, take_product, coefficient, header, path):
        assert (count, coefficient, header, path.name) == (2, trained.coefficient.DOT_COEFFICIENT, bytes(16), "rns")
        if mode == "out_of_order":
            take_product(1)
        first = take_product(0)
        assert first is products[0]() and query_ref() is not None
        del first
        if mode == "complete":
            second = take_product(1)
            assert second is products[1]() and query_ref() is None
            del second
        return Ciphertext(), [(0, 0), (0, 1)], trained.coefficient.packing.geometry(trained.coefficient.DEGREE, 2)[2]

    monkeypatch.setattr(coefficient, "load_frame", load)
    monkeypatch.setattr(coefficient, "_polynomial", lambda _seal, values: values)
    monkeypatch.setattr(coefficient.secrets, "randbelow", lambda _modulus: 7)

    def run():
        return coefficient._project_and_mask(
            bytes(24), Seal, None, Ciphertext(), None, tmp_path,
            np.array([[1, 1], [1, 2]]), pack_owned=pack_owned,
        )

    if mode != "complete":
        with pytest.raises(ValueError if mode == "out_of_order" else RuntimeError,
                           match="out-of-order|did not consume"):
            run()
        assert not masked
    else:
        packed, share = run()
        assert masked == [(packed, coefficient.DEGREE)]
        np.testing.assert_array_equal(share, [[7, 7]])
    assert query_ref() is None and all(product() is None for product in products)


def test_generated_owned_projection_refuses_missing_shared_api(monkeypatch):
    monkeypatch.delattr(trained.coefficient.packing, "pack_lwes_owned", raising=False)
    with pytest.raises(RuntimeError, match="requires the shared pack_lwes_owned API"):
        trained._run_projection(None, None, None, trained.SCHEDULE, owned=True)


@pytest.mark.parametrize("change", [
    {"phase": "prefill"}, {"positions": [3]}, {"positions": [4.0]},
    {"channels": 64}, {"key_shape": [1, 2, True, 64]}, {"first_coefficient": False},
])
def test_key_share_frame_binds_exact_decode_layout(change):
    kind = "rotated_provider_key"
    header = trained._header(kind, "decode", 4)
    raw = bytes(trained.SHARE_BYTES)
    frame = encode_frame(header | change, raw)
    with pytest.raises(ValueError, match="phase, position or layout"):
        trained._payload(frame, kind, "decode", 4, len(raw))
    assert trained._payload(encode_frame(header, raw), kind, "decode", 4, len(raw)) == raw


def test_share_local_head_split_preserves_full_width_residues():
    modulus = trained.MODULUS
    plain = np.arange(trained.CHANNELS, dtype=np.int64) - trained.DIM
    mask = np.arange(trained.CHANNELS, dtype=np.int64) + modulus - trained.CHANNELS
    client = ((plain - mask) % modulus).astype("<u4").reshape(1, -1)
    provider = mask.astype("<u4").reshape(1, -1)
    restored = trained._open_terminal(trained._key_layout(client), trained._key_layout(provider))
    np.testing.assert_array_equal(restored[0, 0, 0], plain[:trained.DIM])
    np.testing.assert_array_equal(restored[0, 1, 0], plain[trained.DIM:])
    with pytest.raises(ValueError, match="invalid coefficient share geometry"):
        trained._key_layout(provider.astype(np.float32))


def test_bias_is_in_range_before_encrypted_projection():
    weights = quantize_weight_per_row(np.ones((trained.CHANNELS, 4), dtype=np.float32), bits=8)
    bias = np.full(trained.CHANNELS, 1 / 32, dtype=np.float32)
    _, _, _, codes, bound = trained._biased_plan(weights, bias, 1 / 32, 4)
    np.testing.assert_array_equal(codes, np.full_like(codes, 127))
    assert 0 < 2 * bound < trained.MODULUS
    with pytest.raises(ValueError, match="cannot be safely encoded"):
        trained._biased_plan(weights, bias, 2.0 ** -50, 4)


def test_bfv_lift_binding_quotes_exact_lane_units_and_bias():
    from pllm.runtime.quantization import QuantizedWeight

    scales = np.ldexp(np.arange(1, trained.CHANNELS + 1, dtype=np.float32), -13)
    weights = QuantizedWeight(np.tile(np.array([[63, -127]], dtype=np.int8), (trained.CHANNELS, 1)), scales, 8)
    activation = SimpleNamespace(scales=np.ldexp(np.arange(1, 6, dtype=np.float32), -9))
    bias = np.full(trained.CHANNELS, 2.0 ** -18, dtype=np.float32)
    plans = [trained._biased_plan(weights, bias, scale, position)
             for (_, position), scale in zip(trained.SCHEDULE, activation.scales, strict=True)]
    identity = (bytes(32), bytes([1]) * 32, bytes([2]) * 32)
    target, shift = Fraction(1, 4096), 20
    bindings = handoff.bind_bfv_rows(*identity, activation, weights, plans, target_scale=target, shift=shift)
    assert len({binding.operation() for binding in bindings}) == 5
    for row, binding in enumerate(bindings):
        (diagonal, cross, _), _, bits, bias_codes, _ = plans[row]
        for lane, (bound, unit) in enumerate(binding.lanes):
            partner = lane ^ (trained.DIM // 2)
            assert unit == Fraction((row + 1) * (max(lane, partner) + 1), 1 << (22 + bits))
            assert bound == (
                abs(int(diagonal[0, lane])) * (127 * 190 + abs(int(bias_codes[lane])))
                + abs(int(cross[0, lane])) * (127 * 190 + abs(int(bias_codes[partner])))
            )
    bad = [(*plans[0][:-1], plans[0][-1] + 1), *plans[1:]]
    with pytest.raises(ValueError, match="lane bounds differ"):
        handoff.bind_bfv_rows(*identity, activation, weights, bad, target_scale=target, shift=shift)


def test_bounded_sparse_fixture_admits_generated_lift_and_qk_units(pinned_sparse_source):
    pinned_sparse_source()
    normalized, weights, bias, _ = trained._bounded_checkpoint()
    activation = quantize_activation_per_row(normalized, bits=8)
    quantized = quantize_weight_per_row(weights, bits=8)
    plans = [trained._biased_plan(quantized, bias, scale, position)
             for (_, position), scale in zip(trained.SCHEDULE, activation.scales, strict=True)]
    target, shift = Fraction(1, 4096), 20
    bindings = handoff.bind_bfv_rows(
        bytes(32), bytes(32), bytes(32), activation, quantized, plans, target_scale=target, shift=shift,
    )
    for binding in bindings:
        quotes = binding.quote_query_heads((((3, target),) * trained.DIM,) * 14, accumulator_bits=64)
        assert len(quotes) == 14 and all(bound > 0 for bound, _, _ in quotes)


def test_operator_quote_keeps_source_process_and_policy_limits_distinct():
    quote = trained.resource_quote()
    policy = trained.bounded_resource_policy()
    phases = quote["phase_live_bytes_estimate"]
    assert min(phases.values()) > quote["source_backing_bytes"] == trained.CHECKPOINT_BYTES
    peak = (trained.CHECKPOINT_BYTES + sum(quote["process_peak_bytes_estimate"].values())
            + quote["launcher_and_report_bytes_estimate"])
    assert peak == phases["projection_and_retirement"] == max(phases.values())
    assert phases["terminal_open_and_publication"] == (
        trained.CHECKPOINT_BYTES + quote["process_peak_bytes_estimate"]["client"]
        + quote["launcher_and_report_bytes_estimate"] + quote["terminal_oracle_bytes_estimate"]
    )
    assert phases["terminal_open_and_publication"] < peak
    assert quote["margin_bytes"] == (peak + 3) // 4
    assert quote["aggregate_peak_with_25_percent_margin_bytes"] == peak + quote["margin_bytes"]
    assert policy.launch_available_bytes == peak + quote["margin_bytes"] + policy.ongoing_available_bytes
    assert policy.ongoing_available_bytes == quote["host_reserve_bytes"] > 0
    assert policy.launch_available_bytes < trained.MAPPED_POLICY.launch_available_bytes == 24 << 30
    assert trained.MAPPED_POLICY.ongoing_available_bytes == 16 << 30
    assert policy.aggregate_rss_bytes == trained.MAPPED_POLICY.aggregate_rss_bytes == 8 << 30
    assert policy.allowed_swap_growth_bytes == trained.MAPPED_POLICY.allowed_swap_growth_bytes == 0
    assert policy.availability_identity == trained.MAPPED_POLICY.availability_identity == trained.AVAILABLE_SOURCE


def test_bounded_cli_refuses_below_quote_or_bad_telemetry(tmp_path, admitted_darwin, monkeypatch):
    from pllm.runtime import host_swap

    output = tmp_path / "refused.json"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--bounded", "--output", str(output)])
    monkeypatch.setattr(trained, "benchmark", lambda *_a, **_kw: pytest.fail("source staging started"))
    snapshot = host_swap.host_snapshot()
    page = snapshot["page_bytes"]
    floor = trained.bounded_resource_policy().launch_available_bytes
    below = (floor - 1) // page
    low = {**snapshot, "available_estimate_bytes": below * page, "inactive_count": below,
           "free_count_including_speculative": 0, "speculative_count": 0, "free_bytes": 0}
    for row, cause_type, reason in [
        (low, BenchmarkMemoryError, "available floor"),
        ({**snapshot, "pressure": "warning"}, BenchmarkMemoryError, "memory pressure"),
        ({**snapshot, "available_estimate_source": "wrong"}, RuntimeError, "resource identity"),
    ]:
        monkeypatch.setattr(host_swap, "host_snapshot", lambda: row.copy())
        with pytest.raises(ResourcePolicyViolation) as refusal:
            trained.main()
        assert isinstance(refusal.value.__cause__, cause_type)
        assert reason in str(refusal.value.__cause__)
        assert not output.exists()


def test_bounded_policy_accepts_priced_headroom_and_enforces_ongoing_guard(admitted_darwin):
    from pllm.runtime import host_swap

    row = host_swap.host_snapshot()
    policy = trained.bounded_resource_policy()
    page = row["page_bytes"]

    def available(amount):
        pages = (amount + page - 1) // page
        return {**row, "available_estimate_bytes": pages * page, "inactive_count": pages,
                "free_count_including_speculative": 0, "speculative_count": 0, "free_bytes": 0}

    launch = available(policy.launch_available_bytes)
    readings = ResourcePolicyReadings(policy)
    readings.observe(launch, launch=True)
    with pytest.raises(BenchmarkMemoryError, match="available floor"):
        ResourcePolicyReadings(trained.MAPPED_POLICY).observe(launch, launch=True)
    ongoing = available(policy.ongoing_available_bytes)
    readings.observe(ongoing)
    with pytest.raises(BenchmarkMemoryError, match="swap growth"):
        readings.observe({**ongoing, "swap_used_bytes": ongoing["swap_used_bytes"] + 1})
    with pytest.raises(BenchmarkMemoryError, match="available floor"):
        readings.observe(available(policy.ongoing_available_bytes - page))


@pytest.fixture
def admitted_darwin(monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("ordinary Darwin resource policy")
    from pllm.runtime import host_swap

    snapshot = host_snapshot()
    snapshot["available_estimate_bytes"] = 32 << 30
    snapshot["physical_total_bytes"] = max(snapshot["physical_total_bytes"], 32 << 30)
    snapshot["inactive_count"] = (32 << 30) // snapshot["page_bytes"] - snapshot["free_count_including_speculative"]
    snapshot["pressure"] = "normal"
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: snapshot.copy())


def test_owned_process_and_exclusive_publication(tmp_path, admitted_darwin, monkeypatch):
    output = tmp_path / "result.json"

    def run(resources):
        proc = resources.launch(subprocess.Popen, [sys.executable, "-c", "print(41)"],
                                stdout=subprocess.PIPE)
        assert resources.communicate(proc, timeout=5)[0] == b"41\n"
        resources.observe()
        return {"value": 42}

    trained._controlled_report(output, trained.MAPPED_POLICY, run)
    report = json.loads(output.read_bytes())
    assert report["complete"] and report["value"] == 42
    assert report["resource_policy"]["launch_available_bytes"] == 24 << 30
    assert report["resource_policy"]["ongoing_available_bytes"] == 16 << 30
    assert report["resource_policy"]["sampled_peak_aggregate_rss_bytes"] > 0
    with pytest.raises(FileExistsError):
        trained._controlled_report(output, trained.MAPPED_POLICY, run)
    assert json.loads(output.read_bytes()) == report

    raced = tmp_path / "raced.json"

    success_handoff = trained.ExecutionResourceScope._success_handoff

    def concurrent_publication(resources):
        success_handoff(resources)
        assert not raced.exists()
        raced.write_bytes(b"other writer")

    monkeypatch.setattr(trained.ExecutionResourceScope, "_success_handoff", concurrent_publication)
    with pytest.raises(FileExistsError):
        trained._controlled_report(raced, trained.MAPPED_POLICY, lambda _: {})
    assert raced.read_bytes() == b"other writer"
    assert set(tmp_path.iterdir()) == {output, raced}


def test_transport_rejects_oversized_prefix_and_truncated_body():
    for length, body, error in [(3, b"", ValueError), (2, b"x", EOFError)]:
        left, right = trained.socket.socketpair()
        with left, right:
            right.setblocking(False)
            left.sendall(struct.pack("!I", length) + body)
            left.shutdown(trained.socket.SHUT_WR)
            with pytest.raises(error):
                trained._receive(right, 2)


@pytest.mark.he
def test_live_full_width_key_with_bias_and_rotary(tmp_path, admitted_darwin, monkeypatch):
    pytest.importorskip("tenseal")

    def refuse_checkpoint(*args, **kwargs):
        pytest.fail("generated BFV control entered checkpoint mode")

    monkeypatch.setattr(trained, "resolve_huggingface_source", refuse_checkpoint)
    monkeypatch.setattr(trained, "benchmark", refuse_checkpoint)
    rng = np.random.default_rng(711)
    activation = rng.normal(0, 0.4, (2, trained.WIDTH)).astype(np.float32)
    weights = rng.normal(0, 0.025, (trained.CHANNELS, trained.WIDTH)).astype(np.float32)
    bias = rng.normal(0, 0.2, trained.CHANNELS).astype(np.float32)
    output = tmp_path / "generated-key.json"

    def run(resources):
        launched = []
        launch = resources.launch
        open_terminal = trained._open_terminal

        def track_launch(*args, **kwargs):
            process = launch(*args, **kwargs)
            launched.append(process)
            return process

        def verify_retirement(*args):
            provider, = launched
            assert provider.returncode == 0
            assert resources._scopefull.records["retire"].action_ack
            return open_terminal(*args)

        monkeypatch.setattr(resources, "launch", track_launch)
        monkeypatch.setattr(trained, "_open_terminal", verify_retirement)
        return trained._run_projection(
            activation, weights, bias, (("prefill", 0), ("decode", 4)), resources=resources,
        )

    trained._controlled_report(output, trained.MAPPED_POLICY, run)
    report = json.loads(output.read_bytes())
    assert report["complete"]
    assert report["key_shape"] == [1, trained.HEADS, 2, trained.DIM]
    assert report["exact_terminal_codes_checked"] == 2 * trained.CHANNELS
    assert report["max_abs_error_vs_float_projection_and_rope"] < 0.03
    assert report["pack_automorphisms_per_row"] == 767
    assert [(r["phase"], r["position"]) for r in report["rows"]] == [("prefill", 0), ("decode", 4)]
    assert all(r["masked_reply_noise_bits"] > 0 for r in report["rows"])


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_BOUNDED") != "1", reason="opt-in sparse bounded BFV integration")
@pytest.mark.parametrize("bind_source", [False, True], ids=["default", "digest-bound"])
def test_live_sparse_bounded_to_owned_provider(tmp_path, pinned_sparse_source, monkeypatch, bind_source):
    if sys.platform != "darwin":
        pytest.skip("ordinary Darwin resource policy")
    pytest.importorskip("tenseal")
    source, _ = pinned_sparse_source()
    pin = _independent_k_source_pin(source) if bind_source else None
    output = tmp_path / "generated-bounded.json"
    # Same fixed workload geometry; measurements below describe synthetic
    # source residency only. The fixture resolver owns the sole source path.
    assert source.stat().st_size == trained.CHECKPOINT_BYTES
    policy = trained.bounded_resource_policy()
    monkeypatch.setattr(trained, "SafeTensorStore", lambda *_: pytest.fail("candidate used slice fallback"))
    providers = []
    opened = []
    launch = trained.ExecutionResourceScope.launch
    open_terminal = trained._open_terminal

    def track_launch(resources, factory, command, *args, **kwargs):
        assert command[1:4] == ["-m", "examples.benchmarks.qwen_bumblebee_trained_key", "--owned-provider"]
        assert resources.policy == policy
        proc = launch(resources, factory, command, *args, **kwargs)
        providers.append((resources, proc))
        return proc

    def verify_retirement(*args):
        (resources, provider), = providers
        assert provider.returncode == 0
        assert resources._scopefull.records["retire"].action_ack
        assert not output.exists()
        result = open_terminal(*args)
        opened.append(result.size)
        return result

    monkeypatch.setattr(trained.ExecutionResourceScope, "launch", track_launch)
    monkeypatch.setattr(trained, "_open_terminal", verify_retirement)

    def generated(resources):
        report = trained.benchmark(resources, bounded=True, expected_source_digest=pin)
        return {
            **report,
            "source_kind": "synthetic_sparse_fixture",
            "scope": "Generated sparse fixture: bounded K/RoPE with live resource monitoring.",
        }

    trained._controlled_report(output, policy, generated)
    result = json.loads(output.read_bytes())
    assert result["source_kind"] == "synthetic_sparse_fixture"
    assert result["complete"] and result["exact_terminal_codes_checked"] == sum(opened) == 640
    assert result["bounded_source_staging"]["tensor_read_bytes"] == 240384
    assert result["bounded_source_staging"].get("verified_source_sha256") == pin
    observed = result["resource_policy"]
    assert observed["launch_available_bytes"] == policy.launch_available_bytes
    assert observed["ongoing_available_bytes"] == policy.ongoing_available_bytes
    assert 0 < observed["sampled_peak_aggregate_rss_bytes"] <= policy.aggregate_rss_bytes
    assert observed["maximum_swap_used_growth_bytes"] == observed["maximum_swapout_growth_bytes"] == 0
    assert result["resource_quote"] == trained.resource_quote()
    assert result["local_setup_bytes"] == trained.coefficient.PARAMS_BYTES + trained.coefficient.GALOIS_BYTES
    assert [(row["phase"], row["position"]) for row in result["rows"]] == list(trained.SCHEDULE)
    assert all(row["masked_reply_noise_bits"] > 0 and row["query_bytes"] and row["reply_bytes"]
               for row in result["rows"])


class _LiftLoopback:
    def __init__(self, incoming, outgoing):
        self.incoming, self.outgoing = incoming, outgoing
        self.closed = False

    async def send(self, payload):
        assert not self.closed
        await self.outgoing.put(payload)

    async def recv(self, maximum_bytes):
        payload = await self.incoming.get()
        if payload is None:
            raise EOFError("generated lift peer retired")
        assert len(payload) <= maximum_bytes
        return payload

    async def close(self):
        if not self.closed:
            self.closed = True
            self.outgoing.put_nowait(None)


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_BFV_LIFT") != "1", reason="opt-in BFV-to-lift composition")
@pytest.mark.parametrize("late_fault", [False, True], ids=["terminal-parity", "last-lane-rollback"])
def test_live_bounded_bfv_consumes_local_residues(pinned_sparse_source, monkeypatch, late_fault):
    """In-process ownership control; readiness is not distributed atomic commit."""
    _check_generated_bfv_join(pinned_sparse_source, monkeypatch, late_fault, projected_query=False)


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_BFV_QK") != "1", reason="opt-in protected BFV QK composition")
@pytest.mark.parametrize("late_fault", [False, True], ids=["terminal-qk", "last-q-lane-rollback"])
def test_live_bfv_query_joins_resident_keys(pinned_sparse_source, monkeypatch, late_fault):
    """Consume actual Q masks/decryptions without a rotated-Q terminal path."""
    _check_generated_bfv_join(pinned_sparse_source, monkeypatch, late_fault, projected_query=True)


def _wide_fixture():
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    x = ((np.arange(trained.WIDTH) % 251 - 125) / 64).astype(np.float32)[None, :]
    x[0, 0] = 127 / 64
    lanes = np.arange(trained.CHANNELS)
    words = (lanes[:, None] * 11 + np.arange(trained.WIDTH) * 7) % 251 - 125
    words[:, 0] = 127
    scales = np.ldexp(np.ones(trained.CHANNELS, dtype=np.float32), -6 - lanes % 3)
    weights = (words * scales[:, None]).astype(np.float32)
    bias = ((lanes % 29 - 14) / 4096).astype(np.float32)
    quantized = trained.QuantizedWeight(words.astype(np.int8), scales, 8)
    return wide, x, weights, bias, quantized


def _wide_oracles(recovered, binding, x, weights, bias, quantized):
    import math
    from examples.benchmarks.qwen_bumblebee_clear_diagnostic import SCREENS

    source = [round(Fraction(float(v)) / binding.input_scale) for v in x[0]]
    dots = [sum(a * int(w) for a, w in zip(source, row, strict=True)) for row in quantized.values]
    np.testing.assert_array_equal(dots, quantized.values.astype(np.int64) @ source)
    units = [Fraction(float(s)) * binding.input_scale for s in quantized.scales]
    biased = [d + round(Fraction(float(b)) / u) for d, b, u in zip(dots, bias, units, strict=True)]
    fp = [math.fsum(float(a) * float(w) for a, w in zip(x[0], row, strict=True)) + float(b)
          for row, b in zip(weights, bias, strict=True)]
    q8_scale = float(np.max(np.abs(x))) / 127 or 1
    q8 = [round(float(v) / q8_scale) for v in x[0]]
    q8_projection = [(sum(a * int(w) for a, w in zip(q8, row, strict=True)) * q8_scale * float(scale)
                      + float(b)) for row, scale, b in zip(quantized.values, quantized.scales, bias, strict=True)]
    integer, real, comparator = [], [], []
    for i in range(trained.CHANNELS):
        lane = i % 64
        j = i - lane + ((lane + 32) % 64)
        angle = binding.position / (1_000_000 ** ((lane % 32) / 32))
        c, s = math.cos(angle), math.sin(angle) * (-1 if lane < 32 else 1)
        integer.append(round(c * float(units[i] / binding.target_scale)) * biased[i]
                       + round(s * float(units[j] / binding.target_scale)) * biased[j])
        real.append(c * fp[i] + s * fp[j])
        comparator.append(c * q8_projection[i] + s * q8_projection[j])
    np.testing.assert_array_equal(recovered.ravel(), integer)
    error = recovered.ravel() * float(binding.target_scale) - np.array(real)
    ref_rms = np.linalg.norm(real) / np.sqrt(len(real))
    if ref_rms == 0:
        np.testing.assert_array_equal(recovered, 0)
        return
    nrmse = np.linalg.norm(error) / np.linalg.norm(real)
    assert nrmse <= SCREENS["nrmse"]
    assert nrmse <= np.linalg.norm(np.subtract(comparator, real)) / np.linalg.norm(real) + SCREENS["nrmse_delta"]
    assert np.max(np.abs(error)) / ref_rms <= SCREENS["max_over_reference_rms"]


def test_generated_wide_rope_numeric_contract():
    from pllm.runtime.shared_mpc import SharedTensor

    wide, x, weights, bias, quantized = _wide_fixture()
    binding, encoded = wide.admit(b"p" * 32, b"s" * 32, b"r" * 32, quantized, bias)
    assert max(binding.dot_bounds) <= 14_451_584
    assert max(binding.wide_bounds) < 1 << 63
    assert handoff.common_scale_factor(binding.lanes[0][1], binding.lift_scale, binding.shift) == 2
    dot = (quantized.values.astype(np.int64) @ (x[0] * 64).astype(np.int64)).reshape(trained.KEY_SHAPE).view("<u8")
    rng = np.random.default_rng(14)
    mask = rng.bit_generator.random_raw(dot.shape)
    rows = [binding.wide_row(0, dot - mask, encoded), binding.wide_row(1, mask, None)]
    shares = tuple(SharedTensor(binding.session.hex(), binding.operation().hex(), role, row,
                                binding.target_scale.denominator) for role, row in enumerate(rows))
    _wide_oracles(wide.terminal(binding, *shares), binding, x, weights, bias, quantized)
    with pytest.raises(ValueError, match="provider cannot add bias"):
        binding.wide_row(1, mask, encoded)
    with pytest.raises(ValueError, match="bias differs"):
        binding.wide_row(0, dot - mask, encoded + 1)
    with pytest.raises(ValueError, match="terminal identity"):
        wide.terminal(binding, *reversed(shares))
    with pytest.raises(ValueError, match="signed certificate"):
        bad = SharedTensor(shares[0].session_id, shares[0].tensor_id, 0,
                           np.full(dot.shape, 1 << 63, dtype="<u8") - shares[1].values, shares[0].scale)
        wide.terminal(binding, bad, shares[1])
    with pytest.raises(ValueError, match="wide range"):
        wide.admit(binding.plan, binding.session, binding.request, quantized, np.full_like(bias, 2**60))


def test_generated_wide_qk_requires_its_own_signed_certificate():
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime.shared_attention_bounds import signed_qk_code_bound

    # This one head pair suffices to refuse an otherwise valid grouped join.
    # All rows of the generated matrix quantize to 127 at weight step 1.
    row = np.ones((1, trained.WIDTH), dtype=np.float32)
    book = wide.codebook("int8", row[0])
    assert book.scale == Fraction(1, 4)
    weights = wide._binary32_weights(np.full((trained.CHANNELS, trained.WIDTH), 127, dtype=np.float32))
    bias = np.zeros(trained.CHANNELS, dtype=np.float32)
    ids = b"p" * 32, b"s" * 32, b"r" * 32
    key_row, _ = wide._plan_row(*ids, weights, bias, trained.SCHEDULE[0], book)
    query_row, _ = wide._plan_row(*ids, weights, bias, trained.SCHEDULE[-1], book)
    assert key_row.target_scale == query_row.target_scale == Fraction(1, 1 << 18)
    assert max(key_row.dot_bounds + query_row.dot_bounds) == 14_451_584
    assert max(key_row.wide_bounds + query_row.wide_bounds) < 1 << 63

    # The scalar oracle uses Python integers, independent of the lane bounds.
    # The score actually wraps, so tighter analysis alone cannot admit this fixture.
    def head(binding):
        return wide._scalar_oracle(row[0], weights, bias, book, binding.position,
                                   binding.target_scale)[:trained.DIM]

    score = sum(q * k for q, k in zip(head(query_row), head(key_row), strict=True))
    assert score == 46_997_000_972_548_482_007_040
    assert score > 1 << 64
    with pytest.raises(ValueError, match="signed accumulator"):
        signed_qk_code_bound(query_row.wide_bounds[:trained.DIM],
                             key_row.wide_bounds[:trained.DIM], accumulator_bits=64)
    assert signed_qk_code_bound((1 << 62, (1 << 62) - 1), (1, 1), accumulator_bits=64) == (1 << 63) - 1
    with pytest.raises(ValueError, match="signed accumulator"):
        signed_qk_code_bound((1 << 62, 1 << 62), (1, 1), accumulator_bits=64)


def _wide_qk_fixture(*, unsafe=False, bfv=False, session=b"s" * 32):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    ids = b"p" * 32, session, b"r" * 32
    book = wide.codebook("int8", np.ones(trained.WIDTH, dtype=np.float32))
    x = np.array([((np.arange(trained.WIDTH) + i) % 9 - 4) / 4
                  for i in range(len(trained.SCHEDULE))], dtype=np.float32)
    wb = []
    for channels, divisor in ((trained.CHANNELS, 128), (trained.WIDTH, 64)):
        w = np.zeros((channels, trained.WIDTH), dtype=np.float32)
        i = np.arange(channels)
        if unsafe:
            w.fill(127 / divisor)
        else:
            # One nonzero projection per K head keeps the public signed
            # certificate feasible without reducing Q width or lifting fewer lanes.
            if channels == trained.CHANNELS:
                i = i[::trained.DIM]
            w[i, i] = 127 / divisor
            w[i, (i + 23) % trained.WIDTH] = -61 / divisor
            if bfv and channels == trained.CHANNELS:
                # SEAL rejects a zero plaintext multiplier. Keep every
                # lane live without assuming a dense score certificate.
                rest = np.flatnonzero(~np.any(w, axis=1))
                w[rest, rest] = 1 / divisor
        bias = np.resize(np.array([0, 1, -2], dtype=np.float32), channels) / (4 * divisor)
        scales = np.full(channels, 1 / divisor, dtype=np.float32)
        codes = np.rint(w / scales[:, None]).astype(np.int8)
        codes.flags.writeable = scales.flags.writeable = bias.flags.writeable = False
        wb.append((trained.QuantizedWeight(codes, scales, 8), bias))
    keys = tuple(wide._plan_row(*ids, *wb[0], step, book) for step in trained.SCHEDULE)
    query = wide.admit_query(*ids, *wb[1], public_codebook=book)
    return keys, query, x, wb


def test_generated_wide_qk_preflight_refuses_wrap_and_inconsistent_key_units():
    from dataclasses import replace

    keys, (q, _), _, _ = _wide_qk_fixture(unsafe=True)
    rows = tuple(binding for binding, _ in keys)
    assert max(bound for row in (*rows, q) for bound in row.wide_bounds) < 1 << 63
    with pytest.raises(ValueError, match="signed accumulator"):
        handoff.WideQueryPlan(rows, q, generation=5)

    keys, (q, _), _, _ = _wide_qk_fixture()
    rows = tuple(binding for binding, _ in keys)
    assert q.target_scale != rows[0].target_scale
    with pytest.raises(ValueError, match="identity or scale"):
        handoff.WideQueryPlan((*rows[:-1], replace(rows[-1], target_scale=q.target_scale)), q, generation=5)


def test_generated_dense_wide_qk_exact_floor_reference():
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime.shared_attention_bounds import signed_qk_code_bound

    keys, (q, _), x, wb = _wide_qk_fixture(unsafe=True)
    bindings = [k for k, _ in keys]
    assert q.target_scale != bindings[0].target_scale
    for row in [*bindings, q]:
        assert set(row.dot_bounds) == {127 * 127 * trained.WIDTH}
        assert 2 * max(row.dot_bounds) < trained.MODULUS
        assert max(row.wide_bounds) < 1 << 62  # signed gap for exact truncation
    with pytest.raises(ValueError, match="signed accumulator"):
        handoff.WideQueryPlan(tuple(bindings), q, generation=5)

    # Fixed generated reference, not a selected trained precision. Exact
    # signed floor gives ceil(B / 2**16) as the absolute bound, including
    # negative nonmultiples. No material, shares, or native calls here.
    divisor = 1 << 16
    q_codes = wide._scalar_oracle(x[-1], *wb[1], q.codebook, q.position, q.target_scale)
    k_codes = [wide._scalar_oracle(row, *wb[0], key.codebook, key.position, key.target_scale)
               for row, key in zip(x, bindings, strict=True)]
    coarse_unit = q.target_scale * bindings[0].target_scale * divisor**2
    scores = []
    certificates = []
    for h in range(14):
        head = slice(h * trained.DIM, (h + 1) * trained.DIM)
        k_head = slice((h // 7) * trained.DIM, (h // 7 + 1) * trained.DIM)
        aq = q.wide_bounds[head]
        row_scores = []
        for values, key in zip(k_codes, bindings, strict=True):
            ak = key.wide_bounds[k_head]
            bounds = [[(b + divisor - 1) // divisor for b in lanes] for lanes in (aq, ak)]
            certificate = signed_qk_code_bound(*bounds, accumulator_bits=64)
            certificates.append(certificate)
            q_words = q_codes[head]
            k_words = values[k_head]
            oracle = sum((a // divisor) * (b // divisor) for a, b in zip(q_words, k_words, strict=True))
            actual = np.floor_divide(q_words, divisor) @ np.floor_divide(k_words, divisor)
            assert actual == oracle and abs(oracle) <= certificate
            unshifted = sum(a * b for a, b in zip(q_words, k_words, strict=True))
            error_bound = (divisor - 1) * (sum(aq) + sum(ak)) + trained.DIM * (divisor - 1)**2
            assert abs(oracle * divisor**2 - unshifted) <= error_bound
            row_scores.append(oracle)
        scores.append(row_scores)
    assert len(certificates) == 70 and max(certificates) == 16_026_233_563_971_915
    _check_wide_qk_fp64(x, wb, np.asarray(scores, dtype=np.int64), coarse_unit)


def test_generated_dense_qk_precision_attribution():
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision

    report = precision.run()
    assert report["thresholds"] == {"nrmse": .01, "max_over_reference_rms": .05}
    for profile in report["profiles"].values():
        assert profile["signed_projection_codes"] == 1536
        assert 2 * max(profile["bfv_dot_bounds"]) < trained.MODULUS
        assert all(shift["signed_scores"] == 70 for shift in profile["shifts"].values())
    fixed = report["profiles"]["int8/int8"]
    assert fixed["ordered_score_deltas"]["activation"]["cumulative_error"]["nrmse"] > .1
    radix = report["profiles"]["radix255/radix255"]
    assert radix["ordered_score_deltas"]["activation"]["cumulative_error"]["nrmse"] < .01
    assert radix["shifts"][16]["status"] == "ring64_refusal"
    shifted = radix["shifts"][17]
    assert shifted["ring64_certified_scores"] == 70
    assert shifted["status"] == "accuracy_refusal"
    assert shifted["nrmse"] > .01
    assert shifted["max_over_reference_rms"] < .05
    doubled = report["profiles"]["radix255-activation-weight"]
    assert doubled["inverse_units"] == [1 << 41, 1 << 42]
    assert max(doubled["maximum_wide_bounds"]) < 1 << 62
    assert doubled["shifts"][24]["ring64_certified_scores"] == 14
    accepted = doubled["shifts"][25]
    assert accepted["status"] == "pass"
    assert accepted["ring64_certified_scores"] == 70
    assert accepted["maximum_score_bound"] == 2_466_350_858_497_896_825


def test_generated_radix_signed_carry_and_bfv_refusal(monkeypatch):
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    activation = np.array([-32512, -128, -127, 128, 32512], dtype=np.int32)
    weights = np.array([[128, -32512, 127, -128, -32512]], dtype=np.int32)
    digits = wide._radix_digits(activation)
    assert digits[0].tolist() == [-127, 127, -127, -127, 127]
    assert digits[1].tolist() == [-127, -1, 0, 1, 127]
    weight_digits = tuple(digit.astype(np.int64) for digit in wide._radix_digits(weights))
    bounds = wide.radix_dot_bounds(weight_digits)
    actual, = precision._radix_dot_words(digits, weight_digits, bounds)
    assert actual == sum(int(a) * int(w) for a, w in zip(activation, weights[0], strict=True))
    assert actual < 0
    monkeypatch.setattr(trained, "MODULUS", 2 * max(map(max, bounds)) - 1)
    with pytest.raises(wide.PublicWideRefusal, match="signed BFV range"):
        wide.radix_dot_bounds(weight_digits)


def test_generated_qk_score_rejects_wrong_unit_and_signed_gap():
    from dataclasses import replace

    from examples.benchmarks import qwen_bumblebee_clear_qk as audit
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    keys, (q, _), _, (_, (weights, bias)) = _wide_qk_fixture()
    bindings = tuple(row for row, _ in keys)
    with pytest.raises(wide.PublicWideRefusal, match="rotation exceeds signed wide range"):
        wide._plan_rotation(q.plan, q.session, q.request, weights, bias, trained.SCHEDULE[-1],
                            q.codebook, q.heads, q.dot_bounds, (1 << 62,) * len(q.dot_bounds))
    with pytest.raises(ValueError, match="identity or scale"):
        audit._score_profile(replace(q, target_scale=q.target_scale / 2), bindings,
                             (), (), None, None, 16)
    no_gap = replace(q, wide_bounds=(1 << 62, *q.wide_bounds[1:]))
    assert audit._score_profile(no_gap, bindings, ((), ()), (), None, None, 16) == {
        "status": "truncate_signed_gap_or_scale",
    }


@pytest.mark.parametrize("dense", [False, True])
def test_clear_qk_cpu_admission(dense):
    from examples.benchmarks import qwen_bumblebee_clear_qk as audit

    _, _, x, candidates = _wide_qk_fixture(unsafe=dense, bfv=True)
    source = [(weights.values * weights.scales[:, None], bias) for weights, bias in candidates]
    report = audit.diagnose(x, np.ones(trained.WIDTH, dtype=np.float32), *source, source_sha256="a" * 64)
    assert report["signed_projection_codes"] == 1536
    exact = report["profiles"]["int8-wide-f16"]
    floor = report["profiles"]["int8-wide-f16-floor16"]
    assert floor["signed_scores"] == exact["signed_scores"] == 70
    if dense:
        assert exact["status"] == "ring64_refusal" and exact["ring64_certified_scores"] == 0
        assert floor["status"] == "pass" and floor["ring64_certified_scores"] == 70
    else:
        assert exact["status"] == "pass" and exact["ring64_certified_scores"] == 70
    assert floor["maximum_floor_delta"] <= floor["maximum_floor_delta_bound"]
    assert report["protected_floor_estimate"]["opening_array_bytes_both_directions"] == 761_856
    assert audit.resource_quote()["launch_available_bytes"] == 3_783_668_328


def test_clear_qk_radix_cpu_admission():
    from examples.benchmarks import qwen_bumblebee_clear_qk as audit
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision

    x, gamma, (q, k) = precision._fixture()
    report = audit.diagnose_radix(x, gamma, k, q, source_sha256="a" * 64)
    assert tuple(report["int8_control"]["profiles"]) == ("int8-wide-f16", "int8-wide-f16-floor16")
    result = report["radix255_activation_weight"]
    assert "inverse_units" not in result
    assert result["signed_projection_codes"] == 1536
    assert tuple(result["shifts"]) == (24, 25)
    assert result["shifts"][24]["status"] == "ring64_refusal"
    assert result["shifts"][25]["status"] == "pass"
    assert all(arm["signed_scores"] == 70 for arm in result["shifts"].values())
    assert [arm["opening_array_bytes_both_directions"] for arm in report["protected_floor_estimates"]] == [
        1_155_072, 1_204_224,
    ]
    quote = audit.resource_quote(radix=True)
    assert quote["radix_cpu_scratch_bytes"] == 39_583_744
    assert quote["launch_available_bytes"] == 3_833_148_008


def test_clear_qk_radix_requires_independent_pin(tmp_path, monkeypatch, capsys):
    from examples.benchmarks import qwen_bumblebee_clear_qk as audit

    monkeypatch.setattr(sys, "argv", ["audit", "--cache-root", str(tmp_path), "--output",
                                      str(tmp_path / "report.json"), "--radix255-activation-weight"])
    with pytest.raises(SystemExit, match="2"):
        audit.main()
    assert "requires --expected-qk-source-sha256" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", [None, "swapped", "replay", "foreign", "cancel"])
def test_generated_role_local_radix_dot(fault):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime.shared_mpc import ReferenceDealer, reconstruct, SharedTensor

    session = "a" * 64
    dealer = ReferenceDealer(session)
    order = wide.RadixProductOrder(b"p" * 32)
    owners = [wide.LocalRadixDot(order, session, role, (2,)) for role in (0, 1)]
    dots = [(-79, 5), (41, -19), (-68, 11), (-36, 63)]
    operations = [order.operation(*digits).hex() for digits in wide.RADIX_PRODUCTS]
    assert len(set(operations)) == 4
    assert set(operations).isdisjoint(wide.RadixProductOrder(b"q" * 32).operation(*d).hex()
                                     for d in wide.RADIX_PRODUCTS)
    shares = [dealer.split(np.array(dot, dtype=np.int64), op) for op, dot in zip(operations, dots, strict=True)]
    for cohort in shares[:3]:
        assert [owner.consume(local) for owner, local in zip(owners, cohort, strict=True)] == [None, None]
    if fault:
        for role, owner in enumerate(owners):
            product = shares[-1][role]
            if fault == "cancel":
                owner.cancel()
            elif fault in ("swapped", "replay"):
                product = shares[1 if fault == "swapped" else 2][role]
            else:
                product = SharedTensor(session, product.tensor_id, 1 - role, product.values)
            with pytest.raises(ValueError, match="accumulator unavailable|identity, order or ring unit differs"):
                owner.consume(product)
            with pytest.raises(ValueError, match="accumulator unavailable"):
                owner.consume(shares[-1][role])
        return
    local = [owner.consume(shares[-1][role]) for role, owner in enumerate(owners)]
    assert all(not words.flags.writeable for words in local)
    for role, owner in enumerate(owners):
        with pytest.raises(ValueError, match="accumulator unavailable"):
            owner.consume(shares[-1][role])
    result = reconstruct(*(SharedTensor(session, "terminal.generated-dot", role, words)
                           for role, words in enumerate(local)))
    expected = [ll + 255 * (lh + hl) + 65025 * hh for ll, lh, hl, hh in zip(*dots, strict=True)]
    np.testing.assert_array_equal(result.view("<i8"), expected)


@pytest.mark.parametrize("fault", [False, True])
def test_generated_radix_exact_floor_join(fault, monkeypatch):
    """Stub BFV/lift delivery; exercise the real peer, exact floor, KV and score APIs."""
    _check_radix_floor_join("late-cohort" if fault else "score", monkeypatch)


def test_generated_radix_projection_only(monkeypatch):
    assert _check_radix_floor_join("projection", monkeypatch)["signed_projection_codes"] == 1536


@pytest.mark.parametrize("case", ["projection", "late-v", "swapped-v", "wide-overflow"])
def test_generated_radix_projected_kv(case, monkeypatch, tmp_path, admitted_darwin, record_property):
    report = _qualify_radix_projected_kv(case, monkeypatch, tmp_path, trained.MAPPED_POLICY)
    if report is not None:
        record_property("generated_v", json.dumps(report, allow_nan=False))


def _qualify_radix_projected_kv(case, monkeypatch, tmp_path, policy, *, native=False, prepared=None):
    if case == "wide-overflow":
        _run_radix_projected_kv(case, monkeypatch, None, native=native)
        return None
    output = tmp_path / "generated-v.json"

    def run(resources):
        return _run_radix_projected_kv(case, monkeypatch, resources, native=native,
                                       prepared=None if prepared is None else prepared())

    if case == "projection":
        trained._controlled_report(output, policy, run)
        report = json.loads(output.read_text())
        assert report["signed_v_codes"] == 640
    else:
        report = _qualify_radix_refusal(policy, run)
        assert report["terminal_openings"] == 0
        assert not output.exists() and not list(tmp_path.glob(".generated-v.json-*"))
    return report


def _run_radix_projected_kv(case, monkeypatch, resources, *, native, prepared=None):
    from examples.benchmarks import qwen_bumblebee_clear_kv as clear_kv
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, reconstruct
    from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
    from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState

    if prepared is None:
        x, gamma, sources = precision._fixture()
        kw, kb = sources[1]
        del sources
        # Different weights, independent unit, signed bias, and no RoPE on V.
        vw, vb = np.roll(kw, 9, axis=1) * np.float32(8), -kb * np.float32(8)
        book = wide.codebook("radix255", gamma)
        ids = (b"p" * 32, os.urandom(32), os.urandom(32)) if native else (b"p" * 32, b"s" * 32, b"r" * 32)
        k = wide.prepare_radix_kv_projection((kw, kb), ids, book, x, rotate=True)
        if case == "wide-overflow":
            def no_dealer(*args, **kwargs):
                pytest.fail("V admission must fail before dealer issue")

            monkeypatch.setattr(ReferenceDealer, "__init__", no_dealer)
            with pytest.raises(wide.PublicWideRefusal, match="strict signed gap|signed wide range"):
                wide.prepare_radix_kv_projection((vw, np.full_like(vb, 1e8)), ids, book, x, rotate=False)
                ReferenceDealer(ids[1].hex())
            return
        v = wide.prepare_radix_kv_projection((vw, vb), ids, book, x, rotate=False)
    else:
        x, (vw, vb), book, ids, k, v = prepared
    plan, session, request = (value.hex() for value in ids)
    kv, products, inputs, steps = trained._radix_kv_schedule((k[0], k[-1]), (v[0], v[-1]))
    if prepared is None:
        assert v[1][0].floor_scale * 8 == k[1][0].floor_scale
    assert all(trained._radix_k_wire_quote(src[2], src[4]) == 10_696_292 for src in (k, v))
    assert tuple(p.projection.rotate for p in products) == ((True,) * 4 + (False,) * 4) * 5
    for i in range(0, len(inputs), 8):
        for k_input, v_input in zip(inputs[i:i + 4], inputs[i + 4:i + 8], strict=True):
            np.testing.assert_array_equal(k_input, v_input)
    wrong_rows = ((v[-1][0][0], v[-1][1][1]), *v[-1][1:])
    with pytest.raises(ValueError, match="same activation planes"):
        trained._radix_kv_schedule((k[0], k[-1]), (v[0], wrong_rows))
    assert trained._radix_k_wire_quote(products, steps, weight_frames=2) == 16_571_072
    resources.observe()
    slots = kv.exact_slots()
    dealer = ReferenceDealer(session, opened_element_budget=1280)
    admission = dealer.admit_exact_session(request, slots)
    class KVInventory(LocalPreprocessingInventory):
        def cancel(self):
            if not self._cancelled:
                self.final_floor_before_cancel = self.remaining == 25 and set(self._exact_masks) == {
                    slots[-1].operation_id
                } and set(self._triples) == {f"{slots[-1].operation_id}.carry.{bit}" for bit in range(1, 25)}
            super().cancel()

    inventories = [KVInventory(session, r, capacity=250) for r in (0, 1)]
    for slot in slots:
        for inventory, mask in zip(inventories, dealer.exact_truncation_masks(
                slot.shape, slot.operation_id, bits=slot.bits), strict=True):
            inventory.add_exact_truncation(slot.operation_id, mask)
        for bit in range(1, slot.bits):
            op = f"{slot.operation_id}.carry.{bit}"
            for inventory, triple in zip(inventories, dealer.multiplication_triples(slot.shape, op), strict=True):
                inventory.add_triple(op, triple)
    for inventory in inventories:
        inventory.bind_exact_admission(admission)

    async def run():
        fingerprints = "a" * 64, "b" * 64
        commitment = SharedSessionCommitment(
            session, "generated-radix-kv", plan, request,
            sha256(b"".join(row.operation() for row in kv.keys) + kv.operation()).hexdigest(),
            fingerprints, 2 * 5120 + 250 + 5, schedule_digest=admission.schedule_digest,
        )
        a, b = asyncio.Queue(maxsize=2), asyncio.Queue(maxsize=2)
        sockets = _LiftLoopback(a, b), _LiftLoopback(b, a)
        computes = [
            SharedComputeParty(
                PartyRuntime(session, role, burn_ledger=PreprocessingBurnLedger(capacity=250)),
                SharedPeerConnection(SharedSessionState(commitment, party=role), socket,
                                     max_payload_bytes=1 << 20, timeout_seconds=5,
                                     authenticated_peer_fingerprint=fingerprints[1 - role]),
                inventories[role], max_opening_elements=128, truncation="exact",
            )
            for role, socket in enumerate(sockets)
        ]
        owners = [handoff.NativeKeyCache(c, kv.keys, projected_kv=kv) for c in computes]
        pending = {}
        spent = set()
        pairs = 0
        rng = np.random.default_rng(33)
        fail_at = v[2][-1].operation(), 127
        addresses = tuple((product.operation(), lane) for product in products for lane in range(128))
        native_lifts = (_RadixNativeLifts(resources, ids[:2], addresses, fail_at if case == "late-v" else None)
                        if native else None)

        async def lift(owner, _, role, residue, modulus, factor, shift, context):
            nonlocal pairs
            address = context["operation"], context["first_tensor_index"]
            token = address, role
            assert (modulus, factor, shift) == (trained.MODULUS, 2, 1)
            assert (context["plan"], context["session"]) == ids[:2]
            expected, word = pending.pop(token)
            assert residue == expected and token not in spent
            spent.add(token)
            pairs += role == 0
            if case == "late-v" and address == fail_at:
                raise ValueError("injected final V lift refusal")
            return word

        if not native:
            monkeypatch.setattr(handoff.NativeKeyCache, "_lift_lane", lift)

        prior, saved, refusals, traffic = {}, {}, [], {}

        async def deliver(role, phase, position, residues, product, take):
            owner = owners[role]
            final = product == products[-1]
            if product == products[-8]:
                prior[role] = owner.tensors()
                saved[role] = tuple(t.values.tobytes() for t in prior[role])
            src = k if product.projection.rotate else v
            row = trained.SCHEDULE.index((phase, position))
            bias = src[5][row] if role == 0 and product.digits == wide.RADIX_PRODUCTS[-1] else None
            if final and case == "swapped-v":
                product = v[2][-2]
            try:
                await owner.consume_kv_reply(phase, position, residues, product, take, client_bias=bias)
            except ValueError as exc:
                expected = ("invalid staged radix product order or frame" if case == "swapped-v"
                            else "injected final V lift refusal")
                if not (final and case != "projection" and str(exc) == expected):
                    raise
                refusals.append(role)

        async def cohort(src, index):
            weights, _, products, inputs, steps, _, _ = src
            product = products[index]
            dot = product.select_weight(wide._radix_digits(weights.values)).astype(np.int64) @ inputs[index]
            shares = dealer.split(dot, product.operation().hex())
            residue0 = rng.integers(trained.MODULUS, size=dot.shape, dtype=np.int64)
            residues = residue0, (dot - residue0) % trained.MODULUS
            step = steps[index]
            # Use the actual BFV reply header validator with an opaque stub body.
            reply = trained.encode_frame(trained._header("masked_coefficient_reply", *step, product), b"x")
            trained._payload(reply, "masked_coefficient_reply", *step, 1, product)
            for role in (0, 1):
                pending.update({((product.operation(), lane), role): (int(residue), int(word))
                                for lane, (residue, word) in enumerate(zip(residues[role], shares[role].values,
                                                                         strict=True))})
            assert await asyncio.gather(*(
                deliver(role, *step, residues[role].astype(trained.linear.SHARE_DTYPE)
                        .reshape(trained.KEY_SHAPE), product, None)
                for role in (0, 1)
            )) == [None, None]

        result = None
        try:
            if native:
                loop = asyncio.get_running_loop()

                def sink(role):
                    def consume(phase, position, residues, product):
                        future = asyncio.run_coroutine_threadsafe(
                            deliver(role, phase, position, residues, product, native_lifts.take), loop)
                        return future.result()
                    return consume

                stats = await asyncio.to_thread(
                    trained._run_projection, x, None, None, trained.SCHEDULE, resources=resources, owned=True,
                    generated_sinks=lambda *_: (sink(0), sink(1)), generated_radix=(k[0], k[-1]),
                    generated_radix_value=(v[0], v[-1]),
                )
                noise = [r["masked_reply_noise_bits"] for r in stats["rows"]]
                assert len(noise) == 40 and min(noise) > 0
                assert stats["framed_bfv_bytes"] == 16_571_072
                traffic.update(reply_noise_bits=noise, framed_bfv_bytes=stats["framed_bfv_bytes"])
            else:
                for i in range(5):
                    for index in range(4 * i, 4 * (i + 1)):
                        await cohort(k, index)
                    assert all(owner._next == i and owner._pending_key is not None for owner in owners)
                    for index in range(4 * i, 4 * (i + 1)):
                        await cohort(v, index)
            if case == "projection":
                assert not refusals and all(owner._next == 5 and owner._pending_key is None for owner in owners)
                result = tuple(owner.tensors()[1] for owner in owners)
            else:
                assert sorted(refusals) == [0, 1] and all(inv.remaining == 0 for inv in inventories)
                for role, owner in enumerate(owners):
                    with pytest.raises(ValueError, match="owner unavailable"):
                        owner.tensors()
                    assert owner._next == 4 and owner._pending_key is owner._radix_dot is None
                    for local, before, data in zip(owner._cache.tensors(), prior[role], saved[role], strict=True):
                        assert local is before and local.values.tobytes() == data
        finally:
            cancelled = len(pending)
            pending.clear()
            if native_lifts is not None:
                native_lifts.cancel()
            await asyncio.gather(*(owner.retire() for owner in owners))
        assert all(s.closed for s in sockets) and all(inv.remaining == 0 for inv in inventories)
        if native_lifts is not None:
            pairs = len(native_lifts.issued)
            assert not native_lifts.pending and len(native_lifts.retired) == 2 * pairs
            assert native_lifts.cancelled_addresses == len(addresses) - pairs
            assert native_lifts.inner_bytes == pairs * 1831
            traffic["inner_lift_bytes"] = native_lifts.inner_bytes
        else:
            assert 2 * pairs == len(spent) and len(spent) + cancelled == 10240
        assert pairs == (4992 if case == "swapped-v" else 5120)
        floors = 9 if result is None else 10
        assert all(c.runtime.stats.multiplication_rounds == floors * 24 for c in computes)
        traffic.update(lift_pairs_spent=pairs, lift_addresses_cancelled=len(addresses) - pairs,
                       signed_floors=floors, terminal_openings=int(result is not None))
        if result is None:
            assert all(inv.final_floor_before_cancel for inv in inventories)
            raise _ExpectedRadixRefusal({**traffic, "retained_kv_rows_per_role": 4,
                                       "final_v_floor_cancelled": True})
        resources.begin_terminal()
        resources.observe()

        expected, denominator = clear_kv._scalar_value_codes(x, vw, vb, book.scale)
        assert all(t.scale == denominator for t in result)
        actual = reconstruct(*result).view("<i8")[0].transpose(1, 0, 2).reshape(5, 128)
        np.testing.assert_array_equal(actual, expected)
        assert np.any(actual < 0)
        fp64 = x.astype(np.float64) @ vw.astype(np.float64).T + vb
        error = actual / denominator - fp64
        rms = np.sqrt(np.mean(fp64**2))
        nrmse, max_error = np.sqrt(np.mean(error**2)) / rms, np.max(np.abs(error)) / rms
        assert nrmse <= 0.01 and max_error <= 0.05
        return {**traffic, "signed_v_codes": actual.size, "nrmse": nrmse,
                "max_error_over_reference_rms": max_error}

    return asyncio.run(run())


@pytest.mark.parametrize("case, error", [
    ("projection", None),
    ("late-v", None),
    ("qk-pin", r"K\+V source digest differs"),
    ("substituted-v", r"K\+V source digest differs"),
    ("v-shape", "shape"),
    ("v-dtype", "requires BF16"),
    ("v-bias-overflow", "strict signed gap|signed wide range"),
])
def test_pinned_radix_kv_generated_source(case, error, tmp_path, pinned_sparse_source,
                                         admitted_darwin, monkeypatch):
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime.shared_mpc import ReferenceDealer

    def change(entries):
        weight = entries[trained.STAGED_VALUE_WEIGHT]
        if case == "v-shape":
            weight["shape"] = weight["shape"][::-1]
        if case == "v-dtype":
            weight["dtype"] = "F16"  # Same byte extent; still wrong storage dtype.

    path, header_length = pinned_sparse_source(change)
    cache = tmp_path / "cache"
    path = _cache_qk_fixture(cache, path)
    _, gamma, (_, (kw, kb)) = precision._fixture()
    vw, vb = np.roll(kw, 9, axis=1) * np.float32(8), -kb * np.float32(8)
    if case == "v-bias-overflow":
        vb.fill(1e8)
    with path.open("r+b") as file:
        file.seek(8)
        header = json.loads(file.read(header_length))

        def write(name, data):
            file.seek(8 + header_length + header[name]["data_offsets"][0])
            file.write(data.astype(FLOAT_DTYPES["BF16"]).tobytes())

        for name, array in ((trained.STAGED_NORM, gamma), (trained.STAGED_WEIGHT, kw),
                            (trained.STAGED_BIAS, kb), (trained.STAGED_VALUE_WEIGHT, vw),
                            (trained.STAGED_VALUE_BIAS, vb)):
            write(name, array)
        file.flush()
        pin = _independent_k_source_pin(path, include_value=True)
        qk_pin = _independent_k_source_pin(path, include_query=True)
        assert pin != qk_pin
        if case == "substituted-v":
            write(trained.STAGED_VALUE_WEIGHT, kw)
            write(trained.STAGED_VALUE_BIAS, kb)
    if case == "qk-pin":
        pin = qk_pin
    # Sparse fixture: isolate the independent selected-byte gate from the
    # publisher check. The existing compact tests exercise real shard hashing.
    stream_pin = sha256(b"generated K+V shard stream")
    monkeypatch.setattr(trained, "PUBLISHER_CONFIG_SHA256",
                        sha256((path.parent / "config.json").read_bytes()).hexdigest())
    monkeypatch.setattr(trained, "PUBLISHER_SHARD_SHA256", stream_pin.hexdigest())
    monkeypatch.setattr(trained, "file_digest", lambda *_: stream_pin)

    def prepared():
        admitted = wide.prepare_pinned_radix_kv(cache_root=cache, expected_source_digest=pin,
                                                session=b"s" * 32, request=b"r" * 32)
        rows, value_source, _, _, k, v = admitted
        assert rows.shape == (5, 896) and rows.dtype == np.float32 and not rows.flags.writeable
        for actual, expected in zip(value_source, (vw, vb), strict=True):
            assert actual.dtype == np.float32 and not actual.flags.writeable
            np.testing.assert_array_equal(actual, expected.astype(FLOAT_DTYPES["BF16"]).astype(np.float32))
        assert v[1][0].floor_scale * 8 == k[1][0].floor_scale
        return admitted

    quote = wide.pinned_radix_kv_resource_quote(pin)
    assert quote["source_backing_bytes"] == trained.CHECKPOINT_BYTES
    assert quote["launch_available_bytes"] > _generated_radix_kv_launch_bytes()
    policy = trained._priced_policy(quote["launch_available_bytes"] - quote["reserve_bytes"],
                                    quote["reserve_bytes"])
    if error is not None:
        def no_dealer(*args, **kwargs):
            pytest.fail("unadmitted pinned V must not reach the dealer")

        monkeypatch.setattr(ReferenceDealer, "__init__", no_dealer)
        with pytest.raises(ValueError, match=error):
            _qualify_radix_projected_kv("late-v", monkeypatch, tmp_path, policy, prepared=prepared)
        assert not (tmp_path / "generated-v.json").exists()
        return
    report = _qualify_radix_projected_kv(case, monkeypatch, tmp_path, policy, prepared=prepared)
    if case == "projection":
        assert (report["signed_v_codes"], report["lift_pairs_spent"], report["signed_floors"],
                report["terminal_openings"]) == (640, 5120, 10, 1)
        assert (tmp_path / "generated-v.json").is_file()
        return
    assert (report["retained_kv_rows_per_role"], report["lift_pairs_spent"], report["signed_floors"],
            report["terminal_openings"]) == (4, 5120, 9, 0)
    assert report["final_v_floor_cancelled"]
    assert not (tmp_path / "generated-v.json").exists()


def _check_radix_floor_join(case, monkeypatch, resources=None):
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision

    x, gamma, sources = precision._fixture()
    ids = b"p" * 32, os.urandom(32) if resources is not None else b"s" * 32, b"r" * 32
    return _run_radix_floor_join(case, monkeypatch, x, gamma, sources, ids, resources)


def test_generated_radix_rejects_value_as_key_before_dealer(monkeypatch):
    from dataclasses import replace

    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime.shared_mpc import ReferenceDealer

    x, gamma, sources = precision._fixture()
    ids = b"p" * 32, b"s" * 32, b"r" * 32
    book, join, admitted, prepared = _prepare_radix_floor25(x, gamma, sources, ids)
    k_weights = admitted[0][3]
    v_matrix, v_bias = sources[1]
    v_weights = precision._radix_weights(np.roll(v_matrix, 9, axis=1) * np.float32(8))
    values = tuple(wide.admit_radix(*ids, v_weights, -v_bias, step, book,
                                   heads=trained.HEADS, rotate=False)[0] for step in trained.SCHEDULE)
    v_rows = tuple((binding, row[1]) for binding, row in zip(values, prepared[:-1], strict=True))
    q = join.projection
    # The normal planner already disallows identity rotation at Q width.
    q_without_rope = replace(q, row=replace(q.row, rotate=False))
    # Honest QK and paired KV admit at exactly these shapes and units.
    assert len(join.exact_slots()) == 6
    assert trained._radix_k_schedule(k_weights, prepared[:-1])[0] == join.keys
    kv, products, _, _ = trained._radix_kv_schedule((k_weights, prepared[:-1]), (v_weights, v_rows))
    assert kv.keys == join.keys and kv.values == values
    assert len(products) == 40 and len(kv.exact_slots()) == 10
    assert values[0].floor_scale != join.keys[0].floor_scale

    def dealer_tripwire(*args, **kwargs):
        pytest.fail("projection role must fail admission before dealer issue")

    monkeypatch.setattr(ReferenceDealer, "__init__", dealer_tripwire)
    with pytest.raises(ValueError, match="invalid supervised radix K schedule"):
        trained._radix_k_schedule(v_weights, v_rows)
        ReferenceDealer(ids[1].hex())
    with pytest.raises(ValueError, match="wide Q/K projections require RoPE"):
        handoff.WideQueryPlan(values, q, len(values))
        ReferenceDealer(ids[1].hex())
    with pytest.raises(ValueError, match="wide Q/K projections require RoPE"):
        handoff.WideQueryPlan(join.keys, q_without_rope, len(values))
        ReferenceDealer(ids[1].hex())
    with pytest.raises(ValueError, match="invalid supervised radix V schedule"):
        trained._radix_kv_schedule((k_weights, prepared[:-1]), (k_weights, prepared[:-1]))
        ReferenceDealer(ids[1].hex())


def _prepare_radix_floor25(x, gamma, sources, ids):
    from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    (qw, qb), (kw, kb) = sources
    clear._validated_source(x, kw, kb, gamma)
    if (qw.shape != (trained.WIDTH, trained.WIDTH) or qb.shape != (trained.WIDTH,)
            or any(v.dtype != np.float32 or not np.all(np.isfinite(v)) for v in (qw, qb))):
        raise ValueError("invalid radix Q source geometry or dtype")
    if (len(ids) != 3 or any(type(identifier) is not bytes or len(identifier) != 32 or not any(identifier)
                             for identifier in ids) or len(set(ids)) != 3):
        raise ValueError("invalid radix plan, session or request identity")

    book = wide.codebook("radix255", gamma)
    kweights, qweights = map(precision._radix_weights, (kw, qw))
    steps = (*trained.SCHEDULE, trained.SCHEDULE[-1])
    # Derive the planes here, from the owned normalized rows, rather than
    # accepting supplied planes or exposing a digest of private activations.
    admitted, prepared = [], []
    for row, step, weights, bias, heads in zip(
        (*x, x[-1]), steps, (kweights,) * len(trained.SCHEDULE) + (qweights,),
        (kb,) * len(trained.SCHEDULE) + (qb,),
        (trained.HEADS,) * len(trained.SCHEDULE) + (trained.WIDTH // trained.DIM,),
        strict=True,
    ):
        binding, codes, weight_digits = wide.admit_radix(*ids, weights, bias, step, book, heads=heads)
        planes = tuple(map(wide._freeze_array, book.encode(row[None])))
        wide.validate_radix_activation_planes(planes)
        admitted.append((binding, codes, weight_digits, weights))
        prepared.append((binding, planes))
    keys = tuple(binding for binding, _ in prepared[:-1])
    q = prepared[-1][0]
    join = handoff.WideQueryPlan(keys, q, len(keys))
    # Both transports and signed ring bounds must admit before dealer issue.
    trained._radix_k_schedule(kweights, prepared[:-1])
    q.bfv_weight_planes(qweights)
    return book, join, tuple(admitted), tuple(prepared)


def _run_radix_floor_join(case, monkeypatch, x, gamma, sources, ids, resources):
    from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, reconstruct
    from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
    from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    if case not in ("projection", "score", "late-cohort"):
        raise ValueError("invalid radix qualification arm")
    book, join, admitted, prepared = _prepare_radix_floor25(x, gamma, sources, ids)
    if resources is not None:
        resources.observe()
    keys, q = join.keys, join.projection
    native = resources is not None
    fault = case == "late-cohort"
    projection = case == "projection"
    plan, session, request = ids
    q_source, k_source = sources
    sources = (k_source,) * len(keys) + (q_source,)
    rows = (*x, x[-1])
    slots = join.exact_slots()
    assert sum(int(np.prod(slot.shape)) for slot in slots) == 1536
    assert sum(map(len, join.score_bounds)) == 70
    session_id = session.hex()
    dealer = ReferenceDealer(session_id, opened_element_budget=1536)
    admission = dealer.admit_exact_session(request.hex(), slots)
    inventories = [LocalPreprocessingInventory(session_id, r, capacity=151) for r in (0, 1)]
    for slot in slots:
        for inventory, mask in zip(inventories, dealer.exact_truncation_masks(
                slot.shape, slot.operation_id, bits=slot.bits), strict=True):
            inventory.add_exact_truncation(slot.operation_id, mask)
        for bit in range(1, slot.bits):
            op = f"{slot.operation_id}.carry.{bit}"
            for inventory, triple in zip(inventories, dealer.multiplication_triples(slot.shape, op), strict=True):
                inventory.add_triple(op, triple)
    if not projection:
        for inventory, triple in zip(inventories, dealer.multiplication_triples(
                (1, 14, 1, 5, 64), join.score_operation()), strict=True):
            inventory.add_triple(join.score_operation(), triple)
    for inventory in inventories:
        inventory.bind_exact_admission(admission)

    local_words = {}
    fail_at = q.product_order().operation(*wide.RADIX_PRODUCTS[-1]), 895
    traffic = {}

    async def lift(owner, _, role, residue, modulus, factor, shift, context):
        operation, lane = context["operation"], context["first_tensor_index"]
        assert (residue, modulus, factor, shift) == (0, trained.MODULUS, 2, 1)
        if fault and (operation, lane) == fail_at:
            raise ValueError("late generated lift refusal")
        return int(local_words[operation][role].flat[lane])

    addresses = tuple((binding.product_order().operation(*digits), lane)
                      for binding in (*keys, q) for digits in wide.RADIX_PRODUCTS
                      for lane in range(binding.heads * trained.DIM))
    issued, pending, retired = [], {}, set()
    inner_bytes = 0

    class Endpoint:
        def __init__(self, address, role, inner):
            self.address, self.role, self.inner = address, role, inner
            self.round = 0

        def start(self, *args):
            nonlocal inner_bytes
            payload = self.inner.start(*args)
            inner_bytes += len(payload)
            return payload

        def advance(self, payload):
            nonlocal inner_bytes
            self.round += 1
            if fault and self.address == fail_at and self.round == 2:
                raise ValueError("late generated lift refusal")
            payload, word = self.inner.advance(payload)
            if payload is not None:
                inner_bytes += len(payload)
            return payload, word

        def cancel(self):
            self.inner.cancel()
            retired.add((*self.address, self.role))

    def take(role, modulus, factor, shift, context):
        from pllm._native import generated_centered_lift_issue

        resources.check()
        address = context["operation"], context["first_tensor_index"]
        if not pending:
            assert address == addresses[len(issued)]
            issued.append(address)
            pair = generated_centered_lift_issue(modulus, factor, shift, plan, session, *address)
            pending.update((r, Endpoint(address, r, endpoint)) for r, endpoint in enumerate(pair))
        else:
            assert address == issued[-1]
        return pending.pop(role)

    if not native:
        monkeypatch.setattr(handoff.NativeKeyCache, "_lift_lane", lift)

    class ProjectionOwner(handoff.NativeKeyCache):
        async def _score_resident(self, query, *, operation):
            # Projection-only arm: return the local Q word to the retired
            # terminal oracle without executing the grouped multiplication.
            return query

    async def run():
        fingerprints = "a" * 64, "b" * 64
        commitment = SharedSessionCommitment(
            session_id, "generated-radix-floor25", plan.hex(), request.hex(),
            sha256(b"".join(k.operation() for k in keys) + join.operation()).hexdigest(),
            fingerprints, 2 * 6144 + 6 * 25 + 7, schedule_digest=admission.schedule_digest,
        )
        a, b = asyncio.Queue(maxsize=2), asyncio.Queue(maxsize=2)
        sockets = _LiftLoopback(a, b), _LiftLoopback(b, a)
        owners, computes = [], []
        owner_type = ProjectionOwner if projection else handoff.NativeKeyCache
        for role, socket in enumerate(sockets):
            compute = SharedComputeParty(
                PartyRuntime(session_id, role, burn_ledger=PreprocessingBurnLedger(capacity=151)),
                SharedPeerConnection(SharedSessionState(commitment, party=role), socket,
                                     max_payload_bytes=1 << 20, timeout_seconds=5,
                                     authenticated_peer_fingerprint=fingerprints[1 - role]),
                inventories[role], max_opening_elements=4480, truncation="exact",
            )
            owners.append(owner_type(compute, keys, query=join))
            computes.append(compute)
        values = [dealer.split(np.full(binding.shape, i + 1, dtype=np.int64),
                               f"sentinel.{i}", scale=binding.floor_scale)
                  for i, binding in enumerate(keys)]
        projections = [{}, {}] if projection else None
        refusals = []

        async def deliver(i, role, raw, digits):
            binding, bias, _, _ = admitted[i]
            query = i == len(keys)
            frame = handoff.radix_frame(binding, role, digits, raw.reshape(binding.shape),
                                       join=join.operation() if query else None)
            local_bias = bias if role == 0 and digits == wide.RADIX_PRODUCTS[-1] else None
            try:
                if query:
                    return await owners[role].consume_query(join, role, frame, take,
                                                            client_bias=local_bias, digits=digits)
                value = await owners[role].append(binding, frame, values[i][role], take,
                                                  client_bias=local_bias, digits=digits)
                if projection and value is not None:
                    projections[role][i] = value
            except ValueError as exc:
                if not (fault and query and digits == wide.RADIX_PRODUCTS[-1]
                        and str(exc) == "late generated lift refusal"):
                    raise
                refusals.append(role)

        result = None
        try:
            async def stub_row(i):
                binding, _, weight_digits, _ = admitted[i]
                activation = prepared[i][1]
                for digits in wide.RADIX_PRODUCTS:
                    act, weight = digits
                    product = binding.product_order().operation(*digits)
                    dot = weight_digits[weight].astype(np.int64) @ activation[act].astype(np.int64)
                    local_words[product] = tuple(t.values for t in dealer.split(dot, product.hex()))
                    raw = np.zeros(binding.shape, dtype=trained.linear.SHARE_DTYPE)
                    delivered = await asyncio.gather(*(deliver(i, r, raw, digits) for r in (0, 1)),
                                                     return_exceptions=True)
                    del local_words[product]
                    for value in delivered:
                        if isinstance(value, BaseException):
                            raise value
                    if digits != wide.RADIX_PRODUCTS[-1]:
                        assert delivered == [None, None]
                return delivered

            if native:
                from test_qwen_bumblebee_query_rope import _deliver_radix_query, _radix_q_wire_quote

                loop = asyncio.get_running_loop()

                def sink(i, role, digits, raw):
                    return asyncio.run_coroutine_threadsafe(deliver(i, role, raw, digits), loop).result()

                def k_sink(role):
                    def consume(phase, position, raw, product):
                        return sink(trained.SCHEDULE.index((phase, position)), role, product.digits, raw)
                    return consume

                k_stats = await asyncio.to_thread(
                    trained._run_projection, x, None, k_source[1], trained.SCHEDULE, resources=resources,
                    owned=True, generated_sinks=lambda *_: (k_sink(0), k_sink(1)),
                    generated_radix=(admitted[0][3], prepared[:-1]),
                )
                traffic["k_noise_bits"] = [row["masked_reply_noise_bits"] for row in k_stats["rows"]]
                traffic["k_framed_bytes"] = k_stats["framed_bfv_bytes"]
                assert len(traffic["k_noise_bits"]) == 20 and min(traffic["k_noise_bits"]) > 0
            else:
                for i in range(len(keys)):
                    await stub_row(i)

            resident = tuple(owner.tensors() for owner in owners)
            prior = tuple(tuple(t.values.copy() for t in kv) for kv in resident)
            if native:
                def q_sinks(product):
                    return tuple(lambda raw, r=r: sink(len(keys), r, product.digits, raw) for r in (0, 1))

                result, noise, wire = await _deliver_radix_query(
                    join, admitted[-1][3], prepared[-1][1], q_sinks, resources)
                assert wire == _radix_q_wire_quote(q.bfv_products(), join.operation())
                assert len(noise) == 16 and min(noise) > 0
                assert tuple(issued) == addresses and not pending and len(retired) == 2 * len(issued)
                assert len(issued) == 6144 and inner_bytes == 1831 * len(issued)
                traffic.update(q_noise_bits=noise, q_framed_bytes=wire,
                               lift_pairs=len(issued), inner_lift_bytes=inner_bytes)
            else:
                result = await stub_row(len(keys))
            if fault:
                assert sorted(refusals) == [0, 1] and result == [None, None]
                traffic.update(prior_kv_rows_preserved=len(keys), terminal_openings=0)
                assert all(c.runtime.stats.multiplication_rounds == 5 * 24 for c in computes)
                for r, owner in enumerate(owners):
                    with pytest.raises(ValueError, match="owner unavailable"):
                        owner.tensors()
                    assert owner._next == 5
                    for current, original, saved in zip(owner._cache.tensors(), resident[r], prior[r], strict=True):
                        if current is not original or not np.array_equal(current.values, saved):
                            raise ValueError("radix refusal changed prior resident K/V")
        finally:
            for endpoint in pending.values():
                endpoint.cancel()
            await asyncio.gather(*(owner.retire() for owner in owners))
        assert all(s.closed for s in sockets)
        assert all(inv.remaining == 0 for inv in inventories)
        if native:
            resources.begin_terminal()
            resources.observe()
        if not fault:
            assert all(c.runtime.stats.multiplication_rounds == 6 * 24 + (not projection) for c in computes)
            codes = [tuple(v // (1 << 25) for v in wide._scalar_oracle(
                row, weights, bias, book, binding.position, binding.target_scale))
                     for (binding, _, _, weights), row, (_, bias) in zip(admitted, rows, sources, strict=True)]
            if projection:
                for i, expected in enumerate(codes):
                    pair = result if i == len(keys) else [local[i] for local in projections]
                    if not np.array_equal(reconstruct(*pair).view("<i8").ravel(), expected):
                        raise ValueError("radix projection signed code parity failed")
                traffic["signed_projection_codes"] = sum(map(len, codes))
            else:
                scores = [[sum(codes[-1][h * 64 + j] * k[h // 7 * 64 + j] for j in range(64))
                           for k in codes[:-1]] for h in range(14)]
                assert all(t.scale == q.floor_scale * keys[0].floor_scale for t in result)
                actual = reconstruct(*result).view("<i8")[0, :, 0, :]
                if not np.array_equal(actual, scores):
                    raise ValueError("radix terminal signed score parity failed")
                traffic.update(_check_fp64_scores(x, (k_source, q_source), actual,
                                                  1 / (q.floor_scale * keys[0].floor_scale)))
        if native:
            resources.observe()
        return traffic

    return asyncio.run(run())


class _ExpectedRadixRefusal(Exception):
    pass


class _RadixNativeLifts:
    """Issue only the next pair and count the inner lift payloads."""

    def __init__(self, resources, ids, addresses, fail_at):
        self.resources, self.ids, self.addresses, self.fail_at = resources, ids, addresses, fail_at
        self.issued, self.pending, self.retired = [], {}, set()
        self.inner_bytes = 0
        self.cancelled_addresses = None

    class Endpoint:
        def __init__(self, owner, inner, address, role):
            self.owner, self.inner, self.address, self.role = owner, inner, address, role
            self.round = 0

        def start(self, *args):
            body = self.inner.start(*args)
            self.owner.inner_bytes += len(body)
            return body

        def advance(self, body):
            self.round += 1
            if self.address == self.owner.fail_at and self.round == 2:
                raise ValueError("injected final V lift refusal")
            payload, word = self.inner.advance(body)
            if payload is not None:
                self.owner.inner_bytes += len(payload)
            return payload, word

        def cancel(self):
            self.inner.cancel()
            self.owner.retired.add((*self.address, self.role))

    def take(self, role, modulus, factor, shift, context):
        from pllm._native import generated_centered_lift_issue

        assert self.cancelled_addresses is None
        self.resources.check()
        address = context["operation"], context["first_tensor_index"]
        assert (context["plan"], context["session"]) == self.ids
        if not self.pending:
            assert address == self.addresses[len(self.issued)]
            pair = generated_centered_lift_issue(modulus, factor, shift, *self.ids, *address)
            self.issued.append(address)
            self.pending.update((r, self.Endpoint(self, endpoint, address, r)) for r, endpoint in enumerate(pair))
        else:
            assert address == self.issued[-1]
        return self.pending.pop(role)

    def cancel(self):
        self.cancelled_addresses = len(self.addresses) - len(self.issued)
        for endpoint in self.pending.values():
            endpoint.cancel()
        self.pending.clear()


def _generated_radix_kv_launch_bytes():
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    return wide.radix_kv_resource_quote()["launch_available_bytes"]


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_RADIX_KV") != "1", reason="opt-in generated native radix K/V")
@pytest.mark.parametrize("case", ["projection", "late-v", "swapped-v"])
def test_live_generated_radix_kv(case, monkeypatch, tmp_path, record_property):
    reserve = trained.resource_quote()["host_reserve_bytes"]
    policy = trained._priced_policy(_generated_radix_kv_launch_bytes() - reserve, reserve)
    report = _qualify_radix_projected_kv(case, monkeypatch, tmp_path, policy, native=True)
    record_property("generated_radix_kv", json.dumps(report, allow_nan=False))


def _pinned_kv_inputs():
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    source = trained._source_digest(os.environ.get("PLLM_BUMBLEBEE_PINNED_KV_SHA256"))
    cache_root = Path(os.environ["PLLM_BUMBLEBEE_PINNED_KV_CACHE"])
    if not cache_root.is_absolute() or ".." in cache_root.parts:
        raise ValueError("pinned K+V cache must be absolute without parent traversal")
    return source, cache_root, wide.pinned_radix_kv_resource_quote(source)


@pytest.mark.parametrize("pin", [None, "", "not-a-sha256"])
def test_pinned_kv_requires_external_pin(monkeypatch, pin):
    monkeypatch.delenv("PLLM_BUMBLEBEE_PINNED_KV_CACHE", raising=False)
    if pin is None:
        monkeypatch.delenv("PLLM_BUMBLEBEE_PINNED_KV_SHA256", raising=False)
    else:
        monkeypatch.setenv("PLLM_BUMBLEBEE_PINNED_KV_SHA256", pin)
    with pytest.raises(ValueError, match="SHA-256"):
        _pinned_kv_inputs()


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PINNED_RADIX_KV") != "1",
                    reason="opt-in pinned radix floor25 K/V qualification")
@pytest.mark.parametrize("case", ["late-v", "projection"])
def test_live_pinned_radix_kv(case, monkeypatch, tmp_path, record_property):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    source, cache_root, quote = _pinned_kv_inputs()
    reserve = quote["reserve_bytes"]
    policy = trained._priced_policy(quote["launch_available_bytes"] - reserve, reserve)

    def prepared():
        return wide.prepare_pinned_radix_kv(
            cache_root=cache_root, expected_source_digest=source,
            session=os.urandom(32), request=os.urandom(32),
        )

    report = _qualify_radix_projected_kv(case, monkeypatch, tmp_path, policy, native=True, prepared=prepared)
    record_property("pinned_radix_kv", json.dumps(report, allow_nan=False))


def _qualify_radix_refusal(policy, run):
    """Accept a checked protocol refusal only through the no-report success handoff."""
    resources = trained.ExecutionResourceScope(policy)
    entry = resources._scopefull
    try:
        resources.start()
        try:
            run(resources)
        except _ExpectedRadixRefusal as refusal:
            counters, = refusal.args
        else:
            raise AssertionError("expected final radix product refusal")
        resources.begin_terminal()
        entry.run(entry.records["retire"])
        # Capture a live post-retirement reading before finish requests the
        # final decision sample (which can veto but cannot change diagnostics).
        resources.observe()
        resources.finish()
        evidence = resources._action(entry.records["result"], lambda: {
            **counters, "resource_observation": resources.diagnostics(),
        })
        resources._success_handoff()
    except BaseException as error:
        entry.fail(error)
        raise
    return evidence


@pytest.mark.parametrize("phase", [None, "_retire", "_final_observation", "_join_monitor"])
def test_generated_radix_refusal_requires_clean_scope(phase, admitted_darwin, monkeypatch):
    from pllm.runtime import host_swap

    snapshot = host_swap.host_snapshot()
    retired_snapshot = {
        **snapshot, "inactive_count": snapshot["inactive_count"] - (1 << 30) // snapshot["page_bytes"],
        "available_estimate_bytes": snapshot["available_estimate_bytes"] - (1 << 30),
    }
    original_retire = trained.ExecutionResourceScope._retire
    fault = RuntimeError(f"late veto: {phase}")
    events = []
    entries = []

    def retire(resources, **kwargs):
        original_retire(resources, **kwargs)
        if "retired" not in events:
            events.append("retired")
        if phase == "_retire":
            raise fault

    monkeypatch.setattr(host_swap, "host_snapshot",
                        lambda: (retired_snapshot if "retired" in events else snapshot).copy())
    monkeypatch.setattr(trained.ExecutionResourceScope, "_retire", retire)
    if phase not in (None, "_retire"):
        original = getattr(trained.ExecutionResourceScope, phase)

        def veto(resources):
            original(resources)
            assert events == ["refused", "retired"]
            raise fault

        monkeypatch.setattr(trained.ExecutionResourceScope, phase, veto)

    def refuse(resources):
        entries.append(resources._scopefull)
        events.append("refused")
        raise _ExpectedRadixRefusal({"terminal_openings": 0})

    if phase is None:
        evidence = _qualify_radix_refusal(trained.MAPPED_POLICY, refuse)
        assert evidence["terminal_openings"] == 0
        assert evidence["resource_observation"]["minimum_available_bytes"] == 31 << 30
        assert entries[0].state == "RELEASED"
        assert entries[0].acceptance_complete()
    else:
        with pytest.raises(RuntimeError) as caught:
            _qualify_radix_refusal(trained.MAPPED_POLICY, refuse)
        assert caught.value is fault
    assert events == ["refused", "retired"]


@pytest.mark.he
@pytest.mark.parametrize("case", [
    pytest.param("projection", marks=pytest.mark.skipif(
        os.getenv("PLLM_TEST_BUMBLEBEE_RADIX_PROJECTION") != "1", reason="opt-in projection opening")),
    pytest.param("score", marks=pytest.mark.skipif(
        os.getenv("PLLM_TEST_BUMBLEBEE_RADIX_QK") != "1", reason="opt-in terminal score")),
    pytest.param("late-cohort", marks=pytest.mark.skipif(
        os.getenv("PLLM_TEST_BUMBLEBEE_RADIX_QK") != "1", reason="opt-in late-cohort refusal")),
])
def test_live_generated_radix_floor25(case, tmp_path, monkeypatch, record_property):
    output = tmp_path / "generated-radix-floor25.json"
    reserve = trained.resource_quote()["host_reserve_bytes"]
    floor = _generated_radix_floor25_launch_bytes()
    policy = trained._priced_policy(floor - reserve, reserve)

    def run(resources):
        report = _check_radix_floor_join(case, monkeypatch, resources)
        if case == "late-cohort":
            raise _ExpectedRadixRefusal(report)
        return report

    if case == "late-cohort":
        report = _qualify_radix_refusal(policy, run)
        assert not output.exists()
        assert not list(tmp_path.glob(f".{output.name}-*"))
    else:
        trained._controlled_report(output, policy, run)
        report = json.loads(output.read_text())
    assert ("signed_projection_codes" in report) == (case == "projection")
    assert ("signed_scores" in report) == (case == "score")
    record_property("generated_radix_floor25", json.dumps(report, allow_nan=False))


_PINNED_RADIX_QK_SHA256 = "4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad"
_PINNED_RADIX_PROFILE = "pllm.bumblebee.layer0-qk.protected-radix255-floor25.v1"


def _generated_radix_floor25_launch_bytes():
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    # Sequential K/Q allowance plus radix planes and exact-floor material,
    # with the same 25% margin as the underlying generated quote.
    return wide.supervised_generated_quote()["launch_available_bytes"] + 640 * trained.MIB


def _pinned_radix_floor25_quote():
    base = trained.resource_quote()
    join = _generated_radix_floor25_launch_bytes()
    matrix_elements = (trained.WIDTH + trained.CHANNELS) * trained.WIDTH
    # Charge both the reader's FP32 output and the immutable owned copy.
    snapshot = 4 * (matrix_elements + trained.WIDTH + trained.CHANNELS
                    + (len(trained.SCHEDULE) + 1) * trained.WIDTH)
    # Overlap the two matrices at eight 8-byte equivalents each for validation,
    # radix codes, temporary digit planes, rotation certificates and FP64 oracle.
    matrix_work = 64 * matrix_elements
    extra = 2 * snapshot + matrix_work + trained.MIB  # bounded whole-file hash scratch
    margin = (extra + 3) // 4
    return {"source_backing_already_charged_bytes": base["source_backing_bytes"],
            "generated_join_launch_available_bytes": join, "immutable_source_bytes": snapshot,
            "matrix_and_oracle_bytes": matrix_work, "hash_scratch_bytes": trained.MIB,
            "source_join_margin_bytes": margin, "reserve_bytes": base["host_reserve_bytes"],
            "launch_available_bytes": join + extra + margin}


def _run_pinned_radix_floor25(case, monkeypatch, resources, cache_root):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    if case not in ("score", "late-cohort"):
        raise ValueError("pinned radix entry permits terminal scores and refusal only")
    if not cache_root.is_absolute():
        raise ValueError("pinned radix cache path must be absolute")
    resources.check()
    x, gamma, k, q, accounting = trained._bounded_checkpoint(
        include_query=True, cache_root=cache_root, expected_source_digest=_PINNED_RADIX_QK_SHA256,
        whole_file_pins=(trained.PUBLISHER_CONFIG_SHA256, trained.PUBLISHER_SHARD_SHA256),
    )
    resources.observe()
    source = accounting["verified_source_sha256"]
    if source != _PINNED_RADIX_QK_SHA256:
        raise ValueError("radix Q+K source differs from independently attested pin")
    x, gamma, kw, kb, qw, qb = map(wide._freeze_array, (x, gamma, *k, *q))
    plan = sha256(json.dumps([
        _PINNED_RADIX_PROFILE, trained.linear.MODEL, trained.linear.REVISION,
        trained.PUBLISHER_CONFIG_SHA256, trained.PUBLISHER_SHARD_SHA256, source,
        trained.TOKENS, trained.SCHEDULE, "BF16", "float32",
        trained.WIDTH, trained.WIDTH // trained.DIM, trained.HEADS, trained.DIM,
        wide.RADIX, wide.RADIX_FLOOR_BITS,
    ], separators=(",", ":")).encode()).digest()
    ids = plan, os.urandom(32), os.urandom(32)
    metrics = _run_radix_floor_join(case, monkeypatch, x, gamma, ((qw, qb), (kw, kb)), ids, resources)
    return {**metrics, "profile": _PINNED_RADIX_PROFILE, "source_sha256": source,
            "plan_sha256": plan.hex(), "resource_quote": _pinned_radix_floor25_quote()}


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PINNED_RADIX_QK") != "1",
                    reason="opt-in pinned radix floor25 terminal-only qualification")
@pytest.mark.parametrize("case", ["late-cohort", "score"])
def test_live_pinned_radix_floor25(case, tmp_path, monkeypatch, record_property):
    cache_root = Path(os.environ["PLLM_BUMBLEBEE_PINNED_RADIX_CACHE"])
    report_path = tmp_path / "pinned-radix-floor25.json"
    quote = _pinned_radix_floor25_quote()
    reserve = quote["reserve_bytes"]
    policy = trained._priced_policy(quote["launch_available_bytes"] - reserve, reserve)

    def run(resources):
        result = _run_pinned_radix_floor25(case, monkeypatch, resources, cache_root)
        if case == "late-cohort":
            raise _ExpectedRadixRefusal(result)
        return result

    if case == "late-cohort":
        report = _qualify_radix_refusal(policy, run)
        assert report["terminal_openings"] == 0 and "signed_scores" not in report
        assert not report_path.exists() and not list(tmp_path.glob(f".{report_path.name}-*"))
    else:
        trained._controlled_report(report_path, policy, run)
        report = json.loads(report_path.read_text())
        assert report["signed_scores"] == 70
    assert "signed_projection_codes" not in report
    record_property("pinned_radix_floor25", json.dumps(report, allow_nan=False))


@pytest.mark.parametrize("fault", [
    "digest", "swap-qk", "row-shape", "domain", "k-plane", "q-plane", "bfv-bound", "score-bound",
    "entry-veto", "source-veto", "admission-veto",
])
def test_pinned_radix_refuses_before_provisioning(fault, tmp_path, monkeypatch):
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime import shared_mpc

    x, gamma, (q, k) = precision._fixture()
    digest = _PINNED_RADIX_QK_SHA256 if fault != "digest" else "0" * 64
    if fault == "swap-qk":
        q, k = k, q
    if fault == "row-shape":
        x = x[:-1]
    if fault == "domain":
        x[0, 0] = 2**16
    if fault == "score-bound":
        # Saturate both balanced weight digits across every input lane.
        # Each limb dot fits BFV and each wide lane fits the floor contract,
        # but summing the 64 floored lane products cannot fit signed ring64.
        for weights, _ in (q, k):
            weights.fill(np.float32(1 / 16))
    if fault in ("k-plane", "q-plane"):
        original = wide.Codebook.encode
        calls = []

        def encode(book, row):
            low, high = original(book, row)
            calls.append(None)
            if len(calls) == (1 if fault == "k-plane" else 6):
                low[0] = -128
            return low, high

        monkeypatch.setattr(wide.Codebook, "encode", encode)

    def no_dealer(*args, **kwargs):
        pytest.fail("radix provisioning entered after invalid admission")

    events = []

    def source(**kwargs):
        assert events == ["check"]
        assert kwargs == {"include_query": True, "cache_root": tmp_path,
                          "expected_source_digest": _PINNED_RADIX_QK_SHA256,
                          "whole_file_pins": (trained.PUBLISHER_CONFIG_SHA256, trained.PUBLISHER_SHARD_SHA256)}
        events.append("source returned after descriptor close")
        return x, gamma, k, q, {"verified_source_sha256": digest}

    monkeypatch.setattr(trained, "_bounded_checkpoint", source)
    monkeypatch.setattr(shared_mpc, "ReferenceDealer", no_dealer)
    if fault == "bfv-bound":
        monkeypatch.setattr(trained, "MODULUS", 3)

    def check():
        events.append("check")
        if fault == "entry-veto":
            raise ValueError("resource scope veto")

    def observe():
        events.append("observe")
        if (fault == "source-veto" or (fault == "admission-veto" and events.count("observe") == 2)):
            raise ValueError("resource scope veto")

    resources = SimpleNamespace(check=check, observe=observe)
    with pytest.raises(ValueError, match={
        "digest": "independently attested pin", "swap-qk": "geometry", "row-shape": "geometry",
        "domain": "RMSNorm domain", "k-plane": "activation planes", "q-plane": "activation planes",
        "bfv-bound": "signed BFV range", "score-bound": "QK signed accumulator bound exceeds its ring",
        "entry-veto": "resource scope veto", "source-veto": "resource scope veto",
        "admission-veto": "resource scope veto",
    }[fault]):
        _run_pinned_radix_floor25("score", monkeypatch, resources, tmp_path)
    expected = ["check"]
    if fault != "entry-veto":
        expected += ["source returned after descriptor close", "observe"]
    if fault == "admission-veto":
        expected.append("observe")
    assert events == expected


def test_generated_radix_floor25_exercises_both_query_planes():
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision

    x, gamma, sources = precision._fixture()
    _, _, _, prepared = _prepare_radix_floor25(x, gamma, sources, (b"p" * 32, b"s" * 32, b"r" * 32))
    assert all(np.any(plane) for plane in prepared[-1][1])


@pytest.mark.parametrize("case", ["score", "late-cohort"])
def test_pinned_radix_bridge_generated_source(case, tmp_path, monkeypatch):
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision

    x, gamma, (q, k) = precision._fixture()
    q = tuple(v * np.float32(8) for v in q)
    real_join = _run_radix_floor_join
    real_prepare = _prepare_radix_floor25
    monkeypatch.setattr(trained, "_bounded_checkpoint", lambda **_: (
        x, gamma, k, q, {"verified_source_sha256": _PINNED_RADIX_QK_SHA256},
    ))

    def check_units(rows, norm, sources, ids):
        prepared = real_prepare(rows, norm, sources, ids)
        join = prepared[1]
        assert join.projection.floor_scale != join.keys[0].floor_scale
        assert all((b.plan, b.session, b.request) == ids for b in (*join.keys, join.projection))
        return prepared

    def stub_join(arm, patch, rows, norm, sources, ids, resources):
        assert arm == case and resources is live
        assert all(not v.flags.writeable for v in (rows, norm, *sources[0], *sources[1]))
        assert not np.shares_memory(rows, x)
        assert len(set(ids)) == 3
        return real_join(arm, patch, rows, norm, sources, ids, None)

    monkeypatch.setitem(globals(), "_run_radix_floor_join", stub_join)
    monkeypatch.setitem(globals(), "_prepare_radix_floor25", check_units)
    live = SimpleNamespace(check=lambda: None, observe=lambda: None)
    report = _run_pinned_radix_floor25(case, monkeypatch, live, tmp_path)
    assert report["source_sha256"] == _PINNED_RADIX_QK_SHA256
    assert report["resource_quote"]["launch_available_bytes"] == 5_040_228_808
    assert "signed_projection_codes" not in report
    if case == "late-cohort":
        assert report["prior_kv_rows_preserved"] == 5 and report["terminal_openings"] == 0
        assert "signed_scores" not in report
    else:
        assert report["signed_scores"] == 70


def test_generated_radix_k_transport_binding():
    from examples.benchmarks import qwen_bumblebee_qk_precision as precision
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    x, gamma, (_, (matrix, bias)) = precision._fixture()
    weights = precision._radix_weights(matrix)
    book = wide.codebook("radix255", gamma)
    rows = []
    for row, step in zip(x, trained.SCHEDULE, strict=True):
        binding, _, _ = wide.admit_radix(b"p" * 32, b"s" * 32, b"r" * 32, weights, bias, step,
                                        book, heads=trained.HEADS)
        digits = tuple(wide._freeze_array(plane) for plane in book.encode(row[None]))
        rows.append((binding, digits))
    bindings, products, inputs, schedule = trained._radix_k_schedule(weights, rows)
    assert len(products) == len(inputs) == len(schedule) == 20
    assert len({product.operation() for product in products}) == 20
    for i, product in enumerate(products):
        row, index = divmod(i, 4)
        assert product.projection is bindings[row]
        assert product.digits == wide.RADIX_PRODUCTS[index]
        assert inputs[i] is rows[row][1][product.digits[0]]
    raw = weights.values.astype("<i4").tobytes() + weights.scales.astype("<f4").tobytes()
    planes = trained._radix_k_planes(bindings, trained._radix_k_weights(raw))
    for product in products:
        assert product.select_weight(planes) is planes[product.digits[1]]
    with pytest.raises(ValueError, match="frame length"):
        trained._radix_k_weights(raw[:-1])
    with pytest.raises(ValueError):
        trained._radix_k_planes(bindings, trained._radix_k_weights(b"\xff\xff\xff\x7f" + raw[4:]))
    with pytest.raises(ValueError, match="schedule"):
        trained._radix_k_schedule(weights, rows[:-1])
    phase, pos = schedule[-1]
    kind = "masked_coefficient_reply"
    wire = encode_frame(trained._header(kind, phase, pos, products[-1]), b"\x00")
    assert trained._payload(wire, kind, phase, pos, 1, products[-1]) == b"\x00"
    for replay in (products[-2], products[-5]):
        with pytest.raises(ValueError, match="expected phase"):
            trained._payload(wire, kind, phase, pos, 1, replay)
    legacy = encode_frame(trained._header(kind, phase, pos), b"\x00")
    assert trained._payload(legacy, kind, phase, pos, 1) == b"\x00"
    with pytest.raises(ValueError, match="expected phase"):
        trained._payload(legacy, kind, phase, pos, 1, products[-1])
    assert trained._radix_k_wire_quote(products, schedule) > 40 * trained.coefficient.CIPHERTEXT_BYTES


@pytest.mark.parametrize("fault", [None, "late", "missing"])
def test_generated_radix_k_transport_end(fault):
    import socket

    a, b = socket.socketpair()
    with a, b:
        if fault == "late":
            a.sendall(b"x")
        a.shutdown(socket.SHUT_WR)
        if fault == "late":
            with pytest.raises(ValueError, match="late radix"):
                trained._require_transport_end(b, None)
        elif fault == "missing":
            with pytest.raises(EOFError, match="closed mid-frame"):
                trained._receive(b, trained.coefficient.CIPHERTEXT_BYTES)
        else:
            trained._require_transport_end(b, None)
@pytest.mark.parametrize("case", ["exact", "wrong-scale", "final-q-lane"])
def test_generated_wide_qk_join(case):
    _check_wide_qk_join(case, native=False)


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_WIDE_QK_LIFT") != "1", reason="opt-in wide QK lift")
@pytest.mark.parametrize("case", ["exact", "final-q-lane"])
def test_live_generated_wide_qk_lift(case):
    _check_wide_qk_join(case, native=True)


@pytest.mark.parametrize("case", ["exact", "final-q-lane"])
def test_generated_sparse_bfv_wide_qk_arithmetic(case):
    _check_wide_qk_join(case, native=False, bfv_fixture=True)


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_WIDE_QK_BFV") != "1", reason="opt-in wide QK BFV")
@pytest.mark.parametrize("case", ["exact", "final-q-lane"])
def test_live_generated_bfv_wide_qk(case, tmp_path, record_property):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    output = tmp_path / "generated-bfv-wide-qk.json"
    # Increment over the supervised K floor: 320 MiB for the 256-channel
    # Q packing stage (including SEAL slack), 64 MiB for Q and score
    # staging, then the same 25% margin. K and Q BFV stages are sequential.
    floor = wide.supervised_generated_quote()["launch_available_bytes"] + 480 * trained.MIB
    reserve = trained.resource_quote()["host_reserve_bytes"]
    trained._controlled_report(
        output, trained._priced_policy(floor - reserve, reserve),
        lambda resources: _check_wide_qk_join(case, native=True, bfv_fixture=True, resources=resources),
    )
    report = json.loads(output.read_text())
    assert ("signed_scores" in report) == (case == "exact")
    record_property("generated_bfv_wide_qk", json.dumps(report, allow_nan=False))


def _check_wide_qk_join(case, *, native, bfv_fixture=False, resources=None):
    from dataclasses import replace
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, reconstruct
    from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
    from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState

    if native:
        from pllm._native import generated_centered_lift_issue

    actual_bfv = native and bfv_fixture
    if actual_bfv:
        from multiprocessing import Pipe
        from test_qwen_bumblebee_query_rope import WIDE_FRAME_BYTES, _decode_client, _decode_provider

    keys, (q, q_bias), x, wb = _wide_qk_fixture(
        bfv=bfv_fixture, session=os.urandom(32) if actual_bfv else b"s" * 32,
    )
    bindings = tuple(binding for binding, _ in keys)
    join = handoff.WideQueryPlan(bindings, q, generation=5)
    q.validate_weights(wb[1][0])
    for binding in bindings:
        binding.validate_weights(wb[0][0])
    op = join.operation()
    shape = (1, 14, 1, 5, trained.DIM)
    session = q.session.hex()
    rng = np.random.default_rng(76)
    residues, lift_words = {}, {}
    endpoint_order = []
    traffic = {}
    lift_bytes = 0

    def prepare(operation, row, weights):
        endpoint_order.extend((operation, lane) for lane in range(len(weights.values)))
        if actual_bfv:
            return
        words, = q.codebook.encode(row[None])
        dots = weights.values.astype(np.int64) @ words
        odd_mask = rng.integers(trained.MODULUS, size=dots.size)
        residues[operation] = tuple(r.astype(trained.linear.SHARE_DTYPE)
                                    for r in ((dots - odd_mask) % trained.MODULUS, odd_mask))
        if not native:
            mask = rng.bit_generator.random_raw(dots.shape)
            lift_words[operation] = (dots.view("<u8") - mask, mask)

    for i, (k, _) in enumerate(keys):
        prepare(k.limbs()[0].operation(), x[i], wb[0][0])
    prepare(op, x[-1], wb[1][0])

    class TestEndpoint:
        def __init__(self, role, operation, lane, inner):
            self.role, self.operation, self.lane, self.inner = role, operation, lane, inner
            self.round = 0

        def start(self, role, residue, modulus, factor, shift, plan, session, operation, lane):
            nonlocal lift_bytes
            assert (role, modulus, factor, shift, plan, session, operation, lane) == (
                self.role, trained.MODULUS, 2, 1, q.plan, q.session, self.operation, self.lane)
            if not actual_bfv:
                assert residue == residues[operation][role][lane]
            args = role, residue, modulus, factor, shift, plan, session, operation, lane
            if not native:
                return b"input"
            payload = self.inner.start(*args)
            lift_bytes += len(payload)
            return payload

        def advance(self, payload):
            nonlocal lift_bytes
            self.round += 1
            if case == "final-q-lane" and self.role == 0 and self.round == 2 and (
                    self.operation, self.lane) == endpoint_order[-1]:
                payload = payload[:-1]
            if native:
                outbound, word = self.inner.advance(payload)
                lift_bytes += len(outbound) if outbound is not None else 0
                return outbound, word
            if self.round == 1:
                assert payload == b"input"
                return b"labels", None
            if payload != b"labels":
                raise ValueError("centered lift: truncated fixture frame")
            return None, int(lift_words[self.operation][self.role][self.lane])

        def cancel(self):
            if native:
                self.inner.cancel()
            retired.add((self.operation, self.lane, self.role))

    issued, pending, retired = [], {}, set()

    def take(role, modulus, factor, shift, context):
        if resources is not None:
            resources.check()
        operation, lane = context["operation"], context["first_tensor_index"]
        address = operation, lane
        if not pending:
            assert address == endpoint_order[len(issued)]
            issued.append(address)
            inners = (generated_centered_lift_issue(modulus, factor, shift, q.plan, q.session, *address)
                      if native else (None, None))
            pending.update((r, TestEndpoint(r, *address, endpoint)) for r, endpoint in enumerate(inners))
        else:
            assert address == issued[-1]
        return pending.pop(role)

    async def run():
        fingerprints = tuple(sha256(bytes([r])).hexdigest() for r in (0, 1))
        commitment = SharedSessionCommitment(
            session, "generated-wide-qk", q.plan.hex(), q.request.hex(),
            sha256(b"".join(k.operation() for k in bindings) + op).hexdigest(),
            fingerprints, 2 * len(endpoint_order) + len(keys) + 2,
        )
        a, b = asyncio.Queue(maxsize=2), asyncio.Queue(maxsize=2)
        sockets = (_LiftLoopback(a, b), _LiftLoopback(b, a))
        dealer = ReferenceDealer(session)
        score_op = join.score_operation()
        triples = dealer.multiplication_triples(shape, score_op)
        computes, owners = [], []
        for role, socket in enumerate(sockets):
            inventory = LocalPreprocessingInventory(session, role, capacity=1)
            inventory.add_triple(score_op, triples[role])
            compute = SharedComputeParty(
                PartyRuntime(session, role, burn_ledger=PreprocessingBurnLedger(capacity=1)),
                SharedPeerConnection(SharedSessionState(commitment, party=role), socket,
                                     max_payload_bytes=1 << 20, timeout_seconds=5,
                                     authenticated_peer_fingerprint=fingerprints[1 - role]),
                inventory, max_opening_elements=int(np.prod(shape)),
            )
            computes.append(compute)
            owners.append(handoff.NativeKeyCache(compute, bindings, query=join))
        del triples

        result = None
        try:
            loop = asyncio.get_running_loop()
            values = [dealer.split(np.full(trained.KEY_SHAPE, i + 1, dtype=np.int64),
                                   f"value.{i}", scale=binding.target_scale.denominator)
                      for i, (binding, _) in enumerate(keys)]

            async def append(i, role, raw, limb):
                binding, bias = keys[i]
                await owners[role].append(
                    binding, handoff.key_frame(limb, role, raw.reshape(trained.KEY_SHAPE)),
                    values[i][role], take, limb=limb, client_bias=bias if role == 0 else None,
                )

            def key_sink(role):
                def consume(phase, position, raw, limb):
                    i = trained.SCHEDULE.index((phase, position))
                    asyncio.run_coroutine_threadsafe(append(i, role, raw, limb), loop).result()
                return consume

            if actual_bfv:
                w, bias = wb[0]
                prepared = tuple((binding, local_bias, binding.codebook.encode(row[None]))
                                 for (binding, local_bias), row in zip(keys, x, strict=True))
                prepared = tuple((b, c, (wide._freeze_array(d[0]),)) for b, c, d in prepared)
                k_stats = await asyncio.to_thread(
                    trained._run_projection, x, None, bias, trained.SCHEDULE, resources=resources,
                    owned=True, generated_sinks=lambda *_: (key_sink(0), key_sink(1)),
                    generated_wide=(w, prepared),
                )
                traffic["k_reply_noise_bits"] = tuple(row["masked_reply_noise_bits"] for row in k_stats["rows"])
                traffic["k_frames_bytes"] = (k_stats["local_setup_bytes"] + trained.WEIGHT_BYTES + 3 * 4
                                              + sum(row["query_bytes"] + row["reply_bytes"] + 8
                                                    for row in k_stats["rows"]))
            else:
                for i, (binding, _) in enumerate(keys):
                    limb, = binding.limbs()
                    await asyncio.gather(*(append(i, r, residues[limb.operation()][r], limb) for r in (0, 1)))

            resident = tuple(owner.tensors() for owner in owners)
            copies = tuple(tuple(t.values.copy() for t in pair) for pair in resident)
            frame_plan = join
            if case == "wrong-scale":
                weights, b = wb[1]
                different_q, _ = wide.admit_query(
                    q.plan, q.session, q.request, replace(weights, scales=weights.scales / 2), b / 2,
                    public_codebook=q.codebook,
                )
                frame_plan = handoff.WideQueryPlan(bindings, different_q, 5)
                assert different_q.target_scale != q.target_scale
                assert frame_plan.operation() != op
            async def consume_query(role, raw):
                return await owners[role].consume_query(
                    join, role, frame_plan.frame(role, raw), take, client_bias=q_bias if role == 0 else None,
                )

            def q_sink(role):
                def consume(raw, noise=None):
                    if noise is not None:
                        traffic["q_reply_noise_bits"] = noise
                    return asyncio.run_coroutine_threadsafe(consume_query(role, raw), loop).result()
                return consume

            if actual_bfv:
                resources.check()
                client, provider = Pipe()
                digits, = q.codebook.encode(x[-1:])
                with client, provider:
                    results = await asyncio.gather(
                        asyncio.to_thread(_decode_client, client, None, digits, None, None, None,
                                          consume=q_sink(0), operation=op),
                        asyncio.to_thread(_decode_provider, provider, None, wb[1][0].values, None, None,
                                          consume=q_sink(1), operation=op),
                        return_exceptions=True,
                    )
                if case == "exact":
                    for item in results:
                        if isinstance(item, BaseException):
                            raise item
                assert len(traffic["k_reply_noise_bits"]) == 5 and len(traffic["q_reply_noise_bits"]) == 4
                assert min(traffic["k_reply_noise_bits"] + traffic["q_reply_noise_bits"]) > 0
                traffic["q_frames_bytes"] = (WIDE_FRAME_BYTES + trained.coefficient.PARAMS_BYTES
                                              + trained.coefficient.GALOIS_BYTES + 1 + 8 * 4)
                resources.check()
            else:
                results = await asyncio.gather(*(consume_query(r, residues[op][r][None]) for r in (0, 1)),
                                               return_exceptions=case != "exact")
            if case == "exact":
                result = results
                assert all(c.runtime.stats.multiplication_rounds == 1 for c in computes)
            else:
                assert all(isinstance(exc, Exception) for exc in results)
                match = "wide Q frame binding differs" if case == "wrong-scale" else "centered lift:"
                assert match in str(results[0])
                assert all(c.runtime.stats.multiplication_rounds == 0 for c in computes)
                assert all(c.preprocessing.remaining == 0 for c in computes)
                for r, owner in enumerate(owners):
                    with pytest.raises(ValueError, match="owner unavailable"):
                        owner.tensors()
                    assert owner._next == len(keys)
                    for current, prior, saved in zip(owner._cache.tensors(), resident[r], copies[r], strict=True):
                        assert current is prior
                        np.testing.assert_array_equal(current.values, saved)
            assert len(issued) == len(endpoint_order) - (trained.WIDTH if case == "wrong-scale" else 0)
            assert not pending and len(retired) == 2 * len(issued)
            traffic.update(lift_pairs=len(issued), inner_lift_sent_bytes=lift_bytes,
                           multiplication_rounds=computes[0].runtime.stats.multiplication_rounds)
        finally:
            for endpoint in pending.values():
                endpoint.cancel()
            await asyncio.gather(*(owner.retire() for owner in owners))
        assert all(socket.closed for socket in sockets)
        assert all(c.preprocessing.remaining == 0 for c in computes)
        if resources is not None:
            resources.begin_terminal()
            resources.observe()
        if result is not None:
            k_codes = [wide._scalar_oracle(x[i], *wb[0], q.codebook, k.position, k.target_scale)
                       for i, k in enumerate(bindings)]
            q_codes = wide._scalar_oracle(x[-1], *wb[1], q.codebook, q.position, q.target_scale)
            expected = [[sum(q_codes[h * trained.DIM + i] * row[h // 7 * trained.DIM + i]
                             for i in range(trained.DIM)) for row in k_codes] for h in range(14)]
            assert all(abs(s) <= bound for head, bounds in zip(expected, join.score_bounds, strict=True)
                       for s, bound in zip(head, bounds, strict=True))
            assert all(t.scale == q.target_scale.denominator * bindings[0].target_scale.denominator for t in result)
            scores = reconstruct(*result).view("<i8")[0, :, 0, :]
            np.testing.assert_array_equal(scores, expected)
            if bfv_fixture:
                traffic.update(_check_wide_qk_fp64(x, wb, scores, q.target_scale * bindings[0].target_scale))
        if resources is not None:
            resources.observe()
        return traffic

    return asyncio.run(run())


def _check_wide_qk_fp64(x, wb, scores, unit):
    return _check_fp64_scores(x, tuple((w.values.astype(np.float64) * w.scales[:, None], b)
                                      for w, b in wb), scores, unit)


def _check_fp64_scores(x, wb, scores, unit):
    def rotate(row, weights_bias, position):
        w, b = weights_bias
        projected = (w.astype(np.float64) @ row.astype(np.float64) + b).reshape(-1, trained.DIM)
        lanes = np.arange(trained.DIM // 2)
        angle = position / trained.linear.QWEN_THETA ** (2 * lanes / trained.DIM)
        a, c = np.split(projected, 2, axis=1)
        return np.concatenate((a * np.cos(angle) - c * np.sin(angle),
                               c * np.cos(angle) + a * np.sin(angle)), axis=1)

    query = rotate(x[-1], wb[1], trained.SCHEDULE[-1][1])
    reference = np.stack([np.einsum("hd,hd->h", query, rotate(row, wb[0], position).repeat(7, axis=0))
                          for row, (_, position) in zip(x, trained.SCHEDULE, strict=True)], axis=1)
    errors = scores.astype(np.float64) * float(unit) - reference
    rms = np.sqrt(np.mean(reference ** 2))
    nrmse, max_error = np.sqrt(np.mean(errors ** 2)) / rms, np.max(np.abs(errors)) / rms
    assert nrmse <= .01 and max_error <= .05
    return {"signed_scores": reference.size, "score_nrmse": float(nrmse), "score_max_error_over_rms": float(max_error)}


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_WIDE_ROPE") != "1", reason="opt-in raw BFV to wide RoPE")
@pytest.mark.parametrize("late_fault", [False, True], ids=["terminal-parity", "last-lane-rollback"])
def test_live_generated_raw_dot_wide_rope(monkeypatch, late_fault):
    _check_generated_bfv_join(None, monkeypatch, late_fault, projected_query=False, wide_rope=True)


@pytest.mark.parametrize("late_fault", [False, True], ids=["terminal-parity", "last-lane-rollback"])
def test_generated_wide_rope_cache_lifecycle(monkeypatch, late_fault):
    _check_generated_bfv_join(None, monkeypatch, late_fault, projected_query=False, wide_rope=True, stub=True)


CODEBOOK_CASES = [
    pytest.param("int8", False, id="fixed-int8"),
    pytest.param("radix255", False, id="radix255"),
    pytest.param("radix255", True, id="radix255-final-high-lane"),
    pytest.param("radix255", "swapped", id="radix255-swapped-high"),
]


def test_generated_codebook_boundaries_and_wire():
    from examples.benchmarks.qwen_bumblebee_clear_diagnostic import DOMAIN_SLACK

    wide, x, _, bias, weights = _wide_fixture()
    gamma = np.ones(trained.WIDTH, dtype=np.float32)
    for profile, maximum, scale in (("int8", 127, Fraction(1, 4)), ("radix255", 32512, Fraction(1, 1024))):
        book = wide.codebook(profile, gamma)
        assert book.scale == scale
        x.fill(0)
        x[0, :8] = float(scale) * np.array([-256, -128, -127, -.5, .5, 1.5, 127, 256])
        if profile == "int8":
            x[0, [0, 1, 2, 6, 7]] = 0
        parts = book.encode(x)
        codes = sum(part.astype(np.int32) * weight for part, weight in zip(parts, (1, 255)))
        np.testing.assert_array_equal(codes, np.rint(x[0] / float(scale)))
        assert all(p.dtype == np.int8 and np.all(p >= -127) for p in parts)
        # A single-coordinate admission can hit either endpoint.
        edge_gamma = np.full_like(gamma, (maximum - .125) * float(scale) / (np.sqrt(trained.WIDTH) * DOMAIN_SLACK))
        edge = wide.codebook(profile, edge_gamma)
        assert edge.scale == scale
        for sign in (-1, 1):
            x.fill(0)
            x[0, 0] = sign * (maximum - .25) * float(scale)
            digits = edge.encode(x)
            assert sum(int(d[0]) * w for d, w in zip(digits, (1, 255))) == sign * maximum
            assert all(d[0] == sign * 127 for d in digits)
        x[0, 0] *= 2
        with pytest.raises(ValueError, match="domain"):
            edge.encode(x)

    zero = wide.codebook("radix255", np.zeros_like(gamma))
    assert zero.scale == Fraction(1, 1 << 24)
    with pytest.raises(ValueError, match="domain"):
        zero.encode(x)
    assert all(not d.any() for d in zero.encode(np.zeros_like(x)))
    binding, _ = wide.admit(b"p" * 32, b"s" * 32, b"r" * 32, weights, bias, public_codebook=book)
    low, high = binding.limbs()
    assert low.operation() != high.operation()
    phase, position = binding.phase, binding.position
    for kind in ("coefficient_query", "masked_coefficient_reply"):
        frame = trained.encode_frame(trained._header(kind, phase, position, low), b"\x01")
        assert len(frame) - len(trained.encode_frame(trained._header(kind, phase, position), b"\x01")) == 39
        assert trained._payload(frame, kind, phase, position, 1, low) == b"\x01"
        with pytest.raises(ValueError, match="disagrees"):
            trained._payload(frame, kind, phase, position, 1, high)


@pytest.mark.parametrize("profile,late_fault", CODEBOOK_CASES)
def test_generated_public_codebook_rope(monkeypatch, profile, late_fault):
    _check_generated_bfv_join(None, monkeypatch, late_fault, projected_query=False,
                              wide_rope=True, stub=True, profile=profile)


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PUBLIC_CODEBOOK") != "1", reason="opt-in public codebook BFV")
@pytest.mark.parametrize("profile,late_fault", CODEBOOK_CASES)
def test_live_generated_public_codebook_rope(monkeypatch, profile, late_fault):
    _check_generated_bfv_join(None, monkeypatch, late_fault, projected_query=False,
                              wide_rope=True, profile=profile)


@pytest.mark.parametrize("late_fault", [False, True], ids=["exact", "final-lane-rollback"])
def test_generated_supervised_wide_rows(tmp_path, admitted_darwin, monkeypatch, late_fault):
    _check_supervised_wide_rows(tmp_path, monkeypatch, late_fault, stub=True)


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_SUPERVISED_WIDE") != "1", reason="opt-in supervised wide BFV")
@pytest.mark.parametrize("late_fault", [False, True], ids=["exact", "final-lane-rollback"])
def test_live_generated_supervised_wide_rows(tmp_path, monkeypatch, late_fault, record_property):
    report = _check_supervised_wide_rows(tmp_path, monkeypatch, late_fault, stub=False)
    if report is not None:
        record_property("supervised_wide", json.dumps(report, allow_nan=False))


def _check_supervised_wide_rows(tmp_path, monkeypatch, late_fault, *, stub):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    output = tmp_path / "supervised-wide.json"
    policy = wide.supervised_generated_policy()
    terminal = wide.terminal
    opened = []

    def terminal_after_retirement(binding, client, provider):
        assert not late_fault and not output.exists()
        opened.append((binding.phase, binding.position))
        return terminal(binding, client, provider)

    monkeypatch.setattr(wide, "terminal", terminal_after_retirement)

    def run(resources):
        return _check_generated_bfv_join(
            None, monkeypatch, late_fault, projected_query=False, wide_rope=True,
            stub=stub, profile="int8", resources=resources,
        )

    if late_fault:
        with pytest.raises(ValueError, match="centered lift:"):
            trained._controlled_report(output, policy, run)
        assert not opened and not list(tmp_path.iterdir())
        return None

    trained._controlled_report(output, policy, run)
    assert opened == list(trained.SCHEDULE)
    report = json.loads(output.read_bytes())
    assert report["complete"] and report["exact_terminal_codes_checked"] == 640
    assert report["spent_lift_pairs"] == 640 and report["source_kind"] == "generated"
    assert not report["resource_policy"]["cleanup_errors"]
    assert list(tmp_path.iterdir()) == [output]
    return report


def _run_pinned_wide_packet(output, monkeypatch, *, stub):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide

    open_row = wide.terminal
    decrypt = trained.coefficient._decrypt_coefficients
    send = trained._send

    def arm(resources, fault, snapshot):
        opened, noises, frames = [], [], []
        started = perf_counter()

        def terminal(binding, *shares):
            assert not fault and not output.exists()
            assert not resources.members and not resources.roots
            opened.append((binding.phase, binding.position))
            return open_row(binding, *shares)

        def observe_decrypt(*args, **kwargs):
            result = decrypt(*args, **kwargs)
            noises.append(result[1])
            return result

        def observe_send(connection, payload, resources=None):
            send(connection, payload, resources)
            frames.append(len(payload) + 4)

        with monkeypatch.context() as scoped:
            scoped.setattr(wide, "terminal", terminal)
            scoped.setattr(trained.coefficient, "_decrypt_coefficients", observe_decrypt)
            scoped.setattr(trained, "_send", observe_send)
            result = _check_generated_bfv_join(
                None, scoped, fault, projected_query=False, wide_rope=True,
                stub=stub, profile="int8", resources=resources, snapshot=snapshot,
            )
        assert opened == ([] if fault else list(trained.SCHEDULE))
        assert not output.exists()
        if not stub:
            assert len(noises) == len(trained.SCHEDULE) and min(noises) > 0
            assert sum(frames) == 6_290_569
        resources.observe()
        return {**result, "bfv_bytes": sum(frames), "reply_noise_bits": noises,
                "wall_seconds": perf_counter() - started,
                "resource_policy_through_arm": resources.diagnostics()}

    wide.publish_pinned_packet(output, arm)


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PINNED_WIDE") != "1", reason="opt-in pinned trained K/RoPE")
def test_live_pinned_trained_wide_packet(monkeypatch):
    path = Path(os.environ["PLLM_BUMBLEBEE_PINNED_WIDE_REPORT"])
    assert path.is_absolute()
    _run_pinned_wide_packet(path, monkeypatch, stub=False)
    report = json.loads(path.read_bytes())
    assert report["complete"] and report["source_kind"] == "checkpoint"
    assert report["exact_terminal_codes_checked"] == report["fault"]["spent_lift_pairs"] == 640
    assert report["fault"]["terminal_rows"] == 0 and report["fault"]["prior_kv_rows_preserved"] == 4


@pytest.mark.parametrize("mutation", [None, "config", "tensor", "oracle", "publication"])
def test_pinned_trained_wide_packet_sparse(tmp_path, pinned_sparse_source, admitted_darwin, monkeypatch, mutation):
    from examples.benchmarks import qwen_bumblebee_wide_rope as wide
    from pllm.runtime import host_swap

    shard, size = pinned_sparse_source()
    with shard.open("r+b") as file:
        file.seek(8)
        header = json.loads(file.read(size))
        for name, row in [(trained.STAGED_EMBEDDING, token) for token in trained.TOKENS] + [
                (trained.STAGED_NORM, 0)]:
            file.seek(8 + size + header[name]["data_offsets"][0] + row * trained.WIDTH * 2)
            file.write(np.where((np.arange(trained.WIDTH) + row) % 3 == 0, -1, 1)
                       .astype(FLOAT_DTYPES["BF16"]).tobytes())
    config = shard.parent / "config.json"
    monkeypatch.setattr(trained, "PUBLISHER_CONFIG_SHA256", sha256(config.read_bytes()).hexdigest())
    monkeypatch.setattr(wide, "ATTESTED_SOURCE_SHA256", _independent_k_source_pin(shard))
    admitted = []
    prepare = wide.prepare_pinned_rows

    def observe_preflight(*arrays, **bindings):
        for array in arrays:
            assert not array.flags.writeable
            with pytest.raises(ValueError):
                array.setflags(write=True)
        admitted.append(bindings)
        return prepare(*arrays, **bindings)

    monkeypatch.setattr(wide, "prepare_pinned_rows", observe_preflight)
    if mutation is None:
        import psutil

        snapshot = host_swap.host_snapshot()
        terminal = wide.terminal
        success_started = False
        fault_headroom, success_headroom = 32 << 30, 6 << 30
        fault_rss, success_rss = 128 << 20, 320 << 20

        def open_success_row(*args):
            nonlocal success_started
            success_started = True
            return terminal(*args)

        def sample_host():
            available = success_headroom if success_started else fault_headroom
            inactive = available // snapshot["page_bytes"] - snapshot["free_count_including_speculative"]
            return {**snapshot, "available_estimate_bytes": available, "inactive_count": inactive}

        monkeypatch.setattr(wide, "terminal", open_success_row)
        monkeypatch.setattr(host_swap, "host_snapshot", sample_host)
        monkeypatch.setattr(psutil.Process, "memory_info",
                            lambda _proc: SimpleNamespace(rss=success_rss if success_started else fault_rss))
    if mutation == "config":
        config.write_bytes(config.read_bytes() + b"\n")
    if mutation == "tensor":
        with shard.open("r+b") as file:
            file.seek(8 + size + header[trained.STAGED_EMBEDDING]["data_offsets"][0]
                      + trained.TOKENS[0] * trained.WIDTH * 2)
            file.write(b"\x00\x00")
    if mutation == "oracle":
        oracle = wide._scalar_oracle

        def corrupt_oracle(*args):
            codes = oracle(*args)
            codes[-1] += args[4] == trained.SCHEDULE[-1][1]
            return codes

        monkeypatch.setattr(wide, "_scalar_oracle", corrupt_oracle)
    if mutation == "publication":
        snapshot = host_swap.host_snapshot()
        observe = trained.ExecutionResourceScope._final_observation
        final = False

        def veto_after_sealing(scope):
            nonlocal final
            final |= scope.publication.file_state == "PUBLISHED"
            return observe(scope)

        monkeypatch.setattr(host_swap, "host_snapshot", lambda: {
            **snapshot, "swap_used_bytes": snapshot["swap_used_bytes"] + int(final),
        })
        monkeypatch.setattr(trained.ExecutionResourceScope, "_final_observation", veto_after_sealing)
    output = tmp_path / "trained-wide.json"
    if mutation is not None:
        match = {"config": "publisher SHA-256", "tensor": "independently supplied pin",
                 "oracle": "signed integer oracle disagreement", "publication": "swap growth"}[mutation]
        with pytest.raises((ValueError, RuntimeError, ResourcePolicyViolation), match=match):
            _run_pinned_wide_packet(output, monkeypatch, stub=True)
        assert not output.exists() and not list(tmp_path.glob(".trained-wide.json-*"))
        assert len(admitted) == (0 if mutation in ("config", "tensor") else 2)
        return
    _run_pinned_wide_packet(output, monkeypatch, stub=True)
    report = json.loads(output.read_bytes())
    assert report["source_sha256"] == wide.ATTESTED_SOURCE_SHA256
    assert report["exact_terminal_codes_checked"] == report["fault"]["spent_lift_pairs"] == 640
    assert report["fault"]["terminal_rows"] == 0 and report["fault"]["prior_kv_rows_preserved"] == 4
    fault, success = admitted
    assert fault["request"] != success["request"] and fault["session"] != success["session"]
    assert {arm["profile"] for arm in admitted} == {"int8"}
    early = report["fault"]["resource_policy_through_arm"]
    assert early["sampled_peak_aggregate_rss_bytes"] == fault_rss
    assert early["minimum_available_bytes"] == fault_headroom
    for key in ("resource_policy_through_arm", "resource_policy"):
        assert report[key]["sampled_peak_aggregate_rss_bytes"] == success_rss
        assert report[key]["minimum_available_bytes"] == success_headroom


def _check_generated_bfv_join(pinned_sparse_source, monkeypatch, late_fault, *, projected_query,
                               wide_rope=False, stub=False, profile=None, resources=None, snapshot=None):
    supervised = resources is not None
    if not stub:
        pytest.importorskip("tenseal")
        from pllm._native import generated_centered_lift_issue
    from pllm.runtime.shared_mpc import PartyRuntime, PreprocessingBurnLedger, ReferenceDealer, reconstruct
    from pllm.runtime.shared_party import LocalPreprocessingInventory, SharedComputeParty
    from pllm.runtime.shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState

    if projected_query:
        from multiprocessing import Pipe
        from test_qwen_bumblebee_query_rope import _decode_client, _decode_provider, _generated_query, _plan, _scalar_decode

    if not wide_rope:
        pinned_sparse_source()

    def refuse(*_args, **_kwargs):
        pytest.fail("generated composition entered the slice, subprocess, or BFV terminal route")

    monkeypatch.setattr(trained, "_checkpoint", refuse)
    monkeypatch.setattr(trained, "SafeTensorStore", refuse)
    monkeypatch.setattr(trained, "_open_terminal", refuse)
    # Block the benchmark's child path without patching subprocess globally:
    # telemetry must remain live in the native opt-in.
    from types import SimpleNamespace
    monkeypatch.setattr(trained, "subprocess", SimpleNamespace(Popen=refuse, DEVNULL=None))
    if wide_rope:
        monkeypatch.setattr(trained, "_bounded_checkpoint", refuse)
        if snapshot is None:
            wide, normalized, weights, bias, wide_weights = _wide_fixture()
        else:
            from examples.benchmarks import qwen_bumblebee_wide_rope as wide
            normalized, weights, bias, wide_weights, prepared = snapshot
    else:
        normalized, weights, bias, staging = trained._bounded_checkpoint()
        assert staging["tensor_read_bytes"] == 240384
    shape = (1, 14, 1, 5, trained.DIM)
    q = (np.arange(14 * trained.DIM, dtype=np.int64) % 7 - 3).reshape(1, 14, 1, trained.DIM)
    request, model, session = (sha256(label).digest() for label in (b"bfv lift request", b"bfv lift model", os.urandom(32)))
    target, shift = Fraction(1, 4096), 20
    q_bounds = (((3, target),) * trained.DIM,) * 14
    operation = "generated.bfv.raw_qk"
    schedule = trained.SCHEDULE[-1:] if wide_rope and not supervised else trained.SCHEDULE
    if supervised and snapshot is None:
        normalized = np.roll(np.tile(normalized, (len(schedule), 1)), 3, axis=1)
        for i in range(len(schedule)):
            normalized[i] = np.roll(normalized[i], i) * (i + 1) / 8
        gamma = np.full(trained.WIDTH, 1 / 32, dtype=np.float32)
        # Dyadic inputs inside the generated RMSNorm domain, with a small
        # nonzero input quantization error in every row.
        normalized = np.rint(normalized * 2) / 64
        normalized[:, 0] += np.float32(1 / 65536)
        wide_weights, prepared = wide.prepare_pinned_rows(
            normalized, weights, bias, gamma, source_sha256=sha256(b"generated-schedule").hexdigest(),
            session=session, request=request, profile=profile,
        )
    if supervised:
        raw_plan = prepared[0][0]
        model = raw_plan.plan
        request, session = raw_plan.request, raw_plan.session
        target = raw_plan.target_scale
        limbs = tuple(binding.limbs()[0] for binding, _, _ in prepared)
    elif wide_rope:
        public = None
        if profile is not None:
            public = wide.codebook(profile, np.ones(trained.WIDTH, dtype=np.float32))
            normalized = np.zeros_like(normalized)
            normalized[0, :8] = [1, -.75, .5, -.25, 1.25, -1.5, 1.75, .25 + 1 / 512]
        raw_plan, encoded_bias = wide.admit(model, session, request, wide_weights, bias, public_codebook=public)
        limbs = raw_plan.limbs()
        target = raw_plan.target_scale
    if projected_query:
        q_inputs, q_weights, q_scales, q_activation, q_bias = _generated_query()
        rotation, q_bits, q_bias_codes, q_limits, q_units = _plan(q_weights, q_scales, q_activation[-1:], q_bias, (4,))

    if stub:
        # Precomputed synthetic shares exercise the Python lifecycle, not a native protocol.
        rng = np.random.default_rng(75)
        residues, outputs = {}, {}
        if supervised:
            activations = tuple(digits[0] for _, _, digits in prepared)
        else:
            activations = (public.encode(normalized) if public is not None else
                           ((normalized[0] * 64).astype(np.int64),))
        for limb, words in zip(limbs, activations, strict=True):
            op = limb.operation()
            dots = wide_weights.values.astype(np.int64) @ words
            odd_mask = rng.integers(trained.MODULUS, size=trained.CHANNELS)
            residues[op] = tuple(np.array(r, dtype=trained.linear.SHARE_DTYPE).reshape(trained.KEY_SHAPE)
                                 for r in ((dots - odd_mask) % trained.MODULUS, odd_mask))
            wide_mask = rng.bit_generator.random_raw(dots.shape)
            outputs[op] = (dots.view("<u8") - wide_mask, wide_mask)

        class StubEndpoint:
            def __init__(self, role, address):
                self.role, (self.operation, self.lane), self.phase = role, address, 0

            def start(self, role, residue, modulus, factor, shift, plan, session, operation, lane):
                assert (role, modulus, factor, shift, plan, session, operation, lane) == (
                    self.role, trained.MODULUS, 2, 1, raw_plan.plan, raw_plan.session,
                    self.operation, self.lane)
                assert residue == residues[operation][role].flat[lane]
                return b"input"

            def advance(self, frame):
                self.phase += 1
                if self.phase == 1:
                    assert frame == b"input"
                    return b"labels", None
                if frame != b"labels":
                    raise ValueError("centered lift: truncated fixture frame")
                return None, int(outputs[self.operation][self.role][self.lane])

            def cancel(self):
                pass

    async def run():
        loop = asyncio.get_running_loop()
        owners, sockets, inventories = [], [], []
        pending, issued, active, failures = {}, set(), set(), {}
        previous = [None, None]
        wide_rows = [None, None]
        thread_ids = [None, None]
        admissions = []
        corruptions = []
        completed = None
        lift_sizes = []
        staged_rows = ([], [])
        refusal = None

        class Endpoint:
            def __init__(self, inner, role, address):
                self.inner, self.role, self.address = inner, role, address
                self.steps = 0

            def start(self, *args):
                frame = self.inner.start(*args)
                lift_sizes.append(len(frame))
                return frame

            def advance(self, frame):
                self.steps += 1
                if (late_fault is True and self.role == 0 and self.steps == 2
                        and self.address == last_address):
                    corruptions.append(self.address)
                    frame = frame[:-1]
                outbound, word = self.inner.advance(frame)
                if outbound is not None:
                    lift_sizes.append(len(outbound))
                return outbound, word

            def cancel(self):
                self.inner.cancel()
                active.remove((self.address, self.role))

        def take_endpoint(role, modulus, factor, bits, context):
            if supervised:
                resources.check()
                row, lane = divmod(len(issued) - bool(pending), trained.CHANNELS)
                if (row >= len(limbs) or context["operation"] != limbs[row].operation()
                        or context["first_tensor_index"] != lane
                        or context["plan"] != model or context["session"] != session):
                    raise ValueError("generated lift provisioning order differs")
            address = (context["operation"], context["first_tensor_index"])
            if address not in pending:
                assert not pending and address not in issued
                issued.add(address)
                pair = (tuple(StubEndpoint(role, address) for role in (0, 1)) if stub else
                        generated_centered_lift_issue(
                            modulus, factor, bits, context["plan"], context["session"], *address))
                pending[address] = dict(enumerate(pair))
            endpoint = pending[address].pop(role)
            if not pending[address]:
                del pending[address]
            active.add((address, role))
            if supervised:
                assert len(active) <= 3
            return Endpoint(endpoint, role, address)

        async def consume(role, phase, position, frame, limb=None):
            row = next(index for index, entry in enumerate(schedule) if entry == (phase, position))
            owner = owners[role]
            value = v_rows[row][role]
            try:
                if wide_rope:
                    client_bias = None
                    if role == 0:
                        client_bias = prepared[row][1] if supervised else encoded_bias
                    wide_rows[role] = await owner.append(
                        bindings[row], frame, value, take_endpoint, limb=limb,
                        client_bias=client_bias,
                    )
                    if wide_rows[role] is None:
                        assert all(old is current for old, current in
                                   zip(previous[role], owner.tensors(), strict=True))
                        return
                    if supervised:
                        staged_rows[role].append(wide_rows[role])
                        wide_rows[role] = None
                else:
                    await owner.append(bindings[row], frame, value, take_endpoint)
            except Exception as exc:
                failures[role] = exc
                raise
            retained = owner.tensors()
            length = len(trained.SCHEDULE) if wide_rope and not supervised else row + 1
            assert all(tensor.party == role and tensor.shape[2] == length for tensor in retained)
            np.testing.assert_array_equal(retained[1].values[:, :, -1:, :], value.values)
            if previous[role]:
                for current, prior in zip(retained, previous[role], strict=True):
                    np.testing.assert_array_equal(current.values[:, :, :-1, :], prior.values)
            previous[role] = retained

        def sink(role):
            def accept(phase, position, residues, limb=None):
                same_role_thread = thread_ids[role]
                thread_ids[role] = get_ident()
                assert same_role_thread in (None, thread_ids[role])
                assert thread_ids[role] != thread_ids[1 - role]
                binding = bindings[schedule.index((phase, position))]
                framed_limb = limbs[0] if late_fault == "swapped" and limb == limbs[-1] else limb
                frame = handoff.key_frame(binding if framed_limb is None else framed_limb, role, residues)
                asyncio.run_coroutine_threadsafe(consume(role, phase, position, frame, limb), loop).result()
            return accept

        async def configure(activation, quantized_weights, plans):
            nonlocal bindings, v_rows, q_shares, query, score_operation, last_address
            if supervised:
                bindings = tuple(binding for binding, _, _ in prepared)
            elif wide_rope:
                bindings = (raw_plan,)
            else:
                bindings = handoff.bind_bfv_rows(
                    model, session, request, activation, quantized_weights, plans, target_scale=target, shift=shift,
                )
            operations = b"".join(binding.operation() for binding in bindings)
            exchanges = len(schedule) * (2 * trained.CHANNELS + 1) + 1
            if wide_rope and not supervised:
                exchanges += (len(limbs) - 1) * 2 * trained.CHANNELS
            if projected_query:
                lanes = tuple(zip(map(int, q_limits[0]), q_units[0], strict=True))
                query = handoff.QueryPlan(bindings, lanes, generation=5)
                operations += query.operation()
                exchanges += 2 * len(lanes) + 1
                score_operation = query.score_operation()
                last_address = query.operation(), len(lanes) - 1
            else:
                if not wide_rope:
                    for binding in bindings:
                        binding.quote_query_heads(q_bounds, accumulator_bits=64)
                last_address = (limbs[-1] if wide_rope else bindings[-1]).operation(), trained.CHANNELS - 1
            admissions.append((activation, quantized_weights, plans))
            fingerprints = tuple(sha256(bytes([role])).hexdigest() for role in (0, 1))
            commitment = SharedSessionCommitment(
                session.hex(), "generated-bfv-lift", model.hex(), request.hex(),
                sha256(operations).hexdigest(), fingerprints, exchanges,
            )
            dealer = ReferenceDealer(session.hex())
            v_rows = [dealer.split(np.full(trained.KEY_SHAPE, row + 1, dtype=np.int64),
                                   f"value.{row}", scale=target.denominator) for row in range(5)]
            if not projected_query and not wide_rope:
                q_shares = dealer.split(q, "query", scale=target.denominator)
            triples = None if wide_rope else dealer.multiplication_triples(shape, score_operation)
            incoming, outgoing = asyncio.Queue(maxsize=2), asyncio.Queue(maxsize=2)
            sockets.extend((_LiftLoopback(incoming, outgoing), _LiftLoopback(outgoing, incoming)))
            for role, socket in enumerate(sockets):
                inventory = LocalPreprocessingInventory(session.hex(), role, capacity=1)
                if triples is not None:
                    inventory.add_triple(score_operation, triples[role])
                inventories.append(inventory)
                compute = SharedComputeParty(
                    PartyRuntime(session.hex(), role, burn_ledger=PreprocessingBurnLedger(capacity=1)),
                    SharedPeerConnection(
                        SharedSessionState(commitment, party=role), socket, max_payload_bytes=1 << 20,
                        authenticated_peer_fingerprint=fingerprints[1 - role], timeout_seconds=3,
                    ),
                    inventory, max_opening_elements=int(np.prod(shape)),
                )
                resident = (tuple((v_rows[i][role], v_rows[i][role]) for i in range(len(trained.SCHEDULE) - 1))
                            if wide_rope and not supervised else None)
                owners.append(handoff.NativeKeyCache(compute, bindings, query=query, resident=resident))
                if resident is not None:
                    previous[role] = owners[role].tensors()
            if wide_rope and not supervised:
                v_rows = v_rows[-1:]
            return sink(0), sink(1)

        bindings = v_rows = q_shares = query = last_address = None
        score_operation = operation

        def configure_from_projection(*args):
            return asyncio.run_coroutine_threadsafe(configure(*args), loop).result()

        def project():
            return trained._run_projection(
                normalized, weights, bias, schedule, resources=resources, owned=True,
                generated_sinks=configure_from_projection,
                generated_raw_plan=raw_plan if wide_rope and not supervised else None,
                generated_wide=(wide_weights, prepared) if supervised else None,
            )

        async def project_wide_fixture():
            await configure(None, None, None)
            for i, limb in enumerate(limbs):
                framed_limb = limbs[0] if late_fault == "swapped" and limb == limbs[-1] else limb
                results = await asyncio.gather(*(consume(role, *schedule[i if supervised else 0], handoff.key_frame(
                    framed_limb, role, residues[limb.operation()][role]), limb if profile else None)
                    for role in (0, 1)), return_exceptions=True)
                if isinstance(results[0], BaseException):
                    raise results[0]
                assert results == [None, None]

        async def project_query():
            def query_sink(role):
                def accept(residues):
                    assert owners[role]._cache.party == role
                    future = asyncio.run_coroutine_threadsafe(
                        owners[role].consume_query(query, role, residues, take_endpoint), loop,
                    )
                    return future.result()
                return accept

            client, provider = Pipe()
            with client, provider:
                return await asyncio.gather(
                    asyncio.to_thread(_decode_client, client, None, q_inputs[-1], rotation, q_bias_codes, None,
                                      consume=query_sink(0)),
                    asyncio.to_thread(_decode_provider, provider, None, q_weights, rotation, None,
                                      consume=query_sink(1)),
                    return_exceptions=True,
                )

        try:
            if stub and not late_fault:
                await project_wide_fixture()
            elif late_fault and not projected_query:
                match = "K handoff binding differs" if late_fault == "swapped" else "centered lift:"
                with pytest.raises(ValueError, match=match) as refused:
                    if stub:
                        await project_wide_fixture()
                    else:
                        await asyncio.to_thread(project)
                refusal = refused.value
                assert set(failures) == {0, 1}
                if late_fault == "swapped":
                    assert isinstance(failures[1], ValueError) and not corruptions
                else:
                    assert isinstance(failures[1], EOFError)
                    assert corruptions == [last_address]
                for role, owner in enumerate(owners):
                    assert owner._next == (0 if wide_rope and not supervised else 4)
                    assert owner._low_dot is None
                    assert all(old is actual for old, actual in
                               zip(previous[role], owner._cache.tensors(), strict=True))
            else:
                projection = await asyncio.to_thread(project)
                assert projection["local_setup_bytes"] == trained.coefficient.PARAMS_BYTES + trained.coefficient.GALOIS_BYTES
                expected_rows = schedule * (len(limbs) if wide_rope and not supervised else 1)
                assert [(r["phase"], r["position"]) for r in projection["rows"]] == list(expected_rows)
                for row in projection["rows"]:
                    assert row["masked_reply_noise_bits"] > 0 and row["terminal_only_bytes"] == 0
                    sizes = (135339, 135346) if row["phase"] == "prefill" else (135338, 135345)
                    if profile:
                        sizes = tuple(size + 39 for size in sizes)
                    assert (row["query_bytes"], row["reply_bytes"]) == sizes
                if projected_query:
                    output = await project_query()
                    if late_fault:
                        assert isinstance(output[0], ValueError) and "centered lift:" in str(output[0])
                        assert isinstance(output[1], EOFError)
                        assert corruptions == [last_address]
                        for role, owner in enumerate(owners):
                            assert owner._next == 5
                            assert all(old is actual for old, actual in
                                       zip(previous[role], owner._cache.tensors(), strict=True))
                            assert inventories[role].remaining == 0 and sockets[role].closed
                            with pytest.raises(ValueError, match="owner unavailable"):
                                owner.tensors()
                    else:
                        for result in output:
                            if isinstance(result, BaseException):
                                raise result
                        completed = (None, output)
                elif not wide_rope:
                    output = await asyncio.gather(*(owner.raw_qk(q_shares[role], q_bounds, operation=operation)
                                                    for role, owner in enumerate(owners)))
                    completed = (tuple(row[0] for row in previous), output)
        finally:
            for pair in pending.values():
                for endpoint in pair.values():
                    endpoint.cancel()
            pending.clear()
            await asyncio.gather(*(owner.retire() for owner in owners))
        expected_pairs = 1536 if projected_query else (len(limbs) if wide_rope else len(schedule)) * 128
        if late_fault == "swapped":
            expected_pairs -= 128
        assert not pending and not active and len(issued) == expected_pairs
        assert all(socket.closed for socket in sockets)
        assert all(inventory.remaining == 0 for inventory in inventories)
        for owner in owners:
            with pytest.raises(ValueError, match="owner unavailable"):
                owner.tensors()
        if supervised:
            from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear

            resources.retire()
            resources.observe()
            if late_fault:
                assert [len(rows) for rows in staged_rows] == [4, 4]
                for rows in staged_rows:
                    rows.clear()
                if snapshot is not None:
                    if not stub:
                        assert sum(lift_sizes) == 1_171_840
                    return {"spent_lift_pairs": len(issued), "prior_kv_rows_preserved": 4,
                            "inner_lift_bytes": sum(lift_sizes), "terminal_rows": 0}
                raise refusal
            assert [len(rows) for rows in staged_rows] == [5, 5]
            if not stub:
                assert sum(lift_sizes) == 1_171_840
                assert (trained.WEIGHT_BYTES + projection["local_setup_bytes"] + 12
                        + sum(r["query_bytes"] + r["reply_bytes"] + 8 for r in projection["rows"])) == 6_290_569
            actual = np.empty((len(schedule), trained.CHANNELS), dtype=np.float64)
            for i, (binding, client, provider) in enumerate(zip(bindings, *staged_rows, strict=True)):
                resources.check()
                codes = wide.terminal(binding, client, provider)
                if snapshot is None:
                    _wide_oracles(codes, binding, normalized[i:i + 1], weights, bias, wide_weights)
                elif codes.ravel().tolist() != wide._scalar_oracle(
                        normalized[i], wide_weights, bias, binding.codebook, binding.position, binding.target_scale):
                    raise RuntimeError("trained wide signed integer oracle disagreement")
                actual[i] = codes.ravel() * float(binding.target_scale)
            _, _, _, reference, rms, baseline = clear._references(
                normalized.astype(np.float64), weights.astype(np.float64), bias.astype(np.float64),
            )
            return {"complete": True, "source_kind": "generated", "profile": profile,
                    "exact_terminal_codes_checked": 640, "spent_lift_pairs": len(issued),
                    "inner_lift_bytes": sum(lift_sizes), "rows": [] if stub else projection["rows"],
                    "high_precision_q8": baseline, "accuracy": clear._screen(actual, reference, rms, baseline),
                    "resource_quote": wide.supervised_generated_quote()}
        if late_fault:
            assert completed is None and wide_rows == [None, None]
            return

        if wide_rope:
            if not stub:
                framing = 78 if profile else 0
                assert (trained.WEIGHT_BYTES + projection["local_setup_bytes"] + 3 * 4 +
                        sum(r["query_bytes"] + r["reply_bytes"] + 8 for r in projection["rows"])
                        == 4_936_716 + len(limbs) * (270_691 + framing))
                assert sum(lift_sizes) == expected_pairs * (4 * 78 + 31 * (1 + 3 * 16))
            _wide_oracles(wide.terminal(raw_plan, *wide_rows), raw_plan, normalized, weights, bias, wide_weights)
            return

        activation, quantized_weights, plans = admissions[0]
        fractions = [plan[2] for plan in plans]
        codes = trained._scalar_key_codes([position for _, position in schedule], activation,
                                          quantized_weights, bias, fractions)
        expected = np.empty_like(codes)
        for head, row, lane in np.ndindex(codes.shape[1:]):
            channel = head * trained.DIM + lane
            partner = head * trained.DIM + ((lane + trained.DIM // 2) % trained.DIM)
            scale = Fraction(float(max(quantized_weights.scales[channel], quantized_weights.scales[partner])))
            unit = Fraction(float(activation.scales[row])) * scale / (1 << fractions[row])
            factor = round(unit * (1 << shift) / target)
            assert bindings[row].lanes[channel][1] == unit
            expected[0, head, row, lane] = round(Fraction(int(codes[0, head, row, lane]) * factor, 1 << shift))
        keys, output = completed
        assert expected.size == 640 and output[0].scale == output[1].scale == target.denominator ** 2
        expected_q = q
        if projected_query:
            scalar_q = _scalar_decode(q_inputs[-1], q_weights, q_scales, q_activation[-1], q_bias, q_bits)
            aligned = []
            for channel, code in enumerate(scalar_q):
                head, lane = divmod(channel, trained.DIM)
                mate = head * trained.DIM + (lane + trained.DIM // 2) % trained.DIM
                unit = Fraction(float(q_activation[-1])) * Fraction(float(max(q_scales[channel], q_scales[mate])))
                factor = round(unit * (1 << shift) / (target * (1 << q_bits)))
                aligned.append(round(Fraction(int(code) * factor, 1 << shift)))
            expected_q = np.asarray(aligned).reshape(q.shape)
        else:
            np.testing.assert_array_equal(reconstruct(*keys).view(np.int64), expected)
        dot = [[sum(int(expected_q[0, head, 0, lane]) * int(expected[0, head // 7, row, lane])
                    for lane in range(trained.DIM)) for row in range(5)] for head in range(14)]
        assert np.size(dot) == 70
        np.testing.assert_array_equal(reconstruct(*output).view(np.int64), np.array(dot)[None, :, None, :])

    return asyncio.run(run())


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_OWNED") != "1", reason="opt-in owned BFV differential")
def test_live_generated_owned_projection_differential(tmp_path, admitted_darwin, monkeypatch, record_property):
    """Run both evaluator paths on one fixture, with fresh keys and a terminal oracle in each."""
    pytest.importorskip("tenseal")
    assert callable(getattr(trained.coefficient.packing, "pack_lwes_owned", None))

    def refuse_checkpoint(*_args, **_kwargs):
        pytest.fail("generated differential entered checkpoint mode")

    monkeypatch.setattr(trained, "resolve_huggingface_source", refuse_checkpoint)
    monkeypatch.setattr(trained, "_checkpoint", refuse_checkpoint)
    monkeypatch.setattr(trained, "_bounded_checkpoint", refuse_checkpoint)
    rng = np.random.default_rng(711)
    activation = rng.normal(0, 0.4, (len(trained.SCHEDULE), trained.WIDTH)).astype(np.float32)
    weights = rng.normal(0, 0.025, (trained.CHANNELS, trained.WIDTH)).astype(np.float32)
    bias = rng.normal(0, 0.2, trained.CHANNELS).astype(np.float32)
    open_terminal = trained._open_terminal

    def measure(name, owned):
        output = tmp_path / f"{name}.json"
        codes = []

        def run(resources):
            providers = []
            launch = resources.launch

            def track_launch(*args, **kwargs):
                process = launch(*args, **kwargs)
                providers.append(process)
                return process

            def after_retirement(*args):
                provider, = providers
                assert provider.returncode == 0
                assert resources._scopefull.records["retire"].action_ack
                assert not output.exists()
                result = open_terminal(*args)
                codes.append(result)
                return result

            monkeypatch.setattr(resources, "launch", track_launch)
            monkeypatch.setattr(trained, "_open_terminal", after_retirement)
            return trained._run_projection(
                activation, weights, bias, trained.SCHEDULE, resources=resources, owned=owned,
            )

        trained._controlled_report(output, trained.MAPPED_POLICY, run)
        report = json.loads(output.read_bytes())
        assert report["complete"] and report["exact_terminal_codes_checked"] == 640
        assert len(codes) == len(trained.SCHEDULE)
        assert all(row["masked_reply_noise_bits"] > 0 for row in report["rows"])
        rss = report["resource_policy"]["sampled_peak_aggregate_rss_bytes"]
        assert rss > 0
        record_property(f"{name}_sampled_aggregate_rss_bytes", rss)
        # Logical-body counts are symbolic bounds, not allocator telemetry.
        record_property(f"{name}_symbolic_ciphertext_bodies", 131 if owned else 453)
        record_property(f"{name}_seal_pool_high_water_bytes", "unmeasured")
        frame_counts = [
            (row["phase"], row["position"], row["query_bytes"], row["reply_bytes"], row["terminal_only_bytes"])
            for row in report["rows"]
        ]
        return np.concatenate(codes, axis=2), report["local_setup_bytes"], frame_counts

    baseline_codes, baseline_setup, baseline_frames = measure("baseline", False)
    owned_codes, owned_setup, owned_frames = measure("owned", True)
    np.testing.assert_array_equal(owned_codes, baseline_codes)
    assert baseline_setup == owned_setup == trained.coefficient.PARAMS_BYTES + trained.coefficient.GALOIS_BYTES
    assert owned_frames == baseline_frames
    assert [(phase, pos) for phase, pos, *_ in owned_frames] == list(trained.SCHEDULE)
