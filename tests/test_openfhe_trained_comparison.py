from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from examples.benchmarks import openfhe_trained_comparison as trained
from pllm.metrics import benchmark_check
from pllm.runtime.safetensors_store import FLOAT_DTYPES
from test_qwen_bumblebee_trained_key import admitted_darwin, pinned_sparse_source, sparse_staged_source


SNAPSHOT = Path("/unused/local") / trained.continuation.CHECKPOINT_REVISION
REPORT = {
    "status": trained.observer.DELAYED_PASS,
    "checked_residual_rows": 6,
    "checked_terminal_slots": 24576,
    "residual_l2_upper_max": 1e-8,
    "rms_row_relative_l2_max": 1e-8,
    "mlp_all_slot_abs_error_max": 1e-6,
}


def test_supervised_k4_replay_from_sparse_bf16_snapshot(tmp_path, pinned_sparse_source, admitted_darwin):
    """Exercise real slices, descriptor binding and numerical replay with synthetic data."""
    shard, header_size = pinned_sparse_source()
    snapshot = tmp_path / trained.continuation.CHECKPOINT_REVISION
    snapshot.mkdir()
    (snapshot / shard.name).symlink_to(shard.resolve())
    (tmp_path / "config.json").rename(snapshot / "config.json")
    staged, _, _ = trained.upstream._generated_composition_operands()
    embeddings, gamma, projections, output, post_gamma, mlp, _, _ = staged
    # Distinct from the prohibited generated pin. All values are exactly BF16.
    gamma[0] = 1.0
    pin = trained.source.descriptor_operand_digest(staged)
    assert pin != trained.upstream._GENERATED_OPERAND
    with shard.open("r+b") as stream:
        stream.seek(8)
        header = json.loads(stream.read(header_size))

        def write(key, values, rows=None):
            entry = header[key]
            tensor = np.memmap(stream, mode="r+", dtype=FLOAT_DTYPES["BF16"],
                               offset=8 + header_size + entry["data_offsets"][0], shape=tuple(entry["shape"]))
            tensor[(slice(len(values)) if rows is None else rows, *map(slice, values.shape[1:]))] = values

        write("model.embed_tokens.weight", embeddings, list(trained.observer.TOKENS))
        write("model.layers.0.input_layernorm.weight", gamma)
        for name, (weight, bias) in zip("qkv", projections, strict=True):
            write(f"model.layers.0.self_attn.{name}_proj.weight", weight)
            write(f"model.layers.0.self_attn.{name}_proj.bias", bias)
        write("model.layers.0.self_attn.o_proj.weight", output)
        write("model.layers.0.post_attention_layernorm.weight", post_gamma)
        for name, weight in zip(("gate", "up", "down"), mlp, strict=True):
            write(f"model.layers.0.mlp.{name}_proj.weight", weight)

    suite = trained.trained_k4_clear_checks(snapshot, expected_source_sha256=pin)
    result = benchmark_check(suite, scratch_dir=tmp_path)
    check, = result["checks"]
    metrics = check["measurements"]
    assert set(metrics) == set(REPORT)
    assert metrics["status"] == trained.observer.DELAYED_PASS
    assert metrics["checked_residual_rows"] == 6
    assert metrics["checked_terminal_slots"] == 24576
    assert pin not in json.dumps(result) and str(snapshot) not in json.dumps(result)

    with shard.open("r+b") as stream:
        stream.seek(8 + header_size + header["model.layers.0.input_layernorm.weight"]["data_offsets"][0])
        stream.write(np.array([0.5], dtype=FLOAT_DTYPES["BF16"]).tobytes())
    # Observe the private rejection before the supervisor strips its cause.
    check, = suite.checks
    rejected = []

    def observe_rejection(resources, deadline):
        try:
            return check.measure(resources, deadline)
        except ValueError as error:
            rejected.append(str(error))
            raise

    changed = replace(suite, checks=(replace(check, measure=observe_rejection),))
    with pytest.raises(RuntimeError, match=r"trained-k4-clear failed \(ValueError\)") as failure:
        benchmark_check(changed, scratch_dir=tmp_path)
    assert rejected == ["fixed-tail descriptor operand digest differs"]
    assert failure.value.__cause__.__context__ is None


@pytest.fixture
def binding_call(monkeypatch):
    policy = trained.trained_resource_policy()
    # Exercise the admission predicates without opening a real resource scope.
    scope = object.__new__(trained.ExecutionResourceScope)
    scope.policy = policy
    scope.command_deadline = 100
    scope.monitor_started = True
    scope.state = "ACTIVE"
    scope.remaining = Mock()
    scope.observe = Mock()
    scope.check = Mock()
    options = dict(resources=scope, admitted_policy=policy, work_deadline=90,
                   expected_source_sha256="a" * 64)
    reader = Mock(side_effect=AssertionError("no checkpoint I/O"))
    replay = Mock(side_effect=AssertionError("no heavy clear replay"))
    monkeypatch.setattr(trained.continuation, "_trained_weights", reader)
    monkeypatch.setattr(trained.comparison, "_prepare_k4_comparison", replay)
    return options, reader, replay


@pytest.mark.parametrize(("change", "error"), [
    ({"resources": None}, "active trained resource admission"),
    ({"admitted_policy": None}, "active trained resource admission"),
    ({"work_deadline": 100}, "work deadline"),
    ({"work_deadline": float("nan")}, "work deadline"),
    ({"expected_source_sha256": None}, "independent trained source digest"),
    ({"expected_source_sha256": trained.upstream._GENERATED_OPERAND}, "independent trained source digest"),
    ({"checkpoint": Path(trained.continuation.CHECKPOINT_REVISION)}, "absolute pinned local snapshot"),
    ({"checkpoint": Path("/unused/wrong-revision")}, "absolute pinned local snapshot"),
])
def test_invalid_binding_fails_before_read(binding_call, change, error):
    options, reader, replay = binding_call
    with pytest.raises(ValueError, match=error):
        trained._prepare_trained_k4_comparison(**({"checkpoint": SNAPSHOT, **options, **change}))
    reader.assert_not_called()
    replay.assert_not_called()


def test_resource_policy_or_phase_drift_fails_before_read(binding_call, monkeypatch):
    options, reader, _ = binding_call
    weaker = replace(options["admitted_policy"], ongoing_available_bytes=1 << 30)
    options["resources"].policy = weaker
    with pytest.raises(ValueError, match="active trained resource admission"):
        trained._prepare_trained_k4_comparison(SNAPSHOT, **(options | {"admitted_policy": weaker}))
    options["resources"].policy = options["admitted_policy"]
    monkeypatch.setattr(trained.continuation, "TWO_DECODE_SHAPES", ((4, 4), (2, 6)))
    with pytest.raises(ValueError, match="token or phase binding"):
        trained._prepare_trained_k4_comparison(SNAPSHOT, **options)
    reader.assert_not_called()


def test_reader_deadline_failure_never_reaches_replay(binding_call):
    options, reader, replay = binding_call
    scope = options["resources"]

    def read(_path, resources):
        scope.remaining.side_effect = TimeoutError("work deadline")
        resources.check()

    reader.side_effect = read
    with pytest.raises(TimeoutError, match="work deadline"):
        trained._prepare_trained_k4_comparison(SNAPSHOT, **options)
    replay.assert_not_called()


def test_trained_clear_cli_dry_run_keeps_private_inputs_out(binding_call, monkeypatch, capsys):
    from pllm._cli.app import main

    _, reader, replay = binding_call
    monkeypatch.setenv("PLLM_K4_SNAPSHOT", str(SNAPSHOT))
    monkeypatch.setenv("PLLM_K4_SOURCE_SHA256", "a" * 64)
    main(["benchmark", "check", "examples.benchmarks.openfhe_trained_comparison:local_clear_checks",
          "--factory", "--trust-python", "--dry-run", "--format", "json"])
    output = capsys.readouterr().out
    assert str(SNAPSHOT) not in output and "a" * 64 not in output
    preview = json.loads(output)["data"]
    assert preview["dry_run"] and preview["minimum_scratch_disk_bytes"] == 0
    assert preview["resource_policy"] == trained.trained_resource_policy().to_spec()
    assert set(preview["checks"][0]["quote"]["phases"]) == {"checkpoint", "preparation", "handoff"}
    reader.assert_not_called()
    replay.assert_not_called()


def test_supervised_replay_consumes_private_comparison(binding_call, monkeypatch):
    options, reader, _ = binding_call
    suite = trained.trained_k4_clear_checks(SNAPSHOT, expected_source_sha256="a" * 64)
    check, = suite.checks
    request = object.__new__(trained.comparison.SixRowComparison)
    request._set_pending(b"private fixture", "a" * 64, "b" * 64, (), (), admission=None)
    prepare = Mock(return_value=(request, REPORT))
    monkeypatch.setattr(trained, "_prepare_trained_k4_comparison", prepare)
    assert check.measure(options["resources"], 90) == REPORT
    prepare.assert_called_once_with(SNAPSHOT, **options)
    with pytest.raises(ValueError, match="already consumed"):
        request._take_pending()
    reader.assert_not_called()


@pytest.mark.parametrize("mismatch", [None, "operand", "handoff", "launch", "report"])
def test_bind_one_snapshot_to_offline_comparison(binding_call, mismatch):
    options, reader, replay = binding_call
    scope = options["resources"]
    width, hidden = trained.upstream.WIDTH, trained.continuation.HIDDEN

    def zeros(*shape):
        return np.zeros(shape, dtype=np.float32)

    staged = (zeros(6, hidden), zeros(hidden),
              tuple((zeros(n, hidden), zeros(n)) for n in (width, width // 2, width // 2)),
              zeros(width, width), zeros(width), tuple(zeros(width, width) for _ in range(3)),
              trained.source.EPSILON, trained.source.THETA)
    staged[0][5, 0] = 1
    pin = trained.source.descriptor_operand_digest(staged)
    options["expected_source_sha256"] = "a" * 64 if mismatch == "operand" else pin

    def read(path, resources):
        assert path == SNAPSHOT
        scope.observe.assert_called_once_with(launch=True, _deadline=90)
        resources.check()
        return staged

    request = object.__new__(trained.comparison.SixRowComparison)
    request._set_pending(b"synthetic fixture", "c" * 64 if mismatch == "handoff" else pin, "b" * 64, (), (),
                         admission=(False, {}) if mismatch == "launch" else None)

    def prepare(operands, binding, skip, *, check_work):
        assert operands is staged
        assert (binding.tokens, binding.positions, binding.phases) == (
            trained.observer.TOKENS, trained.observer.POSITIONS, trained.observer.PHASES,
        )
        np.testing.assert_array_equal(skip, staged[0][:, :width])
        assert skip.flags.c_contiguous and not np.shares_memory(skip, staged[0])
        check_work()
        trained.comparison._owned_staged(operands, binding)
        return request, {**REPORT, "unvalidated": 1} if mismatch == "report" else REPORT

    reader.side_effect = read
    replay.side_effect = prepare
    if mismatch is None:
        assert trained._prepare_trained_k4_comparison(SNAPSHOT, **options) == (request, REPORT)
    else:
        error = {"operand": "descriptor operand digest", "handoff": "checked offline result",
                 "launch": "checked offline result",
                 "report": "invalid six-row observer result"}[mismatch]
        with pytest.raises(ValueError, match=error):
            trained._prepare_trained_k4_comparison(SNAPSHOT, **options)
    reader.assert_called_once()
    replay.assert_called_once()
    assert all(call.args == (90,) for call in scope.remaining.call_args_list)
    assert all(call.kwargs == {"deadline": 90} for call in scope.check.call_args_list)
