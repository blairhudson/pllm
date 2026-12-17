from dataclasses import fields, is_dataclass, replace
from errno import EBADF
from gc import get_referents
from hashlib import blake2b, file_digest
import json
import os
from pathlib import Path
from struct import pack
from unittest.mock import Mock
from weakref import ref

import numpy as np
import pytest

from examples.benchmarks import openfhe_k4_rms_sensitivity as sensitivity
from examples.benchmarks import openfhe_trained_comparison as trained
from pllm.metrics import benchmark_check
from pllm.runtime.benchmark_memory import BenchmarkMemoryError, ResourcePolicyReadings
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


@pytest.mark.parametrize(("remainder", "minimum"), [
    ((-1., 2.), 2.),                # Interior minimum: cancel the first coordinate.
    ((1., 2.), np.sqrt(5)),         # Remove the replay error entirely.
    ((-4., 2.), np.sqrt(8)),        # Further cancellation would require amplification.
    ((-2., 0.), 0.),
])
def test_k4_replay_floor_respects_direction_and_reduction_only(remainder, minimum):
    a = np.array([2., 0.])
    b = np.array(remainder)
    assert sensitivity._replay_floor(*map(np.linalg.norm, (a, b, a + b))) == pytest.approx(minimum)
    assert sensitivity._replay_floor(0., 3., 3.) == 3.
    with pytest.raises(ValueError, match="inconsistent"):
        sensitivity._replay_floor(1., 3., 1.)


def test_k4_budget_uses_paired_rows_and_independent_rms_padding():
    # Equal and opposite errors cancel in the last row. The separate maxima
    # over replay and remainder belong to different rows.
    unit = sensitivity.control.RELATIVE_TARGET
    a = np.array([8., 0., 0., 0., 0., 3.]) * unit
    b = np.array([0., 4., 0., 0., 0., -3.]) * unit
    report = {
        "rms_residual_replay": {"rows": [
            {"position": i, "replay_vs_ideal_relative_l2": abs(x), "decoded_vs_replay_relative_l2": abs(y)}
            for i, (x, y) in enumerate(zip(a, b, strict=True))
        ]},
        "decoded_terminals": [
            {"prefix": p, "rows": n, "max_abs_inactive_by_terminal": [n * unit, 20 * unit],
             "rms_relative_l2_per_row": abs((a + b)[p-n:p]).tolist()}
            for p, n in trained.observer.PHASES
        ],
    }
    screen = sensitivity.replay_budget(report, replay_divisor=8, remainder_divisor=4)
    assert screen["joint_relative_l2_triangle_max"] == pytest.approx(1.125 * unit)
    assert screen["required_padding_divisor"] == 4
    assert screen["best_replay_only_relative_l2_per_row"] == pytest.approx([0., 4 * unit, 0., 0., 0., 0.])
    report["rms_residual_replay"]["rows"].reverse()
    with pytest.raises(ValueError, match="replay order"):
        sensitivity.replay_budget(report, replay_divisor=8, remainder_divisor=4)


def test_k4_cached_value_accounts_for_head_cancellation_and_anchor_errors():
    # Projected errors -3 and +5 give +2, -1, +3 despite cancellation.
    anchor = np.array([[.75, .25], [.75, .25]])
    later = anchor[:, ::-1]
    screen = sensitivity._cached_value_screen(anchor, later, (2., 1.), 3.)
    assert 3 <= screen["value_only_l2_upper"] < 3.000001
    assert screen["other_error_max_l2_lower"] == 0
    # With errors -5.5 and +8.5 the three rows are +3, -2, +5.
    # Unit errors on all three can make the observed norms 2, 1, 6.
    screen = sensitivity._cached_value_screen(anchor, later, (2., 1.), 6.)
    assert .999999 < screen["other_error_max_l2_lower"] <= 1


def test_k4_cached_value_uses_weight_intervals_and_refuses_singular_anchor():
    anchor = np.array([[.125, .75], [.25, .875]])
    later = np.array([[.5, .125], [.75, .25]])
    screen = sensitivity._cached_value_screen(anchor, later, (2., 1.), 3.)
    # Swapping head order and widening intervals must still cover +3.
    assert screen["value_only_l2_upper"] >= 3
    assert screen["other_error_max_l2_lower"] == 0
    anchor[1, 0] = .75
    assert sensitivity._cached_value_screen(anchor, later, (2., 1.), 3.) is None


def test_k4_directional_response_with_one_active_channel():
    # A single nonzero coordinate makes the radial and transverse directions
    # independent. The last channel has the largest transverse gain.
    width = sensitivity.control.WIDTH
    x = np.zeros(width)
    x[0] = amplitude = 0.14
    gamma = np.linspace(0.25, 1.0, width)
    radius = 2e-6
    response = sensitivity._response(x, gamma, radius)
    floor = width * sensitivity.control.TRAINED_POST_RMS.epsilon
    energy = amplitude**2 + floor
    shrink = np.sqrt(energy / (energy + radius**2))
    radial = max(abs((1 + d / amplitude) * np.sqrt(energy / ((amplitude + d)**2 + floor)) - 1)
                 for d in (-radius, radius))
    transverse = gamma[1:] / (gamma[0] * amplitude)
    gains = np.r_[floor / (energy * amplitude), transverse]
    assert response["radial_relative_l2"] == pytest.approx(radial, abs=1e-15)
    assert response["leading_relative_l2"] == pytest.approx(np.hypot(1 - shrink, shrink * radius * transverse[-1]))
    assert response["linearized_isotropic_rms_relative_l2"] == pytest.approx(radius * np.sqrt(np.mean(gains**2)))
    assert response["linearized_residual_l2_budget"] == pytest.approx(sensitivity.control.RELATIVE_TARGET / transverse[-1])


def _write_sparse_bf16_operands(shard, header_size):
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
    return pin, 8 + header_size + header["model.layers.0.input_layernorm.weight"]["data_offsets"][0]


def _payloads(value):
    """Follow private data containers and NumPy backing, including non-ndarray buffers."""
    if isinstance(value, np.ndarray):
        yield value
        yield from _payloads(value.base)
    elif isinstance(value, memoryview):
        yield from _payloads(value.obj)
    elif isinstance(value, (bytes, bytearray)):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _payloads(key)
            yield from _payloads(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _payloads(item)
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            yield from _payloads(getattr(value, field.name))


def _backing_sizes(value):
    return {
        id(payload): payload.nbytes if isinstance(payload, np.ndarray) else len(payload)
        for payload in _payloads(value)
        if not isinstance(payload, np.ndarray) or payload.base is None
    }


def _observe_offline_retirement(monkeypatch, snapshot, handoff_quote):
    opened = []
    retired = {}
    handoffs = []
    open_fd = os.open
    read_weights = trained.continuation._trained_weights
    snapshot_operands = trained.source._snapshot
    build_candidate = trained.upstream._candidate
    split_candidate = trained.upstream._split_descriptor_k4_candidate
    split_fixture_ids = []
    take_pending = trained.comparison.SixRowComparison._take_pending

    def track(label, value):
        retired.setdefault(label, []).extend(ref(array) for array in _payloads(value)
                                             if isinstance(array, np.ndarray))

    def opens(path, *args, **kwargs):
        fd = open_fd(path, *args, **kwargs)
        if path in (snapshot / "config.json", snapshot / "model.safetensors"):
            stats = os.fstat(fd)
            opened.append((path.name, fd, (stats.st_dev, stats.st_ino)))
        return fd

    def assert_descriptors_closed():
        assert {name for name, _, _ in opened} == {"config.json", "model.safetensors"}
        for name, fd, identity in opened:
            try:
                stats = os.fstat(fd)
            except OSError as error:
                assert error.errno == EBADF, name
            else:
                # The monitor may have reused this fd for an unrelated file.
                assert (stats.st_dev, stats.st_ino) != identity, name

    def read(path, resources):
        assert path == snapshot
        operands = read_weights(path, resources)
        assert_descriptors_closed()
        track("checkpoint operand arrays", operands)
        return operands

    def bind_snapshot(operands):
        copied = snapshot_operands(operands)
        track("operand snapshot arrays", copied)
        return copied

    def candidate(staged, binding, skip, **kwargs):
        result = build_candidate(staged, binding, skip, **kwargs)
        track("independent skip array", skip)
        track("candidate arrays", result)
        retired["candidate and tail plan"] = [ref(result), ref(result.tail_plan)]
        return result

    def split(built, staged, binding, skip, *, checked_clear_sha256):
        assert built is retired["candidate and tail plan"][0]()
        assert skip is retired["independent skip array"][0]()
        provider, fixture = split_candidate(built, staged, binding, skip, checked_clear_sha256=checked_clear_sha256)
        assert provider.startswith(trained.upstream._RESCALED_RMS_DESCRIPTOR_SEALED)
        assert len(provider) == 107_290_887
        split_fixture_ids.append(id(fixture))
        return provider, fixture

    def consume_at_handoff(request):
        # Preparation has returned to the supervised check. The observer
        # keeps only weak references to preparatory owners.
        assert_descriptors_closed()
        for label, owners in retired.items():
            assert owners and all(owner() is None for owner in owners), label
        assert set(retired) == {
            "checkpoint operand arrays", "operand snapshot arrays", "independent skip array",
            "candidate arrays", "candidate and tail plan",
        }
        before = _backing_sizes(get_referents(request))
        assert type(request.fixture) is bytes
        assert split_fixture_ids == [id(request.fixture)]
        assert request._delayed_role_quote() is None
        pending, delayed, launch_identity = take_pending(request)
        assert launch_identity is None
        _, residuals, ideal = pending
        priced = {}
        for label, data in (
            ("client_fixture", request.fixture),
            ("ideal_terminals", ideal),
            ("delayed_clear_terminals", delayed),
            ("residual_center_and_enclosure", residuals),
        ):
            sizes = _backing_sizes(data)
            assert sum(sizes.values()) == handoff_quote[label], label
            assert not priced.keys() & sizes.keys(), label
            priced.update(sizes)
        # Bytes cannot be weak-referenced. Compare reachable backing owners
        # against the priced payloads to catch wire/part retention, even by view.
        assert before == priced
        handoffs.append(True)
        return pending, delayed, launch_identity

    def reject_launch(*_args, **_kwargs):
        pytest.fail("offline K4 replay attempted a supervised launch")

    monkeypatch.setattr(os, "open", opens)
    monkeypatch.setattr(trained.ExecutionResourceScope, "launch", reject_launch)
    monkeypatch.setattr(trained.continuation, "_trained_weights", read)
    monkeypatch.setattr(trained.source, "_snapshot", bind_snapshot)
    monkeypatch.setattr(trained.upstream, "_candidate", candidate)
    monkeypatch.setattr(trained.upstream, "_split_descriptor_k4_candidate", split)
    monkeypatch.setattr(trained.comparison.SixRowComparison, "_take_pending", consume_at_handoff)
    return handoffs


@pytest.fixture
def sparse_k4_snapshot(tmp_path, pinned_sparse_source):
    shard, header_size = pinned_sparse_source()
    snapshot = tmp_path / trained.continuation.CHECKPOINT_REVISION
    snapshot.mkdir()
    (snapshot / shard.name).symlink_to(shard.resolve())
    (tmp_path / "config.json").rename(snapshot / "config.json")
    pin, gamma_offset = _write_sparse_bf16_operands(shard, header_size)
    return snapshot, shard, pin, gamma_offset


def _pin_sparse_checkpoint(snapshot, monkeypatch):
    pins = {}
    for name in trained._CHECKPOINT_PINS:
        with (snapshot / name).open("rb") as stream:
            pins[name] = file_digest(stream, "sha256").hexdigest()
    monkeypatch.setattr(trained, "_CHECKPOINT_PINS", pins)


def test_k4_independent_source_lock(sparse_k4_snapshot, admitted_darwin, monkeypatch):
    snapshot, shard, expected, _ = sparse_k4_snapshot
    lock = Path(__file__).resolve().parents[1] / "docs/evidence/orthogonal-frontier-qwen25-source-lock.json"
    retained = json.loads(lock.read_text())
    assert retained["revision"] == snapshot.name
    assert retained["sha256"] == trained._CHECKPOINT_PINS
    _pin_sparse_checkpoint(snapshot, monkeypatch)
    monkeypatch.setenv("PLLM_K4_SOURCE_SHA256", "0" * 64)
    assert trained.verified_k4_operand_pin(snapshot) == expected
    # An unselected layer change leaves the 13 operand slices alone.
    with shard.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"\x01")
    with pytest.raises(ValueError, match="model.safetensors differs from source lock"):
        trained.verified_k4_operand_pin(snapshot)
    with (snapshot / "config.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="config.json differs from source lock"):
        trained.verified_k4_operand_pin(snapshot)


@pytest.mark.parametrize("drift", [False, True])
def test_planning_quote_refuses_before_scratch_or_checkpoint(tmp_path, admitted_darwin, monkeypatch, drift):
    monkeypatch.setattr(trained, "_prepare_trained_k4_comparison", Mock(side_effect=AssertionError("checkpoint I/O")))
    if drift:
        price = trained.trained_k4_serial_prequote
        monkeypatch.setattr(trained, "trained_k4_serial_prequote", lambda: dict(price(), file_cache_bytes=0))
    with pytest.raises(ValueError, match="serial prequote" if drift else "planning estimate cannot authorize"):
        trained._run_trained_k4_comparison(SNAPSHOT, "probe", tmp_path / "absent", expected_source_sha256="a" * 64)


@pytest.fixture
def serial_control(admitted_darwin):
    memory = trained.upstream._k4_delayed_memory_prequote(wan=False)
    return {
        "evaluator_threads": 1,
        "admission_estimate": {
            "evaluator_threads": 1, "memory": memory,
            "pins": {"clear_sha256": trained.upstream._RESCALED_RMS_CLEAR_PLAN,
                     "operand_sha256": trained.upstream._GENERATED_OPERAND,
                     "provider": list(trained.upstream._RESCALED_RMS_PROVIDER_PIN),
                     "fixture": list(trained.upstream._CLIENT_PIN)},
        },
        "resource_quote": memory,
        "resource_policy": {
            "policy": trained.continuation.ckks_resource_policy(memory).to_spec(),
            "sampled_peak_aggregate_rss_bytes": memory["rss_basis_bytes"],
            "first_failure": None, "cleanup_errors": [],
            "minimum_available_bytes": memory["host_reserve_bytes"],
            "maximum_swap_used_growth_bytes": 0, "maximum_swapout_growth_bytes": 0,
        },
        "comparison_pass": True, "terminal_numeric_pass": True, "residual_below_0_001": True,
        "decoded_residuals": [{"position": pos, "l2_upper": 1e-7} for pos in range(6)],
        "decoded_terminals": [
            {"prefix": prefix, "rows": rows, "checked_terminal_slots": 8192, "numeric_pass": True}
            for prefix, rows in ((4, 4), (5, 1), (6, 1))
        ],
    }


@pytest.mark.parametrize("field,value", [
    ("evaluator_threads", 4), ("wan_emulation", {}), ("comparison_pass", False),
    ("decoded_residuals", []), ("decoded_terminals", []),
    ("decoded_residuals", [{"position": pos, "l2_upper": 0.001} for pos in range(6)]),
    ("resource_policy.minimum_available_bytes", (1 << 30) - 1),
    ("resource_policy.maximum_swapout_growth_bytes", 4096), ("resource_policy.cleanup_errors", ["exit"]),
    ("resource_policy.sampled_peak_aggregate_rss_bytes", True),
    ("resource_policy.sampled_peak_aggregate_rss_bytes", 5_624_561_665),
    ("admission_estimate.pins.clear_sha256", "a" * 64), ("admission_estimate.pins.provider", []),
])
def test_serial_qualification_rejects_wrong_control(serial_control, field, value):
    plan = {"wan": False, "evaluator_threads": 1,
            "phases": {"live_through_assessment": serial_control["resource_quote"]}}
    target = serial_control
    *path, key = field.split(".")
    for part in path:
        target = target[part]
    target[key] = value
    with pytest.raises(ValueError, match="trained K4 requires"):
        trained._serial_qualification_quote(plan, serial_control)


@pytest.mark.parametrize("fail_client", [False, True], ids=["success", "client-launch-failure"])
def test_supervised_k4_serial_handoff(tmp_path, sparse_k4_snapshot, serial_control, monkeypatch, fail_client):
    """Real sparse replay, private plan and pipes; stand in for both encrypted roles."""
    snapshot, _, pin, _ = sparse_k4_snapshot
    _pin_sparse_checkpoint(snapshot, monkeypatch)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    prepared, records, descriptors = [], [], []
    prepare = trained._prepare_trained_k4_comparison
    monkeypatch.setenv("PLLM_K4_SNAPSHOT", str(snapshot))
    monkeypatch.setenv("PLLM_K4_SOURCE_SHA256", pin)

    def capture(*args, **kwargs):
        request, clear = prepare(*args, **kwargs)
        with pytest.raises(ValueError, match="profile differs"):
            with request._delayed_launch(request.fixture, k4=True):
                pytest.fail("generated launch accepted a trained request")
        prepared.append(request)
        return request, clear

    def launch(self, factory, argv, *, pass_fds, env, **kwargs):
        assert env["OMP_NUM_THREADS"] == "1"
        assert "PLLM_K4_SNAPSHOT" not in env and "PLLM_K4_SOURCE_SHA256" not in env
        assert argv[2:2 + len(pass_fds)] == list(map(str, pass_fds))
        selector = ["--packed-inputs", "--trained-q54-k4-pre64-v1"]
        launch_fd = pass_fds[-1]
        record = os.read(launch_fd, 129)
        assert len(record) == 128 and not os.read(launch_fd, 1)
        assert record[:32] == bytes.fromhex(pin)
        assert record[64:96] == blake2b(prepared[0].fixture, digest_size=32).digest()
        if not records:
            assert argv[1] == "refresh-evaluator-v1" and argv[-3:] == selector + ["--evaluator-threads=1"]
            plan, anchor, _, _, _ = pass_fds
            assert os.fstat(plan).st_nlink == 0 and not os.listdir(anchor)
            with os.fdopen(os.dup(plan), "rb") as stream:
                assert file_digest(stream, lambda: blake2b(digest_size=32)).digest() == record[32:64]
            descriptors.extend((plan, anchor))
        else:
            assert argv[1] == "refresh-client-v1" and argv[-2:] == selector
            assert len(pass_fds) == 3 and not set(pass_fds).intersection(descriptors)
            assert record == records[0]
        descriptors.append(launch_fd)
        records.append(record)
        if fail_client and len(records) == 2:
            raise OSError("client launch failed")
        return object()

    def duplex(fixture, *args, mode, **kwargs):
        request, = prepared
        assert fixture is request.fixture and mode == trained.roles._TRAINED_Q54_K4_PRE64_MODE
        _, phases, reference = request._pending
        return bytearray(b"".join(
            [phase.tobytes() for phase in reference]
            + [phase.residual.tobytes() for phase in phases]
            + [pack("<diBBBB", 2.0**42, 20, 1, index, terminal, level)
               for index in range(3) for terminal, level in enumerate((44, 52))]
        ) + b"\0")

    monkeypatch.setattr(trained, "_prepare_trained_k4_comparison", capture)
    monkeypatch.setattr(trained.ExecutionResourceScope, "launch", launch)
    monkeypatch.setattr(trained.roles, "_q54_duplex", duplex)

    def run():
        return trained._run_trained_k4_comparison(snapshot, "probe", scratch, expected_source_sha256=pin,
                                                  generated_control=serial_control)

    if fail_client:
        with pytest.raises(OSError, match="client launch failed"):
            run()
    else:
        report = run()
        assert report["comparison_pass"] and report["clear_replay"]["checked_terminal_slots"] == 24576
        replay = report["rms_residual_replay"]
        assert replay["first_column_residual_error_cosines"] == [None] * 3
        assert [row["position"] for row in replay["rows"]] == list(range(6))
        for row in replay["rows"]:
            assert row["replay_vs_ideal_relative_l2"] == row["decoded_vs_replay_relative_l2"] == 0
        quote = report["resource_quote"]
        assert quote["approved_generated_peak_bytes"] == quote["phases"]["live_through_assessment"]["rss_basis_bytes"]
        assert quote["launch_available_bytes"] == trained.trained_k4_serial_prequote()["launch_available_bytes"]
        assert pin not in json.dumps(report) and str(snapshot) not in json.dumps(report)
    assert len(records) == 2 and not list(scratch.iterdir())
    assert prepared[0]._launch_admission is None
    with pytest.raises(ValueError, match="already consumed"):
        prepared[0]._take_pending()
    for fd in descriptors:
        with pytest.raises(OSError) as closed:
            os.fstat(fd)
        assert closed.value.errno == EBADF


def test_supervised_k4_replay_from_sparse_bf16_snapshot(tmp_path, sparse_k4_snapshot, admitted_darwin, monkeypatch):
    """Exercise descriptor binding, numerical replay and actual offline handoff."""
    snapshot, shard, pin, gamma_offset = sparse_k4_snapshot

    suite = trained.trained_k4_clear_checks(snapshot, expected_source_sha256=pin)
    check, = suite.checks
    with monkeypatch.context() as patch:
        handoffs = _observe_offline_retirement(patch, snapshot, check.quote["phases"]["handoff"]["rss_owner_bytes"])
        result = benchmark_check(suite, scratch_dir=tmp_path)
    assert handoffs == [True]
    result_check, = result["checks"]
    metrics = result_check["measurements"]
    assert set(metrics) == set(REPORT)
    assert metrics["status"] == trained.observer.DELAYED_PASS
    assert metrics["checked_residual_rows"] == 6
    assert metrics["checked_terminal_slots"] == 24576
    assert pin not in json.dumps(result) and str(snapshot) not in json.dumps(result)

    with shard.open("r+b") as stream:
        stream.seek(gamma_offset)
        stream.write(np.array([0.5], dtype=FLOAT_DTYPES["BF16"]).tobytes())
    # Observe the private rejection before the supervisor strips its cause.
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
    policy = trained._priced_policy(trained.trained_k4_clear_quote())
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
    weaker = trained._priced_policy(trained.trained_k4_pin_quote())
    options["resources"].policy = weaker
    with pytest.raises(ValueError, match="active trained resource admission"):
        trained._prepare_trained_k4_comparison(SNAPSHOT, **(options | {"admitted_policy": weaker}))
    options["resources"].policy = options["admitted_policy"]
    monkeypatch.setattr(trained.continuation, "TWO_DECODE_SHAPES", ((4, 4), (2, 6)))
    with pytest.raises(ValueError, match="phase geometry is unpriced"):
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
    assert preview["resource_policy"] == trained._priced_policy(trained.trained_k4_clear_quote()).to_spec()
    assert set(preview["checks"][0]["quote"]["phases"]) == {"checkpoint", "preparation", "handoff"}
    reader.assert_not_called()
    replay.assert_not_called()


@pytest.mark.parametrize("price", [trained.trained_k4_pin_quote, trained.trained_k4_clear_quote,
                                   trained.trained_k4_serial_prequote])
def test_k4_policy_enforces_priced_floors_and_rss_cap(price, admitted_darwin):
    from pllm.runtime.host_swap import host_snapshot

    quote = price()
    policy = trained._priced_policy(quote)
    assert policy.aggregate_rss_bytes == 8 << 30
    assert policy.interval_seconds == 0.1 and policy.allowed_swap_growth_bytes == 0
    with pytest.raises(ValueError, match="sampled RSS budget"):
        trained._priced_policy(dict(quote, estimated_peak_rss_with_margin_bytes=(8 << 30) + 1))
    row = host_snapshot()
    page = row["page_bytes"]

    def sample(n):
        return dict(row, available_estimate_bytes=n * page, inactive_count=n,
                    free_count_including_speculative=0, speculative_count=0, free_bytes=0)

    readings = ResourcePolicyReadings(policy)
    for launch, floor in ((True, quote["launch_available_bytes"]), (False, 1 << 30)):
        pages = (floor + page - 1) // page
        readings.observe(sample(pages), launch=launch)
        with pytest.raises(BenchmarkMemoryError, match="available floor"):
            readings.observe(sample(pages - 1), launch=launch)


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
