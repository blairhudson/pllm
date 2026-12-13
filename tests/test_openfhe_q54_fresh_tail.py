from hashlib import blake2b, sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks.openfhe_identity_floor_42 import error_components


@pytest.fixture(scope="module")
def material():
    staged, binding, skip = upstream._generated_composition_operands()
    plan, fixture, clear = upstream._fresh_tail_material(
        staged, binding, upstream._checked_generated_candidate(staged, binding, skip),
    )
    return plan, fixture, clear, upstream._generated_q54_reference(staged, binding)


def test_pinned_clear_material(material):
    plan, fixture, clear, ideal = material
    start = len(upstream._FRESH_TAIL_MANIFEST)
    assert plan[:start] == upstream._FRESH_TAIL_MANIFEST
    assert plan[start:start + 32].hex() == upstream._CLEAR_PLAN
    assert plan[start + 32:start + 64].hex() == sha256(plan[start + 64:]).hexdigest() == upstream._CONTINUATION_TAIL
    native = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/provider_probe.cpp"
    source = native.read_text()
    native_plan_pin = source.split("q54_fresh_plan_digest{", 1)[1].split("};", 1)[0]
    assert bytes(int(word, 16) for word in native_plan_pin.split(",") if word.strip()) == blake2b(
        plan, digest_size=32,
    ).digest()
    assert f'q54_fresh_fixture_digest[] = "{blake2b(fixture, digest_size=32).hexdigest()}";' in source
    for (_, rows), value in zip(upstream.MIXED_PHASES, np.frombuffer(fixture, dtype="<f8").reshape(3, 128, 32),
                                strict=True):
        assert not np.any(value[:, rows:])
    report = upstream._generated_q54_report(np.asarray(clear, dtype="<f8").ravel(), ideal)
    assert report["numeric_pass"] and report["checked_terminal_slots"] == 24_576
    assert max(max(phase["rms_relative_l2_per_row"]) for phase in report["phases"]) < 1.701e-8
    assert max(phase["mlp_max_abs_error_all_slots"] for phase in report["phases"]) < 3.608e-8


@pytest.mark.parametrize("terminal", [0, 1])
@pytest.mark.parametrize("column", [1, 31])
def test_terminal_diagnostics_split_padding(material, terminal, column):
    _, _, clear, ideal = material
    actual = np.asarray(clear, dtype="<f8").copy().reshape(3, 2, 128, 32)
    active = 2e-7
    actual[1, terminal, -1, column] = active
    report = upstream._generated_q54_report(actual.ravel(), ideal)
    assert not report["phases"][1]["padding_pass"]
    diagnostics = upstream._fresh_tail_diagnostics(actual.ravel(), ideal, clear)
    key = "padding_inactive_neighbors" if column == 1 else "padding_columns_4_to_31"
    other = "padding_columns_4_to_31" if column == 1 else "padding_inactive_neighbors"
    for comparison in ("against_ideal", "against_clear"):
        stats = diagnostics[1][comparison][("rms", "mlp")[terminal]]
        assert stats[key]["max_abs"] == active
        assert stats[key]["rms"] == pytest.approx(active / np.sqrt(128 * (3 if column == 1 else 28)))
        assert stats[other] == {"max_abs": 0.0, "rms": 0.0}


@pytest.mark.parametrize("parallel, orthogonal", [(1 / 8, 0), (0, 1 / 8)])
def test_active_row_error_projection(parallel, orthogonal):
    reference = np.zeros((128, 32))
    reference[0, 0] = 1
    actual = reference.copy()
    actual[0, 0] += parallel
    actual[1, 0] += orthogonal
    stats = error_components(actual, reference, rows=1, split_padding=True)
    assert stats["signed_parallel_per_row"] == [parallel]
    assert stats["orthogonal_relative_l2_per_row"] == [orthogonal]
    assert stats["padding_inactive_neighbors"] == {"max_abs": 0.0, "rms": 0.0}


def test_finite_extreme_padding_remains_a_complete_miss(material):
    _, _, clear, ideal = material
    actual = np.asarray(clear, dtype="<f8").copy().reshape(3, 2, 128, 32)
    actual[0, 1, 0, 31] = np.finfo(float).max
    report = upstream._generated_q54_report(actual.ravel(), ideal)
    assert report["checked_terminal_slots"] == 24_576 and not report["numeric_pass"]
    diagnostics = upstream._fresh_tail_diagnostics(actual.ravel(), ideal, clear)
    assert diagnostics[0]["against_clear"]["rms"]["padding_inactive_neighbors"] == {"max_abs": 0.0, "rms": 0.0}
    assert diagnostics[0]["against_clear"]["mlp"]["padding_columns_4_to_31"]["max_abs"] == np.finfo(float).max
    json.dumps(diagnostics, allow_nan=False)


@pytest.mark.parametrize("fault", ["none", "numeric", "fixture", "plan", "nonfinite", "terminal"])
def test_fresh_tail_cli_publication(material, monkeypatch, tmp_path, capsys, fault):
    from pllm.runtime import benchmark_resources

    plan, fixture, clear, _ = material
    plan_path = tmp_path / "provider.plan"
    plan_path.write_bytes(plan if fault != "plan" else b"x" + plan[1:])
    fixture_path = tmp_path / "client.fixture"
    fixture_path.write_bytes(fixture if fault != "fixture" else fixture[:-1] + b"x")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(upstream.sys, "argv", [
        "q54", "--generated-q54-fresh-tail-probe", str(tmp_path / "probe"), "--provider-plan", str(plan_path),
        "--client-fixture", str(fixture_path), "--scratch", str(scratch),
    ])
    monkeypatch.setattr(upstream.sys, "platform", "darwin")
    monkeypatch.setattr(roles.os, "fstatvfs", lambda fd: SimpleNamespace(f_frsize=4096, f_bavail=3 << 18))
    events = []

    def measure(probe, data, path, scratch_fd, pin, floor, resources, deadline, *, fresh_tail):
        assert fresh_tail and data == fixture and path == plan_path and resources is scope
        roles._check_generated_q54_disk(scratch_fd, floor)
        with plan_path.open("rb") as stream:
            roles._check_q54_plan_fd(stream.fileno(), pin, resources, deadline)
        events.append("roles")
        actual = np.asarray(clear, dtype="<f8").copy()
        if fault == "numeric":
            actual[1, 0, 0] += 1e-5
        if fault == "nonfinite":
            actual[2, 1, -1] = np.nan
        return bytearray(actual.tobytes() + b"\0")

    def stage(record, encode):
        assert record == "result" and events == ["roles", "retire"]
        encoded = encode()
        assert capsys.readouterr().out == ""
        events.append("staged")
        return encoded

    def finish():
        if fault == "terminal":
            raise ValueError("terminal veto")

    def scope_for(policy):
        assert policy.launch_available_bytes == 9_219_388_914
        assert policy.aggregate_rss_bytes == 8 << 30 and policy.allowed_swap_growth_bytes == 0
        return scope

    scope = SimpleNamespace(
        _scopefull=SimpleNamespace(
            run=events.append, records={"retire": "retire", "result": "result"},
            fail=lambda exc: events.append("fail"), isolated_launch_attempted=False,
        ),
        start=lambda: None, remaining=lambda deadline: 1, check=lambda **kwargs: None,
        child_work_deadline=lambda deadline: deadline - 30, begin_terminal=lambda: None,
        freeze_diagnostics=lambda: {}, _action=stage, publication_eligible=lambda: None,
        finish=finish, _success_handoff=lambda: events.append("handoff"),
    )
    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    monkeypatch.setattr(benchmark_resources, "ExecutionResourceScope", scope_for)
    if fault in {"none", "numeric"}:
        upstream.main()
        report = json.loads(capsys.readouterr().out)
        assert report["numeric_pass"] == (fault == "none")
        assert report["checked_terminal_slots"] == 24_576
        assert report["provider_plan_sha256"] == upstream._FRESH_TAIL_PLAN_PIN[1]
        assert report["client_fixture_sha256"] == upstream._FRESH_TAIL_FIXTURE_PIN[1]
        assert report["admission_estimate"]["fresh_tail_native_estimate"]["key_stage_counts"] == [6, 6, 6]
        assert len(report["terminal_error_components"]) == 3
        assert events == ["roles", "retire", "staged", "handoff"]
    else:
        message = {
            "fixture": "fixture pin", "plan": "provider plan pin",
            "nonfinite": "invalid generated Q54 result", "terminal": "terminal veto",
        }
        with pytest.raises(ValueError, match=message[fault]):
            upstream.main()
        assert capsys.readouterr().out == ""
        assert "handoff" not in events
        assert ("roles" in events) == (fault not in {"fixture", "plan"})
