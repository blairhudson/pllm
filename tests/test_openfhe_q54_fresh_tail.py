from hashlib import blake2b, sha256
import json
from pathlib import Path
from struct import pack, unpack_from
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail as tail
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


@pytest.mark.parametrize("phase", range(len(upstream.MIXED_PHASES)))
def test_generated_tail_lane_support(material, phase):
    plan, fixture, clear, _ = material
    _, rows = upstream.MIXED_PHASES[phase]
    staged, _, _ = upstream._generated_composition_operands()
    gamma, weights = map(np.asarray, staged[4:6])
    tail_plan = tail._continuation_tail_plan(gamma, weights)
    assert plan.endswith(tail_plan.wire())
    width, stride = tail.control.WIDTH, tail.control.STRIDE
    source = np.frombuffer(fixture, dtype="<f8").reshape(-1, width, stride)[phase]
    rms_records, _ = tail.packed._records(tail_plan.rms[phase][0], 0, tail.CONTINUATION_RMS_RECORDS)
    silu, offset = tail.packed._records(tail_plan.suffix, 0, tail.SILU_RECORDS)
    tables = np.frombuffer(tail_plan.suffix, dtype="<f8", offset=offset).reshape(weights.shape)
    active = np.arange(stride) < rows
    # Distinct signed dyadic values in every inactive column, including wrap edges.
    poison = ((np.arange(width * stride).reshape(width, stride) % 127) - 63.5) / 4096
    poisoned = np.where(active, source, poison)

    def check_column_rotation(value, step, rotated):
        assert 0 < step < width * stride and step % stride == 0
        features = (np.arange(width) + step // stride) % width
        np.testing.assert_array_equal(rotated.reshape(width, stride), value.reshape(width, stride)[features])

    rms = tuple(tail.packed.replay(SimpleNamespace(records=rms_records), slots.ravel())
                for slots in (source, poisoned))
    affine, _, _ = tail.packed._domain(source.ravel(), rms_records, tail.REDUCTION_GAIN, active_rows=rows)
    assert rms[1][affine - 2].reshape(width, stride)[:, ~active].any()
    assert not rms[1][affine].reshape(width, stride)[:, ~active].any()
    rms_rotations = set()
    for index, record in enumerate(rms_records, 1):
        op, left, right = unpack_from("<HHH", record)
        if op == 5:
            # Native continuation implements a logical 1024 as two 512 rotations.
            count = 2 if right == 1024 else 1
            step = right // count
            assert step % stride == 0
            rms_rotations.add(step)
            check_column_rotation(rms[1][left], right, rms[1][index])
        np.testing.assert_array_equal(rms[0][index].reshape(width, stride)[:, active],
                                      rms[1][index].reshape(width, stride)[:, active])
    assert rms_rotations == set(tail.control.ROTATIONS)
    assert all(unpack_from("<H", record)[0] != 5 for record in silu)
    assert not tail.packed.replay(SimpleNamespace(records=silu), np.zeros(width * stride))[-1].any()
    np.testing.assert_array_equal(rms[0][-1], clear[phase][0])
    np.testing.assert_array_equal(rms[1][-1], rms[0][-1])
    assert not rms[1][-1].reshape(width, stride)[:, ~active].any()

    rotations = set()

    def observe(value, step, rotated):
        rotations.add(step)
        check_column_rotation(value, step, rotated)

    # Re-inject poison after RMS so the BSGS projection masks are exercised
    # even though RMS itself already removed the poisoned padding.
    norm = rms[0][-1].reshape(width, stride)
    # Fold in the original coefficient dtype, as the wire does before writing f64.
    gate_weights = (weights[0] * (1 / tail.control.GATE_RANGE)).astype(np.float64)
    deltas = []
    for mlp_input, skip in ((norm, source), (np.where(active, norm, poison), poisoned)):
        delta, gate = tail.packed._packed_mlp_delta(
            mlp_input.ravel(), silu, tables, rows, observe_rotation=observe,
        )
        deltas.append(delta)
        # Independent dense order on every lane, with explicit output masks at
        # the same projections as the schedule. Never sanitize the input.
        raw_gate = (gate_weights @ mlp_input) * tail.control.GATE_RANGE
        raw_up = weights[1] @ mlp_input
        assert np.array_equal(np.any(raw_gate[:, ~active], axis=0), np.any(mlp_input[:, ~active], axis=0))
        gate_ref, up_ref = (value * active for value in (raw_gate, raw_up))
        delta_ref = (weights[2] @ (gate_ref / (1 + np.exp(-gate_ref)) * up_ref)) * active
        np.testing.assert_allclose(gate.reshape(width, stride), gate_ref, rtol=0, atol=1e-10)
        np.testing.assert_allclose(delta.reshape(width, stride), delta_ref, rtol=0, atol=5e-8)
        assert not delta.reshape(width, stride)[:, ~active].any()

        arithmetic = tail.packed.RoundedArithmetic(42)
        skip_before_add = arithmetic.encode(skip)
        np.testing.assert_array_equal(skip_before_add[:, ~active], skip[:, ~active])
        terminal, _ = tail.packed._packed_mlp_replay(skip.ravel(), mlp_input.ravel(), silu, tables, rows)
        np.testing.assert_array_equal(terminal.reshape(width, stride)[:, ~active], skip_before_add[:, ~active])
        np.testing.assert_array_equal(terminal.reshape(width, stride)[:, active],
                                      clear[phase][1].reshape(width, stride)[:, active])
    np.testing.assert_array_equal(*deltas)
    assert rotations == {stride, stride * tail.packed.BABIES}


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


@pytest.mark.parametrize("diagnostics,fault", [
    (False, "none"), (False, "numeric"), (False, "fixture"), (False, "plan"),
    (False, "nonfinite"), (False, "terminal"),
    (True, "none"), (True, "numeric"), (True, "version"), (True, "phase"), (True, "terminal_order"),
    (True, "level"), (True, "nan_scale"), (True, "inf_scale"), (True, "log_error"),
    (True, "terminal"), (True, "cleanup"),
])
def test_fresh_tail_cli_publication(material, monkeypatch, tmp_path, capsys, diagnostics, fault):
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
        *(["--generated-q54-fresh-tail-diagnostics"] if diagnostics else []),
    ])
    monkeypatch.setattr(upstream.sys, "platform", "darwin")
    monkeypatch.setattr(roles.os, "fstatvfs", lambda fd: SimpleNamespace(f_frsize=4096, f_bavail=3 << 18))
    events = []

    def measure(probe, data, path, scratch_fd, pin, floor, resources, deadline, *, fresh_tail, **mode):
        assert fresh_tail and data == fixture and path == plan_path and resources is scope
        assert mode == ({"diagnostics": True} if diagnostics else {})
        roles._check_generated_q54_disk(scratch_fd, floor)
        with plan_path.open("rb") as stream:
            roles._check_q54_plan_fd(stream.fileno(), pin, resources, deadline)
        events.append("roles")
        actual = np.asarray(clear, dtype="<f8").copy()
        if fault == "numeric":
            actual[1, 0, 0] += 1e-5
        if fault == "nonfinite":
            actual[2, 1, -1] = np.nan
        if fault == "cleanup":
            (scratch / "residual").touch()
        trailer = b""
        if diagnostics:
            actual[1, 1, -1] = 5e-8
            records = [
                [2.0**42 * (1 + (1 + 2 * phase + terminal) * 1e-5), 20 + 2 * phase + terminal,
                 1, phase, terminal, level]
                for phase in range(3) for terminal, level in enumerate((44, 52))
            ]
            changes = {
                "version": (2, 2), "phase": (3, 2), "terminal_order": (4, 0), "level": (5, 44),
                "nan_scale": (0, float("nan")), "inf_scale": (0, float("inf")), "log_error": (1, 1066),
            }
            if fault in changes:
                field, value = changes[fault]
                records[3][field] = value
            trailer = b"".join(pack("<diBBBB", *record) for record in records)
            assert len(trailer) == 96
        return bytearray(actual.tobytes() + trailer + b"\0")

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
        assert policy.launch_available_bytes == 9_219_388_914 + (10_600 if diagnostics else 0)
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
        if diagnostics:
            comparison = report["decode_noise_diagnostics"]
            assert comparison["version"] == 1
            assert len(comparison["phases"]) == 3
            for i, phase in enumerate(comparison["phases"]):
                assert set(phase) == {"prefix", "rows", "rms", "mlp"}
                for j, terminal in enumerate(("rms", "mlp")):
                    value = phase[terminal]
                    expected_log = 20 + 2 * i + j
                    proxy = 2.0**(expected_log - 42)
                    assert value == {
                        "level": (44, 52)[j], "actual_scale": 2.0**42 * (1 + (1 + 2 * i + j) * 1e-5),
                        "log_error": expected_log, "rounded_complex_slot_proxy": proxy,
                        "estimated_injected_real_slot_rms": proxy / np.sqrt(2),
                        "padding_inactive_neighbors_rms": 0,
                        "padding_columns_4_to_31_rms": pytest.approx(
                            5e-8 / np.sqrt(128 * 28) if (i, j) == (1, 1) else 0,
                        ),
                    }
        else:
            assert "decode_noise_diagnostics" not in report
        assert events == ["roles", "retire", "staged", "handoff"]
    else:
        message = {
            "fixture": "fixture pin", "plan": "provider plan pin",
            "nonfinite": "invalid generated Q54 result", "terminal": "terminal veto",
            "version": "version, order or level", "phase": "version, order or level",
            "terminal_order": "version, order or level", "level": "version, order or level",
            "nan_scale": "scale or log error", "inf_scale": "scale or log error", "log_error": "scale or log error",
            "cleanup": "diagnostic scratch is not empty",
        }
        with pytest.raises(ValueError, match=message[fault]):
            upstream.main()
        assert capsys.readouterr().out == ""
        assert "handoff" not in events
        assert ("roles" in events) == (fault not in {"fixture", "plan"})


@pytest.mark.parametrize("mode", [[], ["--continuation-pre64"], ["--generated-q54-probe", "probe"]])
def test_decode_diagnostics_requires_fresh_mode(monkeypatch, capsys, mode):
    monkeypatch.setattr(upstream.sys, "argv", ["q54", *mode, "--generated-q54-fresh-tail-diagnostics"])
    with pytest.raises(SystemExit) as error:
        upstream.main()
    assert error.value.code == 2
    out = capsys.readouterr()
    assert not out.out and "requires --generated-q54-fresh-tail-probe" in out.err
