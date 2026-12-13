from hashlib import sha256

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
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
    key = "padding_inactive_active_columns" if column == 1 else "padding_columns_4_to_31"
    other = "padding_columns_4_to_31" if column == 1 else "padding_inactive_active_columns"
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
    assert stats["padding_inactive_active_columns"] == {"max_abs": 0.0, "rms": 0.0}
