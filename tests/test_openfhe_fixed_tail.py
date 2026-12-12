from dataclasses import replace
from decimal import Decimal, localcontext
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail as tail


def test_generated_fixed_tail_checks_every_terminal_slot_and_prices():
    report = tail.fixed_tail_clear(*tail.generated_fixture())
    assert report["status"] == "fixed-token-pass"
    assert report["profile"] == {
        "scale_bits": 42, "tower_path": (20, 10, 9, 4, 3, 2), "reduction_gain": 64,
        "upstream_l2_radius": "1/1000",
    }
    assert [(phase["prefix"], phase["rows"]) for phase in report["phases"]] == [(4, 4), (5, 1), (6, 1)]
    assert report["checked_terminal_slots"] == 24_576
    assert report["plan_bytes"] == 3_639_916
    for phase in report["phases"]:
        assert phase["rms_schedule"]["live_towers"] == 193
        assert phase["max_abs_inactive_by_terminal"] == [0, 0]
        assert max(phase["rms_relative_l2_per_row"]) <= 1e-7
        assert phase["mlp_max_abs_error_all_slots"] <= 5e-5
    prices = tail.provisional_prices()
    assert prices["generated_private_reply_live_towers"] == 193
    assert prices["provisional_live_towers"] == 195
    assert prices["generated_private_reply_estimated_peak_bytes"] == 5_362_394_200
    assert prices["provisional_unowned_allowance_bytes"] == 104_857_600
    assert prices["provisional_evaluator_estimated_peak_bytes"] == 5_493_466_200


@pytest.mark.parametrize(("norm", "radius", "status"), [
    (0.060, 0, "ideal-counterexample"),
    (0.0618, 0, "uniform-ball-counterexample"),
    (0.0624, 0.0001, "uncertainty-overlap"),
    (0.064, 0, "fixed-token-pass"),
    (0.2788, 0, "uniform-ball-counterexample"),
    (0.280, 0, "ideal-counterexample"),
])
def test_fixed_tail_energy_classification_and_decimal_enclosure(norm, radius, status):
    tokens, phases, gamma, weights = tail.generated_fixture()
    row = np.full((1, 128), norm / np.sqrt(128))
    source, lower, upper = map(tail.control._pack, (row, row - radius / 128**0.5, row + radius / 128**0.5))
    phases = (*phases[:2], replace(phases[2], residual=source, ideal_lower=lower, ideal_upper=upper))
    report = tail.fixed_tail_clear(tokens, phases, gamma, weights)
    assert report["status"] == status
    assert report["checked_terminal_slots"] == (24_576 if status == "fixed-token-pass" else 0)
    observed, = report["phases"][2]["domains"]
    with localcontext() as ctx:
        ctx.prec = 80
        l2 = Decimal("0.001")
        lo, hi = (sum(Decimal(float(x))**2 for x in slots[::32]).sqrt() for slots in (lower, upper))
        for floor in (256 * Decimal.from_float(1e-6), Decimal("0.000256")):
            assert Decimal(observed["ideal_energy"][0]) <= 2 * lo**2 + floor
            assert Decimal(observed["ideal_energy"][1]) >= 2 * hi**2 + floor
            assert Decimal(observed["energy_with_error"][0]) <= 2 * (lo - l2)**2 + floor
            assert Decimal(observed["energy_with_error"][1]) >= 2 * (hi + l2)**2 + floor


@pytest.mark.parametrize(("endpoint", "coords"), [
    ("lower", [0.04, 0.04798108942223184, 9.82602871554677e-10]),
    ("upper", [0.05] * 30 + [0.049390698922728675, 9.5570884442344e-10]),
])
def test_fixed_tail_refuses_epsilon_convention_overlap_before_replay(endpoint, coords):
    tokens, phases, gamma, weights = tail.generated_fixture()
    row = np.zeros((1, 128))
    row[0, :len(coords)] = coords
    source = tail.control._pack(row)
    phases = (*phases[:2], replace(phases[2], residual=source, ideal_lower=source, ideal_upper=source))
    report = tail.fixed_tail_clear(tokens, phases, gamma, weights)
    assert report["status"] == "uncertainty-overlap"
    assert report["profile"]["upstream_l2_radius"] == "1/1000"
    assert report["checked_terminal_slots"] == 0
    domain, = report["phases"][2]["domains"]
    assert domain["status"] == "uncertainty-overlap"
    with localcontext() as ctx:
        ctx.prec = 85
        radius = Decimal("0.001")
        norm = sum(Decimal.from_float(x)**2 for x in coords).sqrt()
        if endpoint == "lower":
            squared, boundary = (norm - radius)**2, Decimal(1) / 128
        else:
            squared, boundary = (norm + radius)**2, Decimal(5) / 32
        binary = 2 * squared + 256 * Decimal.from_float(1e-6)
        decimal = 2 * squared + Decimal("0.000256")
        assert Decimal(domain["energy_with_error"][0]) <= binary < boundary < decimal
        assert decimal <= Decimal(domain["energy_with_error"][1])


def test_component_ceiling_includes_upstream_uncertainty():
    row = np.zeros(128)
    row[:3] = [-0.062, 0.03, 0.03]
    report = tail._row_domain(row, row)
    assert report["status"] == "uniform-ball-counterexample"
    assert report["max_abs_with_error"] >= 0.063
    row[0] = -0.061
    assert tail._row_domain(row, row)["status"] == "fixed-token-pass"


@pytest.mark.parametrize(("fault", "match"), [
    ("token", "token or phase binding"), ("phase", "token or phase binding"),
    ("padding", "nonzero.*padding"), ("nonfinite", "invalid.*slots"),
    ("interval", "centre outside"), ("dense-limit", "dense coefficient outside"),
    ("rms-limit", "RMS coefficient outside"), ("ideal-gate", "ideal gate enclosure"),
])
def test_fixed_tail_refuses_contract_faults(fault, match):
    tokens, phases, gamma, weights = tail.generated_fixture()
    if fault == "token":
        tokens = (*tokens[:-1], 786)
    elif fault == "phase":
        phases = (phases[0], phases[2], phases[1])
    elif fault == "padding":
        phases[2].ideal_upper[1] = 1e-12
    elif fault == "nonfinite":
        phases[1].residual[0] = np.nan
    elif fault == "interval":
        phases[0].ideal_lower[0] += 1e-8
    elif fault == "dense-limit":
        weights[2, 3, 127] = 1.000001
    elif fault == "rms-limit":
        gamma[2] = 5.000001
    elif fault == "ideal-gate":
        normalized, _ = tail.control._rms_oracle(tail._packed_rows(phases[0].residual, 4), gamma)
        weights[0, 0] = np.sign(normalized[0])
    with pytest.raises(ValueError, match=match):
        tail.fixed_tail_clear(tokens, phases, gamma, weights)


@pytest.mark.parametrize("imaginary", [1.0, float("nan")])
@pytest.mark.parametrize("operand", ["down", "gamma", "residual"])
def test_fixed_tail_refuses_nonreal_ingress_before_cast(operand, imaginary):
    tokens, phases, gamma, weights = tail.generated_fixture()
    match = "coefficients require a real numeric dtype"
    if operand == "down":
        weights = weights.astype(np.complex128)
        weights[2, 0, 0] = complex(weights[2, 0, 0].real, imaginary)
    elif operand == "gamma":
        gamma = gamma.astype(np.complex128)
        gamma[0] = complex(gamma[0].real, imaginary)
    else:
        residual = phases[2].residual.astype(np.complex128)
        residual[0] = complex(residual[0].real, imaginary)
        phases = (*phases[:2], replace(phases[2], residual=residual))
        match = "invalid fixed-tail residual slots"
    with pytest.raises(ValueError, match=match):
        tail.fixed_tail_clear(tokens, phases, gamma, weights)


def test_fixed_tail_rechecks_serialized_rms_coefficients(monkeypatch):
    build = tail.packed._build

    def fault(*args, **kwargs):
        wire, *rest = build(*args, **kwargs)
        record = pack("<d", 5.000001)
        records, _ = tail.packed._records(wire, 0, 120)
        index = next(i for i, op in enumerate(records) if op[:2] == b"\x02\x00")
        records[index] = records[index][:6] + record
        return wire[:2] + b"".join(records), *rest

    monkeypatch.setattr(tail.packed, "_build", fault)
    with pytest.raises(ValueError, match="RMS coefficient outside"):
        tail.fixed_tail_clear(*tail.generated_fixture())


@pytest.mark.parametrize("fault", ["gain-16", "entry-19"])
def test_fixed_tail_rejects_alternate_rms_schedule(monkeypatch, fault):
    build = tail.packed._build

    def alter(records, insert, gain, **kwargs):
        wire, prefix, peaks, quote, retained = build(records, insert, 16 if fault == "gain-16" else gain, **kwargs)
        if fault == "entry-19":
            quote["input_towers"] = [19]
        return wire, prefix, peaks, quote, retained

    monkeypatch.setattr(tail.packed, "_build", alter)
    with pytest.raises(ValueError, match="operation or last-use quote"):
        tail.fixed_tail_clear(*tail.generated_fixture())


def test_dense_basis_across_baby_giant_and_wrap_edges():
    _, _, _, weights = tail.generated_fixture()
    suffix, _ = tail.control._mlp_suffix(weights)
    silu, offset = tail.packed._records(suffix, 0, 26)
    tables = np.frombuffer(suffix, dtype="<f8", offset=offset).reshape(weights.shape)
    # Coefficient-by-coefficient independent matrix order, all 128 basis columns.
    expected_tables = weights * np.array([1 / 3, 1, 2])[:, None, None]
    np.testing.assert_array_equal(tail.packed._projection_matrices(suffix[offset:]), expected_tables)
    for row_features in ([0, 7, 8, 127], [63], [64]):
        basis = np.eye(128)[row_features] * np.where(np.arange(len(row_features))[:, None] % 2, -1, 1)
        source = tail.control._pack(basis / 32)
        actual, gate = tail.packed._packed_mlp_replay(source, tail.control._pack(basis), silu, tables, len(basis))
        gate_ref, up = (basis @ weight.T for weight in weights[:2])
        delta = (gate_ref / (1 + np.exp(-gate_ref)) * up) @ weights[2].T
        np.testing.assert_allclose(gate, tail.control._pack(gate_ref), rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, source + tail.control._pack(delta), rtol=0, atol=5e-5)
        assert not actual.reshape(128, 32)[:, len(basis):].any()


@pytest.mark.parametrize("fault", ["transpose", "giant", "lane", "packed-gate"])
def test_dense_replay_rejects_layout_and_packed_gate_faults(monkeypatch, fault):
    suffix = tail.control._mlp_suffix
    dense = tail.packed._dense_tiles

    def corrupt_suffix(weights):
        return suffix(weights.transpose(0, 2, 1))

    def corrupt_replay(arithmetic, source, tiles, rows, stride, babies):
        rotate = arithmetic.rotate
        if fault == "giant":
            arithmetic.rotate = lambda value, step: rotate(value, -step if step == stride * babies else step)
        elif fault == "lane":
            arithmetic.rotate = lambda value, step: rotate(value, step + 1)
        for value in dense(arithmetic, source, tiles, rows, stride, babies):
            if fault == "packed-gate":
                value[0] = 1.00001
            yield value

    if fault == "transpose":
        monkeypatch.setattr(tail.control, "_mlp_suffix", corrupt_suffix)
    else:
        monkeypatch.setattr(tail.packed, "_dense_tiles", corrupt_replay)
    with pytest.raises(ValueError, match="MLP exceeds|padding|packed gate"):
        tail.fixed_tail_clear(*tail.generated_fixture())
