from dataclasses import replace
from fractions import Fraction as F
from math import ceil

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_qk as qk
from examples.benchmarks import openfhe_q54_execution_error_prefix as prefix


@pytest.fixture(scope="module")
def report():
    return qk.replay()


@pytest.fixture(scope="module")
def generated():
    staged, binding, skip = qk.U._generated_composition_operands()
    return staged, qk.U._checked_generated_candidate(staged, binding, skip).phases


def test_eager_and_deferred_score_ingress(report):
    phases = report.phases
    assert tuple((p.rows, p.prefix) for p in phases) == ((4, 4), (1, 5), (1, 6))
    bounds = tuple(tuple(ceil(10**12 * v) for v in
                         (*(q.radius for q in p.queries), p.key.eager_radius, p.key.deferred_radius))
                   for p in phases)
    assert bounds == ((2144256, 2167546, 3797684, 3797684), (2144925, 2149243, 4297250, 3816693),
                      (2153940, 2170308, 4801459, 3840345))
    assert report.eager_passes and report.deferred_passes
    assert report.query_radius <= qk.QUERY_GATE < qk.COMMON_GATE
    assert report.deferred_key_radius <= qk.COMMON_GATE < report.eager_key_radius <= qk.KEY_GATE
    assert report.min_wrap_bits == 1782


def test_accumulated_leak_switch_and_drop_are_all_root_charges(report):
    public = qk.QKV.parameters.public_profile()
    transition, switch = qk._profile(public)
    previous = []
    for phase in report.phases:
        q0, q1 = phase.queries
        append = phase.key_append
        previous.append(append)
        assert (q0.name, q1.name, append.name) == ("Q0", "Q1", "K")
        assert (q0.switches, q1.switches, append.switches) == (19, 21, {4: 43, 5: 27, 6: 25}[phase.prefix])
        assert (q0.masks, q1.masks, append.masks) == (phase.prefix * 2, phase.prefix * 2,
                                                    14 if phase.prefix == 4 else 8)
        for operand in (q0, q1, append):
            assert operand.source_slots == 16 * 64 * phase.rows
            assert operand.mask_leak == (operand.masks * qk.E * transition.gain
                                         * (operand.source_extent + operand.all_root_source_error))
            assert operand.repack_switch == operand.switches * switch / (transition.prime * transition.scale)
            assert operand.wrap[0].state == "QKV source"
            assert operand.wrap[-1].towers == 43
            assert all(check.towers == 44 for check in operand.wrap[:-1])
            assert sum(check.state == "mask plaintext" for check in operand.wrap) == operand.masks // 2
            assert all(value > 0 for value in vars(operand.dense).values())
        key = phase.key
        assert append.live_slots == 8192 * phase.rows
        assert key.live_slots == 8192 * phase.prefix
        assert key.live_error == max(item.live_error for item in previous)
        assert key.mask_leak == sum(item.mask_leak for item in previous)
        assert key.repack_switch == sum(item.repack_switch for item in previous) < F("1e-12")
        assert key.eager_drop == len(previous) * transition.error
        assert key.deferred_drop == transition.error
        assert key.eager_radius - key.deferred_radius == (len(previous) - 1) * transition.error
        assert [(check.state, check.towers) for check in key.wrap] == [
            ("resident deferred Q44", 44), ("score-copy predivision", 44),
            ("score-copy Q43", 43), ("resident eager Q43", 43),
        ]


def test_matched_support_union_and_last_replica(report):
    audit = report.supports
    assert audit.distinct_by_lane == (4096,) * 4
    assert (audit.distinct_union, audit.roots_per_support) == (8192, 896)
    assert F("41.523") <= audit.failure_bits_lower < F("41.524")
    assert qk.tail.chernoff_bits(10144)[1] - 1 < 40 <= qk.tail.chernoff_bits(10145)[0] - 1
    assert max(p.key_append.weighted_r1_cap for p in report.phases) == F("292.6035615")
    assert max(q.weighted_r1_cap for p in report.phases for q in p.queries) == F("302.157744")

    dest = 15 * 4096 + 4 * 505 + 3
    got = qk._physical_support(dest, np.arange(1024))
    np.testing.assert_array_equal(got, np.r_[np.arange(dest, 15 * 4096 + 4 * 896 + 3, 4),
                                            np.arange(3, 4 * 505 + 3, 4)])
    np.testing.assert_array_equal(got, qk.joint.physical_support(dest, 4))


@pytest.mark.parametrize("cap", [True, 10163.0, -1, "10163", np.int64(10163), None])
def test_malformed_secret_cap(cap):
    with pytest.raises(ValueError, match="exact nonnegative rational"):
        qk.replay(cap)


def test_replay_rejects_stale_provider_and_readme(report, tmp_path, monkeypatch):
    provider = qk.QKV.base._PROVIDER.read_bytes()
    readme = (qk.tail._NATIVE / "README.md").read_text()
    path = tmp_path / "provider_probe.cpp"
    monkeypatch.setattr(qk.QKV.base, "_PROVIDER", path)
    monkeypatch.setattr(qk.tail, "_NATIVE", tmp_path)

    def unexpected(*args, **kwargs):
        pytest.fail("stale source reached numerical replay")

    monkeypatch.setattr(qk.U, "_generated_composition_operands", unexpected)
    (tmp_path / "README.md").write_text(readme)
    for changed in (provider.replace(b"\n", b"\r\n"), b"#define UNIFORM_TERNARY SPARSE_TERNARY\n" + provider):
        path.write_bytes(changed)
        with pytest.raises(ValueError, match="provider SHA256"):
            qk.replay(report.secret_cap)
    path.write_bytes(provider)
    (tmp_path / "README.md").write_text(readme.replace(qk.tail.OPENFHE, "0" * 40))
    with pytest.raises(ValueError, match="upstream source pin"):
        qk.replay()


def test_returned_diagnostics_do_not_alias_replay(report, monkeypatch):
    operand = report.phases[0].queries[0]
    baseline = operand.dense.raw_baby.as_integer_ratio()
    monkeypatch.setattr(operand.dense.raw_baby, "_numerator", 0)
    fresh = qk.replay()
    assert fresh.phases[0].queries[0].dense.raw_baby.as_integer_ratio() == baseline
    assert fresh.eager_key_radius == report.eager_key_radius


def test_gamma_drop_mutations_cannot_flip_the_query_gate(monkeypatch):
    def mutate_gamma():
        _, gamma, _ = qk.QKV._profiles()
        # Keep gain unchanged but halve the normalized rounding charge.
        monkeypatch.setattr(gamma.product, "_numerator", 2 * gamma.product.numerator)
        monkeypatch.setattr(gamma.scale, "_numerator", 2 * gamma.scale.numerator)

    mutate_gamma()
    first = qk.replay(14275)
    assert ceil(first.query_radius * 10**12) == 2500139
    assert first.query_radius > qk.QUERY_GATE and not first.eager_passes
    mutate_gamma()
    assert qk.replay(14275) == first


@pytest.mark.parametrize("component, other_phase", [(0, 2), (1, 0), (3, 2)])
def test_phase_rejects_other_phase_input_rms_or_score_wire(generated, component, other_phase):
    _, wires = generated
    mixed = list(wires[1])
    mixed[component] = wires[other_phase][component]
    with pytest.raises(ValueError, match="input, RMS or score phase pin"):
        qk._phase_wires(1, (1, 5), mixed)


@pytest.mark.parametrize("corruption, message", [
    ("head", "folded diagonal"), ("feature_padding", "diagonal or padding"), ("bias_padding", "bias or padding"),
])
def test_folded_dense_audit_refuses_wrong_lane_and_padding(generated, corruption, message):
    staged, wires = generated
    source, plan, table = wires[1][:3]
    box = qk.QKV._normalized(source, plan, staged[1], 1)
    diagonals, biases = qk.QKV._read_table(table, 1)
    cosine, sine = qk.U.default_rotary_coefficients(np.asarray(qk.U.POSITIONS), qk.U.FEATURES, qk.U.THETA)
    w, b = qk.QKV.folded_projection(*staged[2][0], cosine[0, 0, 4:5].astype(float), sine[0, 0, 4:5].astype(float))
    diagonal, bias = diagonals[0].copy(), biases[0].copy()
    if corruption == "head":
        assert diagonal[0, 1, 0] != diagonal[0, 0, 0]
        diagonal[0, 1, 0] = diagonal[0, 0, 0]
    elif corruption == "feature_padding":
        diagonal[896, 896, 0] = 1
    else:
        bias[1] = 1
    pin = qk.U._qkv(table, box, 1)[:2]
    with pytest.raises(ValueError, match=message):
        qk._tile(1, box, diagonal, bias, np.split(w, 2, axis=1), np.split(b, 2, axis=1), pin)


def test_wrong_half_repeat_and_wrapped_support_are_refused(monkeypatch):
    roots, mates = qk.tail.root_exponents()
    original = qk._physical_support

    def same_replica(dest, offsets):
        support = original(dest, offsets)
        return support % qk.PERIOD + (dest // qk.PERIOD) * qk.PERIOD

    with monkeypatch.context() as guard:
        guard.setattr(qk, "_physical_support", same_replica)
        with pytest.raises(ValueError, match="matched support or conjugate route"):
            qk._record_supports([15 * 4096 + 4 * 505 + 3], roots, mates, {})

    public = qk.QKV.parameters.public_profile()
    transition, switch = qk._profile(public)
    masks, expected, selected = qk._route_inputs(1, 5, 1, np.arange(qk.ORBIT))
    roll = qk._roll
    monkeypatch.setattr(qk, "_roll", lambda tags, distance: roll(tags, 0 if distance == qk.HALF else distance))
    clear, pin = np.zeros((2, qk.PERIOD)), np.zeros((2, 1, 64))
    with pytest.raises(ValueError, match="live supports overlap"):
        qk._repack(1, 5, 1, masks, expected, selected, clear, pin, qk.DenseCharges(*(F(0),) * 12),
                   F(0), F(0), 1800, public.scale(44), transition, switch)


def test_centered_wrap_rejects_exact_boundary():
    with pytest.raises(qk.WRAP.WrapRefusal, match=r"prefix 6 head 1.*Q44"):
        qk._check([], 6, 1, "raw product", 44, 32, F(8), F(1), F(1))


@pytest.fixture(scope="module")
def integrated_report():
    results = []
    for _ in range(2):
        charges = prefix._charges(F(500), True)
        charges.rotation.fill(0)
        charges.rounds.update(dict.fromkeys(charges.rounds, 0))
        charges.relin.update(dict.fromkeys(charges.relin, 0))
        results.append(qk.integrated())
    assert results[0] == results[1]
    return results[0]


def test_integrated_default_uses_actual_radii_and_checks_every_row(integrated_report):
    result = integrated_report
    sweep = result.sweep
    assert result.qk.secret_cap == 10163
    assert (sweep.delayed_score, sweep.centered_cap) == (True, 500)
    assert (sweep.query_radius, sweep.key_radius, sweep.value_radius) == (
        result.qk.query_radius, result.qk.eager_key_radius, max(result.resident_v_radii),
    )
    assert tuple(ceil(radius * 10**12) for radius in (
        sweep.query_radius, sweep.key_radius, sweep.value_radius, result.selected_v_radius,
    )) == (2170308, 4801459, 9958970, 8399989)
    assert tuple((row.prefix, row.row, ceil(row.bound * 10**12)) for row in sweep.rows) == (
        (4, 0, 538321892), (4, 1, 538322614), (4, 2, 538320941), (4, 3, 538320253),
        (5, 0, 994930773), (6, 0, 965164943),
    )
    assert result.worst_row == sweep.rows[4]
    assert result.min_wrap_bits == 695
    assert result.passes and result.rows_pass and result.upstream_passes
    assert F("41.523") <= result.qk.supports.failure_bits_lower < F("41.524")


def test_integrated_10164_refuses_selected_v_even_though_final_rows_pass():
    result = qk.integrated(F(10164))
    assert result.qk.secret_cap == 10164 and result.qk.eager_passes
    assert ceil(result.selected_v_radius * 10**12) == 8400142
    assert qk.QKV.V_GATE < result.selected_v_radius
    assert result.sweep.value_radius == max(result.resident_v_radii) <= qk.REPACK.GATE
    assert result.rows_pass and ceil(result.worst_row.bound * 10**12) == 994931411
    assert result.min_wrap_bits == 695
    assert not result.selected_v_passes and not result.upstream_passes and not result.passes


def test_integrated_refuses_incomplete_rows_and_wrap_traces(integrated_report):
    sweep = integrated_report.sweep
    with pytest.raises(ValueError, match="head or row coverage differs"):
        qk._integrated_headroom(replace(sweep, rows=sweep.rows[:-1]))
    head = sweep.heads[0]
    suffix = head.suffix_trace
    fork_at = next(i for i, c in enumerate(suffix) if c.ssa == qk.WRAP.W_FORK)
    for bad in (
        replace(head, prefix_trace=head.prefix_trace[:-1]),
        replace(head, prefix_trace=head.prefix_trace[:2] + head.prefix_trace[2:4][::-1] + head.prefix_trace[4:]),
        replace(head, suffix_trace=suffix[:fork_at] + suffix[fork_at + 1:]),
        replace(head, suffix_trace=suffix[:fork_at] + (replace(suffix[fork_at], towers=27),) + suffix[fork_at + 1:]),
        replace(head, suffix_trace=suffix[:fork_at] + suffix[fork_at:fork_at + 2][::-1] + suffix[fork_at + 2:]),
    ):
        with pytest.raises(ValueError, match="trace ordering, levels or checks"):
            qk._integrated_headroom(replace(sweep, heads=(bad, *sweep.heads[1:])))


def test_integrated_refuses_mixed_fixture_before_replay(monkeypatch):
    monkeypatch.setattr(qk.WRAP, "PREFIX_INPUTS", ((0, 43), (1, 44)))
    with pytest.raises(ValueError, match="fixture or ingress assumptions differ"):
        qk.integrated()
