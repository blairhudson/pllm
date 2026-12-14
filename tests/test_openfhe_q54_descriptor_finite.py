from dataclasses import replace
from fractions import Fraction as F
from struct import pack, unpack_from

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms


U, E = rms.U, rms.energy


@pytest.fixture(scope="module")
def descriptor():
    staged, binding, _ = U._generated_composition_operands()
    feature = np.arange(U.HIDDEN)
    position = np.arange(len(U.POSITIONS))[:, None]
    # Exactly BF16-representable values, including a mix of signed magnitudes
    # and a term far below the energy sum's binary64 ulp.
    embeddings = np.ldexp(131 + (feature + 3 * position) % 19, -13).astype(np.float32)
    embeddings[:, 1::2] *= -1
    embeddings[:, 0] = np.float32(2.0**-121)
    embeddings[:, 1] = np.float32(-2.0**-34)
    gamma = np.ldexp(147 + feature % 11, -7).astype(np.float32)
    staged = (embeddings, gamma, *staged[2:])
    binding = replace(binding, sha256=U.descriptor_operand_digest(staged))
    candidate = U._candidate(staged, binding, embeddings[:, :U.WIDTH].copy(),
                             tail_profile=U.TailProfile.CONTINUATION_PRE64,
                             refined=True, refined_rms=True, rms_rescale=4, descriptor_k4=True)
    return candidate, gamma


def _records(norm):
    return tuple(unpack_from("<HHH", record) for record in U._audit_packed_wire(norm, "test bound K4"))


def test_bound_k4_uses_no_generated_or_native_evidence(descriptor, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("bound replay consulted generated or native evidence")

    visits = []
    with monkeypatch.context() as patch:
        patch.setattr(E, "_generated", forbidden)
        patch.setattr(E, "_check_provider", forbidden)
        patch.setattr(rms.events, "_pinned_inputs", forbidden)
        patch.setattr(rms.qkv, "_check_source", forbidden)
        phases = rms._bound_k4_replay(*descriptor, check_work=lambda: visits.append(None))
    assert len(visits) == 2 * len(U.TWO_DECODE_SHAPES)
    assert tuple(phase.shape for phase in phases) == U.TWO_DECODE_SHAPES
    assert len({phase.active.gamma_input for phase in phases}) == 3
    for phase in phases:
        assert len(phase.trace) == 224
        assert phase.active.t101 > phase.active.fresh_linear > phase.active.b101 > 0
        assert phase.gamma_reset_babies > phase.gamma_raw_babies >= phase.active.gamma_t > 0
        assert phase.feature_padding.t101 > 0
        assert (phase.inactive_rows is None) == (phase.shape[0] == U.ROWS)
        if phase.inactive_rows is not None:
            assert phase.inactive_rows.t101 > 0
        assert sum(check.state.endswith("reset") and check.state.startswith("baby") for check in phase.trace) == 8


def test_bound_k4_preserves_generated_envelope():
    generated = rms.events._generated_refined(rms_rescale=4)
    assert rms._bound_k4_replay(*generated) == rms.refined_replay(rms_rescale=4)


def test_bound_k4_exact_routed_sums_and_local_fresh_correlation(descriptor):
    candidate, gamma = descriptor
    audits = rms.events._refined_preflight(candidate, gamma, rms_rescale=4, descriptor_k4=True)
    public = E.parameters.public_profile()
    for audit, (source, norm, *_) in zip(audits, candidate.phases, strict=True):
        rows, _ = audit.shape
        records = _records(norm)
        points = E._bound_points(records, source, rows)
        routes, _ = E._route(records)
        y = tuple(F(float(value)) * 64 for value in source)
        assert np.any(source * 1024 != np.trunc(source * 1024))
        for ssa in (E.SQUARE, E.SQUARE + 1, 16, E.CUT):
            point = points[ssa]
            low, high = point.square_box()
            upper_abs = point.abs_upper()
            for lane in (0, rows - 1, U.ROWS - 1, U.SLOTS - U.ROWS):
                terms = tuple(y[(lane + offset) % U.SLOTS] for offset in routes[ssa][E.SQUARE])
                square, absolute = sum(v**2 for v in terms), sum(map(abs, terms))
                assert F(point.square_sum[lane], point.denominator**2) == square
                assert F(point.abs_sum[lane], point.denominator) == absolute
                assert F(low[lane]) <= square <= F(high[lane])
                assert absolute <= F(upper_abs[lane])

        terminal = points[E.CUT]
        low, high = terminal.square_box()
        assert np.all(low[:rows] < high[:rows])
        assert np.array_equal(np.nextafter(low[:rows], np.inf), high[:rows])
        assert terminal.bias_sum.shape == (E.ORBIT,) and terminal.uses == 1681
        assert np.any(terminal.bias_sum[:U.SLOTS] != terminal.bias_sum[U.SLOTS:2 * U.SLOTS])
        wire = U._audit_packed_wire(norm, "test bound K4 graph")
        graph = rms.events._bound_k4_graph(audit, wire, source, points, public)
        replay = rms.Replay(graph, public, terminal)
        assert np.array_equal(replay.y, source * 64)
        correlated = replay.fresh_linear(U._point(-2 * replay.y), U._point(1.))
        for lane in (0, 4, U.ROWS * (U.HIDDEN - 1), U.SLOTS - U.ROWS):
            other = sum(abs(y[(lane + i) % U.SLOTS]) for i in range(U.ROWS, U.SLOTS, U.ROWS))
            exact = 2 * replay.dy * other
            assert exact <= F(correlated[lane])
            assert np.isclose(correlated[lane], float(exact), rtol=1e-14, atol=0)


def test_bound_k4_keeps_smallest_bf16_after_removing_local_term(descriptor):
    candidate, _ = descriptor
    _, norm, *_ = candidate.phases[0]
    records = _records(norm)
    embeddings = np.full((U.ROWS, U.HIDDEN), -0.0, dtype=np.float32)
    embeddings[:, 0] = -42.25 / 64
    embeddings[:, -1] = 2.0**-133
    source = U.pack_rows(embeddings)
    terminal = E._bound_points(records, source, U.ROWS)[E.CUT]

    # Rounding the sum to binary64 before removing the local term loses
    # the entire nonlocal contribution to the fresh-error bound.
    tiny = F(1, 2**127)
    square = F(169, 4)**2 + tiny**2
    assert F(terminal.square_sum[0], terminal.denominator**2) == square
    low, high = terminal.square_box()
    assert F(low[0]) < square < F(high[0])
    assert np.all(terminal.other_abs_upper(source * 64)[:U.ROWS] == float(tiny))

    embeddings[-1, 0] = -42.5 / 64
    with pytest.raises(ValueError, match="energy outside public domain"):
        E._bound_points(records, U.pack_rows(embeddings), U.ROWS)


@pytest.mark.parametrize(("change", "reason"), [
    ("source", "source or padding"),
    ("extent", "source extent or dtype"),
    ("feature_padding", "source or padding"),
    ("row_padding", "source or padding"),
    ("gamma", "gamma payload"),
    ("schedule", "RMS square operands"),
])
def test_bound_k4_rejects_mismatches(descriptor, change, reason):
    candidate, gamma = descriptor
    first, second, third = candidate.phases
    source, norm, *rest = second
    source = source.copy()
    if change == "source":
        source[0] = np.nextafter(source[0], np.inf)
    elif change == "extent":
        source = source[:-1]
    elif change == "feature_padding":
        source[U.HIDDEN * U.ROWS] = 2.0**-121
    elif change == "row_padding":
        source[1] = 2.0**-121
    elif change == "gamma":
        gamma = gamma.copy()
        gamma[0] += np.float32(1.0 / 128)
    elif change == "schedule":
        records = U._audit_packed_wire(norm, "test bound K4 bad schedule")
        records[6] = pack("<HHH", 1, 5, 6)
        norm = norm[:2] + b"".join(records)
    candidate = replace(candidate, phases=(first, (source, norm, *rest), third))
    with pytest.raises(ValueError, match=reason):
        rms._bound_k4_replay(candidate, gamma)


def test_bound_k4_rejects_input_energy_outside_domain(descriptor):
    candidate, gamma = descriptor
    source, norm, *rest = candidate.phases[0]
    embeddings = candidate.embeddings.copy()
    embeddings[0] = 0
    rows, _ = U.TWO_DECODE_SHAPES[0]
    source = U.pack_rows(embeddings[:rows])
    candidate = replace(candidate, embeddings=embeddings, phases=((source, norm, *rest), *candidate.phases[1:]))
    with pytest.raises(ValueError, match="energy outside public domain"):
        rms._bound_k4_replay(candidate, gamma)
