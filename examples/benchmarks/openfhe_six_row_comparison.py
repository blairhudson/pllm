"""CPU fixture and private assessment for one fixed Q54 4/1/1 request.

No checkpoint reader or role launcher. A future caller must own verified
source issuance, native request/reply custody and final report publication.
"""

from fractions import Fraction
from hashlib import sha256
from math import prod
from threading import Lock

import numpy as np

from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_observer as observer


class SixRowComparison:
    """Own the fixture and private references until one assessment attempt."""

    def __init__(self, staged, binding, skip):
        # Use one owned snapshot for every arm, including the ideal tail.
        staged = (*source._bind(staged, binding), source.EPSILON, source.THETA)
        candidate = upstream._candidate(staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64)
        replay, boxes = upstream._replay_candidate(staged, binding, candidate.wire, candidate)
        clear = observer._project(replay)
        if clear["status"] != "deterministic-slack":
            raise ValueError(f"Q54 clear observer: {clear['status']}")
        phases = tuple(phase for phase, _ in boxes)
        if tuple((phase.prefix, phase.rows) for phase in phases) != observer.PHASES:
            raise ValueError("Q54 comparison phase order differs")

        # Identical client ingress to the existing full-arm split: source,
        # then independent skip, for each phase; no weights in this fixture.
        self._fixture = b"".join(
            part for packed, _, _, _, skip_wire in candidate.phases
            for part in (np.asarray(packed, dtype="<f8").tobytes(), skip_wire)
        )
        self._source_sha256 = binding.sha256
        self._candidate_sha256 = replay["sha256"]
        gamma, weights = (np.asarray(value, dtype=np.float64) for value in staged[4:6])
        reference = tuple(upstream.tail_control._oracle(
            upstream._packed_rows(phase.residual, phase.rows), gamma, weights, active_rows=phase.rows,
        )[0] for phase in phases)
        self._lock = Lock()
        self._pending = clear, phases, reference

    @property
    def fixture(self):
        return self._fixture

    @property
    def binding(self):
        """Private identities for the supervisor; not proof of reply origin."""
        return self._source_sha256, self._candidate_sha256, sha256(self._fixture).hexdigest()

    def _take_pending(self):
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None:
            raise ValueError("Q54 comparison already consumed")
        return pending

    def assess(self, terminal_slots, *, residual_slots=None):
        """Assess phase-major RMS/MLP terminal pairs and optional semantic-unit Q20 residuals."""
        return _assess(self._take_pending(), terminal_slots, residual_slots)

    def _assess_delayed_result(self, result, *, clear_terminals):
        """Consume the generated mode 8 handoff and return aggregate assessment only."""
        pending = self._take_pending()
        if type(result) is not roles._Q54DelayedResult:
            raise ValueError("Q54 comparison requires a delayed attention result")
        frame = result._take_frame()
        if self.binding != (upstream._GENERATED_OPERAND, upstream._CLEAR_PLAN, upstream._CLIENT_PIN[1]):
            raise ValueError("generated Q54 comparison binding differs")
        diagnostic_offset, size = roles._q54_result_layout(roles._GENERATED_Q54_DELAYED_ATTENTION_MODE)
        if type(frame) is not bytes or len(frame) != size:
            raise ValueError("invalid generated Q54 delayed result size")
        view = memoryview(frame)
        terminals = np.frombuffer(view[:roles._Q54_RESULT_BYTES], dtype="<f8")
        residuals = np.frombuffer(view[roles._Q54_RESULT_BYTES:diagnostic_offset], dtype="<f8")
        report = _assess(pending, terminals, residuals, encrypted_residual=True)
        if (type(clear_terminals) is not tuple or len(clear_terminals) != len(observer.PHASES)
                or any(type(phase) is not np.ndarray or phase.shape != (2, upstream.SLOTS)
                       or phase.dtype.str != "<f8" or not np.isfinite(phase).all()
                       for phase in clear_terminals)):
            raise ValueError("invalid generated Q54 delayed clear terminals")
        _, _, reference = pending
        terminal_errors = upstream._fresh_tail_diagnostics(terminals, reference, clear_terminals)
        report["decode_noise_diagnostics"] = upstream._q54_decode_comparison(
            view[diagnostic_offset:], terminal_errors, fourfold=True,
        )
        return report


def _assess(pending, terminal_slots, residual_slots, *, encrypted_residual=False):
    clear, phases, reference = pending
    terminals = _decoded(terminal_slots, (len(phases), 2, upstream.SLOTS))
    terminal = [
        {"prefix": phase.prefix, "rows": phase.rows,
         **upstream._terminal_metrics(actual, expected, phase.rows, encrypted=True)}
        for phase, actual, expected in zip(phases, terminals, reference, strict=True)
    ]
    terminal_pass = all(phase["numeric_pass"] for phase in terminal)
    residual, residual_pass = (None, None) if residual_slots is None else _residual_metrics(
        residual_slots, phases, encrypted=encrypted_residual,
    )
    return {
        "clear_observer": clear,
        "decoded_terminals": terminal,
        "terminal_numeric_pass": terminal_pass,
        "decoded_residuals": residual,
        "residual_below_0_001": residual_pass,
        "comparison_pass": terminal_pass and residual_pass is True,
    }


def _decoded(slots, shape):
    if (type(slots) is not np.ndarray or slots.shape != (prod(shape),)
            or slots.dtype.str != "<f8" or not np.isfinite(slots).all()):
        raise ValueError("invalid Q54 comparison decoded slots")
    return slots.reshape(shape)


def _residual_metrics(slots, phases, *, encrypted=False):
    rows = []
    for phase, actual in zip(phases, _decoded(slots, (len(phases), upstream.SLOTS)), strict=True):
        if encrypted:
            # CKKS padding can carry decode noise. The bound covers active
            # slots; the clear oracle's packed-row contract requires zero padding.
            actual = actual.copy()
            actual.reshape(upstream.WIDTH, upstream.STRIDE)[:, phase.rows:] = 0
        for row in upstream._row_deficits((actual, actual), phase, phase.prefix, phase.rows):
            rows.append({name: row[name] for name in ("position", "l2_lower", "l2_upper")})
    return rows, all(Fraction(row["l2_upper"]) < observer.RADIUS for row in rows)


def generated_comparison():
    """Bind the CPU comparison to the existing generated benchmark operands."""
    comparison = SixRowComparison(*upstream._generated_composition_operands())
    if comparison.binding[:2] != (upstream._GENERATED_OPERAND, upstream._CLEAR_PLAN):
        raise ValueError("generated Q54 comparison source or candidate pin differs")
    upstream._require_generated_payload(comparison.fixture, upstream._CLIENT_PIN, "client fixture")
    return comparison
