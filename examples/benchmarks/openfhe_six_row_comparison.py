"""CPU fixture and private assessment for one fixed Q54 4/1/1 request.

The role driver owns transport. Its comparison only binds the private Python
handoff; launch identity does not authenticate native arithmetic. The trained
clear comparison uses the same operands without a role handoff.
"""

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, is_dataclass
from fractions import Fraction
from hashlib import sha256
from math import prod
from struct import pack, unpack_from
from threading import Lock

import numpy as np

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.openfhe_q54_execution_error_parameters import public_profile
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_six_row_observer as observer
from examples.benchmarks.openfhe_packed_schedule import packed_records


_RMS_STAGE_KEYS = (4, 32, 64, 256, 512, 2048)  # Native KeyStage::Norm.
# All 4/1/1 phases have the same public schedule, independent of gamma.
_REFINED_RMS_DROP_PIN = "68e949e8a9b0db48ef1ee586bd4c89180cde9b8f1c4b621336a1399a7bca7a73"
_RESCALED_RMS_DROP_PIN = "919a2df19f40689dfca66976dfb3f73dd80dbab954fa629362b00873e1b8acb7"
# K4 program bytes through the gamma record header, bound to phase.
_RESCALED_RMS_PROGRAM_PINS = (
    "1d264dbf9ff3aae12140c0cfd845881551c9f2bb7008c93d8261c45cefb9cce9",
    "d74b6b66419499c6bf86ade8f4f933a900b7b70f51436964bb5029e54a42d430",
    "04dca6c1ba233761c2b5d21f96702c9ba9e185134c7f5e932ff37b0fecc9384e",
)
_QKV_ENVELOPE_FIELDS = (
    ("selected_floor", "conditional_v_floor_e15"),
    ("selected_error", "conditional_v_error_e15"),
    ("global_error", "conditional_kv_error_e15"),
    ("clear_extent", "clear_kv_extent_e15"),
    ("clear_v_extent", "clear_v_extent_e15"),
)


def _owned_staged(staged, binding):
    return (*source._bind(staged, binding), source.EPSILON, source.THETA)


def _terminal_reference(phase, gamma, weights):
    expected, _ = upstream.tail_control._oracle(
        upstream._packed_rows(phase.residual, phase.rows), gamma, weights, active_rows=phase.rows,
    )
    return expected


def _client_fixture(candidate):
    # Source, then independent skip, for each phase; no weights.
    return b"".join(
        part for packed, _, _, _, skip_wire in candidate.phases
        for part in (memoryview(np.asarray(packed, dtype="<f8")), skip_wire)
    )


class SixRowComparison:
    """Own the fixture and private references until one assessment attempt."""

    __slots__ = ("_fixture", "_source_sha256", "_candidate_sha256", "_lock", "_pending",
                 "_delayed_clear", "_launch_identity", "_launch_admission")

    def __init__(self, staged, binding, skip):
        # Use one owned snapshot for every arm, including the ideal tail.
        staged = _owned_staged(staged, binding)
        candidate = upstream._candidate(staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64)
        self._prepare(staged, binding, candidate)

    def _prepare(self, staged, binding, candidate, *, admission=None, check_work=None):
        ideal = None
        if admission is not None:
            check_work()
            ideal = source.enclose_fixed_tail(staged, binding)
            check_work()
        replay, boxes = upstream._replay_candidate(staged, binding, candidate.wire, candidate, ideal=ideal,
                                                  check_work=check_work)
        if check_work is not None:
            check_work()
        clear = observer._project(replay)
        if clear["status"] != "deterministic-slack":
            raise ValueError(f"Q54 clear observer: {clear['status']}")
        phases = tuple(phase for phase, _ in boxes)
        if tuple((phase.prefix, phase.rows) for phase in phases) != observer.PHASES:
            raise ValueError("Q54 comparison phase order differs")
        candidate_sha256 = replay["sha256"]
        del replay, boxes

        fixture = _client_fixture(candidate)
        gamma, weights = (np.asarray(value, dtype=np.float64) for value in staged[4:6])
        reference = []
        for phase in phases:
            if check_work is not None:
                check_work()
            reference.append(_terminal_reference(phase, gamma, weights))
        del gamma, weights
        delayed_clear = None
        if admission is not None:
            check_work()
            delayed_clear = upstream._checked_delayed_value_terminals(
                staged, binding, candidate, fixture, ideal=ideal, check_work=check_work,
            )
            for phase, actual, expected in zip(phases, delayed_clear, reference, strict=True):
                upstream._terminal_metrics(actual, expected, phase.rows)
                actual.setflags(write=False)

        self._set_pending(fixture, binding.sha256, candidate_sha256,
                          (clear, phases, tuple(reference)), delayed_clear,
                          admission=None if admission is None else (False, admission))

    def _set_pending(self, fixture, source_sha256, candidate_sha256, pending, delayed_clear, admission):
        self._fixture = fixture
        self._source_sha256 = source_sha256
        self._candidate_sha256 = candidate_sha256
        self._lock = Lock()
        self._pending = pending
        self._delayed_clear = delayed_clear
        self._launch_identity = None
        self._launch_admission = admission

    def __reduce_ex__(self, protocol):
        raise TypeError("Q54 comparison cannot be copied or serialized")

    @property
    def fixture(self):
        return self._fixture

    @property
    def binding(self):
        """Private identities for the supervisor; not proof of reply origin."""
        return self._source_sha256, self._candidate_sha256, sha256(self._fixture).hexdigest()

    def _delayed_role_quote(self):
        return None if self._launch_admission is None else deepcopy(self._launch_admission[1])

    def _take_pending(self):
        with self._lock:
            pending, self._pending = self._pending, None
            clear, self._delayed_clear = self._delayed_clear, None
            identity, self._launch_identity = self._launch_identity, None
        if pending is None:
            raise ValueError("Q54 comparison already consumed")
        return pending, clear, identity

    @contextmanager
    def _delayed_launch(self, fixture, *, k4=False, trained=None, compact48=False):
        with self._lock:
            if self._pending is None or self._launch_identity is not None:
                raise ValueError("Q54 comparison already launched or consumed")
            if self._delayed_clear is None:
                raise ValueError("Q54 comparison has no checked delayed reference")
            if self._launch_admission is None:
                raise ValueError("Q54 comparison has no delayed launch admission")
            profile = self._launch_admission[0]
            expected = k4 if trained is None else trained
            if (type(k4) is not bool or profile is not expected or type(compact48) is not bool
                    or (compact48 and (not k4 or trained is not None))
                    or (trained is None and self._launch_admission[1].get("compact48", False) is not compact48)
                    or (trained is not None and (not k4 or type(profile) is bool))):
                raise ValueError("Q54 delayed launch profile differs from admission")
            if trained is not None:
                # Do not retain the staging closure (launch record and supervisor).
                self._launch_admission = None
            identity = self._launch_identity = object()
        try:
            if fixture is not self._fixture:
                raise ValueError("Q54 delayed launch requires the owned fixture")
            yield identity
            with self._lock:
                if self._launch_identity is not identity:
                    raise ValueError("Q54 comparison consumed before delayed handoff")
        except BaseException:
            with self._lock:
                if self._launch_identity is identity:
                    self._pending = self._delayed_clear = self._launch_identity = None
            raise

    def assess(self, terminal_slots, *, residual_slots=None):
        """Assess phase-major RMS/MLP terminal pairs and optional semantic-unit Q20 residuals."""
        pending, delayed_clear, _ = self._take_pending()
        if delayed_clear is not None:
            raise ValueError("Q54 delayed comparison requires the private role result")
        return _assess(pending, terminal_slots, residual_slots)

    def _assess_delayed_result(self, result, *, post_gamma=None):
        """Consume the delayed handoff and return aggregate assessment only."""
        pending, clear, identity = self._take_pending()
        if type(result) is not roles._Q54DelayedResult:
            raise ValueError("Q54 comparison requires a delayed attention result")
        frame = result._take_frame(identity)
        if clear is None:
            raise ValueError("Q54 comparison has no checked delayed reference")
        diagnostic_offset, size = roles._q54_result_layout(roles._GENERATED_Q54_DELAYED_ATTENTION_MODE)
        if type(frame) is not bytes or len(frame) != size:
            raise ValueError("invalid generated Q54 delayed result size")
        view = memoryview(frame)
        terminals = np.frombuffer(view[:roles._Q54_RESULT_BYTES], dtype="<f8")
        residuals = np.frombuffer(view[roles._Q54_RESULT_BYTES:diagnostic_offset], dtype="<f8")
        report = _assess(pending, terminals, residuals, encrypted_residual=True)
        _, phases, reference = pending
        if post_gamma is not None and report["residual_below_0_001"]:
            report["rms_residual_replay"] = _rms_residual_replay(
                phases, reference, terminals, residuals, post_gamma,
            )
        terminal_errors = upstream._fresh_tail_diagnostics(terminals, reference, clear)
        report["terminal_error_components"] = terminal_errors
        report["decode_noise_diagnostics"] = upstream._q54_decode_comparison(
            view[diagnostic_offset:], terminal_errors, fourfold=True,
            compact48=self._launch_admission is not None and self._launch_admission[1].get("compact48", False),
        )
        return report


def _rms_residual_replay(phases, reference, terminals, residuals, gamma):
    """Compare active rows in ideal RMS units. The residual decode adds its own noise."""
    rows = []
    first_errors = []
    for phase, expected, actual, decoded in zip(
        phases, reference, terminals.reshape(-1, 2, upstream.SLOTS),
        residuals.reshape(-1, upstream.SLOTS), strict=True,
    ):
        def active(slots):
            return slots.reshape(upstream.WIDTH, upstream.STRIDE).T[:phase.rows]

        ideal = active(expected[0])
        observed = active(actual[0])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            replay, _ = upstream.tail_control._rms_oracle(active(decoded), gamma)
            error = active(decoded) - active(phase.residual)
            norms = np.linalg.norm(ideal, axis=1)
            propagated = np.linalg.norm(replay - ideal, axis=1) / norms
            remainder = np.linalg.norm(observed - replay, axis=1) / norms
        first_errors.append(error[0].copy())
        for i in range(phase.rows):
            rows.append({
                "position": phase.prefix - phase.rows + i,
                "replay_vs_ideal_relative_l2": float(propagated[i]) if np.isfinite(propagated[i]) else None,
                "decoded_vs_replay_relative_l2": float(remainder[i]) if np.isfinite(remainder[i]) else None,
            })
    # Compare the packed column shared by the prefill and both decode phases.
    cosines = []
    for i, left in enumerate(first_errors):
        for right in first_errors[i + 1:]:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                cosine = (left @ right) / (np.linalg.norm(left) * np.linalg.norm(right))
            cosines.append(float(cosine) if np.isfinite(cosine) else None)
    return {"rows": rows, "first_column_residual_error_cosines": cosines}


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


def _packed_cuts(program, inputs, stage_keys):
    """Read shared wire records and recover eager levels and consumer edges at the cuts."""
    count, = unpack_from("<H", program)
    nodes, coefficients, levels, consumers = {}, {}, list(inputs), defaultdict(list)
    for ssa, (op, left, rhs, plain, end) in enumerate(
        packed_records(program, 0, count, upstream.SLOTS), len(inputs),
    ):
        deps = (left, rhs) if op in (0, 1) else (left,)
        if max(deps) >= ssa:
            raise ValueError("refined Q54 packed dependency differs")
        if op == 5 and any(step not in stage_keys for step in upstream.ROTATION_CHAINS.get(rhs, (rhs,))):
            raise ValueError("refined Q54 packed rotation outside stage keys")
        for dep in deps:
            consumers[dep].append(ssa)
        nodes[ssa] = op, left, rhs
        coefficients[ssa] = plain
        levels.append(min(levels[dep] for dep in deps) - (op in (1, 3)))
    if not count or end != len(program):
        raise ValueError("refined Q54 packed extent differs")
    return nodes, coefficients, levels, consumers


def _check_reduction(nodes, start, rotations, label):
    """Check consecutive rotate/add doublings and return the reduction's last SSA."""
    ssa = start
    for chain in rotations:
        unrotated = ssa
        for shift in chain:
            if nodes.get(ssa + 1) != (5, ssa, shift):
                raise ValueError(f"refined Q54 {label} rotation differs")
            ssa += 1
        if nodes.get(ssa + 1) != (0, unrotated, ssa):
            raise ValueError(f"refined Q54 {label} reduction operands differ")
        ssa += 1
    return ssa


@dataclass(frozen=True)
class _RmsDrop:
    ssa: int
    edge: str
    owner_ssa: int
    operands: tuple[int, int]
    source_towers: int
    drop_input_towers: int
    target_towers: int
    scalar_word: int
    nominal_drift: Fraction


@dataclass(frozen=True)
class _RmsSchedule:
    drops: tuple[_RmsDrop, ...]
    gamma_ssa: int
    gamma_towers: int
    gamma_degree: int
    eager_gamma_towers: int


def _input_rms_schedule(nodes, levels, uses, public, *, rms_rescale=1):
    """Derive logical drops and nominal scale-gain drift, without ciphertext rounding."""
    scaled = upstream.INPUT_GAIN.bit_length() - 1
    square = scaled + 1
    if (any(nodes.get(i) != (0, i - 1, i - 1) for i in range(1, square))
            or nodes.get(square) != (1, scaled, scaled)):
        raise ValueError("refined Q54 RMS square operands differ")
    energy = _check_reduction(
        nodes, square, ((4,), (4, 4), (4,) * 4, (32,), (64,), (64, 64),
                        (256,), (512,), (512, 512), (2048,)), "RMS energy",
    )
    terminal = len(levels) - 1
    product = terminal - 1
    op, src, inverse = nodes[product]
    linear = scaled
    scaled_uses = [square, square, product]
    if rms_rescale == 4:
        linear = 4
        scaled_uses = [7, 7]
        if ((scaled, square, energy, product, terminal) != (6, 7, 33, 101, 102)
                or uses[linear] != [5, 5, 101] or nodes.get(45) != (0, 44, 36)):
            raise ValueError("rescaled Q54 RMS owner cut differs")
    if (nodes.get(energy + 1) != (3, energy, 0)
            or uses[scaled] != scaled_uses
            or any(user > energy for ssa in range(square, energy) for user in uses[ssa])
            or uses[energy] != [energy + 1]
            or (op, src) != (1, linear) or inverse <= energy + 1
            or nodes[terminal] != (3, product, 0)
            or (levels[inverse], levels[product], levels[terminal]) != (47, 46, upstream.RMS_TOWERS)):
        raise ValueError("refined Q54 RMS energy or gamma cut differs")

    owners = [(upstream.Q, 1)]
    drops = []
    for ssa, (op, left, right) in nodes.items():
        operands = (left, right)
        towers, degree = owners[left]
        if op in (0, 1):
            right_towers, right_degree = owners[right]
            if degree != right_degree or (degree != 1 and towers != right_towers):
                raise ValueError("refined Q54 RMS alignment needs compatible owners")
            if towers != right_towers:
                edge, owner = ("left", left) if towers > right_towers else ("right", right)
                source = max(towers, right_towers)
                target = min(towers, right_towers)
                # Align a clone of the higher owner: lift, trim to Q(target+1),
                # then drop one tower. Other consumers keep the source owner.
                scalar = public.scalar(source, target)
                drift = public.alignment_drift(source, target, scalar)
                drops.append(_RmsDrop(ssa, edge, owner, operands, source, target + 1, target, scalar, drift))
                towers = target
        if op in (1, 3):
            if degree != 1:
                raise ValueError("refined Q54 RMS product needs nominal owners")
            degree = 2
        raw_energy = square <= ssa <= energy
        if raw_energy and (towers, degree) != (upstream.Q, 2):
            raise ValueError("refined Q54 RMS raw energy state differs")
        if ssa == energy or (not raw_energy and ssa != terminal and op in (1, 3)):
            drift = public.product_drift(towers)
            drops.append(_RmsDrop(ssa, "output", ssa, operands, towers, towers, towers - 1, 0, drift))
            towers, degree = towers - 1, 1
        expected = (levels[ssa] + 1, 2) if square <= ssa < energy or ssa == terminal else (levels[ssa], 1)
        if (towers, degree) != expected:
            raise ValueError("refined Q54 RMS delayed state differs")
        owners.append((towers, degree))
    if rms_rescale == 4:
        cuts = tuple((d.ssa, d.edge, d.owner_ssa, d.source_towers, d.drop_input_towers, d.target_towers)
                     for d in drops if d.ssa in (33, 45, 101))
        if (len(drops) != 55 or owners[linear] != (54, 1) or owners[scaled] != (54, 1)
                or owners[product] != (46, 1) or owners[terminal] != (46, 2)
                or cuts != ((33, "output", 33, 54, 54, 53), (45, "right", 36, 52, 51, 50),
                            (101, "left", 4, 54, 48, 47), (101, "output", 101, 47, 47, 46))):
            raise ValueError("rescaled Q54 RMS drop or gamma cut differs")
    # Dense projection receives the degree-two gamma owner; its drop belongs
    # to the projection schedule, outside this RMS schedule.
    return _RmsSchedule(tuple(drops), terminal, towers, degree, levels[terminal])


def _rms_drop_digest(schedule, public):
    """Bind ordered public drop geometry, alignment words and nominal scale words."""
    digest = sha256(b"pllm/q54-refined-input-rms-drops/v1\0")
    digest.update(pack(f"<{len(public.scale_bits)}Q", *public.scale_bits))
    digest.update(pack("<5H", len(schedule.drops), schedule.gamma_ssa, schedule.gamma_towers,
                       schedule.gamma_degree, schedule.eager_gamma_towers))
    edges = {"output": 0, "left": 1, "right": 2}
    for drop in schedule.drops:
        digest.update(pack("<8HQ", drop.ssa, edges[drop.edge], drop.owner_ssa, *drop.operands,
                           drop.source_towers, drop.drop_input_towers, drop.target_towers, drop.scalar_word))
    return digest.hexdigest()


def _check_refined_packed_schedule(candidate, gamma, *, check_work=None, rms_rescale=1, descriptor_k4=False):
    """Check delayed-owner cut geometry for combined PRE64 clear replay.

    Both K4 clear manifests share the same public phase pins.
    Checks RMS drops, public nominal scale drift, logical owners and
    rotation/consumer constraints. This does not bound native rounding,
    key-switch error or allocation peaks, or qualify the pinned Mode 8 binary.
    """
    upstream._validate_rms_rescale(rms_rescale)
    rescaled = rms_rescale == 4
    if descriptor_k4 and not rescaled:
        raise ValueError("Q54 descriptor K4 requires RMS rescale 4")
    manifest = upstream._RESCALED_RMS_CLEAR if rescaled else upstream._REFINED_RMS_CLEAR
    if descriptor_k4:
        manifest = upstream._RESCALED_RMS_DESCRIPTOR_CLEAR
    if (rescaled and type(candidate.wire) is not bytes) or not candidate.wire.startswith(manifest):
        raise ValueError("refined Q54 schedule requires combined PRE64")
    if rescaled:
        wire = memoryview(candidate.wire)
        parameters = pack("<4H", upstream.Q, upstream.P, upstream.SCALE_BITS, 0)
        if wire[len(manifest):len(manifest) + len(parameters)] != parameters:
            raise ValueError("rescaled Q54 phase binding differs")
        cursor = len(manifest) + len(parameters) + sha256().digest_size
    attention_keys = _RMS_STAGE_KEYS[:-1]  # Native KeyStage::Attention.
    diagonal = ((4,), (4, 4), (16,))
    if upstream.ROTATION_CHAINS.get(16) != (4,) * 4 or upstream.ROTATION_CHAINS.get(1024) != (512,) * 2:
        raise ValueError("refined Q54 physical rotation chains differ")
    public = public_profile()
    rms_schedules = []
    for ordinal, ((rows, prefix), (_, norm, table, attention, skip)) in enumerate(
        zip(upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True)
    ):
        if check_work is not None:
            check_work()
        nodes, coefficients, levels, uses = _packed_cuts(norm, (upstream.Q,), _RMS_STAGE_KEYS)
        rms = _input_rms_schedule(nodes, levels, uses, public, rms_rescale=rms_rescale)
        if rms_schedules and rms != rms_schedules[0]:
            raise ValueError("refined Q54 RMS drop schedule differs across phases")
        rms_schedules.append(rms)
        packed_gamma = upstream.pack_rows(np.broadcast_to(gamma, (rows, upstream.HIDDEN)))
        gamma_payload = coefficients[rms.gamma_ssa]
        if rescaled:
            gamma_payload, packed_gamma = (values.view("<u8") for values in (gamma_payload, packed_gamma))
        if not np.array_equal(gamma_payload, packed_gamma):
            raise ValueError("refined Q54 RMS gamma payload differs")
        if rescaled:
            digest = sha256(b"pllm/q54-rescaled-input-rms-program/v1\0")
            digest.update(pack("<3H", ordinal, rows, prefix))
            digest.update(memoryview(norm)[:-gamma_payload.nbytes])
            if digest.hexdigest() != _RESCALED_RMS_PROGRAM_PINS[ordinal]:
                raise ValueError("rescaled Q54 RMS program payload binding differs")
            for part in (upstream._phase_metadata(ordinal, rows, prefix), norm, table, attention, skip):
                if type(part) is not bytes or wire[cursor:cursor + len(part)] != part:
                    raise ValueError("rescaled Q54 phase binding differs")
                cursor += len(part)
            if sha256(attention).hexdigest() != upstream._REFINED_PROGRAMS[ordinal]:
                raise ValueError("rescaled Q54 attention phase binding differs")

        inputs = (upstream.SCORE_TOWERS, upstream.SCORE_TOWERS, upstream.VALUE_TOWERS)
        nodes, coefficients, levels, uses = _packed_cuts(attention, inputs, attention_keys)
        score_product = len(inputs)
        if nodes[score_product] != (1, 0, 1):
            raise ValueError("refined Q54 score product operands differ")
        score = _check_reduction(nodes, score_product, ((32,), (64,), (64, 64), (256,), (512,), (1024,)), "score")
        mean = _check_reduction(nodes, score, diagonal, "mean")
        if (nodes.get(mean + 1) != (3, mean, 0) or nodes.get(mean + 2) != (0, score, mean + 1)
                or uses[score] != [score + 1, score + 2, mean + 2] or uses[mean] != [mean + 1]
                or any(user > mean for ssa in range(score_product, mean) if ssa != score for user in uses[ssa])):
            raise ValueError("refined Q54 score cut differs")

        # Follow the two uses of W: the reciprocal window and the later W*V.
        if len(uses[2]) != 1:
            raise ValueError("refined Q54 resident V must have one product consumer")
        value = uses[2][0]
        op, weight, rhs = nodes[value]
        if (op, rhs) != (1, 2) or weight not in nodes:
            raise ValueError("refined Q54 W*V operands differ")
        op, left, rhs = nodes[weight]
        if op != 1 or (levels[left], levels[rhs], levels[weight], levels[value]) != (30, 28, 27, 23):
            raise ValueError("refined Q54 weight fork levels differ")
        weight_sum = _check_reduction(nodes, weight, diagonal, "weight")
        value_sum = _check_reduction(nodes, value, diagonal, "value")
        if (uses[weight] != [weight + 1, weight + 2, value] or uses[weight_sum] != [weight_sum + 1]
                or nodes.get(weight_sum + 1) != (4, weight_sum, 0) or weight_sum >= value
                or any(user > cut for start, cut in ((weight, weight_sum), (value, value_sum))
                       for ssa in range(start + 1, cut) for user in uses[ssa])
                or uses[value] != [value + 1, value + 2]):
            raise ValueError("refined Q54 delayed window owner escapes its cut")
        # Once dropped to Q23, the value sum's seven doublings precede the
        # bounded uniform coefficient multiply. Keep them outside the raw run.
        lifted = value_sum
        for ssa in range(value_sum + 1, value_sum + 8):
            if nodes.get(ssa) != (0, lifted, lifted) or uses[lifted] != [ssa, ssa]:
                raise ValueError("refined Q54 value lift operands differ")
            lifted = ssa
        scalar, terminal = lifted + 1, len(levels) - 1
        op, projected, inverse = nodes[terminal]
        plain = coefficients.get(scalar)
        if (nodes.get(scalar) != (3, lifted, 0) or not (0 < plain[0] <= 2 and np.all(plain == plain[0]))
                or uses[scalar] != [terminal] or inverse != value - 1
                or (op, projected) != (1, scalar)
                or (levels[value_sum], levels[scalar], levels[inverse], levels[terminal])
                != (23, 22, 22, upstream.CONTEXT_TOWERS)):
            raise ValueError("refined Q54 value scalar or terminal cut differs")
    drop_pin = _RESCALED_RMS_DROP_PIN if rescaled else _REFINED_RMS_DROP_PIN
    if _rms_drop_digest(rms_schedules[0], public) != drop_pin:
        raise ValueError("refined Q54 RMS public drop binding differs")
    return tuple(rms_schedules)


def _conditional_rms_envelope(candidate, gamma, *, check_work, projections=None):
    if check_work is not None:
        check_work()
    from examples.benchmarks import openfhe_q54_execution_error_rms_residual as rms
    if check_work is not None:
        check_work()

    screened = []
    maxima = {}

    def screen(rows, prefix, box, table, gamma_error):
        shape = rows, prefix
        expected = upstream.TWO_DECODE_SHAPES
        if len(screened) >= len(expected) or shape != expected[len(screened)]:
            raise ValueError("Q54 conditional QKV envelope phase order differs")
        result = rms.qkv._k4_screen(rows, prefix, box, table, projections, gamma_error, check_work=check_work)
        if check_work is not None:
            check_work()
        if not is_dataclass(result) or isinstance(result, type):
            raise ValueError("Q54 conditional QKV envelope result structure differs")
        values = tuple(getattr(result, attr, None) for attr, _ in _QKV_ENVELOPE_FIELDS)
        if any(type(value) is not Fraction or value <= 0 for value in values):
            raise ValueError("Q54 conditional QKV envelope requires positive Fraction bounds")
        wrap_bits = getattr(result, "wrap_bits", None)
        if type(wrap_bits) is not int or wrap_bits <= 0:
            raise ValueError("Q54 conditional QKV envelope wrap headroom differs")
        floor, selected, global_error, extent, v_extent = values
        if not floor <= selected <= global_error or v_extent > extent:
            raise ValueError("Q54 conditional QKV envelope bound ordering differs")
        for (_, key), value in zip(_QKV_ENVELOPE_FIELDS, values, strict=True):
            maxima[key] = max(maxima.get(key, value), value)
        screened.append(shape)

    options = {} if projections is None else {"on_gamma": screen}
    phases = rms._bound_k4_replay(candidate, gamma, check_work=check_work, **options)
    if check_work is not None:
        check_work()
    if tuple(phase.shape for phase in phases) != upstream.TWO_DECODE_SHAPES:
        raise ValueError("Q54 conditional RMS envelope phase order differs")
    if projections is not None and tuple(screened) != upstream.TWO_DECODE_SHAPES:
        raise ValueError("Q54 conditional QKV envelope phase coverage differs")
    regions = []
    for phase in phases:
        coverage = (phase.active, phase.feature_padding)
        if phase.shape[0] < upstream.ROWS:
            coverage += (phase.inactive_rows,)
        elif phase.inactive_rows is not None:
            raise ValueError("Q54 conditional RMS envelope region coverage differs")
        if not all(isinstance(region, rms.RescaledRegion) for region in coverage):
            raise ValueError("Q54 conditional RMS envelope region coverage differs")
        regions.extend(coverage)
        if (len(phase.trace) != 224
                or any(type(check.headroom) is not int or check.headroom <= 0 for check in phase.trace)):
            raise ValueError("Q54 conditional RMS envelope wrap coverage or headroom differs")
    envelope = {
        "conditional_pre_gamma_e15": rms._units(max(region.t101 for region in regions)),
        "conditional_raw_gamma_e15": rms._units(max(phase.gamma_raw_babies for phase in phases)),
        "conditional_reset_gamma_e15": rms._units(max(phase.gamma_reset_babies for phase in phases)),
    }
    if any(type(value) is not int or not 0 < value <= 2**63 - 1 for value in envelope.values()):
        raise ValueError("Q54 conditional RMS envelope outside positive signed 64-bit units")
    qkv = {key: rms._units(value) for key, value in maxima.items()}
    if any(type(value) is not int or not 0 < value <= 2**63 - 1 for value in qkv.values()):
        raise ValueError("Q54 conditional QKV envelope outside positive signed 64-bit units")
    envelope.update(qkv)
    return envelope


def compare_delayed_clear(staged, binding, skip, *, check_work=None, refined=False, refined_rms=False, rms_rescale=1,
                          rms_envelope=False, qkv_envelope=False):
    """Check trained-style PRE64 delayed replay against ordinary replay and dense ideals.

    Accept the same descriptor operands, fixed source binding and independent
    skip as SixRowComparison. Return aggregate CPU metrics or raise ValueError
    on refusal. K4 requires both refined flags and uses a descriptor-only clear
    manifest. Only this profile accepts the optional conditional RMS bounds,
    reported in upward-rounded 1e-15 slot units. The optional QKV diagnostic
    requires those RMS bounds and uses the same units. The optional work check
    may stop replay; no role is launched.
    """
    report, _ = _prepare_delayed_clear(
        staged, binding, skip, check_work=check_work, refined=refined, refined_rms=refined_rms,
        rms_rescale=rms_rescale, rms_envelope=rms_envelope, qkv_envelope=qkv_envelope,
    )
    return report


def _prepare_k4_comparison(staged, binding, skip, *, check_work=None, rms_envelope=False, qkv_envelope=False,
                           trained_launch=None):
    """Prepare checked references, optionally staging the split for one supervised launch."""
    if trained_launch is not None and (check_work is None or rms_envelope or qkv_envelope):
        raise ValueError("trained K4 launch requires supervised ordinary descriptor replay")
    report, comparison = _prepare_delayed_clear(
        staged, binding, skip, check_work=check_work, refined=True, refined_rms=True, rms_rescale=4,
        rms_envelope=rms_envelope, qkv_envelope=qkv_envelope, prepare_comparison=True, trained_launch=trained_launch,
    )
    return comparison, report


def _prepare_delayed_clear(staged, binding, skip, *, check_work, refined, refined_rms, rms_rescale,
                           rms_envelope, qkv_envelope, prepare_comparison=False, trained_launch=None):
    upstream._validate_rms_rescale(rms_rescale)
    descriptor_k4 = rms_rescale == 4
    if descriptor_k4 and not (refined and refined_rms):
        raise ValueError("Q54 RMS rescale requires combined refined PRE64")
    if type(rms_envelope) is not bool:
        raise ValueError("Q54 RMS envelope requires a boolean")
    if rms_envelope and not descriptor_k4:
        raise ValueError("Q54 RMS envelope requires combined refined descriptor K4")
    if type(qkv_envelope) is not bool:
        raise ValueError("Q54 QKV envelope requires a boolean")
    if qkv_envelope and not rms_envelope:
        raise ValueError("Q54 QKV envelope requires the RMS envelope")
    if check_work is not None:
        check_work()
    staged = _owned_staged(staged, binding)
    candidate = upstream._candidate(staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
                                    check_work=check_work, refined=refined, refined_rms=refined_rms,
                                    rms_rescale=rms_rescale, descriptor_k4=descriptor_k4)
    if refined_rms:
        _check_refined_packed_schedule(candidate, staged[1], check_work=check_work,
                                        rms_rescale=rms_rescale, descriptor_k4=descriptor_k4)
    return _prepare_clear_references(
        staged, binding, candidate, fixture=None, check_work=check_work, generated_limits=False,
        descriptor_skip=skip if prepare_comparison else None, trained_launch=trained_launch,
        descriptor_k4=descriptor_k4, rms_envelope=rms_envelope, qkv_envelope=qkv_envelope,
    )


def _prepare_clear_references(staged, binding, candidate, *, fixture, check_work, generated_limits,
                              descriptor_k4=False, descriptor_skip=None, rms_envelope=False, qkv_envelope=False,
                              admission=None, trained_launch=None):
    prepare_comparison = fixture is not None or descriptor_skip is not None
    if descriptor_skip is not None and (not descriptor_k4 or fixture is not None or admission is not None):
        raise ValueError("Q54 descriptor split requires an offline K4 comparison")
    if check_work is not None:
        check_work()
    ideal = source.enclose_fixed_tail(staged, binding)
    if check_work is not None:
        check_work()
    if tuple((phase.prefix, phase.rows) for phase in ideal) != observer.PHASES:
        raise ValueError("Q54 comparison phase order differs")
    replay, terminals = upstream._compare_delayed_value_clear(
        staged, binding, candidate, generated_limits=generated_limits, ideal=ideal, check_work=check_work,
        descriptor_k4=descriptor_k4,
    )
    if generated_limits and replay["sha256"] != upstream._RESCALED_RMS_CLEAR_PLAN:
        raise ValueError("generated Q54 K4 clear replay plan differs")
    envelope = {}
    if rms_envelope:
        options = {"projections": staged[2]} if qkv_envelope else {}
        envelope = _conditional_rms_envelope(candidate, staged[1], check_work=check_work, **options)
    if prepare_comparison:
        clear = observer._project(replay)
        if clear["status"] != "deterministic-slack":
            raise ValueError(f"Q54 clear observer: {clear['status']}")
    gamma, weights = (np.asarray(value, dtype=np.float64) for value in staged[4:6])
    metrics, reference = [], []
    for phase, actual in zip(ideal, terminals, strict=True):
        if check_work is not None:
            check_work()
        lower, upper = (tail._packed_rows(value, phase.rows) for value in (phase.ideal_lower, phase.ideal_upper))
        domains = [tail._row_domain(lo, hi) for lo, hi in zip(lower, upper, strict=True)]
        if any(domain["status"] != "fixed-token-pass" for domain in domains):
            raise ValueError("Q54 clear ideal residual ball outside fixed-tail domain")
        tail._gate_ball(lower, upper, domains, gamma, weights[0])
        expected = _terminal_reference(phase, gamma, weights)
        metrics.append(upstream._terminal_metrics(actual, expected, phase.rows))
        if prepare_comparison:
            actual.setflags(write=False)
            expected.setflags(write=False)
            reference.append(expected)
    if check_work is not None:
        check_work()
    report = {
        "status": "delayed-clear-pass",
        "checked_residual_rows": len(replay["rows"]),
        "residual_l2_upper_max": max(row["l2_upper"] for row in replay["rows"]),
        "checked_terminal_slots": sum(phase["checked_terminal_slots"] for phase in metrics),
        "rms_row_relative_l2_max": max(row for phase in metrics for row in phase["rms_relative_l2_per_row"]),
        "mlp_all_slot_abs_error_max": max(phase["mlp_max_abs_error_all_slots"] for phase in metrics),
        **envelope,
    }
    comparison = None
    if descriptor_skip is not None:
        # Check the split only after all clear references pass. Offline replay
        # keeps the client fixture and retires the provider before handoff.
        provider, fixture = upstream._split_descriptor_k4_candidate(
            candidate, staged, binding, descriptor_skip, checked_clear_sha256=replay["sha256"],
        )
        if trained_launch is not None:
            gamma.setflags(write=False)
            trained_launch(provider, fixture, binding.sha256, replay["sha256"], gamma)
            admission = trained_launch, None
        del provider
        if check_work is not None:
            check_work()
    if fixture is not None:
        comparison = object.__new__(SixRowComparison)
        comparison._set_pending(fixture, binding.sha256, replay["sha256"],
                                 (clear, ideal, tuple(reference)), tuple(terminals), admission=admission)
    return report, comparison


def generated_comparison():
    """Bind the CPU comparison to the existing generated benchmark operands."""
    comparison = SixRowComparison(*upstream._generated_composition_operands())
    if comparison.binding[:2] != (upstream._GENERATED_OPERAND, upstream._CLEAR_PLAN):
        raise ValueError("generated Q54 comparison source or candidate pin differs")
    upstream._require_generated_payload(comparison.fixture, upstream._CLIENT_PIN, "client fixture")
    return comparison


def _prepare_generated_k4_comparison(*, check_work=None, wan=False):
    """Return the offline comparison, sealed provider bytes, estimate, and clear report.

    The comparison owns the sealed split's client fixture and private references.
    Its estimate is returned separately and cannot grant a Mode 8 launch.
    """
    if type(wan) is not bool:
        raise ValueError("generated Q54 K4 WAN selection requires a boolean")
    preparation = upstream._delayed_preparation_quote(wan=wan, rms_rescale=4)
    memory = roles.DarwinRefreshMemory(quote=preparation["memory"])
    memory.observe(launch=True)

    def check():
        memory.observe()
        if check_work is not None:
            check_work()

    return _prepare_generated_k4(preparation, check_work=check, wan=wan)


def _prepare_generated_k4(preparation, *, check_work, wan, admitted_memory=None, evaluator_threads=1, compact48=False):
    check_work()
    staged, binding, skip = upstream._generated_composition_operands()
    check_work()
    candidate = upstream._checked_generated_candidate(staged, binding, skip, check_work=check_work, rms_rescale=4)
    del skip
    provider, fixture, quote = upstream._generated_k4_split_and_quote(candidate, wan=wan, compact48=compact48)
    if quote["preparation"] != preparation:
        raise ValueError("generated Q54 K4 preparation quote differs from offline estimate")
    admission = None
    if admitted_memory is not None:
        if quote["memory"] != admitted_memory:
            raise ValueError("generated Q54 K4 live memory differs from pre-preparation admission")
        live_quote = dict(quote, evaluator_threads=evaluator_threads,
                          scope="private generated K4 PRE64 local benchmark; supervised admission estimate")
        if compact48:
            if quote["pins"]["provider"] != upstream._COMPACT48_PROVIDER_PIN or evaluator_threads != 1:
                raise ValueError("compact48 requires the pinned serial provider")
            live_quote.update(compact48=True,
                              scope="private generated K4 compact48 local benchmark; supervised admission estimate")
        admission = True, live_quote
    check_work()
    _check_refined_packed_schedule(candidate, staged[1], check_work=check_work, rms_rescale=4)
    report, comparison = _prepare_clear_references(
        staged, binding, candidate, fixture=fixture, check_work=check_work, generated_limits=True,
        admission=admission,
    )
    return comparison, provider, quote, report


def _generated_delayed_comparison(*, admitted_memory=None, check_work=None, wan=False, k4=False, evaluator_threads=1,
                                  compact48=False):
    """Prepare a private delayed comparison from one pinned generated snapshot."""
    roles._check_q54_threads(evaluator_threads, k4=k4)
    if type(compact48) is not bool or (compact48 and (k4 is not True or evaluator_threads != 1)):
        raise ValueError("compact48 requires serial generated K4")
    if k4:
        if wan:
            raise ValueError("generated Q54 K4 delayed comparison requires local transport")
        if check_work is None or admitted_memory != upstream._k4_delayed_memory_prequote(wan=False, compact48=compact48):
            raise ValueError("generated Q54 K4 delayed comparison requires exact supervised memory admission")
        preparation = upstream._delayed_preparation_quote(wan=False, rms_rescale=4)
        if any(admitted_memory[key] < preparation["memory"][key] for key in (
            "launch_available_bytes", "host_reserve_bytes", "estimated_peak_bytes",
        )):
            raise ValueError("generated Q54 K4 delayed live memory does not cover preparation")
        comparison, _, _, _ = _prepare_generated_k4(
            preparation, check_work=check_work, wan=False, admitted_memory=admitted_memory,
            evaluator_threads=evaluator_threads, compact48=compact48,
        )
        return comparison

    preparation = upstream._delayed_preparation_quote(wan=wan)
    if admitted_memory is None:
        memory = roles.DarwinRefreshMemory(quote=preparation["memory"])
        memory.observe(launch=True)
        check_work = memory.observe
    elif any(admitted_memory[key] < preparation["memory"][key] for key in (
        "launch_available_bytes", "host_reserve_bytes", "estimated_peak_bytes",
    )):
        raise ValueError("generated Q54 delayed live memory does not cover preparation")

    check_work()
    staged, binding, skip = upstream._generated_composition_operands()
    check_work()
    candidate = upstream._checked_generated_candidate(staged, binding, skip, check_work=check_work)
    del skip
    check_work()
    admission = upstream._delayed_attention_quote(candidate, wan=wan)
    if admission["preparation"] != preparation:
        raise ValueError("generated Q54 delayed preparation quote differs from admission")
    if admitted_memory is not None and admission["memory"] != admitted_memory:
        raise ValueError("generated Q54 delayed live memory differs from pre-preparation admission")
    comparison = object.__new__(SixRowComparison)
    comparison._prepare(staged, binding, candidate, admission=admission, check_work=check_work)
    del staged, candidate
    check_work()
    return comparison
