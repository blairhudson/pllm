"""One-shot CPU observer for the fixed six-row Q54 continuation."""

import argparse
from enum import IntEnum
import errno
from fractions import Fraction
from functools import partial
from itertools import combinations
import json
import math
import os
from pathlib import Path
import resource
import selectors
import signal
import stat
import sys
import time


ENV = {
    "PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "UV_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "OMP_NUM_THREADS": "1",
}
FLAGS = ("-I", "-B", "-u")
WORKER_ENTRY = (
    "import os, sys; os.chdir('/'); deadline = float(sys.argv.pop(1)); "
    "sys.path.insert(0, sys.argv.pop(1)); "
    "from examples.benchmarks.openfhe_six_row_observer import main; main(worker_deadline=deadline)"
)
TOKENS = (9707, 11, 1495, 0, 198, 785)
POSITIONS = tuple(range(6))
PHASES = ((4, 4), (5, 1), (6, 1))
PROFILE = (54, 45, 44, (43, 24), 21, 20)
RADIUS = Fraction("0.001")
COEFFICIENT_REFUSALS = {
    f"fixed-tail Q54 {name} coefficient outside profile": f"{label}-coefficient-refusal"
    for name, label in (("O", "o"), ("RMS", "rms"), ("QKV", "qkv"),
                        ("QKV bias", "qkv-bias"), ("attention", "attention"))
}
DOMAIN_REFUSALS = frozenset(("input-energy-refusal", "rms-coordinate-unresolved",
                             "centered-range-refusal", "denominator-unresolved"))
COMPLETE = frozenset(("deterministic-deficit", "deterministic-slack", "deficit-unresolved"))
BINDING = "binding-verified"
FOURFOLD_FIELDS = ("o", "skip", "up", "folded-down")
FOURFOLD_PASS = "fourfold-coefficients-fit"
DELAYED_PASS = "delayed-clear-pass"
RMS_ENVELOPE_FIELDS = ("conditional_pre_gamma_e15", "conditional_raw_gamma_e15", "conditional_reset_gamma_e15")
QKV_ENVELOPE_FIELDS = ("conditional_v_floor_e15", "conditional_v_error_e15", "conditional_kv_error_e15",
                       "clear_v_extent_e15", "clear_kv_extent_e15")
DELAYED_REFUSALS = {
    **{f"Q54 trained clear replay: {status}": f"delayed-clear:{status}"
       for status in DOMAIN_REFUSALS | (COMPLETE - {"deterministic-slack"})},
    "Q54 trained clear ideal residual ball outside fixed-tail domain": "delayed-clear:residual-ball-refusal",
    "fixed-tail ideal gate enclosure exceeds [-3, 3]": "delayed-clear:gate-ball-refusal",
    "mixed generated RMS exceeds output bounds": "delayed-clear:rms-output-refusal",
    "mixed generated MLP exceeds output bound": "delayed-clear:mlp-output-refusal",
}
# Only numeric refusals from the pinned combined screen are reportable.
# Wire, schedule, scale, shape and padding mismatches still abort privately.
SEMANTIC_REFUSALS = {
    # The post-attention RMS coordinate exception also covers an unexpected opcode.
    "Q54 gate outside the fixed SiLU interval": "delayed-clear:semantic-domain-refusal",
    **{f"Q54 {label} ideal encoding range exhausted": "delayed-clear:coefficient-headroom-refusal"
       for label in ("O head 0", "O head 1", "skip", "up", "folded-down")},
    **{f"Q54 {label} ideal centered headroom exhausted": "delayed-clear:coefficient-headroom-refusal"
       for label in (
           *(f"{table} {stage}" for table in ("O head 0", "O head 1", "up", "folded-down")
             for stage in ("input", "pre-drop", "post-drop")),
           "O both heads", "Q20 residual add", "Q20 residual lift", "Q3 residual trim",
           "Q2 aligned residual", "Q2 terminal add",
       )},
}
FOURFOLD_STATUSES = {FOURFOLD_PASS} | {
    "fourfold-refusal:" + ",".join(fields)
    for count in range(1, len(FOURFOLD_FIELDS) + 1)
    for fields in combinations(FOURFOLD_FIELDS, count)
}
MAX_FRAME = 4096
class _GeneratedAbort(IntEnum):
    # Reserved normal worker exits. A diagnostic never shares the report pipe.
    RESOURCE_SWAP = 70
    RESOURCE_HEADROOM = 71
    RESOURCE_OTHER = 72
    IMPORT = 73
    CONTROL_MISMATCH = 74
    OTHER = 75
    NEGATIVE_CONTROL = 76
    ATTENTION_CONTROL = 77
    COMBINED_CONTROL = 78
    RESOURCE_SUPERVISOR = 79
    FINAL_PEAK = 81


GENERATED_ABORTS = {code: code.name.lower().replace("_", "-") for code in _GeneratedAbort}
GIB = 1 << 30
TRAINED_RSS_BASIS = 632_799_232
TRAINED_STAGING = 32 << 20


def _no_roles(event, args):
    if (event in {"socket.__new__", "subprocess.Popen", "os.system", "os.fork", "os.forkpty",
                  "os.exec", "os.posix_spawn"}
            or event.startswith("os.spawn")):
        raise RuntimeError("worker is local CPU-only")


def _require(condition):
    if not condition:
        raise ValueError("invalid six-row observer result")


def _count(values, count):
    _require(type(values) in (list, tuple) and len(values) == count)
    return values


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value))
    return value


def _interval(values):
    low, high = map(_number, _count(values, 2))
    _require(low <= high)
    return low, high


def _inside(box, low, high):
    return low <= box[0] <= box[1] <= high


def _completed_status(rows):
    if any(Fraction(lo) >= RADIUS for lo, _, _ in rows):
        return "deterministic-deficit"
    if all(slack > 0 for _, _, slack in rows):
        return "deterministic-slack"
    return "deficit-unresolved"


def _published_slack(upper, slack):
    # Upstream rounds its exact upper bound up and remaining slack down.
    # The predecessor bounds that exact upper from below; use it only to
    # reject implausible private input, never to certify published slack.
    predecessor = max(0.0, math.nextafter(upper, -math.inf))
    _require(Fraction(slack) <= RADIUS - Fraction(predecessor))
    cap = RADIUS - Fraction(upper)
    if Fraction(slack) <= cap:
        return slack
    rounded = float(cap)
    return math.nextafter(rounded, -math.inf) if Fraction(rounded) > cap else rounded


def _project(report):
    status = report["status"]
    if status in COEFFICIENT_REFUSALS.values():
        return {"status": status}
    _require(status in DOMAIN_REFUSALS | COMPLETE and report["tower_path"] == PROFILE
             and report["bootstrap"] is False and (report["special_towers"], report["scale_bits"]) == (20, 42))
    energy = [_interval(box) for box in _count(report["scaled_energy"], 6)]
    _require(all(lo > 0 for lo, _ in energy))
    phases = _count(report["phases"], 3)
    for phase, shape in zip(phases, PHASES, strict=True):
        _require((phase["prefix"], phase["rows"]) == shape)
    if status == "input-energy-refusal":
        positions = report["positions"]
        _require(type(positions) is list and bool(positions)
                 and all(type(p) is int and p in POSITIONS for p in positions)
                 and positions == sorted(set(positions))
                 and all(not _inside(energy[p], 0.5, 2) or energy[p][0] == 0.5 or energy[p][1] == 2
                         for p in positions))
        return {"status": status}
    _require(all(_inside(box, 0.5, 2) for box in energy))
    if status in DOMAIN_REFUSALS:
        _require(type(report["phase"]) is int and report["phase"] in range(3))
        if status == "rms-coordinate-unresolved":
            _require(not _inside(_interval(report["coordinate"]), -1, 1))
        else:
            _require(type(report["head"]) is int and report["head"] in range(2))
            if status == "centered-range-refusal":
                _require(not _inside(_interval(report["scaled_centered"]), -9, 13))
            else:
                bounds = report["denominator_bounds"]
                _require(type(bounds) is list and 1 <= len(bounds) <= 3)
                low = [_interval(box)[0] for box in bounds]
                _require(all(x > 0 for x in low[:-1]) and low[-1] <= 0)
        return {"status": status}
    public_phases = []
    for phase in phases:
        heads = [{"centered": head["centered_scores"], "denominators": head["denominators"]}
                 for head in _count(phase["heads"], 2)]
        public_phases.append({"rms_coordinate": phase["rms_coordinate"], "heads": heads})
    rows = []
    for position, row in enumerate(_count(report["rows"], 6)):
        _require(type(row["position"]) is int and row["position"] == position)
        lo, hi = _interval((row["l2_lower"], row["l2_upper"]))
        _require(lo >= 0)
        rows.append((lo, hi, _number(row["remaining_slack"])))
    _require(status == _completed_status(rows))
    rows = [(lo, hi, _published_slack(hi, slack)) for lo, hi, slack in rows]
    projected = {"status": _completed_status(rows), "scaled_energy": energy, "phases": public_phases,
                 "l2": [row[:2] for row in rows], "slack_lower": [row[2] for row in rows]}
    _validate_public(projected)
    return projected


def _validate_public(result):
    status = result["status"]
    if status in DOMAIN_REFUSALS or status in COEFFICIENT_REFUSALS.values():
        _require(set(result) == {"status"})
        return
    _require(status in COMPLETE and set(result) == {"status", "scaled_energy", "phases", "l2", "slack_lower"})
    _require(all(_inside(_interval(box), 0.5, 2) for box in _count(result["scaled_energy"], 6)))
    for phase in _count(result["phases"], 3):
        _require(set(phase) == {"rms_coordinate", "heads"}
                 and _inside(_interval(phase["rms_coordinate"]), -1, 1))
        for head in _count(phase["heads"], 2):
            _require(set(head) == {"centered", "denominators"} and _inside(_interval(head["centered"]), -9, 13)
                     and all(_interval(box)[0] > 0 for box in _count(head["denominators"], 3)))
    rows = []
    for box, slack in zip(_count(result["l2"], 6), _count(result["slack_lower"], 6), strict=True):
        lo, hi = _interval(box)
        slack = _number(slack)
        _require(lo >= 0 and Fraction(slack) <= RADIUS - Fraction(hi))
        rows.append((lo, hi, slack))
    _require(status == _completed_status(rows))


def _encode(result):
    frame = (json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    _require(len(frame) <= MAX_FRAME)
    return frame


class _CoefficientRefusal(Exception):
    pass


def _candidate_call(operation, *args):
    try:
        return operation(*args)
    except ValueError as error:
        if (type(error) is ValueError and len(error.args) == 1 and type(error.args[0]) is str
                and error.args[0] in COEFFICIENT_REFUSALS):
            raise _CoefficientRefusal(COEFFICIENT_REFUSALS[error.args[0]]) from error
        raise


def _fourfold_fit(candidate, plan):
    """Check the four post-serialization limits applied by the Mode 8 evaluator."""
    np = candidate.np
    suffix = plan.tail_plan.suffix
    _, offset = candidate._records(suffix, 0, candidate.SILU_RECORDS)
    shape = (candidate.WIDTH, candidate.WIDTH)
    _, up, down = np.frombuffer(suffix, dtype="<f8", offset=offset).reshape(3, *shape)
    output = np.frombuffer(plan.output, dtype="<f8").reshape(shape)
    skips = [np.frombuffer(phase[4], dtype="<f8").reshape(candidate.SLOTS) for phase in _count(plan.phases, 3)]
    failed = []
    for label, arrays, cap in (("o", [output], 2**-12), ("skip", skips, 1 / 16),
                               ("up", [up], 1 / 8), ("folded-down", [down], 1 / 16)):
        check = candidate._coefficient_limit if label == "folded-down" else candidate._q54_fourfold
        for values in arrays:
            _require(np.isfinite(values).all())
            try:
                check(values, cap, label)
            except ValueError as error:
                if error.args != (f"fixed-tail {label} coefficient outside profile",):
                    raise
                if label not in failed:
                    failed.append(label)
    return "fourfold-refusal:" + ",".join(failed) if failed else FOURFOLD_PASS


def _fit_report(result):
    _require(set(result) == {"status"} and result["status"] in FOURFOLD_STATUSES)
    return result


def _delayed_report(result, *, semantic=False, rms_envelope=False, qkv_envelope=False):
    if result["status"] != DELAYED_PASS:
        status = result["status"]
        _require(set(result) == {"status"} and (status in DELAYED_REFUSALS.values()
                                               or (semantic and status in SEMANTIC_REFUSALS.values())))
        return result
    fields = {"status", "checked_residual_rows", "checked_terminal_slots",
              "residual_l2_upper_max", "rms_row_relative_l2_max", "mlp_all_slot_abs_error_max"}
    envelope_fields = RMS_ENVELOPE_FIELDS if rms_envelope else ()
    if qkv_envelope:
        envelope_fields += QKV_ENVELOPE_FIELDS
    _require(set(result) == fields.union(envelope_fields))
    for name, count in (("checked_residual_rows", 6), ("checked_terminal_slots", 24576)):
        _require(type(result[name]) is int and result[name] == count)
    _require(0 <= Fraction(_number(result["residual_l2_upper_max"])) < RADIUS
             and 0 <= _number(result["rms_row_relative_l2_max"]) <= 1e-7
             and 0 <= _number(result["mlp_all_slot_abs_error_max"]) <= 5e-5)
    # Comparison supplies upward-rounded bounds in 1e-15 units.
    _require(all(type(result[name]) is int and 1 <= result[name] <= 2**63 - 1 for name in envelope_fields))
    if qkv_envelope:
        # These aggregate estimates are diagnostic even when they exceed pilot limits.
        _require(result["conditional_v_floor_e15"] <= result["conditional_v_error_e15"]
                 <= result["conditional_kv_error_e15"]
                 and result["clear_v_extent_e15"] <= result["clear_kv_extent_e15"])
    return result


def _observe(resources, deadline, issue, source, candidate, *,
             fourfold_fit=False, delayed=None, semantic=False, rms_envelope=False, qkv_envelope=False):
    resources.observe(launch=True)
    resources.remaining(deadline)
    issued = issue()
    binding = source.FixedTailSource(TOKENS, POSITIONS, PHASES, source.descriptor_operand_digest(issued))
    skip = issued[0][:, :128].copy(order="C")
    if delayed is not None:
        # The comparison owns the one bound copy shared by both replay orders.
        resources.check()
        try:
            result = delayed(issued, binding, skip, check_work=resources.check)
        except ValueError as error:
            if type(error) is not ValueError or len(error.args) != 1 or type(error.args[0]) is not str:
                raise
            status = DELAYED_REFUSALS.get(error.args[0])
            if status is None and semantic:
                status = SEMANTIC_REFUSALS.get(error.args[0])
            if status is None:
                raise
            result = {"status": status}
        resources.check()
        resources.remaining(deadline)
        return _delayed_report(result, semantic=semantic, rms_envelope=rms_envelope, qkv_envelope=qkv_envelope)
    staged = (*source._bind(issued, binding), 1e-6, 1e6)
    del issued
    resources.check()
    if fourfold_fit:
        plan = candidate._candidate(staged, binding, skip, tail_profile=candidate.TailProfile.CONTINUATION_PRE64,
                                    check_work=resources.check)
        result = _fourfold_fit(candidate, plan)
        resources.check()
        resources.remaining(deadline)
        return {"status": result}
    try:
        wire = _candidate_call(candidate.serialize_candidate, staged, binding, skip)
        resources.remaining(deadline)
        resources.check()
        result = _candidate_call(candidate.discriminate, staged, binding, skip, wire)
    except _CoefficientRefusal as error:
        result = {"status": error.args[0]}
    resources.check()
    resources.remaining(deadline)
    return result


# Admission arithmetic shared by the isolated parent and measuring worker.
# The worker checks it against the pinned continuation quote before use.
def _trained_peak_estimate(peak):
    subtotal = max(TRAINED_RSS_BASIS, peak) + TRAINED_STAGING
    estimate = subtotal + (subtotal + 3) // 4
    if estimate > 8 * GIB:
        raise ValueError("refresh memory estimate exceeds the 8 GiB sampled RSS cap")
    return estimate


def _validate_generated_peak(peak):
    _require(type(peak) is int and 0 < peak <= 8 * GIB)
    _trained_peak_estimate(peak)


def _quote(continuation, peak):
    # This observer runs the six-row plan in one process. Keep the shared
    # CPU quote's full shard cache and host reserve; only raise its RSS basis.
    quote = continuation.trained_continuation_quote(live=False)
    estimate = _trained_peak_estimate(peak)
    _require(quote["rss_basis_bytes"] == TRAINED_RSS_BASIS
             and quote["payload_allowance_bytes"] == TRAINED_STAGING
             and quote["host_reserve_bytes"] >= GIB
             and quote["checkpoint_cache_bytes"] == continuation.CHECKPOINT_BYTES + continuation.CHECKPOINT_CONFIG_LIMIT
             and continuation.REFRESH_RSS_CAP == 8 * GIB)
    measured = continuation.refresh_memory_quote(max(TRAINED_RSS_BASIS, peak), TRAINED_STAGING)
    _require(measured["estimated_peak_bytes"] == estimate)
    quote["rss_basis_bytes"] = measured["rss_basis_bytes"]
    quote["estimated_peak_bytes"] = estimate
    quote["launch_available_bytes"] = max(quote["launch_available_bytes"],
                                          quote["host_reserve_bytes"] + estimate + quote["checkpoint_cache_bytes"])
    return quote


def _generated_operands(candidate, np, seed):
    operands, _, _ = candidate.generated_control()
    if seed == 643:
        bits = np.random.default_rng(643).integers(0, 2, (6, candidate.HIDDEN))
        embeddings = np.copysign((15 + bits) / 1024, operands[0]).astype(np.float32)
        operands = (embeddings, *operands[1:])
    return operands


class _PhaseFailure(ValueError):
    def __init__(self, code):
        super().__init__("invalid six-row observer result")
        self.code = code


class _StickyResourceFailure(RuntimeError):
    pass


def _generated_abort_code(error):
    policy = sys.modules.get("pllm.runtime.benchmark_resources")
    memory = sys.modules.get("pllm.runtime.benchmark_memory")
    memory_error = getattr(memory, "BenchmarkMemoryError", None)
    if type(error) is getattr(policy, "ResourcePolicyViolation", None):
        cause = error.__cause__
        if (error.args == ("resource operation/shared terminal deadline expired",)
                or isinstance(cause, (TimeoutError, InterruptedError))):
            return 1
        if type(cause) is not memory_error:
            return _GeneratedAbort.RESOURCE_OTHER
        error = cause
    if type(error) is memory_error:
        if error.args == ("resource policy swap growth violated",):
            return _GeneratedAbort.RESOURCE_SWAP
        if error.args == ("resource policy available floor violated",):
            return _GeneratedAbort.RESOURCE_HEADROOM
        return _GeneratedAbort.RESOURCE_OTHER
    if isinstance(error, (TimeoutError, InterruptedError)):
        return 1
    if isinstance(error, ImportError):
        return _GeneratedAbort.IMPORT
    if isinstance(error, _PhaseFailure):
        return error.code
    if isinstance(error, _StickyResourceFailure):
        return _GeneratedAbort.RESOURCE_SUPERVISOR
    if isinstance(error, MemoryError):
        return _GeneratedAbort.RESOURCE_OTHER
    return _GeneratedAbort.OTHER


def _run_worker(args, deadline):
    import numpy as np
    from examples.benchmarks import openfhe_ckks_continuation as continuation
    from examples.benchmarks import openfhe_fixed_tail_source as source
    from examples.benchmarks import openfhe_fixed_upstream as candidate
    from examples.benchmarks.openfhe_six_row_comparison import compare_delayed_clear
    from pllm.runtime import benchmark_resources, host_swap

    if args.binding_only:
        host_swap.validate_observation(host_swap.host_snapshot())
        return _encode({"status": BINDING})
    checkpoint = args.checkpoint
    quote = _quote(continuation, args.generated_peak_bytes or 0)
    scope = None
    phase = _GeneratedAbort.CONTROL_MISMATCH

    def replay(resources):
        nonlocal phase
        if args.delayed_clear or args.fourfold_fit:
            delayed = compare_delayed_clear if args.delayed_clear else None
            if checkpoint is None:
                phase = _GeneratedAbort.NEGATIVE_CONTROL
                negative = _observe(resources, deadline, lambda: _generated_operands(candidate, np, 643),
                                    source, candidate, fourfold_fit=args.fourfold_fit, delayed=delayed)
                _require(negative == {"status": "delayed-clear:rms-output-refusal" if args.delayed_clear
                                      else "fourfold-refusal:o"})

            if args.refined_attention:
                delayed = partial(delayed, refined=True)

            def issue():
                if checkpoint is not None:
                    return continuation._trained_weights(checkpoint, resources)
                if args.refined_attention:
                    # Reuse the negative control's seed for each refinement.
                    return _generated_operands(candidate, np, 643)
                return candidate._generated_composition_operands()[0]

            attention_only = None
            if args.refined_input_rms:
                if checkpoint is None:
                    phase = _GeneratedAbort.ATTENTION_CONTROL
                    attention_only = _observe(resources, deadline, issue, source, candidate, delayed=delayed)
                    _require(attention_only["status"] == DELAYED_PASS)
                delayed = partial(delayed, refined_rms=True)
                if args.rms_rescale is not None:
                    delayed = partial(delayed, rms_rescale=args.rms_rescale)
                if args.rms_envelope:
                    delayed = partial(delayed, rms_envelope=True)
                if args.qkv_envelope:
                    delayed = partial(delayed, qkv_envelope=True)
            phase = (_GeneratedAbort.COMBINED_CONTROL if args.refined_input_rms else
                     _GeneratedAbort.ATTENTION_CONTROL if args.refined_attention else _GeneratedAbort.CONTROL_MISMATCH)
            result = _observe(resources, deadline, issue, source, candidate,
                               fourfold_fit=args.fourfold_fit, delayed=delayed, semantic=args.refined_input_rms,
                               rms_envelope=args.rms_envelope, qkv_envelope=args.qkv_envelope)
            if checkpoint is None:
                _require(result["status"] == (DELAYED_PASS if args.delayed_clear else FOURFOLD_PASS))
                if attention_only is not None:
                    for metric in ("residual_l2_upper_max", "rms_row_relative_l2_max"):
                        _require(result[metric] < attention_only[metric])
            return result
        if checkpoint is not None:
            return _observe(resources, deadline, lambda: continuation._trained_weights(checkpoint, resources),
                            source, candidate)
        phase = _GeneratedAbort.NEGATIVE_CONTROL
        early = _observe(resources, deadline, lambda: _generated_operands(candidate, np, 642),
                          source, candidate)
        _require(_project(early) == {"status": "input-energy-refusal"} and early["positions"] == list(POSITIONS))
        phase = _GeneratedAbort.CONTROL_MISMATCH
        complete = _observe(resources, deadline, lambda: _generated_operands(candidate, np, 643),
                            source, candidate)
        _require(complete["status"] == "deterministic-slack"
                 and math.isclose(max(row["l2_upper"] for row in complete["rows"]),
                                  9.140600058213551e-8, rel_tol=0, abs_tol=1e-14))
        return complete

    def measure(resources):
        nonlocal scope
        scope = resources
        try:
            return replay(resources)
        except (ValueError, ArithmeticError) as error:
            if args.generated:
                raise _PhaseFailure(phase) from error
            raise

    def project(result):
        if args.delayed_clear:
            return _delayed_report({key: value for key, value in result.items()
                                    if key not in ("resource_quote", "resource_policy")},
                                   semantic=args.refined_input_rms, rms_envelope=args.rms_envelope,
                                   qkv_envelope=args.qkv_envelope)
        if args.fourfold_fit:
            return _fit_report({"status": result["status"]})
        return _project(result)

    try:
        staged = continuation.supervise_ckks_control(
            measure, quote, stage_report=lambda result: _encode(project(result)), deadline=deadline,
        )
    except Exception as error:
        if args.generated and scope is not None:
            if (type(error) is benchmark_resources.ResourcePolicyViolation and error.__cause__ is None
                    and scope.first_failure is not None and error is not scope.local_error
                    and _generated_abort_code(error) != 1):
                # A sticky supervisor failure can summarize multiple events.
                # Do not infer a subtype from its formatted diagnostics.
                raise _StickyResourceFailure from error
        raise
    if args.generated:
        try:
            # Darwin ru_maxrss is bytes, including startup and inter-sample peaks.
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            _validate_generated_peak(peak)
        except Exception as error:
            if _generated_abort_code(error) != 1:
                raise _PhaseFailure(_GeneratedAbort.FINAL_PEAK) from error
            raise
        return _encode({"report": json.loads(staged), "generated_peak_bytes": peak})
    return staged


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("observer deadline")
    return remaining


def _absent_group(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _reap(pid, deadline, check_cancelled):
    while True:
        check_cancelled()
        budget = min(0.1, _remaining(deadline))
        waited, status = os.waitpid(pid, os.WNOHANG)
        if waited == pid:
            return status
        time.sleep(budget)


class _UnresolvedRetirement(RuntimeError):
    pass


class _WorkerAbort(RuntimeError):
    pass


def _kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _retry_retirement(operation, deadline):
    while True:
        _remaining(deadline)
        try:
            return operation()
        except ChildProcessError:
            # A missing waitable child cannot anchor another attempt.
            raise
        except OSError:
            time.sleep(min(0.1, _remaining(deadline)))


def _retire(pid, anchored):
    try:
        try:
            if anchored:
                deadline = time.monotonic() + 5
                # Keep the unreaped leader as group identity through all signal
                # attempts. Never signal again after attempting to reap it.
                try:
                    _retry_retirement(lambda: _kill_group(pid), deadline)
                    _retry_retirement(lambda: _reap(pid, deadline, lambda: None), deadline)
                except TimeoutError:
                    # Collect an already exited leader if possible without
                    # extending the exhausted cleanup budget.
                    os.waitpid(pid, os.WNOHANG)
                    raise
        finally:
            # Probing does not signal a potentially reused group ID.
            deadline = time.monotonic() + 5
            while not _retry_retirement(lambda: _absent_group(pid), deadline):
                time.sleep(min(0.1, _remaining(deadline)))
    except OSError as error:
        raise _UnresolvedRetirement("worker retirement unresolved") from error


def _spawn_actions(read_fd, write_fd):
    _require(min(read_fd, write_fd) > 2)
    actions = [
        (os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
        (os.POSIX_SPAWN_DUP2, write_fd, 1),
        (os.POSIX_SPAWN_OPEN, 2, os.devnull, os.O_WRONLY, 0),
        (os.POSIX_SPAWN_CLOSE, read_fd),
        (os.POSIX_SPAWN_CLOSE, write_fd),
    ]
    # The isolated single-threaded launcher has no competing FD allocations.
    # Preserve close_fds=True for any inherited descriptors from its caller.
    for entry in os.listdir("/dev/fd"):
        fd = int(entry)
        if fd <= 2 or fd in (read_fd, write_fd):
            continue
        try:
            inheritable = os.get_inheritable(fd)
        except OSError as error:
            if error.errno != errno.EBADF:  # Directory enumeration's own FD.
                raise
        else:
            if inheritable:
                actions.append((os.POSIX_SPAWN_CLOSE, fd))
    return actions


def _collect(command, deadline, check_cancelled):
    def wait_budget():
        check_cancelled()
        return min(0.1, _remaining(deadline))

    check_cancelled()
    read_fd, write_fd = os.pipe()
    pid = None
    anchored = True
    retired = False
    try:
        try:
            actions = _spawn_actions(read_fd, write_fd)
            check_cancelled()
            # One spawn operation sets up the session and child descriptors.
            # Adopt its PID before closing any parent descriptor or arming I/O.
            pid = os.posix_spawn(command[0], command, ENV, setsid=True, file_actions=actions)
        finally:
            os.close(write_fd)
        data = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(read_fd, selectors.EVENT_READ)
            while True:
                if not selector.select(wait_budget()):
                    continue
                chunk = os.read(read_fd, MAX_FRAME + 1 - len(data))
                if not chunk:
                    break
                data.extend(chunk)
                _require(len(data) <= MAX_FRAME)
        try:
            status = _reap(pid, deadline, check_cancelled)
        except ChildProcessError:
            # No waitable child: fail closed and do not signal an unanchored PID.
            anchored = False
            raise
        anchored = False
        _require(_absent_group(pid))
        retired = True
        check_cancelled()
        if not data and os.WIFEXITED(status):
            code = os.WEXITSTATUS(status)
            if code in GENERATED_ABORTS:
                _remaining(deadline)
                raise _WorkerAbort(code)
        _require(status == 0)
        _require(data.endswith(b"\n") and data.count(b"\n") == 1)
        result = json.loads(data)
        _require(_encode(result) == data)
        _remaining(deadline)
        return result
    finally:
        try:
            if pid is not None and not retired:
                _retire(pid, anchored)
        finally:
            os.close(read_fd)


class _PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "six-row observer invocation refused\n")


def main(*, worker_deadline=None):
    parser = _PrivateParser(description=__doc__)
    parser.add_argument("--generated-peak-bytes", type=int)
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--fourfold-fit", action="store_true")
    check.add_argument("--delayed-clear", action="store_true")
    parser.add_argument("--refined-attention", action="store_true")
    parser.add_argument("--refined-input-rms", action="store_true")
    parser.add_argument("--rms-rescale", type=int, choices=(4,), help="opt into K4 for combined delayed clear replay")
    parser.add_argument("--rms-envelope", action="store_true", help="report conditional RMS bounds with explicit K4")
    parser.add_argument("--qkv-envelope", action="store_true",
                        help="report aggregate conditional QKV diagnostics (requires --rms-envelope)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binding-only", action="store_true")
    mode.add_argument("--generated", action="store_true")
    mode.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.refined_attention and not args.delayed_clear:
        parser.error("refined attention requires delayed clear replay")
    if args.refined_input_rms and not args.refined_attention:
        parser.error("refined input RMS requires refined attention")
    if args.rms_rescale is not None and not args.refined_input_rms:
        parser.error("RMS rescale requires refined input RMS")
    if args.rms_envelope and args.rms_rescale != 4:
        parser.error("RMS envelope requires explicit RMS rescale 4")
    if args.qkv_envelope and not args.rms_envelope:
        parser.error("QKV envelope requires RMS envelope")
    if args.binding_only and (args.fourfold_fit or args.delayed_clear):
        parser.error("comparison requires operands")
    if args.checkpoint is not None:
        if (not args.checkpoint.is_absolute() or args.generated_peak_bytes is None
                or not 0 < args.generated_peak_bytes <= 8 * GIB):
            parser.error("trained run requires an absolute snapshot and approved generated peak")
    elif args.generated_peak_bytes is not None:
        parser.error("peak is only an input on the trained route")

    abort_code = 1
    abort_message = "six-row observer aborted; no authorized result\n"
    try:
        if worker_deadline is not None:
            # Worker stdout is a private pipe in an isolated session. Only
            # the outer invocation owns release to its caller.
            _require(os.getsid(0) == os.getpid() and stat.S_ISFIFO(os.fstat(1).st_mode)
                     and math.isfinite(worker_deadline))
            _remaining(worker_deadline)
            try:
                sys.addaudithook(_no_roles)
                frame = _run_worker(args, worker_deadline)
            except Exception as error:
                if args.generated:
                    _remaining(worker_deadline)
                    abort_code = _generated_abort_code(error)
                raise
            _remaining(worker_deadline)
            sys.stdout.buffer.write(frame)
            sys.stdout.buffer.flush()
            return
        checkout = Path(__file__).resolve(strict=True).parents[2]
        # Signals record intent without unwinding spawn before PID adoption or
        # interrupting group kill/wait during retirement.
        cancelled = False

        def cancel(signum, frame):
            nonlocal cancelled
            cancelled = True

        def check_cancelled():
            if cancelled:
                raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, cancel)
        signal.signal(signal.SIGINT, cancel)
        started = time.monotonic()
        try:
            result = _collect([sys.executable, *FLAGS, "-c", WORKER_ENTRY, str(started + 285),
                               str(checkout), *sys.argv[1:]], started + 290, check_cancelled)
        except _WorkerAbort as error:
            check_cancelled()
            _remaining(started + 290)
            if args.generated:
                category = GENERATED_ABORTS[error.args[0]]
                abort_message = f"six-row observer aborted; generated worker failure: {category}; no authorized result\n"
            raise
        peak = None
        if args.generated:
            _require(set(result) == {"report", "generated_peak_bytes"})
            peak = result["generated_peak_bytes"]
            _validate_generated_peak(peak)
            result = result["report"]
            expected = FOURFOLD_PASS if args.fourfold_fit else "deterministic-slack"
            _require(result["status"] == (DELAYED_PASS if args.delayed_clear else expected))
        elif args.binding_only:
            _require(result == {"status": BINDING})
        if args.delayed_clear:
            _delayed_report(result, semantic=args.refined_input_rms, rms_envelope=args.rms_envelope,
                            qkv_envelope=args.qkv_envelope)
        elif args.fourfold_fit:
            _fit_report(result)
        elif not args.binding_only:
            _validate_public(result)
        frame = _encode(result)
        check_cancelled()
        _remaining(started + 300)
        if peak is not None:
            print(f"generated worker peak RSS bytes: {peak}", file=sys.stderr, flush=True)
            _remaining(started + 300)
        check_cancelled()
        sys.stdout.buffer.write(frame)
        sys.stdout.buffer.flush()
    except _UnresolvedRetirement:
        parser.exit(1, "six-row observer aborted; worker retirement unresolved; no authorized result\n")
    except BaseException:
        parser.exit(abort_code, abort_message)


if __name__ == "__main__":
    main()
