"""Conditional CPU backing replay for the three-phase Q54 joint candidate.

Audit baseline: e6ed2b1a provider_probe.cpp (evaluate_modeled_attention,
accumulate_dense_projection, GeneratedQ54TailInput, evaluate_mlp_delta), and
eval_key_ingress.cpp (one-use custody and private ReplySpool). At that revision
the modeled route stops before tail and supports neither delayed score nor the
Q28 reciprocal fork. This replay joins the existing hypothetical head model
to the audited caller lifetimes and the existing nine-frame disk proposal.

Counts cover explicit coefficient arrays, slot/codec buffers, modeled stock
HYBRID scratch, key transitions, and the persistent RMS audit. The stock switch,
alignment and drop decompositions are conditional backing estimates. Encoder,
FFT/NTT, allocator, parser/library metadata, initial key ingress, client/OS
memory and native RSS are outside the census. The replay checks separate
reservations from the pinned generated quote. No native fit is inferred.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import zip_longest
from struct import unpack_from

import numpy as np

from examples.benchmarks import openfhe_fixed_tail as plan_tail
from examples.benchmarks import openfhe_q54_measurement as measurement
from examples.benchmarks import openfhe_q54_measurement_repack as repack
from examples.benchmarks import openfhe_q54_measurement_rms as rms

U = measurement.upstream
LIMB = measurement.LIMB_BYTES
BABIES = 8
STRIDE = 32
MLP_KEYS = frozenset({0, 32, 64, 256, 512, 2048})
KEY_STAGES = (rms.NORM_KEYS, repack.QKV_KEYS, repack.REPACK_KEYS, repack.ATTENTION_KEYS, MLP_KEYS)
JOINT = dict(split=True, q28=True, strict_drop=True, delayed_score=True, joint=True)


@dataclass(frozen=True)
class _Program:
    records: tuple
    output: int


def _inputs():
    candidate = U._checked_generated_candidate(*U._generated_composition_operands())
    plan = candidate.tail_plan
    # Apply the same audited fourfold transform before inspecting the tables.
    norms = tuple(_Program(tuple(plan_tail._q54_fourfold_rms(U._audit_packed_wire(wire, "tail RMS"))), 10)
                  for wire, _ in plan.rms)
    records, end = U._records(plan.suffix, 0, plan_tail.SILU_RECORDS)
    width = U.SLOTS // STRIDE
    output = np.frombuffer(candidate.output, "<f8").reshape(2, U.FEATURES, width)
    output = plan_tail._q54_fourfold(output, 2**-12, "O").any(axis=2)
    tables = np.frombuffer(plan.suffix, "<f8", offset=end).reshape(3, width, width)
    mlp = np.array([table.any(axis=1) for table in plan_tail._q54_fourfold_mlp_tables(tables)])
    return norms, _Program(tuple(records), 4), output, mlp, candidate


class _Phase(repack._Phase):
    def __init__(self, trace, phase):
        super().__init__(trace, phase, None)
        self.keys = frozenset()

    def stage_keys(self, name, desired, owners=()):
        self.replace_keys(name, self.keys, desired, tuple(backing for owner in owners for backing in owner.ids))
        self.keys = desired

    def imported(self, name, q, *, codec=False):
        self.site(name, (q,))
        workspace = (self.trace.add("other", repack.CODEC_BYTES),) if codec else ()
        pair = self.pair(q, 1)
        self.trace.retire(*workspace)
        return self.publish(pair)

    def rotation(self, name, value, shift):
        if shift not in self.keys:
            raise ValueError(f"uninstalled rotation in {name}: {shift}")
        state = (value.towers, value.degree)
        self.site(name, state, rotation=shift)
        self.trace.use(value.ids)
        ids = rms._stock_switch(self.trace, value.towers, self.phase, rotate=True, step=self.step,
                                prefix=f"{name}_", state=state, rotation=shift)
        return self.publish(repack._Pair(ids[::2], ids[1::2], *state))

    def operation(self, name, op, *operands, encoding=False, consume=()):
        """Keep operands through result construction, drop, then last use."""
        trace = self.trace
        q = min(owner.towers for owner in operands)
        drop = op in {"multiply", "multiply_slots"}
        self.site(name, tuple(value.towers for value in operands))
        for owner in operands:
            trace.use(owner.ids)
        align = excess = ()
        if len(operands) == 2 and operands[0].towers != operands[1].towers:
            if op == "multiply":
                # Charge full clones before shortening the aligned operands.
                align = (trace.add("alignment", 4 * q * LIMB),)
                excess = (trace.add("alignment_tail", 2 * (sum(x.towers for x in operands) - 2 * q) * LIMB),)
            else:
                left_excess = 2 * (operands[0].towers - q) * LIMB
                if left_excess:
                    excess = (trace.add("add_left_tail", left_excess),)
                align += (trace.add("alignment", 2 * operands[1].towers * LIMB),)
            trace.retire(trace.add("drop", LIMB))
        if op == "multiply":
            trace.retire(*excess)
            excess = ()
        plain = (trace.add("encoding", q * LIMB),) if encoding else ()
        result = self.pair(q, 2 if drop else operands[0].degree,
                           "product_pair" if op == "multiply" else "operation_pair")
        if op == "multiply":
            if 0 not in self.keys:
                raise ValueError("missing relinearization key")
            third = trace.add("product", q * LIMB)
            trace.retire(*align)
            switched = rms._stock_switch(trace, q, self.phase, step=self.step, prefix=f"{name}_",
                                         state=(q, 2))
            trace.retire(third, *switched)
        else:
            trace.retire(*plain, *align, *excess)
        # The standalone gated product releases activation and up after
        # EvalMult returns and before the caller's drop. Packed SSA drops
        # first and retires its operands below in packed().
        for owner in consume:
            trace.retire(*owner.ids)
        if drop:
            return self.drop_one(name, result)
        return self.publish(result)

    def drop_one(self, name, value):
        self.site(f"{name}_drop", (value.towers, value.degree))
        for tail in value.tails:
            self.trace.use((tail,))
            self.trace.retire(self.trace.add("drop", LIMB), tail)
        body = repack._Pair(value.body, (), value.towers - 1, 1)
        return self.publish(body)

    def dense(self, name, source, active, *, tile=None, consume=False):
        trace = self.trace
        q = source.towers
        babies = [source]
        for _ in range(1, BABIES):
            babies.append(self.rotation(f"{name}_baby", babies[-1], STRIDE))
        self.site(f"{name}_slots", (q,))
        slots = trace.add("qkv_slots", U.SLOTS * 8)
        total = None
        for giant in reversed(range(len(active) // BABIES)):
            if total is not None:
                rotated = self.rotation(f"{name}_giant", total, STRIDE * BABIES)
                trace.retire(*total.ids)
                total = rotated
            for baby, enabled in enumerate(active[giant * BABIES:(giant + 1) * BABIES]):
                if not enabled:
                    continue
                self.site(f"{name}_term", (q,))
                trace.use(babies[baby].ids)
                plain = trace.add("encoding", q * LIMB)
                term = self.publish(self.pair(q, 2))
                if total is None:
                    total = term
                else:
                    previous = total
                    total = self.operation(f"{name}_sum", "add", previous, term)
                    trace.retire(*previous.ids, *term.ids)
                trace.retire(plain)
        if total is None:
            raise ValueError("pinned dense projection has no active diagonals")
        # Dense sum is already published. Its existing limbs survive the
        # in-place drop; there is no new Q(q-1) coefficient backing.
        self.site(f"{name}_drop", (q, 2))
        for tail in total.tails:
            trace.use((tail,))
            trace.retire(trace.add("drop", LIMB), tail)
        total = repack._Pair(total.body, (), q - 1, 1)
        if tile is not None:
            old, new = tile, total
            total = self.operation(f"{name}_tile_add", "add", old, new)
            trace.retire(*old.ids, *new.ids)
        self.site(f"{name}_return", (total.towers,))
        trace.retire(slots, *(backing for baby in babies[1:] for backing in baby.ids))
        if consume:
            trace.retire(*source.ids)
        return total

    def packed(self, name, source, program, *, initializer_list=False):
        records = [unpack_from("<HHH", record) for record in program.records]
        deps = [(left, rhs) if op in (0, 1) else (left,) for op, left, rhs in records]
        uses = Counter(index for operands in deps for index in operands)
        self.site(f"{name}_enter", (source.towers, len(records)))
        # Copy of uint32_t uses and reserved shared_ptr vector (64-bit ABI).
        ledger = self.trace.add("other", (len(records) + 1) * (4 + 16))
        values = {0: source}
        operations = ("add", "multiply", "scalar", "multiply_slots", "negate", "rotate", "add_slots")
        for index, ((op, _, rhs), operands) in enumerate(zip(records, deps, strict=True), 1):
            stage = f"{name}_{operations[op]}"
            inputs = tuple(values[operand] for operand in operands)
            if op == 5:
                result = inputs[0]
                for shift in U.ROTATION_CHAINS.get(rhs, (rhs,)):
                    previous = result
                    result = self.rotation(stage, previous, shift)
                    if previous is not inputs[0]:
                        self.trace.retire(*previous.ids)
            else:
                result = self.operation(stage, operations[op], *inputs, encoding=op in (3, 6))
            values[index] = result
            for operand in operands:
                uses[operand] -= 1
                if not uses[operand]:
                    retired = values.pop(operand)
                    if operand != 0 or not initializer_list:
                        self.trace.retire(*retired.ids)
        self.site(f"{name}_return", (program.output,))
        self.trace.retire(ledger)
        if initializer_list:
            # The vector copies shared_ptrs from const initializer-list elements.
            # The backing array survives through the entire call expression.
            self.trace.retire(*source.ids)
        result, = values.values()
        if result.towers != program.output:
            raise ValueError(f"wrong {name} terminal")
        return result

    def codec(self, name, value, action=None):
        self.site(name, (value.towers,))
        codec = self.trace.add("other", repack.CODEC_BYTES)
        self.trace.use(value.ids)
        if action is not None:
            self.trace.mode(action)
        self.trace.retire(codec)

    def run_tail(self, norm_program, silu, output, mlp, final):
        trace = self.trace
        # Upstream arithmetic is covered by the separate RMS and repack
        # models. Here establish each registry transition plus its handoff
        # inventory; the next stage consumes those buffers.
        self.stage_keys("norm_keys", KEY_STAGES[0])
        source = self.imported("read_request_source", U.Q, codec=True)
        trace.retire(*source.ids)
        gamma = self.imported("input_rms_handoff", 46)
        self.stage_keys("qkv_keys", KEY_STAGES[1], (gamma,))
        trace.retire(*gamma.ids)
        tiles = tuple(self.imported("qkv_handoff", U.QKV_TOWERS) for _ in range(2))
        self.stage_keys("repack_keys", KEY_STAGES[2], tiles)
        for tile in tiles:
            trace.retire(*tile.ids)
        for active, action in ((self.phase != 0, "restore_close_raw_kv"), (not final, "seal_raw_kv")):
            if active:
                self.site(action)
                trace.mode(action)

        queries = [self.imported(f"query{head}_handoff", U.SCORE_TOWERS) for head in range(2)]
        key = self.imported("score_key_handoff", U.SCORE_TOWERS)
        value = self.imported("resident_value_handoff", U.VALUE_TOWERS)
        self.stage_keys("attention_keys", KEY_STAGES[3], (*queries, key, value))
        tile = None
        for head in range(2):
            query = queries[head]
            sibling = queries[1] if head == 0 else tile
            # Join to the separate checked head trace. Resident K/V are
            # shared_ptr aliases there; the caller keeps these same IDs.
            owners = query, key, value, sibling
            self.site(f"head{head}_enter", tuple(owner.towers for owner in owners))
            for owner in owners:
                trace.use(owner.ids)
            trace.mode("joint_head")
            trace.retire(*query.ids)
            activation = self.imported(f"head{head}_handoff", U.CONTEXT_TOWERS)
            tile = self.dense(f"output{head}", activation, output[head], tile=tile, consume=True)
        self.site("retire_live_kv", (key.towers, value.towers))
        trace.retire(*key.ids, *value.ids)
        if final:
            # The disk model's zero-byte marker: repack already retired raw
            # K without sealing a new pair, and no live K/V survive here.
            trace.mode("discard_final_kv")

        skip = self.imported("read_request_skip", U.RESIDUAL_TOWERS, codec=True)
        residual = self.operation("attention_skip_add", "add", tile, skip)
        trace.retire(*tile.ids, *skip.ids)
        self.codec("seal_residual", residual, "seal_residual")
        self.stage_keys("mlp_keys", MLP_KEYS, (residual,))
        self.codec("append_borrowed_residual", residual, "append_borrowed_residual")
        norm = self.packed("tail_rms", residual, norm_program)

        gate = self.dense("gate", norm, mlp[0])
        up = self.dense("up", norm, mlp[1])
        activated = self.packed("silu", gate, silu, initializer_list=True)
        gated = self.operation("gated_product", "multiply", activated, up, consume=(activated, up))
        delta = self.dense("down", gated, mlp[2], consume=True)
        self.site("verify_sealed_residual", (residual.towers,))
        trace.retire(trace.add("other", repack.CODEC_BYTES))
        self.site("decode_sealed_residual", (residual.towers,))
        codec = trace.add("other", repack.CODEC_BYTES)
        replayed = self.pair(U.RESIDUAL_TOWERS, 1)
        trace.retire(codec)
        self.site("tail_close_residual", (replayed.towers,))
        trace.mode("tail_close_residual")
        self.publish(replayed)
        final_reply = self.operation("mlp_skip_add", "add", delta, replayed)
        trace.retire(*delta.ids, *replayed.ids)

        self.codec("append_q10", norm, "append_q10")
        trace.retire(*norm.ids)
        self.codec("append_q2", final_reply, "append_q2")
        trace.retire(*final_reply.ids)
        self.site("terminal_pair_retired")
        trace.mode("append_terminal_pair")


def _events(norms, silu, output, mlp):
    trace = rms._Trace()
    trace.site = rms.Site(0, "session_audit_begin")
    audit = trace.add("rms_audit", rms.RMS_AUDIT_BYTES)
    keys = frozenset()
    for phase, norm in enumerate(norms):
        runner = _Phase(trace, phase)
        runner.keys = keys
        runner.run_tail(norm, silu, output, mlp, phase == len(norms) - 1)
        keys = runner.keys
    runner.site("session_audit_finish")
    trace.retire(audit)
    runner.stage_keys("finish_keys", frozenset())
    for stage in ("preverify_private_reply", "replay_private_reply"):
        runner.site(stage)
        trace.retire(trace.add("other", repack.CODEC_BYTES))
    runner.site("close_reply_spool")
    trace.mode("close_reply_spool")
    runner.site("commit_reply")
    trace.mode("commit_reply")
    return tuple(trace.events)


def generated_events():
    """Deterministic model events, with backing identities preserved across moves."""
    return _events(*_inputs()[:4])


@dataclass(frozen=True)
class Peak:
    bytes: int
    site: rms.Site


@dataclass(frozen=True)
class Violation:
    category: str
    peak: Peak
    limit: int


@dataclass(frozen=True)
class Phase:
    shape: tuple[int, int]
    heads: tuple[measurement.Peaks, measurement.Peaks]
    # Coefficient diagnostics span transient scratch and published payload.
    coefficient_peaks: dict[str, Peak]
    arithmetic: Peak
    hybrid: Peak
    strict: Peak
    key_import: Peak
    installed_keys: Peak
    payload: Peak
    represented: Peak  # Same-site explicit backing, with keys and joint heads.
    ciphertext_disk_peak: int
    violations: tuple[Violation, ...]


@dataclass(frozen=True)
class Result:
    phases: tuple[Phase, ...]
    ciphertext_disk_peak: int
    final_reply_bytes: int
    disk_bytes: int
    key_read_bytes: int


class CapExceeded(ValueError):
    def __init__(self, report):
        self.report = report
        reasons = []
        for phase in report.phases:
            for violation in phase.violations:
                peak = violation.peak
                reasons.append(f"{phase.shape} {peak.site.stage} step {peak.site.step}: "
                               f"{violation.category} {peak.bytes} > {violation.limit} bytes")
            for index, head in enumerate(phase.heads):
                if head.violations:
                    reasons.append(f"{phase.shape} joint head {index}: {measurement.CapExceeded(head)}")
        super().__init__("conditional Q54 tail replay exceeds reservations: " + "; ".join(reasons))


_CIPHERTEXT = frozenset({
    "payload", "operation_pair", "product_pair", "pre_drop", "mod_down", "product",
    "alignment", "alignment_tail", "add_left_tail",
})
_DISK_EVENTS = frozenset(event for phase in U._Q54_DELAYED_SPOOL_EVENTS for event in phase)


def _stage(site):
    for name in ("output0", "output1", "tail_rms", "silu", "gate", "up", "gated_product", "down",
                 "mlp_skip_add", "attention_skip_add"):
        if site.stage == name or site.stage.startswith(name + "_"):
            return name
    return "handoff_and_codec"


def _head(phase, head):
    try:
        return measurement.reconstruct(phase, head, measurement.generated_events(phase, head, **JOINT), **JOINT)
    except measurement.CapExceeded as failure:
        return failure.report


def _collect(events, disk, limits, installed_cap):
    caps = {
        "arithmetic": limits.arithmetic,
        "hybrid": limits.shared,
        "key_import": limits.shared,
        "installed_keys": installed_cap,
        "payload": limits.live,
    }
    live = {}
    totals = Counter()
    installed = set()
    imports = 0
    disk_order = [[] for _ in U.TWO_DECODE_SHAPES]
    replies = 0
    heads = [[] for _ in U.TWO_DECODE_SHAPES]
    stages = [dict() for _ in U.TWO_DECODE_SHAPES]
    peaks = [dict() for _ in U.TWO_DECODE_SHAPES]
    violations = [dict() for _ in U.TWO_DECODE_SHAPES]
    audit_finished = False
    spool_closed = False
    committed = False
    coefficient_bytes = 0
    for event in events:
        site, action, backing = event.site, event.action, event.backing
        phase = site.ssa
        head_peak = 0
        if committed or (spool_closed and action != "commit_reply"):
            raise ValueError("wrong reply commit order")
        if not audit_finished and site.stage in {"finish_keys_retire", "preverify_private_reply", "replay_private_reply"}:
            raise ValueError("session RMS audit still live at reply retirement")
        if action == "allocate":
            live[backing] = event.kind, event.size
            totals[event.kind] += event.size
            if event.kind in _CIPHERTEXT:
                coefficient_bytes += event.size
            if event.kind == "key_import":
                imports += event.size
                if site.state[0] in installed:
                    raise ValueError("re-imported an installed key")
        elif action in {"publish", "retire"}:
            kind, size = live.pop(backing)
            totals[kind] -= size
            if kind in _CIPHERTEXT:
                coefficient_bytes -= size
            if action == "publish":
                live[backing] = "payload", size
                totals["payload"] += size
                coefficient_bytes += size
            elif kind == "key_import":
                installed.add(site.state[0])
        elif action == "use":
            if backing not in live:
                raise ValueError("use after backing retirement")
        elif action == "retire_keys":
            installed.difference_update(site.state)
        elif action == "keys_ready":
            if installed != set(site.state):
                raise ValueError("wrong loaded key set")
        elif action == "joint_head":
            head = len(heads[phase])
            boundaries = tuple(measurement.attention_boundaries(phase, head, q28=True, delayed_score=True, joint=True))
            if (site.state != (*measurement.ENTRY, U.SCORE_TOWERS if head == 0 else U.RESIDUAL_TOWERS)
                    or coefficient_bytes != 2 * sum(site.state) * LIMB
                    or dict(boundaries[-1].owners) != {
                        1: U.SCORE_TOWERS, 2: U.VALUE_TOWERS, measurement.SIBLING: site.state[-1],
                        138: U.CONTEXT_TOWERS,
                    }):
                raise ValueError("wrong joint head entry or exit ownership")
            report = _head(phase, head)
            heads[phase].append(report)
            head_peak = report.simultaneous_bytes
        elif action in _DISK_EVENTS:
            disk_order[phase].append(action)
            if action == "append_borrowed_residual":
                if installed != MLP_KEYS:
                    raise ValueError("borrowed residual requires MLP keys")
                replies += U._q54_ciphertext_frame_bytes(site.state[0])
        elif action in {"append_q10", "append_q2"}:
            replies += U._q54_ciphertext_frame_bytes(site.state[0])
        elif action == "close_reply_spool":
            if live or installed or replies != disk["ciphertext_spools"]["replies"]:
                raise ValueError("reply publication with live owners or incomplete spool")
            spool_closed = True
        elif action == "commit_reply":
            if not spool_closed:
                raise ValueError("reply commit before spool close")
            committed = True
        else:
            raise ValueError(f"unknown tail event: {action}")

        if action == "retire" and site.stage == "session_audit_finish":
            if phase != len(disk_order) - 1 or tuple(disk_order[phase]) != U._Q54_DELAYED_SPOOL_EVENTS[phase]:
                raise ValueError("session RMS audit retired before final phase completed")
            audit_finished = True
        if totals["rms_audit"] != (0 if audit_finished else rms.RMS_AUDIT_BYTES):
            raise ValueError("wrong session RMS audit lifetime")
        persistent = totals["rms_audit"] + measurement.EVENT_ARENA_BYTES
        arithmetic = persistent + sum(totals[kind] for kind in rms.ARITHMETIC)
        hybrid = sum(totals[kind] for kind in rms.HYBRID)
        key_import = totals["key_import"]
        installed_bytes = len(installed) * rms.KEY_COEFFICIENT_BYTES
        if key_import and (hybrid or arithmetic != persistent):
            raise ValueError(f"{site}: key import overlaps operation scratch")
        # Only published backings occupy the payload reservation. Unpublished
        # results, alignment clones and down temporaries stay in scratch.
        payload = totals["payload"]
        for measure, size in (
            ("arithmetic", arithmetic), ("hybrid", hybrid), ("strict", arithmetic + hybrid),
            ("key_import", key_import), ("installed_keys", installed_bytes), ("payload", payload),
            ("represented", installed_bytes + max(payload + arithmetic + hybrid + key_import, head_peak)),
        ):
            previous = peaks[phase].get(measure)
            if previous is None or size > previous.bytes:
                peak = peaks[phase][measure] = Peak(size, site)
                if measure in caps and size > caps[measure]:
                    violations[phase][measure] = Violation(measure, peak, caps[measure])
        stage = _stage(site)
        previous = stages[phase].get(stage)
        if previous is None or coefficient_bytes > previous.bytes:
            stages[phase][stage] = Peak(coefficient_bytes, site)

    if (live or any(totals.values()) or coefficient_bytes or installed or not committed or not audit_finished
            or tuple(map(tuple, disk_order)) != U._Q54_DELAYED_SPOOL_EVENTS
            or imports != disk["key_spool"]["read_bytes"]):
        raise ValueError("incomplete tail replay or disk/key cadence differs")
    report = Result(tuple(
        Phase(shape, tuple(heads[phase]), stages[phase], **peaks[phase],
              violations=tuple(violations[phase].values()),
              ciphertext_disk_peak=max(disk["ciphertext_spool_phases"][phase]["live_bytes"].values()))
        for phase, shape in enumerate(U.TWO_DECODE_SHAPES)
    ), disk["ciphertext_spool_live_peak"], replies, disk["disk_bytes"], imports)
    if any(phase.violations or any(head.violations for head in phase.heads) for phase in report.phases):
        raise CapExceeded(report)
    return report


def replay(events=None):
    """Validate optional mutated events against the pinned CPU schedule."""
    *inputs, candidate = _inputs()
    quote = U._sealed_continuation_quote(candidate)
    disk = U._delayed_attention_quote(candidate)
    expected = _events(*inputs)
    if events is not None:
        for want, got in zip_longest(expected, events):
            if got is not None:
                rms._check_event_types(got)
            if want is None or got != want:
                raise ValueError("tail owner, operation, key, or custody order differs")
    return _collect(expected, disk, rms._limits(quote), quote["evaluation_owners"]["installed_keys"])


def main():
    failure = None
    try:
        result = replay()
    except CapExceeded as error:
        failure = error
        result = error.report
    print("Conditional Q54 CPU backing census; no native allocation or fit evidence.")
    print("Input RMS/QKV/repack arithmetic excluded; joint score and Q28 are hypothetical.")
    for phase in result.phases:
        stages = ", ".join(f"{name}={peak.bytes / (2 * LIMB):g}"
                           for name, peak in phase.coefficient_peaks.items())
        heads = [(head.physical_towers, len(head.violations)) for head in phase.heads]
        print(f"{phase.shape}: head (physical towers, cap violations) {heads}; "
               f"explicit coefficient pairs ({stages}); scratch {phase.strict.bytes / LIMB:.3f} MiB combined, "
               f"{phase.arithmetic.bytes / LIMB:.3f} MiB arithmetic at {phase.arithmetic.site.stage}, "
               f"{phase.hybrid.bytes / LIMB:g} MiB HYBRID at {phase.hybrid.site.stage}; "
               f"{phase.key_import.bytes / LIMB:g} MiB exclusive key import; "
               f"{phase.installed_keys.bytes / LIMB:g} MiB installed keys; "
               f"{phase.payload.bytes / LIMB:g} MiB published payload at {phase.payload.site.stage}; "
               f"{phase.represented.bytes / LIMB:.3f} MiB represented at {phase.represented.site.stage}; "
              f"{phase.ciphertext_disk_peak} ciphertext spool bytes")
    print(f"Peak ciphertext spool {result.ciphertext_disk_peak} bytes; "
          f"nine replies {result.final_reply_bytes} bytes; "
          f"disk with artifacts {result.disk_bytes} bytes; key reads {result.key_read_bytes} bytes")
    if failure is not None:
        raise SystemExit(str(failure))
    print("Conditional replay fits its separate reservations.")


if __name__ == "__main__":
    main()
