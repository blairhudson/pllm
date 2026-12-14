"""CPU replay of the delayed Q54 repack and one-use raw KV custody proposal.

The replay follows Q54ModeledProjection and repack_modeled_attention through
entry to Attention, including stage-key replacement. The CPU run simulates
each phase even when the native caller stops after the modeled handoff.
These are conditional backing counts, not native allocation, RSS, numerical,
or admission evidence. Initial key ingress, unrelated caller state, and
allocator/NTT/encoder internals are out of scope.

The opt-in raw V prefix proposal retains Q25/2 alongside raw K44/2.
Attention gets independently rounded clones of the accumulated prefixes.

Strict charges simultaneous arithmetic plus HYBRID against 416 MiB.
Split gives HYBRID the existing 296 MiB key-import slot, which is only
available because stage replacement and arithmetic never overlap. Both
charge imports against that slot and exclude the installed key registry,
which has its own reservation.
"""

import argparse
from dataclasses import dataclass
from itertools import zip_longest

from examples.benchmarks import openfhe_q54_execution_error_repack as repack
from examples.benchmarks import openfhe_q54_measurement as measurement
from examples.benchmarks import openfhe_q54_measurement_rms as rms

U = measurement.upstream
LIMB = measurement.LIMB_BYTES
SLOT_BYTES = U.SLOTS * 8
CODEC_BYTES = 4096  # Existing custody polynomial writer/reader or preverify block.
KV_FRAME_BYTES = 2 * (44 + 24) * LIMB + 16  # Two records; each has one u64 scale.
RAW_KV_FRAME_BYTES = 2 * (44 + 25) * LIMB + 16
HYBRID_CAP = rms.KEY_COEFFICIENT_BYTES
TOWER_CAP = measurement.TOWER_CAP
SCRATCH_CAP = measurement.SCRATCH_CAP
# odd_root_bound.h: two degree-sized int64 arrays and a 16 KiB allowance
# for checker frames and bookkeeping. Charge against the parity observer's
# equal-sized reservation: evaluate_prefix takes the modeled path before
# creating any parity claim. The separate session RMS audit remains alive.
ODD_ROOT_PAYLOAD = 2 * LIMB
ODD_ROOT_BOOKKEEPING = 16 << 10
ODD_ROOT_BYTES = ODD_ROOT_PAYLOAD + ODD_ROOT_BOOKKEEPING
QKV_KEYS = rms.QKV_KEYS
REPACK_KEYS = frozenset(repack.ROTATIONS)
ATTENTION_KEYS = frozenset({0, 4, 32, 64, 256, 512})


def _key_index(rotation):
    # ContinuationKeys::replace_registry walks ordered automorphism IDs.
    return pow(5, rotation, 2 * measurement.RING) if rotation else 0


def _mask_offsets(rows, prefix, *, query):
    # Both Q lanes use the same offsets, and K/V share the append offsets.
    append = prefix - rows
    offsets = set()
    for dest in range(repack.STRIDE):
        row = dest % repack.ROWS
        token = (dest // repack.ROWS + row) % (repack.STRIDE // repack.ROWS)
        if query and row < rows and token <= append + row:
            offsets.add(repack.STRIDE + row - dest)
        elif not query and append <= token < prefix:
            offsets.add(repack.STRIDE + token - append - dest)
    return offsets


@dataclass(frozen=True)
class _Pair:
    # Stock switch results also arrive with separate component tail backings.
    body: tuple[int, ...]
    tails: tuple[int, ...]
    towers: int
    degree: int

    @property
    def ids(self):
        return self.body + self.tails


class _Phase:
    def __init__(self, trace, phase, public):
        self.trace = trace
        self.phase = phase
        self.public = public
        self.step = 0

    def site(self, name, state=(), *, rotation=0, prime=0):
        self.step += 1
        self.trace.site = rms.Site(self.phase, name, self.step, state, rotation, prime)

    def pair(self, towers, degree, kind="operation_pair"):
        body, tails = rms._pair(self.trace, kind, towers, drop=True)
        return _Pair(body, tails, towers, degree)

    def publish(self, pair):
        self.trace.publish(pair.ids)
        return pair

    def rotate(self, owned, shift, name, *, replace=True, publish=True):
        assert shift in repack.ROTATIONS and owned.degree == 2
        state = (owned.towers, owned.degree)
        self.site(name, state, rotation=shift)
        self.trace.use(owned.ids)
        output = rms._stock_switch(self.trace, owned.towers, self.phase, rotate=True, step=self.step,
                                   prefix=f"{name}_", state=state, rotation=shift)
        self.site(f"{name}_return", state)
        if replace:
            self.trace.retire(*owned.ids)
        pair = _Pair(output[::2], output[1::2], *state)
        return self.publish(pair) if publish else pair

    def drop(self, owned, name):
        assert owned.degree == 2 and len(owned.tails) == 2
        q = owned.towers
        prime = self.public.q[q - 1][0]
        # Preflight borrows only the last c1 limb and reuses the same arena.
        self.site(f"{name}_centered_check", (q, 2), prime=prime)
        self.trace.use((self.rounding, owned.tails[1]))
        for tail in owned.tails:
            self.site(name, (q, 2), prime=prime)
            self.trace.use((tail,))
            expression = self.trace.add("drop", LIMB)
            self.trace.retire(expression, tail)
        return _Pair(owned.body, (), q - 1, 1)

    def add(self, destination, term, name, *, temporary=False):
        self.site(name, (term.towers, term.degree))
        self.trace.use(term.ids)
        if destination is None:
            return self.publish(term) if temporary else term
        assert (destination.towers, destination.degree) == (term.towers, term.degree)
        self.trace.use(destination.ids)
        # Equal-level/degree/scale EvalAddInPlace: no alignment or new pair.
        self.trace.retire(*term.ids)
        return destination

    def route(self, tile, lane, rows, prefix):
        q = 25 if lane == "v" else 44
        name = f"repack_{lane}"
        source = tile
        if q != tile.towers:
            # LevelReduceInternal clones at Q44 before dropping the 19 tails
            # per component, without changing the physical input scale A44.
            self.site(f"{name}_restrict", (44, 1))
            self.trace.use(tile.ids)
            body = self.trace.add("operation_pair", 2 * q * LIMB)
            excess = self.trace.add("operation_pair", 2 * (44 - q) * LIMB)
            self.trace.retire(excess)
            source = self.publish(_Pair((body,), (), q, 1))
        offsets = _mask_offsets(rows, prefix, query=lane in ("q0", "q1"))
        self.site(f"{name}_masks", (q, 1))
        masks = self.trace.add("qkv_slots", len(offsets) * SLOT_BYTES)
        total = None
        left, unit, giant_step, repeat = repack.ROTATIONS
        for giant in reversed(range((repack.STRIDE + repack.ROWS) // repack.ROWS)):
            if total is not None:
                total = self.rotate(total, giant_step, f"{name}_giant")
            for baby in range(repack.ROWS):
                if giant * repack.ROWS + baby not in offsets:
                    continue
                # V's source uses A44, mask uses A25 and coefficient gain
                # A25/A44. The result has nominal metadata A25 squared.
                self.site(f"{name}_multiply", (q, 2))
                self.trace.use(source.ids + (masks,))
                plain = self.trace.add("encoding", q * LIMB)
                term = self.pair(q, 2)
                self.trace.retire(plain)
                # A masked/rotated term is scratch until it becomes the
                # accumulator. Its prior pair survives successor allocation.
                for _ in range(baby):
                    term = self.rotate(term, unit, f"{name}_baby", publish=False)
                total = self.add(total, term, f"{name}_add", temporary=True)
        total = self.rotate(total, left, f"{name}_left")
        if lane in ("q1", "v"):
            total = self.rotate(total, giant_step, f"{name}_lane")
        repeated = self.rotate(total, repeat, f"{name}_repeat", replace=False, publish=False)
        total = self.add(total, repeated, f"{name}_repeat_add")
        self.trace.retire(masks)
        if source is not tile:
            self.trace.retire(*source.ids)
        return total

    def custody(self, name, state):
        self.site(name, state)
        return self.trace.add("other", CODEC_BYTES)

    def clone(self, owned, name):
        self.site(name, (owned.towers, owned.degree))
        self.trace.use(owned.ids)
        return self.publish(self.pair(owned.towers, owned.degree))

    def replace_keys(self, name, before, after, owners):
        t = self.trace
        self.site(f"{name}_retire", tuple(sorted(before - after, key=_key_index)))
        t.mode("retire_keys")
        t.use(owners)
        for key in sorted(after - before, key=_key_index):
            self.site(f"{name}_import", (key,))
            t.use(owners)
            # As in the RMS replay, this is the reservation for one stream
            # load, transferring to the separately budgeted installed keys.
            t.retire(t.add("key_import", rms.KEY_COEFFICIENT_BYTES))
        self.site(f"{name}_ready", tuple(sorted(after, key=_key_index)))
        t.mode("keys_ready")

    def run(self, rows, prefix, final, *, raw_prefix=False):
        t = self.trace
        self.site("projection_exit", (44, 1))
        q_tile, kv_tile = (self.publish(self.pair(44, 1)) for _ in range(2))
        self.replace_keys("repack_keys", QKV_KEYS, REPACK_KEYS, q_tile.ids + kv_tile.ids)
        self.site("odd_root_enter")
        self.rounding = t.add("observer", ODD_ROOT_BYTES)
        q0 = self.drop(self.route(q_tile, "q0", rows, prefix), "q0_drop")
        q1 = self.route(q_tile, "q1", rows, prefix)
        t.retire(*q_tile.ids)
        q1 = self.drop(q1, "q1_drop")
        key_append = self.route(kv_tile, "k", rows, prefix)
        value_append = self.route(kv_tile, "v", rows, prefix)
        t.retire(*kv_tile.ids)
        if not raw_prefix:
            value_append = self.drop(value_append, "v_drop")

        key = value = None
        if self.phase:
            key_state = (key_append.towers, key_append.degree)
            value_state = (value_append.towers, value_append.degree)
            self.site("restore_once", (prefix - 1, prefix))
            t.mode("restore")
            for state in (key_state, value_state):
                t.retire(self.custody("restore_preverify", state))
            codec = self.custody("restore_key_decode", key_state)
            key = self.pair(*key_state)
            t.retire(codec)
            codec = self.custody("restore_value_decode", value_state)
            value = self.pair(*value_state)
            t.retire(codec)
            self.site("restore_close")
            t.mode("close_spool")
            # take() only returns the quarantined pair after both digests,
            # EOF, and fclose have succeeded.
            self.site("restore_publish")
            self.publish(key)
            self.publish(value)
        key = self.add(key, key_append, "key_append_raw")
        value = self.add(value, value_append, "value_append_raw" if raw_prefix else "value_append")

        score = self.drop(self.clone(key, "score_clone"), "score_drop")
        attention_value = value
        if raw_prefix:
            attention_value = self.drop(self.clone(value, "value_clone"), "value_prefix_drop")
        self.site("odd_root_exit")
        t.retire(self.rounding)
        if not final:
            value_seal = "seal_raw_value" if raw_prefix else "seal_value"
            for name, member in (("seal_raw_key", key), (value_seal, value)):
                codec = self.custody(name, (member.towers, member.degree))
                t.use(member.ids)
                t.retire(codec)
            self.site("seal_once", (prefix, prefix + 1))
            t.mode("seal")
        self.site("retire_raw_key", (44, 2))
        t.retire(*key.ids)
        if raw_prefix:
            self.site("retire_raw_value", (25, 2))
            t.retire(*value.ids)
        owners = q0.ids + q1.ids + score.ids + attention_value.ids
        self.replace_keys("attention_keys", REPACK_KEYS, ATTENTION_KEYS, owners)
        self.site("attention_entry", (43, 43, 43, 24))
        t.use(owners)
        # Simulate the subsequent expiration only; neither head is replayed.
        self.site("attention_exit")
        t.retire(*owners)


def generated_events(*, raw_prefix=False):
    trace = rms._Trace()
    public = measurement.public_profile()
    profile = repack._profile(public)
    if profile.correction == 1 or profile.transition.dropped_prime != public.q[24][0]:
        raise ValueError("wrong corrected V25 drop")
    if ODD_ROOT_BYTES != measurement.OBSERVER_BYTES:
        raise ValueError("odd-root arena does not match the observer reservation")
    for phase, (rows, prefix) in enumerate(U.TWO_DECODE_SHAPES):
        _Phase(trace, phase, public).run(
            rows, prefix, phase == len(U.TWO_DECODE_SHAPES) - 1, raw_prefix=raw_prefix,
        )
    return tuple(trace.events)


@dataclass(frozen=True)
class Result:
    """Per-phase peaks, including the previous sealed frame on entry."""

    shape: tuple[int, int]
    tower_peak: int
    tower_site: rms.Site
    peaks: rms.Bytes
    strict_peak: int
    strict_site: rms.Site
    spool_peak: int

    @property
    def strict_fits(self):
        return (self.tower_peak <= TOWER_CAP and self.strict_peak <= SCRATCH_CAP
                and self.peaks.key_import <= HYBRID_CAP)

    @property
    def split_fits(self):
        return (self.tower_peak <= TOWER_CAP and self.peaks.arithmetic <= SCRATCH_CAP
                and max(self.peaks.hybrid, self.peaks.key_import) <= HYBRID_CAP)


def replay(events=None, *, raw_prefix=False):
    expected = generated_events(raw_prefix=raw_prefix)
    if events is not None:
        missing = object()
        for want, got in zip_longest(expected, events, fillvalue=missing):
            if got is not missing:
                rms._check_event_types(got)
            if got != want:
                raise ValueError("repack owner, operation, or custody order differs")
    # Same backing IDs, transfer semantics and buckets as the stock RMS
    # replay. Count unpublished ciphertext operation/result limbs in the
    # tower view too; this view is not added to the separate scratch view.
    live = {}
    totals = dict.fromkeys(("live", "arithmetic", "hybrid", "key_import"), 0)
    pending_ct = 0
    spool = None
    frame_bytes = RAW_KV_FRAME_BYTES if raw_prefix else KV_FRAME_BYTES
    results = []
    for event in expected:
        site = event.site
        if site.stage == "projection_exit" and (not results or results[-1]["phase"] != site.ssa):
            results.append(dict(phase=site.ssa, tower_peak=0, tower_site=site, peaks=rms.Bytes(),
                                strict_peak=0, strict_site=site, spool_peak=0))
        if event.action == "allocate":
            live[event.backing] = (event.kind, event.size)
            totals[rms._bucket(event.kind)] += event.size
            if event.kind in {"operation_pair", "pre_drop", "mod_down"}:
                pending_ct += event.size
        elif event.action in {"publish", "retire"}:
            kind, size = live.pop(event.backing)
            totals[rms._bucket(kind)] -= size
            if kind in {"operation_pair", "pre_drop", "mod_down"}:
                pending_ct -= size
            if event.action == "publish":
                live[event.backing] = ("payload", size)
                totals["live"] += size
        elif event.action == "use":
            if event.backing not in live:
                raise ValueError("repack used retired backing")
        elif event.action == "seal":
            assert spool is None
            spool = site.state
        elif event.action == "restore":
            assert spool == site.state
        elif event.action == "close_spool":
            assert spool is not None
            spool = None
        elif event.action in {"retire_keys", "keys_ready"}:
            assert not any(totals[bucket] for bucket in ("arithmetic", "hybrid", "key_import"))
        else:
            raise ValueError("unknown repack event")

        # Event arena is a measurement reservation. Odd-root storage uses the
        # observer slot only while allocated; the RMS audit is independent.
        scratch = totals["arithmetic"] + measurement.EVENT_ARENA_BYTES + rms.RMS_AUDIT_BYTES
        if totals["key_import"] and (totals["hybrid"] or totals["arithmetic"]):
            raise ValueError("key import overlaps repack scratch")
        usage = rms.Bytes(totals["live"], scratch, totals["hybrid"], totals["key_import"])
        # Stock switch can have an odd number of result limbs during fill.
        towers = (usage.live + pending_ct + 2 * LIMB - 1) // (2 * LIMB)
        result = results[-1]
        if towers > result["tower_peak"]:
            result.update(tower_peak=towers, tower_site=site)
        if usage.strict_scratch > result["strict_peak"]:
            result.update(strict_peak=usage.strict_scratch, strict_site=site)
        result["peaks"] = rms._maxima(result["peaks"], usage)
        result["spool_peak"] = max(result["spool_peak"], frame_bytes if spool is not None else 0)
    assert not live and spool is None and not any(totals.values()) and not pending_ct
    return tuple(Result(U.TWO_DECODE_SHAPES[result.pop("phase")], **result) for result in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-prefix", action="store_true", help="Replay the CPU-only raw K/V prefix proposal.")
    args = parser.parse_args()
    if args.raw_prefix:
        print("Conditional CPU backing replay of the raw V prefix proposal; no native measurements or admission.")
    else:
        print("Conditional CPU backing replay; no native measurements or admission.")
    for result in replay(raw_prefix=args.raw_prefix):
        print(f"{result.shape}: {result.tower_peak}/{TOWER_CAP} towers at {result.tower_site.stage}; "
              f"strict {result.strict_peak / LIMB:.3f}/{SCRATCH_CAP / LIMB:g} MiB "
              f"at {result.strict_site.stage}, fits={result.strict_fits}; "
              f"split {result.peaks.arithmetic / LIMB:.3f} arithmetic + "
              f"{result.peaks.hybrid / LIMB:.3f} HYBRID MiB (separate maxima), fits={result.split_fits}; "
              f"exclusive key import {result.peaks.key_import / LIMB:g}/{HYBRID_CAP / LIMB:g} MiB; "
              f"private KV spool {result.spool_peak} bytes")


if __name__ == "__main__":
    main()
