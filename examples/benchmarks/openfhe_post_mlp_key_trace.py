"""Checkpoint-free key-use trace for the frozen e6c63672 generated post-MLP plan.

The singleton policy keeps one key across keyless operations and phases until
the next different keyed call. One is a lower bound: EvalMult needs relin and
EvalRotate needs its automorphism key. Every change of ID forces another
load at capacity one. Reported peaks count installed coefficients only.

Native seam: ContinuationKeys::replace already verifies old weak owners
expire before KeySpool::load and checks the exact tagged registry. Its public
enter/finish cursor only counts MLP phases. A native variant needs a checked
per-phase call cursor at synchronous packed Rotate/Multiply, dense baby/giant
rotations, and the gated EvalMult; finish must also require exhausted calls.
Never hold a registry/key reference across replacement. Keep the inherited
pipe, no-cache unlinked spool, reload digest, residual binding and guards.

Singleton reads 8,690,597,888 logical bytes. Even dedicating the full 285 s
to reads requires 30.5 MB/s; the real budget also covers setup, spool writes,
decoding/hashing/installation, evaluation, transfers and retirement. The
7.084 s measured write-side time does not bound any reload or the deadline.
"""

import hashlib
import json
import struct
from itertools import groupby

import numpy as np

from examples.benchmarks.openfhe_post_mlp_42 import ROTATIONS, SLOTS, STRIDE, WIDTH, fixture


RING = 131072
KEY_BYTES = 16 * 2 * RING * 74
KEY_IDS = tuple(pow(5, step, 2 * RING) for step in ROTATIONS) + (0,)
PLAN_SHA = "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb"


def packed_keys(plan, offset, count):
    """Identify every keyed call by packed record and physical substep."""
    if struct.unpack_from("<H", plan, offset) != (count,):
        raise ValueError("packed record count differs")
    offset += 2
    payload = {0: 0, 1: 0, 2: 8, 3: 8 * SLOTS, 4: 0, 5: 0, 6: 8 * SLOTS}
    calls = []
    for record in range(count):
        op, _, rhs = struct.unpack_from("<HHH", plan, offset)
        offset += 6 + payload[op]
        if op == 1:
            calls.append((record, 0, 0))
        elif op == 5:
            repeats = {16: 4, 1024: 2}.get(rhs, 1)
            for substep in range(repeats):
                calls.append((record, substep, rhs // repeats))
    return calls, offset


def trace(plan):
    if hashlib.sha256(plan).hexdigest() != PLAN_SHA:
        raise ValueError("not the frozen two-phase plan")
    rms0, offset = packed_keys(plan, 0, 114)
    rms1, offset = packed_keys(plan, offset, 114)
    silu, offset = packed_keys(plan, offset, 26)
    tables = np.frombuffer(plan, dtype="<f8", offset=offset).reshape(3, WIDTH, WIDTH)
    # Every giant has at least one nonzero term; sum exists at all 15 giant rotations.
    if not np.any(tables != 0, axis=2).all():
        raise ValueError("fixture contains an empty projection diagonal")
    dense = [(baby, 0, STRIDE) for baby in range(1, 8)]
    dense += [(giant, 1, 8 * STRIDE) for giant in reversed(range(15))]
    events = []
    for phase, rms in enumerate((rms0, rms1)):
        for name, calls in (("rms", rms), ("gate", dense), ("up", dense), ("silu", silu),
                            ("gated_product", [(0, 0, 0)]), ("down", dense)):
            events.extend((phase, name, *call) for call in calls)
    return events


# Small generated KeySpool::RecordHash vectors. Use toy shape/payload; real
# coefficients and ordered QP moduli/roots are only available during native use.
EPOCH = "0" * 32
TOY_BASIS = ((17, 2), (41, 3))


def digest(key, epoch, payload):
    header = struct.pack("<4Q", key, 1, 4, 128)
    basis = b"".join(struct.pack("<QQ", *limb) for limb in TOY_BASIS)
    return hashlib.blake2b(b"pllm/openfhe/local-key-spool/v1\0" + epoch.encode() +
                           header + basis + payload, digest_size=32).digest()


def records(epoch):
    result = []
    for key in KEY_IDS:
        payload = struct.pack("<16Q", *(key % 17 for _ in range(16)))
        result.append((key, epoch, payload, digest(key, epoch, payload)))
    return result


def ingress(stream):
    if len(stream) != len(KEY_IDS):
        raise ValueError("missing or extra key")
    spool = {}
    epoch = stream[0][1]  # Native pipe supplies the first epoch, not an external freshness anchor.
    if len(epoch) != 32 or any(c not in "0123456789abcdef" for c in epoch):
        raise ValueError("invalid epoch")
    for expected, (key, tag, payload, claimed) in zip(KEY_IDS, stream, strict=True):
        if key != expected or tag != epoch or len(payload) != 128 or digest(key, tag, payload) != claimed:
            raise ValueError("invalid key ingress")
        spool[key] = (payload, claimed)
    return epoch, spool


def replay(events, epoch, spool, staged):
    installed, seen = set(), set()
    loads = peak = 0
    for *_, rotation in events:
        key = pow(5, rotation, 2 * RING) if rotation else 0
        desired = set(KEY_IDS) if staged else {key}
        installed.intersection_update(desired)
        for pending in sorted(desired - installed):
            payload, claimed = spool[pending]
            if digest(pending, epoch, payload) != claimed:
                raise ValueError("reload digest differs")
            installed.add(pending)
            seen.add(pending)
            loads += 1
        if key not in installed or installed != desired:
            raise ValueError("wrong registry at operator")
        peak = max(peak, len(installed))
    installed.clear()
    if seen != set(KEY_IDS):
        raise ValueError("incomplete key coverage")
    return dict(peak_keys=peak, peak_coefficient_bytes=peak * KEY_BYTES,
                loads=loads, read_bytes=loads * KEY_BYTES, reloads=loads - len(seen),
                reload_bytes=(loads - len(seen)) * KEY_BYTES)


def main():
    events = trace(fixture()[1])
    good = records(EPOCH)
    epoch, spool = ingress(good)
    prior = records("1" * 32)
    faults = {"missing": good[:-1], "wrong_id": good[::-1], "duplicate": [good[0], *good[:-1]],
              "prior_epoch_record_replay": [*good[:-1], prior[-1]],
              "wrong_digest": [(*good[0][:3], bytes(32)), *good[1:]]}
    for name, stream in faults.items():
        try:
            ingress(stream)
        except ValueError:
            continue
        raise AssertionError(f"accepted {name}")
    damaged = dict(spool)
    damaged[KEY_IDS[0]] = spool[KEY_IDS[1]]
    try:
        replay(events, epoch, damaged, False)
    except ValueError as error:
        if str(error) != "reload digest differs":
            raise
    else:
        raise AssertionError("accepted substituted spool record")
    phases = {}
    for (phase, name), calls in groupby(events, lambda call: call[:2]):
        phases.setdefault(phase, {})[name] = [
            [rotation, sum(1 for _ in run)] for rotation, run in groupby(calls, lambda call: call[-1])]
    staged = replay(events, epoch, spool, True)
    singleton = replay(events, epoch, spool, False)
    if len(events) != 200 or staged["loads"] != 6 or singleton["loads"] != 28:
        raise ValueError("frozen key schedule differs")
    print(json.dumps(dict(phase_runs_rotation_zero_is_relin=phases, physical_ids=KEY_IDS,
                          keyed_calls=len(events), staged=staged, singleton=singleton,
                          whole_prior_epoch_accepted_at_ingress=(ingress(prior)[0] == prior[0][1]),
                          rejected=[*faults, "substituted_reload"]),
                     indent=2))


if __name__ == "__main__":
    main()
