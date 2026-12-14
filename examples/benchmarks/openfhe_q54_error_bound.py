"""Generated seed-643 CKKS error-bound model; no native execution or proof."""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import sys

import numpy as np

from examples.benchmarks import openfhe_fixed_upstream as upstream


N, SLOTS, STRIDE, ROWS, FEATURES, BABIES = 131072, 4096, 32, 4, 64, 8
SCALE_FLOOR = 2**42 * F(9999, 10000)
ENCODER_ERROR, WEIGHT, DRIFT = F(1, 2**29), F(1, 2**14), F(2, 10**12)
ROW_NORM = F(11314, 1000)  # upper bound on sqrt(128)
TARGET, STEP = F(9, 1000), F(1, 10**12)
CLEAR_WIRE = "b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0"

# Include the shared rotation decomposition and default-inactive post-MLP
# key cursor. These pins do not attest to a build or execution.
SOURCE_PINS = (
    ("constexpr uint32_t refresh_slots", ";", "84a95982d5bffc530339df149f08f4cc8ac8729af6475e5fe4251c5450b7ddc0"),
    ("struct PackedBlock {", "\n};", "ddb6c7725b4fd45677b5ef783f29de8e35a69cae5c9937235547e970d1c01f29"),
    ("constexpr uint32_t q54_attention_index", ";",
     "951f4949fb92d583c41d2a4a808c162d763e3bea36bac58c2e8ba8877b9e175d"),
    ("unsigned physical_rotation_count(", "\n};",
     "706964b48f9c1741b974cbd4122f64b1245d0eed93c90afca0a9cd1a42f4a5b7"),
    ("Ciphertext<DCRTPoly> evaluate_packed_plan(", "\n}",
     "1e722a291bb11a03db5dfced3a4f3b84ffa74ff33005521df9056421e432a79b"),
    ("struct Q54DelayedRms {", "\n};",
     "5f7c349a2b7390d2508dcf58ad87ac87b1e42261e3ac14637ede2bcb241ddd5d"),
    ("constexpr uint32_t q54_parity_step", "\nstruct PackedReadLimits",
     "f6ce835b34d0c7a9558780520d514f950bf8448fd08e6f2c48b3fdc3ccd293b3"),
    ("void require_prefill_attention_rotation(", "\n    }",
     "a34c956b84f2b2e44fa7dbdb3e756040b9520c309de2b37c258a6b248bb1514d"),
    ("void accumulate_dense_projection(", "\n}",
     "b4a445a00aa1a4340fa78fe5f68d689c33b1f277c5bf3d88ece32c407cf92e7b"),
    ("Ciphertext<DCRTPoly> repack_attention_operand(", "\n}",
     "276e87df57d6abdcbcfbb379b275a46e4439163a8532bb6935816a929285e657"),
    ("void accumulate_attention_output(", "\n}",
     "3f25a6bbbc3e3eee5646d6abe843825f88ad7c1b9c8d864daf48cc1736e6f515"),
    ("Ciphertext<DCRTPoly> add_attention_residual(", "\n}",
     "eafc3f1d4ba165c7a54c56c5095cf9656b9741c33326de752b43eb6f8a8889b4"),
    ("void evaluate_packed_block(", "\n}",
     "de1a6ea606954e08d8ed30c5d73d67cf7c0f57fb9c8e9d3188bf2f1c9016ebdc"),
)
VALUE_SUFFIX = (
    (1, 103, 2), (5, 126, 4), (0, 126, 127), (5, 128, 4), (5, 129, 4),
    (0, 128, 130), (5, 131, 16), (0, 131, 132),
    (0, 133, 133), (0, 134, 134), (0, 135, 135), (3, 136, 0), (1, 137, 125),
)
PHASE_CAPS = {4: (F(147, 1000), 20), 5: (F(1506, 1000), 2), 6: (F(1506, 1000), 2)}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_source(source):
    for start, end, digest in SOURCE_PINS:
        begin = source.index(start)
        finish = source.index(end, begin) + len(end)
        require(sha256(source[begin:finish].encode()).hexdigest() == digest,
                f"audited source region changed: {start}")


def replay():
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._checked_generated_candidate(staged, binding, skip)
    upstream._split_generated_candidate(candidate)
    require(np.max(abs(np.frombuffer(candidate.output, dtype="<f8"))) <= float(WEIGHT)
            and np.max(abs(skip)) <= 1 / 64, "clear projection or skip extent changed")
    seen = []

    def inspect(frame, event, result):
        if event != "return" or frame.f_code is not upstream._program.__code__:
            return
        local = frame.f_locals
        prefix = local["prefix"]
        if prefix is None:
            return
        rows = local["rows"]
        records, values, levels = (local[key] for key in ("records", "values", "levels"))
        suffix = tuple(unpack_from("<HHH", record) for record in records[123:])
        require(suffix == VALUE_SUFFIX, "clear value rotation/arithmetic schedule changed")
        scale_slots = np.frombuffer(records[137 - 3], "<f8", offset=6)
        require(len(scale_slots) == SLOTS and np.all(scale_slots == 1.9388229855976111),
                "clear packed scalar changed")

        inverse_cap, scaled_cap = PHASE_CAPS[prefix]
        for node, tower, cap in (
            (2, 24, F(759, 1000)), (103, 27, 2), (125, 23, inverse_cap),
            (126, 23, 2), (133, 23, 2), (137, 22, scaled_cap), (138, 21, 1),
        ):
            require(levels[node] == tower, f"clear tower changed at {node}")
            for endpoint in values[node]:
                extent = float(np.max(np.abs(endpoint)))
                require(np.isfinite(extent) and F(extent) <= cap, f"clear extent changed at {node}")
                require(len(endpoint) == SLOTS and np.array_equal(*np.split(endpoint, 2)),
                        f"clear halves differ at {node}")

        # Resident V repeats token (diagonal + row) mod 8 within each feature.
        # All lanes are checked, including rows unused by the query and padded tokens.
        lane = np.arange(STRIDE)
        token = (lane // ROWS + lane % ROWS) % (STRIDE // ROWS)
        for endpoint in values[2]:
            planes = endpoint.reshape(2, FEATURES, STRIDE)
            require(np.array_equal(planes, planes[:, :, ROWS * token])
                    and not np.any(planes[:, :, token >= prefix]), "resident V packing changed")

        require(result[0] is values[138], "clear context terminal changed")
        seen.append((rows, prefix))

    previous = sys.getprofile()
    sys.setprofile(inspect)
    try:
        report, _ = upstream._replay_candidate(staged, binding, candidate.wire, candidate)
    finally:
        sys.setprofile(previous)
    require(seen == [(4, 4), (4, 4), (1, 5), (1, 5), (1, 6), (1, 6)]
            and report["status"] == "deterministic-slack" and report["sha256"] == CLEAR_WIRE
            and report["tower_path"] == (54, 45, 44, (43, 24), 21, 20)
            and [row["position"] for row in report["rows"]] == list(range(6)),
            "clear phase, wire, tower or row binding changed")
    return [F(row["remaining_slack"]) for row in report["rows"]]


def rotation_support(suffix):
    """Expand SSA rotations into switches and propagate each injected error to Z."""
    support = {126: {None: [0]}}
    for node, (op, left, rhs) in enumerate(suffix[1:8], 127):
        collected = {switch: offsets.copy() for switch, offsets in support[left].items()}
        if op == 5:
            # Audited continuation provider lowers +16 to four +4 switches.
            steps = (4,) * 4 if rhs == 16 else (rhs,)
            for index, step in enumerate(steps):
                require(step == 4, "physical value rotation changed")
                collected = {switch: [offset + step for offset in offsets]
                             for switch, offsets in collected.items()}
                collected[node, index] = [0]
        else:
            require(op == 0, "value reduction opcode changed")
            for switch, offsets in support[rhs].items():
                collected.setdefault(switch, []).extend(offsets)
        support[node] = collected
    final = support[133]
    require(sorted(final.pop(None)) == list(range(0, 32, 4)), "value source window changed")
    require(sorted(map(len, final.values())) == [1, 1, 1, 1, 2, 2, 4],
            "value switch fanout changed")
    counts = Counter(offset for offsets in final.values() for offset in offsets)
    require(counts == dict(zip(range(0, 28, 4), (3, 2, 2, 1, 2, 1, 1), strict=True)),
            "value switch offsets changed")
    return counts


def enumerate_roots(counts):
    """Enumerate both signs, all source windows, and all packing replicas."""
    period = N // 2
    indices = np.arange(period, dtype=np.int64)
    powers = np.array([pow(5, int(j), 2 * N) for j in indices], dtype=np.int64)
    roots = np.stack((powers, (-powers) % (2 * N)))
    require(np.array_equal(np.sort(roots.ravel()), np.arange(1, 2 * N, 2)),
            "odd root enumeration differs")
    require(np.array_equal(np.bincount(indices % SLOTS), np.full(SLOTS, 16)),
            "sparse replicas differ")

    lane = indices % STRIDE
    for offset in range(0, STRIDE, ROWS):
        shifted = (indices + offset) % period
        signed = roots[:, shifted]
        require(np.array_equal(signed, roots * pow(5, offset, 2 * N) % (2 * N))
                and np.array_equal(shifted % ROWS, lane % ROWS)
                and np.array_equal((shifted // ROWS + lane % ROWS) % 8,
                                   (lane // ROWS + lane % ROWS + offset // ROWS) % 8),
                "physical rotation or token lane mapping changed")

    # Each O row selects 128 distinct roots per sign/replica; errors are not
    # identified across replicas. Enumerate BSGS source features for each output.
    output = np.arange(SLOTS // STRIDE)
    steps = np.array([giant * BABIES + baby for giant in range(FEATURES // BABIES)
                      for baby in range(BABIES)])
    require(np.array_equal(np.sort((output[:, None] + steps) % FEATURES, axis=1),
                           np.broadcast_to(np.arange(FEATURES), (128, FEATURES))),
            "projection source coverage changed")
    selected = indices.reshape(-1, SLOTS).reshape(-1, 128, STRIDE)[:, :, :ROWS]
    require(np.all(np.diff(np.sort(roots[:, selected], axis=2), axis=2) > 0),
            "projection row contains repeated roots")

    # For sum_{k=0}^{N-1} X^k at an odd root, |sum| = csc(pi*r/(2N)).
    # Bound sin(x)/x below by 1-x²/6 for small r, and use concavity elsewhere.
    x_max = F(22, 7) * 1024 / (2 * N)
    require(F(637, 1000) * F(314159, 200000) * (1 - x_max**2 / 6) >= 1,
            "small-root cosecant bound is insufficient")
    bias_sum = np.zeros_like(roots)
    for offset, multiplicity in counts.items():
        exponents = roots[:, (indices + offset) % period]
        r = np.minimum(exponents, 2 * N - exponents)
        numerator = np.where(r <= 1024, 637 * N, 1000 * N)
        geometric = (numerator + 1000 * r - 1) // (1000 * r)
        bias_sum += multiplicity * 10 * (1 + np.minimum(400 * r, 1500)) * geometric
    maximum = int(bias_sum.max())
    require(sorted(roots[bias_sum == maximum].tolist()) == [1, 2 * N - 1],
            "bias maximizer differs")
    return maximum


def encoder_coefficient_error(scale, error):
    # Conditional on exact inverse-transform comparison and stride-16 support.
    return F((N // 16) * error) / scale


def switch_budget(secret_cap, towers, ratio_bits):
    noise = F(towers * 39 * N**2, 2**ratio_bits)
    key_switch = (20 * N * (1 + secret_cap) + noise) / SCALE_FLOOR
    rescale = N * (1 + secret_cap) / (2 * SCALE_FLOOR)
    return key_switch, rescale, noise


def projection(slacks):
    require(encoder_coefficient_error(SCALE_FLOOR, 1) > ENCODER_ERROR
            and encoder_coefficient_error(F(2**42), 1) == ENCODER_ERROR
            and encoder_coefficient_error(SCALE_FLOOR, F(9999, 10000)) == ENCODER_ERROR,
            "encoder floor regression")
    _, trivial_rescale, _ = switch_budget(N, 21, 290)
    require(2 * trivial_rescale > upstream.UPSTREAM_L2, "generic projection no-go changed")
    key_switch, rescale, _ = switch_budget(4096, 21, 290)
    gain = 1 + DRIFT
    baby_uses = 2 * (FEATURES // BABIES) * sum(range(BABIES))
    giant_uses = 2 * (FEATURES // BABIES - 1)
    a = gain * 128 * ROW_NORM * (WEIGHT + ENCODER_ERROR)
    b = (gain * (baby_uses * (WEIGHT + ENCODER_ERROR) * key_switch
                 + giant_uses * key_switch / SCALE_FLOOR + 128 * ROW_NORM * ENCODER_ERROR)
         + 128 * ROW_NORM * WEIGHT * DRIFT + 2 * rescale + ROW_NORM * ENCODER_ERROR
         + 39 * N / SCALE_FLOOR)
    margins = [slack - b - a * TARGET for slack in slacks]
    thresholds = [(slack - b) / a for slack in slacks]
    row = min(range(len(thresholds)), key=thresholds.__getitem__)
    threshold = thresholds[row]
    require(row == 1 and min(margins) > 0
            and all(b + a * threshold <= slack for slack in slacks)
            and b + a * (threshold + STEP) > slacks[row], "projection threshold regression")
    require(threshold + STEP < 1
            and FEATURES * (2 + 7 * key_switch) * (WEIGHT + ENCODER_ERROR)
            + 7 * key_switch / SCALE_FLOOR < 1, "local projection headroom changed")
    print("projection conditional margins / 1e-12:", [margin // STEP for margin in margins])
    print(f"projection worst row {row}: exact E={threshold} fits; E + 1e-12 exceeds")
    print("projection S=N: two rescales alone exceed 1/1000")


def value_transfer(secret_cap, source_factor):
    key_switch, rescale, noise = switch_budget(secret_cap, 24, 140)
    gain = 1 + DRIFT
    z0 = (8 * (gain * 2 * DRIFT + 2 * DRIFT)
          + source_factor * (gain * (F(759, 1000) * rescale + key_switch / SCALE_FLOOR) + rescale))

    def end(z, i):
        return max(phase_end(z, i, inv, scaled) for inv, scaled in PHASE_CAPS.values())

    def phase_end(z, i, inverse, scaled):
        t = gain * 8 * ((2 + ENCODER_ERROR) * z + 2 * ENCODER_ERROR) + scaled * DRIFT + rescale
        aligned = gain * i + inverse * DRIFT + rescale
        return gain * (inverse * t + scaled * aligned + t * aligned + key_switch / SCALE_FLOOR) + DRIFT + rescale

    return key_switch, noise, z0, end


def floor_cap(cost, step, high, target=TARGET):
    low = 0
    require(cost(0) <= target < cost(high * step), "threshold not bracketed")
    while high - low > 1:
        mid = (low + high) // 2
        if cost(mid * step) <= target:
            low = mid
        else:
            high = mid
    require(cost(low * step) <= target < cost((low + 1) * step), "threshold step differs")
    return low


def value_bound(counts, bias_max):
    key_switch, _, z0, end = value_transfer(4096, F(2829, 1000))

    def early(k):
        return end(z0 + F(883, 100) * k, 0)

    caps = [floor_cap(cost, STEP, 10**9) for cost in (lambda r: end(r, r), lambda z: end(z, 0), early)]
    require(early(key_switch) > TARGET, "generic value no-go changed")
    print("value generic conditional caps (common, Z-only, switch) / 1e-12:", caps)
    print("value generic K and allowance at K / 1e-12:", key_switch // STEP, early(key_switch) // STEP)

    # Same-sign source indices are distinct; conjugacy bounds their L2 by
    # whole-root L2 / sqrt(2), so sqrt(8) becomes 2. Keep generic relin bounds.
    _, noise, z0, end = value_transfer(1500, 2)

    def biased_z(c0, c1):
        return z0 + (bias_max + sum(counts.values()) * (c0 + 1500 * c1 + noise)) / SCALE_FLOOR

    def biased_end(lift_cap):
        return end(biased_z(lift_cap, lift_cap), 0)

    require(biased_end(5000) < TARGET, "bias-aware discriminator changed")
    ceiling = floor_cap(biased_end, 1, 10 * N)
    reserve = floor_cap(biased_end, 1, 10 * N, target=F(85, 10000))
    print("value modeled bias max:", bias_max)
    print("value modeled Z and allowance at lift cap 5000 / 1e-12:",
          biased_z(5000, 5000) // STEP, biased_end(5000) // STEP)
    print("value modeled integer lift ceilings (0.009 cut, 0.0085 cut):", ceiling, reserve)

    # Every normalized unsigned 20-prime lift lies in [0,20) coefficientwise.
    # Only the second lift is multiplied by the secret.
    def second_only(c1):
        return end(biased_z(10 * N, c1), 0)

    cuts = [floor_cap(second_only, 1, 10 * N, target=t) for t in (TARGET, F(85, 10000))]
    require(cuts == [14091, 9021] and second_only(5000) < F(810333, 10**8),
            "second-lift-only discriminator changed")
    print("value C0=10N, C1=5000 allowance / 1e-12:", second_only(5000) // STEP)
    print("value C0=10N integer C1 ceilings (0.009 cut, 0.0085 cut):", *cuts)


def main():
    print("CONDITIONAL MODEL ONLY: seed 643 generated clear replay; no native execution evidence or proof.")
    print("Missing evidence: actual all-root encoder, exact ordered RNS/scales and drift, no-wrap,")
    print("matched keys and successful noise cap, local secret norm, actual centered lifts,")
    print("upstream all-root radii, and independently verified execution binding.")
    print("Value early cut assumes exact W,V,I; bias-aware model assumes root-shaped secret cap")
    print("min(400*r,1500) and root caps on actual P lifts after subtracting 10.")
    source = Path("benchmarks/native/openfhe_refresh/provider_probe.cpp").read_text()
    check_source(source)
    slacks = replay()
    counts = rotation_support(VALUE_SUFFIX)
    bias = enumerate_roots(counts)
    projection(slacks)
    value_bound(counts, bias)


if __name__ == "__main__":
    main()
