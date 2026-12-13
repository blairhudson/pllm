"""Conditional delayed RMS → raw QKV → split V repack comparison, CPU only.

Run with PYTHONPATH=python and OPENBLAS_NUM_THREADS=1:
    python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_joint

For each of the 34 centered drop sites, assume |r0| <= 500 at every root
and ||H*r1||2 <= 36 on each selected output's exact physical support, where
H is its signed clear V row times gamma. Assume the secret has L2 at most
the compared cap on that same support. No independence is needed.
Real polynomials make conjugate roots carry the same magnitude bounds.

The residual reserve must bound the projected discrepancy left after the
fresh-only and first-order drop terms, including interactions, nonlinearities,
other upstream execution errors and schedule-baseline drift. Independently
assume the decoded pre-gamma operand has sup at most 1.04 in nominal A46
units, and an all-root disk of 12e-6 around the pinned clear gamma product
after division by the physical scale A46**2. This disk is needed for encoder
cross terms, all-slot KV and local wrap; the selected bound does not prove it.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from math import ceil, floor

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv
from examples.benchmarks import openfhe_q54_execution_error_repack as repack
from examples.benchmarks import openfhe_q54_execution_error_rms_events as drops
from examples.benchmarks import openfhe_q54_execution_error_rms_route as fresh


U, require = qkv.U, qkv.require
UNIT, SITES, DERIVATIVE = 4_398_000_000_000, 34, F("18.75")
FRESH_RADIUS, C0, WEIGHTED_R1 = F(1, 2**29), 500, 36
GAMMA_INPUT, POST_GAMMA, RESIDUAL = F("1.04"), F("12e-6"), F("0.006e-6")
PILOT_SLOT = 42084
CAPS = (12500, 10000)


def physical_support(destination, rows):
    """Physical IDs for logical features 0..895, reached by forward reads."""
    require(type(destination) is int and 0 <= destination < qkv.ORBIT
            and type(rows) is int and 1 <= rows <= qkv.ROWS,
            "expected selected physical V slot")
    channel, row = divmod(destination % qkv.PERIOD, qkv.ROWS)
    require(row < rows and channel % 8 == 1 and channel // 8 < U.FEATURES,
            "expected selected physical V slot")
    features = np.arange(qkv.WIDTH)
    return (destination + qkv.ROWS * features[(channel + features) % qkv.WIDTH < U.HIDDEN]) % qkv.ORBIT


@dataclass(frozen=True)
class Charges:
    raw_qkv: F
    fresh: F
    centered_c0: F
    matched_c1: F
    gamma_encoder: F
    diagonal_cross: F
    residual: F

    @property
    def total(self):
        return (self.raw_qkv + self.fresh + self.centered_c0 + self.matched_c1
                + self.gamma_encoder + self.diagonal_cross + self.residual)


def _charges(intercept, fresh_bound, h_l1, w_l1, gain, secret_cap):
    # Sum_i (UNIT / A_i) ||d_i||_inf <= DERIVATIVE. Each c0 term uses
    # ||H||1 * C0; each c1 term uses Cauchy-Schwarz on the matched support.
    # Fresh and the raw intercept already include their downstream gains.
    drop_factor = gain * DERIVATIVE / UNIT
    return Charges(F(*intercept.as_integer_ratio()), F(*fresh_bound.as_integer_ratio()), drop_factor * C0 * h_l1,
                   drop_factor * WEIGHTED_R1 * secret_cap,
                   gain * qkv.E * GAMMA_INPUT * w_l1,
                   gain * qkv.WIDTH * qkv.E * POST_GAMMA, F(*RESIDUAL.as_integer_ratio()))


def _l1_norms(weights, gamma):
    """Exact row norms of binary64 clear words and their exact products."""
    gamma = tuple(F(float(word)) for word in gamma)
    norms = []
    for row in weights:
        magnitudes = tuple(abs(F(float(word))) for word in row)
        norms.append((sum(w * abs(g) for w, g in zip(magnitudes, gamma, strict=True)), sum(magnitudes)))
    return tuple(norms)


@dataclass(frozen=True)
class Phase:
    prefix: int
    intercept: F
    fresh: F
    h_l1: F
    w_l1: F
    pilot_h_l1: F
    pilot_w_l1: F
    global_kv: F
    local_wrap_bits: int


def _inputs():
    # Validate the live provider even when the numerical replay is warm.
    drops.energy._check_provider()
    qkv._check_source(qkv.base._PROVIDER.read_text())
    require((qkv.ROWS, qkv.WIDTH, U.HIDDEN, qkv.ORBIT, qkv.PERIOD) == (4, 1024, 896, 65536, 4096)
            and drops.UNIT == UNIT and qkv.E == FRESH_RADIUS == fresh.FRESH
            and qkv.V_GATE == repack.PILOT, "joint RMS/QKV contract differs")
    gain, phases = _input_values()
    return F(*gain), tuple(Phase(prefix, *(F(*ratio) for ratio in radii), headroom)
                           for prefix, radii, headroom in phases)


@cache
def _input_values():
    """Cache only integer limbs; replay and caller Fractions never alias."""
    _, raw = qkv.replay()
    fresh_bounds = fresh.compare(FRESH_RADIUS)
    staged, binding, skip = U._generated_composition_operands()
    weights = staged[2][2][0]
    require(weights.shape == (U.FEATURES, U.HIDDEN), "wrong joint V weight geometry")
    norms = _l1_norms(weights, staged[1])
    h_l1, w_l1 = map(max, zip(*norms, strict=True))
    pilot_feature = PILOT_SLOT % qkv.PERIOD // (8 * qkv.ROWS)
    pilot_h, pilot_w = norms[pilot_feature]
    candidate = U._checked_generated_candidate(staged, binding, skip)
    generated = candidate.phases
    del candidate
    phases = []
    for shape, wires, qkv_phase, fresh_phase in zip(U.TWO_DECODE_SHAPES, generated, raw,
                                                   fresh_bounds, strict=True):
        rows, prefix = shape
        require(qkv_phase.prefix == fresh_phase.prefix == prefix
                and fresh_phase.active_roots == 2 * qkv_phase.selected_count,
                "joint RMS/QKV phase or root coverage differs")
        event_phase = drops.replay(shape)
        require(event_phase.shape == shape
                and len(event_phase.sensitivities) == len({site.event.identity for site in event_phase.sensitivities})
                == SITES and max(event_phase.row_bound[:rows]) <= DERIVATIVE,
                "joint RMS drop inventory or sensitivity differs")
        source, plan, table, *_ = wires
        box = qkv._normalized(source, plan, staged[1], rows)
        diagonals, _ = qkv._read_table(table, rows)
        # The shared routine needs only the sup of the pinned post-bias clear
        # for the final coefficient bound. Rerun at 12e-6, beyond its 1e-5 pilot.
        clear = np.array([float(qkv_phase.clear_extent)])
        headroom = qkv._local_wrap(qkv.RAW, box, clear, diagonals[1], POST_GAMMA)
        global_kv = qkv_phase.all_slots(POST_GAMMA)
        require(global_kv <= qkv.KV_GATE and physical_support(PILOT_SLOT, rows).size == U.HIDDEN,
                "joint global KV gate or physical pilot support differs")
        radii = (qkv_phase.selected_floor, fresh_phase.fresh, h_l1, w_l1, pilot_h, pilot_w, global_kv)
        phases.append((prefix, tuple(radius.as_integer_ratio() for radius in radii), headroom))
    _, gamma, output = qkv._profiles()
    return (gamma.gain * output.gain).as_integer_ratio(), tuple(phases)


@dataclass(frozen=True)
class Comparison:
    secret_cap: F
    selected: tuple[Charges, ...]
    pilot: tuple[Charges, ...]
    global_kv: F
    resident: tuple[F, ...]

    @property
    def selected_radius(self):
        return max(phase.total for phase in self.selected)

    @property
    def passes(self):
        return self.selected_radius <= qkv.V_GATE and max(self.resident) <= repack.GATE


def compare(secret_cap):
    """Compose uniform selected and global disks through the split repack."""
    cap = F(qkv.base._snapshot_radius(secret_cap, "expected exact nonnegative matched L2 cap"))
    gain, phases = _inputs()
    selected = tuple(_charges(p.intercept, p.fresh, p.h_l1, p.w_l1, gain, cap) for p in phases)
    # At the same physical V slot in all phases, use its exact row norms.
    # Intercept and signed fresh bounds retain their conservative phase maxima.
    pilot = tuple(_charges(p.intercept, p.fresh, p.pilot_h_l1, p.pilot_w_l1, gain, cap) for p in phases)
    radius = max(phase.total for phase in selected)
    global_kv = max(p.global_kv for p in phases)
    _, resident = repack.replay(radius, global_radius=global_kv)
    return Comparison(cap, selected, pilot, global_kv, tuple(p.charges.total for p in resident))


def secret_limit():
    """Exact cap at the joint gate for this affine certificate."""
    gain, phases = _inputs()
    fixed = max(_charges(p.intercept, p.fresh, p.h_l1, p.w_l1, gain, 0).total for p in phases)
    slope = gain * DERIVATIVE * WEIGHTED_R1 / UNIT
    limit = (qkv.V_GATE - fixed) / slope
    edge = compare(limit)
    require(edge.selected_radius == qkv.V_GATE and edge.passes,
            "split repack does not admit the selected V boundary")
    return limit


def main():
    _, phases = _inputs()
    print(f"Generated 4/1/1 joint CPU bound: {SITES} sites, UNIT={UNIT}, derivative <= {DERIVATIVE}, "
          f"c0 <= {C0}, ||H*r1||2 <= {WEIGHTED_R1}, fresh <= {FRESH_RADIUS}.")
    print(f"Conditional pre-gamma sup <= {GAMMA_INPUT}; post-gamma disk <= {POST_GAMMA}; "
          f"projected residual <= {RESIDUAL}. Matched supports contain 896 forward stride-4 roots.")
    for cap in CAPS:
        comparison = compare(cap)
        print(f"matched secret L2 <= {cap}: {'PASS' if comparison.passes else 'NOT CERTIFIED'}")
        for phase, selected, pilot, resident in zip(phases, comparison.selected, comparison.pilot,
                                                     comparison.resident, strict=True):
            print(f"  prefix {phase.prefix}: selected V / slot {PILOT_SLOT} / resident SSA2 "
                  f"<= {tuple(ceil(v * 10**12) for v in (selected.total, pilot.total, resident))}e-12; "
                  f"global KV <= {ceil(phase.global_kv * 10**12)}e-12; "
                  f"local centered wrap headroom >= {phase.local_wrap_bits} bits.")
    print(f"Matched secret L2 boundary (floor in 1e-6): {floor(secret_limit() * 10**6)}.")
    print("Conditional only: caps, unprojected RMS error and upstream no-wrap, native binding, "
          "and downstream admission remain unverified.")


if __name__ == "__main__":
    main()
