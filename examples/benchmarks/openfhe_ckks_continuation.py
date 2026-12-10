"""Screen public CKKS polynomials and quote the two-head continuation control."""

import argparse
import json
from collections import Counter
from struct import unpack_from

import numpy as np

from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote
from examples.benchmarks.qwen_ckks_backend_residual import CHECKPOINT_TOKENS, SLOTS, TWO_DECODE_SHAPES
from pllm.runtime.ckks_diagonal_chain import mean_centered_attention_context
from pllm.runtime.ckks_mlp import ACTIVATION_SCALE, GATE_RANGE, packed_silu
from pllm.runtime.ckks_normalization import SCALED_ENERGY_RANGE, _INVERSE_RMS, packed_rms_norm
from pllm.runtime.ckks_softmax import polynomial


ROTATION_KEYS = (-32, 1, 4, 32, 64, 256, 512, 2048)
ROTATION_CHAINS = {16: (4,) * 4, 1024: (512,) * 2}


class RoundedArithmetic:
    """Slotwise rounding surrogate; this deliberately omits RLWE noise and FFT error."""

    def __init__(self, bits):
        self.scale = 2.0**bits

    def encode(self, values):
        return np.rint(np.asarray(values) * self.scale) / self.scale

    def negate(self, value):
        return -value

    def add(self, left, right):
        return self.encode(left + right)

    def add_plain(self, left, right):
        return self.add(left, self.encode(right))

    def multiply(self, left, right):
        return self.encode(left * right)

    def multiply_plain(self, left, right):
        return self.multiply(left, self.encode(right))


def screen(bits):
    arithmetic = RoundedArithmetic(bits)
    coordinates = np.linspace(-1, 1, 65_537)
    low, high = SCALED_ENERGY_RANGE
    energy = ((high - low) * coordinates + high + low) / 2
    inverse = polynomial(arithmetic, arithmetic.encode(coordinates), _INVERSE_RMS)
    gate = coordinates * GATE_RANGE
    activation = ACTIVATION_SCALE * packed_silu(arithmetic, arithmetic.encode(coordinates))
    rounded_zero = packed_silu(arithmetic, arithmetic.encode(0.0))
    return {
        "bits_per_slot": bits,
        "inverse_rms_max_abs_error": float(np.max(np.abs(inverse - energy**-0.5))),
        "silu_max_abs_error": float(np.max(np.abs(activation - gate / (1 + np.exp(-gate))))),
        "silu_zero": float(rounded_zero),
    }


def _schedule_quote(plan, output):
    steps = [unpack_from("<HHH", record) for record in plan.records]
    inputs = len(plan.towers) - len(steps)
    operands = [(left, rhs) if op in (0, 1) else (left,) for op, left, rhs in steps]
    uses = Counter(operand for step in operands for operand in step)
    live = sum(plan.towers[:inputs])
    peak = live
    for tower_count, step in zip(plan.towers[inputs:], operands, strict=True):
        live += tower_count
        peak = max(peak, live)
        for operand in step:
            uses[operand] -= 1
            if uses[operand] == 0:
                live -= plan.towers[operand]
    rotations = sorted({rhs for op, _, rhs in steps if op == 5})
    return {
        "input_towers": plan.towers[:inputs],
        "output_towers": plan.towers[output],
        "live_towers": peak,
        "plan_bytes": 2 + sum(map(len, plan.records)),
        "operations": len(steps),
        "logical_rotations": rotations,
    }


def quote_control(scale_bits):
    q = {43: 53, 42: 54}[scale_bits]
    phases = []
    for phase, (rows, prefix) in enumerate(TWO_DECODE_SHAPES):
        norm = PackedSchedule(SLOTS, q, unary=True)
        norm_out = packed_rms_norm(
            norm, 0, np.ones(896), active_rows=rows, row_stride=4, epsilon=1e-6,
            input_gain=64, rotation_keys=ROTATION_KEYS,
        )
        attention = PackedSchedule(SLOTS, norm.towers[norm_out] - 2, value_towers=q - 30)
        context = mean_centered_attention_context(
            attention, 0, 1, 2, ordinal=phase, shapes=TWO_DECODE_SHAPES,
        )
        post = PackedSchedule(SLOTS, attention.towers[context] - 1, unary=True)
        post_out = packed_rms_norm(
            post, 0, np.ones(128), active_rows=rows, row_stride=32, epsilon=1e-6,
            input_gain=1, rotation_keys=ROTATION_KEYS,
        )
        silu = PackedSchedule(SLOTS, post.towers[post_out] - 1, unary=True)
        activation = packed_silu(silu, 0)
        phases.append({
            "rows": rows, "prefix": prefix,
            "input_norm": _schedule_quote(norm, norm_out),
            "attention": _schedule_quote(attention, context),
            "post_attention_norm": _schedule_quote(post, post_out),
            "silu": _schedule_quote(silu, activation),
            "terminal_towers": silu.towers[activation] - 2,
        })

    mib = 1 << 20
    bytes_per_tower = (1 << 17) * 8
    key_bytes = 4 * (q + 20) * bytes_per_tower
    table_bytes = (
        8 * (2 * 1024**2 * sum(rows for rows, _ in TWO_DECODE_SHAPES)
             + 2 * SLOTS * len(phases) + 2 * 64 * 128 + 3 * 128**2)
        + sum(value["plan_bytes"] for phase in phases for value in phase.values() if isinstance(value, dict))
    )
    # Input RMSNorm dominates liveness. Retain two prior terminal outputs and
    # one resident K/V group, as well as a full-basis ingress frame allowance.
    max_live_towers = (
        max(phase["input_norm"]["live_towers"] for phase in phases)
        + 2 * phases[0]["terminal_towers"] + (q - 11) + (q - 30) + q
    )
    owners = {
        "evaluator_keys": (len(ROTATION_KEYS) + 1) * key_bytes,
        "public_contexts_and_tables": 640 * mib,  # Two no-key peak RSS readings, rounded up.
        "native_transient_scratch": 1024 * mib,  # Qualification allowance; see method record.
        "driver_runtime": 128 * mib,
    }
    # The client finishes emitting and drops the last key before encrypting
    # its first operand. The evaluator cannot enter the graph before then.
    phase_owners = {
        "key_import": {"client_streamed_key": key_bytes},
        "evaluation": {"live_ciphertext_coefficients": 2 * max_live_towers * bytes_per_tower},
    }
    ingress_and_reply_allowance = 2 * mib
    phase_peak = max(sum(stage.values()) for stage in phase_owners.values())
    return {
        "scope": "proposed local native control; analytic memory estimate, not sampled execution",
        "scale_bits": scale_bits,
        "query_heads": 2, "kv_heads": 1, "head_width": 64,
        "embedding_width": 896, "residual_width": 128, "intermediate_width": 128,
        "token_ids": CHECKPOINT_TOKENS,
        "rotation_keys": ROTATION_KEYS, "rotation_chains": ROTATION_CHAINS, "relinearization_keys": 1,
        "coefficient_bytes_per_key": key_bytes, "bootstrap_table_bytes": 0,
        "public_plan_bytes": table_bytes, "max_live_towers_allowance": max_live_towers,
        "common_owners_bytes": owners, "phase_owners_bytes": phase_owners,
        "memory": refresh_memory_quote(sum(owners.values()) + phase_peak,
                                       2 * table_bytes + ingress_and_reply_allowance),
        "phases": phases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quote-control", type=int, choices=(42, 43), help="quote without native or checkpoint IO")
    args = parser.parse_args()
    if args.quote_control is not None:
        print(json.dumps(quote_control(args.quote_control), indent=2, allow_nan=False))
        return
    print(json.dumps({
        "scope": "clear fixed-point rounding surrogate; no encrypted arithmetic or checkpoint",
        "gate_range": [-GATE_RANGE, GATE_RANGE],
        "samples_per_interval": 65_537,
        "results": [screen(bits) for bits in (57, 43, 42, 32, 25, 20)],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
