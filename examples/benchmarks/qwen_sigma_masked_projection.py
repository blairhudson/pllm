"""Evaluate masked Qwen projection and residual floor, with checkpoint-free diagnostics."""

import argparse
import json
import os
from pathlib import Path
from random import Random
from runpy import run_path
import subprocess
from time import perf_counter
from unittest.mock import patch

from examples.benchmarks.qwen_fusefss_silu import PROMPT, generate, load_model, oracle
from examples.papers.common import MODEL

Q12 = 1 << 12
Q24 = 1 << 24
TILE_LANES = 256
ROUND_BATCH_WIDTHS = (1, 2, 4, 8, 19)
UNFUSED_PROJECTION_ROUNDS = 11


def projected_oracle(gate, up, weights):
    """Independent Decimal LUT and unwrapped integer dot products."""
    gate_q12 = [value // Q12 for row in gate for value in row]
    silu = iter((value ^ (1 << 49)) - (1 << 49) for value in oracle(gate_q12))
    projected = []
    for up_row in up:
        gated = [next(silu) * (value // Q12) // Q12 for value in up_row]
        projected.append([
            sum(value * coefficient for value, coefficient in zip(gated, weight, strict=True))
            for weight in weights
        ])
    return projected


def validate_round_batch_report(report, width, rows, lanes):
    tiles = rows * ((lanes + TILE_LANES - 1) // TILE_LANES)
    sizes = [min(width, tiles - first) for first in range(0, tiles, width)]
    waits = UNFUSED_PROJECTION_ROUNDS * len(sizes)
    if (
        report.get("execution") != "local_separate_process_round_batch"
        or report.get("projection_batch_width") != width
        or report.get("projection_batch_sizes") != sizes
        or report.get("projection_logical_exchanges") != UNFUSED_PROJECTION_ROUNDS * tiles
        or report.get("projection_sequential_waits") != waits
        or report.get("peer_rounds") != waits + 1
    ):
        raise RuntimeError(f"batch {width}: unexpected projection schedule or observed waits")


def benchmark_round_batch_fixture(executable):
    """Execute real SIGMA across local process links, including cross-row tails."""
    rows, lanes, outputs = 7, 2 * TILE_LANES + 1, 3
    gate = [[((9 * lane + 7 * row) % 65 - 32) * (Q24 // 16) - 1
             for lane in range(lanes)] for row in range(rows)]
    up = [[((lane + 3 * row) % 33 - 16) * (Q24 // 8) - 1
           for lane in range(lanes)] for row in range(rows)]
    weights = [[(7 * lane + 5 * output) % 31 - 15 for lane in range(lanes)]
               for output in range(outputs)]
    tiled = [word for first in range(0, lanes, TILE_LANES)
             for weight in weights for word in weight[first:first + TILE_LANES]]
    payload = json.dumps([gate, up, tiled, outputs])
    expected = projected_oracle(gate, up, weights)

    def invoke(flag, width):
        result = subprocess.run(
            [executable.resolve(), flag, str(width)], input=payload,
            text=True, capture_output=True, timeout=120,
        )
        if result.returncode:
            raise RuntimeError(f"{flag} {width}: {result.stderr.strip()}")
        report = json.loads(result.stdout)
        validate_evaluator_pids(report)
        return report

    arms = []
    for width in ROUND_BATCH_WIDTHS:
        report = invoke("--round-batch", width)
        validate_round_batch_report(report, width, rows, lanes)
        if report.pop("outputs_q24") != expected:
            raise RuntimeError(f"batch {width}: projected Q24 differs from integer oracle")
        if (not 0 < report["projection_batch_live_bytes_per_role_upper_bound"]
                <= report["projection_batch_live_bytes_per_role_limit"]
                or (arms and report["bytes"] != arms[0]["bytes"])):
            raise RuntimeError(f"batch {width}: unexpected batching or byte accounting")
        arms.append(report)

    late = invoke("--reject-late-projection-frame", 19)
    if (late["projection_batch_sizes"] != [19, 2]
            or not late["late_peer_frame_rejected"] or late["result_bytes"] != 0
            or "outputs_q24" in late
            or late["evaluator_retirement"] != ["publication_blocked", "final_frame_rejected"]):
        raise RuntimeError("a late final-frame fault did not block projection publication")
    return {
        "network": "local_unshaped_unix_sockets",
        "rows": rows,
        "lanes": lanes,
        "outputs": outputs,
        "exact_q24_outputs_per_arm": rows * outputs,
        "serial_batch_width": 1,
        "arms": arms,
        "late_rejection": late,
    }


def invoke_fixture(executable, gate, up, weights, residual, mode):
    return subprocess.run(
        [executable.resolve(), mode],
        input=json.dumps([gate, up, [x for row in weights for x in row], len(weights), residual]),
        text=True, capture_output=True, timeout=30,
    )


def check_late_peer_rejection(executable, gate, up, weights, residual, mode):
    result = invoke_fixture(executable, gate[:1], up[:1], weights, residual[:1], mode)
    if result.returncode:
        raise RuntimeError(f"{mode} failed: {result.stderr.strip()}")
    report = json.loads(result.stdout)
    validate_evaluator_pids(report)
    if (
        not report["late_peer_frame_rejected"]
        or report["result_bytes"] != 0
        or report["dealer_budget_bytes_after_rejection"] != 0
        or report["evaluator_retirement"] != [
            {"role": 0, "terminal": "publication_blocked", "budget_bytes": 0},
            {"role": 1, "terminal": "final_frame_rejected", "budget_bytes": 0},
        ]
        or {"row_energies_q24", "outputs_q12", "outputs_q24"} & report.keys()
    ):
        raise RuntimeError(f"{mode} did not retire all material without releasing a result")
    return report


def benchmark_residual_floor_fixture(executable, *, isolated):
    """Check native signed floors, including the tail, without loading a checkpoint."""
    width = TILE_LANES + 1
    weights = [[4096, -2048, 3] if i % 2 == 0 else [-4096, 2048, -3] for i in range(width)]
    gate = [[Q24, -Q24 - 1, Q24 // 2], [0, 0, 0]]
    up = [[Q24, Q24 // 2, -Q24 - 1], [Q24] * 3]
    projected = projected_oracle(gate, up, weights)
    if not all(projected[0]) or any(projected[1]):
        raise RuntimeError("fixture must exercise both nonzero and zero projections")
    # Native public envelope: |gated SiLU| <= 6 * 4 whole units in Q12.
    bound = max(sum(abs(x) for x in row) for row in weights) * 6 * 4 * Q12
    limit = (1 << 38) - 1 - bound
    # Signed floor edges on both sides of zero. The tail is a negative
    # nonmultiple so a truncation-towards-zero or lost tail fails equality.
    edges = [-Q12 - 1, -Q12, -Q12 + 1, -1, 0, 1, Q12 - 1, Q12, Q12 + 1]
    sums = [edges[i % len(edges)] for i in range(width - 1)] + [-Q12 - 1]
    residual = [
        [total - product for total, product in zip(sums, projected[0], strict=True)],
        [limit if i % 2 == 0 else -limit for i in range(width)],
    ]
    expected = [
        [(product + addend) // Q12 for product, addend in zip(p_row, r_row, strict=True)]
        for p_row, r_row in zip(projected, residual, strict=True)
    ]
    boundary = "--masked-residual-floor" if isolated else "--local-residual-floor"

    def invoke(gate_rows, up_rows, residual_rows):
        return invoke_fixture(executable, gate_rows, up_rows, weights, residual_rows, boundary)

    result = invoke(gate, up, residual)
    if result.returncode:
        raise RuntimeError(f"residual floor probe failed: {result.stderr.strip()}")
    report = json.loads(result.stdout)
    if (
        report["debug_assertions"]
        or report["execution"] != ("separate_process_reference" if isolated else "in_process_reference")
        or report["evaluator_processes"] != (2 if isolated else 0)
        or (not isolated and report["evaluator_roles"] != 2)
        or report["output_ring_bits"] != 50
        or report["max_tile_lanes"] != TILE_LANES
        or (report["gate_bound"], report["up_bound"]) != (6, 4)
        or "outputs_q24" in report
    ):
        raise RuntimeError("unexpected native residual floor profile")
    if report.pop("outputs_q12") != expected:
        raise RuntimeError("masked Q12 residual floor differs from the integer oracle")
    if isolated:
        validate_evaluator_pids(report)
        counts = report["bytes"]
        if not (0 < report["residual_floor_peer_bytes"] < counts["peer_frames_with_lengths"]
                and counts["dealer_residual_floor_material"] > 0):
            raise RuntimeError("incomplete residual floor byte accounting")
        report["rejected_late_peer_frame"] = check_late_peer_rejection(
            executable, gate, up, weights, residual, "--reject-late-floor-frame",
        )

    # Violate the advertised combined bound by one on either side. The
    # actual sum is still inside the quarter ring; admission must use the
    # declared public projection envelope and fail before publishing outputs.
    for outside in (-limit - 1, limit + 1):
        rejected = invoke(gate[1:], up[1:], [[outside] + residual[1][1:]])
        if not rejected.returncode or rejected.stdout or "masked projection: Domain" not in rejected.stderr:
            raise RuntimeError("residual floor probe accepted an out-of-envelope residual")
    return {
        "scope": (
            ("Synthetic same-host reference with two evaluator children. " if isolated else
             "Synthetic in-process reference with two role-local evaluators. ")
            + "Trusted dealer/client. "
            "Masked gated SiLU, public projection, residual addition and wide GapARS execute natively. "
            "Only the signed Q12 result is released for validation. No checkpoint, WAN measurement "
            "or normalization."
        ),
        "rows": len(gate),
        "input_width": len(gate[0]),
        "output_width": width,
        "exact_q12_outputs": sum(map(len, expected)),
        "rejected_out_of_envelope_cases": 2,
        **report,
    }


def benchmark_local_residual_floor(executable):
    return benchmark_residual_floor_fixture(executable, isolated=False)


def check_row_energy_recsqrt(energies, width, bound):
    """Pin the clear oracle handoff; never feed a reconstructed energy into a protected gate."""
    reference = (
        Path(__file__).resolve().parents[2]
        / "crates/pllm-garble/tests/fixtures/fusefss/gate-set/reference.py"
    )
    contracts = run_path(str(reference))
    norm_index = contracts["norm_index"]
    rsqrt_entry = contracts["rsqrt_entry"]

    def trace(energy, public_width):
        coordinate = norm_index(energy)
        index = coordinate["index"]
        return (energy, coordinate["exponent"], coordinate["mantissa"], index,
                rsqrt_entry(index, public_width))

    def checked(energy, expected):
        actual = trace(energy, width)
        if actual != expected:
            raise RuntimeError(f"row energy/RecSqrt handoff differs: {actual}, expected {expected}")
        fields = ("energy_q24", "exponent", "mantissa", "index", "recsqrt_q12")
        return dict(zip(fields, actual, strict=True))

    # Literal (energy, exponent, mantissa, index, multiplier) lock for the
    # existing generated rows. Width 896 enters the table exactly.
    expected_rows = (
        (903, 9, 97, 6217, 16739891),
        (1, 0, 0, 0, 502196753),
        (5226826923788, 42, 24, 1578, 219),
        (5191590231734, 42, 23, 1514, 220),
    )
    cases = (
        # Exact power of two, half-bin tie (round down), next mantissa bin.
        (255, 7, 127, 8135, 31448780),
        (256, 8, 0, 8, 31387297),
        (257, 8, 0, 8, 31387297),
        (258, 8, 1, 72, 31265404),
        # At S == width the exact multiplier is 2^24, with no width shift.
        (896, 9, 96, 6153, 16777216),
        # Full unsigned coordinate domain; these three exceed the fixture's energy cap.
        ((1 << 49) - 1, 48, 127, 8176, 21),
        (1 << 49, 49, 0, 49, 21),
        ((1 << 50) - 1, 49, 127, 8177, 14),
    )
    rows = [checked(s, expected) for s, expected in zip(energies, expected_rows, strict=True)]
    boundary = [checked(expected[0], expected) for expected in cases]
    # All 896 lanes at the admitted magnitude, with the same one-code guard.
    boundary.append(checked(1 + width * bound**2, (246290604621825, 47, 96, 6191, 32)))
    rejected = (
        (-1, width), (0, width), (1 << 50, width), ((1 << 50) + 1, width),
        (1, 0), (1, 4097),
    )
    for energy, public_width in rejected:
        try:
            trace(energy, public_width)
        except ValueError:
            continue
        raise RuntimeError(f"accepted invalid unsigned energy/width: {energy}, {public_width}")
    return {
        "scope": "Clear integer oracle only on generated Qwen-shaped rows and scalar controls.",
        "width": width,
        "energy": {"ring_bits": 50, "fractional_bits": 24, "unsigned": True, "guard_code": 1},
        "recsqrt": {"index_bits": 13, "ring_bits": 50, "fractional_bits": 12},
        "rows": rows,
        "boundary_controls": boundary,
        "rejected_energy_width_cases": len(rejected),
    }


def benchmark_row_energy(executable):
    """Use identical generated rows for the clear oracle or the native energy diagnostic."""
    rows, width, bound = 4, 896, 1 << 19
    rng = Random(0)
    gate = [[rng.randrange(-4 * Q12, 4 * Q12) * Q12 for _ in range(TILE_LANES)]
            for _ in range(rows)]
    up = [[rng.randrange(-2 * Q12, 2 * Q12) * Q12 for _ in range(TILE_LANES)]
          for _ in range(rows)]
    # Keep the public worst-case projection inside the declared energy envelope.
    weights = [[rng.randrange(-32, 32) for _ in range(TILE_LANES)] for _ in range(width)]
    projected = projected_oracle(gate, up, weights)
    edges = [-Q12 - 1, -Q12, -Q12 + 1, -1, 0, 1, Q12 - 1, Q12, Q12 + 1]
    sums = [
        [edges[i % len(edges)] for i in range(width - 1)] + [-Q12 - 1],
        [0] * width,
        [rng.randrange(-(1 << 29), 1 << 29) for _ in range(width)],
        [rng.randrange(-(1 << 29), 1 << 29) for _ in range(width)],
    ]
    residual = [
        [total - product for total, product in zip(sums_row, p_row, strict=True)]
        for sums_row, p_row in zip(sums, projected, strict=True)
    ]

    def invoke(gate, up, weights, residual):
        return invoke_fixture(executable, gate, up, weights, residual, "--masked-row-energy")

    def checked(result, expected):
        if result.returncode:
            raise RuntimeError(f"row energy probe failed: {result.stderr.strip()}")
        report = json.loads(result.stdout)
        validate_evaluator_pids(report)
        if (
            report["debug_assertions"] or report["output_ring_bits"] != 50
            or report["execution"] != "separate_process_reference"
            or {"outputs_q12", "outputs_q24"} & report.keys()
            or report.pop("row_energies_q24") != expected
        ):
            raise RuntimeError("masked row energies differ from the unwrapped integer oracle")
        return report

    floors = [
        [(x + r) // Q12 for x, r in zip(p_row, r_row, strict=True)]
        for p_row, r_row in zip(projected, residual, strict=True)
    ]
    expected = [1 + sum(x * x for x in row) for row in floors]
    if expected[1] != 1 or not all(1 <= x < 1 << 50 for x in expected):
        raise RuntimeError("invalid energy oracle fixture")
    if executable is None:
        return check_row_energy_recsqrt(expected, width, bound)
    report = checked(invoke(gate, up, weights, residual), expected)
    tiles = [min(TILE_LANES, width - i) for i in range(0, width, TILE_LANES)]
    # Independent wire audit: shared material envelope = 88 + SHA-256;
    # 3 coefficient words; product frame = 76-byte header + one word per
    # lane + transport length prefix. Both directions send one packet/frame.
    dealer_bytes = rows * sum(2 * (120 + 24 * n) for n in tiles)
    peer_bytes = rows * sum(2 * (76 + 8 * n + 4) for n in tiles)
    if (
        report["bytes"]["dealer_row_energy_material"] != dealer_bytes
        or report["row_energy"] != {
            "dealer_packets": 2 * rows * len(tiles), "peer_frames": 2 * rows * len(tiles),
            "peer_bytes_with_lengths": peer_bytes, "publish_ack_bytes": 2 * rows,
            "squared_lanes": rows * width, "role_product_evaluations": 2 * rows * width,
        }
    ):
        raise RuntimeError("observed row energy packet/ACK/work differs from the wire audit")

    endpoint_gate, endpoint_up, endpoint_weights = [[0]], [[0]], [[0] for _ in range(width)]
    endpoints = [[-bound * Q12 if i % 2 == 0 else (bound + 1) * Q12 - 1 for i in range(width)]]
    checked(invoke(endpoint_gate, endpoint_up, endpoint_weights, endpoints), [1 + width * bound**2])
    for outside in (-bound * Q12 - 1, (bound + 1) * Q12):
        rejected = invoke(endpoint_gate, endpoint_up, endpoint_weights, [[outside, *endpoints[0][1:]]])
        if not rejected.returncode or rejected.stdout or "masked projection: Domain" not in rejected.stderr:
            raise RuntimeError("row energy accepted a bound+1 floor")

    floor_result = invoke_fixture(executable, gate, up, weights, residual, "--masked-residual-floor")
    if floor_result.returncode:
        raise RuntimeError(f"Qwen-shaped floor probe failed: {floor_result.stderr.strip()}")
    floor_report = json.loads(floor_result.stdout)
    validate_evaluator_pids(floor_report)
    if (
        floor_report["debug_assertions"] or floor_report["output_ring_bits"] != 50
        or floor_report["execution"] != "separate_process_reference"
        or {"row_energies_q24", "outputs_q24"} & floor_report.keys()
        or floor_report["outputs_q12"] != floors
    ):
        raise RuntimeError("Qwen-shaped residual floors differ from the integer oracle")

    return {
        "scope": "Checkpoint-free generated Qwen-shaped rows; separate same-host evaluators, trusted dealer.",
        "rows": rows, "width": width, "tile_lanes": tiles, "exact_q24_energies": len(expected),
        "exact_q12_floor_outputs": sum(map(len, floors)),
        "bound_endpoint_lanes": width, "rejected_bound_plus_one_cases": 2,
        "rejected_late_floor_frame": check_late_peer_rejection(
            executable, gate, up, weights, residual, "--reject-late-floor-frame",
        ),
        "rejected_late_peer_frame": check_late_peer_rejection(
            executable, gate, up, weights, residual, "--reject-late-energy-frame",
        ),
        **report,
    }


def validate_evaluator_pids(report):
    pids = report["evaluator_pids"]
    if (len(pids) != 2 or len(set(pids)) != 2
            or any(pid <= 0 or pid in (os.getpid(), report["dealer_pid"]) for pid in pids)):
        raise RuntimeError("expected two distinct evaluator child PIDs")


def benchmark(executable, selected_channels, *, masked_residual=False, residual_floor=False,
              round_batch=None):
    import torch
    from torch.nn import functional as F

    model, tokens = load_model()
    start = perf_counter()
    control = generate(model, tokens, decode=True)
    control_seconds = perf_counter() - start
    layer = model.model.layers[0]
    mlp = layer.mlp
    width, channels = mlp.down_proj.weight.shape
    if (width, channels) != (896, 4864) or mlp.down_proj.bias is not None:
        raise ValueError("unexpected Qwen layer-zero down projection")
    if not 1 <= selected_channels <= channels:
        raise ValueError("selected channels exceed Qwen MLP width")
    masked_residual = masked_residual or residual_floor
    if masked_residual and selected_channels != channels:
        raise ValueError("masked residual requires all MLP channels")
    selected_weights = mlp.down_proj.weight[:, :selected_channels]
    quantized = (selected_weights.double() * Q12).floor().to(torch.int64)
    weights = quantized.tolist()
    tiled_weights = torch.cat([tile.flatten() for tile in quantized.split(TILE_LANES, dim=1)]).tolist()
    phases = iter(("prefill", "decode"))
    reports = {}

    def replace(hidden_states, residual=None):
        phase = next(phases)
        gate, up = mlp.gate_proj(hidden_states), mlp.up_proj(hidden_states)
        gate_tile, up_tile = gate[0, :, :selected_channels], up[0, :, :selected_channels]
        if not (torch.isfinite(gate_tile).all() and torch.isfinite(up_tile).all()):
            raise ValueError("nonfinite masked projection inputs")
        gate_q24 = (gate_tile.double() * Q24).floor().to(torch.int64).tolist()
        up_q24 = (up_tile.double() * Q24).floor().to(torch.int64).tolist()
        inputs = [gate_q24, up_q24, tiled_weights, width]
        command = [executable.resolve()]
        if round_batch is not None:
            command.extend(("--round-batch", str(round_batch)))
        if residual is not None:
            if not torch.isfinite(residual).all():
                raise ValueError("nonfinite residual")
            scaled = (residual[0].double() * Q24).floor()
            if (scaled.abs() >= 1 << 49).any():
                raise ValueError("residual exceeds the signed Q24 ring")
            residual_q24 = scaled.to(torch.int64).tolist()
            inputs.append(residual_q24)
            command.append("--masked-residual-floor" if residual_floor else "--masked-residual")
        before = os.times()
        result = subprocess.run(
            command,
            input=json.dumps(inputs),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            timeout=240,
        )
        after = os.times()
        report = json.loads(result.stdout)
        if report["debug_assertions"] or report["max_tile_lanes"] != TILE_LANES or report["evaluator_processes"] != 2:
            raise RuntimeError("expected release probe with two evaluators and matching tile width")
        if report.get("masked_residual_add", False) != masked_residual:
            raise RuntimeError("unexpected release boundary")
        if round_batch is not None:
            validate_round_batch_report(report, round_batch, len(gate_q24), selected_channels)
        if residual_floor:
            validate_evaluator_pids(report)
            if "outputs_q24" in report or report["output_ring_bits"] != 50:
                raise RuntimeError("expected only the masked signed Q12 release")
        fraction = 12 if residual_floor else 24
        values = report.pop(f"outputs_q{fraction}")
        expected = projected_oracle(gate_q24, up_q24, weights)
        if residual is not None:
            expected = [
                [x + y for x, y in zip(row, addend, strict=True)]
                for row, addend in zip(expected, residual_q24, strict=True)
            ]
        if residual_floor:
            expected = [[value // Q12 for value in row] for row in expected]
        if values != expected:
            raise RuntimeError(f"{phase}: result differs from the signed Q{fraction} integer oracle")
        projected = gate.new_tensor(values).unsqueeze(0) / (1 << fraction)
        # FP32 tile is only for measuring error; the protected result drives the decoder.
        control_tile = F.linear(F.silu(gate_tile) * up_tile, selected_weights)
        if residual is not None:
            control_tile = control_tile + residual[0]
        metric = "max_abs_error_vs_fp32_residual_sum" if masked_residual else "max_abs_error_vs_fp32_projection"
        report[metric] = float((projected[0] - control_tile).abs().max())
        report[f"exact_q{fraction}_outputs"] = gate_tile.shape[0] * width
        report["all_link_bytes"] = sum(report["bytes"].values())
        report["seconds"]["child_cpu"] = (
            after.children_user - before.children_user + after.children_system - before.children_system
        )
        reports[phase] = report
        if selected_channels < channels:
            remaining = F.silu(gate[..., selected_channels:]) * up[..., selected_channels:]
            projected = projected + F.linear(remaining, mlp.down_proj.weight[:, selected_channels:])
        return projected

    def replace_layer(hidden_states, **attention_kwargs):
        attention, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(hidden_states), **attention_kwargs
        )
        residual = hidden_states + attention
        return replace(layer.post_attention_layernorm(residual), residual)

    owner, forward = (layer, replace_layer) if masked_residual else (mlp, replace)
    start = perf_counter()
    with patch.object(owner, "forward", forward):
        selected = generate(model, tokens, decode=True)
    generation_seconds = perf_counter() - start
    if selected != control or set(reports) != {"prefill", "decode"}:
        raise RuntimeError("the protected prefill/decode path changed Qwen token selection")
    return {
        "model": MODEL.source,
        "revision": MODEL.revision,
        "prompt": PROMPT,
        "scope": (
            f"Same-host non-colluding evaluator reference. The trusted harness supplies {selected_channels} "
            "layer-zero gate/up channels after FP32 projection. Two separate evaluators run SIGMA "
            "Q12 gated SiLU and its public-weight Q24 down projection to all 896 outputs. The gated "
            "wire remains masked between the two operations; each evaluator accumulates masked Q24 "
            "tile projections. "
            + ("The evaluators add a re-masked private residual and return only masked Q12 after signed floor. "
               if residual_floor else "The evaluators add a re-masked private residual and return only the masked sum. "
               if masked_residual else "The evaluators return the masked projection. ")
            + "The trusted decoder uses the released row for prefill and actual token-feedback decode. "
            "Any unselected channels use FP32; "
            "an independent oracle is computed only for validation."
        ),
        "provider_view": {
            "public": ["dimensions", "phase row counts", "session binding", "Q12 projection weights"],
            "protected": [
                "one party's one-use material", "masked gate/up inputs", "masked projection correction",
                "masked peer frames",
            ] + (["re-masked residual addend", "masked Q12 output"] if residual_floor
                 else ["re-masked residual addend", "masked residual sum"] if masked_residual
                 else ["masked projected output"]),
            "plaintext_prompt_or_token_ids_sent": False,
            "clear_gated_wire_sent": False,
        },
        "channels": selected_channels,
        "output_width": width,
        "control_ids": control,
        "selected_ids": selected,
        "generation_seconds_with_oracle": generation_seconds,
        "fp32_control_seconds": control_seconds,
        **reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, help="required except with --row-energy-oracle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channels", type=int)
    parser.add_argument("--round-batch", type=int, choices=ROUND_BATCH_WIDTHS,
                        help="batch independent projection tiles in the Qwen probe")
    boundary = parser.add_mutually_exclusive_group()
    boundary.add_argument("--masked-residual", action="store_true")
    boundary.add_argument("--masked-residual-floor", action="store_true")
    boundary.add_argument("--residual-floor-fixture", action="store_true",
                          help="check signed floors and late rejection across two children without a checkpoint")
    boundary.add_argument("--row-energy-fixture", action="store_true",
                          help="check floors, Q24 energy and both late faults on generated Qwen-shaped rows")
    boundary.add_argument("--row-energy-oracle", action="store_true",
                          help="check the unsigned energy/RecSqrt handoff without a native probe")
    boundary.add_argument("--round-batch-fixture", action="store_true",
                          help="sweep 1/2/4/8/19 real projection tiles without a checkpoint")
    boundary.add_argument(
        "--local-residual-floor",
        action="store_true",
        help="run the bounded synthetic Q24→Q12 ring-50 reference, without a checkpoint",
    )
    args = parser.parse_args()
    if not args.row_energy_oracle and args.probe is None:
        parser.error("--probe is required except with --row-energy-oracle")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    if args.round_batch is not None and any((
        args.masked_residual, args.masked_residual_floor, args.local_residual_floor,
        args.residual_floor_fixture, args.row_energy_fixture, args.row_energy_oracle,
        args.round_batch_fixture,
    )):
        parser.error("--round-batch is only for independent Qwen projection")
    if (args.local_residual_floor or args.residual_floor_fixture
            or args.row_energy_fixture or args.row_energy_oracle or args.round_batch_fixture):
        if args.channels is not None:
            parser.error("--channels is only for the Qwen run")
        if args.row_energy_oracle:
            report = benchmark_row_energy(None)
        elif args.row_energy_fixture:
            report = benchmark_row_energy(args.probe)
        elif args.round_batch_fixture:
            report = benchmark_round_batch_fixture(args.probe)
        else:
            report = benchmark_residual_floor_fixture(args.probe, isolated=args.residual_floor_fixture)
    else:
        channels = 4864 if args.channels is None else args.channels
        report = benchmark(args.probe, channels, masked_residual=args.masked_residual,
                           residual_floor=args.masked_residual_floor, round_batch=args.round_batch)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
