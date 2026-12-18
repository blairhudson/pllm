"""Generated SIGMA MLP island: exact integer oracle and local peer batching.

Build the native runner:
    CARGO_TARGET_DIR=target/sigma-mlp-island-cargo cargo +1.85.1 build \
        --locked -j1 -p pllm-garble --release --example sigma_mlp_island

Run (no installs, network shaping, or checkpoints):
    python examples/benchmarks/sigma_mlp_island.py \
        --binary target/sigma-mlp-island-cargo/release/examples/sigma_mlp_island

Both arms use an exact generated ring-40 prepared-style projection with public
weights, separate trusted dealer, and two non-colluding evaluators for masked
SiLU × up, down, and residual. Client-return opens gate/up at the client and
re-encodes under fresh nonlinear input masks. Private feeds the role-local
protected projections directly into nonlinear evaluation. Existing uint32
prepared inventory is not compatible with this ingress.

Peer exchanges use local Unix streams. Other links are serialized packet counts
modeled in process; public resident weights, framing outside these codecs, and
authentication/transport setup are excluded. Timings are end-to-end local
process measurements including fresh material, not WAN timings. Process peak
RSS covers one whole native arm; channel reservation estimates are per role and
exclude resident model and staged material.
"""

import argparse
import json
from math import ceil, exp, floor
from pathlib import Path
import subprocess


TILE = 256
PEER_ROUNDS = 11
Q12 = 4096


def gate_up_coefficients(lane: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    patterns = (
        ((48 * Q12, 0, 0, 0), (-128 * Q12, 0, 0, 0)),
        ((-48 * Q12, 0, 0, 0), (128 * Q12, 0, 0, 0)),
        ((-16 * Q12, 1, 0, 0), (-7, 1, 0, 0)),
        ((16 * Q12, -1, 0, 0), (13, -1, 0, 0)),
        ((0, 1, 0, 0), (Q12, 0, 0, 0)),
        ((0, -1, 0, 0), (-Q12, 0, 0, 0)),
    )
    if lane % 8 < len(patterns):
        return patterns[lane % 8]
    return (768 + lane % 61, -59, 31, 7), (-8192, 7, 13 + lane % 31, -53)


def activation_q12(gate_q24: int, up_q24: int) -> int:
    gate = gate_q24 // Q12
    up = up_q24 // Q12
    x = min(1023, abs(gate // 64)) / 64
    correction = floor(Q12 * x / (1 + exp(x)))
    return (max(0, gate) - correction) * up // Q12


def oracle(rows: int, lanes: int) -> list[list[int]]:
    """Use unbounded integer dots and signed floors; no native ring helpers."""
    result = []
    for row in range(rows):
        x = (4096, -1, 4095, -2049)
        if row % 2:
            x = tuple(-word for word in x)
        activation = []
        for lane in range(lanes):
            gate, up = (
                sum(a * b for a, b in zip(x, weights, strict=True))
                for weights in gate_up_coefficients(lane)
            )
            assert abs(gate) <= 48 << 24 and abs(up) <= 128 << 24
            activation.append(activation_q12(gate, up))
        result.append([
            x[column] * Q12 + 17 + sum(
                code * ((lane * 7 + column * 3) % 17 - 8)
                for lane, code in enumerate(activation)
            )
            for column in range(len(x))
        ])
    return result


def validate_comparison(reports: list[dict], rows: int, lanes: int, batch: int) -> None:
    expected = oracle(rows, lanes)
    widths = [min(TILE, lanes - start) for start in range(0, lanes, TILE)] * rows
    cases = (("client-return", 1), ("client-return", batch), ("private", 1), ("private", batch))
    for report, (arm, tiles) in zip(reports, cases, strict=True):
        assert report["link"] == "unshaped-local"
        assert report["arm"] == arm
        assert report["output_q24"] == expected
        assert report["logical_peer_exchanges"] == len(widths) * PEER_ROUNDS
        assert report["sequential_peer_waits"] == ceil(len(widths) / tiles) * PEER_ROUNDS
        assert report["client_bytes"] == sum(report[key] for key in (
            "client_to_roles_bytes", "roles_to_client_bytes", "dealer_to_client_bytes",
        ))
        assert report["all_link_bytes"] == (
            report["client_bytes"] + report["dealer_to_roles_bytes"] + report["bilateral_peer_bytes"]
        )
    assert len({report["bilateral_peer_bytes"] for report in reports}) == 1
    gate_frames = sum(72 + 16 * width for width in widths)
    nonlinear_inputs = sum(76 + 10 * width for width in widths)
    extra_masked_x = rows * (72 + 4 * 8)
    for baseline, private in zip(reports[:2], reports[2:], strict=True):
        assert baseline["roles_to_client_bytes"] - private["roles_to_client_bytes"] == gate_frames
        assert baseline["dealer_to_client_bytes"] - private["dealer_to_client_bytes"] == 2 * gate_frames
        assert baseline["client_to_roles_bytes"] - private["client_to_roles_bytes"] == (
            2 * nonlinear_inputs - extra_masked_x
        )
        assert private["dealer_to_roles_bytes"] - baseline["dealer_to_roles_bytes"] == gate_frames
        assert private["nonlinear_role_material_bytes"] == baseline["nonlinear_role_material_bytes"] > 0


def compare(binary: Path, rows: int, lanes: int, batch: int) -> dict:
    if not (1 <= rows <= 2 and 1 <= lanes <= 769 and 2 <= batch <= 4):
        raise ValueError("expected rows 1..2, lanes 1..769, batch tiles 2..4")
    reports = [
        json.loads(subprocess.check_output(
            [str(binary.resolve()), arm, str(rows), str(lanes), str(tiles)], timeout=120,
        ))
        | {"batch_tiles": tiles}
        for arm in ("client-return", "private")
        for tiles in (1, batch)
    ]
    validate_comparison(reports, rows, lanes, batch)
    return {"oracle": "exact-q24", "rows": rows, "lanes": lanes, "arms": reports}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--lanes", type=int, default=513)
    parser.add_argument("--batch-tiles", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(compare(args.binary, args.rows, args.lanes, args.batch_tiles), indent=2))


if __name__ == "__main__":
    main()
