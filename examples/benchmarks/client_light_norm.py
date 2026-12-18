"""Local two-party arithmetic RMSNorm against independent numeric oracles."""

import argparse
import asyncio
import json
from dataclasses import asdict

import numpy as np

from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_norm import RMSNormApproximation
from pllm.runtime.shared_norm_probe import run_shared_norm_probe


async def compare(widths: list[int]) -> dict:
    results = []
    for width in widths:
        lanes = np.arange(width, dtype=np.int64)
        sign = 1 - 2 * (lanes % 2)
        rows = np.stack([sign * (227 + (37 * lanes) % 30), -sign * (13 + (29 * lanes) % 75)])
        config = RMSNormApproximation(
            weight=64 + (53 * lanes) % 321, intercept=384, slope=-128, epsilon=128,
            scale=256, minimum_statistic=128, maximum_statistic=400,
            maximum_sampled_relative_error=0.12,
        )
        for refine, method in [(False, "beaver"), (True, "beaver"), (True, "hybrid")]:
            results.append(asdict(await run_shared_norm_probe(
                rows, config, signed_bound=256, truncation=method, refine_inverse=refine,
            )))

    last_width = widths[-1]
    blocker = None
    if last_width > 4:
        try:
            await run_shared_norm_probe(
                rows, config, signed_bound=256, truncation="fss", refine_inverse=True,
            )
        except SharedMPCError as exc:
            if not str(exc).startswith("pure FSS rejects norm.mean_truncate:"):
                raise
            blocker = {"width": last_width, "truncation": "fss", "reason": str(exc)}
        else:
            raise RuntimeError("pure FSS unexpectedly admitted a mean shift above 10 bits")
    return {"transport": "local in-process queues, unshaped", "results": results,
            "admission_blocker": blocker}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 64, 256, 896])
    args = parser.parse_args()
    if not all(1 <= width <= 896 for width in args.widths):
        parser.error("widths must be within 1–896")
    print(json.dumps(asyncio.run(compare(args.widths)), indent=2))


if __name__ == "__main__":
    main()
