"""Compare exact RMSNorm and projection schedules on the width-32 fixture."""

import argparse
import asyncio
import json

from pllm.metrics.shared_width_admission_probe import (
    WIDTH_ADMISSION_ARMS, WIDTH_ADMISSION_HORIZONS, run_shared_width_admission,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help="Execute admitted arms against the token/KV oracle")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--decisions", type=int, choices=WIDTH_ADMISSION_HORIZONS, nargs="+",
                        default=WIDTH_ADMISSION_HORIZONS)
    parser.add_argument("--arms", choices=WIDTH_ADMISSION_ARMS, nargs="+", default=WIDTH_ADMISSION_ARMS)
    args = parser.parse_args()
    result = asyncio.run(run_shared_width_admission(
        measure=args.measure, native_threads=args.threads, horizons=tuple(args.decisions), arms=tuple(args.arms),
    ))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
