"""Compare exact compact-mean RMSNorm and MLP projection reuse at width 32."""

import argparse
import asyncio
import json

from pllm.metrics.shared_width_admission_probe import run_shared_width_admission


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true", help="Execute admitted arms against the token/KV oracle")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_width_admission(measure=args.measure, native_threads=args.threads)),
                     indent=2))


if __name__ == "__main__":
    main()
