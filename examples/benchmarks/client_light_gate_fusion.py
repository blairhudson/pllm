"""Compare packed gate/up MLP against dense and interval gate fusion locally."""

import argparse
import asyncio
import json

from pllm.metrics.shared_gate_fusion_probe import run_shared_gate_fusion_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, choices=range(2, 33, 2), default=16)
    parser.add_argument("--threads", type=int, choices=range(9), default=0)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_shared_gate_fusion_probe(decisions=args.decisions, native_threads=args.threads)),
                     indent=2))


if __name__ == "__main__":
    main()
