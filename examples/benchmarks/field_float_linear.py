"""Fixed public FP8/BF16 numeric fixture; no production/security qualification."""
import argparse
import os
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list static numeric modes without importing SDK")
    parser.add_argument("--mode", choices=("fp8", "bf16"))
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.list:
        if args.mode is not None or args.output is not None or args.samples != 1:
            parser.error("--list cannot be combined with execution arguments")
        print("fp8: public E4M3FN +/-{0.5,1}, BF16 scale 0.5; execution unqualified")
        print("bf16: public direct BF16 +/-{0.5,1}; execution unqualified")
        return 0
    if args.mode is None or args.output is None:
        parser.error("--mode and --output are required for execution")
    if not 1 <= args.samples <= 16:
        parser.error("--samples must be in [1, 16]")
    if os.path.lexists(args.output):
        parser.error("output already exists (including dangling symlink)")
    if not args.output.parent.is_dir():
        parser.error("output parent must be an existing directory")

    # Only execution imports SDK and the later-integrated declaration.
    from pllm.metrics import benchmark_operator
    from pllm.operators import FieldFloatLinear

    report = benchmark_operator(FieldFloatLinear(mode=args.mode), lanes=128, samples=args.samples)
    # Exclusive create also rejects a path/symlink introduced during evaluation.
    # No parent creation, replay archive, schema wrapper or overwrite.
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(report.to_json())
    print(f"checked {report.quality.checked_outputs} field/BF16 outputs; local numeric fixture only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
