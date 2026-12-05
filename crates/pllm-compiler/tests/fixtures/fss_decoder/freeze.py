"""Regenerate or check the bounded decoder fixtures against the clear oracle."""

import argparse

from generate import fixtures
from oracle import HERE, canonical, read_json, run, strict_equal


def inputs():
    return {"schema": "pllm.fusefss.decoder-inputs.v1", "cases": fixtures()}


def expected(data):
    return {"schema": "pllm.fusefss.decoder-batch.v1", "results": [run(c) for c in data["cases"]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = inputs()
    result = expected(data)
    if args.write:
        (HERE / "inputs.json").write_bytes(canonical(data))
        (HERE / "expected.json").write_bytes(canonical(result))
    else:
        strict_equal(data, read_json(HERE / "inputs.json"), "inputs")
        strict_equal(result, read_json(HERE / "expected.json"), "expected")
    print(f"{len(data['cases'])} bounded D13 cases; {sum(len(r['tensors']) for r in result['results'])} captured tensors; no native replay")


if __name__ == "__main__":
    main()
