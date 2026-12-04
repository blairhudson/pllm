"""Explicit bounded fixture freeze. --check never writes. No native execution."""

import argparse
from hashlib import sha256

from generate import fixtures
from oracle import HERE, SCALAR_FIXTURES, canonical, read_json, run, strict_equal

# Keep the historical lock keys as identifiers. Only immutable fixture payloads
# are checked against that lock; scripts and decision docs evolve in Git.
SOURCE_ID = "paper/reproduction-contracts/fusefss"
DECODER_ID = f"{SOURCE_ID}/decoder"
FIXTURES = {
    **{f"{DECODER_ID}/{name}": HERE / name for name in (
        "inputs.json", "expected.json", "gpt2-source/source-lock.json",
        "gpt2-source/repository-metadata.json", "gpt2-source/config.json",
        "gpt2-source/tokenizer_config.json", "gpt2-source/generation_config.json",
    )},
    **{f"{SOURCE_ID}/{name}": SCALAR_FIXTURES / name for name in (
        "gate-set/fixtures.json", "gelu-table.json",
    )},
}


def updated_lock(path, fixtures):
    lock = read_json(path)
    for identifier, fixture in fixtures.items():
        lock["sha256"][identifier] = sha256(fixture.read_bytes()).hexdigest()
    return lock


def verify_fixtures(path, fixtures):
    lock = read_json(path)["sha256"]
    for identifier, fixture in fixtures.items():
        strict_equal(sha256(fixture.read_bytes()).hexdigest(), lock[identifier], identifier)


def verify_lock():
    verify_fixtures(HERE / "source-lock.json", FIXTURES)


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
        lock_path = HERE / "source-lock.json"
        generated = {f"{DECODER_ID}/{name}": HERE / name for name in ("inputs.json", "expected.json")}
        lock_path.write_bytes(canonical(updated_lock(lock_path, generated)))
    else:
        verify_lock()
        strict_equal(data, read_json(HERE / "inputs.json"), "inputs")
        strict_equal(result, read_json(HERE / "expected.json"), "expected")
    print(f"{len(data['cases'])} bounded D13 cases; {sum(len(r['tensors']) for r in result['results'])} captured tensors; no native replay")


if __name__ == "__main__":
    main()
