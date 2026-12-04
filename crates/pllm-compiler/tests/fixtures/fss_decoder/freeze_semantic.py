"""Freeze/check distinct strict semantic schema; never write original payloads."""
import argparse

from freeze import DECODER_ID, updated_lock, verify_fixtures, verify_lock as original_unchanged
from oracle import HERE, canonical, read_json, strict_equal
from semantic_reference import expected

FIXTURES = {f"{DECODER_ID}/{name}": HERE / name for name in (
    "semantic-graphs.json", "semantic-expected.json", "inputs.json", "expected.json", "source-lock.json",
)}


def verify_lock():
    original_unchanged()
    verify_fixtures(HERE / "semantic-source-lock.json", FIXTURES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    original_unchanged()
    result = expected()
    if args.write:
        (HERE / "semantic-expected.json").write_bytes(canonical(result))
        path = HERE / "semantic-source-lock.json"
        path.write_bytes(canonical(updated_lock(path, FIXTURES)))
    else:
        verify_lock()
        strict_equal(result, read_json(HERE / "semantic-expected.json"), "semantic-expected")
    print(f"{len(result['results'])} fixed semantic graphs; {sum(len(r['nodes']) for r in result['results'])} complete node observations; no native replay")


if __name__ == "__main__":
    main()
