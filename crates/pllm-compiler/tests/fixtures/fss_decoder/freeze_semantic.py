"""Freeze/check distinct strict semantic schema; never write original payloads."""
import argparse

from oracle import HERE, canonical, read_json, strict_equal
from semantic_reference import expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = expected()
    if args.write:
        (HERE / "semantic-expected.json").write_bytes(canonical(result))
    else:
        strict_equal(result, read_json(HERE / "semantic-expected.json"), "semantic-expected")
    print(f"{len(result['results'])} fixed semantic graphs; {sum(len(r['nodes']) for r in result['results'])} complete node observations; no native replay")


if __name__ == "__main__":
    main()
