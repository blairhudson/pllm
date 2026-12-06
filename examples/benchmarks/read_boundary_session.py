"""Print cumulative covered traffic for each fresh process in a boundary study."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    results = json.loads(args.report.read_text())["results"]
    print("case,process_record,requests,generated_tokens,covered_body_bytes")
    for index, result in enumerate(results, 1):
        execution = result["execution"]
        name = execution["case"]["name"]
        if result["status"] != "completed":
            parser.error(f"{name}: {result['status']}: {execution['failure_code']}")
        report = execution["details"]["report"]
        ledger = report["topology_accounting"]
        total = ledger["startup"]["all_link_serialized_body_bytes"]
        print(f"{name},{index},0,0,{total}")
        tokens = 0
        for count, (run, traffic) in enumerate(zip(
            ledger["runs"], report["traffic_decomposition"]["runs"], strict=True
        ), 1):
            total += run["all_link_serialized_body_bytes"]
            tokens += traffic["generated_output_tokens"]
            print(f"{name},{index},{count},{tokens},{total}")


if __name__ == "__main__":
    main()
