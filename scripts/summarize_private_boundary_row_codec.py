"""Summarize one complete row-codec run and its benchmark plan."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.research import private_boundary_row_codec as study


def _summarize(document, plan):
    study._require(type(plan) is dict and type(plan.get("tiny")) is bool
        and type(plan.get("max_output_tokens")) is int, "row_codec_plan_invalid")
    study._require(plan["schema"] == "pllm.private_boundary_row_codec_plan.v1"
        and document["suite"] == plan["suite"], "row_codec_plan_suite_mismatch")
    pin = study.validate_pair_specs(plan["control"], plan["candidate"],
        max_output_tokens=plan["max_output_tokens"], tiny=plan["tiny"])
    for case, spec in zip(document["suite"]["cases"], (plan["control"], plan["candidate"])):
        study._require(case["target"]["parameters"]["model"]["experiment"] == spec,
                       "row_codec_plan_experiment_mismatch")
    # Replay never reads current checkpoint/certificate files or loads providers.
    expected = study.certificate_accounting(pin, plan["certificate_declaration"], read_artifact=False)
    stored = dict(plan["certificate"])
    stored.pop("artifact_base64")
    expected.pop("artifact_base64")
    study._require(stored.pop("artifact_bytes_verified") is True, "row_codec_certificate_bytes_unverified")
    expected.pop("artifact_bytes_verified")
    study._require(stored == expected, "row_codec_certificate_accounting_mismatch")
    result = study.audit(document, max_output_tokens=plan["max_output_tokens"], tiny=plan["tiny"],
        certificate=plan["certificate"], native_commitments=plan["native_head_commitments"])
    if plan["source_lock_digest"] is not None:
        study._require(result["identity"]["source_lock_digest"] == plan["source_lock_digest"],
                       "row_codec_planned_source_mismatch")
    counts = plan["public_input_counts"]
    study._require(type(counts) is dict and set(counts) == {"tiny" if plan["tiny"] else "150"}
        and all(type(value) is int and value == result["identity"]["tokens"]["input_tokens"]
            for value in counts.values()), "row_codec_planned_input_count_mismatch")
    result["certificate"] = plan["certificate"]
    return result


def summarize(document, plan):
    try:
        return _summarize(document, plan)
    except study.Rejected:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError, RecursionError, OSError) as exc:
        raise study.Rejected("row_codec_plan_missing_or_invalid") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(summarize(study.bounded_json(args.input, 256 << 20),
        study.bounded_json(args.plan, 8 << 20)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
