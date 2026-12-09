"""Price pinned FuseFSS workloads without admitting execution.

From repository root, after fresh resource-exception USER APPROVAL for the actual
trained import (not covered by GKM9 approval), a future ordinary shell invocation
with a 600000 ms timeout is:

    env -u PYTHONPATH .venv/bin/python examples/papers/fusefss_resource_quote.py \
        --output target/fusefss-resource-quote.json

An explicitly approved finite description-only mixed-work ceiling can instead use:

    env -u PYTHONPATH .venv/bin/python examples/papers/fusefss_resource_quote.py \
        --work-policy mixed-work-40 --output target/fss-resource-quote-work40.json

This option changes only the cumulative mixed-work comparison ceiling to 2^40;
it does not grant a parent reservation, execution admission or a hard host bound.
No output file is selected implicitly; existing partial reports are not replaced
unless their path is explicitly supplied.

Separately approved predicted cumulative peer-frame observation can add
--observe-peer-frames with an explicit separate output such as
target/fss-resource-quote-work40-observe-frames.json. It does not emit frames,
relax actual transport or public-copy/native ceilings, or grant execution.

The trusted factory supplies the shared pinned, local-files-only model, checked
dense-RoPE Q12 profile, decoder capacity, tensor-v1 and batch-v1 unchanged.
This reuses the coordinator's funded source-qualification lifetime: ordinary
memory/disk admission, bounded cleanup custody and cooperative watchdog stop.
Full saved 15/1 envelope funds the 14/1 descriptive cut. Native description is
blocking: neither watchdog nor shell timeout proves hard preemption or RSS safety.
No Client, roles, material issuance or generation are requested here.

Use --workload paper-4x2 to price the Paper 1 geometry with an exact 4/2
funding envelope and the same numeric profile and default ceilings.
Add --floor-policy compare-linear to price joined ARS and split TR/SignExtend
on the same validated graph and chunks. TensorV1 body Linear nodes use padded
rows (5+5 for this workload); this does not price the nominal 4+5 active rows.
Default work refusal still applies; use the separately approved
--work-policy mixed-work-40 for a larger quote.

Complete means the descriptive walk finished, NOT execution admission, even when
no material refusal was reported. Partial fields are raw intra-kernel counters,
NOT a coherent kernel prefix or full demand. Preserve the first material refusal
and stop context; unsupported material_wire_bytes remains null, not zero.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from pllm._cli.targets import resolve_target
from pllm.runtime.fss_source import FssSourceError, describe_source, resolve_client_source
from pllm.runtime.fss_protocol import MATERIAL_BATCH_RECORDS
from pllm.runtime.fss_tape import MaterialTape, MaterialTapeError
from pllm.runtime.fss_transport import _tape_metadata_storage
from pllm.runtime.servers import (
    build_roles, _funded_source_qualification, _fss_qualification_price,
)


def _price_floor_arm(arm):
    census = arm["floor_transport"]
    records = census["records_per_holder"]
    packets = census["packet_bytes_per_holder_bound"]
    guard = census["replay_guard_disk_bytes_per_holder"]
    storage = {
        "tape_bytes_per_holder_bound": None,
        "tape_plus_guard_bytes_both_holders_bound": None,
        "tape_refusal": None,
    }
    try:
        tape = MaterialTape.price(
            records=records, packet_bytes=census["largest_packet_bytes_bound"],
            total_packet_bytes=packets, capacity="decoder",
            metadata_bytes_per_record=census["callback_metadata_bytes_bound"],
            metadata_storage=_tape_metadata_storage("decoder"),
        )
        storage["tape_bytes_per_holder_bound"] = tape.max_file_bytes
        if guard is not None:
            storage["tape_plus_guard_bytes_both_holders_bound"] = 2 * (tape.max_file_bytes + guard)
    except MaterialTapeError as error:
        storage["tape_refusal"] = str(error)

    return {**arm, "execution_admitted": False, "floor_transport": {
        **census, **storage,
        "census_scope": "priced-kernel-prefix" if arm["extent"] == "partial" else "complete",
        "records_both_holders": 2 * records,
        "packet_bytes_both_holders_bound": 2 * packets,
        "peer_frames_both_holders": 2 * census["peer_frames_per_holder"],
        # Even ideal packing cannot exceed the record cap. Byte-driven flushes,
        # singleton delivery and setup/seal can increase the serial exchange count.
        "serial_material_ack_lower_bound": 2 * ((records + MATERIAL_BATCH_RECORDS - 1)
                                                  // MATERIAL_BATCH_RECORDS),
    }}


def resource_quote(*, workload="empty-system", work_policy=None, observe_peer_frames=False, floor_policy=None,
                   memory_budget_bytes=None, memory_safety_margin_percent=25):
    """Return public description scalars without granting execution admission."""
    if type(observe_peer_frames) is not bool:
        raise FssSourceError("FuseFSS observe_peer_frames requires bool")
    if floor_policy is not None and (workload != "paper-4x2" or type(floor_policy) is not str
                                     or floor_policy != "compare-linear"):
        raise FssSourceError("FuseFSS compare-linear requires the pinned paper-4x2 quote")
    factory, input_rows, outputs = {
        "empty-system": ("qwen_empty_system", 14, 1),
        "paper-4x2": ("qwen_checked_tensor_smoke", 4, 2),
    }[workload]
    experiment = resolve_target(
        f"examples/papers/fusefss.py:{factory}",
        factory=True, no_input=True, trust_python=True, output_format="json",
    ).configuration
    if workload == "paper-4x2":
        experiment = experiment.with_params(
            budget__max_input_tokens=input_rows, budget__max_new_tokens=outputs,
        )
    options = {}
    if work_policy is not None:
        options["work_policy"] = work_policy
    if observe_peer_frames:
        options["observe_peer_frames"] = True
    if floor_policy is not None:
        options["floor_policy"] = floor_policy
    # Configuration only: never start the topology, instantiate a Client, create
    # material, obtain a program manifest, or use scalars as fss_imported authority.
    topology = build_roles(experiment, memory_budget_bytes=memory_budget_bytes,
                           memory_safety_margin_percent=memory_safety_margin_percent)

    def resolve(lifecycle):
        return resolve_client_source(experiment, lifecycle=lifecycle,
                                     on_failure=topology._observe_failure)

    def price(source, pins, control):
        return _fss_qualification_price(experiment, source, pins, control,
                                       memory_safety_margin_percent)

    def produce(source, pins, custody, lifecycle):
        return describe_source(experiment, _source=source, _expected_pins=pins,
            _custody=custody, input_rows=input_rows, outputs=outputs, cancelled=topology._stopping.is_set,
            lifecycle=lifecycle, on_failure=topology._observe_failure, **options)

    description, _, _ = _funded_source_qualification(topology, resolve=resolve, price=price,
        produce=produce, consume=lambda value, source, pins: value,
        memory_budget_bytes=memory_budget_bytes,
        memory_safety_margin_percent=memory_safety_margin_percent)
    if floor_policy is not None:
        description = {**description, "floor_policy": floor_policy,
                       "linear_body_row_policy": "padded-to-maximum-sequence",
                       "arms": {name: _price_floor_arm(arm) for name, arm in description["arms"].items()}}
    return {**description, "execution_admitted": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workload", choices=["empty-system", "paper-4x2"], default="empty-system")
    parser.add_argument("--work-policy", choices=["mixed-work-40"], default=None,
                        help="finite source-description-only mixed-work ceiling; not execution admission")
    parser.add_argument("--observe-peer-frames", action="store_true",
                        help="observe cumulative predicted peer frames only; actual transport limits stay hard")
    parser.add_argument("--floor-policy", choices=["compare-linear"],
                        help="compare Linear floor lowerings on the pinned paper-4x2 description")
    args = parser.parse_args(argv)
    payload = json.dumps(resource_quote(workload=args.workload, work_policy=args.work_policy,
                                       observe_peer_frames=args.observe_peer_frames,
                                       floor_policy=args.floor_policy), indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)


if __name__ == "__main__":
    main()
