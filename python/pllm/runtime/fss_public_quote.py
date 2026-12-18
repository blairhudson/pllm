"""Checkpoint-free FuseFSS source geometry and bounded generated public quotes."""

import json
import math
import struct

from pllm import _native
from pllm.protocols import FuseFssSourceDecoder

from .fss_source import FssSourceError, _FRAME, _document, _rotary_frames


_PROFILE = FuseFssSourceDecoder.DENSE_ROPE_CHECKED_ENERGY_NUMERIC_PROFILE
_GENERATED_Q12_BYTES = 32 << 20
_SINGLE_LAYER_Q12_BYTES = 128 << 20
_F32_FRAME_VALUES = _FRAME // 4
_SCHEDULES = ("tensor-v1", "tensor-rms-v1")


def _builder(config, input_rows, selections):
    return _native.FssSourceBuilder(config, input_rows, selections, _PROFILE, capacity="decoder")


def describe_checked_energy_geometry(config: bytes, *, input_rows: int, selections: int) -> dict:
    """Return native import metadata from config bytes; append no tensor payloads."""
    owner = _builder(config, input_rows, selections)
    try:
        geometry = _document(owner.metadata(), "native import geometry")
        geometry["rms_sites_per_selection"] = sum(
            name.endswith("norm.weight") for name in geometry["source_shapes"]
        )
        return geometry
    finally:
        owner.close()


def describe_generated_checked_energy(
    config: bytes, *, input_rows: int, selections: int, schedule: str,
    single_layer: bool = False,
) -> dict:
    """Price a small Qwen2-shaped zero-weight/unit-RMS source with native ceilings.

    Synthetic weights enter through the normal checked importer in bounded
    frames. Only the joined-ARS description escapes; no execution owner or
    dealer material is created. Explicit single-layer probes allow up to
    128 MiB of generated Q12 values. Config-only geometry can be much larger.
    """
    if schedule not in FuseFssSourceDecoder.TENSOR_SCHEDULES:
        raise FssSourceError("FuseFSS generated quote requires a tensor schedule")
    owner = _builder(config, input_rows, selections)
    try:
        geometry = _document(owner.metadata(), "native import geometry")
        model = json.loads(config)
        if single_layer and model.get("num_hidden_layers") != 1:
            raise FssSourceError("FuseFSS single-layer quote requires exactly one layer")
        limit = _SINGLE_LAYER_Q12_BYTES if single_layer else _GENERATED_Q12_BYTES
        if geometry["source_q12_value_bytes"] > limit:
            raise FssSourceError(f"FuseFSS generated quote exceeds {limit >> 20} MiB of Q12 payload")
        if model.get("model_type") != "qwen2":
            raise FssSourceError("FuseFSS generated quote requires Qwen2 source layout")
        theta = model.get("rope_theta")
        if type(theta) not in (int, float) or not math.isfinite(theta) or theta <= 0:
            raise FssSourceError("FuseFSS generated quote requires explicit positive rope_theta")
        for name, shape in sorted(geometry["source_shapes"].items()):
            count = math.prod(shape)
            value = struct.pack("<f", float(name.endswith("norm.weight")))
            for offset in range(0, count, _F32_FRAME_VALUES):
                owner.append(name, "F32", offset, value * min(_F32_FRAME_VALUES, count - offset))
        for name, shape in sorted(geometry["rotary_shapes"].items()):
            for offset, cosine, sine in _rotary_frames(shape, theta):
                owner.append_rotary(name, offset, cosine, sine)
        return owner.describe_tensor(schedule=schedule, floor_policy="compare-linear")["arms"]["joined_ars"]
    finally:
        owner.close()


def compare_generated_checked_energy(
    config: bytes, *, input_rows: int, selections: int, projection_targets: tuple[bytes, ...] = (),
) -> tuple[dict, list[dict]]:
    """Quote matched schedules and optionally project RMS-only transport deltas.

    The two native walks use the same generated source. Target configs only
    enter geometry preflight, with the same input and selection counts. Mixed
    work and reservations depend on the full graph and are not projected.
    """
    arms = {
        schedule: describe_generated_checked_energy(
            config, input_rows=input_rows, selections=selections, schedule=schedule,
        )
        for schedule in _SCHEDULES
    }
    if not projection_targets:
        return arms, []

    def norm_sites(candidate):
        model = json.loads(candidate)
        width = model.get("hidden_size")
        geometry = describe_checked_energy_geometry(
            candidate, input_rows=input_rows, selections=selections,
        )
        norms = [
            shape for name, shape in geometry["source_shapes"].items()
            if name.endswith("norm.weight")
        ]
        if model.get("model_type") != "qwen2" or not norms or any(shape != [width] for shape in norms):
            raise FssSourceError("FuseFSS RMS projection requires uniform Qwen2 norm shapes")
        padded_rows, = {shape[0] for shape in geometry["rotary_shapes"].values()}
        return (width, padded_rows, model.get("rms_norm_eps")), geometry["rms_sites_per_selection"]

    source_shape, quoted_sites = norm_sites(config)
    projections = []
    for candidate in projection_targets:
        target_shape, target_sites = norm_sites(candidate)
        if target_shape != source_shape:
            raise FssSourceError("FuseFSS RMS projection requires matching width, padded rows and epsilon")
        projections.append(_project_norm_delta(
            arms[_SCHEDULES[0]], arms[_SCHEDULES[1]], quoted_sites, target_sites,
        ))
    return arms, projections


def _project_norm_delta(baseline_quote, parallel_quote, quoted_sites, target_sites):
    if quoted_sites > target_sites:
        raise FssSourceError("FuseFSS invalid RMS site counts")
    if baseline_quote["extent"] != "complete" or parallel_quote["extent"] != "complete":
        raise FssSourceError("FuseFSS RMS projection requires two complete quotes")
    baseline, variant = (arm["floor_transport"] for arm in (baseline_quote, parallel_quote))
    for counter in (
        "peer_frames_per_holder_by_operator",
        "fresh_material_bytes_both_holders_by_operator",
    ):
        before, after = (arm[counter] for arm in (baseline, variant))
        if before.keys() != after.keys() or any(before[k] != after[k] for k in before if k != "norm"):
            raise FssSourceError(f"FuseFSS RMS projection requires matching non-RMS {counter}")
    before, after = (arm["peer_frames_per_holder_by_operator"] for arm in (baseline, variant))
    totals = {
        "peer_sends_per_holder": (before["norm"], after["norm"]),
        **{key: (baseline[key], variant[key]) for key in (
            "peer_frame_bytes_both_holders", "fresh_material_bytes_both_holders",
            "packet_bytes_per_holder_bound", "records_per_holder",
        )},
    }
    projected = {}
    for key, (before, after) in totals.items():
        per_site, remainder = divmod(after - before, quoted_sites)
        if remainder:
            raise FssSourceError(f"FuseFSS {key} delta is not divisible by the RMS site count")
        projected[key] = per_site * target_sites
    return projected


_ROW_LOCAL = frozenset({"embedding", "linear", "norm", "product", "activation", "rotary"})
_RETAINED = frozenset({"scores", "scale", "softmax", "values", "argmax", "validity_mask", "other"})
_LAYER_COUNTERS = (
    "fresh_material_bytes_both_holders",
    "encoded_dcf_bytes_both_holders",
    "triple_bytes_both_holders",
    "peer_frame_bytes_both_holders",
    "peer_frames_per_holder",
)


def compare_generated_kv_replay(config: bytes, *, input_rows: int, schedule: str) -> dict:
    """Price two selections and estimate removing only second-pass row replay.

    Keep padded prefill, both full attention walks and request-wide checks.
    Independently quote the padded and single-row shapes: bounded scheduling
    makes sends nonlinear in row count. The final linear head occurs once in
    each shape, so it cancels in the difference. No KV runtime is constructed.
    """
    def quote(rows, selections):
        arm = describe_generated_checked_energy(
            config, input_rows=rows, selections=selections, schedule=schedule, single_layer=True,
        )
        if arm["extent"] != "complete":
            raise FssSourceError("FuseFSS KV projection requires complete kernel walks")
        return arm

    replay = quote(input_rows, 2)
    padded = quote(input_rows + 1, 1)
    single = quote(1, 1)
    estimate = {}
    for counter in _LAYER_COUNTERS:
        full, batch, row = (
            arm["floor_transport"][counter + "_by_operator"] for arm in (replay, padded, single)
        )
        for groups, arm in zip((full, batch, row), (replay, padded, single), strict=True):
            if (groups.keys() != _ROW_LOCAL | _RETAINED
                    or sum(groups.values()) != arm["floor_transport"][counter]):
                raise FssSourceError(f"FuseFSS inconsistent {counter} attribution")
        if any(full[op] != 2 * batch[op] for op in _ROW_LOCAL):
            raise FssSourceError(f"FuseFSS padded control does not reproduce {counter}")
        projected = {
            op: batch[op] + row[op] if op in _ROW_LOCAL else cost
            for op, cost in full.items()
        }
        estimate[counter + "_by_operator"] = projected
        estimate[counter] = sum(projected.values())
    estimate["mask_and_auxiliary_bytes_both_holders"] = (
        estimate["fresh_material_bytes_both_holders"]
        - estimate["encoded_dcf_bytes_both_holders"]
        - estimate["triple_bytes_both_holders"]
    )
    return {
        "prefix_replay": replay,
        "padded_selection_control": padded,
        "single_row_control": single,
        "resident_kv_full_attention_estimate": estimate,
    }
