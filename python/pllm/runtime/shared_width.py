"""Public admission estimates for a generated shared-decoder width sweep."""

from collections import Counter
from math import prod

from .shared_adaptive import (
    ADAPTIVE_BODY_LIMIT,
    ADAPTIVE_FLOOR_LIMIT,
    ADAPTIVE_KEY_LIMIT,
    _POLICY,
    _encodings,
    allocate_short_floors,
)
from .shared_mpc import ReferenceDealer, SharedMPCError
from .shared_norm_probe import exact_probe_schedule
from .shared_sustained import SustainedFeedbackPlan
from .shared_wide import _KEY_BYTES, _PREDICATES, _SHIFT, _WIDE_BYTES


def quote_shared_width(plan: SustainedFeedbackPlan) -> dict:
    """Price the split-byte/adaptive cycle without issuing one-use material."""
    lookups = []
    schedule = plan.schedule(lookup_stages=lookups)
    slots = tuple(slot for floors, _ in schedule for slot in exact_probe_schedule(floors, "hybrid_tree")[0])
    lookup_slots = [slot for stage in lookups for slot in stage]
    by_operation = Counter()
    for slot in slots:
        by_operation[slot.operation_id.split(".", 2)[-1]] += prod(slot.shape)
    for slot in lookup_slots:
        by_operation[slot.operation_id.split(".", 2)[-1]] += slot.elements
    floor_elements = sum(by_operation.values())
    lookup_keys = sum(slot.key_bytes for slot in lookup_slots)
    lookup_body = sum(slot.body_bytes for slot in lookup_slots)

    wide = sum(prod(slot.shape) for slot in slots if slot.bits == _SHIFT)
    trees = tuple(slot for slot in slots if slot.bits != _SHIFT and slot.method == "hybrid_tree")
    short = tuple(slot for slot in slots if slot.method == "fss")
    core_bytes = 24 * sum(prod(shape) for _, core in schedule for shape in core.values())
    fixed_keys = lookup_keys + wide * _PREDICATES * _KEY_BYTES
    fixed_body = lookup_body + wide * _WIDE_BYTES + core_bytes
    if trees:
        # Stock tree pricing only. Use the counted demand as the quote envelope
        # so refused shapes still report bytes; this issues no material.
        stock = ReferenceDealer("width-quote", opened_element_budget=floor_elements)
        tree = stock._quote_exact_session("0" * 64, trees)
        fixed_keys += tree.per_party_key_bytes
        fixed_body += tree.per_party_material_body_bytes

    options = {slot.operation_id: _encodings(slot, _POLICY.get()) for slot in short}
    minimum = [min(choices, key=lambda item: (item.keys, item.body, item.cost_ns))
               for choices in options.values()]
    baseline_keys = fixed_keys + sum(item.keys for item in minimum)
    baseline_body = fixed_body + sum(item.body for item in minimum)
    limits = dict(floor_elements=ADAPTIVE_FLOOR_LIMIT, key_bytes=ADAPTIVE_KEY_LIMIT, body_bytes=ADAPTIVE_BODY_LIMIT)
    demand = dict(floor_elements=floor_elements, key_bytes=baseline_keys, body_bytes=baseline_body)
    binding = next((name for name, limit in limits.items() if demand[name] > limit), None)
    result = dict(
        status="refused" if binding else "quoted",
        first_binding=binding, limits=limits, baseline_demand=demand,
        lookup_key_bytes=lookup_keys, lookup_body_bytes=lookup_body,
        floor_elements_by_operation=dict(by_operation),
        scheduled_floors=len(slots), lookup_slots=len(lookup_slots),
    )
    if not binding:
        try:
            direct, compact, packed = allocate_short_floors(
                short, reserved_key_bytes=fixed_keys - lookup_keys, reserved_body_bytes=fixed_body - lookup_body,
                max_key_bytes=ADAPTIVE_KEY_LIMIT - lookup_keys, max_body_bytes=ADAPTIVE_BODY_LIMIT - lookup_body,
            )
        except SharedMPCError as exc:
            return dict(result, status="refused", first_binding="allocation", reason=str(exc))
        selected = [item for encoding, names in (
            ("compact", compact), ("dense", direct - compact), ("packed", packed),
        ) for name in names for item in options[name] if item.name == encoding]
        result["allocated_demand"] = dict(
            floor_elements=floor_elements, key_bytes=fixed_keys + sum(item.keys for item in selected),
            body_bytes=fixed_body + sum(item.body for item in selected),
        )
    return result
