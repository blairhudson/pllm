"""Material and exchange quotes for existing exact shared graph schedules."""

from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache
from math import prod

from .shared_adaptive import (
    ADAPTIVE_BODY_LIMIT,
    ADAPTIVE_FLOOR_LIMIT,
    ADAPTIVE_KEY_LIMIT,
    AdaptiveComparisonPolicy,
    _encodings,
    adaptive_comparison_policy,
    allocate_short_floors,
)
from .shared_compact_fss import arithmetic_body_bytes
from .shared_contraction import MatrixProduct
from .shared_cycle_wide import CycleLookups
from .shared_global import GlobalFloorSchedule, _least_keys_for_target
from .shared_mpc import ExactSessionSlot, ReferenceDealer, SharedMPCError, ring_opening_payload_bytes
from .shared_norm_probe import _probe_carry_schedule, exact_probe_schedule
from .shared_score_fusion import ScoreFloorFusion
from .shared_sustained import SustainedFeedbackPlan
from .shared_vocabulary_feedback import VocabularyFeedbackPlan
from .shared_wide import (
    _KEY_BYTES, _PREDICATES, _SHIFT, _WIDE_BYTES, _split_payload_bytes, packed_split_body_bytes, packed_split_key_bytes,
)

_LIMITS = dict(floor_elements=ADAPTIVE_FLOOR_LIMIT, key_bytes=ADAPTIVE_KEY_LIMIT, body_bytes=ADAPTIVE_BODY_LIMIT)
_QUOTE_DIGEST = "0" * 64
_QUOTE_SESSION = "0" * 32
_DOMAIN_REFUSALS = {
    "gate fusion exceeds the calibrated quadratic SiLU range": "gate_lookup_domain",
    "gate fusion exceeds the indexed lookup domain limit": "gate_lookup_domain",
    "RMSNorm staircase sum exceeds its supported domain": "norm_lookup_domain",
}


@dataclass(frozen=True, slots=True)
class _Cost:
    floor_elements: int = 0
    key_bytes: int = 0
    body_bytes: int = 0
    exchanges: int = 0
    ring_words: int = 0

    def __add__(self, other):
        return _Cost(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))


def _product(shape):
    if isinstance(shape, MatrixProduct):
        return _Cost(body_bytes=shape.body_bytes, exchanges=1, ring_words=shape.opening_shape[0])
    lanes = prod(shape)
    return _Cost(body_bytes=24 * lanes, exchanges=1, ring_words=2 * lanes)


def _operation_family(name: str) -> str:
    role, _, remainder = name.partition(".")
    if role == "score":
        return "layer0.attention.public_feedback_score"
    if role == "head":
        return "head"
    position, _, operation = remainder.partition(".")
    if position.isdecimal() and (role.startswith("layer") or role in ("vocabulary", "commit")):
        if role == "commit":
            return "commit.embedding" if operation.startswith("embedding.") else "commit"
        return f"{role}.{operation}"
    return name


def _ledger(stages) -> dict:
    operations = defaultdict(_Cost)
    per_step = []
    for stage in stages:
        step = _Cost()
        for name, cost in stage:
            operations[_operation_family(name)] += cost
            step += cost
        per_step.append(step)
    return dict(
        total=asdict(sum(per_step, _Cost())),
        exchanges_by_step=[step.exchanges for step in per_step],
        by_operation={name: asdict(cost) for name, cost in sorted(operations.items())},
    )


def _binding(total: dict) -> list[str]:
    return [name for name, limit in _LIMITS.items() if total[name] > limit]


@lru_cache(maxsize=1024)
def _stock_price(shape, bits, method, low_bits):
    slot = ExactSessionSlot("quote", shape, bits, method, low_bits)
    # Quote even over-budget geometries without admitting or issuing anything.
    return ReferenceDealer(_QUOTE_SESSION, opened_element_budget=prod(shape))._quote_exact_session(
        _QUOTE_DIGEST, (slot,),
    )


def _stock_floor(slot, carries):
    quote = _stock_price(slot.shape, slot.bits, slot.method, slot.low_bits)
    lanes = quote.total_opened_elements
    return _Cost(lanes, quote.per_party_key_bytes, quote.per_party_material_body_bytes,
                 2 + len(carries), lanes + 2 * sum(map(prod, carries.values())))


def quote_binary_graph_scale(
    plan: SustainedFeedbackPlan, *, wide_arithmetic: bool = True, global_allocation: bool = True,
) -> dict:
    """Price binary cycle geometry before issue, with the same allocator as the cycle.

    The minimum-key ledger remains available for shapes over material limits.
    The allocated ledger prices the actual unbatched schedule, including floor
    conversion and carry rounds. Ring words count both Beaver differences but
    omit XOR bits.
    """
    lookup_stages = []
    try:
        schedule = plan.schedule(lookup_stages=lookup_stages)
    except SharedMPCError as exc:
        binding = _DOMAIN_REFUSALS.get(str(exc))
        if binding is None:
            raise
        return dict(status="refused", binding=[binding], limits=_LIMITS.copy(), reason=str(exc))
    return _quote_wide_graph(
        schedule, lookup_stages, wide_arithmetic=wide_arithmetic, global_allocation=global_allocation,
    )


def _quote_wide_graph(
    schedule, lookup_stages, *, wide_arithmetic, global_allocation, packed_controls=False, extra_binding=(),
    continuation_exchange_limit=None, step_exchange_target=None, packed_split_slots=frozenset(),
    packed_split_two_exchange=False, dense_split_tables=False, dense_short_tables=False,
):
    stages = []
    for floors, core in schedule:
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, core, carries))

    policy = AdaptiveComparisonPolicy(step_exchange_target=step_exchange_target)
    short = []
    fixed = []
    for (slots, core, _), lookups in zip(stages, lookup_stages, strict=True):
        costs = [(name, _product(shape)) for name, shape in core.items()]
        for slot in slots:
            lanes = prod(slot.shape)
            if slot.operation_id in packed_split_slots:
                keys = packed_split_key_bytes(lanes, bits=slot.bits, dense_tables=dense_split_tables)
                body = packed_split_body_bytes(
                    lanes, bits=slot.bits, two_exchange=packed_split_two_exchange, dense_tables=dense_split_tables,
                )
                cost = _Cost(lanes, keys, body, 2, lanes) if packed_split_two_exchange else _Cost(
                    lanes, keys, body, 3, 3 * lanes,
                )
            elif slot.bits == _SHIFT and wide_arithmetic:
                keys = arithmetic_body_bytes(slot.bits, lanes, packed_controls=packed_controls)
                cost = _Cost(lanes, keys, keys + 24 * lanes, 1, lanes)
            elif slot.bits == _SHIFT:
                cost = _Cost(lanes, lanes * _PREDICATES * _KEY_BYTES, lanes * _WIDE_BYTES, 3, 3 * lanes)
            elif slot.method == "hybrid_tree":
                cost = _stock_floor(slot, dict(_probe_carry_schedule(slot)))
            else:
                short.append(slot)
                continue
            costs.append((slot.operation_id, cost))
        costs.extend((s.operation_id, _Cost(s.opened_elements, s.key_bytes, s.body_bytes, s.exchanges, s.opened_elements))
                     for s in lookups)
        fixed.append(costs)

    options = {
        slot.operation_id: _encodings(
            slot, policy, pack_short_controls=packed_controls, dense_short_tables=dense_short_tables,
        ) for slot in short
    }

    def with_short_choices(choices):
        for (slots, _, _), costs in zip(stages, fixed, strict=True):
            expanded = list(costs)
            for slot in slots:
                choice = choices.get(slot.operation_id)
                if choice is not None:
                    lanes = prod(slot.shape)
                    expanded.append((slot.operation_id, _Cost(
                        lanes, choice.keys, choice.body, 1 + choice.extra_exchange, lanes,
                    )))
            yield expanded

    minimum = {
        name: min(range(len(choices)), key=lambda i: (choices[i].keys, choices[i].body, choices[i].cost_ns))
        for name, choices in options.items()
    }

    def ledger_for_indices(indices):
        return _ledger(with_short_choices({name: options[name][index] for name, index in indices.items()}))

    baseline = ledger_for_indices(minimum)
    binding = [*_binding(baseline["total"]), *extra_binding]
    result = dict(
        status="refused" if binding else "quoted", binding=binding, limits=_LIMITS.copy(),
        minimum_key=baseline,
        lookup_key_bytes=sum(slot.key_bytes for step in lookup_stages for slot in step),
        lookup_body_bytes=sum(slot.body_bytes for step in lookup_stages for slot in step),
        lookup_conversion_bits=sum(slot.conversion_bits for step in lookup_stages for slot in step),
        lookup_boolean_opening_bits=sum(slot.boolean_opening_bits for step in lookup_stages for slot in step),
    )
    if binding:
        return result

    try:
        lookups = CycleLookups.bind(_QUOTE_DIGEST, lookup_stages, stages) if any(lookup_stages) else None
    except SharedMPCError as exc:
        if "work limit" not in str(exc):
            raise
        return dict(result, status="refused", binding=["lookup_work"], reason=str(exc))
    geometry = GlobalFloorSchedule.from_wide_steps(
        [(slots, core) for slots, core, _ in stages], lookups=lookups, wide_arithmetic=wide_arithmetic,
        packed_split_operations=packed_split_slots, packed_split_two_exchange=packed_split_two_exchange,
        dense_split_tables=dense_split_tables,
    )
    if step_exchange_target is not None:
        result["step_exchange_target"] = step_exchange_target
        if any(stage.fixed_exchanges > step_exchange_target for stage in geometry.stages):
            return dict(result, status="refused", binding=["fixed_exchanges"])
        indices = _least_keys_for_target(geometry.stages, options, minimum, step_exchange_target)
        demand = ledger_for_indices(indices)["total"]
        if binding := _binding(demand):
            return dict(result, status="refused", binding=binding, target_demand=demand)
    if continuation_exchange_limit is not None:
        continuation = geometry.stages[1:]
        fixed_peak = max((step.fixed_exchanges for step in continuation), default=0)
        target = dict(limit=continuation_exchange_limit, fixed_peak=fixed_peak)
        if fixed_peak > continuation_exchange_limit:
            target["binding"] = ["fixed_exchanges"]
        else:
            # Prefill keeps its cheapest encodings; each continuation buys the
            # minimum-cost set of one-exchange upgrades under the same formats.
            indices = _least_keys_for_target(continuation, options, minimum, continuation_exchange_limit)
            demand = ledger_for_indices(indices)["total"]
            target.update(binding=_binding(demand), minimum_key_total=demand)
        result["continuation_limit"] = target
    reserved = sum((cost for stage in fixed for _, cost in stage), _Cost())
    lookup_elements, lookup_keys, lookup_body = lookups.residual if lookups else tuple(_LIMITS.values())
    with adaptive_comparison_policy(policy, global_schedule=geometry if global_allocation else None):
        direct, compact, packed = allocate_short_floors(
            short,
            reserved_key_bytes=reserved.key_bytes - (_LIMITS["key_bytes"] - lookup_keys),
            reserved_body_bytes=reserved.body_bytes - (_LIMITS["body_bytes"] - lookup_body),
            max_key_bytes=lookup_keys, max_body_bytes=lookup_body,
            pack_short_controls=packed_controls, dense_short_tables=dense_short_tables,
        )
    if baseline["total"]["floor_elements"] - (_LIMITS["floor_elements"] - lookup_elements) < 0:
        raise SharedMPCError("wide graph quote omitted lookup elements")
    selected = {name: next(item for item in options[name] if item.name == encoding)
                for encoding, names in (("compact", compact), ("dense", direct - compact), ("packed", packed))
                for name in names}
    result["allocated"] = _ledger(with_short_choices(selected))
    return result


def _single_opening_vocabulary_quote(
    plan, continuation_exchange_limit, step_exchange_target, *, dense_split_tables, dense_short_tables,
):
    lookup_stages = []
    try:
        schedule = plan.schedule(lookups=lookup_stages)
    except SharedMPCError as exc:
        binding = _DOMAIN_REFUSALS.get(str(exc))
        if binding is None:
            raise
        return dict(status="refused", binding=[binding], limits=_LIMITS.copy(), reason=str(exc))

    # One masked ring opening per arithmetic floor and per indexed lookup.
    # Stock narrow carry trees also open Beaver differences; short-floor
    # allocation can add a packed Boolean opening smaller than its ring frame.
    packed_split_slots = plan.packed_split_operations()
    two_exchange = plan.packed_split_two_exchange
    payload = elements = floor_slots = product_slots = 0
    for (floors, core), lookups in zip(schedule, lookup_stages, strict=True):
        slots, _ = exact_probe_schedule(floors, "hybrid_tree")
        products = dict(core)
        for slot in slots:
            if slot.operation_id in packed_split_slots:
                payload = max(payload, _split_payload_bytes(
                    _QUOTE_SESSION, slot.operation_id, 0, slot.shape, two_exchange=two_exchange,
                    dense_tables=dense_split_tables,
                ))
            elif slot.bits != _SHIFT:
                products.update(_probe_carry_schedule(slot))
        openings = (
            *((name, shape, False) for name, shape, _ in floors),
            *((slot.operation_id, slot.active_shape if isinstance(slot, ScoreFloorFusion) else slot.shape, False)
              for slot in lookups if slot.opened_elements),
            *((name, shape, True) for name, shape in products.items()),
        )
        for name, shape, multiply in openings:
            if isinstance(shape, MatrixProduct):
                elements = max(elements, shape.work_elements)
                shape, multiply = shape.opening_shape, False
            payload = max(payload, ring_opening_payload_bytes(_QUOTE_SESSION, name, 0, shape, multiply=multiply))
            elements = max(elements, prod(shape))
        floor_slots += len(floors)
        product_slots += len(core)

    binding = []
    if payload > 128 << 10 or elements > ADAPTIVE_FLOOR_LIMIT:
        binding.append("peer_opening")
    if max(floor_slots, product_slots) > 4096:
        binding.append("wide_opening_slots")
    if sum(map(len, lookup_stages)) > 4096:
        binding.append("lookup_slots")
    result = _quote_wide_graph(
        schedule, lookup_stages, wide_arithmetic=True, global_allocation=True, packed_controls=True,
        extra_binding=binding, continuation_exchange_limit=continuation_exchange_limit,
        step_exchange_target=step_exchange_target,
        packed_split_slots=packed_split_slots, packed_split_two_exchange=two_exchange,
        dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables,
    )
    return dict(
        result, maximum_ring_opening_payload_bytes=payload, maximum_ring_opening_elements=elements,
    )


def quote_vocabulary_graph_scale(
    plan: VocabularyFeedbackPlan, *, continuation_exchange_limit: int | None = None,
    step_exchange_target: int | None = None,
    split_selector_levels: int | None = None, packed_split_two_exchange: bool | None = None,
    dense_split_tables: bool = False, dense_short_tables: bool = False,
) -> dict:
    """Price serial feedback before issue, using packed wide allocation for single opening.

    An optional continuation limit prices the minimum-key geometry meeting that
    limit separately from allocation. In contrast, step_exchange_target sets
    the actual allocation policy for every decision, including prefill.
    The split-selector sensitivity estimates packed split-byte floors at the
    first tournament levels with optional two-exchange composition. Overrides
    are estimates and do not change the supplied execution plan.
    """
    if continuation_exchange_limit is not None and (
        type(continuation_exchange_limit) is not int or continuation_exchange_limit <= 0
        or not plan.vocabulary.single_opening
    ):
        raise ValueError("a positive continuation exchange limit requires single-opening vocabulary")
    if step_exchange_target is not None and (
        type(step_exchange_target) is not int or step_exchange_target <= 0 or not plan.vocabulary.single_opening
    ):
        raise ValueError("a positive step exchange target requires single-opening vocabulary")
    if any(type(flag) is not bool for flag in (dense_split_tables, dense_short_tables)):
        raise ValueError("dense table options must be boolean")
    if (dense_split_tables or dense_short_tables) and not plan.vocabulary.single_opening:
        raise ValueError("dense tables require single-opening vocabulary")
    override = split_selector_levels is not None or packed_split_two_exchange is not None
    if plan.vocabulary.single_opening:
        if override:
            vocabulary = plan.vocabulary
            levels = vocabulary.split_selector_levels if split_selector_levels is None else split_selector_levels
            two_exchange = (vocabulary.packed_split_two_exchange if packed_split_two_exchange is None
                            else packed_split_two_exchange)
            plan = replace(plan, vocabulary=replace(
                vocabulary, split_selector_levels=levels, packed_split_two_exchange=two_exchange,
            ))
        if dense_split_tables and not plan.packed_split_two_exchange:
            raise ValueError("dense split tables require two-exchange comparisons")
        result = _single_opening_vocabulary_quote(
            plan, continuation_exchange_limit, step_exchange_target,
            dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables,
        )
        if dense_split_tables or dense_short_tables:
            result.update(dense_split_tables=dense_split_tables, dense_short_tables=dense_short_tables)
        levels = plan.vocabulary.split_selector_levels
        if levels or split_selector_levels is not None:
            result.update(split_selector_levels=levels)
        if plan.packed_split_two_exchange or packed_split_two_exchange is not None:
            result["packed_split_two_exchange"] = plan.packed_split_two_exchange
        if override:
            result["estimate"] = True
        return result
    if override:
        raise ValueError("split selector levels require single-opening vocabulary")
    costs = []
    peer_payload = 0
    peer_elements = 0

    def record_opening(name, shape, multiply):
        nonlocal peer_payload, peer_elements
        peer_payload = max(peer_payload, ring_opening_payload_bytes(
            _QUOTE_SESSION, name, 0, shape, multiply=multiply,
        ))
        peer_elements = max(peer_elements, prod(shape))

    for (floors, core), comparisons in zip(plan.schedule(), plan.comparison_schedule(), strict=True):
        slots, _ = exact_probe_schedule(floors, "hybrid_tree")
        step = [(name, _product(shape)) for name, shape in core.items()]
        for name, shape in core.items():
            record_opening(name, shape, True)
        for slot in slots:
            carries = dict(_probe_carry_schedule(slot))
            step.append((slot.operation_id, _stock_floor(slot, carries)))
            record_opening(slot.operation_id, slot.shape, False)
            for name, shape in carries.items():
                record_opening(name, shape, True)
        for slot in comparisons:
            quote = slot.quote()
            cost = _Cost(quote.masks, quote.key_bytes, quote.body_bytes, 1, quote.masks)
            record_opening(slot.operation, slot.shape, False)
            for name, shape in slot.carries().items():
                cost += _product(shape)
                record_opening(name, shape, True)
            step.append((slot.operation, cost))
        costs.append(step)
    ledger = _ledger(costs)
    binding = _binding(ledger["total"])
    if peer_payload > 128 << 10 or peer_elements > ADAPTIVE_FLOOR_LIMIT:
        binding.append("peer_opening")
    if plan.vocabulary.algorithm == "radix_fss" and ledger["total"]["exchanges"] > 4096:
        binding.append("radix_opening_slots")
    return dict(
        status="refused" if binding else "quoted", binding=binding, limits=_LIMITS.copy(), ledger=ledger,
        maximum_ring_opening_payload_bytes=peer_payload, maximum_ring_opening_elements=peer_elements,
    )
