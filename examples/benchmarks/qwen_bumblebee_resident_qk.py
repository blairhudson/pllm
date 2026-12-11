"""BumbleBee radix255/floor25 score admission with projected resident K and V."""

from dataclasses import dataclass
from hashlib import sha256
import json
from threading import Lock
from weakref import WeakKeyDictionary

import numpy as np

from examples.benchmarks import qwen_bumblebee_qk_precision as precision
from examples.benchmarks import qwen_bumblebee_share_handoff as handoff
from examples.benchmarks import qwen_bumblebee_trained_key as key
from examples.benchmarks import qwen_bumblebee_wide_rope as wide


PROFILE = "pllm.bumblebee.layer0-kv-qk.protected-radix255-floor25.v1"
QK_SHA256 = "4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad"
KV_SHA256 = "4ca4e34c16da5d175781d4bd8bab1af4dae14ff6f9dcef0da90d091142b5d455"
QUERY_HEADS = key.WIDTH // key.DIM


@dataclass(frozen=True, eq=False)
class PreparedScore:
    rows: np.ndarray
    sources: tuple
    keys: tuple
    values: tuple
    query_weights: wide.RadixWeights
    query_bias: np.ndarray
    query_planes: tuple
    composition: handoff.RadixKVQueryPlan
    verified_pins: tuple = ()


# Keys use object identity. Abandoned preparations do not retain source arrays.
_issued = WeakKeyDictionary()
_issuance_lock = Lock()


def _check_issued(prepared, *, context, consume=False):
    with _issuance_lock:
        expected = _issued.get(prepared) if type(prepared) is PreparedScore else None
        if expected is None:
            raise ValueError("resident execution identity not issued or already consumed")
        identity = prepared.composition.execution_identity()
        if identity != expected or context != (identity[0] != "score"):
            raise ValueError("resident context execution identity differs from prepared request")
        if consume:
            del _issued[prepared]


def _revoke(prepared):
    with _issuance_lock:
        _issued.pop(prepared, None)


def prepare_generated(rows, gamma, keys, values, query, *, session, request, context=False):
    return _prepare(rows, gamma, (keys, values, query), session, request, context=context)


def prepare_approved_generated(*, session, request, resources):
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    def read():
        rows, gamma, *sources = generated.fixture()
        return rows, gamma, sources, ()

    return _prepare_approved_join(read, session=session, request=request, resources=resources, pinned=False)


def _prepare_approved_join(read, *, session, request, resources, pinned):
    """Price and prepare a joined reader result; no live trained caller yet."""
    from examples.benchmarks import qwen_bumblebee_context_proof as proof
    from examples.benchmarks import qwen_bumblebee_generated_context as generated

    generated._observe_approval_quote(resources, generated.approval_launch_quote(pinned=pinned),
                                      pinned=pinned, launch=True)
    rows, gamma, sources, pins = read()
    if bool(pins) != pinned:
        raise ValueError("context approval source does not match pre-read policy")
    resources.observe()
    prepared = _prepare(rows, gamma, sources, session, request, pins=pins, refined_context=True)
    try:
        approval = proof._ContextApproval(prepared)
        resources.observe()
    except BaseException:
        _revoke(prepared)
        raise
    return prepared, approval


def prepare_pinned(*, cache_root, session, request):
    rows, gamma, sources, pins = _read_joined_source(cache_root)
    return _prepare(rows, gamma, sources, session, request, pins=pins)


def _read_joined_source(cache_root):
    if not cache_root.is_absolute() or ".." in cache_root.parts:
        raise ValueError("composed pinned cache must be absolute without parent traversal")
    pins = key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256, QK_SHA256, KV_SHA256
    rows, gamma, keys, projections, accounting = key._read_bounded_checkpoint(
        expected_source_digest=QK_SHA256, expected_kv_digest=KV_SHA256, include_query=True,
        include_value=True, whole_file_pins=pins[:2], cache_root=cache_root,
    )
    if (accounting["verified_source_sha256"], accounting["verified_kv_sha256"]) != pins[2:]:
        raise ValueError("composed pinned source differs from reviewed selections")
    qw, qb, vw, vb = projections
    verified_pins = (*pins[:2], accounting["verified_source_sha256"], accounting["verified_kv_sha256"])
    return rows, gamma, (keys, (vw, vb), (qw, qb)), verified_pins


def _prepare(rows, gamma, sources, session, request, *, pins=(), context=False, refined_context=False):
    prepared = _describe_radix(rows, gamma, sources, session, request, pins=pins, context=context,
                              refined_context=refined_context)
    with _issuance_lock:
        _issued[prepared] = prepared.composition.execution_identity()
    return prepared


def _describe_radix(rows, gamma, sources, session, request, *, pins=(), context=False, refined_context=False,
                    emitted_planes=None):
    """Build descriptors; supplied generated planes confer no provisioning authority."""
    if context and (pins or refined_context):
        raise ValueError("resident context is generated-only")
    if emitted_planes is not None and (pins or context or not refined_context):
        raise ValueError("sealed emitted planes require the generated refined descriptor")
    if (any(type(value) is not bytes or len(value) != 32 or not any(value) for value in (session, request))
            or session == request):
        raise ValueError("invalid composed radix session or request identity")
    rows, gamma = _source_array(rows, (len(key.SCHEDULE), key.WIDTH)), _source_array(gamma, (key.WIDTH,))
    sources = tuple(
        (_source_array(matrix, (width, key.WIDTH)), _source_array(bias, (width,)))
        for (matrix, bias), width in zip(sources, (key.CHANNELS, key.CHANNELS, key.WIDTH), strict=True)
    )
    # Hash the actual public source arrays in role order, including unquantized
    # biases. Private normalized activations are staged, never hashed into IDs.
    public = tuple(sha256(array.astype("<f4", copy=False).tobytes()).hexdigest()
                   for array in (gamma, *(array for projection in sources for array in projection)))
    plan = sha256(json.dumps([
        PROFILE, key.linear.MODEL, key.linear.REVISION, pins, public, key.TOKENS, key.SCHEDULE,
        rows.shape, [matrix.shape for matrix, _ in sources], "float32",
        key.WIDTH, QUERY_HEADS, key.HEADS, key.DIM, wide.RADIX, wide.RADIX_FLOOR_BITS,
        *(["paired-column-context-v1"] if refined_context else []),
    ], separators=(",", ":")).encode()).digest()
    ids = plan, session, request
    book = wide.codebook("radix255", gamma)
    planes = emitted_planes
    if planes is None:
        planes = tuple(tuple(map(wide._freeze_array, book.encode(row[None]))) for row in rows)
    keys = wide._prepare_radix_kv_planes(sources[0], ids, book, planes, rotate=True, immutable=refined_context)
    values = wide._prepare_radix_kv_planes(sources[1], ids, book, planes, rotate=False, immutable=refined_context)
    kv, _, _, _ = key._radix_kv_schedule((keys[0], keys[-1]), (values[0], values[-1]))
    matrix, bias = sources[2]
    weights = precision._radix_weights(matrix)
    if refined_context:
        weights = wide._immutable_radix_weights(weights)
    query, bias_words, _ = wide.admit_radix(*ids, weights, bias, key.SCHEDULE[-1], book, heads=QUERY_HEADS)
    query.bfv_weight_planes(weights)
    join = handoff.WideQueryPlan(kv.keys, query, len(kv.keys))
    composition = handoff.RadixKVQueryPlan(kv, join, generated_context=context, refined_context=refined_context)
    if context:
        composition.context_plan()
    return PreparedScore(rows, sources, keys, values, weights, wide._freeze_array(bias_words), planes[-1],
                         composition, pins)


def _source_array(array, shape):
    if type(array) is not np.ndarray or array.dtype != np.float32 or array.shape != shape:
        raise ValueError("invalid composed radix source shape or dtype")
    array = wide._freeze_array(array)
    if not np.isfinite(array).all():
        raise ValueError("invalid nonfinite composed radix source")
    return array


def resource_quote(*, pinned=False):
    """Generated/pinned estimates through score retirement and report handoff."""
    base = key.resource_quote()
    lift = wide.supervised_generated_quote()
    steps = len(key.SCHEDULE)
    floor_elements = (2 * steps * key.HEADS + QUERY_HEADS) * key.DIM
    carry_elements = floor_elements * (wide.RADIX_FLOOR_BITS - 1)
    score_elements = QUERY_HEADS * steps * key.DIM
    # Two role-local inventories, uint64 masks with carry bits and 3-vector
    # triples; include equal working copies and bounded Python metadata.
    inventory = 4 * 8 * ((wide.RADIX_FLOOR_BITS + 2) * floor_elements
                         + 3 * (carry_elements + score_elements)) + 4 * key.MIB
    k_bfv = sum(base["process_peak_bytes_estimate"].values()) - base["source_work_bytes_estimate"]
    q_bfv = 2 * (256 * key.MIB + base["key_staging_bytes_per_role_estimate"]
                 + (3 * 256 + 16) * key.coefficient.CIPHERTEXT_BYTES)
    matrix_elements = (2 * key.CHANNELS + key.WIDTH) * key.WIDTH
    arrays = 4 * (matrix_elements + (steps + 2) * key.WIDTH + 2 * key.CHANNELS)
    matrix_and_oracle = 2 * arrays + 64 * matrix_elements + base["source_work_bytes_estimate"]
    custody = sum(lift[name] for name in (
        "row_staging_bytes", "overlapping_pair_provisioning_bytes", "peer_buffer_allowance_bytes",
        "terminal_and_kv_bytes",
    )) + 8 * key.MIB
    backing = key.CHECKPOINT_BYTES if pinned else 0
    launcher = base["launcher_and_report_bytes_estimate"]
    subtotal = max(k_bfv, q_bfv) + matrix_and_oracle + inventory + custody + launcher + backing
    margin = (subtotal + 3) // 4
    reserve = base["host_reserve_bytes"]
    lift_pairs = len(wide.RADIX_PRODUCTS) * floor_elements
    return {
        "source_backing_bytes": backing, "kv_bfv_peak_bytes": k_bfv, "q_bfv_peak_bytes": q_bfv,
        "inventory_bytes": inventory, "matrix_and_oracle_bytes": matrix_and_oracle,
        "custody_bytes": custody, "launcher_and_report_bytes": launcher,
        "floor_mask_elements": floor_elements, "carry_product_elements": carry_elements,
        "score_product_elements": score_elements, "lift_pairs": lift_pairs, "inner_lift_bytes": 1831 * lift_pairs,
        "bfv_replies": len(wide.RADIX_PRODUCTS) * (2 * steps + len(handoff.QUERY_BLOCKS)),
        "framed_bfv_bytes": 38_563_680,
        "subtotal_bytes": subtotal, "margin_bytes": margin, "reserve_bytes": reserve,
        "launch_available_bytes": subtotal + margin + reserve,
    }
