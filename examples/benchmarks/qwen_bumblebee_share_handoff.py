"""Generated role-local K handoff contract for the existing centered-lift circuit."""

from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
import json

import numpy as np

from examples.benchmarks import qwen_bumblebee_trained_key as key
from pllm.runtime.framing import decode_frame, encode_frame
from pllm.runtime.semantic_attention import _grouped_heads
from pllm.runtime.shared_attention import SharedKVCache
from pllm.runtime.shared_attention_bounds import common_scale_factor, common_scale_qk_bound, signed_qk_code_bound
from pllm.runtime.shared_mpc import SharedTensor


_KIND = "pllm.bumblebee.generated_k_lift.v1"
_QUERY_HEADS = key.WIDTH // key.DIM
_QUERY_SHAPE = (1, _QUERY_HEADS, 1, key.DIM)
_GROUPED_QUERY_HEADS = _grouped_heads(
    np.arange(_QUERY_HEADS, dtype=np.float32).reshape(1, _QUERY_HEADS, 1, 1),
    key.HEADS, _QUERY_HEADS // key.HEADS,
).astype(int).ravel()
_GROUPED_QUERY_HEADS.flags.writeable = False


@dataclass(frozen=True)
class KeyPlan:
    wire_kind = _KIND
    plan: bytes
    session: bytes
    request: bytes
    phase: str
    position: int
    lanes: tuple[tuple[int, Fraction], ...]
    target_scale: Fraction
    shift: int

    def __post_init__(self):
        if (any(type(digest) is not bytes or len(digest) != 32
                for digest in (self.plan, self.session, self.request))
                or type(self.position) is not int or (self.phase, self.position) not in key.SCHEDULE
                or type(self.lanes) is not tuple or len(self.lanes) != key.CHANNELS):
            raise ValueError("invalid generated K binding")
        for lane in self.lanes:
            if (type(lane) is not tuple or len(lane) != 2 or type(lane[0]) is not int
                    or not 0 <= lane[0] <= key.MODULUS // 2):
                raise ValueError("invalid generated K lane bound")
            common_scale_factor(lane[1], self.target_scale, self.shift)

    def operation(self):
        # Canonical exact fractions; equal rounded factors do not imply equal
        # source units. Bind scale and layout as well as the operation position.
        data = [
            _KIND, self.request.hex(), self.phase, self.position, key.KEY_SHAPE,
            _QUERY_HEADS, key.MODULUS, self.shift,
            [self.target_scale.numerator, self.target_scale.denominator],
            [[bound, scale.numerator, scale.denominator] for bound, scale in self.lanes],
        ]
        return sha256(json.dumps(data, separators=(",", ":")).encode()).digest()

    @property
    def lift_scale(self):
        return self.target_scale

    def quote_query_heads(self, query_lanes, *, accumulator_bits):
        """Public score certificates in query-head order for this key row."""
        if len(query_lanes) != _QUERY_HEADS or any(len(head) != key.DIM for head in query_lanes):
            raise ValueError("invalid generated query geometry")
        return tuple(
            common_scale_qk_bound(
                query_lanes[query_head], self.lanes[kv * key.DIM:(kv + 1) * key.DIM],
                target_scale=self.target_scale, shift=self.shift, source_modulus=key.MODULUS,
                accumulator_bits=accumulator_bits,
            )
            for kv, group in enumerate(_GROUPED_QUERY_HEADS.reshape(key.HEADS, -1))
            for query_head in group
        )


def bind_bfv_rows(plan, session, request, activation, weights, projections, *, target_scale, shift):
    """Bind the actual admitted BFV coefficient units and bias-inclusive public bounds."""
    bindings = []
    for (phase, position), activation_scale, projection in zip(
        key.SCHEDULE, activation.scales, projections, strict=True,
    ):
        (diagonal, cross, partner), _, bits, bias, bound = projection
        dot = 127 * np.abs(weights.values.astype(np.int64)).sum(axis=1) + np.abs(bias)
        lane_bounds = np.abs(diagonal[0]) * dot + np.abs(cross[0]) * dot[partner]
        if int(lane_bounds.max()) != bound:
            raise ValueError("generated BFV lane bounds differ from projection admission")
        scales = np.maximum(weights.scales, weights.scales[partner])
        lanes = tuple(
            (int(limit), Fraction(float(activation_scale)) * Fraction(float(scale)) / (1 << bits))
            for limit, scale in zip(lane_bounds, scales, strict=True)
        )
        bindings.append(KeyPlan(plan, session, request, phase, position, lanes, target_scale, shift))
    return tuple(bindings)


def _header(binding, role):
    if type(role) is not int or role not in (0, 1):
        raise ValueError("invalid generated K role")
    return {
        "kind": binding.wire_kind,
        "plan": binding.plan, "session": binding.session,
        "operation": binding.operation(), "role": role,
    }


def key_frame(binding, role, local_residues):
    """Encode one party's bound BFV K row in existing integer key layout."""
    if (type(local_residues) is not np.ndarray or local_residues.shape != key.KEY_SHAPE
            or local_residues.dtype != key.linear.SHARE_DTYPE or np.any(local_residues >= key.MODULUS)):
        raise ValueError("noncanonical generated K residues")
    return encode_frame(_header(binding, role), local_residues.tobytes())


QUERY_BLOCKS = ((0, 256), (256, 256), (512, 256), (768, 128))


@dataclass(frozen=True)
class QueryPlan:
    """One generated decode query against a committed resident K generation."""

    keys: tuple[KeyPlan, ...]
    lanes: tuple[tuple[int, Fraction], ...]
    generation: int

    def __post_init__(self):
        if (type(self.keys) is not tuple or type(self.lanes) is not tuple
                or any(type(lane) is not tuple for lane in self.lanes)
                or tuple((k.phase, k.position) for k in self.keys) != key.SCHEDULE
                or type(self.generation) is not int or self.generation != len(self.keys)
                or len(self.lanes) != _QUERY_HEADS * key.DIM):
            raise ValueError("invalid generated Q schedule, generation or geometry")
        decode = self.keys[-1]
        identity = decode.plan, decode.session, decode.request, decode.target_scale, decode.shift
        if any((k.plan, k.session, k.request, k.target_scale, k.shift) != identity for k in self.keys):
            raise ValueError("generated Q and resident K identities differ")
        for k in self.keys:
            k.quote_query_heads(self.heads(self.lanes), accumulator_bits=64)

    @staticmethod
    def heads(lanes):
        return tuple(lanes[i:i + key.DIM] for i in range(0, len(lanes), key.DIM))

    def operation(self):
        decode = self.keys[-1]
        data = [
            "generated.bfv.decode_query.v1", self.generation, decode.position, _QUERY_HEADS, key.DIM,
            QUERY_BLOCKS,
            [k.operation().hex() for k in self.keys],
            [[bound, scale.numerator, scale.denominator] for bound, scale in self.lanes],
        ]
        return sha256(json.dumps(data, separators=(",", ":")).encode()).digest()

    def score_operation(self):
        return f"{self.operation().hex()}.raw_qk"

    def aligned_heads(self):
        decode = self.keys[-1]
        return self.heads(tuple(
            (round(Fraction(bound * common_scale_factor(scale, decode.target_scale, decode.shift),
                            1 << decode.shift)), decode.target_scale)
            for bound, scale in self.lanes
        ))


@dataclass(frozen=True)
class WideQueryPlan:
    """Generated raw-dot decode join, admitted before either role provisions material."""

    keys: tuple
    projection: object
    generation: int
    score_bounds: tuple = field(init=False)

    def __post_init__(self):
        from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection, RawDotPlan

        q = self.projection
        radix = type(q) is RadixProjection
        if (type(self.keys) is not tuple or type(self.generation) is not int
                or self.generation != len(key.SCHEDULE) or len(self.keys) != self.generation
                or type(q) not in (RawDotPlan, RadixProjection) or any(type(k) is not type(q) for k in self.keys)
                or (q.phase, q.position) != key.SCHEDULE[-1] or q.shape != _QUERY_SHAPE
                or tuple((k.phase, k.position) for k in self.keys) != key.SCHEDULE
                or q.codebook is None or q.codebook.profile != ("radix255" if radix else "int8")):
            raise ValueError("invalid wide Q schedule, generation or geometry")
        k_scale = self.keys[0].target_scale
        for projection in (q, *self.keys):
            is_query = projection is q
            shape = _QUERY_SHAPE if is_query else key.KEY_SHAPE
            if projection.rotate is not True:
                raise ValueError("wide Q/K projections require RoPE")
            projection.validate_scale()
            if (projection.shape != shape or len(projection.wide_bounds) != shape[1] * key.DIM
                    or (projection.plan, projection.session, projection.request, projection.codebook)
                    != (q.plan, q.session, q.request, q.codebook)
                    or (not is_query and projection.target_scale != k_scale)):
                raise ValueError("wide Q/K identity or scale differs")
        q_heads = QueryPlan.heads(q.floor_bounds if radix else q.wide_bounds)
        k_heads = tuple(QueryPlan.heads(k.floor_bounds if radix else k.wide_bounds) for k in self.keys)
        repeats = _QUERY_HEADS // key.HEADS
        object.__setattr__(self, "score_bounds", tuple(
            tuple(signed_qk_code_bound(head, row[i // repeats], accumulator_bits=64) for row in k_heads)
            for i, head in enumerate(q_heads)
        ))

    def operation(self):
        data = ["generated.raw_dot_decode_query.v1", self.generation, self.projection.operation().hex(),
                [k.operation().hex() for k in self.keys]]
        return sha256(json.dumps(data, separators=(",", ":")).encode()).digest()

    def score_operation(self):
        return f"{self.operation().hex()}.raw_qk"

    def lane_header(self, role):
        if type(role) is not int or role not in (0, 1):
            raise ValueError("invalid wide Q role")
        return {"kind": "generated.raw_dot_decode_query.v1", "operation": self.operation(), "role": role}

    def frame(self, role, residues):
        _check_query_residues(residues)
        return encode_frame(self.lane_header(role), residues.tobytes())

    def exact_slots(self):
        from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection

        if type(self.projection) is not RadixProjection:
            return ()
        return _radix_floor_slots((*self.keys, self.projection))


def _radix_floor_slots(rows):
    from examples.benchmarks.qwen_bumblebee_wide_rope import RADIX_FLOOR_BITS
    from pllm.runtime.shared_mpc import ExactSessionSlot

    return tuple(ExactSessionSlot(row.floor_operation(), row.shape, RADIX_FLOOR_BITS, "beaver") for row in rows)


@dataclass(frozen=True)
class RadixKVPlan:
    """Bind ordered K/V cohorts and independently scaled exact floors."""

    keys: tuple
    values: tuple
    _operation: bytes = field(init=False, repr=False)

    def __post_init__(self):
        from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection

        if (type(self.keys) is not tuple or type(self.values) is not tuple
                or len(self.keys) != len(key.SCHEDULE) or len(self.values) != len(self.keys)):
            raise ValueError("invalid generated radix KV schedule")
        root = self.keys[0]
        if type(root) is not RadixProjection:
            raise ValueError("invalid generated radix KV schedule")
        for rows, rotate in ((self.keys, True), (self.values, False)):
            for row, step in zip(rows, key.SCHEDULE, strict=True):
                if (type(row) is not RadixProjection or row.rotate is not rotate
                        or row.shape != key.KEY_SHAPE or (row.phase, row.position) != step
                        or (row.plan, row.session, row.request, row.codebook) !=
                           (root.plan, root.session, root.request, root.codebook)
                        or row.floor_scale != rows[0].floor_scale):
                    raise ValueError("generated radix KV row binding differs")

        object.__setattr__(self, "_operation", sha256(b"generated.bfv.radix255-kv.v1\0" + b"".join(
            k.operation() + v.operation() for k, v in zip(self.keys, self.values, strict=True)
        )).digest())

    def operation(self):
        return self._operation

    def exact_slots(self):
        return _radix_floor_slots(row for pair in zip(self.keys, self.values, strict=True) for row in pair)


@dataclass(frozen=True)
class RadixKVQueryPlan:
    """Score-only composition sharing one K schedule, owner and exact admission."""

    kv: RadixKVPlan
    query: WideQueryPlan
    generated_context: bool = False
    refined_context: bool = False

    def __post_init__(self):
        if (type(self.kv) is not RadixKVPlan or type(self.query) is not WideQueryPlan
                or self.query.keys != self.kv.keys or (self.generated_context and self.refined_context)):
            raise ValueError("radix Q and projected KV must bind the same K schedule")

    @property
    def projection(self):
        return self.query.projection

    @property
    def score_shape(self):
        return (1, _QUERY_HEADS, 1, self.query.generation, key.DIM)

    def operation(self):
        return sha256(b"generated.bfv.radix255-kv-query.v1\0" + self.kv.operation()
                      + self.query.operation()
                      + (b"\0producer-box-context-v1" if self.refined_context else b"")).digest()

    def execution_identity(self):
        mode = ("refined-context" if self.refined_context else
                "generated-context" if self.generated_context else "score")
        q = self.projection
        return mode, q.plan, q.session, q.request, self.operation()

    def score_operation(self):
        return f"{self.operation().hex()}.raw_qk"

    def exact_slots(self):
        return (*self.kv.exact_slots(), *_radix_floor_slots((self.projection,)))

    def scale_fingerprint(self):
        return sha256(b"".join(row.operation() for row in self.kv.keys) + self.operation()).hexdigest()

    def context_plan(self):
        from pllm.runtime.shared_context import ExactDecodeContext

        if not self.generated_context:
            raise ValueError("resident context requires generated-only admission")
        return ExactDecodeContext(
            f"{self.score_operation()}.sum", self.projection.floor_scale * self.kv.keys[0].floor_scale,
            self.query.score_bounds, tuple(row.operation().hex() for row in self.kv.values),
            self.kv.values[0].floor_scale, tuple(row.floor_bounds for row in self.kv.values),
        )

    def context_fingerprint(self, context):
        return sha256(bytes.fromhex(self.scale_fingerprint()) + context.operation("context").encode()).hexdigest()


def _check_query_residues(residues):
    if (type(residues) is not np.ndarray or residues.shape != (1, _QUERY_HEADS * key.DIM)
            or residues.dtype != key.linear.SHARE_DTYPE or np.any(residues >= key.MODULUS)):
        raise ValueError("noncanonical generated Q residues")


def _radix_header(binding, role, digits, join):
    if type(role) is not int or role not in (0, 1):
        raise ValueError("invalid radix product role")
    return {"kind": "generated.bfv.radix255-residue.v1", "operation": binding.product_order().operation(*digits),
            "role": role, "join": join, "plan": binding.plan, "session": binding.session}


def radix_frame(binding, role, digits, residues, *, join=None):
    """Bind a validated BFV block cohort after role-local assembly."""
    if (type(residues) is not np.ndarray or residues.shape != binding.shape
            or residues.dtype != key.linear.SHARE_DTYPE or np.any(residues >= key.MODULUS)):
        raise ValueError("noncanonical radix product residues")
    return encode_frame(_radix_header(binding, role, digits, join), residues.tobytes())


def _check_radix_reply(binding, role, digits, join, frame):
    expected = _radix_header(binding, role, digits, join)
    size = binding.heads * key.DIM * key.linear.SHARE_DTYPE.itemsize
    decoded = decode_frame(frame, max_header=key.linear.SHARE_HEADER_LIMIT, max_payload=size)
    if decoded.header != expected or type(decoded.header.get("role")) is not int or len(decoded.payload) != size:
        raise ValueError("radix product frame binding differs")
    residues = np.frombuffer(decoded.payload, dtype=key.linear.SHARE_DTYPE)
    if np.any(residues >= key.MODULUS):
        raise ValueError("noncanonical radix product residues")
    return expected["operation"], residues


def _radix_query_input(planes, product):
    return planes[product.digits[0]]


def _complete_radix_query_reply(consume, residues, *metrics):
    return consume(residues, *metrics)


@dataclass(frozen=True)
class LocalKeyRow:
    binding: KeyPlan
    role: int
    words: bytes

    def kv_row(self):
        """Read-only ring64 share with the existing KV head/sequence geometry."""
        return np.frombuffer(self.words, dtype="<u8").reshape(key.KEY_SHAPE)


class KeyHandoff:
    """One-use, role-local consumer. Transport owns circuit material and peer exchange."""

    def __init__(self, binding, role):
        self._binding = binding
        self._header = _header(binding, role)
        self._spent = False

    async def consume(self, frame, lift_lane):
        """Invoke role-local centered lift; return only the completed local KV row.

        ``lift_lane`` receives (role, residue, modulus, factor, shift, context).
        Context fields match Rust ``shared_rescale_reference::Context``. The
        caller supplies a role-local transport, not a reconstruction function.
        """
        if self._spent:
            raise ValueError("generated K handoff already consumed")
        self._spent = True
        if type(frame) is not bytes:
            raise ValueError("generated K handoff requires immutable frame bytes")
        decoded = decode_frame(
            frame, max_header=key.linear.SHARE_HEADER_LIMIT, max_payload=key.SHARE_BYTES,
        )
        header, payload = decoded.header, decoded.payload
        if (header != self._header or type(header.get("role")) is not int or len(payload) != key.SHARE_BYTES):
            raise ValueError("generated K handoff binding differs")
        residues = np.frombuffer(payload, dtype=key.linear.SHARE_DTYPE)
        if np.any(residues >= key.MODULUS):
            raise ValueError("noncanonical generated K residues")
        binding = self._binding
        operation = self._header["operation"]
        role = self._header["role"]
        words = await _lift_residues(binding, operation, binding.lanes, role, residues, lift_lane)
        return LocalKeyRow(binding, role, words)


async def _lift_residues(binding, operation, lanes, role, residues, lift_lane):
    words = bytearray()
    for lane, (residue, (_, scale)) in enumerate(zip(residues, lanes, strict=True)):
        factor = common_scale_factor(scale, binding.lift_scale, binding.shift)
        word = await lift_lane(
            role, int(residue), key.MODULUS, factor, binding.shift,
            {"plan": binding.plan, "session": binding.session, "operation": operation,
             "first_tensor_index": lane},
        )
        if type(word) is not int or not 0 <= word < 1 << 64:
            raise ValueError("centered lift returned an invalid local ring64 share")
        words += word.to_bytes(8, "little")
    return bytes(words)


class NativeKeyCache:
    """Generated-only role-local centered lift and shared KV append."""

    def __init__(self, compute, bindings, *, query=None, resident=None, projected_kv=None, composition=None,
                 context=None, context_approval=None):
        self._bindings = tuple(bindings)
        schedule = tuple((binding.phase, binding.position) for binding in self._bindings)
        raw = bool(self._bindings) and self._bindings[0].wire_kind != _KIND
        raw_decode = raw and schedule == key.SCHEDULE[-1:]
        if (not schedule or any((binding.wire_kind != _KIND) != raw for binding in self._bindings)
                or schedule != (key.SCHEDULE[-1:] if raw_decode else key.SCHEDULE[:len(schedule)])
                or (raw and not raw_decode and schedule != key.SCHEDULE)):
            raise ValueError("generated KV schedule must be a nonempty benchmark prefix")
        if query is not None and (type(query) is not (WideQueryPlan if raw else QueryPlan) or raw_decode):
            raise ValueError("Q binding does not support this KV schedule")
        from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection

        radix = type(self._bindings[0]) is RadixProjection
        if composition is not None:
            if (type(composition) is not RadixKVQueryPlan or not radix or resident is not None
                    or query is not None or projected_kv is not None):
                raise ValueError("invalid composed radix KV/Q owner")
            projected_kv = composition.kv
        if projected_kv is not None and (type(projected_kv) is not RadixKVPlan
                or projected_kv.keys != self._bindings or query is not None or raw_decode):
            raise ValueError("generated projected KV commitment differs")
        exact = composition or projected_kv or query
        refined = composition is not None and composition.refined_context
        if refined:
            from examples.benchmarks.qwen_bumblebee_context_proof import _ContextApproval

            if type(context_approval) is not _ContextApproval:
                raise ValueError("resident context requires a claimed approval")
            context_approval.check(composition, context)
        else:
            if context_approval is not None:
                raise ValueError("unexpected resident context approval")
            if composition is not None and composition.generated_context != (context is not None):
                raise ValueError("resident context owner does not match generated admission")
            if context is not None and (composition is None or context != composition.context_plan()):
                raise ValueError("generated context does not bind the resident QK/KV composition")
        if (radix and (exact is None or compute.truncation_method != "exact"
                        or compute.preprocessing.exact_admission is None
                        or compute.preprocessing.exact_admission.slots != (
                            exact.exact_slots() + (context.exact_slots() if context is not None else ())))):
            raise ValueError("radix join requires its peer-bound exact floor schedule")
        if (resident is not None) != raw_decode:
            raise ValueError("only a standalone wide decode requires a resident KV prefix")
        commitment = compute.peer.state.commitment
        operations = b"".join(binding.operation() for binding in self._bindings)
        if query is not None:
            if query.keys != self._bindings:
                raise ValueError("generated Q commitment differs from resident K schedule")
            operations += query.operation()
        if projected_kv is not None:
            operations += projected_kv.operation()
        scale_fingerprint = sha256(operations).hexdigest()
        if composition is not None:
            scale_fingerprint = (composition.scale_fingerprint() if context is None
                                 else composition.context_fingerprint(context))
            if refined:
                scale_fingerprint = context_approval.fingerprint
            admission = compute.preprocessing.exact_admission
            if (commitment.schedule_digest != admission.schedule_digest
                    or commitment.graph_fingerprint != admission.graph_digest):
                raise ValueError("composed radix KV/Q exact admission digest differs")
        if (
            any(
                binding.plan.hex() != commitment.model_fingerprint
                or binding.session.hex() != commitment.session_id
                or binding.request.hex() != commitment.graph_fingerprint
                for binding in self._bindings
            )
            or commitment.scale_fingerprint != scale_fingerprint
        ):
            raise ValueError("generated KV peer commitment differs")
        self._compute = compute
        self._next = 0
        self._low_dot = None
        self._radix_dot = None
        self._busy = False
        self._retired = False
        self._query = composition or query
        self._composition = composition
        self._context = context
        self._context_approval = context_approval
        self._query_spent = False
        self._projected_kv = projected_kv
        self._pending_key = None
        self._cache = SharedKVCache(compute.runtime.session_id, compute.runtime.party,
                                     len(key.SCHEDULE) if raw_decode else len(schedule))
        if raw_decode:
            for keys, values in resident:
                if keys.shape != key.KEY_SHAPE or keys.scale != self._bindings[0].target_scale.denominator:
                    raise ValueError("wide decode resident row differs")
                self._cache.append(keys, values)
            if self._cache.key is None or self._cache.key.shape[2] != len(key.SCHEDULE) - 1:
                raise ValueError("wide decode resident prefix differs")
            for tensor in self._cache.tensors():
                tensor.values.flags.writeable = False
        if refined:
            context_approval.attach(compute.runtime.party)

    async def append(self, binding, frame, value, take_endpoint, *, client_bias=None, limb=None, digits=None):
        """Take one native endpoint per lane; the dealer receives no residue."""
        if self._busy:
            raise ValueError("generated KV append already active")
        if self._retired:
            raise ValueError("generated KV owner retired")
        if self._projected_kv is not None:
            raise ValueError("generated projected KV requires bound K/V cohorts")
        self._busy = True
        peer = self._compute.peer
        role = self._cache.party
        try:
            from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection

            radix = type(binding) is RadixProjection
            scale = binding.floor_scale if radix else binding.target_scale.denominator
            if (self._next >= len(self._bindings) or binding != self._bindings[self._next]
                    or binding.target_scale.numerator != 1 or scale < 2 or scale & (scale - 1)
                    or value.session_id != self._cache.session_id or value.party != role
                    or value.shape != key.KEY_SHAPE or value.scale != scale
                    or (self._cache.key is not None and self._cache.key.scale != scale)):
                raise ValueError("generated KV append binding differs")
            operation = binding.operation().hex()
            coded = getattr(binding, "codebook", None) is not None
            if not radix and (coded != (limb is not None) or digits is not None):
                raise ValueError("generated raw-dot limb presence differs")
            if radix:
                if limb is not None:
                    raise ValueError("radix K does not accept legacy limbs")
                keys = await self._consume_radix(binding, frame, digits, take_endpoint, client_bias, join=None)
                if keys is None:
                    return None
            else:
                if limb is not None:
                    limbs = binding.limbs()
                    if limb != limbs[int(self._low_dot is not None)]:
                        raise ValueError("generated raw-dot limb out of order")
                row = await KeyHandoff(binding if limb is None else limb, role).consume(
                    frame, lambda *lane: self._lift_lane(take_endpoint, *lane),
                )
                words = row.kv_row()
                if limb is not None and len(limbs) == 2:
                    if self._low_dot is None:
                        self._low_dot = words
                        return None
                    words = self._low_dot + limb.multiplier * words
                    self._low_dot = None
                if binding.wire_kind != _KIND:
                    words = binding.wide_row(role, words, client_bias)
                elif client_bias is not None:
                    raise ValueError("post-RoPE K cannot accept a second bias")
                keys = SharedTensor(self._cache.session_id, operation, role, words, scale)
            await self._commit_row(keys, value, operation)
            if binding.wire_kind != _KIND:
                keys.values.flags.writeable = False
                return keys
        except BaseException:
            self._low_dot = None
            self._clear_radix()
            self._retired = True
            peer.state.abort("generated KV append failed")
            self._compute.preprocessing.cancel()
            await peer.close()
            raise
        finally:
            self._busy = False

    async def _commit_row(self, keys, values, operation):
        # Stage both complete local shares before either side advertises readiness.
        staged = SharedKVCache(self._cache.session_id, self._cache.party, self._cache.maximum_tokens,
                               self._cache.key, self._cache.value)
        staged.append(keys, values, independent_units=self._projected_kv is not None)
        for tensor in staged.tensors():
            tensor.values.flags.writeable = False
        if await self._compute.peer.exchange("centered_lift.kv_ready", operation, b"") != b"":
            raise ValueError("invalid generated KV readiness frame")
        self._cache = staged
        self._next += 1

    async def consume_kv(self, binding, frame, digits, take_endpoint, *, client_bias=None):
        """Consume K then V for one row; a completed K is private staging until V is ready."""
        plan = self._projected_kv
        if self._busy or self._retired or plan is None:
            raise ValueError("generated projected KV owner unavailable")
        self._busy = True
        peer = self._compute.peer
        try:
            rows = plan.values if self._pending_key is not None else plan.keys
            if self._next >= len(rows) or binding != rows[self._next]:
                raise ValueError("generated projected KV cohort differs")
            local = await self._consume_radix(binding, frame, digits, take_endpoint, client_bias,
                                              join=(self._composition or plan).operation())
            if local is not None:
                if self._pending_key is None:
                    self._pending_key = local
                else:
                    await self._commit_row(self._pending_key, local, binding.operation().hex())
                    self._pending_key = None
        except BaseException:
            self._pending_key = None
            self._clear_radix()
            self._retired = True
            peer.state.abort("generated projected KV append failed")
            self._compute.preprocessing.cancel()
            await peer.close()
            raise
        finally:
            self._busy = False

    async def consume_kv_reply(self, phase, position, residues, product, take_endpoint, *, client_bias=None):
        """Owned BFV sink after role-local masked reply validation."""
        if self._context_approval is not None:
            self._context_approval.require_pair()
        plan = self._projected_kv
        if plan is None:
            raise ValueError("generated projected KV owner unavailable")
        binding = product.projection
        frame = None
        if (phase, position) == (binding.phase, binding.position):
            try:
                frame = radix_frame(binding, self._cache.party, product.digits, residues,
                                    join=(self._composition or plan).operation())
            except ValueError:
                # Route malformed replies through the common abort/retirement path.
                pass
        await self.consume_kv(binding, frame, product.digits, take_endpoint, client_bias=client_bias)

    async def _lift_lane(self, take_endpoint, role, residue, modulus, factor, shift, context):
        peer = self._compute.peer
        endpoint = take_endpoint(role, modulus, factor, shift, context)
        lane = context["first_tensor_index"]
        index = f"{context['operation'].hex()}.{lane}"
        try:
            outbound = endpoint.start(
                self._cache.party, residue, modulus, factor, shift,
                context["plan"], context["session"], context["operation"], lane,
            )
            inbound = await peer.exchange("centered_lift.input", f"{index}.input", outbound)
            outbound, word = endpoint.advance(inbound)
            if type(outbound) is not bytes or word is not None:
                raise ValueError("unexpected centered lift input phase")
            inbound = await peer.exchange("centered_lift.labels", f"{index}.labels", outbound)
            outbound, word = endpoint.advance(inbound)
            if outbound is not None or type(word) is not int:
                raise ValueError("unexpected centered lift completion phase")
            return word
        finally:
            endpoint.cancel()

    def _clear_radix(self):
        if self._radix_dot is not None:
            self._radix_dot.cancel()
            self._radix_dot = None

    async def _consume_radix(self, binding, frame, digits, take_endpoint, client_bias, *, join):
        from examples.benchmarks.qwen_bumblebee_wide_rope import LocalRadixDot, RADIX_FLOOR_BITS, RADIX_PRODUCTS

        role, session = self._cache.party, self._cache.session_id
        if self._radix_dot is None:
            self._radix_dot = LocalRadixDot(binding.product_order(), session, role, binding.shape)
        if (type(digits) is not tuple or len(digits) != 2 or any(type(d) is not int for d in digits)
                or digits != self._radix_dot.next_digits or type(frame) is not bytes):
            raise ValueError("invalid staged radix product order or frame")
        if digits != RADIX_PRODUCTS[-1] and client_bias is not None:
            raise ValueError("radix bias is accepted only on the final product")
        operation, residues = _check_radix_reply(binding, role, digits, join, frame)
        lanes = tuple((bound, binding.lift_scale) for bound in binding.weight_limb_bounds[digits[1]])
        words = await _lift_residues(binding, operation, lanes, role, residues,
                                     lambda *lane: self._lift_lane(take_endpoint, *lane))
        dot = self._radix_dot.consume(SharedTensor(session, operation.hex(), role,
                                                    np.frombuffer(words, dtype="<u8").reshape(binding.shape)))
        if dot is None:
            return None
        self._clear_radix()
        wide = SharedTensor(session, binding.operation().hex(), role,
                            binding.wide_row(role, dot, client_bias), binding.target_scale.denominator)
        return await self._compute.truncate_exact(wide, binding.floor_operation(),
                                                  bits=RADIX_FLOOR_BITS, signed_bound=max(binding.wide_bounds))

    async def consume_query(self, binding, role, residues, take_endpoint, *, client_bias=None, digits=None):
        """Lift a complete local BFV Q cohort and score against its committed K."""
        if self._context_approval is not None:
            self._context_approval.require_pair()
        if self._busy or self._retired:
            raise ValueError("generated Q owner unavailable")
        self._busy = True
        peer = self._compute.peer
        try:
            generation = binding.query.generation if type(binding) is RadixKVQueryPlan else getattr(
                binding, "generation", None)
            if (self._query_spent or binding is None or binding != self._query or self._pending_key is not None
                    or generation != self._next or type(role) is not int or role != self._cache.party):
                raise ValueError("generated Q binding or resident generation differs")
            from examples.benchmarks.qwen_bumblebee_wide_rope import RadixProjection

            wide = isinstance(binding, (WideQueryPlan, RadixKVQueryPlan))
            operation = binding.operation()
            if wide and type(binding.projection) is RadixProjection:
                query = await self._consume_radix(binding.projection, residues, digits, take_endpoint,
                                                  client_bias, join=operation)
                if query is None:
                    return None
                if self._composition is not None:
                    keys, values = self._cache.tensors()
                    shape = (1, key.HEADS, generation, key.DIM)
                    if (keys.shape != shape or values.shape != shape or keys.scale != binding.kv.keys[0].floor_scale
                            or values.scale != binding.kv.values[0].floor_scale
                            or query.scale != binding.projection.floor_scale):
                        raise ValueError("composed radix KV/Q resident geometry or floor unit differs")
                self._query_spent = True
                if await peer.exchange("centered_lift.q_ready", operation.hex(), b"") != b"":
                    raise ValueError("invalid generated Q readiness frame")
                scores = await self._score_resident(query, operation=binding.score_operation())
                if self._context is not None:
                    return await self._context.run(self._compute, scores, values)
                return scores
            if digits is not None:
                raise ValueError("legacy Q does not accept radix products")
            self._query_spent = True
            if wide:
                size = key.WIDTH * key.linear.SHARE_DTYPE.itemsize
                if type(residues) is not bytes:
                    raise ValueError("wide Q requires immutable frame bytes")
                frame = decode_frame(residues, max_header=key.linear.SHARE_HEADER_LIMIT, max_payload=size)
                if (frame.header != binding.lane_header(role) or type(frame.header.get("role")) is not int
                        or len(frame.payload) != size):
                    raise ValueError("wide Q frame binding differs")
                residues = np.frombuffer(frame.payload, dtype=key.linear.SHARE_DTYPE).reshape(1, key.WIDTH)
            _check_query_residues(residues)
            projection = binding.projection if wide else binding.keys[-1]
            lanes = projection.lanes if wide else binding.lanes
            words = await _lift_residues(
                projection, operation, lanes, role, residues[0],
                lambda *lane: self._lift_lane(take_endpoint, *lane),
            )
            local = np.frombuffer(words, dtype="<u8").reshape(_QUERY_SHAPE)
            if wide:
                local = projection.wide_row(role, local, client_bias)
            elif client_bias is not None:
                raise ValueError("post-RoPE Q cannot accept a second bias")
            query = SharedTensor(self._cache.session_id, operation.hex(), role,
                                 local, projection.target_scale.denominator)
            if await peer.exchange("centered_lift.q_ready", operation.hex(), b"") != b"":
                raise ValueError("invalid generated Q readiness frame")
            if wide:
                return await self._score_resident(query, operation=binding.score_operation())
            return await self._raw_qk(query, binding.aligned_heads(), operation=binding.score_operation())
        except BaseException:
            self._pending_key = None
            self._clear_radix()
            self._retired = True
            peer.state.abort("generated Q join failed")
            self._compute.preprocessing.cancel()
            await peer.close()
            raise
        finally:
            self._busy = False

    def tensors(self):
        if self._busy or self._retired:
            raise ValueError("generated KV owner unavailable")
        return self._cache.tensors()

    async def retire(self):
        if self._busy:
            raise ValueError("generated KV append already active")
        self._retired = True
        self._low_dot = None
        self._pending_key = None
        self._clear_radix()
        self._compute.preprocessing.cancel()
        await self._compute.peer.close()

    async def raw_qk(self, query, query_lanes, *, operation):
        self.tensors()
        if self._bindings[0].wire_kind != _KIND:
            raise ValueError("wide raw-dot K has no admitted QK scale")
        if self._query is not None:
            raise ValueError("generated Q join requires the committed residue consumer")
        return await self._raw_qk(query, query_lanes, operation=operation)

    async def _raw_qk(self, query, query_lanes, *, operation):
        keys, _ = self._cache.tensors()
        if query.scale != keys.scale:
            raise ValueError("generated raw QK binding differs")
        if any(scale != Fraction(1, keys.scale) for head in query_lanes for _, scale in head):
            raise ValueError("generated raw QK query scale differs")
        for binding in self._bindings[:self._next]:
            binding.quote_query_heads(query_lanes, accumulator_bits=64)
        return await self._score_resident(query, operation=operation)

    async def _score_resident(self, query, *, operation):
        keys, _ = self._cache.tensors()
        if query.session_id != keys.session_id or query.party != keys.party or query.shape != _QUERY_SHAPE:
            raise ValueError("generated raw QK binding differs")
        repeats = _QUERY_HEADS // key.HEADS
        grouped = np.repeat(keys.values, repeats, axis=1)
        shape = (1, _QUERY_HEADS, 1, keys.shape[2], key.DIM)
        left = SharedTensor(keys.session_id, query.tensor_id, query.party,
                            np.ascontiguousarray(np.broadcast_to(query.values[..., None, :], shape)), query.scale)
        right = SharedTensor(keys.session_id, keys.tensor_id, keys.party,
                             np.ascontiguousarray(grouped[:, :, None, :, :]), keys.scale)
        products = await self._compute.multiply(left, right, operation)
        return self._compute.runtime.sum_axis(products, -1, f"{operation}.sum")
