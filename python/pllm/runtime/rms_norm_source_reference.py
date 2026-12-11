"""Source-bound width-896 RMSNorm reference admission; no execution authority."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
from math import isqrt
import re

import numpy as np
from safetensors import SafetensorError

from pllm.modeling import lower_model

from .safetensors_store import FLOAT_DTYPES, SafeTensorStore, TensorStoreError
from .source_io import DelegatedSourceError, _CHECKPOINT_CONFIG_BYTES, _constant, _object


_WIDTH = 896
_Q12 = 1 << 12
_MAX_ENERGY = _WIDTH * (1 << 19) ** 2
_CUSTODY = "public:dealer,evaluator-0,evaluator-1"
_QUANTIZER = "signed-i16-le-floor-q12"
_ROUNDING = "nearest-ties-even-sum-q24"
_CHECKPOINT_CAST_ORDER = "fp32-rms-bf16-before-gamma-bf16-after"
_PROTECTED_CAST_ORDER = "signed-floor-q12-before-gamma-signed-floor-q12-after"
_PRODUCER_CAST_ORDER = "signed-q12-by-q12-dot-q24-add-q24-floor-to-q12"
_PROJECTION_PROFILE = "ring50-o-skip-q24:ring40-gated-down-q24:retained-signed-floor-q12-v1"
_O_LAYOUT = "output-input"
_DOWN_LAYOUT = "input-tile-256-output-input"
_PHASES = ("prefill", "decode")
_Q50_QUARTER = 1 << 48
_Q40_QUARTER = 1 << 38
_PAIR_LIMITS = (48 << 24, 128 << 24)
_PAIR_PROFILE = "public-row-0:ordered-gate-up:signed-q12-dot-q24-no-floor"


class NormSourceError(ValueError):
    """The source or numeric contract did not match its reference pin."""


class NormEpsilonError(NormSourceError):
    """No supported exact epsilon-to-energy conversion exists."""


@dataclass(frozen=True, slots=True)
class NormSourcePin:
    """Out-of-band expectations from the trusted public weight owner."""

    source: str
    revision: str
    site: str
    weight: str
    dtype: str
    custody: str
    config_sha256: str
    tensor_sha256: str
    commitment: str


@dataclass(frozen=True, slots=True)
class NormHandoffPin:
    """Trusted public expectations for a residual-to-normalization edge."""

    predecessor: str
    commitment: str
    producer: "NormProducerPin | None" = None


@dataclass(frozen=True, slots=True)
class NormProducerPin:
    """Expected semantic edges and numeric schedule, without live authority."""

    attention_residual: str
    attention_inputs: tuple[str, str]
    down_projection: str
    down_input: str
    down_weight: str
    down_shape: tuple[int, int]
    dot_shift: int
    cast_order: str
    commitment: str


@dataclass(frozen=True, slots=True)
class NormMatrixPin:
    """Exact raw tensor and canonical signed-i16 Q12 layout, before ring encoding."""

    weight: str
    shape: tuple[int, int]
    dtype: str
    raw_sha256: str
    q12_sha256: str
    layout: str


@dataclass(frozen=True, slots=True)
class NormProjectionPhase:
    phase: str
    o: str
    context: str
    skip: str
    down: str
    gated: str


@dataclass(frozen=True, slots=True)
class NormProjectionPin:
    o: NormMatrixPin
    down: NormMatrixPin
    phases: tuple[NormProjectionPhase, NormProjectionPhase]
    quantizer: str
    profile: str
    commitment: str


@dataclass(frozen=True, slots=True)
class NormGateUpPin:
    """Shape pins cover full matrices; byte digests cover complete row zero."""

    gate: NormMatrixPin
    up: NormMatrixPin
    sites: tuple[str, str, str, str]  # gate, up, SiLU, gated multiply in both phases
    commitment: str


@dataclass(frozen=True, slots=True)
class NormGateUpReference:
    """Public coefficients and conditional intervals, without native authority."""

    pin: NormGateUpPin
    rows_q12_le: tuple[bytes, bytes] = field(repr=False)
    bounds_q24: tuple[tuple[int, int], tuple[int, int]]


@dataclass(frozen=True, slots=True)
class ProjectionInputBounds:
    """Reference metadata for ordered Q12 lanes, not a producer attestation."""

    projection_commitment: str
    phase: str
    producer: str
    lanes: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class NormProjectionReference:
    """Public row statistics and conditional arithmetic, without producer authority."""

    pin: NormProjectionPin
    # For each output row: (sum of negative codes, sum of positive codes).
    o_rows: tuple[tuple[int, int], ...]
    down_rows: tuple[tuple[int, int], ...]
    o_q12_le: bytes = field(repr=False)

    def ordered_q12_ranges(
        self, *, phase: str, context: ProjectionInputBounds, skip: ProjectionInputBounds,
        gate_bound: int, up_bound: int,
    ) -> tuple[tuple[int, int], ...]:
        """Prove conditional per-lane bounds against verified O coefficient order."""
        if phase not in _PHASES:
            raise NormSourceError("unknown projection range phase")
        expected = self.pin.phases[_PHASES.index(phase)]
        for bounds, producer, width in (
            (context, expected.context, self.pin.o.shape[1]),
            (skip, expected.skip, self.pin.o.shape[0]),
        ):
            if (not isinstance(bounds, ProjectionInputBounds)
                    or bounds.projection_commitment != self.pin.commitment
                    or bounds.phase != phase or bounds.producer != producer
                    or len(bounds.lanes) != width):
                raise NormSourceError("ordered projection input binding differs from its pin")
            for interval in bounds.lanes:
                _check_q12_input(interval, "ordered projection input")

        # Both native Q12 context endpoints are <= 2^36 in magnitude;
        # 8192 signed-i16 coefficients keep signed reductions within int64.
        weights = np.frombuffer(self.o_q12_le, dtype="<i2").reshape(self.pin.o.shape)
        lower, upper = np.asarray(context.lanes, dtype=np.int64).T
        a, b = weights * lower, weights * upper
        dots = zip(map(int, np.minimum(a, b).sum(axis=1)),
                   map(int, np.maximum(a, b).sum(axis=1)), strict=True)
        return self._floor_ranges(dots, skip.lanes, gate_bound, up_bound)

    def q12_ranges(
        self, *, context: tuple[int, int], skip: tuple[int, int],
        gate_bound: int, up_bound: int,
    ) -> tuple[tuple[int, int], ...]:
        """Model native guards using hypothetical uniform inclusive input ranges.

        Gate/up are whole-unit bounds from the TiledProjection contract, not
        evidence that a protected producer enforced those bounds. The retained
        check models the final add, not a direct narrowing of the O+skip row
        to a standalone RMSNorm input.
        """
        _check_q12_input(context, "attention context")
        _check_q12_input(skip, "lifted skip")
        dots = (
            (pos * context[0] + neg * context[1], pos * context[1] + neg * context[0])
            for neg, pos in self.o_rows
        )
        return self._floor_ranges(dots, (skip,) * len(self.o_rows), gate_bound, up_bound)

    def _floor_ranges(
        self, dots: Iterable[tuple[int, int]], skips: Iterable[tuple[int, int]],
        gate_bound: int, up_bound: int,
    ) -> tuple[tuple[int, int], ...]:
        if (type(gate_bound) is not int or not 1 <= gate_bound <= 48
                or type(up_bound) is not int or not 1 <= up_bound <= 128):
            raise NormSourceError("gate/up declarations outside the native domain")
        gated = gate_bound * up_bound * _Q12
        ranges = []
        for dot, skip, (d_neg, d_pos) in zip(dots, skips, self.down_rows, strict=True):
            lift_lo, lift_hi = (code * _Q12 for code in skip)
            _check_interval((lift_lo, lift_hi), -_Q50_QUARTER, _Q50_QUARTER - 1, "lifted skip")
            _check_interval(dot, -_Q50_QUARTER, _Q50_QUARTER - 1, "O dot")
            attention = (dot[0] + lift_lo, dot[1] + lift_hi)
            _check_interval(attention, -_Q50_QUARTER, _Q50_QUARTER - 1, "O plus skip")
            down = (d_pos - d_neg) * gated
            _check_interval((-down, down), -(1 << 39) + 1, (1 << 39) - 1, "down dot")
            _check_interval((-down, down), -_Q40_QUARTER + 1, _Q40_QUARTER - 1, "retained down")
            _check_interval(attention, -_Q40_QUARTER + 1, _Q40_QUARTER - 1, "retained residual")
            total = (attention[0] - down, attention[1] + down)
            _check_interval(total, -_Q40_QUARTER + 1, _Q40_QUARTER - 1, "retained sum")
            floor = (total[0] // _Q12, total[1] // _Q12)
            _check_interval(floor, -(1 << 19), 1 << 19, "retained Q12 floor")
            ranges.append(floor)
        return tuple(ranges)


def _check_interval(interval: tuple[int, int], lo: int, hi: int, site: str) -> None:
    lower, upper = interval
    if type(lower) is not int or type(upper) is not int or not lo <= lower <= upper <= hi:
        raise NormSourceError(f"{site} outside the native envelope")


def _check_q12_input(interval: tuple[int, int], site: str) -> None:
    _check_interval(interval, -(_Q50_QUARTER // _Q12), (_Q50_QUARTER - 1) // _Q12, site)


def _bind_projection_phase(
    phase: str, operations: list, producer: NormProducerPin,
    expected: NormProjectionPhase, pin: NormProjectionPin,
) -> None:
    skip, o = producer.attention_inputs
    if (expected.phase, expected.o, expected.skip, expected.down, expected.gated) != (
        phase, o, skip, producer.down_projection, producer.down_input,
    ):
        raise NormSourceError(f"projection producer differs from its {phase} pin")
    projection = next(op for op in operations if op["id"] == o)
    contexts = [op for op in operations if op["id"] == expected.context]
    if (len(contexts) != 1 or projection["operator"] != "linear"
            or projection["inputs"] != [expected.context]
            or projection["attributes"].get("weight") != pin.o.weight
            or projection["attributes"].get("bias") is not None
            or not contexts[0]["output_shape"]
            or projection["output_shape"][:-1] != contexts[0]["output_shape"][:-1]
            or pin.o.shape != (_WIDTH, contexts[0]["output_shape"][-1])
            or pin.down.weight != producer.down_weight or pin.down.shape != producer.down_shape):
        raise NormSourceError(f"projection matrix contract differs from its {phase} pin")


def _q12_codes(raw: bytes, dtype: str, site: str) -> np.ndarray:
    # Binary16/BF16/F32 widen exactly; scaling by 2**12 is exact in binary64.
    codes = np.floor(np.frombuffer(raw, dtype=FLOAT_DTYPES[dtype]).astype(np.float64) * _Q12)
    if not np.all((codes >= -32768) & (codes <= 32767)):
        raise NormSourceError(f"{site} outside the signed i16 floor-Q12 domain")
    return codes.astype("<i2")


def _bind_gate_up_phase(operations: list, norm: dict, pin: NormGateUpPin) -> None:
    gate, up, silu, product = pin.sites
    edges = [op for op in operations if op["id"] in pin.sites]
    selected = {op["id"]: op for op in edges}
    if len(edges) != 4 or len(selected) != 4:
        raise NormSourceError("gate/up semantic edge absent or ambiguous")
    shape = [*norm["output_shape"][:-1], pin.gate.shape[0]]
    for site, operator, operands, weight in (
        (gate, "linear", [norm["id"]], pin.gate.weight),
        (up, "linear", [norm["id"]], pin.up.weight),
        (silu, "silu", [gate], None),
        (product, "multiply", [silu, up], None),
    ):
        op = selected[site]
        if (op["operator"] != operator or op["inputs"] != operands or op["output_shape"] != shape
                or op["attributes"].get("weight") != weight
                or op["attributes"].get("bias") is not None):
            raise NormSourceError("gate/up semantic contract differs from its pin")


def _verified_gate_up(store, pin: NormGateUpPin, gamma: bytes) -> NormGateUpReference:
    # For the protected inverse table, x_i² < E and the bucket ratio is <129/128.
    # Bound the first signed floor before applying the verified gamma coefficients.
    positive = isqrt((_WIDTH * _Q12**2 * 129 - 1) // 128)
    codes = np.frombuffer(gamma, dtype="<i2").astype(np.int64)
    a, b = ((-positive - 1) * codes) // _Q12, (positive * codes) // _Q12
    lower, upper = np.minimum(a, b), np.maximum(a, b)
    rows, bounds = [], []
    for matrix, limit in zip((pin.gate, pin.up), _PAIR_LIMITS, strict=True):
        try:
            raw = store.read_float_matrix_row_bytes(matrix.weight, shape=matrix.shape,
                                                    dtype=matrix.dtype, row=0)
        except (TensorStoreError, SafetensorError, DelegatedSourceError, OSError) as exc:
            raise NormSourceError("cannot import pinned gate/up row") from exc
        if len(raw) != 2 * _WIDTH or hashlib.sha256(raw).hexdigest() != matrix.raw_sha256:
            raise NormSourceError("raw gate/up row differs from its pin")
        row = _q12_codes(raw, matrix.dtype, "gate/up")
        packed = row.tobytes()
        if hashlib.sha256(packed).hexdigest() != matrix.q12_sha256:
            raise NormSourceError("ordered Q12 gate/up row differs from its pin")
        # 896 products of signed i16 coefficients and <2^20 gamma outputs fit int64.
        a, b = row * lower, row * upper
        interval = (int(np.minimum(a, b).sum()), int(np.maximum(a, b).sum()))
        _check_interval(interval, -limit, limit, "gate/up Q24 dot")
        rows.append(packed)
        bounds.append(interval)
    return NormGateUpReference(pin, (rows[0], rows[1]), (bounds[0], bounds[1]))


def _verified_projection(store: SafeTensorStore, pin: NormMatrixPin) -> np.ndarray:
    try:
        raw = store.read_float_tensor_bytes(pin.weight, shape=pin.shape, dtype=pin.dtype)
    except (TensorStoreError, SafetensorError, DelegatedSourceError, OSError) as exc:
        raise NormSourceError("cannot import pinned projection matrix") from exc
    if hashlib.sha256(raw).hexdigest() != pin.raw_sha256:
        raise NormSourceError("raw projection bytes differ from their pin")
    matrix = _q12_codes(raw, pin.dtype, "projection").reshape(pin.shape)
    digest = hashlib.sha256()
    tile = 256 if pin.layout == _DOWN_LAYOUT else pin.shape[1]
    for first in range(0, pin.shape[1], tile):
        digest.update(matrix[:, first:first + tile].tobytes(order="C"))
    if digest.hexdigest() != pin.q12_sha256:
        raise NormSourceError("ordered Q12 projection bytes differ from their pin")
    return matrix


def _projection_rows(matrix: np.ndarray) -> tuple[tuple[int, int], ...]:
    # Matrix dimensions are bounded, so these sums cannot overflow int64.
    negative = np.minimum(matrix, 0).sum(axis=1, dtype=np.int64)
    positive = np.maximum(matrix, 0).sum(axis=1, dtype=np.int64)
    return tuple(zip(map(int, negative), map(int, positive), strict=True))


def _bind_producer(handoff: NormHandoffPin, operations: list, residual: dict) -> None:
    pin = handoff.producer
    assert pin is not None
    if (pin.cast_order != _PRODUCER_CAST_ORDER or type(pin.dot_shift) is not int
            or pin.dot_shift != 0):
        raise NormSourceError("unsupported RMSNorm producer cast order")

    def edge(edge_id):
        matches = [op for op in operations if op["id"] == edge_id]
        if len(matches) != 1:
            raise NormSourceError("RMSNorm producer edge absent or ambiguous")
        return matches[0]

    attention = edge(pin.attention_residual)
    down = edge(pin.down_projection)
    upstream = edge(pin.down_input)
    shape = residual["output_shape"]
    if (residual["inputs"] != [pin.attention_residual, pin.down_projection]
            or residual["attributes"].get("dropout") is not None
            or attention["operator"] != "residual_add"
            or len(pin.attention_inputs) != 2 or pin.attention_inputs[0] == pin.attention_inputs[1]
            or attention["inputs"] != list(pin.attention_inputs)
            or any(edge(input_id)["output_shape"] != shape for input_id in pin.attention_inputs)
            or attention["attributes"].get("dropout") is not None
            or down["operator"] != "linear" or down["inputs"] != [pin.down_input]
            or down["attributes"].get("weight") != pin.down_weight
            or down["attributes"].get("bias") is not None
            or upstream["operator"] != "multiply"
            or attention["output_shape"] != shape or down["output_shape"] != shape
            or upstream["output_shape"][:-1] != shape[:-1]
            or pin.down_shape != (shape[-1], upstream["output_shape"][-1])):
        raise NormSourceError("RMSNorm semantic producer differs from its pin")

    manifest = [handoff.commitment, pin.attention_residual, pin.attention_inputs, pin.down_projection,
                pin.down_input, pin.down_weight, pin.down_shape, pin.dot_shift, pin.cast_order]
    commitment = hashlib.sha256(
        b"pllm.rms-norm-source-producer.v1\0"
        + json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    if pin.commitment != commitment:
        raise NormSourceError("RMSNorm producer commitment differs from its pin")


@dataclass(frozen=True, slots=True)
class NormSourceReference:
    pin: NormSourcePin
    exact_epsilon_energy: Fraction
    rounded_epsilon_energy: int
    gamma_q12_le: bytes
    handoff: NormHandoffPin | None = None
    projections: NormProjectionReference | None = None
    gate_up: NormGateUpReference | None = None


def _epsilon(value: object) -> Fraction:
    # Bound the token and exponent before constructing a rational.
    if isinstance(value, Decimal) or type(value) is int:
        value = str(value)
    if (type(value) is not str or len(value) > 64
            or re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", value) is None):
        raise NormEpsilonError("expected explicit exact decimal epsilon")
    try:
        epsilon = Decimal(value)
    except InvalidOperation as exc:
        raise NormEpsilonError("invalid exact decimal epsilon") from exc
    if not -64 <= epsilon.as_tuple().exponent <= 64 or epsilon <= 0:
        raise NormEpsilonError("epsilon outside the supported decimal domain")
    return Fraction(epsilon)


def admit_rms_norm_source(
    config: bytes, store: SafeTensorStore, pin: NormSourcePin, *,
    handoff: NormHandoffPin | None = None,
    projections: NormProjectionPin | None = None,
    gate_up: NormGateUpPin | None = None,
) -> NormSourceReference:
    """Bind a flat HF decoder config and one ordered public gamma vector.

    The owner supplies the independently pinned exact config and tensor hashes.
    Revision is bound into that commitment; this reader does not attest Hub
    provenance or accept this profile as a native runtime schedule. The
    optional handoff pins the semantic producer edge and both cast orders;
    the optional projection certificate binds complete O/down public matrices
    to that handoff. An optional gate/up pin verifies two public, pre-floor
    coefficient rows and their conditional Q24 bounds through a descriptor
    reader with bounded row access. None certifies a live private owner.
    """
    if (not all(type(part) is str and part for part in
                (pin.source, pin.revision, pin.site, pin.weight, pin.dtype, pin.custody,
                 pin.tensor_sha256))
            or re.fullmatch(r"[0-9a-f]{40}", pin.revision) is None
            or pin.dtype not in FLOAT_DTYPES or pin.custody != _CUSTODY
            or re.fullmatch(r"[0-9a-f]{64}", pin.tensor_sha256) is None):
        raise NormSourceError("unsupported public RMSNorm source pin")
    if type(config) is not bytes or not 0 < len(config) <= _CHECKPOINT_CONFIG_BYTES:
        raise NormSourceError("RMSNorm config is outside the checkpoint metadata envelope")
    if hashlib.sha256(config).hexdigest() != pin.config_sha256:
        raise NormSourceError("RMSNorm config differs from its pin")
    manifest = [
        pin.source, pin.revision, pin.site, pin.weight, [_WIDTH], pin.dtype,
        pin.config_sha256, pin.tensor_sha256, pin.custody, _QUANTIZER, _ROUNDING,
    ]
    commitment = hashlib.sha256(
        b"pllm.rms-norm-source-reference.v1\0"
        + json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    if commitment != pin.commitment:
        raise NormSourceError("RMSNorm source commitment differs from its pin")

    try:
        document = json.loads(config.decode("utf-8"), parse_float=Decimal,
                              object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, InvalidOperation, RecursionError) as exc:
        raise NormSourceError("invalid RMSNorm source config") from exc
    epsilon = _epsilon(document.get("rms_norm_eps") if type(document) is dict else None)
    exact_energy = _WIDTH * _Q12**2 * epsilon
    rounded_energy = round(exact_energy)
    if not 0 < rounded_energy < (1 << 50) - _MAX_ENERGY:
        raise NormEpsilonError("rounded epsilon leaves the positive ring50 energy domain")

    if handoff is not None and (
        type(handoff.predecessor) is not str or not handoff.predecessor
        or pin.dtype != "BF16" or type(document) is not dict
        or document.get("torch_dtype") != "bfloat16"
    ):
        raise NormSourceError("unsupported RMSNorm handoff source or cast order")

    try:
        plan = lower_model(config, batch=1, max_input_tokens=2, max_new_tokens=1).to_dict()
    except ValueError as exc:
        raise NormSourceError("cannot lower RMSNorm source config") from exc
    if gate_up is not None:
        if (handoff is None or not callable(getattr(store, "read_float_matrix_row_bytes", None))
                or len(gate_up.sites) != 4 or len(set(gate_up.sites)) != 4
                or gate_up.gate.weight == gate_up.up.weight
                or gate_up.gate.shape != gate_up.up.shape):
            raise NormSourceError("unsupported gate/up source contract")
        for matrix in (gate_up.gate, gate_up.up):
            if (matrix.dtype != "BF16" or matrix.layout != _O_LAYOUT
                    or len(matrix.shape) != 2 or matrix.shape[0] < 1 or matrix.shape[1] != _WIDTH):
                raise NormSourceError("unsupported gate/up matrix shape or encoding")
        manifest = [
            handoff.commitment, _QUANTIZER, _PAIR_PROFILE, _PHASES, gate_up.sites,
            asdict(gate_up.gate), asdict(gate_up.up),
        ]
        commitment = hashlib.sha256(
            b"pllm.rms-norm-gate-up-source.v1\0"
            + json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        if commitment != gate_up.commitment:
            raise NormSourceError("gate/up source commitment differs from its pin")
    if projections is not None:
        if (handoff is None or handoff.producer is None
                or projections.quantizer != _QUANTIZER
                or projections.profile != _PROJECTION_PROFILE
                or len(projections.phases) != len(_PHASES)
                or projections.o.layout != _O_LAYOUT or projections.down.layout != _DOWN_LAYOUT):
            raise NormSourceError("unsupported projection certificate profile")
        for matrix in (projections.o, projections.down):
            if (matrix.dtype != pin.dtype or len(matrix.shape) != 2 or matrix.shape[0] != _WIDTH
                    or not 1 <= matrix.shape[1] <= 8192 or _WIDTH * matrix.shape[1] > 1 << 23):
                raise NormSourceError("unsupported projection matrix shape or encoding")
        manifest = [
            handoff.producer.commitment, pin.site, projections.quantizer, projections.profile,
            asdict(projections.o), asdict(projections.down), [asdict(item) for item in projections.phases],
        ]
        commitment = hashlib.sha256(
            b"pllm.rms-norm-projection-certificate.v1\0"
            + json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        if commitment != projections.commitment:
            raise NormSourceError("projection certificate commitment differs from its pin")
    for index, phase in enumerate(_PHASES):
        operations = plan[phase]["operations"]
        sites = [op for op in operations if op["id"] == pin.site]
        if len(sites) != 1:
            raise NormSourceError("RMSNorm site absent or ambiguous")
        site = sites[0]
        attrs = site["attributes"]
        if (site["operator"] != "rms_norm" or site["output_shape"][-1] != _WIDTH
                or attrs.get("weight") != pin.weight or attrs.get("weight_offset") != 0
                or attrs.get("bias") is not None):
            raise NormSourceError("RMSNorm semantic contract differs from its pin")
        if _epsilon(attrs.get("epsilon")) != epsilon:
            raise NormEpsilonError("semantic epsilon differs from the exact source value")
        if gate_up is not None:
            _bind_gate_up_phase(operations, site, gate_up)
        if handoff is not None:
            producers = [op for op in operations if op["id"] == handoff.predecessor]
            if (site["inputs"] != [handoff.predecessor] or len(producers) != 1
                    or producers[0]["operator"] != "residual_add"
                    or producers[0]["output_shape"] != site["output_shape"]):
                raise NormSourceError(f"RMSNorm predecessor differs from its {phase} pin")
            if handoff.producer is not None:
                _bind_producer(handoff, operations, producers[0])
                if projections is not None:
                    _bind_projection_phase(phase, operations, handoff.producer,
                                           projections.phases[index], projections)

    try:
        raw = store.read_float_vector_bytes(pin.weight, width=_WIDTH, dtype=pin.dtype)
    except (TensorStoreError, SafetensorError, DelegatedSourceError, OSError) as exc:
        raise NormSourceError("cannot import pinned RMSNorm gamma") from exc
    if hashlib.sha256(raw).hexdigest() != pin.tensor_sha256:
        raise NormSourceError("ordered RMSNorm gamma bytes differ from their pin")
    gamma = _q12_codes(raw, pin.dtype, "RMSNorm gamma").reshape(_WIDTH).tobytes()
    if handoff is not None:
        manifest = [pin.commitment, handoff.predecessor, rounded_energy,
                    _CHECKPOINT_CAST_ORDER, _PROTECTED_CAST_ORDER, hashlib.sha256(gamma).hexdigest()]
        commitment = hashlib.sha256(
            b"pllm.rms-norm-source-handoff.v1\0"
            + json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        if commitment != handoff.commitment:
            raise NormSourceError("RMSNorm handoff commitment differs from its pin")
    reference = None
    if projections is not None:
        o = _verified_projection(store, projections.o)
        down = _verified_projection(store, projections.down)
        reference = NormProjectionReference(
            projections, _projection_rows(o), _projection_rows(down), o.tobytes(order="C"),
        )
    pair = _verified_gate_up(store, gate_up, gamma) if gate_up is not None else None
    return NormSourceReference(pin, exact_energy, rounded_energy, gamma, handoff, reference, pair)
