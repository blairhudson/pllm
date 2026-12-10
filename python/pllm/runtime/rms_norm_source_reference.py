"""Source-bound width-896 RMSNorm reference admission; no execution authority."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import re
import struct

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


@dataclass(frozen=True, slots=True)
class NormSourceReference:
    pin: NormSourcePin
    exact_epsilon_energy: Fraction
    rounded_epsilon_energy: int
    gamma_q12_le: bytes
    handoff: NormHandoffPin | None = None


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
) -> NormSourceReference:
    """Bind a flat HF decoder config and one ordered public gamma vector.

    The owner supplies the independently pinned exact config and tensor hashes.
    Revision is bound into that commitment; this reader does not attest Hub
    provenance or accept this profile as a native runtime schedule. The
    optional handoff pins the semantic producer edge and both cast orders;
    neither the pin nor the returned reference proves private values in range.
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
    for phase in ("prefill", "decode"):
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
        if handoff is not None:
            producers = [op for op in operations if op["id"] == handoff.predecessor]
            if (site["inputs"] != [handoff.predecessor] or len(producers) != 1
                    or producers[0]["operator"] != "residual_add"
                    or producers[0]["output_shape"] != site["output_shape"]):
                raise NormSourceError(f"RMSNorm predecessor differs from its {phase} pin")

    try:
        raw = store.read_float_vector_bytes(pin.weight, width=_WIDTH, dtype=pin.dtype)
    except (TensorStoreError, SafetensorError, DelegatedSourceError, OSError) as exc:
        raise NormSourceError("cannot import pinned RMSNorm gamma") from exc
    if hashlib.sha256(raw).hexdigest() != pin.tensor_sha256:
        raise NormSourceError("ordered RMSNorm gamma bytes differ from their pin")
    # Binary16/BF16/F32 widen exactly; multiplication by 2**12 is exact
    # in binary64 over their full finite ranges, including subnormals.
    codes = np.floor(np.frombuffer(raw, dtype=FLOAT_DTYPES[pin.dtype]).astype(np.float64) * _Q12)
    if not np.all((codes >= -32768) & (codes <= 32767)):
        raise NormSourceError("RMSNorm gamma outside the signed i16 floor-Q12 domain")
    gamma = struct.pack(f"<{_WIDTH}h", *map(int, codes))
    if handoff is not None:
        manifest = [pin.commitment, handoff.predecessor, rounded_energy,
                    _CHECKPOINT_CAST_ORDER, _PROTECTED_CAST_ORDER, hashlib.sha256(gamma).hexdigest()]
        commitment = hashlib.sha256(
            b"pllm.rms-norm-source-handoff.v1\0"
            + json.dumps(manifest, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        if commitment != handoff.commitment:
            raise NormSourceError("RMSNorm handoff commitment differs from its pin")
    return NormSourceReference(pin, exact_energy, rounded_energy, gamma, handoff)
