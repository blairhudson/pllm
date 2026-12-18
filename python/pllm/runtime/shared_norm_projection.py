"""Bounded ring64 normalization tail and public projection over local shares."""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
from hashlib import sha256
import json
from math import prod

import numpy as np

from .shared_mpc import ExactSessionSlot, PublicQuantizedMatrix, SharedMPCError, SharedTensor, _shape
from .shared_party import SharedComputeParty


@dataclass(frozen=True, slots=True)
class _NormTailFloor:
    name: str
    lanes: tuple[int, ...]
    bits: int
    bound: int


@dataclass(frozen=True, slots=True)
class ExactNormTail:
    """Lower ``floor(gamma * floor(raw / scale) / scale)`` over local shares.

    Integral gamma lanes need only the normalizing floor. Reciprocal dyadic
    lanes collapse into a longer floor, and other lanes keep both signed
    floors. Zero lanes need neither. The numeric bound is a public contract.
    """

    shape: tuple[int, ...]
    scale: int
    raw_bound: int
    gamma: tuple[int, ...]
    prefix: str
    weight_factor: int = 1
    _normalized: _NormTailFloor = field(init=False, repr=False)
    _weighted: _NormTailFloor = field(init=False, repr=False)
    _fused: tuple[_NormTailFloor, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        shape, scale, raw = _shape(self.shape), self.scale, self.raw_bound
        if (
            type(scale) is not int or not 2 <= scale <= 1 << 61 or scale & (scale - 1)
            or type(raw) is not int or not 0 < raw < 1 << 62
            or type(self.gamma) is not tuple or len(self.gamma) != shape[-1]
            or any(type(g) is not int or not -(1 << 63) <= g < 1 << 63 for g in self.gamma)
            or type(self.prefix) is not str or not self.prefix
        ):
            raise SharedMPCError("invalid exact normalization tail contract")
        factor = self.weight_factor
        if (type(factor) is not int or factor <= 0 or scale % factor
                or any(g % factor for g in self.gamma)):
            raise SharedMPCError("invalid exact normalization tail weight factor")
        normalized_bound = -(-raw // scale)
        if normalized_bound * max(map(abs, self.gamma)) >= 1 << 62:
            raise SharedMPCError("normalization weight product exceeds strict signed gap")
        fraction_bits = scale.bit_length() - 1
        normalized, weighted = [], []
        fused: dict[int, list[int]] = {}
        for lane, gamma in enumerate(self.gamma):
            if not gamma:
                continue
            if gamma % scale == 0:
                normalized.append(lane)
                continue
            divisor = scale // abs(gamma)
            bits = fraction_bits + divisor.bit_length() - 1
            fused_bound = raw + (scale - 1 if gamma < 0 else 0)
            if scale % abs(gamma) == 0 and bits < 63 and fused_bound < 1 << 62:
                fused.setdefault(bits, []).append(lane)
            else:
                normalized.append(lane)
                weighted.append(lane)

        object.__setattr__(self, "_normalized", _NormTailFloor(
            f"{self.prefix}.normalize_truncate", tuple(normalized), fraction_bits, raw,
        ))
        object.__setattr__(self, "_weighted", _NormTailFloor(
            f"{self.prefix}.weight_truncate", tuple(weighted), (scale // factor).bit_length() - 1,
            normalized_bound * max((abs(self.gamma[i]) // factor for i in weighted), default=1),
        ))
        object.__setattr__(self, "_fused", tuple(
            _NormTailFloor(
                f"{self.prefix}.weight_fused_{bits}_truncate", tuple(lanes), bits,
                raw + (scale - 1 if any(self.gamma[i] < 0 for i in lanes) else 0),
            )
            for bits, lanes in sorted(fused.items())
        ))

    def schedule(self) -> tuple[tuple[str, tuple[int, ...], int], ...]:
        return tuple(
            (floor.name, (*self.shape[:-1], len(floor.lanes)), floor.bits)
            for floor in (self._normalized, self._weighted, *self._fused) if floor.lanes
        )

    async def run(self, party: SharedComputeParty, raw: SharedTensor) -> SharedTensor:
        runtime = party.runtime
        runtime._check(raw)
        if (party.truncation_method == "probabilistic" or raw.shape != self.shape
                or raw.scale != self.scale**2):
            raise SharedMPCError("normalization tail requires an exact, matching raw product")

        def select(value, lanes):
            selected = np.ascontiguousarray(value.values[..., lanes])
            return SharedTensor(raw.session_id, raw.tensor_id, raw.party, selected, value.scale)

        async def truncate(floor, value):
            encoded = runtime.reinterpret_scale(value, self.scale << floor.bits, f"{floor.name}.scaled")
            return await party.truncate(encoded, floor.name, bits=floor.bits, signed_bound=floor.bound)

        output = np.zeros(self.shape, dtype=np.uint64)
        normal, weight = self._normalized, self._weighted
        if normal.lanes:
            first = await truncate(normal, select(raw, normal.lanes))
            integral = [g // self.scale if g % self.scale == 0 else 0 for g in self.gamma]
            output[..., normal.lanes] = runtime.mul_public_tensor(
                first, [integral[i] for i in normal.lanes], f"{self.prefix}.integral_weight",
            ).values
            if weight.lanes:
                offsets = {lane: index for index, lane in enumerate(normal.lanes)}
                local = select(first, tuple(offsets[i] for i in weight.lanes))
                weighted = runtime.mul_public_tensor(
                    local, [self.gamma[i] // self.weight_factor for i in weight.lanes],
                    f"{self.prefix}.fractional_weight",
                )
                output[..., weight.lanes] = (await truncate(weight, weighted)).values
        for floor in self._fused:
            # For negative gamma, -floor(raw/S) = floor((-raw + S - 1)/S).
            signs = [-1 if self.gamma[i] < 0 else 1 for i in floor.lanes]
            reflected = runtime.mul_public_tensor(select(raw, floor.lanes), signs, f"{floor.name}.sign")
            shifted = runtime.add_public(
                reflected, [self.scale - 1 if sign < 0 else 0 for sign in signs], f"{floor.name}.bias",
            )
            output[..., floor.lanes] = (await truncate(floor, shifted)).values
        return SharedTensor(raw.session_id, f"{self.prefix}.weighted", raw.party, output, self.scale)


def _frozen(array: np.ndarray, dtype: str) -> np.ndarray:
    packed = np.asarray(array, dtype=dtype)
    return np.frombuffer(packed.tobytes(), dtype=dtype).reshape(packed.shape)


@dataclass(frozen=True, slots=True, eq=False)
class _ProjectionGroup:
    indices: tuple[int, ...]
    widths: tuple[int, ...]
    coefficients: np.ndarray
    multipliers: np.ndarray
    scale: int
    bound: int


@dataclass(frozen=True, slots=True, eq=False)
class SharedNormProjection:
    """Apply a secret row inverse, public gamma, and public quantized linears.

    The upstream statistic and inverse approximation are outside this contract.
    Bounds are public assertions about already-admitted inputs, not private
    range proofs. Every declared floor is signed and elementwise, including
    negative nonmultiples. Equal projection shifts can share a frame; no
    normalization floor is moved or removed.
    """

    value_id: str
    inverse_id: str
    shape: tuple[int, int]
    scale: int
    value_bound: int
    inverse_bound: int
    gamma: np.ndarray = field(repr=False)
    matrices: InitVar[tuple[PublicQuantizedMatrix, ...]]
    batched: bool = True
    digest: str = field(init=False)
    _groups: tuple[_ProjectionGroup, ...] = field(init=False, repr=False)
    _bounds: tuple[int, int, int] = field(init=False, repr=False)

    def __post_init__(self, matrices: tuple[PublicQuantizedMatrix, ...]) -> None:
        if (
            type(self.shape) is not tuple or len(self.shape) != 2
            or any(type(dim) is not int for dim in self.shape)
            or not 1 <= self.shape[0] <= 8 or not 1 <= self.shape[1] <= 8192
            or type(self.batched) is not bool
            or any(type(name) is not str or not name or len(name) > 256
                   for name in (self.value_id, self.inverse_id))
            or self.value_id == self.inverse_id
            or type(self.scale) is not int or not 2 <= self.scale <= 1 << 16
            or self.scale & (self.scale - 1)
        ):
            raise SharedMPCError("invalid bounded normalization projection geometry or scale")
        if any(type(bound) is not int or not 0 < bound < 1 << 62
               for bound in (self.value_bound, self.inverse_bound)):
            raise SharedMPCError("normalization input bounds require a strict signed gap")
        gamma = np.asarray(self.gamma)
        if gamma.shape != (self.shape[1],) or gamma.dtype.kind not in "iu":
            raise SharedMPCError("gamma must be a signed ring-representable integer vector")
        gamma_bound = max(abs(int(x)) for x in gamma)
        normalized_product = self.value_bound * self.inverse_bound
        gamma_product = ((normalized_product + self.scale - 1) // self.scale) * gamma_bound
        if max(normalized_product, gamma_product) >= 1 << 62:
            raise SharedMPCError("normalization product exceeds strict signed gap")
        gamma = _frozen(gamma, "<i8")
        weighted_bound = max(1, (gamma_product + self.scale - 1) // self.scale)
        if type(matrices) is not tuple or not 1 <= len(matrices) <= 16:
            raise SharedMPCError("expected one to sixteen public projection matrices")
        if any(
            type(matrix) is not PublicQuantizedMatrix
            or matrix.coefficients.shape[1] != self.shape[1]
            or type(matrix.scale) is not int or matrix.scale > 1 << 16
            for matrix in matrices
        ) or sum(matrix.coefficients.shape[0] for matrix in matrices) > 16384:
            raise SharedMPCError("public projection exceeds bounded geometry or scale")

        partitions: dict[int, list[int]] = {}
        for index, matrix in enumerate(matrices):
            partitions.setdefault(matrix.scale if self.batched else index, []).append(index)
        groups = []
        metadata = [
            "pllm.post-inverse-normalization-projection.v1", self.value_id, self.inverse_id,
            self.shape, self.scale, self.value_bound, self.inverse_bound, self.batched,
            sha256(gamma.tobytes()).hexdigest(),
        ]
        for indices in partitions.values():
            members = [matrices[index] for index in indices]
            widths = tuple(matrix.coefficients.shape[0] for matrix in members)
            combined = PublicQuantizedMatrix.stack(members)
            coefficients = _frozen(combined.coefficients, "i1")
            multipliers = _frozen(combined.row_multipliers, "<i8")
            groups.append(_ProjectionGroup(
                tuple(indices), widths, coefficients, multipliers, combined.scale,
                max(1, combined.scaled_bound(weighted_bound)),
            ))
            metadata.append((indices, widths, combined.scale,
                             sha256(coefficients.tobytes()).hexdigest(),
                             sha256(multipliers.tobytes()).hexdigest()))
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "_groups", tuple(groups))
        object.__setattr__(self, "_bounds", (normalized_product, max(1, gamma_product), weighted_bound))
        object.__setattr__(self, "digest", sha256(json.dumps(metadata).encode()).hexdigest())
        if any(prod(slot.shape) * slot.bits > 1_048_576 for slot in self.exact_slots()):
            raise SharedMPCError("projection floor exceeds exact admission slot capacity")

    @property
    def product_id(self) -> str:
        return f"{self.digest}.inverse_product"

    def exact_slots(self) -> tuple[ExactSessionSlot, ...]:
        bits = self.scale.bit_length() - 1
        return (
            ExactSessionSlot(f"{self.digest}.inverse_floor", self.shape, bits, "beaver"),
            ExactSessionSlot(f"{self.digest}.gamma_floor", self.shape, bits, "beaver"),
            *(
                ExactSessionSlot(f"{self.digest}.projection.{index}", (self.shape[0], sum(group.widths)),
                                 group.scale.bit_length() - 1, "beaver")
                for index, group in enumerate(self._groups) if group.scale > 1
            ),
        )

    async def run(
        self, party: SharedComputeParty, value: SharedTensor, inverse: SharedTensor,
    ) -> tuple[SharedTensor, ...]:
        rt = party.runtime
        slots = self.exact_slots()
        try:
            admission = party.preprocessing.exact_admission
            if (
                party.truncation_method != "exact" or admission is None
                or not set(slots).issubset(admission.slots)
                or any(prod(slot.shape) > party.max_opening_elements for slot in slots)
                or (value.tensor_id, inverse.tensor_id) != (self.value_id, self.inverse_id)
                or value.shape != self.shape or inverse.shape != (self.shape[0], 1)
                or any(t.scale != self.scale or t.party != rt.party or t.session_id != rt.session_id
                       for t in (value, inverse))
            ):
                raise SharedMPCError("normalization projection input or exact admission differs")
            for slot in slots:
                party.preprocessing.preflight_exact_truncation(
                    rt.session_id, slot.operation_id, slot.shape, rt.party, slot.bits,
                )
            await party.peer.handshake()
            norm_bound, gamma_bound, weighted_bound = self._bounds
            broadcast = rt.broadcast_last(inverse, self.shape[1], f"{self.digest}.broadcast")
            product = await party.multiply(value, broadcast, self.product_id)
            norm = await party.truncate_exact(
                product, slots[0].operation_id, bits=slots[0].bits, signed_bound=norm_bound,
            )
            weighted = rt.mul_public_tensor(norm, self.gamma, f"{self.digest}.gamma")
            weighted = rt.reinterpret_scale(weighted, self.scale**2, f"{self.digest}.gamma_scaled")
            weighted = await party.truncate_exact(
                weighted, slots[1].operation_id, bits=slots[1].bits, signed_bound=gamma_bound,
            )

            outputs = {}
            for index, group in enumerate(self._groups):
                op = f"{self.digest}.projection.{index}"
                projected = rt.linear_public(
                    weighted, group.coefficients, f"{op}.linear", signed_bound=weighted_bound,
                )
                projected = rt.mul_public_tensor(projected, group.multipliers, f"{op}.row_scale")
                if group.scale > 1:
                    projected = rt.reinterpret_scale(projected, self.scale * group.scale, f"{op}.scaled")
                    projected = await party.truncate_exact(
                        projected, op, bits=group.scale.bit_length() - 1, signed_bound=group.bound,
                    )
                offset = 0
                for original, width in zip(group.indices, group.widths, strict=True):
                    outputs[original] = SharedTensor(
                        rt.session_id, f"{self.digest}.output.{original}", rt.party,
                        np.ascontiguousarray(projected.values[:, offset:offset + width]),
                        projected.scale,
                    )
                    offset += width
            return tuple(outputs[index] for index in range(len(outputs)))
        except BaseException as exc:
            party.preprocessing.cancel()
            party.peer.state.abort(f"normalization projection failed: {type(exc).__name__}")
            raise
