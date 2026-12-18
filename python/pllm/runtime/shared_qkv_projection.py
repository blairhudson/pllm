"""Reduce exact public QKV floors while retaining the full output geometry."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd, prod
from typing import TYPE_CHECKING

import numpy as np

from .shared_indexed import _digest
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty


CandidateQKV = tuple[tuple[int | None, ...], tuple[int | None, ...]]


@dataclass(frozen=True, slots=True)
class CompactQKV:
    """One ordinary signed-floor slot for the remaining distinct private values."""

    operation_id: str
    input_rows: tuple[int, int]
    projection: PublicQuantizedMatrix
    opened: tuple[int, ...]
    destinations: tuple[int, ...]
    sources: tuple[int, ...]
    exact_lanes: tuple[int, ...]
    exact_matrix: PublicQuantizedMatrix | None
    constants: CandidateQKV | None

    @property
    def floor_shape(self) -> tuple[int]:
        return (len(self.opened),)

    @classmethod
    def compile(
        cls, matrix: PublicQuantizedMatrix, rows: tuple[int, int], base: str,
        constants: CandidateQKV | None = None, *, input_repeats: int = 1,
    ) -> CompactQKV | None:
        width, inputs = matrix.coefficients.shape
        if constants is not None and (
            rows != (1, 3) or len(constants) != 2 or any(len(row) != width for row in constants)
        ):
            raise SharedMPCError("certified QKV constants have incompatible prefix geometry")
        if matrix.scale == 1:
            return None
        if input_repeats > 1:
            if inputs % input_repeats:
                raise SharedMPCError("compact QKV periodic input width is invalid")
            # The periodic RMSNorm expands identical shares, so these
            # columns multiply the same ring word in every periodic block.
            folded = matrix.coefficients.reshape(width, input_repeats, -1).sum(axis=1)
            if int(folded.min()) >= -128 and int(folded.max()) <= 127:
                matrix = PublicQuantizedMatrix(folded, matrix.row_multipliers, matrix.scale)

        exact_lanes, exact_rows, exact_multipliers, numerators = [], [], [], []
        for lane, (coefficients, multiplier) in enumerate(
            zip(matrix.coefficients.tolist(), matrix.row_multipliers.tolist(), strict=True)
        ):
            numerators.append(tuple(coefficient * multiplier for coefficient in coefficients))
            common = gcd(multiplier, matrix.scale)
            divisor = matrix.scale // common
            if all(coefficient % divisor == 0 for coefficient in coefficients):
                exact_lanes.append(lane)
                exact_rows.append([coefficient // divisor for coefficient in coefficients])
                exact_multipliers.append(multiplier // common)

        opened, destinations, sources = [], [], []
        exact = frozenset(exact_lanes)
        for row in range(prod(rows)):
            representatives = {}
            for lane, numerator in enumerate(numerators):
                if lane in exact or (constants is not None and row and constants[row - 1][lane] is not None):
                    continue
                offset = row * width + lane
                if numerator not in representatives:
                    representatives[numerator] = len(opened)
                    opened.append(offset)
                destinations.append(offset)
                sources.append(representatives[numerator])
        if len(opened) == prod(rows) * width:
            return None

        exact_matrix = PublicQuantizedMatrix(np.array(exact_rows), np.array(exact_multipliers), 1) if exact else None
        identity = _digest(["compact-qkv.v1", rows, input_repeats, matrix.scale, numerators, constants])
        return cls(f"{base}.qkv.{identity}.truncate", rows, matrix, tuple(opened), tuple(destinations),
                   tuple(sources), tuple(exact_lanes), exact_matrix, constants)

    async def project(
        self, party: SharedComputeParty, hidden: SharedTensor, matrix: PublicQuantizedMatrix, *, signed_bound: int,
    ) -> tuple[SharedTensor, int]:
        runtime = party.runtime
        runtime._check(hidden)
        if hidden.shape != (*self.input_rows, matrix.coefficients.shape[1]):
            raise SharedMPCError("compact QKV input has incompatible geometry")
        bound = matrix.scaled_bound(signed_bound)
        width, inputs = self.projection.coefficients.shape
        output = np.zeros((*self.input_rows, width), dtype=np.uint64)
        if inputs != hidden.shape[-1]:
            blocks = hidden.values.reshape(*self.input_rows, -1, inputs)
            if not np.all(blocks == blocks[..., :1, :]):
                raise SharedMPCError("compact QKV requires expanded periodic shares")
            hidden = SharedTensor(
                hidden.session_id, hidden.tensor_id, hidden.party, np.ascontiguousarray(blocks[..., 0, :]), hidden.scale,
            )
        if self.exact_matrix is not None:
            exact, _ = await party.quantized_linear(
                hidden, self.exact_matrix, "qkv.exact", signed_bound=signed_bound,
            )
            output[..., self.exact_lanes] = exact.values
        if self.opened:
            linear = runtime.linear_public(hidden, self.projection.coefficients, "qkv.raw", signed_bound=signed_bound)
            raw = runtime.mul_public_tensor(linear, self.projection.row_multipliers, "qkv.numerators")
            packed = SharedTensor(
                raw.session_id, "qkv.packed", raw.party, raw.values.ravel()[list(self.opened)],
                hidden.scale * matrix.scale,
            )
            truncated = await party.truncate(
                packed, self.operation_id, bits=matrix.scale.bit_length() - 1, signed_bound=bound,
            )
            output.ravel()[list(self.destinations)] = truncated.values[list(self.sources)]
        if runtime.party == 0 and self.constants is not None:
            for row, constants in enumerate(self.constants, start=1):
                for lane, word in enumerate(constants):
                    if word is not None and lane not in self.exact_lanes:
                        output[0, row, lane] = word % (1 << 64)
        return SharedTensor(hidden.session_id, "qkv.projected", hidden.party, output, hidden.scale), (
            matrix.output_bound(signed_bound)
        )
