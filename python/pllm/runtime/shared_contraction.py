"""One-use Beaver material for batched products in ring-2^64."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from .shared_mpc import (
    ReferenceDealer, SharedMPCError, SharedTensor, ValueOpeningFrame,
    _bounded_elements, _random_ring, _shape,
)
from .shared_session import SessionStatus

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty


@dataclass(frozen=True, slots=True)
class MatrixProduct:
    """Batched (m × k) @ (k × n), without implicit batch broadcasting."""

    batch_shape: tuple[int, ...]
    m: int
    k: int
    n: int

    def __post_init__(self) -> None:
        if type(self.batch_shape) is not tuple:
            raise SharedMPCError("matrix product batch shape must be a tuple")
        _bounded_elements(_shape((*self.batch_shape, self.m, self.k, self.n)), 1_048_576)

    @property
    def left_shape(self) -> tuple[int, ...]:
        return (*self.batch_shape, self.m, self.k)

    @property
    def right_shape(self) -> tuple[int, ...]:
        return (*self.batch_shape, self.k, self.n)

    @property
    def output_shape(self) -> tuple[int, ...]:
        return (*self.batch_shape, self.m, self.n)

    @property
    def opening_shape(self) -> tuple[int]:
        return (prod(self.left_shape) + prod(self.right_shape),)

    @property
    def work_elements(self) -> int:
        return prod(self.batch_shape) * self.m * self.k * self.n

    @property
    def body_bytes(self) -> int:
        return 8 * (self.opening_shape[0] + prod(self.output_shape))

    def manifest(self) -> tuple:
        return ("pllm.matrix_product.v1", self.batch_shape, self.m, self.k, self.n)


@dataclass(frozen=True, slots=True)
class MatrixTripleShare:
    session_id: str
    triple_id: str
    party: int
    spec: MatrixProduct
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray

    def __post_init__(self) -> None:
        if (
            not self.session_id or not self.triple_id or type(self.party) is not int
            or self.party not in (0, 1) or not isinstance(self.spec, MatrixProduct)
        ):
            raise SharedMPCError("matrix triple identity is invalid")
        shapes = (self.spec.left_shape, self.spec.right_shape, self.spec.output_shape)
        if any(
            array.dtype != np.uint64 or not array.flags.c_contiguous or array.shape != shape
            for array, shape in zip((self.a, self.b, self.c), shapes, strict=True)
        ):
            raise SharedMPCError("matrix triple arrays differ from the contraction geometry")

    @property
    def shape(self) -> MatrixProduct:
        return self.spec


def issue_matrix_triples(
    dealer: ReferenceDealer, operation_id: str, spec: MatrixProduct,
) -> tuple[MatrixTripleShare, MatrixTripleShare]:
    """Issue independent masks for this operation; only the reference dealer sees both roles."""
    if not operation_id or operation_id in dealer._triple_ids:
        raise SharedMPCError("Beaver triple identifier is empty or reused")
    dealer._triple_ids.add(operation_id)
    a = _random_ring(spec.left_shape)
    b = _random_ring(spec.right_shape)
    c = np.matmul(a, b, dtype=np.uint64)
    parts = tuple(dealer.split(values, operation_id) for values in (a, b, c))
    return tuple(
        MatrixTripleShare(dealer.session_id, operation_id, party, spec, *(pair[party].values for pair in parts))
        for party in (0, 1)
    )


async def multiply_matrix(
    party: SharedComputeParty, left: SharedTensor, right: SharedTensor, operation_id: str, spec: MatrixProduct,
) -> SharedTensor:
    """Open both freshly masked matrices once and return a share of their contraction."""
    runtime, peer, stock = party.runtime, party.peer, party.preprocessing
    try:
        party.check_matrix_product(operation_id, spec)
        runtime._check(left)
        runtime._check(right)
        if (left.shape, right.shape) != (spec.left_shape, spec.right_shape):
            raise SharedMPCError("matrix multiplication input differs from the admitted geometry")
        await peer.handshake()
        triple = stock.take_multiplication(runtime.session_id, operation_id, spec, runtime.party)
        if not isinstance(triple, MatrixTripleShare) or (
            triple.session_id, triple.triple_id, triple.party, triple.spec
        ) != (runtime.session_id, operation_id, runtime.party, spec):
            raise SharedMPCError("matrix triple differs from the admitted operation")
        if operation_id in runtime._burned_triples:
            raise SharedMPCError("Beaver triple has already been consumed")
        runtime._burn_ledger.burn(runtime.session_id, runtime.party, "multiplication", operation_id)
        runtime._burned_triples.add(operation_id)

        masked = np.concatenate(((left.values - triple.a).ravel(), (right.values - triple.b).ravel()))
        payload = ValueOpeningFrame(runtime.session_id, operation_id, runtime.party, masked).pack()
        runtime.stats.uploaded_bytes += len(payload)
        remote = await peer.exchange("multiply.matrix.open", operation_id, payload)
        stock.require_active()
        if peer.state.status is not SessionStatus.ACTIVE:
            raise SharedMPCError("matrix multiplication peer session is inactive")
        reply = ValueOpeningFrame.unpack(remote, max_elements=spec.opening_shape[0])
        if (reply.session_id, reply.operation_id, reply.party, reply.value.shape) != (
            runtime.session_id, operation_id, 1 - runtime.party, spec.opening_shape,
        ):
            raise SharedMPCError("matrix multiplication opening differs from the admitted operation")
        opened = masked + reply.value
        left_size = left.values.size
        d = opened[:left_size].reshape(spec.left_shape)
        e = opened[left_size:].reshape(spec.right_shape)
        result = triple.c + np.matmul(d, triple.b, dtype=np.uint64) + np.matmul(triple.a, e, dtype=np.uint64)
        if runtime.party == 0:
            result += np.matmul(d, e, dtype=np.uint64)
        runtime.stats.multiplication_rounds += 1
        runtime.stats.opened_elements += opened.size
        runtime.stats.downloaded_bytes += len(remote)
        return SharedTensor(runtime.session_id, f"{operation_id}.result", runtime.party, result, left.scale * right.scale)
    except BaseException as exc:
        stock.cancel()
        peer.state.abort(f"shared matrix multiplication failed: {type(exc).__name__}")
        raise
