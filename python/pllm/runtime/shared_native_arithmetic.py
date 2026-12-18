"""Explicitly select native compact arithmetic FSS for a dealer or holder scope."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from .shared_mpc import SharedMPCError


class NativeArithmeticExecutor:
    """Reusable worker pool. Holds no keys, masks, or request state."""

    def __init__(self, *, threads: int = 4) -> None:
        if type(threads) is not int or not 1 <= threads <= 8:
            raise SharedMPCError("compact arithmetic threads must be in 1..=8")
        try:
            from pllm._native import _ARITHMETIC_DCF_MAX_BATCH_KEYS, _ArithmeticDcfExecutor

            self._executor = _ArithmeticDcfExecutor(threads)
            self._batch_keys = _ARITHMETIC_DCF_MAX_BATCH_KEYS
        except (ImportError, ValueError) as exc:
            raise SharedMPCError("could not initialize native compact arithmetic executor") from exc

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Opt in for this context, including asyncio tasks created within it."""
        token = _arithmetic_executor.set(self)
        try:
            yield
        finally:
            _arithmetic_executor.reset(token)

    def _issue(self, points: np.ndarray, bits: int) -> tuple[bytes, bytes]:
        bodies = (bytearray(), bytearray())
        try:
            for start in range(0, points.size, self._batch_keys):
                batch = points.flat[start:start + self._batch_keys].astype("<u2", copy=False)
                for body, result in zip(bodies, self._executor.issue(batch.tobytes(), bits), strict=True):
                    body.extend(result)
        except (TypeError, ValueError, OverflowError):
            raise SharedMPCError("native compact arithmetic key issuance failed") from None
        return bytes(bodies[0]), bytes(bodies[1])

    def _evaluate(self, body: bytes, party: int, bits: int, queries: np.ndarray, lane_bytes: int) -> np.ndarray:
        output = np.empty(queries.size, dtype=np.uint64)
        try:
            for start in range(0, queries.size, self._batch_keys):
                stop = min(start + self._batch_keys, queries.size)
                batch = queries[start:stop].astype("<u2", copy=False)
                shares = self._executor.evaluate(
                    body[start * lane_bytes:stop * lane_bytes], party, bits, batch.tobytes(),
                )
                output[start:stop] = np.frombuffer(shares, dtype="<u8")
        except (TypeError, ValueError, OverflowError):
            raise SharedMPCError("native compact arithmetic evaluation failed") from None
        return output


_arithmetic_executor: ContextVar[NativeArithmeticExecutor | None] = ContextVar(
    "native_arithmetic_executor", default=None,
)
