"""Opt-in native score interval execution for an admitted dealer or holder."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from struct import Struct

import numpy as np

from .shared_mpc import SharedMPCError

_CHANGE = Struct("<HQ")


class NativeScoreExecutor:
    """Reusable worker pool. Owns no keys, masks, or request state."""

    def __init__(self, *, threads: int = 4) -> None:
        if type(threads) is not int or not 1 <= threads <= 8:
            raise SharedMPCError("score interval threads must be in 1..=8")
        try:
            from pllm import _native

            self._executor = _native._ScoreIntervalExecutor(threads)
            self._batch_keys = _native._SCORE_INTERVAL_MAX_BATCH_KEYS
            self._batch_work = getattr(_native, "_SCORE_INTERVAL_MAX_EVALUATE_HMACS", 0)
        except (AttributeError, ImportError, ValueError) as exc:
            raise SharedMPCError("could not initialize native score interval executor") from exc

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Opt in for this context, including asyncio tasks created within it."""
        token = _score_executor.set(self)
        try:
            yield
        finally:
            _score_executor.reset(token)

    def _issue(self, points: np.ndarray, bits: int) -> tuple[bytes, bytes]:
        bodies = (bytearray(), bytearray())
        try:
            for start in range(0, points.size, self._batch_keys):
                batch = points.flat[start:start + self._batch_keys].astype("<u2", copy=False)
                for body, keys in zip(bodies, self._executor.issue(batch.tobytes(), bits), strict=True):
                    body.extend(keys)
        except (TypeError, ValueError, OverflowError):
            raise SharedMPCError("native score interval issuance failed") from None
        return bytes(bodies[0]), bytes(bodies[1])

    def _evaluate(
        self, body: bytes, party: int, bits: int, opened: np.ndarray, width: int,
        changes: tuple[tuple[int, int], ...], last: int,
    ) -> np.ndarray:
        output = np.empty(opened.size, dtype=np.uint64)
        try:
            packed_changes = b"".join(_CHANGE.pack(threshold, delta) for threshold, delta in changes)
            for start in range(0, opened.size, self._batch_keys):
                stop = min(start + self._batch_keys, opened.size)
                batch = opened.flat[start:stop].astype("<u2", copy=False)
                shares = self._executor.evaluate(
                    body[start * width:stop * width], party, bits, batch.tobytes(), packed_changes, last,
                )
                output[start:stop] = np.frombuffer(shares, dtype="<u8")
        except (TypeError, ValueError, OverflowError):
            raise SharedMPCError("native score interval evaluation failed") from None
        return output

    def _evaluate_columns(
        self, body: bytes, party: int, bits: int, opened: np.ndarray, width: int,
        columns: tuple[tuple[tuple[tuple[int, int], ...], int], ...],
    ) -> np.ndarray:
        # Keep the old native cap per call even when the admitted schedule
        # accounts for shared prefixes more tightly than the native cap.
        work_per_lane = 3 * bits * sum(len(changes) + 1 for changes, _ in columns)
        batch_keys = min(self._batch_keys, self._batch_work // work_per_lane)
        if len(columns) == 1 or batch_keys == 0:
            return np.column_stack([
                self._evaluate(body, party, bits, opened, width, changes, last)
                for changes, last in columns
            ])
        output = np.empty((opened.size, len(columns)), dtype=np.uint64)
        try:
            packed = tuple(
                (b"".join(_CHANGE.pack(threshold, delta) for threshold, delta in changes), last)
                for changes, last in columns
            )
            for start in range(0, opened.size, batch_keys):
                stop = min(start + batch_keys, opened.size)
                batch = opened.flat[start:stop].astype("<u2", copy=False)
                shares = self._executor.evaluate_columns(
                    body[start * width:stop * width], party, bits, batch.tobytes(), packed,
                )
                output[start:stop] = np.frombuffer(shares, dtype="<u8").reshape(-1, len(columns))
        except (TypeError, ValueError, OverflowError):
            raise SharedMPCError("native score interval evaluation failed") from None
        return output


_score_executor: ContextVar[NativeScoreExecutor | None] = ContextVar("native_score_executor", default=None)
