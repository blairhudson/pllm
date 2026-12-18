"""Opt-in, bounded native prefix expansion for party-local Boolean point keys."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .shared_dpf import DpfReferenceError, PointKeyShare


def _record(key: PointKeyShare) -> bytes:
    # Private native-call layout, not a wire format.
    return b"".join((
        bytes((key.party, key.bits, key._final)),
        key._seed,
        *(word.seed + bytes((word.left | (word.right << 1),)) for word in key._corrections),
    ))


class _NativePointPreparation:
    def __init__(self, threads: int) -> None:
        if type(threads) is not int or not 1 <= threads <= 8:
            raise DpfReferenceError("Boolean point-key threads must be in 1..=8")
        try:
            from pllm._native import _POINT_PREFIX_MAX_BATCH_KEYS, _PointPrefixExecutor

            self._executor = _PointPrefixExecutor(threads)
            self._batch_keys = _POINT_PREFIX_MAX_BATCH_KEYS
        except (ImportError, ValueError) as exc:
            raise DpfReferenceError("could not initialize native point-key preparation") from exc

    def prepare(self, keys: tuple[PointKeyShare, ...]) -> None:
        try:
            for start in range(0, len(keys), self._batch_keys):
                batch = keys[start:start + self._batch_keys]
                for key in batch:
                    key._begin_prepare()
                prefixes = self._executor.expand(tuple(_record(key) for key in batch))
                for key, prefix in zip(batch, prefixes, strict=True):
                    key._finish_prepare(prefix)
        except BaseException as exc:
            for key in keys:
                key.cancel()
            if isinstance(exc, (TypeError, ValueError)) and not isinstance(exc, DpfReferenceError):
                raise DpfReferenceError("native point-key expansion failed") from None
            raise


_preparation: ContextVar[_NativePointPreparation | None] = ContextVar(
    "native_point_preparation", default=None,
)


@contextmanager
def native_point_preparation(*, threads: int = 4) -> Iterator[None]:
    """Select native batches in this context; creating a scope never prepares keys."""
    token = _preparation.set(_NativePointPreparation(threads))
    try:
        yield
    finally:
        _preparation.reset(token)


def prepare_point_keys(keys: tuple[PointKeyShare, ...]) -> None:
    """Prepare a party's keys offline; use Python unless explicitly opted in."""
    native = _preparation.get()
    if native is None:
        for key in keys:
            key.prepare()
        return
    if type(keys) is not tuple:
        raise DpfReferenceError("native point-key preparation requires a key tuple")
    if not keys:
        return
    first = keys[0]
    if type(first) is not PointKeyShare or any(
        type(key) is not PointKeyShare or key.party != first.party
        or key.session_id != first.session_id for key in keys
    ):
        raise DpfReferenceError("native point-key preparation requires a single party and session")
    native.prepare(keys)
