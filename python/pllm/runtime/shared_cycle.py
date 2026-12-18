"""One-response stock for serial offline refill and one-use peer execution."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from enum import Enum
from typing import Generic, Protocol, TypeVar

from .shared_mpc import SharedMPCError


class CyclePhase(str, Enum):
    EMPTY = "empty"
    REFILLING = "refilling"
    READY = "ready"
    ACTIVE = "active"
    CLOSED = "closed"


class _Retirable(Protocol):
    def cancel(self) -> None: ...


_Stock = TypeVar("_Stock", bound=_Retirable)
_Metrics = TypeVar("_Metrics")


class SharedCycleStock(Generic[_Stock]):
    """One event-loop owner; claim READY synchronously before awaiting peer work."""

    def __init__(self) -> None:
        self._phase = CyclePhase.EMPTY
        self._stock: _Stock | None = None

    @property
    def phase(self) -> CyclePhase:
        return self._phase

    def __reduce_ex__(self, _: int) -> None:
        raise TypeError("shared cycle stock cannot be copied or serialized")

    async def refill(self, prepare: Callable[[], Awaitable[tuple[_Stock, _Metrics]]]) -> _Metrics:
        """Publish one complete row while idle; preparation owns partial-failure cleanup."""
        if self._phase is not CyclePhase.EMPTY:
            raise SharedMPCError("shared stock refill requires an empty idle slot")
        self._phase = CyclePhase.REFILLING
        try:
            material, metrics = await prepare()
        except BaseException:
            self._phase = CyclePhase.EMPTY
            raise
        self._stock = material
        self._phase = CyclePhase.READY
        return metrics

    async def respond(self, execute: Callable[[_Stock], Awaitable[_Metrics]]) -> _Metrics:
        """Deplete one READY row. Failures and cancellation also burn the row."""
        if self._phase is not CyclePhase.READY or self._stock is None:
            raise SharedMPCError("shared stock response requires a ready slot")
        material, self._stock = self._stock, None
        self._phase = CyclePhase.ACTIVE
        try:
            return await execute(material)
        finally:
            try:
                material.cancel()
            finally:
                self._phase = CyclePhase.EMPTY

    def close(self) -> None:
        """Burn a final unused fill. Caller must join in-flight work first."""
        if self._phase in (CyclePhase.ACTIVE, CyclePhase.REFILLING):
            raise SharedMPCError("shared stock has work in flight")
        material, self._stock = self._stock, None
        self._phase = CyclePhase.CLOSED
        if material is not None:
            material.cancel()
