"""Public CKKS profile admission, before a backend creates a session."""

from dataclasses import dataclass
from enum import Enum


class Capability(Enum):
    RESIDUAL_ADD = "residual-add"
    REAL_REFRESH = "real-refresh"


@dataclass(frozen=True)
class Profile:
    id: str
    slots: int
    scale_bits: int
    classical_security_bits: int
    capabilities: frozenset[Capability]

    def admit(self, *, slots: int, scale_bits: int, classical_security_bits: int,
              capabilities: set[Capability]) -> None:
        missing = capabilities - self.capabilities
        if missing:
            names = ", ".join(sorted(capability.value for capability in missing))
            raise ValueError(f"CKKS profile {self.id} lacks: {names}")
        if (slots != self.slots or scale_bits != self.scale_bits
                or not 0 < classical_security_bits <= self.classical_security_bits):
            raise ValueError(f"CKKS profile {self.id} does not satisfy the numeric requirements")
