from collections.abc import Sequence
from typing import ClassVar

class PublicPolynomialShiftWitness:
    ring_bits: int
    gate_residue_bits: int
    gate_residue: int
    up_value: int

class PublicPolynomialShiftRegression:
    ring_bits: int
    def __init__(self, ring_bits: int = 24) -> None: ...
    def evaluate(self, *, masked_gate: int, masked_up: int, coefficient_gu: int,
                 coefficient_g2: int, linear_coefficient: int = 256) -> PublicPolynomialShiftWitness: ...

class PublicSubspaceLeakageWitness:
    indices: tuple[int, ...]
    leaked_parity: int
    public_rank_mod2: int
    input_width: int
    mask_count: int
    def __init__(self, indices: tuple[int, ...], leaked_parity: int, public_rank_mod2: int,
                 input_width: int, mask_count: int) -> None: ...

class PublicSubspaceMaskRegression:
    ring_bits: int
    paper_id: ClassVar[str]
    paper_url: ClassVar[str]
    attack_url: ClassVar[str]
    def __init__(self, ring_bits: int = 16) -> None: ...
    def evaluate(self, public_mask_vectors: Sequence[Sequence[int]],
                 masked_input: Sequence[int]) -> PublicSubspaceLeakageWitness | None: ...
