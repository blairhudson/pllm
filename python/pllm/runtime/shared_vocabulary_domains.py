"""Public difference certificates for an unchanged, exact vocabulary tournament."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .shared_compact_fss import _arithmetic_domain, arithmetic_key_bytes
from .shared_floor_pack import WIDE_ARITHMETIC_BITS, packed_floor_key_bytes
from .shared_mpc import SharedMPCError

if TYPE_CHECKING:
    from .shared_vocabulary_feedback import VocabularyFeedbackPlan


SINGLE_OPENING_VOCABULARY_LIMIT = 2048
_SINGLE_OPENING_BITS = tuple(
    bits for bits in range(1, WIDE_ARITHMETIC_BITS + 1)
    if _arithmetic_domain(bits, bits == WIDE_ARITHMETIC_BITS)
)


@dataclass(frozen=True, slots=True)
class VocabularyDifferenceDomains:
    """Signed bounds in ascending level and lane order, bound to the original head.

    Level ``l``, group ``g`` compares winners from the two halves of original
    IDs ``[g * 2**(l+1), (g+1) * 2**(l+1))``. Bounds include both endpoints.
    """

    head_digest: str
    hidden_bound: int
    levels: tuple[tuple[int, ...], ...]

    def verify(self, head_weight: np.ndarray, *, hidden_bound: int) -> None:
        """Recompute against the complete head and the public hidden-state contract."""
        if (
            type(self.hidden_bound) is not int
            or type(self.head_digest) is not str
            or type(self.levels) is not tuple
            or any(type(level) is not tuple or any(type(bound) is not int for bound in level)
                   for level in self.levels)
            or self != compile_vocabulary_domains(head_weight, hidden_bound=hidden_bound)
        ):
            raise SharedMPCError("vocabulary difference certificate does not match the public head and bound")

    @property
    def level_bounds(self) -> tuple[int, ...]:
        """One signed bound per level when the implementation uses one slot per level."""
        return tuple(max(level) for level in self.levels)


def compile_vocabulary_domains(head_weight: np.ndarray, *, hidden_bound: int) -> VocabularyDifferenceDomains:
    """Certify bounds from a complete int8-valued head and a public symmetric box.

    For any hidden row ``x`` with ``abs(x[k]) <= hidden_bound``, siblings
    from the two subtrees have difference ``(w_left - w_right) @ x``.
    Bound all cross-subtree pairs, including every possible winner and tie.
    Keeping IDs in original order and choosing right only on a negative
    difference preserves the lowest-ID tie rule. No score rounding, bias,
    hidden rows or score samples enter this certificate.
    """
    if (
        not isinstance(head_weight, np.ndarray)
        or head_weight.ndim != 2
        or not head_weight.size
        or not np.issubdtype(head_weight.dtype, np.integer)
        or type(hidden_bound) is not int
        or hidden_bound <= 0
    ):
        raise SharedMPCError("vocabulary difference domains need a complete integer head and positive hidden bound")
    candidates, width = head_weight.shape
    if not 4 <= candidates <= SINGLE_OPENING_VOCABULARY_LIMIT or candidates & (candidates - 1):
        raise SharedMPCError(
            f"vocabulary difference domains need 4–{SINGLE_OPENING_VOCABULARY_LIMIT} power-of-two candidates"
        )
    if int(head_weight.min()) < -128 or int(head_weight.max()) > 127:
        raise SharedMPCError("vocabulary difference domains require int8-valued head weights")
    rows = tuple(tuple(map(int, row)) for row in head_weight)
    logit_bound = max(sum(map(abs, row)) for row in rows) * hidden_bound
    if logit_bound >= 1 << 63:
        raise SharedMPCError("vocabulary difference domains exceed the signed logit range")

    levels = []
    for level in range(candidates.bit_length() - 1):
        half = 1 << level
        groups = []
        for start in range(0, candidates, 2 * half):
            left = rows[start:start + half]
            right = rows[start + half:start + 2 * half]
            bound = hidden_bound * max(
                sum(abs(a - b) for a, b in zip(left_row, right_row, strict=True))
                for left_row in left for right_row in right
            )
            if bound >= 1 << 62:
                raise SharedMPCError("vocabulary difference domains exceed the exact signed floor gap")
            # The SDK requires a strictly positive admission bound, even for
            # equal weight rows that always produce a zero difference.
            groups.append(max(1, bound))
        levels.append(tuple(groups))

    manifest = json.dumps(
        ["pllm.vocabulary_difference_domains.v1", candidates, width, hidden_bound],
        separators=(",", ":"),
    ).encode()
    digest = hashlib.sha256(manifest)
    digest.update(np.asarray(rows, dtype=np.int8).tobytes())
    return VocabularyDifferenceDomains(digest.hexdigest(), hidden_bound, tuple(levels))


def supported_difference_bits(signed_bound: int) -> int:
    """Return the smallest existing arithmetic floor width for both signs."""
    if type(signed_bound) is not int or not 0 < signed_bound < 1 << WIDE_ARITHMETIC_BITS:
        raise SharedMPCError("no supported single-opening vocabulary difference floor")
    required = signed_bound.bit_length()
    return next(bits for bits in _SINGLE_OPENING_BITS if bits >= required)


@dataclass(frozen=True, slots=True)
class VocabularyDomainCost:
    key_bytes_per_party_per_decision: int
    comparison_slots_per_decision: int


@dataclass(frozen=True, slots=True)
class VocabularyDomainQuote:
    domains: VocabularyDifferenceDomains
    decisions: int
    current: VocabularyDomainCost
    supported_grouped: VocabularyDomainCost
    theoretical_level: VocabularyDomainCost
    theoretical_grouped: VocabularyDomainCost


def _theoretical_packed_bytes(bits: int, lanes: int) -> int:
    # Extrapolate the existing layout only: drop the per-correction control
    # byte and add the slot-local two-bit trailer. Does not validate a kernel.
    return lanes * (arithmetic_key_bytes(bits) - bits) + (lanes * bits + 3) // 4


def _cost(
    widths: tuple[tuple[int, ...], ...], *, size: Callable[[int, int], int],
) -> VocabularyDomainCost:
    key_bytes = slots = 0
    for level in widths:
        by_width = Counter(level)
        key_bytes += sum(size(bits, lanes) for bits, lanes in by_width.items())
        slots += len(by_width)
    return VocabularyDomainCost(key_bytes, slots)


def quote_vocabulary_domains(plan: VocabularyFeedbackPlan) -> VocabularyDomainQuote:
    """Quote packed keys per decision for a full, unmapped single-opening plan.

    ``current`` is the executable selector's 16-bit schedule. ``supported_grouped``
    rounds bounds up to existing arithmetic widths; it prices floor primitives,
    without promising that the selector can schedule those groups or that the
    allocator will select short arithmetic DCF. The two ``theoretical`` quotes
    extrapolate the packed layout to unsupported widths. No quotes admit or issue
    material, change the plan, or measure network traffic.
    """
    from .shared_vocabulary_feedback import VocabularyFeedbackPlan

    if (
        not isinstance(plan, VocabularyFeedbackPlan)
        or not plan.vocabulary.single_opening
        or plan.vocabulary.original_ids is not None
        or plan.vocabulary.original_count is not None
    ):
        raise SharedMPCError("vocabulary difference quote needs the complete unmapped single-opening plan")
    domains = compile_vocabulary_domains(plan.head_weight, hidden_bound=plan.layers[-1].output_bound)
    floors, _ = plan.vocabulary.schedule("vocabulary.1")
    if tuple((shape, bits) for _, shape, bits in floors) != tuple(
        ((len(level), 1), WIDE_ARITHMETIC_BITS) for level in domains.levels
    ):
        raise SharedMPCError("vocabulary difference quote needs the original comparison geometry")

    widths = tuple(tuple(bound.bit_length() for bound in level) for level in domains.levels)
    return VocabularyDomainQuote(
        domains=domains,
        decisions=plan.decisions,
        current=_cost(
            tuple((WIDE_ARITHMETIC_BITS,) * len(level) for level in widths),
            size=packed_floor_key_bytes,
        ),
        supported_grouped=_cost(
            tuple(tuple(map(supported_difference_bits, level)) for level in domains.levels),
            size=packed_floor_key_bytes,
        ),
        theoretical_level=_cost(
            tuple((bound.bit_length(),) * len(level)
                  for bound, level in zip(domains.level_bounds, widths, strict=True)),
            size=_theoretical_packed_bytes,
        ),
        theoretical_grouped=_cost(widths, size=_theoretical_packed_bytes),
    )
