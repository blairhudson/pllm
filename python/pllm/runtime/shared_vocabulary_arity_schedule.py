"""Select a public mixed-arity tournament layout for each feedback decision."""

import json
from dataclasses import dataclass, field, fields, replace

from .shared_mpc import SharedMPCError
from .shared_vocabulary_arity import MixedArityVocabularyPlan
from .shared_vocabulary_feedback import VocabularyFeedbackPlan
from .shared_vocabulary_long import _PrefixBoundVocabularyPlan


@dataclass(frozen=True, slots=True)
class VocabularyArityLayout:
    """Adjacent-group arities and the ordered indices of packed split levels."""

    arities: tuple[int, ...]
    split_level_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if any(type(values) is not tuple or any(type(value) is not int for value in values)
               for values in (self.arities, self.split_level_indices)):
            raise SharedMPCError("scheduled vocabulary layout requires integer tuples")


@dataclass(frozen=True, slots=True, eq=False)
class _ScheduledArityVocabularyPlan(VocabularyFeedbackPlan):
    layouts: tuple[VocabularyArityLayout | None, ...] = field(kw_only=True)
    _selectors: tuple[MixedArityVocabularyPlan, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        VocabularyFeedbackPlan.__post_init__(self)
        if (type(self.layouts) is not tuple or len(self.layouts) != self.decisions
                or any(layout is not None and type(layout) is not VocabularyArityLayout for layout in self.layouts)):
            raise SharedMPCError("scheduled vocabulary requires one layout or default per decision")

        # Reuse each public variant across decisions. Continued and final
        # selectors have different records because only continuation needs QKV.
        selectors = []
        variants = {}
        for stop, layout in enumerate(self.layouts, start=1):
            stock = VocabularyFeedbackPlan._selector(self, stop)
            if layout is not None:
                key = stock, layout
                if key not in variants:
                    variants[key] = replace(
                        stock, arities=layout.arities, split_selector_levels=len(layout.split_level_indices),
                        split_level_indices=layout.split_level_indices,
                    )
                stock = variants[key]
            selectors.append(stock)
        object.__setattr__(self, "_selectors", tuple(selectors))

    def _selector(self, stop: int) -> MixedArityVocabularyPlan:
        return self._selectors[stop - 1]

    def packed_split_operations(self) -> frozenset[str]:
        packed = frozenset(
            name for stop, selector in enumerate(self._selectors, start=1)
            for name, _, _ in selector._comparison_geometry(f"vocabulary.{stop}")[:selector.split_selector_levels]
        )
        return packed.union(self._packed_attention_floors())

    def graph(self) -> str:
        version, graph = json.loads(VocabularyFeedbackPlan.graph(self))
        graph["arity_layout_by_decision"] = [
            None if layout is None else (layout.arities, layout.split_level_indices)
            for layout in self.layouts
        ]
        return json.dumps([version, graph], sort_keys=True, separators=(",", ":"))


class _PrefixBoundScheduledArityVocabularyPlan(_PrefixBoundVocabularyPlan, _ScheduledArityVocabularyPlan):
    __slots__ = ()


def scheduled_arity_vocabulary_plan(
    plan: VocabularyFeedbackPlan,
    layouts: tuple[VocabularyArityLayout | None, ...],
) -> VocabularyFeedbackPlan:
    """Vary tournament shapes across decisions without changing the roster or decoder.

    Apply after decoder and mixed-arity transforms. Layouts are committed in
    decision order before input, so each step can reserve a different mix of
    exact floors, rank lookups and record products within the same limits.
    """
    if (type(plan) not in (VocabularyFeedbackPlan, _PrefixBoundVocabularyPlan)
            or type(plan.vocabulary) is not MixedArityVocabularyPlan):
        raise SharedMPCError("scheduled vocabulary requires a mixed-arity feedback plan")
    plan_type = (_PrefixBoundScheduledArityVocabularyPlan if isinstance(plan, _PrefixBoundVocabularyPlan)
                 else _ScheduledArityVocabularyPlan)
    return plan_type(
        **{item.name: getattr(plan, item.name) for item in fields(VocabularyFeedbackPlan) if item.init},
        layouts=layouts,
    )
