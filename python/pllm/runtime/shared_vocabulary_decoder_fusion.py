"""Opt-in exact normalization and MLP fusion for vocabulary feedback."""

from dataclasses import replace

from .shared_mlp import FOLDED_PRODUCT_LOOKUP
from .shared_mpc import SharedMPCError
from .shared_layer import NormWeightSite
from .shared_vocabulary_feedback import VocabularyFeedbackPlan
from .shared_vocabulary_long import prefix_bound_vocabulary_plan, validate_long_vocabulary_plan
from .shared_vocabulary_norm_tail import _METHODS


def boolean_short_floor_vocabulary_plan(
    plan: VocabularyFeedbackPlan, *, norm_weight_sites: tuple[tuple[int, NormWeightSite], ...] = (),
) -> VocabularyFeedbackPlan:
    """Replace eligible public projection floors with exact Boolean carry circuits."""
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("short floor circuits require single-opening vocabulary feedback")
    if type(norm_weight_sites) is not tuple or any(
        type(site) is not tuple or len(site) != 2
        or type(site[0]) is not int or not 0 <= site[0] < len(plan.layers) or site[1] not in ("pre", "post")
        for site in norm_weight_sites
    ) or len(set(norm_weight_sites)) != len(norm_weight_sites):
        raise SharedMPCError("short norm floor sites must identify distinct layer and norm pairs")
    return replace(plan, layers=tuple(
        replace(
            layer, boolean_short_floors=True,
            boolean_norm_weight_floors=tuple(
                site for site in ("pre", "post")
                if (index, site) in norm_weight_sites or site in layer.boolean_norm_weight_floors
            ),
        )
        for index, layer in enumerate(plan.layers)
    ))


def transform(
    plan: VocabularyFeedbackPlan, *, staircase_tail: bool = False, folded_product: bool = False,
    norm_layers: tuple[int, ...] | None = None,
) -> VocabularyFeedbackPlan:
    """Compose after interval decoder fusion, keeping all decoder weights and floors.

    ``staircase_tail`` indexes the weighted tail by the square sum itself.
    ``norm_layers`` limits the tail transform to selected zero-based layers.
    ``folded_product`` fuses multiplication and its floor for linearized gates.
    """
    if not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening:
        raise SharedMPCError("ranked normalization tails require single-opening vocabulary feedback")
    if type(staircase_tail) is not bool or type(folded_product) is not bool:
        raise SharedMPCError("decoder fusion options must be boolean")
    if norm_layers is not None and (
        type(norm_layers) is not tuple or not norm_layers
        or any(type(index) is not int or not 0 <= index < len(plan.layers) for index in norm_layers)
        or len(set(norm_layers)) != len(norm_layers)
    ):
        raise SharedMPCError("normalization layers must be distinct valid decoder indices")
    ranked = "square_inverse_ranked_tail_interval"
    joint = "square_staircase_tail_interval"
    if any(layer.norm_lookup not in (*_METHODS.values(), ranked, joint) for layer in plan.layers):
        raise SharedMPCError("ranked normalization tails require square and inverse interval lookups")
    method = joint if staircase_tail else ranked
    layers = tuple(replace(
        layer, norm_lookup=method if norm_layers is None or index in norm_layers else layer.norm_lookup,
        gate_fusion=FOLDED_PRODUCT_LOOKUP if folded_product and layer.gate_fusion == "linearized_projection"
        else layer.gate_fusion,
    ) for index, layer in enumerate(plan.layers))
    reduced = replace(prefix_bound_vocabulary_plan(plan), layers=layers)
    validate_long_vocabulary_plan(reduced)
    return reduced
