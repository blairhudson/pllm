"""Quote full-head fused vocabulary feedback and its continuation limits."""

from dataclasses import replace

from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan

from .shared_graph_scale_probe import vocabulary_graph_scale_fixture
from .shared_vocabulary_probe import vocabulary_fixture

_PROFILES = ((256, 16), (512, 8), (1024, 4))
_MAX_DECISIONS = 64
_CONTINUATION_LIMIT = 64


def _quote_summary(plan, split_selector_levels=None):
    quote = quote_vocabulary_graph_scale(
        plan, continuation_exchange_limit=_CONTINUATION_LIMIT, split_selector_levels=split_selector_levels,
    )
    summary = dict(
        decisions=plan.decisions, status=quote["status"], binding=quote["binding"],
        minimum_key=quote.get("minimum_key", {}).get("total"),
        maximum_ring_opening_payload_bytes=quote.get("maximum_ring_opening_payload_bytes"),
    )
    if "reason" in quote:
        summary["reason"] = quote["reason"]
    if "allocated" in quote:
        allocated = quote["allocated"]
        exchanges = allocated["exchanges_by_step"]
        summary.update(
            allocated=allocated["total"], exchanges_by_decision=exchanges,
            peak_continuation_exchanges=max(exchanges[1:], default=0),
            continuation_limit=quote["continuation_limit"],
        )
    if "estimate" in quote:
        summary.update(estimate=quote["estimate"], split_selector_levels=quote["split_selector_levels"])
    return summary


def _profile(width, candidates, requested):
    def for_horizon(decisions):
        if width == 4:
            plan, _ = vocabulary_fixture(candidates, decisions=decisions, single_opening=True)
        else:
            plan, _ = vocabulary_graph_scale_fixture(
                width=width, decisions=decisions, candidates=candidates, single_opening=True,
            )
        return fused_vocabulary_plan(replace(plan, precompute_embeddings=True))

    quotes = {}
    for decisions in range(1, _MAX_DECISIONS + 1):
        quotes[decisions] = quote = _quote_summary(for_horizon(decisions))
        # All material usage is nondecreasing for these fixed layers and head:
        # extending the prefix adds a stage and retains every candidate.
        if quote["status"] == "refused":
            break
    if requested not in quotes:
        quotes[requested] = _quote_summary(for_horizon(requested))

    admitted = [record for record in quotes.values() if record["status"] == "quoted"]
    rankings = (
        ("material_admission", admitted),
        ("default_continuation", [r for r in admitted if r["peak_continuation_exchanges"] <= _CONTINUATION_LIMIT]),
        ("minimum_key_continuation", [r for r in admitted if not r["continuation_limit"]["binding"]]),
    )
    frontiers = {}
    for name, eligible in rankings:
        maximum = max(eligible, key=lambda r: r["decisions"], default=None)
        first_above = quotes.get(1 if maximum is None else maximum["decisions"] + 1)
        frontiers[name] = dict(maximum=maximum, first_above=first_above)
    profile = dict(width=width, candidates=candidates, requested=quotes[requested], frontiers=frontiers)
    if width == 16 and candidates in (256, 512):
        plan = for_horizon(requested)
        profile["split_selector_sensitivity"] = [_quote_summary(plan, levels) for levels in range(1, 5)]
    return profile


def run_shared_vocabulary_full_scale() -> dict:
    """Report admission estimates for full selectors, without issuing one-use stock."""
    return dict(
        schema="pllm.shared_vocabulary_full_scale.v1",
        scope="preissue admission estimates; fused two-layer serial feedback; all candidate rows retained",
        continuation_exchange_limit=_CONTINUATION_LIMIT, horizon_search_limit=_MAX_DECISIONS,
        profiles=[
            _profile(width, candidates, decisions)
            for width in (4, 16)
            for candidates, decisions in _PROFILES
        ],
    )
