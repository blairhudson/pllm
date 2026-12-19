"""Quote public comparison domains for the full wide vocabulary fixture."""

from collections import Counter
from dataclasses import asdict, replace

from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan
from pllm.runtime.shared_vocabulary_domains import quote_vocabulary_domains

from .shared_graph_scale_probe import vocabulary_graph_scale_fixture


def run_vocabulary_domain_quote() -> dict:
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256)
    single = replace(plan.vocabulary, algorithm="radix_fss", single_opening=True)
    plan = fused_vocabulary_plan(replace(plan, vocabulary=single, precompute_embeddings=True))
    quote = quote_vocabulary_domains(plan)
    baseline_bytes = quote.current.key_bytes_per_party_per_decision
    arms = {}
    for name in ("current", "supported_grouped", "theoretical_level", "theoretical_grouped"):
        cost = getattr(quote, name)
        keys = cost.key_bytes_per_party_per_decision
        arms[name] = dict(
            **asdict(cost),
            key_bytes_per_party_per_response=keys * quote.decisions,
            key_savings_vs_current_percent=100 * (baseline_bytes - keys) / baseline_bytes,
        )
    return dict(
        schema="pllm.shared_vocabulary_domain_quote.v1",
        scope="selector packed key estimate only; no material issue or transport",
        candidates=plan.vocabulary.candidates,
        width=plan.head_weight.shape[1],
        depth=len(plan.layers),
        decisions=quote.decisions,
        hidden_bound=quote.domains.hidden_bound,
        head_digest=quote.domains.head_digest,
        per_level=[
            dict(
                level=level,
                signed_bound=max(bounds),
                required_bits=dict(sorted(Counter(bound.bit_length() for bound in bounds).items())),
            )
            for level, bounds in enumerate(quote.domains.levels)
        ],
        arms=arms,
    )
