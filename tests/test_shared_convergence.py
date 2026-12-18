"""Independent integer checks for the offline reciprocal schedule certificate."""

from fractions import Fraction
from itertools import product
from math import sqrt

import pytest

from pllm.metrics.shared_convergence_probe import _quote
from pllm.runtime import shared_convergence
from pllm.runtime.shared_convergence import ConvergenceRefusal, certify_reciprocal_convergence


def _oracle(denominator, seed, steps, scale, probability):
    for _ in range(steps):
        multiplied, _ = divmod(denominator * seed, scale)
        seed, _ = divmod(2 * probability * seed - multiplied * seed, probability)
    return seed


@pytest.mark.parametrize("scale,probability,width,bound,queries,keys", [
    (4, 16, 1, 1, 3, 3),
    (8, 16, 1, 1, 1, 10),
    (8, 64, 1, 1, 1, 3),
    (16, 32, 2, 2, 2, 4),
])
def test_matches_brute_force_every_step_and_shared_geometry(scale, probability, width, bound, queries, keys):
    proof = certify_reciprocal_convergence(
        scale=scale, probability_scale=probability, width=width, query_bound=bound, key_bound=bound,
        query_tokens=queries, key_tokens=keys,
    )
    possible_steps = set(range(5))
    for row in proof.rows:
        lo, hi = row.denominator_interval
        denominator_codes = range(lo, hi + 1)
        default = round(Fraction(probability, row.count))
        reference = tuple(_oracle(d, default, 4, scale, probability) for d in denominator_codes)
        row_steps = set()
        for steps, certified in enumerate(row.initializers_by_step):
            admissible = range(1, 3 * probability + 1)
            candidates = [
                seed for seed in admissible
                if hi * seed // scale <= 2 * probability
                and tuple(_oracle(d, seed, steps, scale, probability) for d in denominator_codes) == reference
            ]
            if candidates:
                row_steps.add(steps)
                assert certified in candidates
                assert (certified % scale != 0) == all(seed % scale != 0 for seed in candidates)
                assert (certified % probability != 0) == all(seed % probability != 0 for seed in candidates)
            else:
                assert certified is None
            witness = next((d for d, expected in zip(denominator_codes, reference, strict=True)
                            if _oracle(d, default, steps, scale, probability) != expected), None)
            assert row.default_counterexamples[steps] == witness
        possible_steps.intersection_update(row_steps)
    assert proof.choice.steps == min(possible_steps)


def test_public_bounds_cover_every_signed_small_dot_and_causal_sum():
    scale, width, bound = 16, 2, 2
    proof = certify_reciprocal_convergence(
        scale=scale, probability_scale=64, width=width, query_bound=bound, key_bound=bound,
        query_tokens=2, key_tokens=3,
    )
    codes = range(-bound, bound + 1)
    coefficient = round(scale / sqrt(width))
    scores = {
        sum(q * k for q, k in zip(pair[:width], pair[width:], strict=True)) // scale * coefficient // scale
        for pair in product(codes, repeat=2 * width)
    }
    weights = {scale + score + (score * score // scale) // 2 for score in scores}
    assert (min(scores), max(scores)) == proof.score_interval
    for row in proof.rows:
        sums = {sum(items) for items in product(weights, repeat=row.count)}
        assert (min(sums), max(sums)) == row.denominator_interval


def test_alternative_seed_can_lose_public_floor_elision():
    proof = certify_reciprocal_convergence(
        scale=4, probability_scale=128, width=2, query_bound=1, key_bound=1,
        query_tokens=1, key_tokens=11,
    )
    assert proof.reference.initializers == (12,)
    assert proof.choice.initializers == (13,)
    assert proof.choice.steps == 1
    assert _quote(proof, "hybrid_tree") == dict(reference=20, choice=4, saved=16, lost_elision_rounds=2)


def test_endpoint_and_midpoint_agreement_is_not_a_certificate():
    proof = certify_reciprocal_convergence(
        scale=8, probability_scale=256, width=1, query_bound=1, key_bound=1,
        query_tokens=1, key_tokens=10,
    )
    assert proof.reference.initializers == (26,)
    row = proof.rows[0]
    assert row.denominator_interval == (70, 80)
    matches = [
        denominator for denominator in range(70, 81)
        if _oracle(denominator, 27, 1, 8, 256) == _oracle(denominator, 26, 4, 8, 256)
    ]
    assert {70, 75, 80}.issubset(matches)
    assert {76, 79}.isdisjoint(matches)
    assert row.initializers_by_step[1] is None


def test_short_layer_needs_four_and_long_decode_can_drop_three():
    args = dict(scale=256, probability_scale=65536, width=2, query_bound=65, key_bound=65)
    short = certify_reciprocal_convergence(**args, query_tokens=1, key_tokens=4)
    assert short.rows[0].denominator_interval == (928, 1120)
    assert short.rows[0].default_counterexamples[3] is not None
    assert short.choice == short.reference
    long = certify_reciprocal_convergence(**args, query_tokens=1, key_tokens=4096)
    assert long.choice.steps == 1
    assert _quote(long, "hybrid_tree")["saved"] == 30


@pytest.mark.parametrize("overrides,message", [
    (dict(query_tokens=1024, key_tokens=1024), "denominator domain"),
    (dict(query_bound=1 << 40, key_bound=1 << 40), "query-key dot"),
    (dict(query_bound=200, key_bound=200), "polynomial range"),
    (dict(probability_scale=1 << 100), "signed gap"),
    (dict(query_tokens=5), "invalid public"),
])
def test_refuses_outside_public_geometry_or_budgets(overrides, message):
    args = dict(scale=256, probability_scale=65536, width=2, query_bound=65, key_bound=65,
                query_tokens=1, key_tokens=4)
    with pytest.raises(ConvergenceRefusal, match=message):
        certify_reciprocal_convergence(**(args | overrides))


def test_search_budget_refuses_without_partial_result(monkeypatch):
    monkeypatch.setattr(shared_convergence, "_MAX_VISITS", 20)
    with pytest.raises(ConvergenceRefusal, match="work budget"):
        certify_reciprocal_convergence(
            scale=256, probability_scale=65536, width=2, query_bound=65, key_bound=65,
            query_tokens=1, key_tokens=4,
        )


def test_refuses_if_default_leaves_certified_residual_domain():
    with pytest.raises(ConvergenceRefusal, match="reference initializer outside"):
        certify_reciprocal_convergence(
            scale=256, probability_scale=256, width=2, query_bound=141, key_bound=141,
            query_tokens=1, key_tokens=170,
        )
