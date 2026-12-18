"""Offline, bounded convergence proofs for exact causal polynomial attention."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain

import numpy as np


_REFERENCE_STEPS = 4
_SIGNED_GAP = 1 << 62
_MAX_DENOMINATORS = 1_000_000
_MAX_VISITS = 8_000_000


class ConvergenceRefusal(ValueError):
    """No certificate was issued for this public geometry or search budget."""


@dataclass(frozen=True, slots=True)
class ReciprocalSchedule:
    steps: int
    initializers: tuple[int, ...]
    first_product_floor: bool
    first_update_floor: bool


@dataclass(frozen=True, slots=True)
class CausalRowProof:
    count: int
    denominator_interval: tuple[int, int]
    # Index is Newton step count, including zero. Prefer exact floor elisions.
    initializers_by_step: tuple[int | None, ...]
    # First mismatching denominator with the default initializer, by step.
    default_counterexamples: tuple[int | None, ...]


@dataclass(frozen=True, slots=True)
class ReciprocalConvergence:
    scale: int
    probability_scale: int
    width: int
    query_bound: int
    key_bound: int
    query_tokens: int
    key_tokens: int
    score_interval: tuple[int, int]
    rows: tuple[CausalRowProof, ...]
    reference: ReciprocalSchedule
    choice: ReciprocalSchedule
    visits: int


@dataclass(slots=True)
class _Budget:
    visits: int = 0

    def charge(self, visits: int) -> None:
        self.visits += visits
        if self.visits > _MAX_VISITS:
            raise ConvergenceRefusal("reciprocal search exceeds public work budget")


def _trajectory(denominator: int, seed: int, scale: int, probability: int) -> tuple[int, ...]:
    values = [seed]
    for _ in range(_REFERENCE_STEPS):
        product = denominator * values[-1] // scale
        values.append(values[-1] * (2 * probability - product) // probability)
    return tuple(values)


def _prove_row(
    count: int, lo: int, hi: int, default: int, seed_limit: int,
    scale: int, probability: int, budget: _Budget,
) -> CausalRowProof:
    # Nonnegative first residual over the entire interval; qualifying the
    # estimate at the midpoint alone does not establish exact equivalence.
    limit = min(seed_limit, ((2 * probability + 1) * scale - 1) // hi)
    if not 1 <= default <= limit:
        raise ConvergenceRefusal("reference initializer outside certified signed domain")
    size = hi - lo + 1
    budget.charge(size)
    reference = []
    counterexamples: list[int | None] = [None] * (_REFERENCE_STEPS + 1)
    for denominator in range(lo, hi + 1):
        values = _trajectory(denominator, default, scale, probability)
        reference.append(values[-1])
        for step, value in enumerate(values):
            if value != values[-1] and counterexamples[step] is None:
                counterexamples[step] = denominator

    best = [default if witness is None else None for witness in counterexamples]

    def alignment(seed: int | None) -> int:
        if seed is None:
            return -1
        if seed % probability == 0:
            return 2
        return int(seed % scale == 0)

    midpoint = round(Fraction(2 * probability * scale, lo + hi))
    # Try the public minimax residual seed early. Exhaust all other admissible
    # integer seeds unless their alignment cannot improve a proven option.
    for seed in chain((midpoint,), range(1, min(midpoint, limit + 1)), range(midpoint + 1, limit + 1)):
        if seed == default or not 1 <= seed <= limit:
            continue
        budget.charge(1)
        aligned = alignment(seed)
        possible = [step for step, value in enumerate(best) if aligned > alignment(value)]
        if not possible:
            continue
        budget.charge(3)
        for index in (0, size - 1, size // 2):
            values = _trajectory(lo + index, seed, scale, probability)
            possible = [step for step in possible if values[step] == reference[index]]
            if not possible:
                break
        if not possible:
            continue
        # Sentinels only reject candidates. Success requires every denominator.
        budget.charge(size)
        for index, expected in enumerate(reference):
            values = _trajectory(lo + index, seed, scale, probability)
            possible = [step for step in possible if values[step] == expected]
            if not possible:
                break
        for step in possible:
            best[step] = seed
    return CausalRowProof(count, (lo, hi), tuple(best), tuple(counterexamples))


def _schedule(steps: int, seeds: tuple[int, ...], scale: int, probability: int) -> ReciprocalSchedule:
    from .shared_attention import _initial_inverse_floors

    product, update = _initial_inverse_floors(np.asarray(seeds), scale, probability)
    return ReciprocalSchedule(steps, seeds, bool(steps and product), bool(steps and update))


def certify_reciprocal_convergence(
    *, scale: int, probability_scale: int, width: int, query_bound: int, key_bound: int,
    query_tokens: int, key_tokens: int,
) -> ReciprocalConvergence:
    """Choose the fewest common exact refinements using only admitted public bounds.

    ``query_bound`` and ``key_bound`` are producer bounds on absolute Q/K codes
    (after their projections). The search accepts positive initializers with
    nonnegative first residual and the reference signed-gap bounds. It proves
    equality of the reciprocal code itself, before application to any weight
    or value. Call offline, then bind the result to the matching exact plan.
    """
    from .shared_attention import _initial_inverse

    probability = probability_scale
    dimensions = (scale, probability, width, query_bound, key_bound, query_tokens, key_tokens)
    if (
        any(type(value) is not int or value <= 0 for value in dimensions)
        or scale < 2 or scale & (scale - 1)
        or probability < scale or probability & (probability - 1)
        or not query_tokens <= key_tokens <= probability
    ):
        raise ConvergenceRefusal("invalid public attention geometry or bounds")
    if query_tokens > _MAX_DENOMINATORS:
        raise ConvergenceRefusal("denominator domain exceeds public search limit")
    residual_bound = 2 * probability + 1
    later_inverse_bound = 2 * probability + 2
    if residual_bound * later_inverse_bound >= _SIGNED_GAP:
        raise ConvergenceRefusal("reciprocal exceeds signed gap")

    raw = query_bound * key_bound * width
    if raw >= _SIGNED_GAP:
        raise ConvergenceRefusal("query-key dot exceeds signed gap")
    coefficient = max(1, round(scale / np.sqrt(width)))
    scaled_bound = (raw // scale + 1) * coefficient
    bounded_score = scaled_bound // scale + 1
    if bounded_score > scale // 2 or scaled_bound >= _SIGNED_GAP:
        raise ConvergenceRefusal("score bound exceeds polynomial range or signed gap")
    lo, hi = ((-raw // scale) * coefficient // scale, (raw // scale) * coefficient // scale)

    # E(s) = S + s + floor(s²/(2S)) is monotone on the admitted integer
    # interval: for negative s its quadratic term falls by at most one per
    # increment. Invisible keys contribute exactly zero.
    min_weight = scale + lo + lo * lo // (2 * scale)
    max_weight = scale + hi + hi * hi // (2 * scale)
    counts = range(key_tokens - query_tokens + 1, key_tokens + 1)
    visible_keys = (counts.start + key_tokens) * len(counts) // 2
    domain = len(counts) + visible_keys * (max_weight - min_weight)
    if domain > _MAX_DENOMINATORS:
        raise ConvergenceRefusal("denominator domain exceeds public search limit")

    # Use the executor's conservative bounds for the first and later products
    # (including floors elided into a public multiplication).
    square = bounded_score * bounded_score
    half_square = (square // scale + 1) * (scale // 2)
    denominator_bound = (scale + bounded_score + half_square // scale + 1) * key_tokens
    operand_bound = max(denominator_bound, residual_bound)
    if max(square, half_square, operand_bound * later_inverse_bound) >= _SIGNED_GAP:
        raise ConvergenceRefusal("reciprocal or polynomial exceeds signed gap")
    seed_limit = (_SIGNED_GAP - 1) // operand_bound - 1
    # For a nonnegative first residual, later x stays nonnegative and
    # floor(x') <= floor((2P+1)^2*S/(4PD)) <= 2P+2 (D >= S/2).
    # The same inequality before the floor gives
    # D*x'/S <= P+1+1/(4P) < 2P, so the next residual is nonnegative too.
    defaults = tuple(int(seed) for seed in _initial_inverse(probability, query_tokens, key_tokens).flat)
    budget = _Budget()
    rows = tuple(
        _prove_row(count, count * min_weight, count * max_weight, default, seed_limit,
                   scale, probability, budget)
        for count, default in zip(counts, defaults, strict=True)
    )
    # Intersect exact step counts. Equality at one step does not imply equality
    # at the next because the four-step target need not be a fixed point.
    for steps in range(_REFERENCE_STEPS + 1):
        seeds = tuple(row.initializers_by_step[steps] for row in rows)
        if all(seed is not None for seed in seeds):
            choice = _schedule(steps, tuple(seed for seed in seeds if seed is not None),
                               scale, probability)
            break
    else:
        raise AssertionError("four reference steps must match themselves")

    return ReciprocalConvergence(
        scale, probability, width, query_bound, key_bound, query_tokens, key_tokens, (lo, hi), rows,
        _schedule(_REFERENCE_STEPS, defaults, scale, probability), choice, budget.visits,
    )
