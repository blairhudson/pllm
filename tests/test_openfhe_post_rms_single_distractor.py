from contextlib import contextmanager
from decimal import Decimal, localcontext
from itertools import product
from math import factorial

import numpy as np
import pytest

from examples.benchmarks import openfhe_post_rms_ideal_screen as ideal_screen
from examples.benchmarks.openfhe_ckks_continuation import HIDDEN, WIDTH
from examples.benchmarks.openfhe_post_rms_single_distractor import (
    Shortlist, _exp_nonpositive, _rotate, discriminate, squared_norm_batches,
)


def _check():
    pass


def test_shortlist_prefers_source_order_on_both_ties_and_owns_rows():
    ranking = Shortlist()
    rows = np.arange(80.)[:, None]
    for start in (0, 40):
        ranking.observe(start, rows[start:start + 40], np.ones(40), np.ones(40))
    rows[:] = -1
    np.testing.assert_array_equal(ranking.rows()[:, 0], np.arange(32.))


def test_half_rotation_encloses_all_corners_of_signed_partner():
    lo, hi = _rotate((np.array([1., 2.]), np.array([3., 4.])), (0., 0.), (1., 1.))
    assert np.all(lo <= [-4., 1.])
    assert np.all(hi >= [-2., 3.])


def test_softmax_exp_encloses_saturated_and_subnormal_cases():
    points = np.array([0., -.000001, -1., -17.5, -708., -745., -750., -1000.])
    with np.errstate(under="ignore"):
        lows, highs = _exp_nonpositive(points)
    with localcontext() as ctx:
        ctx.prec = 80
        for point, low, high in zip(points, lows, highs, strict=True):
            expected = Decimal(float(point)).exp()
            assert Decimal(float(low)) <= expected <= Decimal(float(high))


def _oracle(rows, gamma, qkv, output, epsilon):
    """Independent Decimal projections, absolute RoPE and full weighted V sum."""
    def linear(row, weights, bias):
        return [Decimal(float(b)) + sum(row[k] * Decimal(float(w[k])) for k in np.flatnonzero(w))
                for w, b in zip(weights, bias, strict=True)]

    def rotate(row, pos):
        if pos == 0:
            return row
        result = []
        for k, x in enumerate(row):
            angle = pos * Decimal(10)**(-Decimal(6 * (k % 32)) / 32)
            cos = sum((-1)**n * angle**(2*n) / factorial(2*n) for n in range(50))
            sin = sum((-1)**n * angle**(2*n+1) / factorial(2*n+1) for n in range(50))
            partner = row[(k + 32) % 64]
            result.append(x*cos + (-partner if k < 32 else partner)*sin)
        return result

    with localcontext() as ctx:
        ctx.prec = 80
        embeddings = [[Decimal(float(x)) for x in row] for row in rows]
        normalized = []
        for row in embeddings:
            root = (sum(x*x for x in row) / HIDDEN + Decimal(epsilon)).sqrt()
            normalized.append([x*Decimal(float(g))/root for x, g in zip(row, gamma, strict=True)])
        q, k, v = ([linear(row, w, b) for row in normalized] for w, b in qkv)
        queries = [[[rotate(row[64*h:64*h+64], pos) for h in range(2)] for row in q] for pos in range(6)]
        keys = [[rotate(row, pos) for row in k] for pos in range(6)]
        for current in range(1, 6):
            for earlier in range(current):
                for i, j in product(range(len(rows)), repeat=2):
                    if i == j:
                        continue
                    prefix = [j if pos == earlier else i for pos in range(current + 1)]
                    heads = []
                    for query in queries[current][i]:
                        scores = [sum(a*b for a, b in zip(query, keys[pos][token], strict=True))/8
                                  for pos, token in enumerate(prefix)]
                        exps = [(x - max(scores)).exp() for x in scores]
                        heads.extend(sum(w*v[t][col] for w, t in zip(exps, prefix, strict=True)) / sum(exps)
                                     for col in range(64))
                    attention = linear(heads, output, np.zeros(WIDTH))
                    yield sum((a+b)**2 for a, b in zip(embeddings[i][:WIDTH], attention, strict=True))


def test_all_positions_and_ordered_pairs_enclose_independent_oracle():
    rng = np.random.default_rng(225)
    rows = rng.uniform(-.05, .05, (3, HIDDEN))
    gamma = rng.uniform(-1, 1, HIDDEN)
    qkv = tuple((np.pad(rng.uniform(-.1, .1, (n, 4)), ((0, 0), (0, HIDDEN-4))),
                 rng.uniform(-.25, .25, n)) for n in (128, 64, 64))
    output = np.zeros((WIDTH, WIDTH))
    output[:5] = rng.uniform(-.05, .05, (5, WIDTH))
    bounds = list(squared_norm_batches(rows, gamma, qkv, output, 1e-6, 1e6, check=_check))
    oracle = list(_oracle(rows, gamma, qkv, output, 1e-6))
    intervals = [(lo, hi) for lower, upper in bounds for lo, hi in zip(lower, upper, strict=True)]
    assert len(intervals) == len(oracle) == 90
    for (lo, hi), square in zip(intervals, oracle, strict=True):
        assert Decimal(float(lo)) <= square <= Decimal(float(hi))
        assert hi - lo < 1e-9


def test_reports_refusal_and_inconclusive_overlap_without_candidate_ids():
    for lo, hi, status in (
        (0., 0., "refused-ideal"),
        (.062**2, .062**2, "refused-uniform-error-ball"),
        (0., 1., "inconclusive"),
        (.1**2, .1**2, "passes-screened-family-only"),
    ):
        report = discriminate([(np.array([lo]), np.array([hi]))], check=_check)
        assert report["candidate_count"] == 1
        assert report["status"] == status
        assert set(report) == {
            "candidate_count", "status", "ideal_minimum", "ideal_maximum", "error_ball_minimum",
            "error_ball_maximum", "all_screened_rows_robust", "ideal_refusal", "refutes_uniform_margin",
            "outside_for_entire_error_ball",
        }


@pytest.mark.parametrize("retirement_fault", [False, True])
def test_mixed_screen_uses_only_bound_source_slices_and_retires_before_return(monkeypatch, retirement_fault):
    from pathlib import Path
    from time import monotonic
    from types import SimpleNamespace

    reads = []

    @contextmanager
    def reader(checkpoint, resources):
        resources.check()

        def read(name, shape, selection, *, preserve_bf16=False):
            reads.append((name, selection.stop, preserve_bf16))
            return np.zeros(shape, dtype=np.float32)[selection]

        yield {"rms_norm_eps": 1e-6, "rope_theta": 1e6}, read
        if retirement_fault:
            raise ValueError("descriptor identity changed")

    monkeypatch.setattr(ideal_screen, "VOCABULARY_SIZE", 2)
    monkeypatch.setattr(ideal_screen.continuation, "_locked_checkpoint_reader", reader)
    args = (Path(ideal_screen.continuation.CHECKPOINT_REVISION),
            SimpleNamespace(check=_check), monotonic() + 20)
    if retirement_fault:
        with pytest.raises(ValueError, match="descriptor identity changed"):
            ideal_screen._screen(*args, single_distractor=True)
    else:
        result = ideal_screen._screen(*args, single_distractor=True)
        assert result["candidate_count"] == 30
        assert result["status"] == "refused-ideal"
    assert reads[-5:] == [
        ("model.embed_tokens.weight", 2, True),
        ("model.layers.0.self_attn.q_proj.weight", 128, False),
        ("model.layers.0.self_attn.q_proj.bias", 128, False),
        ("model.layers.0.self_attn.k_proj.weight", 64, False),
        ("model.layers.0.self_attn.k_proj.bias", 64, False),
    ]
