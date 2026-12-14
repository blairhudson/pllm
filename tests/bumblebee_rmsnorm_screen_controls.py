"""Pure generated controls: python -B tests/bumblebee_rmsnorm_screen_controls.py."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
import sys
from unittest.mock import patch


class _NoNativeImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("pllm._native", "tenseal"):
            raise AssertionError(f"unexpected import: {fullname}")


sys.meta_path.insert(0, _NoNativeImports())

import numpy as np

from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_rmsnorm_screen as screen


def _expect_refusal(phrase, invoke):
    try:
        invoke()
    except ValueError as error:
        assert phrase in str(error), error
    else:
        raise AssertionError(f"expected refusal: {phrase}")


def _issue(raw, gamma, sources, **options):
    return screen._GeneratedScreen(raw, gamma, sources, session=b"s" * 32,
                                   request=b"r" * 32, **options)


def _summarize(issued, report):
    prepared = issued._prepared
    owner = prepared.composition
    key_rows = owner.kv.keys
    q = owner.projection
    wide = screen.resident.wide

    def codes(row, projection, weights, bias):
        return tuple(x // screen.FLOOR for x in wide._scalar_oracle(
            row, weights, bias, projection.codebook, projection.position, projection.target_scale))

    query = codes(prepared.rows[-1], q, prepared.query_weights, prepared.sources[2][1])
    width = screen.resident.key.DIM
    scores = []
    for index, (row, projection) in enumerate(zip(prepared.rows, key_rows, strict=True)):
        key = codes(row, projection, prepared.keys[0], prepared.sources[0][1])
        doubles = screen.resident.QUERY_HEADS // projection.heads
        scores.append(tuple(sum(query[h * width + i] * key[h // doubles * width + i]
                                for i in range(width)) for h in range(q.heads)))
        assert all(abs(score) <= report["intersected_bounds"][h][index]
                   for h, score in enumerate(scores[-1]))
    return {
        "producer_sha256": report["producer_sha256"],
        "score_scale": q.floor_scale * key_rows[0].floor_scale,
        "paired_bound": max(map(max, report["paired_bounds"])),
        "rmsnorm_bound": max(map(max, report["rmsnorm_bounds"])),
        "intersection_bound": report["score_code_bound"],
        "range_limit": report["logit_score_limit_inclusive"],
        "range_pass": report["logit_range_pass"],
        "signed_gap_pass": report["signed_gap_pass"],
        "weighted_range_pass": report["weighted_range_pass"],
        "witness_position4": scores[-1][0],
        "final_rmsnorm_head0": report["rmsnorm_bounds"][0][-1],
        "final_independent_head0": report["independent_final"][0],
        "checked_codes": sum(map(len, scores)),
    }


def _aligned(power):
    raw, gamma, k, v, q = generated.fixture()
    raw.fill(0)
    raw[:, :32] = 1
    k[0].fill(0)
    q[0].fill(0)
    k[0][:, :32] = q[0][:, :32] = 2.0**power
    return raw, gamma, (k, v, q)


def _cancellation():
    raw, gamma, k, v, q = generated.fixture()
    # Unequal gamma and opposite skew head maps; actual RoPE/floors stay in use.
    gamma[1] = -0.5
    gamma[2] = 0
    k[0].fill(0)
    q[0].fill(0)
    for start in range(0, len(q[0]), 64):
        q[0][start:start + 32, 0] = 2.0**-10
        q[0][start + 32:start + 64, 1] = 2.0**-10
    for start in range(0, len(k[0]), 64):
        k[0][start:start + 32, 1] = -2.0**-10
        k[0][start + 32:start + 64, 0] = 2.0**-10
    return _issue(raw, gamma, (k, v, q))


def _signed_floor_and_quantizer():
    # Reduced exact arithmetic, including nonaligned signed biases and half-code ties.
    def projected(row, vectors, biases):
        words = tuple(round(x) for x in row)
        return tuple((sum(lane.get(i, 0) * z for i, z in enumerate(words)) + bias) // screen.FLOOR
                     for lane, bias in zip(vectors, biases, strict=True))

    q_vectors = ({0: screen.FLOOR, 1: -screen.FLOOR // 3}, {1: 2 * screen.FLOOR})
    k_vectors = ({0: -screen.FLOOR, 1: 2 * screen.FLOOR}, {0: screen.FLOOR})
    q_bias = (-3, 1)
    k_bias = (screen.FLOOR - 1, 0)

    def head(vectors, biases):
        errors = tuple(Fraction(sum(map(abs, vector.values())), 2)
                       + max(abs(bias), abs(bias - screen.FLOOR + 1))
                       for vector, bias in zip(vectors, biases, strict=True))
        return screen._head(vectors, errors, 1, 4)

    rows = [row for row in product((Fraction(i, 2) for i in range(-4, 5)), repeat=2)
            if sum(x*x for x in row) <= 4]
    checked = {}
    for same in (False, True):
        bound = screen._score_bound(head(q_vectors, q_bias), head(k_vectors, k_bias), 4, same_row=same)
        pairs = zip(rows, rows, strict=True) if same else product(rows, repeat=2)
        observed = max(abs(sum(q * k for q, k in zip(projected(x, q_vectors, q_bias),
                                                   projected(y, k_vectors, k_bias), strict=True)))
                       for x, y in pairs)
        assert observed <= bound
        checked["same_row" if same else "independent"] = [observed, bound]
    return checked


def _unchanged_gate_boundaries():
    scale = 1 << 30
    weighted = ((0,),)
    oracle = screen.box.range_oracle
    assert oracle(((4 * scale,),), scale, weighted)["logit_range_pass"]
    assert not oracle(((4 * scale + 1,),), scale, weighted)["logit_range_pass"]
    assert oracle(((2**62 - 1,),), scale, weighted)["signed_gap_pass"]
    assert not oracle(((2**62,),), scale, weighted)["signed_gap_pass"]


def main():
    gates = {}
    good = _issue(*_aligned(-10))
    bad = _issue(*_aligned(-9))
    _expect_refusal("producer differs", lambda: good.run(replace(good._prepared)))
    _expect_refusal("producer differs", lambda: good.run(bad._prepared))
    _expect_refusal("epsilon differs", lambda: _issue(*_aligned(-10), epsilon=Fraction("0.000002")))
    _expect_refusal("not issued", lambda: screen.resident._check_issued(good._prepared, context=True))
    rescued = _summarize(good, good.run(good._prepared))
    _expect_refusal("already consumed", lambda: good.run(good._prepared))
    assert rescued["intersection_bound"] <= rescued["range_limit"] < rescued["paired_bound"]
    assert rescued["range_pass"] and rescued["signed_gap_pass"]
    aligned = _summarize(bad, bad.run(bad._prepared))
    assert aligned["witness_position4"] > aligned["range_limit"]
    assert not aligned["range_pass"] and aligned["signed_gap_pass"]
    cancel = _cancellation()
    cancellation = _summarize(cancel, cancel.run(cancel._prepared))
    assert cancellation["final_rmsnorm_head0"] * 100 < cancellation["final_independent_head0"]
    assert cancellation["range_pass"] and cancellation["signed_gap_pass"]
    gates.update(wrong_object=True, wrong_producer=True, wrong_epsilon=True,
                 execution_registration_retired=True, replay=True)
    _unchanged_gate_boundaries()
    print(json.dumps({"rescued": rescued, "aligned": aligned, "same_row_cancellation": cancellation,
                      "signed_floor_ties_and_bias": _signed_floor_and_quantizer(),
                      "identity_refusals": gates, "unchanged_gate_boundaries": True},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    with (patch.object(screen.resident.key, "_read_bounded_checkpoint", side_effect=AssertionError),
          patch.object(screen.resident, "_read_joined_source", side_effect=AssertionError),
          patch("pllm.runtime.shared_mpc.ReferenceDealer", side_effect=AssertionError)):
        main()
