"""Exact reciprocal convergence on generated SDK fixtures and public contexts."""

from __future__ import annotations

from dataclasses import asdict, replace
from functools import cache
from math import sqrt

import numpy as np

from pllm.runtime.shared_convergence import (
    ConvergenceRefusal, ReciprocalSchedule, certify_reciprocal_convergence,
)
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_norm_probe import exact_probe_schedule, norm_oracle

from .shared_feedback_probe import _feedback_fixture, _feedback_oracle
from .shared_kv_probe import _INPUT_BOUND, _fixture as kv_fixture, attention_oracle
from .shared_layer_probe import _fixture as layer_fixture, _oracle as layer_oracle


def _rounds(floors, products, method):
    slots, carries = exact_probe_schedule(floors, method)
    return products + len(carries) + sum(1 if slot.method == "beaver" else 2 for slot in slots)


def _refinement_rounds(schedule, scale, probability, method):
    floors = []
    bits, probability_bits = scale.bit_length() - 1, probability.bit_length() - 1
    for step in range(schedule.steps):
        if step or schedule.first_product_floor:
            floors.append((f"refine.{step}.product", (1,), bits))
        if step or schedule.first_update_floor:
            floors.append((f"refine.{step}.update", (1,), probability_bits))
    return _rounds(floors, 2 * max(0, schedule.steps - 1), method)


def _quote(proof, method):
    def rounds(schedule: ReciprocalSchedule):
        return _refinement_rounds(schedule, proof.scale, proof.probability_scale, method)

    reference, choice = proof.reference, proof.choice
    aligned = replace(choice, first_product_floor=choice.first_product_floor and reference.first_product_floor,
                      first_update_floor=choice.first_update_floor and reference.first_update_floor)
    reference_rounds, selected_rounds = rounds(reference), rounds(choice)
    return dict(reference=reference_rounds, choice=selected_rounds, saved=reference_rounds - selected_rounds,
                lost_elision_rounds=selected_rounds - rounds(aligned))


def _certify(attention, input_bound, queries, keys, certify):
    bound = attention.projection.output_bound(input_bound)
    return certify(scale=attention.scale, probability_scale=attention.probability_scale,
                   width=attention.width, query_bound=bound, key_bound=bound,
                   query_tokens=queries, key_tokens=keys)


def _verify_attention(plan, hidden, start, proof):
    """Check the chosen reciprocal and derived outputs on every generated head and row."""
    expected, keys, values, _ = attention_oracle(plan, hidden)
    projection = plan.projection
    query = (hidden @ projection.coefficients.T * projection.row_multipliers // projection.scale)
    query = query[..., :plan.query_heads * plan.width].reshape(-1, plan.query_heads, plan.width)
    scale, probability = plan.scale, plan.probability_scale
    coefficient = max(1, round(scale / sqrt(plan.width)))
    for pos, row in enumerate(proof.rows, start=start):
        for head in range(plan.query_heads):
            scores = (keys[0, 0, :pos + 1] @ query[pos, head] // scale) * coefficient // scale
            weights = scale + scores + (scores * scores // scale) // 2
            denominator = int(weights.sum())
            lo, hi = row.denominator_interval
            if not lo <= denominator <= hi:
                raise SharedMPCError("generated attention denominator exceeds public certificate")

            def inverse(schedule):
                code = schedule.initializers[pos - start]
                for _ in range(schedule.steps):
                    code = code * (2 * probability - denominator * code // scale) // probability
                return code

            actual = inverse(proof.choice)
            if actual != inverse(proof.reference):
                raise SharedMPCError("generated attention reciprocal differs from four-step reference")
            output = ((weights * actual // scale) @ values[0, 0, :pos + 1]) // probability
            np.testing.assert_array_equal(output, expected[0, head, pos])
    return plan.query_heads * len(proof.rows)


def run_shared_convergence_probe() -> dict:
    """Recheck fixtures locally and quote round changes through exact SDK schedules."""
    certify = cache(certify_reciprocal_convergence)
    cases = []

    def record(name, proof, method, *, checked=0, full_reference=None):
        quote = _quote(proof, method)
        item = dict(case=name, geometry=[proof.query_tokens, proof.key_tokens],
                    qk_bound=proof.query_bound, score_interval=proof.score_interval,
                    denominators_checked=sum(hi - lo + 1 for lo, hi in
                                             (row.denominator_interval for row in proof.rows)),
                    first_and_last_denominator_intervals=[proof.rows[0].denominator_interval,
                                                          proof.rows[-1].denominator_interval],
                    first_and_last_default_counterexamples=[proof.rows[0].default_counterexamples,
                                                            proof.rows[-1].default_counterexamples],
                    reference=asdict(proof.reference), choice=asdict(proof.choice),
                    default_min_steps=next(step for step in range(5) if all(
                        row.default_counterexamples[step] is None for row in proof.rows)),
                    charged_search_visits=proof.visits, backend=method, reciprocal_duplex_rounds=quote,
                    generated_head_rows_checked=checked)
        if full_reference is not None:
            item["full_fixture_duplex_rounds"] = dict(reference=full_reference,
                                                      choice=full_reference - quote["saved"])
        cases.append(item)
        return quote["saved"]

    def layer_check(name, plan, hidden, start, stop):
        proof = _certify(plan.attention, plan.bounds[0], stop - start, stop, certify)
        pre, _ = norm_oracle(hidden[0, :stop], plan.before_attention, True)
        checked = _verify_attention(plan.attention, pre[None], start, proof)
        floors, products = plan.schedule("layer", start, stop)
        return record(name, proof, "hybrid_tree", checked=checked,
                      full_reference=_rounds(floors, len(products), "hybrid_tree"))

    layer, hidden = layer_fixture(True, reduced_attention=True, staircase_norm=True)
    for name, start, stop in (("layer_prefill", 0, 3), ("layer_resident_decode", 3, 4),
                              ("layer_replay_decode", 0, 4)):
        layer_check(name, layer, hidden, start, stop)

    feedback, prompt = _feedback_fixture(reduced_rounds=True)
    tokens, _ = _feedback_oracle(feedback, prompt)
    prefixes = [np.concatenate((prompt, embedding[None, None]), axis=1)
                for embedding in feedback.embeddings]
    branches_by_layer = []
    for plan in feedback.layers:
        branches_by_layer.append(prefixes)
        prefixes = [layer_oracle(plan, branch, check_decode=False)[0] for branch in prefixes]

    feedback_rounds = {}
    for mode, positions in (("serial", [(0, 1), (1, 2)]), ("lookahead", [(0, 2)])):
        saved = 0
        for index, (plan, branches) in enumerate(zip(feedback.layers, branches_by_layer, strict=True)):
            for start, stop in positions:
                proof = _certify(plan.attention, plan.bounds[0], stop - start, stop, certify)
                selected = branches if mode == "lookahead" else [branches[tokens[0]]]
                norms = [norm_oracle(branch[0, :stop], plan.before_attention, True)[0] for branch in selected]
                checked = sum(_verify_attention(plan.attention, pre[None], start, proof) for pre in norms)
                saved += record(f"feedback_{mode}_layer{index + 1}_context{stop}", proof, "hybrid_tree",
                                checked=checked)
        floors, products = feedback.schedule(mode == "lookahead")
        baseline = _rounds(floors, len(products), "hybrid_tree")
        feedback_rounds[mode] = dict(reference=baseline, choice=baseline - saved)

    for prefill, decode in ((4, 2), (16, 4)):
        kv, hidden = kv_fixture(prefill + decode)
        kv = replace(kv, reduced_rounds=True)
        for stop in range(prefill, prefill + decode + 1):
            for start in (0,) if stop == prefill else (stop - 1, 0):
                proof = _certify(kv, _INPUT_BOUND, stop - start, stop, certify)
                checked = _verify_attention(kv, hidden[:, :stop], start, proof)
                mode = "prefill" if stop == prefill else ("resident" if start else "replay")
                record(f"kv_{prefill}+{decode}_{mode}_context{stop}", proof, "beaver", checked=checked)

    for name, plan, bound in (("layer", layer.attention, layer.bounds[0]),
                              ("feedback_layer2", feedback.layers[1].attention, feedback.layers[1].bounds[0]),
                              ("kv", kv, _INPUT_BOUND)):
        for queries, keys in ((1, 8), (1, 64), (1, 256), (1, 1024), (4, 1024), (1, 4096), (1024, 1024)):
            label = f"public_{name}_q{queries}_k{keys}"
            try:
                proof = _certify(plan, bound, queries, keys, certify)
            except ConvergenceRefusal as exc:
                cases.append(dict(case=label, geometry=[queries, keys], refusal=str(exc)))
            else:
                record(label, proof, "hybrid_tree")

    alternative = certify(scale=8, probability_scale=64, width=1, query_bound=1,
                          key_bound=1, query_tokens=1, key_tokens=3)
    record("public_alternative_initializer_control", alternative, "hybrid_tree")
    loses_elision = certify(scale=4, probability_scale=128, width=2, query_bound=1,
                            key_bound=1, query_tokens=1, key_tokens=11)
    record("public_lost_elision_control", loses_elision, "hybrid_tree")
    return dict(schema="pllm.shared_convergence_probe.v1",
                scope="offline public integer certificate and generated clear checks; rounds projected",
                cases=cases, feedback_tokens=tokens, feedback_duplex_rounds=feedback_rounds)
