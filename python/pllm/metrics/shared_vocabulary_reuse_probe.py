"""Local certificate coverage and exact counterexamples for vocabulary reuse."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from pllm.runtime.shared_vocabulary_reuse import certify_vocabulary_reuse

from .shared_layer_probe import _oracle
from .shared_vocabulary_probe import vocabulary_fixture


def _witnesses(plan):
    """Compare two admitted input histories ending in the same public candidate."""
    first = plan.layers[0]
    embeddings = plan.vocabulary.embeddings
    bound = first.input_bound
    old_ids = (int(np.argmin(embeddings[:, 0])), int(np.argmax(embeddings[:, 0])))
    results = []
    for position in range(plan.decisions):
        cases = []
        for prompt_word, old_id in zip((-bound, bound), old_ids, strict=True):
            prompt = np.full((1, 1, embeddings.shape[1]), prompt_word, dtype=np.int64)
            rows = prompt
            if position:
                previous = np.repeat(embeddings[None, old_id:old_id + 1], position - 1, axis=1)
                rows = np.concatenate((prompt, previous, embeddings[None, :1]), axis=1)
            hidden, _, _ = _oracle(first, rows, check_decode=False)
            cases.append(dict(prompt_word=prompt_word, previous_id=old_id if position > 1 else None,
                              layer_output=hidden[0, -1].tolist()))
        results.append(cases if cases[0]["layer_output"] != cases[1]["layer_output"] else None)
    return results


def run_shared_vocabulary_reuse_probe(*, counts: tuple[int, ...] = (256, 512, 1024)) -> dict:
    """Audit every position of each fixture without sharing or running a private session."""
    cases = []
    for count in counts:
        plan, _ = vocabulary_fixture(count, decisions=16, single_opening=count > 256)
        first, second = plan.layers[:2]
        started = perf_counter()
        steps = certify_vocabulary_reuse(first, second, plan.vocabulary.embeddings, decisions=plan.decisions)
        seconds = perf_counter() - started
        positions = []
        for position, (step, witness) in enumerate(zip(steps, _witnesses(plan), strict=True)):
            eligible = step is not None and step.layer_output_table is not None
            if eligible and witness is not None:
                raise AssertionError("exact counterexample contradicts the universal certificate")
            entry = dict(
                position=position, context=position + 1, whole_layer_table_eligible=eligible,
                counterexample=witness,
            )
            if step is not None:
                entry.update(
                    layer_output_certified_candidate_lanes=sum(
                        lo == hi for row in step.layer_output for lo, hi in row
                    ),
                    qkv_certified_candidates_by_lane=[
                        sum(lo == hi for lo, hi in lane) for lane in zip(*step.next_qkv, strict=True)
                    ],
                    qkv_lanes_certified_for_all_candidates=step.qkv_lanes,
                )
            positions.append(entry)
        cases.append(dict(candidates=count, decisions=plan.decisions, local_certificate_seconds=seconds,
                          layer_output_width=plan.head_weight.shape[1],
                          qkv_width=second.attention.projection.coefficients.shape[0],
                          continued_counterexample_candidate_id=0, positions=positions))
    return dict(schema="pllm.shared_vocabulary_reuse_probe.v1",
                scope="local public bounds and synthetic exact counterexamples; no private execution or transport",
                cases=cases)
