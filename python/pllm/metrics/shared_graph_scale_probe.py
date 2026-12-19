"""Compare exact binary cycles and the existing serial private vocabulary path."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_attention_bounds import score_coefficient
from pllm.runtime.shared_embedding_precompute import _PublicEmbeddingPrecompute
from pllm.runtime.shared_graph_scale import quote_binary_graph_scale, quote_vocabulary_graph_scale
from pllm.runtime.shared_lookup_compact import _PublicFeedbackScores
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_probe import norm_oracle
from pllm.runtime.shared_sustained import SustainedFeedbackPlan
from pllm.runtime.shared_vocabulary import PrivateVocabularyPlan
from pllm.runtime.shared_vocabulary_feedback import VocabularyFeedbackPlan

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _measure_cycles
from .shared_norm_scale_probe import norm_scale_fixture
from .shared_sustained_probe import sustained_oracle
from .shared_vocabulary_probe import measure_vocabulary_feedback, measure_vocabulary_selection

WIDTHS = (4, 8, 16, 32)
HORIZONS = (16, 32, 48)
VOCABULARIES = (2, 8, 32, 256)
_VOCABULARY_ARMS = ("tree", "radix_fss")
_RTT_MS = 30

PlanTransform = Callable[[SustainedFeedbackPlan], SustainedFeedbackPlan]


def graph_scale_fixture(*, width: int, decisions: int) -> tuple[SustainedFeedbackPlan, np.ndarray]:
    """Extend the width-probe fixture to longer horizons without changing its weights."""
    integer(decisions, "decisions", minimum=2, maximum=64)
    if decisions % 2:
        raise ValueError("binary graph scale requires complete decision pairs")
    plan, prompt = norm_scale_fixture(width=width, decisions=16, compact_staircase=True)
    layers = tuple(
        replace(layer, capacity=decisions, attention=replace(
            layer.attention, reciprocal_method="indexed", score_method="fusion",
        ))
        for layer in plan.feedback.layers
    )
    return reuse_prefix_attention(replace(plan, decisions=decisions, feedback=replace(plan.feedback, layers=layers))), prompt


def combined_graph_scale_plan(plan: SustainedFeedbackPlan) -> SustainedFeedbackPlan:
    """Enable the compact lookups and norm tails from the winning binary cycle."""
    layers = tuple(replace(layer, fuse_norm_tail=True) for layer in plan.feedback.layers)
    return replace(plan, compact_lookups=True, feedback=replace(plan.feedback, layers=layers))


def integrated_graph_scale_plan(plan: SustainedFeedbackPlan) -> SustainedFeedbackPlan:
    """Add public embedding/score reuse and interval norm/MLP lookups."""
    layers = tuple(replace(layer, norm_lookup="inverse_interval", gate_fusion="interval")
                   for layer in plan.feedback.layers)
    return replace(
        plan, feedback=replace(plan.feedback, layers=layers),
        precompute_embeddings=True, aggregate_equal_scores=True,
    )


def _binary_arms(plan, transform, include_integrated):
    combined = combined_graph_scale_plan(plan)
    transforms = [("control", None), ("combined", None)]
    if include_integrated:
        transforms.append(("integrated", integrated_graph_scale_plan))
    if transform is not None:
        transforms.append(("transformed", transform))
    for name, apply in transforms:
        arm = plan if name == "control" else combined
        optimized = name != "control"
        if apply is not None:
            arm = apply(arm)
            if not isinstance(arm, SustainedFeedbackPlan):
                raise TypeError("graph scale transform must return a SustainedFeedbackPlan")
            if (arm.decisions != plan.decisions or not arm.lookahead
                    or arm.feedback.embeddings.shape != plan.feedback.embeddings.shape
                    or len(arm.feedback.layers) != len(plan.feedback.layers)):
                raise ValueError("graph scale transform changed decisions, width, depth, or lookahead")
        quote = quote_binary_graph_scale(arm, wide_arithmetic=optimized, global_allocation=optimized)
        yield name, arm, quote


def vocabulary_graph_scale_fixture(
    *, width: int, decisions: int, candidates: int, single_opening: bool = False,
) -> tuple[VocabularyFeedbackPlan, np.ndarray]:
    """Reuse the graph scale layers and seeds for serial vocabulary feedback."""
    if type(single_opening) is not bool:
        raise ValueError("single_opening must be boolean")
    counts = (*VOCABULARIES[1:], 512, 1024, 2048) if single_opening else VOCABULARIES[1:]
    if candidates not in counts:
        raise ValueError(f"choose a serial vocabulary from {counts}")
    integer(decisions, "decisions", minimum=1, maximum=64)
    binary, prompt = graph_scale_fixture(width=width, decisions=2)
    # The serial runner has stock exact layers and a distinct vocabulary inventory.
    layers = tuple(replace(
        layer, capacity=decisions, reuse_attention=False,
        attention=replace(layer.attention, score_method="zero_square", reciprocal_method="lookup"),
    ) for layer in binary.feedback.layers)
    rng = np.random.default_rng(612 + candidates)
    embeddings = rng.integers(-76, 77, size=(candidates, width), dtype=np.int64)
    head = rng.integers(-4, 5, size=(candidates, width), dtype=np.int8)
    bound = int(np.abs(head.astype(np.int64)).sum(axis=1).max()) * layers[-1].output_bound
    vocabulary = PrivateVocabularyPlan(
        embeddings, bound, layers[0].attention.scale, algorithm="radix_fss" if single_opening else "tree",
        single_opening=single_opening,
    )
    return VocabularyFeedbackPlan(layers, vocabulary, head, decisions), prompt


def graph_scale_sweep(
    *, transform: PlanTransform | None = None, include_integrated: bool = False,
) -> list[dict]:
    """Quote every width × horizon × vocabulary without issuing material."""
    cases = []
    for width in WIDTHS:
        for decisions in HORIZONS:
            binary, _ = graph_scale_fixture(width=width, decisions=decisions)
            cases.append(dict(
                width=width, decisions=decisions, candidates=2, scope="paired_binary_cycle",
                arms={name: quote for name, _, quote in _binary_arms(binary, transform, include_integrated)},
            ))
            for candidates in VOCABULARIES[1:]:
                serial, _ = vocabulary_graph_scale_fixture(width=width, decisions=decisions, candidates=candidates)
                cases.append(dict(
                    width=width, decisions=decisions, candidates=candidates, scope="serial_vocabulary_feedback",
                    arms={name: quote_vocabulary_graph_scale(replace(
                        serial, vocabulary=replace(serial.vocabulary, algorithm=name),
                    )) for name in _VOCABULARY_ARMS},
                ))
    return cases


def public_embedding_precompute_sweep() -> list[dict]:
    """Measure local public-only precompute work and the binary shortcut's eligibility.

    A matrix of public scores is not a public selected score. This probe
    enumerates only fixed embedding rows and never consults a selected token,
    a prompt share, or a later-layer activation.
    """
    rows = []
    for width in WIDTHS:
        binary, _ = graph_scale_fixture(width=width, decisions=2)
        layer = binary.feedback.layers[0]
        attention = layer.attention
        matrix = attention.projection
        scale = attention.scale
        coefficient = score_coefficient(scale, attention.width)
        bound = attention.fused_raw_bound(layer.bounds[0], layer.bounds[0])
        for candidates in VOCABULARIES:
            if candidates == 2:
                embeddings = binary.feedback.embeddings
            else:
                serial, _ = vocabulary_graph_scale_fixture(width=width, decisions=1, candidates=candidates)
                embeddings = serial.vocabulary.embeddings
            began = perf_counter()
            if candidates == 2:
                qkv = np.asarray(_PublicEmbeddingPrecompute.compile(embeddings, layer).qkv, dtype=object)
            else:
                normalized, _ = norm_oracle(embeddings, layer.before_attention, True)
                qkv = (normalized.astype(object) @ matrix.coefficients.astype(object).T
                       * matrix.row_multipliers // matrix.scale)
            projected = perf_counter()
            dim = attention.width
            query = qkv[:, :attention.query_heads * dim].reshape(candidates, attention.query_heads, dim)
            key = qkv[:, attention.query_heads * dim:(attention.query_heads + attention.kv_heads) * dim]
            key = key.reshape(candidates, attention.kv_heads, dim)
            repeats = attention.query_heads // attention.kv_heads
            distinct = []
            for head in range(attention.query_heads):
                raw = query[:, head] @ key[:, head // repeats].T
                if abs(raw).max() > bound:
                    raise SharedMPCError("public embedding sweep exceeded certified fused score range")
                distinct.append(len(set((scale + (raw // scale) * coefficient // scale).flat)))
            constant = all(count == 1 for count in distinct)
            if candidates == 2 and constant != (_PublicFeedbackScores.certify(binary.feedback) is not None):
                raise SharedMPCError("public score enumeration disagrees with runtime binary proof")
            rows.append(dict(
                width=width, candidates=candidates, timing_scope="local_public_precompute_only",
                public_embedding_words=int(embeddings.size), public_qkv_words=int(qkv.size),
                ordered_candidate_pairs_per_head=candidates ** 2,
                int64_full_score_table_bytes=8 * attention.query_heads * candidates ** 2,
                distinct_scores_by_head=distinct, all_scores_constant_per_head=constant,
                runtime_binary_score_shortcut=candidates == 2 and constant,
                public_norm_and_qkv_seconds=projected - began,
                public_pair_enumeration_seconds=perf_counter() - projected,
            ))
    return rows


def _verify_binary_quote(result, quote, issued):
    if result["status"] != "measured":
        raise SharedMPCError(f"quoted binary graph did not execute: {result}")
    allocated = quote["allocated"]
    total = allocated["total"]
    for fill in (result["initial"], *(cycle["replacement"] for cycle in result["cycles"])):
        if (fill["session_id"] in issued or fill["floor_elements"] != total["floor_elements"]
                or fill["keys_and_direct_tables_per_party"] != total["key_bytes"]
                or fill["material_body_bytes_per_party"] != total["body_bytes"]):
            raise SharedMPCError("binary graph stock differs from quote or reuses a session")
        issued.add(fill["session_id"])
    for cycle in result["cycles"]:
        steps = cycle["execution"]["steps"]
        if ([s["dependent_duplex_rounds"] for s in steps] != allocated["exchanges_by_step"]
                or sum(_ring_words(s["material_per_party"]) for s in steps) != total["ring_words"]):
            raise SharedMPCError("binary graph execution differs from quoted exchanges")


def _ring_words(material):
    return material["masks"] + 2 * (material["core_triples"] + material["carry_triples"])


async def _binary_measurements(link, profiles, transform, include_integrated, cycles, native_threads):
    reports = []
    issued = set()
    for width, decisions in profiles:
        plan, prompt = graph_scale_fixture(width=width, decisions=decisions)
        expected = sustained_oracle(plan, prompt)
        report = dict(width=width, decisions=decisions, candidates=2, scope="replenished_binary_cycle", arms={})
        for name, arm, quote in _binary_arms(plan, transform, include_integrated):
            record = dict(quote=quote)
            if quote["status"] == "quoted":
                method = "fused" if name == "control" else "global_full_wide_fused"
                result = await _measure_cycles(link, arm, prompt, expected, method, native_threads, cycles)
                _verify_binary_quote(result, quote, issued)
                record["measurement"] = result
            report["arms"][name] = record
        reports.append(report)
    return reports


def _verify_vocabulary_quote(result, quote):
    ledger = quote["ledger"]
    steps = result["steps"]
    material = [s["material_per_party"] for s in steps]
    actual = dict(
        floor_elements=sum(m["masks"] for m in material),
        key_bytes=sum(m["key_bytes"] for m in material),
        body_bytes=sum(m["body_bytes"] for m in material),
        exchanges=sum(s["dependent_duplex_rounds"] for s in steps),
        ring_words=sum(map(_ring_words, material)),
    )
    if (actual != ledger["total"]
            or [s["dependent_duplex_rounds"] for s in steps] != ledger["exchanges_by_step"]):
        raise SharedMPCError("serial vocabulary execution differs from quote")


async def _vocabulary_measurements(link, profiles, native_threads):
    reports = []
    for width, decisions in profiles:
        for candidates in VOCABULARIES[1:]:
            plan, prompt = vocabulary_graph_scale_fixture(width=width, decisions=decisions, candidates=candidates)
            arms = {}
            for algorithm in _VOCABULARY_ARMS:
                vocabulary = replace(plan.vocabulary, algorithm=algorithm)
                bound = vocabulary.logit_bound
                logits = np.full((1, candidates), -bound, dtype=np.int64)
                logits[0, [1, candidates - 1]] = bound
                selection = await measure_vocabulary_selection(link, vocabulary, logits, native_threads=native_threads)
                resident = replace(plan, vocabulary=vocabulary)
                quote = quote_vocabulary_graph_scale(resident)
                record = dict(component_only_selection=selection, serial_feedback_quote=quote)
                if quote["status"] == "quoted":
                    result = await measure_vocabulary_feedback(link, resident, prompt, native_threads=native_threads)
                    _verify_vocabulary_quote(result, quote)
                    record["serial_feedback_measurement"] = result
                arms[algorithm] = record
            reports.append(dict(width=width, decisions=decisions, candidates=candidates, arms=arms))
    return reports


async def run_shared_graph_scale(
    *, binary_profiles: tuple[tuple[int, int], ...] = (), vocabulary_profiles: tuple[tuple[int, int], ...] = (),
    include_sweep: bool = True, include_public_precompute: bool = True, native_threads: int = 4, cycles: int = 2,
    transform: PlanTransform | None = None, include_integrated: bool = False,
) -> dict:
    """Run admission estimates and selected WAN arms, with an optional combined-plan transform.

    The callback adds a separate arm derived from the combined binary plan.
    Every measured arm must match the independent token/KV oracle for the control.
    """
    integer(cycles, "cycles", minimum=2, maximum=16)
    integer(native_threads, "native_threads", minimum=0, maximum=8)
    if binary_profiles and not native_threads:
        raise ValueError("binary WAN measurements require native point, score, and arithmetic execution")
    link = LinkConditions(latency_ms=_RTT_MS / 2)
    report = dict(
        schema="pllm.shared_graph_scale.v1", rtt_ms=_RTT_MS, conditions=BENCHMARK_WAN.to_spec(),
        native_threads=native_threads, cycles=cycles,
        vocabulary_timing_scope="local dealer preparation; paced WAN peer only, no dealer transport or refill",
        binary_timing_scope="paced WAN dealer and peer; replenished idle cycles; local synthetic client oracle",
    )
    with ExitStack() as scope:
        if binary_profiles:
            scope.enter_context(NativeArithmeticExecutor(threads=native_threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=native_threads).activate())
            report["binary_measurements"] = await _binary_measurements(
                link, binary_profiles, transform, include_integrated, cycles, native_threads,
            )
    if vocabulary_profiles:
        report["vocabulary_measurements"] = await _vocabulary_measurements(link, vocabulary_profiles, native_threads)
    if include_sweep:
        report["admission_sweep"] = graph_scale_sweep(transform=transform, include_integrated=include_integrated)
    if include_public_precompute:
        report["public_embedding_precompute"] = public_embedding_precompute_sweep()
    return report
