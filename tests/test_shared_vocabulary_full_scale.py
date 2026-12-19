import hashlib
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_packets, _wide_schedule
from pllm.metrics.shared_vocabulary_full_scale_probe import run_shared_vocabulary_full_scale
from pllm.runtime import shared_wide
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan


def test_single_opening_graph_scale_keeps_head_and_embedding_seeds():
    legacy, prompt = vocabulary_graph_scale_fixture(width=16, decisions=8, candidates=256)
    wide, wide_prompt = vocabulary_graph_scale_fixture(width=16, decisions=8, candidates=256, single_opening=True)
    np.testing.assert_array_equal(wide_prompt, prompt)
    np.testing.assert_array_equal(wide.head_weight, legacy.head_weight)
    np.testing.assert_array_equal(wide.vocabulary.embeddings, legacy.vocabulary.embeddings)
    assert (wide.vocabulary.algorithm, wide.vocabulary.single_opening) == ("radix_fss", True)
    for candidates in (512, 1024):
        with pytest.raises(ValueError, match="choose a serial vocabulary"):
            vocabulary_graph_scale_fixture(width=16, decisions=8, candidates=candidates)
        full, _ = vocabulary_graph_scale_fixture(width=16, decisions=8, candidates=candidates, single_opening=True)
        assert full.head_weight.shape == full.vocabulary.embeddings.shape == (candidates, 16)
        assert full.vocabulary.original_ids is None


@pytest.mark.parametrize("split_levels", [0, 1])
def test_packed_quote_matches_fused_vocabulary_delivery(split_levels):
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=2, candidates=8, single_opening=True)
    plan = replace(
        fused_vocabulary_plan(plan), precompute_embeddings=True,
        vocabulary=replace(plan.vocabulary, split_selector_levels=split_levels),
    )
    quote = quote_vocabulary_graph_scale(plan, continuation_exchange_limit=64)
    assert quote["status"] == "quoted"
    ledger = quote["allocated"]
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    _, packets, steps = _issue_wide_packets(
        digest, _wide_schedule(plan, digest), packed_split_operations=plan.packed_split_operations(),
    )
    try:
        material = [step["material_per_party"] for step in steps]
        assert ledger["total"] == dict(
            floor_elements=sum(row["masks"] for row in material),
            key_bytes=sum(row["key_bytes"] for row in material),
            body_bytes=sum(row["body_bytes"] for row in material),
            exchanges=sum(step["dependent_duplex_rounds"] for step in steps),
            ring_words=sum(row["masks"] + 2 * (row["core_triples"] + row["carry_triples"]) for row in material),
        )
        assert ledger["exchanges_by_step"] == [step["dependent_duplex_rounds"] for step in steps]
        assert sum(step["selector_key_bytes_per_party"] for step in steps) == sum(
            cost["key_bytes"] for name, cost in ledger["by_operation"].items() if name.startswith("vocabulary.")
        )
        assert quote["lookup_key_bytes"] == sum(step["decoder_lookup_key_bytes_per_party"] for step in steps)
    finally:
        for packet in packets:
            packet.cancel()


def test_full_scale_frontiers_separate_cap_refusal_and_continuation_limits(monkeypatch):
    def unexpected_issue(*args, **kwargs):
        pytest.fail("admission benchmark issued correlated material")

    monkeypatch.setattr(shared_wide, "_issue_step", unexpected_issue)
    report = run_shared_vocabulary_full_scale()
    profiles = {(profile["width"], profile["candidates"]): profile for profile in report["profiles"]}
    assert {
        shape: tuple(frontier["maximum"]["decisions"] for frontier in profile["frontiers"].values())
        for shape, profile in profiles.items()
    } == {
        (4, 256): (16, 14, 15), (4, 512): (9, 8, 8), (4, 1024): (4, 4, 4),
        (16, 256): (13, 10, 11), (16, 512): (8, 7, 7), (16, 1024): (4, 4, 4),
    }
    for profile in profiles.values():
        above = profile["frontiers"]["material_admission"]["first_above"]
        assert above["binding"] == ["key_bytes"]
        assert above["minimum_key"]["key_bytes"] > 2 << 20
    narrow = profiles[16, 256]["requested"]
    assert narrow["binding"] == ["key_bytes"] and narrow["minimum_key"]["key_bytes"] == 2_525_233
    plan, _ = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    plan = fused_vocabulary_plan(replace(plan, precompute_embeddings=True))
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    with pytest.raises(SharedMPCError, match="aggregate or stage material budget"):
        _issue_wide_packets(digest, _wide_schedule(plan, digest))
    wide = profiles[16, 512]["requested"]
    assert wide["status"] == "quoted"
    assert wide["allocated"]["key_bytes"] == 2_096_821
    assert wide["peak_continuation_exchanges"] == 78
    assert wide["continuation_limit"]["minimum_key_total"]["key_bytes"] == 2_288_267
    split_once, split_twice, *_ = profiles[16, 512]["split_selector_sensitivity"]
    # First level has 256 lanes per decision: replacing 412-byte arithmetic
    # keys with 147-byte packed split keys saves 542,720 bytes across eight decisions.
    assert split_once["minimum_key"]["key_bytes"] == wide["minimum_key"]["key_bytes"] - 542_720
    assert split_once["estimate"] and split_once["peak_continuation_exchanges"] == 63
    assert split_twice["continuation_limit"]["binding"] == ["fixed_exchanges"]
    assert min(r["peak_continuation_exchanges"] for r in profiles[16, 256]["split_selector_sensitivity"]) == 71
    need_69 = quote_vocabulary_graph_scale(plan, continuation_exchange_limit=69, split_selector_levels=3)
    need_68 = quote_vocabulary_graph_scale(plan, continuation_exchange_limit=68, split_selector_levels=3)
    assert need_69["continuation_limit"]["binding"] == []
    assert need_69["continuation_limit"]["minimum_key_total"]["key_bytes"] == 2_086_355
    assert need_68["continuation_limit"]["binding"] == ["key_bytes"]
