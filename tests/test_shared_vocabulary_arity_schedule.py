import hashlib
from dataclasses import replace

import numpy as np
import pytest

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_steps, _wide_schedule
from pllm.metrics.shared_vocabulary_probe import _VocabularyFeedbackExecution, _feedback_oracle
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_arity_schedule import VocabularyArityLayout, scheduled_arity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder_fusion import transform as ranked_norm_tails

from test_shared_vocabulary_sparse_arity import _fast_decoder, _transform
from test_shared_wide_truncation import _parties


_DENSE = dict(dense_split_tables=True, dense_short_tables=True, step_exchange_target=44)
_THREE_LEVEL = VocabularyArityLayout((4, 4, 16), (0, 1, 2))
_FOUR_LEVEL = VocabularyArityLayout((2, 8, 2, 8), (0, 1))
_LAYOUTS = (_THREE_LEVEL,) * 4 + (_FOUR_LEVEL,) * 3 + (None,) * 9


def _base():
    return _transform(ranked_norm_tails(_fast_decoder(packed_values=False)))


def test_scheduled_arity_binds_decision_order_and_beats_uniform_target():
    stock = _base()
    plan = scheduled_arity_vocabulary_plan(stock, _LAYOUTS)
    np.testing.assert_array_equal(plan.head_weight, stock.head_weight)
    assert plan.layers is stock.layers
    assert plan.vocabulary is stock.vocabulary
    assert plan.graph_fingerprint() != scheduled_arity_vocabulary_plan(stock, _LAYOUTS[::-1]).graph_fingerprint()
    assert plan.packed_split_operations() == frozenset(
        f"vocabulary.{stop}.{level}.compare"
        for stop, layout in enumerate(_LAYOUTS, start=1)
        for level in ((0, 2) if layout is None else layout.split_level_indices)
    )
    with pytest.raises(SharedMPCError, match="one layout"):
        scheduled_arity_vocabulary_plan(stock, _LAYOUTS[:-1])
    with pytest.raises(SharedMPCError, match="cover"):
        scheduled_arity_vocabulary_plan(stock, (VocabularyArityLayout((4, 4), (0,)), *(_LAYOUTS[1:])))
    with pytest.raises(SharedMPCError, match="distinct ordered"):
        scheduled_arity_vocabulary_plan(stock, (VocabularyArityLayout((4, 4, 16), (0, 0)), *(_LAYOUTS[1:])))

    uniform = quote_vocabulary_graph_scale(stock, **_DENSE)
    assert uniform["binding"] == ["key_bytes"]
    assert uniform["target_demand"]["key_bytes"] == 2_152_311
    quote = quote_vocabulary_graph_scale(plan, **_DENSE)
    assert quote["binding"] == []
    ledger = quote["allocated"]
    assert ledger["exchanges_by_step"] == [44] * 16
    assert ledger["total"]["floor_elements"] == 16_381
    assert ledger["total"]["key_bytes"] == 1_991_127
    selector = [cost for name, cost in ledger["by_operation"].items() if name.startswith("vocabulary.")]
    assert sum(cost["key_bytes"] for cost in selector) == 599_904
    assert sum(cost["exchanges"] for cost in selector) == 12 * 16


@pytest.mark.asyncio
async def test_scheduled_arity_runs_full_feedback_with_exact_outputs_and_no_remaining_material():
    original, prompt = vocabulary_graph_scale_fixture(width=16, decisions=16, candidates=256, single_opening=True)
    plan = scheduled_arity_vocabulary_plan(_base(), _LAYOUTS)
    expected = tuple(_feedback_oracle(original, prompt))
    digest = hashlib.sha256(plan.graph().encode()).hexdigest()
    stage_schedule, lookups = _wide_schedule(plan, digest)
    prepared, steps = _issue_wide_steps(
        digest, (stage_schedule, lookups), packed_split_operations=plan.packed_split_operations(),
        packed_split_two_exchange=True, **_DENSE,
    )
    packets = packetize_wide_preparation(prepared, lookups=lookups)
    try:
        for role, packet in enumerate(packets):
            packet.stage(prepared.admission.session_id, role)
            packet.prepare_offline()
        prepared = replace(
            prepared, inventories=tuple(packet.take_inventory() for packet in packets),
            inventory_entries_per_party=prepared.inventory_entries_per_party + sum(map(len, lookups.stages)),
            dependent_duplex_rounds=sum(step["dependent_duplex_rounds"] for step in steps),
        )
    finally:
        for packet in packets:
            packet.cancel()

    parties = _parties(prepared, elements=16_384, max_payload_bytes=128 << 10)
    execution = _VocabularyFeedbackExecution(plan, expected)
    try:
        assert prepared.admission.graph_digest == plan.graph_fingerprint()
        assert sum(step["selector_key_bytes_per_party"] for step in steps) == 599_904
        assert prepared.admission.per_party_key_bytes + lookups.key_bytes == 1_991_127
        assert all((step["decoder_exchanges"], step["selector_exchanges"]) == (32, 12) for step in steps)
        inputs = prepared.dealer.split(prompt, "prompt", scale=plan.vocabulary.embedding_scale)
        for index in range(plan.decisions):
            before = tuple(party.peer.stats.sent_frames for party in parties)
            execution.verify(index, await execution.execute(parties, index, inputs))
            assert tuple(party.peer.stats.sent_frames - start for party, start in zip(parties, before)) == (44, 44)
            inputs = (None, None)
        assert all(party.preprocessing.remaining == 0 for party in parties)
    finally:
        execution.cancel()
        for party in parties:
            await party.close()
