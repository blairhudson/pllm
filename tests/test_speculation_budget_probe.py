from unittest.mock import Mock

import pytest

from scripts import probe_speculation_budget as probe


@pytest.fixture(scope="module")
def targets(tmp_path_factory):
    directory = tmp_path_factory.mktemp("speculation-budget")
    return (
        probe.generated_target(directory / "remote", tied_embeddings=False),
        probe.generated_target(directory / "selective", tied_embeddings=False, placement=probe.PLACEMENT),
    )


@pytest.mark.parametrize("shortfall", ["body_bytes", "rows"])
def test_rejects_each_insufficient_budget_before_material_or_draft(targets, monkeypatch, shortfall):
    _, selective = targets
    prompt = list(probe.PROMPT) * 8
    priced = probe.quote(selective, len(prompt), 8, 2)
    limits = {"body_bytes": priced.body_bytes, "rows": priced.rows}
    limits[shortfall] -= 1
    start_roles = Mock(side_effect=AssertionError("material allocated before admission"))
    draft = Mock(side_effect=AssertionError("draft called before admission"))
    monkeypatch.setattr(probe, "MeteredRoles", start_roles)

    with pytest.raises(probe.BudgetExceeded):
        probe.run_case(selective, prompt, 8, 2, draft, budget=probe.Budget(**limits))

    start_roles.assert_not_called()
    draft.assert_not_called()


@pytest.mark.parametrize("outputs", [1, 2])
def test_tail_does_not_call_draft_or_extend_last_token(targets, outputs):
    remote, selective = targets
    prompt = list(probe.PROMPT)
    draft = Mock(side_effect=AssertionError("tail called the drafter"))
    serial = probe.run_case(remote, prompt, outputs, 0)
    tail = probe.run_case(
        selective, prompt, outputs, 16, draft, budget=probe.budget_for(remote, len(prompt), outputs),
    )
    draft.assert_not_called()
    assert all(serial[key] == tail[key] for key in probe.PARITY_FIELDS)
    assert tail["retained_position"] == len(prompt) + outputs - 1
    assert tail["target_decode_rows"] == outputs - 1
    assert tail["visible_block_rows"] == [len(prompt)] + [1] * (outputs - 1)
    assert tail["burned_unused_stage_rows"] == 0


def test_legal_speculation_uses_placement_slack_and_accounts_for_all_misses(targets):
    remote, selective = targets
    prompt = (list(probe.PROMPT) * 10)[:48]

    def advance(history, cap):
        return [(history[-1] + index + 1) % 258 for index in range(cap)]

    case = probe.compare(remote, selective, prompt, 8, advance)
    full = case["records"]["full_remote_serial"]
    same = case["records"]["same_placement_serial"]
    spec = case["records"]["budgeted_speculation"]
    assert case["executed_width"] == 4
    assert case["exact_greedy_parity"]
    assert not any(p["fits_same_placement_serial"] for p in case["feasible_region"][1:])
    assert not case["feasible_region"][5]["fits_full_remote_serial"]
    assert spec["visible_block_rows"] == [48, 5, 5, 5, 4, 3, 2, 1]
    assert spec["rejected_target_rows"] == spec["draft_offered"] == 18
    assert spec["target_batches"] == same["target_batches"]
    assert spec["consumed_stage_rows"] == spec["issued_stage_rows"] <= full["issued_stage_rows"]
    assert same["cold_all_link_body_bytes"] < spec["cold_all_link_body_bytes"] < full["cold_all_link_body_bytes"]
    for link, size in spec["protocol_body_bytes_by_link"].items():
        assert 0 < size <= spec["quote"]["bytes_by_link"][link]
    assert spec["cold_all_link_body_bytes"] == sum(spec["protocol_body_bytes_by_link"].values())


def test_late_verified_reply_failure_burns_inventory_and_discards_prior_state(targets):
    remote, selective = targets
    prompt = [*probe.PROMPT, 16, 39, 171, 220, 41, 31, 132]
    fault = probe.run_late_fault(selective, prompt, 8, 1, probe.budget_for(remote, len(prompt), 8))
    assert fault["position_at_fault"] > len(prompt)
    assert fault["online_stage_calls"] == fault["verified_stage_calls"] + 1
    assert fault["kv_cleared"] and fault["lease_replay_refused"] and not fault["output_published"]
    assert fault["burned_unused_stage_rows"] > 0
    assert fault["issued_stage_rows"] == fault["consumed_stage_rows"] + fault["burned_unused_stage_rows"]
