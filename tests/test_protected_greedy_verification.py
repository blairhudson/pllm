"""Protected exact-greedy coverage with in-memory synthetic target weights."""

import pytest

from pllm.runtime.correction_rendezvous import RendezvousError
from pllm.runtime.greedy_verification_reference import prepared_greedy_demand, verify_protected_greedy
from scripts.probe_protected_greedy import PreparedRoles, ngram, run_case, synthetic_target


PROMPT = [11, 102, 54, 9, 200]


@pytest.fixture(scope="module")
def target(tmp_path_factory):
    return synthetic_target(tmp_path_factory.mktemp("protected-greedy"))


def test_protected_blocks_match_serial_through_partial_and_total_rejection(target):
    engine, compiled, contract = target
    outputs, width = 8, 4
    serial = run_case(*target, PROMPT, outputs, 0)

    def propose(history, cap, wrong=None):
        offset = len(history) - len(PROMPT)
        assert history == PROMPT + serial["tokens"][:offset]
        block = serial["tokens"][offset:offset + cap]
        if wrong is not None and wrong < len(block):
            block[wrong] = (block[wrong] + 1) % compiled._bundle.cfg["vocab_size"]
        return block

    accepted = run_case(*target, PROMPT, outputs, width, propose)
    partial = run_case(*target, PROMPT, outputs, width, lambda history, cap: propose(history, cap, 1))
    rejected = run_case(*target, PROMPT, outputs, width, lambda history, cap: propose(history, cap, 0))
    for result in (accepted, partial, rejected):
        for key in ("tokens", "logits_digest", "kv_digest", "retained_position"):
            assert result[key] == serial[key]
        assert result["retained_position"] == len(PROMPT) + outputs - 1
        assert result["target_decode_rows"] == outputs - 1 + result["rejected_target_rows"]
        assert result["issued_stage_rows"] == result["consumed_stage_rows"] + result["burned_unused_stage_rows"]
        assert result["online_stage_calls"] == result["verified_stage_calls"]
        assert result["online_stage_calls"] == len(engine.seeded_stage_ids(compiled._bundle.model_id)) * (
            result["target_batches"] + 1
        )
        assert result["total_protocol_body_bytes"] == sum(result["protocol_body_bytes_by_link"].values())
    assert accepted["rejected_target_rows"] == 0
    assert 0 < partial["draft_accepted"] < partial["draft_offered"]
    assert rejected["draft_accepted"] == rejected["burned_unused_stage_rows"] == 0
    assert rejected["target_batches"] == serial["target_batches"]
    assert accepted["online_stage_calls"] < serial["online_stage_calls"]
    assert accepted["total_protocol_body_bytes"] > serial["total_protocol_body_bytes"]


def test_history_draft_on_varied_sequence_preserves_committed_state(tmp_path):
    target = synthetic_target(tmp_path, tied_embeddings=False)
    serial = run_case(*target, PROMPT, 8, 0)
    candidate = run_case(*target, PROMPT, 8, 4, ngram)
    assert len(set(serial["tokens"])) > 1
    assert 0 < candidate["draft_accepted"] < candidate["draft_offered"]
    for key in ("tokens", "logits_digest", "kv_digest", "retained_position"):
        assert candidate[key] == serial[key]


def test_last_token_is_never_decoded_or_drafted(target):
    serial = run_case(*target, PROMPT, 1, 0)
    speculative = run_case(*target, PROMPT, 1, 4, lambda *_: pytest.fail("drafted final token"))
    assert speculative["tokens"] == serial["tokens"]
    assert speculative["retained_position"] == len(PROMPT)
    assert speculative["head_rows"] == 1
    for key in ("draft_calls", "target_decode_rows", "target_batches", "burned_unused_stage_rows"):
        assert speculative[key] == 0
    assert speculative["issued_stage_rows"] == serial["issued_stage_rows"]


@pytest.mark.parametrize(("fault", "error", "message"), [
    ("corrupt", (RuntimeError, ValueError), "Freivalds verification failed"),
    ("replay", RendezvousError, "already consumed or burned"),
    ("draft", ValueError, "draft must return"),
])
def test_late_fault_discards_output_state_and_remaining_attempts(target, monkeypatch, fault, error, message):
    engine, compiled, contract = target
    outputs, width = 8, 2
    demand = prepared_greedy_demand(compiled, len(PROMPT), outputs=outputs, width=width)
    build_runtime = type(compiled).runtime
    runtimes = []

    def capture(self, remote):
        runtime = build_runtime(self, remote)
        runtimes.append(runtime)
        return runtime

    monkeypatch.setattr(type(compiled), "runtime", capture)
    with PreparedRoles(engine, compiled, demand) as roles:
        calls = 0
        before_fault = 0

        def propose(history, cap):
            nonlocal calls, before_fault
            calls += 1
            if calls == 2:
                before_fault = roles.ledger.consumed
                assert runtimes[0].position > len(PROMPT)
                roles.fault = fault
                if fault == "draft":
                    return [True]
            return [history[-1]] * cap

        with pytest.raises(error, match=message):
            verify_protected_greedy(compiled, contract, roles.remote, PROMPT, propose,
                                    backend="prepared", outputs=outputs, width=width)
        assert calls == 2 and before_fault > 0
        if fault == "draft":
            assert roles.ledger.consumed == before_fault
        else:
            assert roles.ledger.consumed > before_fault
        assert runtimes[0].position == 0 and runtimes[0]._snapshot_basis is None
        assert all(cache.key is None and cache.value is None for cache in runtimes[0].caches)
        assert roles.remote.inventory.retired
        with pytest.raises(ValueError, match="fresh verified demand lease"):
            verify_protected_greedy(compiled, contract, roles.remote, PROMPT, propose,
                                    backend="prepared", outputs=outputs, width=width)
    assert roles.ledger.stats()["sessions"] == roles.ledger.stats()["entries"] == 0
    status = roles.inventory.status()
    assert status["stage_rows_claimed"] + status["stage_rows_burned"] == sum(demand.values())


def test_gkm_refuses_before_any_backend_or_draft_work():
    with pytest.raises(ValueError, match="GKM fixed decode windows require their native final barrier"):
        verify_protected_greedy(None, None, None, PROMPT, lambda *_: pytest.fail("GKM draft ran"),
                                backend="gkm", outputs=8, width=2)
