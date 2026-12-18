"""Audit supported reference paths without treating profile parity as a bridge."""

from dataclasses import replace

import pytest

from examples.benchmarks import mixed_protocol_region as probe


@pytest.fixture(scope="module")
def logrow():
    return probe.logrow_fixture()


def test_only_bound_complete_programs_survive_region_search(logrow):
    stages = probe.candidate_stages(logrow)
    names = {stage.program for stage in stages}
    result = probe.search(stages, names, {})
    assert set(result["legal"]) == names - {"puma"}
    assert result["rejected"] == 385
    assert result["winner"] is None


def test_local_logrow_minimum_is_not_a_legal_program(logrow):
    stages = [stage for stage in probe.candidate_stages(logrow) if stage.program in logrow]
    greedy = [min((stage for stage in stages if stage.name == name),
                  key=lambda stage: stage.offline_material_bytes) for name in probe.STAGES]
    assert [s.program for s in greedy] == ["logrow-garbled", "logrow-mixed", "logrow-garbled"]
    for left, right in zip(greedy, greedy[1:]):
        reasons = probe.splice_errors(left, right)
        assert "representation" in reasons and "party count or trust" in reasons
        assert "no executable producer-bound, consuming correlation bridge" in reasons
    raw = {name: sum(report["resources"]["raw_key_payload_bytes_per_party"])
           for name, report in logrow.items()}
    assert sum(s.offline_material_bytes for s in greedy) < min(raw.values())
    assert probe.search(stages, set(logrow), raw)["winner"] == "logrow-mixed"
    memory = {name: report["resources"]["protocol_allocation_estimate_bytes"]
              for name, report in logrow.items()}
    caps = probe.search(stages, set(logrow), raw, memory=memory, max_memory=20 << 20)
    assert caps["winner"] == "logrow-garbled"
    assert caps["memory_rejected"] == ["logrow-mixed"]
    assert probe.search(stages, {"logrow-mixed"}, raw)["winner"] == "logrow-mixed"


def test_exact_same_representation_and_numeric_still_require_producer_binding(logrow):
    stages = probe.candidate_stages(logrow)
    ars = next(s for s in stages if s.program == "fuse-ars" and s.name == "multiply")
    split = next(s for s in stages if s.program == "fuse-tr-extend" and s.name == "rescale")
    assert probe.splice_errors(ars, split) == [
        "no executable producer-bound, consuming correlation bridge",
    ]
    assert "one-use correlation required" in probe.splice_errors(ars, replace(split, one_use=False))


def test_contract_rejects_replicated_and_masked_wires_at_fss_cut(logrow):
    stages = probe.candidate_stages(logrow)
    puma = next(s for s in stages if s.program == "puma")
    sigma = next(s for s in stages if s.program == "sigma" and s.name == "multiply")
    fss = next(s for s in stages if s.program == "fuse-ars" and s.name == "rescale")
    for incoming in (puma, sigma):
        errors = probe.splice_errors(incoming, fss)
        assert "representation" in errors
        assert "numeric profile (ring, scale, signed rounding and operation order)" in errors
    assert "party count or trust" in probe.splice_errors(puma, fss)


def test_unknown_memory_is_not_zero(logrow):
    stages = probe.candidate_stages(logrow)
    outcome = probe.search(stages, {"sigma"}, {"sigma": 1}, memory={}, max_memory=2**30)
    assert outcome["winner"] is None
    assert outcome["memory_rejected"] == ["sigma"]


def test_native_compiler_refuses_unbridged_representation():
    assert probe.compiler_rejection()["code"] == "E_REPRESENTATION"


def test_native_q7_control_executes_and_rejects_cross_region_and_replay():
    q7 = probe.garbled_q7()
    crt, binary = q7["methods"].values()
    assert crt["output_q7"] == binary["output_q7"] == -24
    assert crt["offline_evaluator_payload_bytes"] < binary["offline_evaluator_payload_bytes"]
    assert crt["online_label_payload_bytes"] == binary["online_label_payload_bytes"] > 0
    assert "commitment does not match region" in q7["foreign_region_rejection"]
    assert "already bound" in q7["foreign_region_material_retired"]
    assert "already consumed" in crt["evaluation_replay_rejection"]


def test_signed_q12_fixture_checks_both_negative_product_floors():
    assert probe.floor_q12_oracle() == (-1101, -2995)
