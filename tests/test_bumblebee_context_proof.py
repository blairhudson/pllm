"""Checkpoint-free boundary oracle for an existing generated-only profile."""

from dataclasses import replace
from fractions import Fraction

import pytest

from examples.benchmarks import qwen_bumblebee_context_proof as proof
from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_resident_qk as resident
from pllm.runtime import shared_mpc


@pytest.fixture(autouse=True)
def no_material(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("descriptor proof attempted material issuance or a pinned source read")

    monkeypatch.setattr(shared_mpc, "ReferenceDealer", forbidden)
    monkeypatch.setattr(resident.key, "_read_bounded_checkpoint", forbidden)


@pytest.fixture
def owner():
    return resident.prepare_generated(
        *generated.fixture(), session=b"s" * 32, request=b"r" * 32, context=True,
    ).composition


def test_generated_owner_and_exact_quote():
    evidence = proof.generated_proof()
    assert evidence["profile"] == "pllm.generated.exact-decode-context.q20.v1"
    assert evidence["score_bounds_match_owner"] and evidence["value_bounds_match_owner"]
    assert evidence["logit_range_pass"] and evidence["weighted_range_pass"]
    assert evidence["logit_absolute_bound"] == Fraction(62_294_101_428_965, 140_737_488_355_328)
    assert evidence["weighted_code_bound"] == 10_909_216_931_840
    quote = evidence["generated_estimate"]
    assert quote["launch_available_bytes"] == generated.CONTEXT_LAUNCH_BYTES
    assert quote["reserve_bytes"] == generated.CONTEXT_RESERVE_BYTES
    assert quote["source_backing_bytes"] == 0
    assert evidence["conditional_pinned_estimate_bytes"] == 4_633_310_248


@pytest.mark.parametrize("delta", [0, 1])
def test_inclusive_logit_limit(owner, delta):
    context = owner.context_plan()
    bound = 4 * context.score_scale + delta
    scores = ((bound, *context.score_bounds[0][1:]), *context.score_bounds[1:])
    result = proof.range_oracle(scores, context.score_scale, context.value_bounds)
    assert result["logit_range_pass"] == (delta == 0)
    assert result["weighted_range_pass"]
    if delta:
        with pytest.raises(ValueError, match="public logit bound"):
            replace(context, score_bounds=scores)
    else:
        assert result["logit_absolute_bound"] == Fraction(1, 2)
        assert replace(context, score_bounds=scores).operation("context") != context.operation("context")


@pytest.mark.parametrize("delta", [-1, 0])
def test_strict_weighted_limit(owner, delta):
    context = owner.context_plan()
    channel_sum = 2**41 + delta
    width = len(context.value_bounds[0])
    # Sum the same channel over all five keys; unrelated lane bounds do not add.
    quotient, remainder = divmod(channel_sum, 5)
    values = tuple((quotient + int(row < remainder), quotient, *(0,) * (width - 2))
                   for row in range(5))
    result = proof.range_oracle(context.score_bounds, context.score_scale, values)
    assert result["logit_range_pass"]
    assert result["weighted_code_bound"] == 2**62 + delta * 2**21
    assert result["weighted_range_pass"] == (delta < 0)
    if delta == 0:
        with pytest.raises(ValueError, match="weighted resident V"):
            replace(context, value_bounds=values)
    else:
        assert replace(context, value_bounds=values).operation("context") != context.operation("context")


def test_score_only_owner_cannot_grant_context(owner):
    with pytest.raises(ValueError, match="generated-only admission"):
        replace(owner, generated_context=False).context_plan()
