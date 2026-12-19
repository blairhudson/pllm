from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from pllm.metrics.shared_vocabulary_domains_probe import run_vocabulary_domain_quote
from pllm.metrics.shared_vocabulary_probe import vocabulary_fixture
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_domains import (
    compile_vocabulary_domains,
    quote_vocabulary_domains,
    supported_difference_bits,
)


def test_public_domains_bound_every_cross_subtree_pair_and_preserve_first_ties():
    head = np.array([
        [0, 0], [0, 0], [-1, 3], [1, 3], [-2, 2], [2, 2], [0, 3], [0, -3],
    ], dtype=np.int8)
    domains = compile_vocabulary_domains(head, hidden_bound=4)
    assert domains.levels == ((1, 8, 16, 24), (16, 28), (28,))
    domains.verify(head.copy(), hidden_bound=4)

    for hidden in product(range(-4, 5), repeat=2):
        scores = np.asarray(hidden) @ head.T
        winners = tuple(range(len(head)))
        for level, bounds in enumerate(domains.levels):
            half = 1 << level
            next_winners = []
            for group, bound in enumerate(bounds):
                start = 2 * half * group
                assert all(
                    abs(int(scores[a] - scores[b])) <= bound
                    for a in range(start, start + half)
                    for b in range(start + half, start + 2 * half)
                )
                left, right = winners[2 * group:2 * group + 2]
                sign = int(scores[left] - scores[right]) // (1 << supported_difference_bits(bound))
                assert sign in (-1, 0)
                next_winners.append(right if sign < 0 else left)
            winners = tuple(next_winners)
        assert winners == (int(scores.argmax()),)


def test_verification_rejects_changed_head_contract_and_incomplete_or_forged_bounds():
    head = np.arange(8, dtype=np.int8).reshape(-1, 1)
    domains = compile_vocabulary_domains(head, hidden_bound=1)
    # Adding a common row offset leaves all differences identical, but changes
    # the public head commitment. Swapping IDs also changes the commitment.
    for changed in (head + 1, head[::-1], head[:4]):
        with pytest.raises(SharedMPCError, match="certificate"):
            domains.verify(changed, hidden_bound=1)
    with pytest.raises(SharedMPCError, match="certificate"):
        domains.verify(head, hidden_bound=2)
    for levels in (domains.levels[:-1], ((True, 1, 1, 1), *domains.levels[1:]), ((0,),)):
        with pytest.raises(SharedMPCError, match="certificate"):
            replace(domains, levels=levels).verify(head, hidden_bound=1)


def test_certificate_checks_integer_head_and_signed_ranges_before_any_floor():
    with pytest.raises(SharedMPCError, match="integer head"):
        compile_vocabulary_domains(np.zeros((4, 1)), hidden_bound=1)
    with pytest.raises(SharedMPCError, match="power-of-two"):
        compile_vocabulary_domains(np.zeros((6, 1), dtype=np.int8), hidden_bound=1)
    with pytest.raises(SharedMPCError, match="int8-valued"):
        compile_vocabulary_domains(np.full((4, 1), 255, dtype=np.uint8), hidden_bound=1)
    extremes = np.array([[-128], [127], [0], [0]], dtype=np.int8)
    assert compile_vocabulary_domains(extremes, hidden_bound=3).levels[0] == (765, 1)
    with pytest.raises(SharedMPCError, match="signed floor gap"):
        compile_vocabulary_domains(extremes, hidden_bound=1 << 55)
    with pytest.raises(SharedMPCError, match="signed logit range"):
        compile_vocabulary_domains(extremes, hidden_bound=1 << 56)


@pytest.mark.parametrize(("bound", "bits"), [(1, 1), (255, 8), (256, 9), (1023, 10), (1024, 16), (65535, 16)])
def test_supported_floor_uses_strict_positive_endpoint_and_skips_missing_widths(bound, bits):
    assert supported_difference_bits(bound) == bits
    assert bound // (1 << bits) == 0
    assert -bound // (1 << bits) == -1


@pytest.mark.parametrize("bound", [False, -1, 0, 65536, 1 << 62])
def test_no_supported_floor_refuses_invalid_or_oversized_domains(bound):
    with pytest.raises(SharedMPCError, match="no supported"):
        supported_difference_bits(bound)


def test_quote_refuses_remapped_and_legacy_rosters():
    plan, _ = vocabulary_fixture(8, decisions=1, single_opening=True)
    remapped = replace(plan.vocabulary, original_ids=tuple(range(8)), original_count=8)
    for selector in (remapped, replace(plan.vocabulary, single_opening=False)):
        with pytest.raises(SharedMPCError, match="complete unmapped single-opening plan"):
            quote_vocabulary_domains(replace(plan, vocabulary=selector))


def test_supported_short_primitives_can_quote_savings_without_claiming_execution():
    plan, _ = vocabulary_fixture(8, decisions=1, single_opening=True)
    quote = quote_vocabulary_domains(replace(plan, head_weight=np.zeros_like(plan.head_weight)))
    assert quote.current.key_bytes_per_party_per_decision == 7 * 412
    assert quote.supported_grouped.key_bytes_per_party_per_decision == 7 * 48 + 3
    assert quote.supported_grouped == quote.theoretical_grouped == quote.theoretical_level
    assert quote.current.comparison_slots_per_decision == quote.supported_grouped.comparison_slots_per_decision == 3


def test_full_wide_fixture_has_no_supported_selector_narrowing():
    quote = run_vocabulary_domain_quote()
    assert (quote["candidates"], quote["width"], quote["depth"], quote["decisions"]) == (256, 16, 2, 16)
    assert quote["hidden_bound"] == 168
    assert [level["signed_bound"] for level in quote["per_level"]] == [
        12432, 12600, 13608, 11592, 13776, 12936, 13776, 15288,
    ]
    arms = quote["arms"]
    assert arms["current"] == arms["supported_grouped"]
    for arm, keys, slots in (
        ("current", 105060, 8), ("theoretical_level", 92693, 8), ("theoretical_grouped", 90657, 11),
    ):
        assert arms[arm]["key_bytes_per_party_per_decision"] == keys
        assert arms[arm]["key_bytes_per_party_per_response"] == keys * 16
        assert arms[arm]["comparison_slots_per_decision"] == slots
