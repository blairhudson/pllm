from dataclasses import replace
from itertools import product

import pytest

from examples.benchmarks import openfhe_q54_switch_oracle as oracle


def split(case, expected):
    switch = oracle.SplitSwitch(case, expected)
    switch.stage_pair()
    switch.retire_digits()
    return switch.finish()


def test_existing_one_digit_and_generated_two_digit_oracles(capsys):
    oracle.main()
    output = capsys.readouterr().out
    assert "toy exact identities and bounds: 30 nearest mismatches: 30 pre-permutation lift mismatches: 30" in output
    assert "toy split/unsplit/integer parity: 12 cases; 768 extended and final words per path" in output
    for case in oracle.split_cases():
        extended, final = oracle.integer_reference(case)
        assert all(any(tower) for pair in (extended, final) for component in pair for tower in component)
        assert oracle.unsplit(case) == (extended, final)
        assert split(case, case.site) == (extended, final)


@pytest.mark.parametrize("prime,index", tuple(product(oracle.EXTENDED, (3, 5, 7))))
def test_bit_reversed_eval_permutation_matches_signed_negacyclic_basis(prime, index):
    for exponent in range(4):
        poly = tuple(int(i == exponent) for i in range(4))
        words = oracle._eval(poly, prime)
        assert oracle._coeff(words, prime) == poly
        assert oracle._eval_permute(words, index) == oracle._eval(oracle._signed_permute(poly, index), prime)
    assert oracle._eval_permute((1, 2, 3, 4), index) != (1, 2, 3, 4)


def test_wrong_down_order_and_product_accumulation_are_detected():
    for seed in (643, 644, 645):
        rotating = oracle.generated_case(seed, "rotation", 3)
        product_case = oracle.generated_case(seed, "product")
        ext, expected = oracle.integer_reference(rotating)
        unrotated = tuple(tuple(oracle._mod(oracle._signed_permute(tower, 3), q)
                                for tower, q in zip(component, oracle.EXTENDED, strict=True))
                          for component in ext)  # 3 is self-inverse modulo 8
        early = tuple(tuple(oracle._mod(oracle._signed_permute(tower, 3), q)
                            for tower, q in zip(oracle._down_towers(component), oracle.ACTIVE_Q, strict=True))
                      for component in unrotated)
        assert early != expected
        raw_product, expected_product = oracle.integer_reference(product_case)
        assert tuple(map(oracle._down_towers, raw_product)) != expected_product
        c0, c1, c2 = product_case.inputs
        wrong_source = replace(product_case, inputs=(c0, c1, c1))
        assert c2 != c1 and split(wrong_source, product_case.site)[0] != raw_product
        # Adding raw c0 before down instead of P*c0 only in B's Q limbs
        # changes both the P residues and the unsigned down result.
        bad_b = tuple(oracle._mod(oracle.add(tower, oracle._signed_permute(rotating.inputs[0], 3)), q)
                      if q in oracle.P_BASIS else tower
                      for tower, q in zip(ext[0], oracle.EXTENDED, strict=True))
        assert oracle._down_towers(bad_b) != expected[0]


@pytest.mark.parametrize("field,wrong", [
    ("operation", "product"), ("index", 7), ("epoch", "stale"), ("context", "different"),
    ("key_tag", "wrong-owner"), ("level", 0), ("degree", 1), ("scale_bits", b"\0" * 8),
    ("slots", 1), ("encoding", "wrong"), ("basis", (41, 17, 97, 73, 89)),
    ("digits", ((97,), (17, 41))), ("key_basis", (17, 41, 97, 73, 89, 113)),
    ("components", ("A", "B")), ("key_columns", (0, 1, 2, 3, 4)), ("phase", 4), ("head", 2),
])
def test_mutated_site_refuses_before_staging(field, wrong):
    case = oracle.generated_case(643, "rotation", 5)
    mutant = replace(case, site=replace(case.site, **{field: wrong}))
    with pytest.raises(ValueError, match="basis, metadata, index or epoch"):
        oracle.SplitSwitch(mutant, case.site)


def test_wrong_actual_key_components_or_offsets_fail_integer_comparison():
    case = oracle.generated_case(644, "rotation")
    expected = oracle.integer_reference(case)
    swapped = replace(case, keys=tuple((a, b) for b, a in case.keys))
    assert split(swapped, case.site) != expected
    # Values drawn from the wrong full-key columns and made canonical
    # hide any simple residue-range check, but not the exact comparison.
    wrong_offset = replace(case, keys=tuple(tuple(
        (*component[:4], oracle._mod(component[3], 73), oracle._mod(component[4], 89))
        for component in key) for key in case.keys))
    actual = split(wrong_offset, case.site)
    assert actual[0][0][:3] == expected[0][0][:3]
    assert actual[0][0][3:] != expected[0][0][3:]
    assert actual[1] != expected[1]


def test_retirement_requires_complete_owned_pair_and_is_single_use():
    case = oracle.generated_case(645, "product")
    with pytest.raises(ValueError, match="full key RNS shape"):
        oracle.SplitSwitch(replace(case, keys=(case.keys[0], case.keys[1][:1])), case.site)
    switch = oracle.SplitSwitch(case, case.site)
    with pytest.raises(ValueError, match="requires both extended components"):
        switch.retire_digits()
    with pytest.raises(ValueError, match="requires staged pair and retired digits"):
        switch.finish()
    switch.stage_pair()
    with pytest.raises(ValueError, match="requires staged pair and retired digits"):
        switch.finish()
    with pytest.raises(ValueError, match="already staged"):
        switch.stage_pair()
    switch.retire_digits()
    with pytest.raises(ValueError, match="live digits"):
        switch.retire_digits()
    assert switch.finish() == oracle.integer_reference(case)
    with pytest.raises(ValueError, match="spent"):
        switch.stage_pair()
    with pytest.raises(ValueError, match="requires staged pair and retired digits"):
        switch.finish()


def test_failure_after_only_b_does_not_allow_digit_retirement(monkeypatch):
    case = oracle.generated_case(645, "rotation")
    original = oracle._eval_permute
    count = 0

    def fail_in_a(words, index):
        nonlocal count
        count += 1
        if count == len(oracle.EXTENDED) + 1:
            raise ArithmeticError("injected A failure")
        return original(words, index)

    monkeypatch.setattr(oracle, "_eval_permute", fail_in_a)
    switch = oracle.SplitSwitch(case, case.site)
    with pytest.raises(ArithmeticError, match="injected A failure"):
        switch.stage_pair()
    assert count == len(oracle.EXTENDED) + 1
    with pytest.raises(ValueError, match="requires both extended components"):
        switch.retire_digits()
    with pytest.raises(ValueError, match="requires staged pair and retired digits"):
        switch.finish()
