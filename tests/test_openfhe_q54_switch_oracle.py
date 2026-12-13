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
        c0_rotated = oracle._signed_permute(rotating.inputs[0], 3)
        missing_scale = tuple(
            oracle._mod(oracle.add(tower, oracle.scale(1 - oracle.P, c0_rotated)), q)
            if q in oracle.ACTIVE_Q else tower for tower, q in zip(ext[0], oracle.EXTENDED, strict=True)
        )
        polluted_p = tuple(
            oracle._mod(oracle.add(tower, c0_rotated), q)
            if q in oracle.P_BASIS else tower for tower, q in zip(ext[0], oracle.EXTENDED, strict=True)
        )
        assert missing_scale[-2:] == ext[0][-2:]
        assert polluted_p[:3] == ext[0][:3]
        assert oracle._down_towers(missing_scale) != expected[0]
        assert oracle._down_towers(polluted_p) != expected[0]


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
    monkeypatch.setattr(oracle, "_eval_permute", original)
    with pytest.raises(ValueError, match="spent"):
        switch.stage_pair()


@pytest.mark.parametrize("operation", ("product", "rotation"))
@pytest.mark.parametrize("path,fail_at", (("_coeff", len(oracle.EXTENDED) + 1), ("_down_towers", 2)))
def test_finish_failure_consumes_pair_before_work(monkeypatch, operation, path, fail_at):
    case = oracle.generated_case(645, operation)
    switch = oracle.SplitSwitch(case, case.site)
    switch.stage_pair()
    switch.retire_digits()
    original = getattr(oracle, path)
    calls = 0

    def fail_in_a(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            with pytest.raises(ValueError, match="requires staged pair and retired digits"):
                switch.finish()
        if calls == fail_at:
            raise ArithmeticError("injected A finish failure")
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(oracle, path, fail_in_a)
        with pytest.raises(ArithmeticError, match="injected A finish failure"):
            switch.finish()
    assert calls == fail_at
    with pytest.raises(ValueError, match="requires staged pair and retired digits"):
        switch.finish()
    with pytest.raises(ValueError, match="spent"):
        switch.stage_pair()
    with pytest.raises(ValueError, match="requires both extended components"):
        switch.retire_digits()


def test_literal_degree_four_refuses_natural_order_only_at_degree_four(monkeypatch):
    original = oracle._bit_reversed_odd

    def natural_at_four(size):
        return (1, 3, 5, 7) if size == 4 else original(size)

    monkeypatch.setattr(oracle, "_bit_reversed_odd", natural_at_four)
    with pytest.raises(ArithmeticError, match="identity"):
        oracle.compare_split_cases()


def test_literal_noninvolutive_case_refuses_natural_eval_order(monkeypatch):
    # Consistent natural order in forward/inverse/index operations would
    # ordinarily preserve coefficient parity, but violates the pinned words.
    monkeypatch.setattr(oracle, "_bit_reversed_odd", lambda n: tuple(range(1, 2 * n, 2)))
    with pytest.raises(ArithmeticError, match="identity"):
        oracle.compare_split_cases()


def test_literal_noninvolutive_case_refuses_inverse_map(monkeypatch):
    original = oracle._eval_permute
    monkeypatch.setattr(oracle, "_eval_permute", lambda words, index:
                        original(words, pow(index, -1, 2 * len(words))))
    with pytest.raises(ArithmeticError, match="identity"):
        oracle.compare_split_cases()


def test_noninvolutive_rotation_refuses_inverse_only_inside_staging(monkeypatch):
    original_stage = oracle.SplitSwitch.stage_pair
    original_permute = oracle._eval_permute
    staged_sizes = []

    def invert(words, index):
        staged_sizes.append(len(words))
        return original_permute(words, pow(index, -1, 2 * len(words)))

    def inverse_stage(switch):
        with monkeypatch.context() as patch:
            patch.setattr(oracle, "_eval_permute", invert)
            return original_stage(switch)

    monkeypatch.setattr(oracle.SplitSwitch, "stage_pair", inverse_stage)
    with pytest.raises(ArithmeticError, match="identity"):
        oracle.compare_split_cases()
    assert staged_sizes == [8] * (2 * len(oracle.EXTENDED))


@pytest.mark.parametrize("mutation,reason", [
    ("metadata", "site pin"), ("input", "inputs pin"), ("noncanonical input", "RNS shape/word"),
    ("digit order", "keys pin"), ("B/A", "keys pin"), ("noncanonical key", "RNS shape/word"),
])
def test_compare_pins_case_before_shared_paths(monkeypatch, mutation, reason):
    case, *rest = oracle.split_cases()
    if mutation == "metadata":
        changed = replace(case, site=replace(case.site, epoch="another"))
    elif mutation in ("input", "noncanonical input"):
        first, *others = case.inputs
        word = 0 if mutation == "input" else -1
        changed = replace(case, inputs=((word, *first[1:]), *others))
    elif mutation == "digit order":
        changed = replace(case, keys=case.keys[::-1])
    elif mutation == "B/A":
        changed = replace(case, keys=tuple(key[::-1] for key in case.keys))
    else:
        (first_b, first_a), second_key = case.keys
        first_tower = (oracle.FULL_KEY[0], *first_b[0][1:])
        changed = replace(case, keys=(((first_tower, *first_b[1:]), first_a), second_key))

    def never_enter(*args):
        pytest.fail("entered arithmetic before fixture checks")

    monkeypatch.setattr(oracle, "split_cases", lambda: iter((changed, *rest)))
    for path in ("SplitSwitch", "unsplit", "integer_reference"):
        monkeypatch.setattr(oracle, path, never_enter)
    with pytest.raises(ValueError, match=reason):
        oracle.compare_split_cases()
