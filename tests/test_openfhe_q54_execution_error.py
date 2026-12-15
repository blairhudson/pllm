from dataclasses import replace
from fractions import Fraction as F

import pytest

from examples.benchmarks import openfhe_q54_execution_error as bound


@pytest.fixture(scope="module")
def replay():
    return bound.generated_replay()


def test_generated_heads_bind_phase_input_and_physical_switch_uses(replay):
    assert [(h.phase.prefix, h.phase.active_rows, h.index) for h in replay.heads] == [
        (4, 4, 0), (4, 4, 1), (5, 1, 0), (5, 1, 1), (6, 1, 0), (6, 1, 1),
    ]
    assert all(len({getattr(h.phase, field) for h in replay.heads}) == 3
               for field in ("program", "source", "skip"))
    # Independent hand expansion of the 4/8/16 window. Offsets are
    # full-embedding displacements, including across packed boundaries.
    expected_value = [
        (126, 0, 0, (0, 4, 8, 12, 16, 20, 24, 28)),
        (127, 0, 625, (0, 8, 16, 24)),
        (129, 0, 625, (4, 20)),
        (130, 0, 625, (0, 16)),
        (132, 0, 625, (12,)),
        (132, 1, 625, (8,)),
        (132, 2, 625, (4,)),
        (132, 3, 625, (0,)),
    ]
    for h in replay.heads:
        assert [(s.site, s.substep, s.key_index, tuple(sorted(s.offsets))) for s in h.switches[:8]] == expected_value
        assert {(s.towers, s.degree) for s in h.switches[:8]} == {(24, 2)}
        assert (h.switches[8].site, h.switches[8].towers, h.switches[8].degree) == (138, 22, 2)
        assert [(s.rotation, s.towers, s.degree) for s in h.switches[9:]] == [(32, 21, 1)] * 7 + [(256, 21, 2)] * 7
        assert [(s.site, s.substep, s.towers, s.degree, s.key_index)
                for op in h.reciprocal for s in op.rotations] == [
            (ssa, substep, 27, 1, 625)
            for ssa, substep in ((104, 0), (106, 0), (107, 0), (109, 0), (109, 1), (109, 2), (109, 3))
        ]
    for j in (2046, 4094, bound.N // 2 - 2):
        for sign in (+1, -1):
            for delta in (4, 8, 16, 28):
                period = bound.N // 2
                rotated = sign * pow(5, (j + delta) % period, 2 * bound.N) % (2 * bound.N)
                assert rotated == sign * pow(5, j, 2 * bound.N) * pow(5, delta, 2 * bound.N) % (2 * bound.N)
                if (j + delta) % period >= 4096:
                    assert rotated != sign * pow(5, (j + delta) % 4096, 2 * bound.N) % (2 * bound.N)
    assert len(bound.cut_sites(replay)) == 15  # V reused across heads, never across phases.


def test_regenerated_source_cuts_bind_identity_level_and_owner(replay):
    sites = bound.source_cut_sites(replay)
    assert len(sites) == 15
    v_sites = tuple(cut for cut in sites if cut.ssa == 2)
    assert [(cut.phase.prefix, cut.head, cut.towers) for cut in v_sites] == [(4, None, 24), (5, None, 24), (6, None, 24)]
    assert len({cut.digest for cut in v_sites}) == 3
    assert all(left.input_cuts[0] is right.input_cuts[0]
               for left, right in zip(replay.heads[::2], replay.heads[1::2], strict=True))
    trusted = bound._regenerate_replay.__wrapped__(bound._PROVIDER.read_text())
    assert bound.source_cut_sites(trusted) == sites
    for head in replay.heads:
        v, left, right = head.input_cuts
        assert v.digest == head.cut_digests[0]
        assert [(cut.phase, cut.head, cut.ssa, cut.towers) for cut in (left, right)] == [
            (head.phase, head.index, 101, 30), (head.phase, head.index, 102, 28),
        ]
        assert left.digest != right.digest


def test_missing_wrong_phase_and_empirical_float_radii_refuse(replay):
    valid = dict.fromkeys(bound.cut_sites(replay), 0)
    phase, head, ssa, digest = next(iter(valid))
    site = (phase, head, ssa, digest)
    missing = valid.copy()
    del missing[site]
    with pytest.raises(ValueError, match="missing or mismatched"):
        bound.conditional_rows(replay, missing)
    with pytest.raises(ValueError, match="missing or mismatched"):
        bound.conditional_rows(replay, {**missing, (replace(phase, source="0" * 64), head, ssa, digest): 0})
    with pytest.raises(ValueError, match="missing or mismatched"):
        bound.conditional_rows(replay, {**missing, (replace(phase, prefix=5), head, ssa, digest): 0})
    with pytest.raises(ValueError, match="missing or mismatched"):
        bound.conditional_rows(replay, {**missing, (phase, head, ssa, "0" * 64): 0})
    for invalid in (0.0, float("nan"), "verified", False, F(-1, 1000)):
        with pytest.raises(ValueError, match="exact nonnegative"):
            bound.conditional_rows(replay, {**valid, site: invalid})
    with pytest.raises(ValueError, match="centered-wrap"):
        bound.conditional_rows(replay, {**valid, site: 2**1100})


def test_wrong_delayed_state_refuses_before_numerical_accounting(monkeypatch):
    schedule = bound.upstream._delayed_value_schedule

    def wrong(program):
        steps = schedule(program)
        return (*steps[:-1], replace(steps[-1], reduce_after=False))

    # Mutate the consumer-side schedule, leaving the shared verifier intact.
    check = bound._value_switches
    monkeypatch.setattr(bound, "_value_switches", lambda program, _: check(program, wrong(program)))
    with pytest.raises(ValueError, match="state or reduction order"):
        bound._regenerate_replay.__wrapped__(bound._PROVIDER.read_text())


def test_changed_key_ownership_source_refuses():
    source = bound._PROVIDER.read_text()
    changed = source.replace("registered.use_count() == 2", "registered.use_count() == 1")
    assert changed != source
    with pytest.raises(ValueError, match="audited Q54 source region differs: void require_loaded_attention_keys"):
        bound._check_source(changed)


@pytest.mark.parametrize("before,after,region", [
    ("order, 126, modeled", "order, 125, modeled", "remap_q54_delayed_attention"),
    ("value_cut = value_start + 7", "value_cut = value_start + 6", "remap_q54_attention_schedule"),
    ("drop = ssa == 110;", "drop = ssa == 109;", "remap_q54_attention_schedule"),
    ("case 110: return {103, true};", "case 110: return {103, false};", "Q54AttentionState"),
    ("{103, 101, 30, 28}", "{103, 101, 30, 29}", "check_q54_modeled_attention_scales"),
    ("&attention_.post_drops", "nullptr", "Q54ModeledAttention"),
    ("EvalFastKeySwitchCoreExt(digits, key, active_)", "EvalFastKeySwitchCore(digits, key, active_)", "Q54AttentionState"),
    ("split.add_c0(ba[0]", "split.add_c0(ba[1]", "Q54AttentionState"),
    ("split_q54_rotation(result, key, index)", "context->EvalRotate(result, shift)", "evaluate_packed_plan"),
    ("witness->second.matches(rotation->second, 1)", "witness->second.matches(rotation->second, 2)",
     "require_spooled_attention_rotation"),
    ("cv[0] += ba[0];", "cv[0] += ba[1];", "Q54AttentionState"),
    ("split_q54_product_relinearize(result, registered.front());", "", "evaluate_packed_plan"),
    ("order.begin() + 43", "order.begin() + 42", "q54_reordered_attention_order"),
    ("held.size() == 2", "held.size() == 1", "admit_q54_attention_schedule"),
    ("head, held, sibling_towers);", "head, held, 0);", "admit_q54_reordered_attention"),
    ("head * head_coefficients", "0 * head_coefficients", "accumulate_attention_output"),
    ("projection->SetScalingFactor(scale);", "projection->SetScalingFactor(1);", "add_attention_residual"),
    ("inputs[1].use_count() == 2", "inputs[1].use_count() == 3", "Q54DelayedValueAttention"),
    ("projection_.matches(projection, 1)", "projection_.matches(projection, 2)", "GeneratedQ54Evaluator"),
])
def test_changed_native_delayed_contract_refuses_even_after_cache(replay, monkeypatch, before, after, region):
    source = bound._PROVIDER.read_text()
    changed = source.replace(before, after)
    assert changed != source
    monkeypatch.setattr(bound.Path, "read_text", lambda path: changed)
    with pytest.raises(ValueError, match=f"audited Q54 source region differs: .*{region}"):
        bound.reciprocal_rows(replay, 0)


def test_substituted_replay_refuses_before_arithmetic(replay):
    head = replay.heads[0]
    stripped = replace(head, reciprocal=tuple(replace(op, rotations=()) for op in head.reciprocal))
    forged = replace(replay, heads=(stripped, *replay.heads[1:]))
    with pytest.raises(ValueError, match="differs from trusted"):
        bound.reciprocal_rows(forged, 1)
    forged = replace(replay, clear_rows=(F(0),) * 6)
    with pytest.raises(ValueError, match="differs from trusted"):
        bound.conditional_rows(forged, dict.fromkeys(bound.cut_sites(forged), 0))


def test_replay_fraction_leaves_and_row_results_are_detached(replay):
    caller = bound.generated_replay()
    reference = bound._trusted_replay(replay)
    caller_leaves = (
        caller.clear_rows[0], caller.heads[0].caps[0], caller.heads[0].reciprocal[0].clear,
        caller.heads[0].weight_inputs[0], caller.projections[0].weight_l2,
        caller.projections[0].encoded_l2, caller.projections[0].baby_gain, caller.projections[0].max_weight_sum,
    )
    for leaf in caller_leaves:
        leaf._denominator = 0
    assert bound.generated_replay() == reference
    with pytest.raises(ValueError, match="differs from trusted"):
        bound._trusted_replay(caller)
    reference.clear_rows[0]._numerator = 0
    radii = dict.fromkeys(bound.cut_sites(replay), 0)
    rows = bound.conditional_rows(replay, radii)
    rows[0]._numerator = 0
    assert bound._ceil_units(bound.conditional_rows(replay, radii)[0]) == 173560616


def test_replay_validation_does_not_invoke_caller_leaf_equality(replay):
    class Forged:
        def __eq__(self, other):
            pytest.fail("caller-defined equality received trusted replay data")

    forged = replace(replay, clear_rows=(Forged(), *replay.clear_rows[1:]))
    with pytest.raises(ValueError, match="differs from trusted"):
        bound._trusted_replay(forged)


@pytest.mark.parametrize("numerator,denominator", [
    (1, 0), (1, -1), (-1, 1), (2, 4), (0, 2), (True, 1), (1, 1.0),
])
def test_q24_and_q27_refuse_malformed_fraction_claims(replay, numerator, denominator):
    radius = F(1, 2)
    radius._numerator = numerator
    radius._denominator = denominator
    radii = dict.fromkeys(bound.cut_sites(replay), radius)
    with pytest.raises(ValueError, match="exact nonnegative canonical"):
        bound.conditional_rows(replay, radii)
    with pytest.raises(ValueError, match="exact nonnegative canonical"):
        bound.reciprocal_rows(replay, radius)


def test_conservative_rounding_and_same_sign_window():
    assert bound._l2_upper((F(3), F(4))) == 5
    assert bound._l2_upper((bound.UNIT, bound.UNIT)) == 2 * bound.UNIT
    assert bound._routed_l2(tuple(range(0, 32, 4))) == 2
    with pytest.raises(ValueError, match="alias"):
        bound._routed_l2((0, bound.N // 2))
    assert bound._switch_l2(24, 2) == bound._switch_l2(24, 1) / bound.D


def test_six_row_budget_and_adjacent_thresholds(replay):
    sites = bound.cut_sites(replay)
    baseline = bound.conditional_rows(replay, dict.fromkeys(sites, 0))
    assert list(map(bound._ceil_units, baseline)) == [
        173560616, 173561338, 173559665, 173558977, 280820206, 279824618,
    ]
    for active, last_passing in (((2,), 589094689), ((103,), 106904768),
                                 ((125,), 907540877), (bound.CUTS, 95011479)):
        def cost(units):
            radii = {site: units * bound.UNIT if site[2] in active else 0 for site in sites}
            return max(bound.conditional_rows(replay, radii))

        assert cost(last_passing) <= bound.upstream.UPSTREAM_L2 < cost(last_passing + 1)


def test_degree_one_reciprocal_discriminator(replay):
    last_passing = 37000842
    passing = max(bound.reciprocal_rows(replay, last_passing * bound.UNIT))
    missing = max(bound.reciprocal_rows(replay, (last_passing + 1) * bound.UNIT))
    generic = bound._routed_l2((0,)) * bound._switch_l2(27, 1)
    assert passing <= bound.upstream.UPSTREAM_L2 < missing
    assert generic > 46 * last_passing * bound.UNIT
    assert bound._ceil_units(max(bound.reciprocal_rows(replay, generic))) == 33625215289
