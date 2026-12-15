from collections import defaultdict
from dataclasses import replace

import pytest

from examples.benchmarks import openfhe_q54_measurement_rms as rms

MIB = rms.MIB
AUDIT = 2 * 131072 * 8 + 16 * 1024
FIXED = sum(rms.measurement.RESERVATIONS.values()) + 73 * (4 + 16) + AUDIT
PRODUCTS = (
    (7, 54), (37, 52), (40, 51), (42, 51), (44, 50), (46, 50), (48, 50),
    (50, 50), (52, 49), (54, 49), (56, 49), (58, 49), (71, 47),
)


@pytest.fixture(scope="module")
def phases():
    return rms._inputs()


@pytest.fixture
def fixture(phases):
    phase = phases[0]
    return phase, list(rms._events(*phase[1:4]))


def test_all_phases_fail_strict_and_fit_disjoint_existing_reservations(phases):
    assert [phase[0] for phase in phases] == [(4, 4), (1, 5), (1, 6)]
    for phase in phases:
        result = rms._replay(*phase)
        assert result.relinearizations == PRODUCTS
        assert not result.strict_fits and result.split_fits
        assert result.strict_peak == 567 * MIB + FIXED
        assert result.peaks == rms.Bytes(1268 * MIB, 365 * MIB + FIXED, 222 * MIB, 296 * MIB)
        sites = dict(result.site_peaks)
        assert all(rms.Site(ssa, stage) in sites for ssa, _ in PRODUCTS for stage in (
            "digit_assembly", "first_basis", "first_fill", "second_basis", "second_fill", "relinearize",
        ))
        assert sites[rms.Site(0, "norm_keys")] == rms.Bytes(0, AUDIT, 0, 296 * MIB)
        assert sites[rms.Site(72, "qkv_keys")] == rms.Bytes(90 * MIB, AUDIT)
        assert result.qkv_retained_keys == (4, 32)
        assert result.qkv_retired_keys == (0, 64, 256, 512, 2048)
        assert result.qkv_imported_keys == ()
        assert sites[rms.Site(72, "drop", 1)] == rms.Bytes(92 * MIB, FIXED + 92 * MIB)


def test_square_stock_downs_and_at_cap_product_drop(phases):
    sites = dict(rms._replay(*phases[0]).site_peaks)
    assert sites[rms.Site(7, "digit_assembly")] == rms.Bytes(108 * MIB, 162 * MIB + FIXED, 222 * MIB)
    for stage, arithmetic, hybrid in (
        ("first_basis", 310, 222), ("first_fill", 365, 202),
        ("second_basis", 290, 222), ("second_fill", 345, 202),
    ):
        assert sites[rms.Site(7, stage)] == rms.Bytes(108 * MIB, arithmetic * MIB + FIXED, hybrid * MIB)
    assert sites[rms.Site(56, "first_fill")].live == 1172 * MIB
    assert sites[rms.Site(56, "drop")] == rms.Bytes(1172 * MIB, FIXED + 99 * MIB)
    assert sites[rms.Site(56, "drop", 1)] == rms.Bytes(1172 * MIB, FIXED + 98 * MIB)
    assert sites[rms.Site(56, "publish")] == rms.Bytes(1268 * MIB, FIXED)
    assert sites[rms.Site(56, "last_use")] == rms.Bytes(1170 * MIB, FIXED)
    assert sites[rms.Site(71, "align_left")].arithmetic == (4 * 47 + 2 * (54 - 47) + 1) * MIB + FIXED
    assert sites[rms.Site(39, "align_left")].arithmetic == (2 * 51 + 2 * 50 + 1) * MIB + FIXED


def test_prior_rotation_pair_survives_successor_switch(phases):
    _, records, ledger, drops, _ = phases[0]
    original = dict(rms._census(rms._events(records, ledger, drops))[2])
    # Synthetic two-step route exercises a reusable ownership path; the
    # pinned Norm wire itself contains only single-switch rotation records.
    records = (*records[:7], (5, 7, 1024), *records[8:])
    chained = dict(rms._census(rms._events(records, ledger, drops))[2])
    for stage in ("digit_assembly", "first_basis", "first_fill", "second_basis", "second_fill"):
        one = original[rms.Site(8, stage)]
        two = chained[rms.Site(8, stage, 1)]
        assert two == replace(one, arithmetic=one.arithmetic + 108 * MIB)


@pytest.mark.parametrize("kind, birth, before", [
    ("digit_complement", rms.Site(7, "digit_assembly"), rms.Site(7, "digit_assembly")),
    ("digits", rms.Site(7, "digit_assembly"), rms.Site(7, "second_basis")),
    ("mod_down", rms.Site(7, "first_fill"), rms.Site(7, "second_basis")),
    ("product_pair", rms.Site(7, "convolution"), rms.Site(7, "second_fill")),
    ("payload", rms.Site(0, "enter"), rms.Site(1, "operation")),
    ("pre_drop", rms.Site(56, "convolution"), rms.Site(56, "drop")),
    ("product_pair", rms.Site(56, "convolution"), rms.Site(56, "drop", 1)),
])
def test_refuses_early_backing_retirement_or_transfer(fixture, kind, birth, before):
    phase, events = fixture
    start = next(i for i, event in enumerate(events) if event.site == birth and event.kind == kind)
    backing = events[start].backing
    release = next(i for i, event in enumerate(events)
                   if event.action in ("retire", "publish") and event.backing == backing)
    early = next(i for i in range(start + 1, release) if events[i].site == before)
    events.insert(early, events.pop(release))
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=events)


def test_refuses_swapped_or_misidentified_tails_and_early_last_use(fixture):
    phase, events = fixture
    births = [e.backing for e in events if e.site == rms.Site(56, "convolution") and e.kind == "pre_drop"]
    assert len(births) == 2 and births[0] != births[1]
    tails = [i for i, e in enumerate(events) if e.action == "retire" and e.backing in births]
    assert [(events[i].site, events[i].backing) for i in tails] == [
        (rms.Site(56, "drop", component), backing) for component, backing in enumerate(births)
    ]
    publish = next(i for i, e in enumerate(events) if e.site == rms.Site(56, "publish"))
    last = next(i for i, e in enumerate(events) if e.site == rms.Site(56, "last_use"))
    old_body = next(e.backing for e in events if e.site == rms.Site(44, "publish"))
    assert tails[0] < tails[1] < publish < last and events[last].backing == old_body

    swapped = list(events)
    for component, index in enumerate(tails):
        swapped[index] = replace(events[index], backing=births[1 - component])
    misidentified = list(events)
    misidentified[tails[1]] = replace(events[tails[1]], backing=events[publish].backing)
    reordered = list(events)
    reordered.insert(publish, reordered.pop(last))
    for changed in (swapped, misidentified, reordered):
        with pytest.raises(ValueError, match="backing lifetime/order"):
            rms._replay(*phase, supplied=changed)


@pytest.mark.parametrize("kind", ["digit_copy", "basis_switch", "extended", "observer", "values_vector"])
def test_refuses_missing_or_relabelled_backing(fixture, kind):
    phase, events = fixture
    index = next(i for i, event in enumerate(events) if event.kind == kind)
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=events[:index] + events[index + 1:])
    events[index] = replace(events[index], kind="payload")
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=events)


def test_refuses_key_import_overlap(fixture):
    phase, events = fixture
    assert rms._replay(*phase, supplied=iter(events)).split_fits
    reordered = list(events)
    import_birth = reordered.pop(1)
    reordered.insert(5, import_birth)
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=reordered)

    key_retire = events.pop(2)
    after_eval_enter = next(i for i, event in enumerate(events) if event.action == "evaluate") + 1
    events.insert(after_eval_enter, key_retire)
    with pytest.raises(ValueError, match="overlapping key import"):
        rms._census(events)


def test_refuses_import_at_retirement_only_qkv_handoff(fixture):
    phase, events = fixture
    handoff = rms.Site(72, "qkv_keys")
    assert [event for event in events if event.site == handoff] == [rms.Event(handoff, "finish")]
    events.insert(-1, rms.Event(handoff, "import"))
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=events)
    with pytest.raises(ValueError, match="invalid RMS transition"):
        rms._census(events)


@pytest.mark.parametrize("field, cap", [("live", 1268 * MIB), ("arithmetic", 365 * MIB + FIXED), ("shared", 296 * MIB)])
def test_refuses_one_byte_short_in_either_scratch_bucket_or_live_budget(phases, field, cap):
    phase, records, ledger, drops, limits = phases[0]
    assert rms._replay(phase, records, ledger, drops, replace(limits, **{field: cap})).split_fits
    assert not rms._replay(phase, records, ledger, drops, replace(limits, **{field: cap - 1})).split_fits


@pytest.mark.parametrize("field", ["key_import_or_hybrid_scratch", "evaluator_arithmetic_scratch",
                                   "evaluator_live_coefficients", "installed_keys"])
def test_existing_quote_reservation_drift_refused(phases, field):
    limits = phases[0][-1]
    owners = {
        "key_import_or_hybrid_scratch": limits.shared, "evaluator_arithmetic_scratch": limits.arithmetic,
        "evaluator_live_coefficients": limits.live, "installed_keys": 7 * limits.shared,
    }
    quote = {
        "evaluation_owners": owners,
        "stage_coefficient_bytes": {"input_rms": limits.live},
        "key_spool": {"stage_key_counts": [[7, 2, 4, 6, 6]] * 3},
    }
    assert rms._limits(quote) == limits
    owners[field] += MIB
    with pytest.raises(ValueError, match="existing Q54 reservations"):
        rms._limits(quote)


def test_native_source_drift_refused():
    provider = rms.energy.base._PROVIDER
    source = provider.read_text()
    changed = source.replace("        keys.enter(KeyStage::Qkv);", "        keys.enter(KeyStage::Repack);", 1)
    assert changed != source
    with pytest.raises(ValueError, match="key transition source differs"):
        rms._check_source(changed, rms._SOURCE)
    changed = source.replace("case KeyStage::Qkv: return {4, 32};", "case KeyStage::Qkv: return {4, 64};")
    assert changed != source
    with pytest.raises(ValueError, match="key transition source differs"):
        rms._check_source(changed, rms._SOURCE)
    changed = source.replace("        normalized.reset();\n        for (const auto& tile : qkv) {",
                             "        for (const auto& tile : qkv) {")
    assert changed != source
    with pytest.raises(ValueError, match="key transition source differs"):
        rms._check_source(changed, rms._SOURCE)
    product = source.index("result = context->EvalMultNoRelin(left, align_right")
    before, release, rest = source[product:].partition("aligned.reset();")
    checks, relin, after = rest.partition("context->RelinearizeInPlace(result);")
    assert release and relin
    changed = source[:product] + before + checks + relin + release + after
    with pytest.raises(ValueError, match="key transition source differs"):
        rms._check_source(changed, rms._SOURCE)
    for old, new in (
        ("aligned.reset();\n                    require(!delayed_rms || clone.expired()",
         "require(!delayed_rms || clone.expired()"),
        ("projection.project(std::move(gamma), dense)", "projection.project(gamma, dense)"),
        ("inputs = {};", "/* retain inputs */"),
        ("context_->EvalAddInPlace(outputs[tile], plain);", "outputs[tile] = context_->EvalAdd(outputs[tile], plain);"),
    ):
        changed = source.replace(old, new)
        assert changed != source
        with pytest.raises(ValueError, match="key transition source differs"):
            rms._check_source(changed, rms._SOURCE)
    ingress = provider.with_name("eval_key_ingress.cpp").read_text()
    changed = ingress.replace("auto b = read_polynomials(record, shape.basis, shape.digits);",
                              "auto b = a;", 1)
    assert changed != ingress
    with pytest.raises(ValueError, match="key transition source differs"):
        rms._check_source(changed, rms._KEY_SOURCE)


@pytest.fixture(scope="module")
def bridges():
    return rms._inputs(bridge=True)


def test_raw_bridge_all_phases_keep_dense_quote_and_scratch_buckets(bridges):
    assert [phase[0] for phase, _ in bridges] == [(4, 4), (1, 5), (1, 6)]
    for phase, bridge in bridges:
        result = rms._replay(*phase, bridge=bridge)
        assert result.relinearizations == PRODUCTS
        assert not result.strict_fits and result.split_fits
        assert result.strict_peak == 567 * MIB + FIXED
        assert bridge.dense_cap == 1123 * MIB
        # Eight inputs, first tile, sum, term and diagonal encoding.
        assert result.peaks == rms.Bytes(1268 * MIB, 365 * MIB + FIXED, 222 * MIB, 296 * MIB,
                                        (8 * 90 + 88 + 90 + 90 + 45) * MIB)
        assert (result.qkv_retained_keys, result.qkv_imported_keys) == ((4, 32), ())
        sites = dict(result.site_peaks)
        qkv = [usage for site, usage in sites.items() if site.stage.startswith("qkv_")]
        assert max(usage.live for usage in qkv) == 898 * MIB
        assert max(usage.hybrid for usage in qkv) == 198 * MIB
        assert max(usage.arithmetic for usage in qkv) == 248 * MIB + 528 * 1024 + AUDIT
        assert all(not usage.key_import for usage in qkv)
        assert sites[rms.Site(72, "qkv_keys", state=(46, 2))].live == 92 * MIB
        for step in range(1, 8):
            assert sites[rms.Site(72, "qkv_baby_publish", step, (46, 2))].live == (
                (step - 1) * 90 + 2 * 92
            ) * MIB
        assert sites[rms.Site(72, "qkv_dense_enter", state=(45, 1))].live == 720 * MIB
        for tile in range(2):
            assert sites[rms.Site(72, "qkv_bias", tile, (44, 1))].dense_coefficients == 220 * MIB
            assert sites[rms.Site(72, "qkv_return", tile, (44, 1))] == rms.Bytes(
                176 * MIB, AUDIT, dense_coefficients=176 * MIB,
            )
    phase, bridge = bridges[0]
    assert not rms._replay(*phase, bridge=replace(bridge, dense_cap=1033 * MIB - 1)).split_fits


def test_raw_bridge_rotation_drop_and_owner_cadence(bridges):
    phase, bridge = bridges[0]
    events = rms._events(*phase[1:4], bridge=bridge)
    sites = list(dict.fromkeys(event.site for event in events))
    assert [site for site in sites if site.stage == "qkv_baby_input"] == [
        rms.Site(72, "qkv_baby_input", step, (46, 2), 4) for step in range(1, 8)
    ]
    assert [site for site in sites if site.stage == "qkv_giant_input"] == [
        rms.Site(72, "qkv_giant_input", tile * 128 + step, (45, 2), 32)
        for tile in range(2) for step in reversed(range(127))
    ]
    for stage, count, state, prime in (
        ("qkv_baby_drop", 16, (46, 2), bridge.gamma_prime),
        ("qkv_tile_drop", 4, (45, 2), bridge.dense_prime),
    ):
        assert [site for site in sites if site.stage == stage] == [
            rms.Site(72, stage, step, state, prime=prime) for step in range(count)
        ]
    assert not any(site == rms.Site(72, "drop") for site in sites)

    backings = defaultdict(set)
    for event in events:
        backings[event.action, event.site.stage, event.site.step].add(event.backing)
        backings[event.action, event.site.stage, None].add(event.backing)

    def backs(action, stage, step=None):
        return backings[action, stage, step]

    raw = backs("publish", "raw_publish")
    baby_sets = [raw] + [backs("publish", "qkv_baby_publish", step) for step in range(1, 8)]
    dropped = backs("retire", "qkv_baby_drop")
    held = backs("retire", "qkv_dense_last_use")
    assert [len(owner) for owner in baby_sets] == [3] + [4] * 7
    assert len(set.union(*baby_sets)) == 31
    assert held == set.union(*baby_sets) - dropped
    assert [len(owner & held) for owner in baby_sets] == [1] + [2] * 7
    assert all(len(owner & dropped) == 2 for owner in baby_sets)
    assert [backs("use", "qkv_baby_input", step) for step in range(1, 8)] == baby_sets[:-1]
    for tile, active in enumerate(bridge.tables):
        for diagonal, used in enumerate(active):
            owner = baby_sets[diagonal % 8] - dropped if used else set()
            operands = backs("use", "qkv_term", tile * 1024 + diagonal)
            assert operands & held == owner
    observer, = backs("allocate", "qkv_enter") & backs("use", "qkv_baby_drop_centered_check")
    for stage, count in (("qkv_baby_drop", 8), ("qkv_tile_drop", 2)):
        for step in range(count):
            checked = backs("use", stage + "_centered_check", step)
            assert observer in checked and len(checked) == 2
            assert checked - {observer} <= backs("retire", stage, 2 * step + 1)


@pytest.mark.parametrize("stage, action, change", [
    ("qkv_baby_input", "use", {"rotation": -4}),
    ("qkv_baby_drop", "retire", {"prime": 1}),
    ("qkv_giant_input", "use", {"state": (45, 1)}),
    ("qkv_tile_drop", "retire", {"step": 3}),
])
def test_raw_bridge_rejects_misbound_site(bridges, stage, action, change):
    phase, bridge = bridges[0]
    events = list(rms._events(*phase[1:4], bridge=bridge))
    i = next(i for i, e in enumerate(events) if e.action == action and e.site.stage == stage)
    events[i] = replace(events[i], site=replace(events[i].site, **change))
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=events, bridge=bridge)


def test_raw_bridge_rejects_drop_before_rotation_and_bad_input_retirement(bridges):
    phase, bridge = bridges[0]
    events = list(rms._events(*phase[1:4], bridge=bridge))
    first_input = next(i for i, e in enumerate(events) if e.site.stage == "qkv_baby_input")
    first_drop = next(i for i, e in enumerate(events) if e.site.stage == "qkv_baby_drop_centered_check")
    second_input = next(i for i, e in enumerate(events) if e.site.stage == "qkv_baby_input" and e.site.step == 2)
    assert first_input < first_drop < second_input
    early = events[:first_input] + events[first_drop:second_input] + events[first_input:first_drop] + events[second_input:]
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=early, bridge=bridge)

    source_body = next(e.backing for e in events if e.action == "publish" and e.site.stage == "raw_publish")
    reset = next(i for i, e in enumerate(events) if e.action == "retire" and e.backing == source_body)
    early_reset = list(events)
    first_term = next(i for i, e in enumerate(events) if e.site.stage == "qkv_term")
    early_reset.insert(first_term, early_reset.pop(reset))
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=early_reset, bridge=bridge)
    kept = [e for e in events if not (e.action == "retire" and e.backing == source_body)]
    with pytest.raises(ValueError, match="backing lifetime/order"):
        rms._replay(*phase, supplied=kept, bridge=bridge)
    with pytest.raises(ValueError, match="wrong QKV output ownership"):
        rms._census(kept)


def test_raw_bridge_binds_accumulator_bias_and_return_order(bridges):
    phase, bridge = bridges[0]
    events = list(rms._events(*phase[1:4], bridge=bridge))
    for stage in ("qkv_accumulate", "qkv_bias", "qkv_return"):
        first, second, *_ = [i for i, e in enumerate(events) if e.action == "use" and e.site.stage == stage]
        assert events[first].backing != events[second].backing
        swapped = list(events)
        swapped[first] = replace(events[first], backing=events[second].backing)
        swapped[second] = replace(events[second], backing=events[first].backing)
        with pytest.raises(ValueError, match="backing lifetime/order"):
            rms._replay(*phase, supplied=swapped, bridge=bridge)

    for tile in range(2):
        bias = [e.backing for e in events if e.site.stage == "qkv_bias" and e.site.step == tile and e.action == "use"]
        returned = [e.backing for e in events if e.site.stage == "qkv_return" and e.site.step == tile
                    and e.action == "use"]
        assert len(returned) == 2 and returned == bias[:-1]  # In-place bias retains both component bodies.


def test_raw_bridge_rejects_float_backing_ids(bridges):
    phase, bridge = bridges[0]
    events = list(rms._events(*phase[1:4], bridge=bridge))
    i = next(i for i, e in enumerate(events) if e.action == "use" and e.site.stage == "qkv_return")
    events[i] = replace(events[i], backing=float(events[i].backing))
    with pytest.raises(ValueError, match="invalid RMS backing ID"):
        rms._replay(*phase, supplied=events, bridge=bridge)
    with pytest.raises(ValueError, match="invalid RMS backing ID"):
        rms._census(events)


class _StateTuple(tuple):
    pass


@pytest.mark.parametrize("site_change, event_change", [
    ({"ssa": 72.0}, {}),
    ({"step": True}, {}),
    ({"state": (46.0, 2.0)}, {}),
    ({"state": (46, 2.0)}, {}),
    ({"state": _StateTuple((46, 2))}, {}),
    ({"rotation": 4.0}, {}),
    ({"prime": False}, {}),
    ({}, {"size": False}),
])
def test_raw_bridge_rejects_equal_but_inexact_event_fields(bridges, site_change, event_change):
    phase, bridge = bridges[0]
    events = list(rms._events(*phase[1:4], bridge=bridge))
    index = next(i for i, event in enumerate(events) if event.site.stage == "qkv_baby_input")
    original = events[index]
    events[index] = replace(original, site=replace(original.site, **site_change), **event_change)
    assert events[index] == original  # Equality alone coerces these values.
    for validate in (lambda: rms._replay(*phase, supplied=events, bridge=bridge), lambda: rms._census(events)):
        with pytest.raises(ValueError, match="invalid RMS event size or site field type"):
            validate()


@pytest.mark.parametrize("tile, diagonal, bit", [(0, 17, False), (1, 1023, False), (1, 41, 1)])
def test_raw_bridge_rejects_substituted_diagonal_coverage(bridges, tile, diagonal, bit):
    phase, bridge = bridges[0]
    tables = [list(row) for row in bridge.tables]
    tables[tile][diagonal] = bit
    substituted = replace(bridge, tables=tuple(tuple(row) for row in tables))
    with pytest.raises(ValueError, match="generated diagonal coverage"):
        rms._replay(*phase, bridge=substituted)
