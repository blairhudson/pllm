from dataclasses import replace

import pytest

from examples.benchmarks import openfhe_q54_measurement_rms as rms

MIB = rms.MIB
FIXED = sum(rms.measurement.RESERVATIONS.values()) + 73 * (4 + 16)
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
        assert sites[rms.Site(0, "norm_keys")] == rms.Bytes(0, 0, 0, 296 * MIB)
        assert sites[rms.Site(72, "qkv_keys")] == rms.Bytes(90 * MIB)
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
    ingress = provider.with_name("eval_key_ingress.cpp").read_text()
    changed = ingress.replace("auto b = read_polynomials(record, shape.basis, shape.digits);",
                              "auto b = a;", 1)
    assert changed != ingress
    with pytest.raises(ValueError, match="key transition source differs"):
        rms._check_source(changed, rms._KEY_SOURCE)
