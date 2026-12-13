from dataclasses import replace

import pytest

from examples.benchmarks import openfhe_q54_measurement as measurement


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize(("head", "towers"), [(0, 412), (1, 389)])
def test_generated_head_census_and_peak(phase, head, towers):
    boundaries = tuple(measurement.attention_boundaries(phase, head))
    entry = dict(boundaries[0].owners)
    assert entry == {-1: (43 if head == 0 else 20), 0: 43, 1: 43, 2: 24}
    assert dict(boundaries[-1].owners) == {k: entry[k] for k in (-1, 1, 2)} | {138: 21}
    reorder = [b.site for b in boundaries if 34 <= b.site.ssa <= 47 and b.site.action == "after_last_use"]
    assert [site.ssa for site in reorder] == [46, 47, *range(34, 46)]
    assert [site.executed_ssa for site in reorder] == list(range(34, 48))
    assert [(b.site.ssa, b.site.substep) for b in boundaries
            if 126 <= b.site.ssa <= 133 and b.site.action == "rotate"] == [
        (127, 0), (129, 0), (130, 0), (132, 0), (132, 1), (132, 2), (132, 3),
    ]
    by_site = {b.site: dict(b.owners) for b in boundaries}
    raw = by_site[measurement.Site(133, "raw")]
    dropped = by_site[measurement.Site(133, "drop")]
    last_use = by_site[measurement.Site(133, "after_last_use")]
    assert (raw[133], dropped[133], last_use[133]) == (24, 23, 23)
    assert set(raw) == set(dropped)
    assert {131, 132} <= dropped.keys() - last_use.keys()
    assert {1, 2, -1} <= last_use.keys()

    with pytest.raises(measurement.CapExceeded, match=r"ssa=15.*substep=1") as refusal:
        measurement.reconstruct(phase, head, measurement.generated_events(phase, head))
    peak = refusal.value.report
    assert peak.logical_towers == towers
    assert peak.observer_bytes == 2 * measurement.MIB + (16 << 10)
    assert peak.scratch_bytes > measurement.SCRATCH_CAP
    violations = [site for site, _, _ in peak.violations]
    chained_q42 = [
        measurement.Site(ssa, "rotate", substep)
        for ssa, count in ((15, 2), (22, 4)) for substep in range(1, count)
    ]
    assert violations[:4] == chained_q42
    switches = dict(peak.rotation_switches)
    first_down = dict(peak.first_down_sites)
    persistent = measurement.EVENT_ARENA_BYTES + sum(measurement.EVALUATOR_MINIMUM.values())
    for site in chained_q42:
        assert switches[site] - persistent == int(458.515625 * measurement.MIB)
        assert first_down[site] - persistent == int(481.515625 * measurement.MIB)
    assert first_down[measurement.Site(60, "rotate", 1)] - persistent == int(427.515625 * measurement.MIB)
    assert switches[measurement.Site(132, "rotate", 3)] < measurement.SCRATCH_CAP


def _change_allocation(events, allocation_kind, site, **changes):
    index = next(i for i, event in enumerate(events)
                 if event.action == "allocate" and event.kind == allocation_kind and event.site == site)
    events[index] = replace(events[index], **changes)


@pytest.mark.parametrize("site", (
    measurement.Site(3, "arithmetic"), measurement.Site(15, "rotate"),
    measurement.Site(22, "rotate"), measurement.Site(126, "arithmetic"),
    *(measurement.Site(i, "rotate") for i in (127, 129, 130)),
    *(measurement.Site(132, "rotate", i) for i in range(4)),
))
def test_each_sensitive_in_call_site_requires_allocator_coverage(site):
    events = list(measurement.generated_events(0, 0))
    _change_allocation(events, "digits", site, bytes=1)
    with pytest.raises(ValueError, match="whole coefficient limbs"):
        measurement.reconstruct(0, 0, events)


def test_peak_caps_include_temporaries_and_observer():
    events = list(measurement.generated_events(0, 0))
    site = measurement.Site(126, "arithmetic")
    original = next(event.bytes for event in events if event.site == site and event.kind == "alignment")
    # Force a later scratch violation, then check that first refusal stays put.
    _change_allocation(events, "alignment", site, bytes=original + measurement.SCRATCH_CAP)
    with pytest.raises(measurement.CapExceeded, match="ssa=15") as refusal:
        measurement.reconstruct(0, 0, events)
    assert site in [site for site, _, _ in refusal.value.report.violations]

    peak = next(b for b in measurement.attention_boundaries(0, 0) if sum(dict(b.owners).values()) == 412)
    events = list(measurement.generated_events(0, 0))
    original = next(event.bytes for event in events if event.site == peak.site and event.kind == "payload")
    _change_allocation(events, "payload", peak.site, bytes=original + 38 * measurement.MIB)
    # An inflated lasting payload is a census mismatch, not merely a cap miss.
    with pytest.raises(ValueError, match="physical SSA"):
        measurement.reconstruct(0, 0, events)


def test_rotation_carry_and_resident_storage_cannot_disappear():
    events = list(measurement.generated_events(0, 1))
    index = next(i for i, e in enumerate(events) if e.site == measurement.Site(132, "rotate")
                 and e.action == "promote" and e.kind == "rotation_result")
    events[index] = replace(events[index], kind="payload", owner=132)
    with pytest.raises(ValueError, match="unrecognized ciphertext owner"):
        measurement.reconstruct(0, 1, events)

    events = list(measurement.generated_events(0, 1))
    entry = measurement.Site(0, "enter")
    index = next(i for i, event in enumerate(events) if event.site == entry and event.owner == 1)
    events[index] = replace(events[index], owner=7)
    with pytest.raises(ValueError, match="unrecognized ciphertext owner"):
        measurement.reconstruct(0, 1, events)


@pytest.mark.parametrize(("change", "message"), [
    (lambda rows: rows[1:], "out-of-order"),
    (lambda rows: rows[:-1], "missing allocation checkpoint"),
    (lambda rows: [*rows, None], "trailing"),
    (lambda rows: [rows[0], replace(rows[1], tick=0), *rows[2:]], "out-of-order"),
    (lambda rows: [replace(rows[0], kind="unsupported"), *rows[1:]], "unsupported"),
    (lambda rows: [replace(rows[0], bytes=1), *rows[1:]], "observer"),
])
def test_allocation_stream_refusals(change, message):
    with pytest.raises(ValueError, match=message):
        measurement.reconstruct(0, 0, change(list(measurement.generated_events(0, 0))))


def test_independent_checkpoint_counts_disagree_after_dropped_events():
    rows = list(measurement.generated_events(0, 0))
    drop_id = next(event.allocation for event in rows
                   if event.site == measurement.Site(126, "arithmetic") and event.kind == "alignment")
    surviving = (event for event in rows if event.allocation != drop_id)
    edited = (replace(event, sequence=i, allocation=event.allocation - (event.allocation > drop_id))
              for i, event in enumerate(surviving, 1))
    with pytest.raises(ValueError, match="incomplete allocator"):
        measurement.reconstruct(0, 0, edited)


@pytest.mark.parametrize("premature", [False, True])
def test_chained_result_promotion_counts_physical_ids_once(premature):
    prior = measurement.Site(132, "rotate", 2)
    final = measurement.Site(132, "rotate", 3)
    rows = list(measurement.generated_events(0, 0))
    prior_ids = {e.allocation for e in rows if e.site == prior and e.action == "promote"}
    retirement = next(i for i, e in enumerate(rows) if e.action == "retire" and e.allocation in prior_ids)
    retire = rows.pop(retirement)
    promotions = [e for e in rows if e.site == final and e.action == "promote"]
    assert len(promotions) == 4  # two Q24 components, split tail and body
    index = rows.index(promotions[0])
    for promotion in promotions:
        rows.insert(index, replace(promotion, kind="rotation_result", owner=None))
        index += 1
        rows.remove(promotion)
        rows.insert(index, promotion)
        index += 1
    rows.insert(index - (4 if premature else 0), retire)
    stream = (replace(event, sequence=i, tick=i) for i, event in enumerate(rows, 1))
    if premature:
        with pytest.raises(ValueError, match="retired before successor"):
            measurement.reconstruct(0, 0, stream)
    else:
        with pytest.raises(measurement.CapExceeded, match="ssa=15") as modeled_blocker:
            measurement.reconstruct(0, 0, stream)
        assert dict(modeled_blocker.value.report.rotation_switches)[final] > 0


def test_evaluator_and_event_backing_are_budgeted_and_require_capacity():
    entry = measurement.Site(0, "enter")
    for kind, size, message in (
        ("uses_vector", 555, "evaluator vector backing"),
        ("values_vector", 2223, "evaluator vector backing"),
        ("event_arena", measurement.EVENT_ARENA_BYTES - 1, "event arena reservation"),
    ):
        rows = list(measurement.generated_events(0, 0))
        _change_allocation(rows, kind, entry, bytes=size)
        with pytest.raises(ValueError, match=message):
            measurement.reconstruct(0, 0, rows)


def test_rotation_needs_simultaneous_basis_switch_backing():
    site = measurement.Site(15, "rotate", 1)
    rows = list(measurement.generated_events(0, 0))
    part_p = [e.allocation for e in rows if e.site == site and e.kind == "part_p"]
    for identity in part_p:
        index = next(i for i, e in enumerate(rows) if e.action == "retire" and e.allocation == identity)
        assert rows[index - 1].kind == "basis_switch"
        rows[index - 1], rows[index] = rows[index], rows[index - 1]
    stream = (replace(e, sequence=i, tick=i) for i, e in enumerate(rows, 1))
    with pytest.raises(ValueError, match="in-call coverage"):
        measurement.reconstruct(0, 0, stream)


def test_rotation_map_tag_needs_full_uint32_backing():
    rows = list(measurement.generated_events(0, 0))
    _change_allocation(rows, "permutation", measurement.Site(15, "rotate"), bytes=1)
    with pytest.raises(ValueError, match="in-call coverage"):
        measurement.reconstruct(0, 0, rows)
