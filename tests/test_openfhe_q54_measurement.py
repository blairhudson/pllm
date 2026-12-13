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

    peak = measurement.reconstruct(phase, head, measurement.generated_events(phase, head))
    assert peak.logical_towers == towers
    # Scratch is gone at the operation checkpoint. Its peak requires replay
    # of internal allocations, including simultaneous alignment and HYBRID.
    assert peak.scratch_bytes == (102 + 72 + 44 + 88 + 48) * measurement.MIB + measurement.OBSERVER_BYTES
    assert peak.observer_bytes == 2 * measurement.MIB + (16 << 10)
    assert max(2 * towers * measurement.MIB, peak.scratch_bytes) < peak.simultaneous_bytes
    assert peak.simultaneous_bytes < 2 * towers * measurement.MIB + peak.scratch_bytes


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
    _change_allocation(events, "digits", site, kind="other")
    with pytest.raises(ValueError, match="in-call coverage"):
        measurement.reconstruct(0, 0, events)


def test_peak_caps_include_temporaries_and_observer():
    events = list(measurement.generated_events(0, 0))
    site = measurement.Site(126, "arithmetic")
    original = next(event.bytes for event in events if event.site == site and event.kind == "alignment")
    # This would fit without the reserved observer and fails only in-call.
    _change_allocation(events, "alignment", site, bytes=original + 61 * measurement.MIB)
    with pytest.raises(ValueError, match="overlap exceeds cap"):
        measurement.reconstruct(0, 0, events)

    peak = next(b for b in measurement.attention_boundaries(0, 0) if sum(dict(b.owners).values()) == 412)
    events = list(measurement.generated_events(0, 0))
    original = next(event.bytes for event in events if event.site == peak.site and event.kind == "payload")
    _change_allocation(events, "payload", peak.site, bytes=original + 38 * measurement.MIB)
    with pytest.raises(ValueError, match="overlap exceeds cap"):
        measurement.reconstruct(0, 0, events)


def test_rotation_carry_and_resident_storage_cannot_disappear():
    events = list(measurement.generated_events(0, 1))
    _change_allocation(events, "rotation_result", measurement.Site(132, "rotate"), bytes=measurement.MIB)
    with pytest.raises(ValueError, match="storage survived its scope"):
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


def test_hybrid_result_backing_can_move_into_ssa_without_free_or_double_count():
    rows = list(measurement.generated_events(0, 0))
    site = measurement.Site(127, "rotate")
    index = next(i for i, event in enumerate(rows) if event.site == site and event.kind == "payload")
    birth = rows[index]
    rows[index] = replace(birth, kind="mod_down", owner=None)
    rows.insert(index + 1, measurement.Event(0, birth.tick, site, "promote", birth.allocation,
                                             kind="payload", owner=birth.owner))
    peak = measurement.reconstruct(0, 0, (replace(event, sequence=i) for i, event in enumerate(rows, 1)))
    assert peak == measurement.reconstruct(0, 0, measurement.generated_events(0, 0))


def test_chained_rotation_cannot_retire_predecessor_before_successor():
    rows = list(measurement.generated_events(0, 0))
    first = measurement.Site(132, "rotate", 0)
    second = measurement.Site(132, "rotate", 1)
    preceding = next(event.allocation for event in rows if event.site == first and event.kind == "rotation_result")
    successor = next(i for i, event in enumerate(rows) if event.site == second and event.kind == "rotation_result")
    retirement = next(i for i, event in enumerate(rows) if event.action == "retire" and event.allocation == preceding)
    rows.insert(successor, rows.pop(retirement))
    with pytest.raises(ValueError, match="retired before successor"):
        measurement.reconstruct(0, 0, (replace(event, sequence=i, tick=i) for i, event in enumerate(rows, 1)))
