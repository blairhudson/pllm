from dataclasses import replace
from itertools import groupby
from struct import unpack_from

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

    with pytest.raises(measurement.CapExceeded, match="ssa=3") as refusal:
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
    assert violations[1:5] == chained_q42
    switches = dict(peak.rotation_switches)
    first_down = dict(peak.first_down_sites)
    persistent = measurement.EVENT_ARENA_BYTES + sum(measurement.EVALUATOR_MINIMUM.values())
    for site in chained_q42:
        assert switches[site] - persistent == int(458.515625 * measurement.MIB)
        assert first_down[site] - persistent == int(481.515625 * measurement.MIB)
    assert first_down[measurement.Site(60, "rotate", 1)] - persistent == int(427.515625 * measurement.MIB)
    assert switches[measurement.Site(132, "rotate", 3)] < measurement.SCRATCH_CAP


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize(("head", "prefix_towers", "global_towers"), [(0, 281, 412), (1, 258, 389)])
def test_delayed_score_states_and_branch_ownership(phase, head, prefix_towers, global_towers):
    boundaries = tuple(measurement.attention_boundaries(phase, head, delayed_score=True))
    eager = tuple(measurement.attention_boundaries(phase, head))
    site = measurement.Site
    by_site = {b.site: b for b in boundaries}
    product = by_site[site(3, "arithmetic")].score_state
    assert (len(product.basis), product.level, product.degree, product.components, product.format) == (
        43, 11, 2, 2, "evaluation")
    assert product.scale.hex() == "0x1.0001801f68b5ep+84"
    assert product.basis[-1] == 4398094483457
    assert site(3, "drop") not in by_site
    rotations = [b for b in boundaries if b.site.ssa <= 23 and b.site.action == "rotate"]
    assert len(rotations) == 15
    for b in boundaries:
        if b.score_state is not None and b.site.action != "drop":
            assert b.score_state == replace(product, ssa=b.site.ssa)
            assert "alignment" not in dict(b.footprint)
    for target, producer, consumer in ((16, 18, 25), (23, 23, 24)):
        before = by_site[site(producer, "after_last_use")]
        drop = by_site[site(target, "drop")]
        assert boundaries[boundaries.index(before) + 1] == drop
        assert dict(before.owners)[target] == 43
        assert dict(drop.owners) == dict(before.owners) | {target: 42}
        assert drop.score_state == replace(product, ssa=target, basis=product.basis[:-1], level=12,
                                           degree=1, scale=float.fromhex("0x1.0000c91ed8b0dp+42"))
        assert drop.divided_scale == product.scale / product.basis[-1]
        assert dict(by_site[site(consumer, "arithmetic")].owners)[target] == 42
        assert target not in dict(by_site[site(consumer, "after_last_use")].owners)
    assert tuple(b for b in boundaries if b.site.ssa >= 24) == tuple(b for b in eager if b.site.ssa >= 24)
    assert all(b.site.ssa != measurement.W_FORK for b in boundaries)
    assert max(sum(dict(b.owners).values()) for b in boundaries if b.site.ssa <= 25) == prefix_towers
    assert max(sum(dict(b.owners).values()) for b in boundaries) == global_towers


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize("head", range(2))
@pytest.mark.parametrize(("split", "q28"), [(False, False), (True, False), (True, True)])
def test_delayed_score_replay_caps_and_retained_limb_ids(phase, head, split, q28):
    mode = dict(split=split, q28=q28, delayed_score=True, strict_drop=True)
    rows = list(measurement.generated_events(phase, head, **mode))
    if split:
        peak = measurement.reconstruct(phase, head, rows, **mode)
        assert peak.scratch_bytes == 402672348 < measurement.SCRATCH_CAP
        carry_sites = {s: scratch for s, _, _, scratch in peak.site_peaks
                       if s.ssa in (15, 22) and s.action == "rotate" and s.substep}
        assert len(carry_sites) == 4 and set(carry_sites.values()) == {383273692}
        second_down = dict(peak.second_down_sites)
        for s in carry_sites:
            assert second_down[s] == 362302172
            previous = replace(s, substep=s.substep - 1)
            assert any(e.site == previous and e.action == "rotation_return"
                       and sum(map(len, e.pair)) * measurement.LIMB_BYTES == 86 * measurement.MIB for e in rows)
    else:
        with pytest.raises(measurement.CapExceeded, match="ssa=3") as refusal:
            measurement.reconstruct(phase, head, rows, **mode)
        peak = refusal.value.report
        assert peak.scratch_bytes == 515394268 > measurement.SCRATCH_CAP
    assert peak.logical_towers == peak.physical_towers == (412 if head == 0 else 389) < measurement.TOWER_CAP
    assert any(e.site.ssa == 3 and e.action == "product_return" and tuple(map(len, e.pair)) == (43, 43)
               for e in rows)
    for ssa in (16, 23):
        drop = measurement.Site(ssa, "drop")
        returned = next(e.pair for e in rows if e.site.ssa == ssa and e.action == "operation_return")
        assert tuple(map(len, returned)) == (43, 43)
        assert tuple(e.allocation for e in rows if e.site == drop and e.action == "retire"
                     and e.allocation in {*returned[0], *returned[1]}) == tuple(p[-1] for p in returned)
        assert all(e.owner is None for e in rows if e.site == drop)


@pytest.mark.parametrize("defect", ["graph", "order", "rotation"])
def test_delayed_score_rejects_changed_prefix(monkeypatch, defect):
    u = measurement.upstream
    records = u._audit_packed_wire(measurement._attention_program(0), "test")
    nodes = {ssa: unpack_from("<HHH", row) for ssa, row in enumerate(records, 3)}
    order = u._DELAYED_VALUE_ORDER
    if defect == "graph":
        nodes[18] = (0, 15, 17)
    elif defect == "order":
        order = (*order[:15], 19, 18, *order[17:])
    else:
        monkeypatch.setitem(u.ROTATION_CHAINS, 1024, (1024,))
    with pytest.raises(ValueError, match="delayed score"):
        measurement._score_schedule(nodes, order)


@pytest.mark.parametrize("ssa", [16, 23])
@pytest.mark.parametrize("defect", ["early limb", "foreign limb", "reuse", "eager trace"])
def test_delayed_score_drop_rejects_invalid_backing(ssa, defect):
    mode = dict(split=True, strict_drop=True, delayed_score=True)
    rows = list(measurement.generated_events(0, 0, **(mode | {"delayed_score": defect != "eager trace"})))
    if defect != "eager trace":
        drop = measurement.Site(ssa, "drop")
        start = next(i for i, e in enumerate(rows) if e.site == drop)
        tail = start + 84
        if defect == "early limb":
            rows.insert(start, rows.pop(tail))
        elif defect == "foreign limb":
            other = 18 if ssa == 16 else 16
            retained = next(e.pair[0][0] for e in rows if e.site.ssa == other and e.action == "operation_return")
            rows[tail] = replace(rows[tail], allocation=retained)
        else:
            rows[start + 2] = replace(rows[start + 2], allocation=rows[start].allocation)
        rows = _renumber_events(rows)
    with pytest.raises(ValueError) as refusal:
        measurement.reconstruct(0, 0, rows, **mode)
    assert not isinstance(refusal.value, measurement.CapExceeded)
    assert "drop" in str(refusal.value) or "duplicate allocation" in str(refusal.value) or defect == "eager trace"


def test_delayed_score_requires_strict_last_limb_replay():
    with pytest.raises(ValueError, match="requires strict last-limb"):
        list(measurement.generated_events(0, 0, delayed_score=True))
    with pytest.raises(ValueError, match="requires strict last-limb"):
        measurement.reconstruct(0, 0, (), delayed_score=True)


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
    with pytest.raises(measurement.CapExceeded, match="ssa=3") as refusal:
        measurement.reconstruct(0, 0, events)
    assert site in [site for site, _, _ in refusal.value.report.violations]

    peak = next(b for b in measurement.attention_boundaries(0, 0) if sum(dict(b.owners).values()) == 412)
    events = list(measurement.generated_events(0, 0))
    original = next(event.bytes for event in events if event.site == peak.site and event.kind == "operation_pair")
    _change_allocation(events, "operation_pair", peak.site, bytes=original + 38 * measurement.MIB)
    # An inflated lasting payload is a census mismatch, not merely a cap miss.
    with pytest.raises(ValueError, match="plaintext backing retired before complete result"):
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
    site = measurement.Site(15, "rotate")
    index = next(i for i, event in enumerate(rows) if event.site == site and event.action == "checkpoint")
    checkpoint = rows[index]
    # Replay a lossless baseline with an independent census that counted one
    # extra allocator pair, as if optional scratch had been omitted in transit.
    rows[index] = replace(checkpoint, counts=tuple(n + 1 for n in checkpoint.counts))
    with pytest.raises(ValueError, match="incomplete allocator"):
        measurement.reconstruct(0, 0, rows)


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
        with pytest.raises(measurement.CapExceeded, match="ssa=3") as modeled_blocker:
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
    with pytest.raises(ValueError, match="missing ordered component mod-down"):
        measurement.reconstruct(0, 0, stream)


def test_rotation_map_tag_needs_full_uint32_backing():
    rows = list(measurement.generated_events(0, 0))
    _change_allocation(rows, "permutation", measurement.Site(15, "rotate"), bytes=1)
    with pytest.raises(ValueError, match="transform requires a live permutation map"):
        measurement.reconstruct(0, 0, rows)


def _candidate_rows(phase=0, head=0):
    return list(measurement.generated_events(phase, head, return_census=True))


def _return_census(rows, phase=0, head=0):
    events = (replace(e, sequence=i, tick=i) for i, e in enumerate(rows, 1))
    return measurement.reconstruct(phase, head, events, return_census=True)


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize("head", range(2))
@pytest.mark.parametrize("return_census", [False, True])
def test_both_modes_refuse_mutable_products_until_keyed_return(phase, head, return_census):
    with pytest.raises(measurement.CapExceeded, match="ssa=3") as refusal:
        events = measurement.generated_events(phase, head, return_census=return_census)
        measurement.reconstruct(phase, head, events, return_census=return_census)
    modeled = refusal.value.report
    persistent = measurement.EVENT_ARENA_BYTES + sum(measurement.EVALUATOR_MINIMUM.values())
    for ssa, q in ((3, 43), (42, 38)):
        site = measurement.Site(ssa, "arithmetic")
        floor = (3 * q + 4 * (q + 20) + 2 * q) * measurement.MIB + measurement.OBSERVER_BYTES
        assert floor > measurement.SCRATCH_CAP
        assert dict(modeled.first_down_sites)[site] == floor + measurement.LIMB_BYTES + persistent
        assert site in {s for s, _, _ in modeled.violations}


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize("head", range(2))
def test_diagnostic_return_census_prices_each_rotation(phase, head):
    with pytest.raises(measurement.CapExceeded, match="ssa=3") as refusal:
        _return_census(_candidate_rows(phase, head), phase, head)
    modeled = refusal.value.report
    assert modeled.logical_towers == modeled.physical_towers == (412 if head == 0 else 389)
    site_rows = {site: (logical, physical, scratch) for site, logical, physical, scratch in modeled.site_peaks}
    assert len(site_rows) == len(tuple(measurement.attention_boundaries(phase, head)))
    for ssa, q, steps in ((15, 42, 2), (22, 42, 4), (60, 36, 4)):
        for i in range(steps):
            site = measurement.Site(ssa, "rotate", i)
            logical, physical, scratch = site_rows[site]
            # Interior returns are outside packed SSA. On the final return
            # logical includes the successor but physical still has both.
            extra = q * (2 if 0 < i < steps - 1 else 1)
            assert physical == 2 * (logical + extra) * measurement.LIMB_BYTES
            assert scratch == dict(modeled.first_down_sites)[site]
            if q == 42:
                persistent = measurement.EVENT_ARENA_BYTES + sum(measurement.EVALUATOR_MINIMUM.values())
                assert scratch - persistent == int(397.515625 * measurement.MIB)
    assert [s.executed_ssa for s in site_rows if 34 <= s.ssa <= 47 and s.action == "arithmetic"] == list(range(34, 48))


@pytest.mark.parametrize("return_census", [False, True])
@pytest.mark.parametrize(("action", "message"), [
    ("product_return", "early ciphertext return"),
    ("product_retained", "wrong allocation event schema"),
])
def test_stable_product_ids_cannot_transfer_before_relinearization(return_census, action, message):
    rows = list(measurement.generated_events(0, 0, return_census=return_census))
    for index, event in enumerate(rows):
        if event.action == "product_return":
            break
    start = next(i for i, e in enumerate(rows) if e.site == event.site and e.kind == "digit_copy")
    rows.pop(index)
    rows.insert(start, replace(event, action=action))
    events = (replace(e, sequence=i, tick=i) for i, e in enumerate(rows, 1))
    with pytest.raises(ValueError, match=message):
        measurement.reconstruct(0, 0, events, return_census=return_census)


@pytest.mark.parametrize("defect", ["early_return", "missing_overlap", "duplicate", "out_of_order"])
def test_return_requires_actual_complete_pair_and_predecessor_overlap(defect):
    rows = _candidate_rows()
    previous = measurement.Site(15, "rotate", 0)
    final = measurement.Site(15, "rotate", 1)
    returns = {e.site: i for i, e in enumerate(rows) if e.action == "rotation_return"}
    index = returns[final]
    pair = rows[index].pair
    if defect == "early_return":
        rows.insert(index - 1, rows.pop(index))
        message = "early ciphertext return"
    elif defect == "missing_overlap":
        old = rows[returns[previous]].pair[0][0]
        retire = next(i for i, e in enumerate(rows) if e.action == "retire" and e.allocation == old)
        rows.insert(index, rows.pop(retire))
        message = "retired before successor"
    elif defect == "duplicate":
        rows[index] = replace(rows[index], pair=(pair[0], pair[0]))
        message = "unique immutable"
    else:
        rows[index] = replace(rows[index], pair=(tuple(reversed(pair[0])), pair[1]))
        message = "unique immutable"
    with pytest.raises(ValueError, match=message):
        _return_census(rows)


def test_candidate_checks_scratch_limit_without_borrowing_spare_physical_towers():
    rows = _candidate_rows()
    site = measurement.Site(22, "rotate", 1)
    with pytest.raises(measurement.CapExceeded) as measured:
        _return_census(rows)
    difference = measurement.SCRATCH_CAP - dict(measured.value.report.first_down_sites)[site]
    entry = measurement.Site(0, "enter")
    uses = measurement.EVALUATOR_MINIMUM["uses_vector"]
    _change_allocation(rows, "uses_vector", entry, bytes=uses + difference)
    with pytest.raises(measurement.CapExceeded) as inclusive:
        _return_census(rows)
    assert site not in {s for s, _, _ in inclusive.value.report.violations}
    _change_allocation(rows, "uses_vector", entry, bytes=uses + difference + 4)
    with pytest.raises(measurement.CapExceeded) as refusal:
        _return_census(rows)
    assert site in {s for s, _, _ in refusal.value.report.violations}
    assert refusal.value.report.physical_towers < measurement.TOWER_CAP


def test_physical_cap_applies_even_when_site_packed_and_scratch_fit(monkeypatch):
    rows = _candidate_rows()
    site = measurement.Site(22, "rotate", 1)
    monkeypatch.setattr(measurement, "TOWER_CAP", 278)
    with pytest.raises(measurement.CapExceeded) as inclusive:
        _return_census(rows)
    assert site not in {s for s, _, _ in inclusive.value.report.violations}
    monkeypatch.setattr(measurement, "TOWER_CAP", 277)
    with pytest.raises(measurement.CapExceeded) as exclusive:
        _return_census(rows)
    assert site in {s for s, _, _ in exclusive.value.report.violations}


REPLAY_MODES = [{}, {"return_census": True}, {"split": True}, {"split": True, "q28": True}]


def _renumber_events(rows):
    renumber = {e.allocation: i for i, e in enumerate((e for e in rows if e.action == "allocate"), 1)}
    return (
        replace(e, sequence=i, tick=i, allocation=renumber.get(e.allocation, e.allocation),
                pair=None if e.pair is None else tuple(tuple(renumber[j] for j in part) for part in e.pair))
        for i, e in enumerate(rows, 1)
    )


JOINT_ATTENTION = dict(split=True, q28=True, strict_drop=True, delayed_score=True, joint=True)


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize("head", range(2))
def test_joint_attention_charges_session_audit_at_every_site(phase, head):
    from examples.benchmarks import openfhe_q54_measurement_rms as rms

    rows = list(measurement.generated_events(phase, head, **JOINT_ATTENTION))
    peak = measurement.reconstruct(phase, head, rows, **JOINT_ATTENTION)
    historical = JOINT_ATTENTION | {"joint": False}
    prior = measurement.reconstruct(phase, head, measurement.generated_events(phase, head, **historical),
                                    **historical)
    audit = next(e for e in rows if e.kind == "rms_audit")
    assert audit.site == measurement.Site(0, "enter")
    assert audit.bytes == rms.RMS_AUDIT_BYTES == 2_113_536
    assert [e for e in rows if e.allocation == audit.allocation] == [audit]
    assert peak.observer_bytes == prior.observer_bytes == measurement.OBSERVER_BYTES
    assert peak.scratch_bytes == 404_785_884 < measurement.SCRATCH_CAP
    assert peak.scratch_site == measurement.Site(3, "arithmetic")
    assert peak.logical_towers == peak.physical_towers == (412, 389)[head]
    assert peak.simultaneous_bytes == (1_150_323_420, 1_102_088_924)[head]
    assert peak.site_peaks == tuple((s, t, p, b + audit.bytes) for s, t, p, b in prior.site_peaks)
    for name in ("ext_returns", "first_down_sites", "second_down_sites", "rotation_switches"):
        assert getattr(peak, name) == tuple((s, b + audit.bytes) for s, b in getattr(prior, name))
    for ssa in (16, 23, 110, measurement.W_FORK, 133):
        drop = measurement.Site(ssa, "drop")
        assert any(e.site == drop and e.kind == "drop" for e in rows)


@pytest.mark.parametrize("flag", ["split", "q28", "strict_drop", "delayed_score", "return_census"])
def test_joint_attention_refuses_incomplete_schedule(flag):
    mode = JOINT_ATTENTION | {flag: flag == "return_census"}
    with pytest.raises(ValueError):
        list(measurement.generated_events(0, 0, **mode))
    with pytest.raises(ValueError):
        measurement.reconstruct(0, 0, (), **mode)


def test_joint_attention_requires_exact_phase_program(monkeypatch):
    other_phase = measurement._attention_program(1)
    monkeypatch.setattr(measurement, "_attention_program", lambda phase: other_phase)
    with pytest.raises(ValueError, match="joint attention phase program"):
        list(measurement.generated_events(0, 0, **JOINT_ATTENTION))
    with pytest.raises(ValueError, match="joint attention phase program"):
        measurement.reconstruct(0, 0, (), **JOINT_ATTENTION)


@pytest.mark.parametrize("site", [
    measurement.Site(15, "rotate", 1),
    measurement.Site(measurement.W_FORK, "fork"),
    measurement.Site(133, "raw"),
    measurement.Site(138, "return"),
])
def test_joint_attention_refuses_retiring_session_audit_inside_head(site):
    rows = list(measurement.generated_events(0, 0, **JOINT_ATTENTION))
    audit = next(e for e in rows if e.kind == "rms_audit")
    index = next(i for i, e in enumerate(rows) if e.site == site and e.action == "checkpoint")
    checkpoint = rows[index]
    rows[index] = replace(checkpoint, counts=(checkpoint.counts[0], checkpoint.counts[1] + 1))
    rows.insert(index, measurement.Event(0, 0, site, "retire", audit.allocation))
    with pytest.raises(ValueError, match="exact and retained through head return"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **JOINT_ATTENTION)


def test_joint_attention_refuses_missing_or_undersized_session_audit():
    historical = JOINT_ATTENTION | {"joint": False}
    with pytest.raises(ValueError, match="missing retained session RMS audit"):
        measurement.reconstruct(0, 0, measurement.generated_events(0, 0, **historical), **JOINT_ATTENTION)
    rows = list(measurement.generated_events(0, 0, **JOINT_ATTENTION))
    _change_allocation(rows, "rms_audit", measurement.Site(0, "enter"), bytes=measurement.RMS_AUDIT_BYTES - 1)
    with pytest.raises(ValueError, match="exact and retained through head return"):
        measurement.reconstruct(0, 0, rows, **JOINT_ATTENTION)


def test_joint_attention_scratch_cap_includes_session_audit():
    rows = list(measurement.generated_events(0, 0, **JOINT_ATTENTION))
    entry = measurement.Site(0, "enter")
    minimum = measurement.EVALUATOR_MINIMUM["uses_vector"]
    budgeted = minimum + measurement.SCRATCH_CAP - 404_785_884
    _change_allocation(rows, "uses_vector", entry, bytes=budgeted)
    assert measurement.reconstruct(0, 0, rows, **JOINT_ATTENTION).scratch_bytes == measurement.SCRATCH_CAP
    _change_allocation(rows, "uses_vector", entry, bytes=budgeted + 1)
    with pytest.raises(measurement.CapExceeded, match="ssa=3") as failure:
        measurement.reconstruct(0, 0, rows, **JOINT_ATTENTION)
    assert failure.value.report.scratch_bytes == measurement.SCRATCH_CAP + 1
    assert failure.value.report.physical_towers == 412 < measurement.TOWER_CAP


@pytest.mark.parametrize("mode", REPLAY_MODES)
@pytest.mark.parametrize(("defect", "message"), [
    ("missing", "ordered digit precompute overlap"),
    ("undersized", "ordered digit precompute overlap"),
    ("oversized", "ordered digit precompute overlap"),
    ("allocated before partition", "ordered digit precompute overlap"),
    ("retired before assembly", "ordered digit precompute overlap"),
    ("partition retired first", "ordered digit precompute overlap"),
    ("retained into extension", "ordered B/A extension requires complete precomputed digits"),
    ("duplicate", "ordered digit precompute overlap"),
    ("recycled identity", "malformed or duplicate allocation"),
])
def test_q43_final_digit_requires_exact_partition_complement_overlap(mode, defect, message):
    site = measurement.Site(3, "arithmetic")
    rows = list(measurement.generated_events(0, 0, **mode))
    first_complement, complement = [e for e in rows if e.site == site and e.kind == "digit_complement"]
    copy, digit = (next(e for e in reversed(rows) if e.site == site and e.kind == kind)
                   for kind in ("digit_copy", "digits"))
    free_copy, free_complement = (next(e for e in rows if e.action == "retire" and e.allocation == alloc.allocation)
                                  for alloc in (copy, complement))
    if defect == "missing":
        # Make the independent checkpoint agree with the mutation.
        rows.remove(complement)
        rows.remove(free_complement)
        index = next(i for i, e in enumerate(rows) if e.site == site and e.action == "checkpoint")
        rows[index] = replace(rows[index], counts=tuple(n - 1 for n in rows[index].counts))
    elif defect in ("undersized", "oversized"):
        delta = (-1 if defect == "undersized" else 1) * measurement.LIMB_BYTES
        rows[rows.index(complement)] = replace(complement, bytes=complement.bytes + delta)
    elif defect == "allocated before partition":
        rows.remove(complement)
        rows.insert(rows.index(copy), complement)
    elif defect == "retired before assembly":
        rows.remove(free_complement)
        rows.insert(rows.index(digit), free_complement)
    elif defect == "partition retired first":
        rows.remove(free_copy)
        rows.insert(rows.index(free_complement), free_copy)
    elif defect == "retained into extension":
        extended = next(e for e in rows if e.site == site and e.kind == "extended")
        rows.remove(extended)
        rows.insert(rows.index(free_complement), extended)
    elif defect == "duplicate":
        rows.insert(rows.index(digit), replace(complement, allocation=len(rows) + 1))
    else:
        rows[rows.index(complement)] = replace(complement, allocation=first_complement.allocation)
    if defect == "recycled identity":
        events = (replace(e, sequence=i, tick=i) for i, e in enumerate(rows, 1))
    else:
        events = _renumber_events(rows)
    with pytest.raises(ValueError, match=message):
        measurement.reconstruct(0, 0, events, **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_q43_final_digit_assembly_peak_charges_all_live_backing(mode):
    site = measurement.Site(3, "arithmetic")
    rows = list(measurement.generated_events(0, 0, **mode))
    digit = next(e for e in reversed(rows) if e.site == site and e.kind == "digits")
    index = rows.index(digit)
    extra = 200 * measurement.MIB
    identity = len(rows) + 1
    rows.insert(index, replace(digit, kind="other", bytes=extra, allocation=identity))
    rows.insert(index + 2, measurement.Event(0, 0, site, "retire", identity))
    index = next(i for i, e in enumerate(rows) if e.site == site and e.action == "checkpoint")
    rows[index] = replace(rows[index], counts=tuple(n + 1 for n in rows[index].counts))
    with pytest.raises(measurement.CapExceeded) as refusal:
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)
    peak = refusal.value.report
    fixed = sum(measurement.RESERVATIONS.values()) + sum(measurement.EVALUATOR_MINIMUM.values())
    assert peak.scratch_site == site
    assert peak.scratch_bytes == (63 + 16 + 47 + 63 + 129) * measurement.MIB + fixed + extra


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_product_pair_cannot_appear_only_at_final_return(mode):
    site = measurement.Site(3, "arithmetic")
    rows = list(measurement.generated_events(0, 0, **mode))
    late = [e for e in rows if e.site == site and e.kind == "product_pair"]
    rows = [e for e in rows if e not in late]
    index = next(i for i, e in enumerate(rows) if e.site == site and e.action == "product_return")
    rows[index:index] = late
    with pytest.raises(ValueError, match="before first digits"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize("head", range(2))
@pytest.mark.parametrize("q28", [False, True])
def test_strict_split_audits_all_physical_switches_and_budgets(phase, head, q28):
    boundaries = tuple(measurement.attention_boundaries(phase, head, q28=q28))
    result = measurement.reconstruct(
        phase, head, measurement.generated_events(phase, head, split=True, q28=q28), split=True, q28=q28,
    )
    entry = measurement.Site(3, "arithmetic")
    fixed = sum(measurement.RESERVATIONS.values()) + sum(measurement.EVALUATOR_MINIMUM.values())
    assert result.scratch_site == entry
    assert result.scratch_bytes == 381 * measurement.MIB + fixed
    assert not result.violations
    assert result.logical_towers == result.physical_towers == (412, 389)[head]
    extension = dict(result.ext_returns)
    down = dict(result.first_down_sites)
    second_down = dict(result.second_down_sites)
    physical_sites = [b for b in boundaries if "digits" in dict(b.footprint)]
    assert [b.site for b in physical_sites] == list(extension) == list(down) == list(second_down)
    assert sum(b.site.action == "rotate" for b in physical_sites) == 43
    assert sum(b.site.action == "arithmetic" for b in physical_sites) == 30
    carry = 0
    for b in physical_sites:
        q = dict(b.footprint)["basis_switch"] // measurement.LIMB_BYTES
        e = q + 20
        d = (q + 26) // 27
        rotation = b.site.action == "rotate"
        base = carry + (0 if rotation else 3 * q * measurement.LIMB_BYTES)
        assert extension[b.site] == fixed + base + (d + 2) * e * measurement.LIMB_BYTES
        expected = ((3 if rotation else 2) * e + 2 * q + 1) * measurement.LIMB_BYTES
        assert down[b.site] == fixed + base + expected + (measurement.RING * 4 if rotation else 0)
        assert second_down[b.site] == down[b.site] - (e - q) * measurement.LIMB_BYTES
        carry = b.rotation_carry
    if q28:
        census = {b.site: dict(b.owners) for b in boundaries}
        assert all(dict(b.footprint)["basis_switch"] == 28 * measurement.LIMB_BYTES
                   for b in physical_sites if 103 <= b.site.ssa <= 110)
        fork = measurement.Site(measurement.W_FORK, "fork")
        assert census[fork][103] == census[fork][measurement.W_FORK] == 28
        assert census[fork][110] == 27
        assert census[measurement.Site(measurement.W_FORK, "drop")][measurement.W_FORK] == 27
        assert 103 not in census[measurement.Site(126, "arithmetic")]
    assert dict(next(b.footprint for b in physical_sites if b.site.ssa == 126))["basis_switch"] == 24 * measurement.LIMB_BYTES


@pytest.mark.parametrize("q28", [False, True])
@pytest.mark.parametrize(("defect", "message"), [
    ("retained digits", "c0 addition must follow digit destruction"),
    ("mod-down with digits", "before split digit destruction"),
    ("early digit free", "before extended return"),
    ("wrong B/A", "missing ordered B/A extension"),
    ("missing down return", "before its component mod-down return"),
    ("missing checked return", "retired before successor"),
    ("premature promotion", "unsupported storage promotion"),
    ("wrong result identity", "unique immutable"),
])
def test_split_rejects_bad_lifetime_and_identity_witnesses(defect, message, q28):
    site = measurement.Site(3, "arithmetic") if defect == "mod-down with digits" else measurement.Site(15, "rotate", 1)
    rows = list(measurement.generated_events(0, 0, split=True, q28=q28))
    ext = next(i for i, e in enumerate(rows) if e.site == site and e.action == "key_switch_ext_return")
    ret = next(i for i, e in enumerate(rows) if e.site == site and e.action in ("product_return", "rotation_return"))
    if defect == "retained digits":
        c0 = next(i for i, e in enumerate(rows) if e.site == site and e.action == "add_c0")
        retire = rows.pop(ext + 1)
        rows.insert(c0, retire)
    elif defect == "mod-down with digits":
        first_down = next(i for i, e in enumerate(rows) if e.site == site and e.kind == "part_p")
        retire = rows.pop(ext + 1)
        rows.insert(first_down, retire)
    elif defect == "early digit free":
        rows.insert(ext, rows.pop(ext + 1))
    elif defect == "wrong B/A":
        rows[ext] = replace(rows[ext], pair=tuple(reversed(rows[ext].pair)))
    elif defect == "missing down return":
        index = next(i for i, e in enumerate(rows) if e.site == site and e.action == "component_down_return")
        rows.pop(index)
    elif defect == "missing checked return":
        rows.pop(ret)
    elif defect == "premature promotion":
        rows.insert(ret, replace(rows[ret], action="promote", allocation=rows[ret].pair[0][0],
                                 pair=None, kind="payload", owner=site.ssa))
    else:
        rows[ret] = replace(rows[ret], pair=tuple(reversed(rows[ret].pair)))
    events = (replace(e, sequence=i, tick=i) for i, e in enumerate(rows, 1))
    with pytest.raises(ValueError, match=message):
        measurement.reconstruct(0, 0, events, split=True, q28=q28)


SECOND_ROTATION = measurement.Site(15, "rotate", 1)
ALIGNED_PRODUCT = measurement.Site(30, "arithmetic")
ALIGNED_ADDS = (25, 29, 46, 48, 52)


def _at_second_rotation(rows, kind):
    return [e for e in rows if e.site == SECOND_ROTATION and e.kind == kind and e.action == "allocate"]


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_product_alignment_requires_original_and_adjusted_clone_census(mode):
    for kind in ("alignment", "alignment_tail"):
        rows = list(measurement.generated_events(0, 0, **mode))
        original = next(e.bytes for e in rows if e.site == ALIGNED_PRODUCT and e.kind == kind)
        _change_allocation(rows, kind, ALIGNED_PRODUCT, bytes=original - measurement.LIMB_BYTES
                           if original > measurement.LIMB_BYTES else 1)
        with pytest.raises(ValueError, match="complete input clone census|whole coefficient limbs"):
            measurement.reconstruct(0, 0, rows, **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_both_adjusted_clones_survive_through_all_three_convolution_components(mode):
    rows = list(measurement.generated_events(0, 0, **mode))
    _change_allocation(rows, "alignment", ALIGNED_PRODUCT, bytes=300 * measurement.MIB)
    with pytest.raises(measurement.CapExceeded) as failure:
        measurement.reconstruct(0, 0, rows, **mode)
    report = failure.value.report
    peak = next(scratch for site, _, _, scratch in report.site_peaks if site == ALIGNED_PRODUCT)
    fixed = sum(measurement.RESERVATIONS.values()) + sum(measurement.EVALUATOR_MINIMUM.values())
    assert peak == (420 if mode.get("split") else 441) * measurement.MIB + fixed
    assert ALIGNED_PRODUCT in {site for site, _, _ in report.violations}
    if mode.get("split"):
        assert report.scratch_site == ALIGNED_PRODUCT

    clones = next(e for e in rows if e.site == ALIGNED_PRODUCT and e.kind == "alignment")
    retirement = next(i for i, e in enumerate(rows) if e.allocation == clones.allocation and e.action == "retire")
    for insertion, error in [
        (rows.index(clones) + 1, "retired before complete alignment census"),
        (next(i for i, e in enumerate(rows) if e.site == ALIGNED_PRODUCT and e.kind == "product"),
         "complete ordered convolution backing"),
    ]:
        early = rows.copy()
        early.insert(insertion, early.pop(retirement))
        with pytest.raises(ValueError, match=error):
            measurement.reconstruct(0, 0, _renumber_events(early), **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_aligned_add_refuses_340_mib_and_early_clone_release(mode):
    site = measurement.Site(25, "arithmetic")
    rows = list(measurement.generated_events(0, 0, **mode))
    tail = next(e for e in rows if e.site == site and e.kind == "add_left_tail")
    _change_allocation(rows, "alignment", site, bytes=340 * measurement.MIB - tail.bytes)
    with pytest.raises(measurement.CapExceeded) as failure:
        measurement.reconstruct(0, 0, rows, **mode)
    report = failure.value.report
    fixed = sum(measurement.RESERVATIONS.values()) + sum(measurement.EVALUATOR_MINIMUM.values())
    assert next(s for at, _, _, s in report.site_peaks if at == site) == 422 * measurement.MIB + fixed
    assert site in {at for at, _, _ in report.violations}

    right = next(e for e in rows if e.site == site and e.kind == "alignment")
    index = next(i for i, e in enumerate(rows) if e.action == "retire" and e.allocation == right.allocation)
    rows.insert(rows.index(right) + 1, rows.pop(index))
    with pytest.raises(ValueError, match="alignment clone backing retired before add adjustment"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
@pytest.mark.parametrize("defect", ["right first", "left pair order", "adjustment order", "return identity"])
def test_all_aligned_adds_require_ordered_clone_identities(mode, defect):
    baseline = list(measurement.generated_events(0, 0, **mode))
    assert tuple(e.site.ssa for e in baseline if e.action == "add_adjusted") == ALIGNED_ADDS
    for ssa in ALIGNED_ADDS:
        site = measurement.Site(ssa, "arithmetic")
        rows = baseline.copy()
        left = [e for e in rows if e.site == site and e.kind == "operation_pair"]
        right = next(e for e in rows if e.site == site and e.kind == "alignment")
        if defect == "right first":
            rows.remove(right)
            rows.insert(rows.index(left[0]), right)
            error = "complete ordered left result pair"
        elif defect == "left pair order":
            b, a = rows.index(left[0]), rows.index(left[-1])
            rows[b], rows[a] = rows[a], rows[b]
            error = "complete ordered left result pair"
        else:
            action = "add_adjusted" if defect == "adjustment order" else "operation_return"
            index = next(i for i, e in enumerate(rows) if e.site == site and e.action == action)
            rows[index] = replace(rows[index], pair=tuple(reversed(rows[index].pair)))
            error = "ordered left result" if defect == "adjustment order" else "unique immutable|backing changed"
        with pytest.raises(ValueError, match=error):
            measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


def _lifetime_patterns(phase, head, q28):
    boundaries = tuple(measurement.attention_boundaries(phase, head, q28=q28))
    drops = {b.site.ssa for b in boundaries if b.site.action == "drop"}
    patterns = {}
    preceding = {}
    carry = False
    for boundary in boundaries:
        site = boundary.site
        owners = dict(boundary.owners)
        kinds = dict(boundary.footprint)
        pattern = (site.action,)
        q = kinds.get("basis_switch", 0) // measurement.LIMB_BYTES
        digits = (q + 26) // 27
        switch = {"digits", "extended", "part_p", "basis_switch"}
        expected_kinds = set()
        if site.action == "rotate":
            pattern += (carry, bool(boundary.rotation_carry), digits)
            expected_kinds = switch | {"transform", "permutation"}
        elif site.action == "arithmetic":
            if "product" in kinds:
                pattern += ("product", "alignment" in kinds, digits, boundary.drops_result)
                expected_kinds = switch | {"product", "product_pair"} | ({"alignment"} & kinds.keys())
            elif "encoding" in kinds:
                pattern += ("encoding", site.ssa in drops)
                expected_kinds = {"encoding"}
            elif "alignment" in kinds:
                pattern += ("aligned add", "add_left_tail" in kinds)
                expected_kinds = {"alignment"} | ({"add_left_tail"} & kinds.keys())
            else:
                pattern += ("plain result",)
        elif site.action == "drop":
            pattern += (site.ssa == measurement.W_FORK,)
            expected_kinds = {"drop"}
        elif site.action == "after_last_use":
            pattern += (bool(preceding.keys() - owners.keys()),)
        assert kinds.keys() == expected_kinds, (site, kinds)
        patterns.setdefault(pattern, site)
        preceding, carry = owners, bool(boundary.rotation_carry)
    return patterns


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_immediate_retirement_audit_all_operation_lifetime_patterns(mode):
    # Audit every distinct modeled lifetime: only structural aliases share
    # representatives (e.g. plain operations that only construct a result).
    # Pin the inventory across all six heads so new patterns cannot go unnoticed.
    expected = {
        ("enter",), ("handoff",), ("return",), ("raw",),
        ("drop", False), ("after_last_use", False), ("after_last_use", True),
        ("arithmetic", "plain result"), ("arithmetic", "aligned add", True),
        ("arithmetic", "encoding", False), ("arithmetic", "encoding", True),
        ("arithmetic", "product", True, 1, False),
    }
    for digits in (1, 2):
        expected |= {("arithmetic", "product", aligned, digits, True) for aligned in (False, True)}
        expected |= {("rotate", incoming, outgoing, digits) for incoming in (False, True) for outgoing in (False, True)}
    q28 = mode.get("q28", False)
    if q28:
        expected |= {("fork",), ("drop", True), ("arithmetic", "product", True, 2, False)}
    for phase in range(3):
        for head in range(2):
            assert _lifetime_patterns(phase, head, q28).keys() == expected
    patterns = _lifetime_patterns(0, 0, q28)
    rows = list(measurement.generated_events(0, 0, **mode))
    alloc = {e.allocation: i for i, e in enumerate(rows) if e.action == "allocate"}
    retire = {e.allocation: i for i, e in enumerate(rows) if e.action == "retire"}
    checkpoints = {e.site: e for e in rows if e.action == "checkpoint"}

    for pattern, site in patterns.items():
        relevant = set()
        for i, event in enumerate(rows):
            if event.site != site or event.action not in ("allocate", "retire"):
                continue
            start = alloc[event.allocation]
            allocation = rows[start]
            finish = retire.get(event.allocation)
            if finish is None and allocation.kind not in measurement.RESERVATIONS:
                continue  # Outgoing backing transfers to caller, not destroyed.
            # For equally scoped backing limbs, mutating one per component is
            # sufficient; still test both B/A for unpositioned scratch.
            if allocation.position is not None and allocation.position[1] != 0:
                continue
            if finish == start + 1:
                continue  # Already at earliest retirement (the serial drop temporary).
            if finish is not None and rows[finish].site != allocation.site:
                key = (allocation.kind, allocation.site.action, rows[finish].site.action)
                if key in relevant:
                    continue
                relevant.add(key)
            moved = rows.copy()
            if finish is None:
                event = replace(allocation, action="retire", bytes=0, kind="")
            else:
                event = moved.pop(finish)
            if finish is None or event.site != allocation.site:
                changes = {allocation.site: 1}
                if finish is not None:
                    changes[event.site] = -1
                for at, delta in changes.items():
                    checkpoint = checkpoints[at]
                    n_alloc, n_free = checkpoint.counts
                    moved[moved.index(checkpoint)] = replace(checkpoint, counts=(n_alloc, n_free + delta))
                event = replace(event, site=allocation.site)
            moved.insert(start + 1, event)
            with pytest.raises(ValueError) as failure:
                measurement.reconstruct(0, 0, _renumber_events(moved), **mode)
            assert not isinstance(failure.value, measurement.CapExceeded), (pattern, allocation)
            assert "allocation event" not in str(failure.value), (pattern, allocation)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_drop_tails_cannot_retire_before_the_drop_expression(mode):
    rows = list(measurement.generated_events(0, 0, **mode))
    site = measurement.Site(3, "drop")
    scratch = next(e for e in rows if e.site == site and e.kind == "drop")
    retire = next(i for i, e in enumerate(rows) if e.site == site and e.action == "retire"
                  and e.allocation != scratch.allocation)
    rows.insert(rows.index(scratch), rows.pop(retire))
    with pytest.raises(ValueError, match="ciphertext backing retired before drop expression"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("q28", [False, True])
@pytest.mark.parametrize("phase", range(3))
@pytest.mark.parametrize("head", range(2))
def test_strict_serial_drop_counts_arena_and_peaks(q28, phase, head):
    mode = dict(split=True, q28=q28)
    baseline = measurement.reconstruct(phase, head, measurement.generated_events(phase, head, **mode), **mode)
    rows = list(measurement.generated_events(phase, head, **mode, strict_drop=True))
    strict = measurement.reconstruct(phase, head, rows, **mode, strict_drop=True)
    assert strict == baseline
    drops = {b.site: dict(b.owners)[b.site.ssa] for b in measurement.attention_boundaries(phase, head, q28=q28)
             if b.site.action == "drop"}
    assert len(drops) == (45 if q28 else 44)
    assert {3, 24, 133} <= {site.ssa for site in drops}  # keyed, plaintext, raw return
    assert (measurement.Site(measurement.W_FORK, "drop") in drops) == q28
    returns = {row.site.ssa: row.pair for row in rows if row.action in ("product_return", "operation_return")}
    for site, group in groupby(rows, key=lambda row: row.site):
        batch = list(group)
        assert len(batch) * 128 <= measurement.EVENT_ARENA_BYTES
        if site not in drops:
            continue
        q = drops[site]
        assert len(batch) == 4 * q + 3  # Includes the checkpoint.
        assert batch[-1].counts == (2 * q, 2 * q + 2)
        for part, pair in enumerate(returns[site.ssa]):
            start = part * (2 * q + 1)
            for alloc, free in zip(batch[start:start + 2 * q:2], batch[start + 1:start + 2 * q:2], strict=True):
                assert (alloc.action, alloc.kind, alloc.bytes) == ("allocate", "drop", measurement.LIMB_BYTES)
                assert free.action == "retire" and free.allocation == alloc.allocation
            tail = batch[start + 2 * q]
            assert tail.action == "retire" and tail.allocation == pair[-1]
    assert drops[measurement.Site(3, "drop")] == 42


@pytest.mark.parametrize("q28", [False, True])
def test_default_drop_requires_original_backing_during_every_scratch_pair(q28):
    mode = dict(split=True, q28=q28)
    baseline = measurement.reconstruct(0, 0, measurement.generated_events(0, 0, **mode), **mode)
    rows = list(measurement.generated_events(0, 0, **mode, strict_drop=True))
    assert measurement.reconstruct(0, 0, rows, **mode, strict_drop=True) == baseline

    site = measurement.Site(3, "drop")
    start = next(i for i, row in enumerate(rows) if row.site == site)
    returned = next(row.pair for row in rows if row.site.ssa == 3 and row.action == "product_return")
    assert (rows[start + 84].action, rows[start + 84].allocation) == ("retire", returned[0][-1])
    assert (rows[start + 169].action, rows[start + 169].allocation) == ("retire", returned[1][-1])
    assert rows[start + 85].kind == "drop"
    rows.insert(start + 85, rows.pop(start + 169))
    with pytest.raises(ValueError, match="drop expression requires original ciphertext backing"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("q28", [False, True])
@pytest.mark.parametrize("defect", [
    "missing pair", "extra pair", "overlap", "reordered tails", "stale free", "reused generation",
    "wrong size", "scratch owner", "foreign tail", "non-strict",
])
def test_strict_serial_drop_refuses_invalid_sequences(q28, defect):
    mode = dict(split=True, q28=q28)
    rows = list(measurement.generated_events(0, 0, **mode, strict_drop=defect != "non-strict"))
    site = measurement.Site(measurement.W_FORK if q28 else (26 if defect == "foreign tail" else 3), "drop")
    start = next(i for i, row in enumerate(rows) if row.site == site)
    end = next(i for i in range(start, len(rows)) if rows[i].action == "checkpoint")
    expected_error = "invalid strict serial drop event"
    resequence = False
    if defect in ("missing pair", "extra pair"):
        count = rows[end].counts[0] // 2
        offset = start + 2 * count - 2  # Last pair in B.
        delta = -1 if defect == "missing pair" else 1
        rows[end] = replace(rows[end], counts=tuple(n + delta for n in rows[end].counts))
        if delta == -1:
            del rows[offset:offset + 2]
        else:
            fresh = max(row.allocation for row in rows) + 1
            rows[offset:offset] = [replace(row, allocation=fresh) for row in rows[offset:offset + 2]]
        resequence = True
    elif defect == "overlap":
        rows[start + 1], rows[start + 2] = rows[start + 2], rows[start + 1]
        resequence = True
    elif defect == "reordered tails":
        b, a = start + rows[end].counts[0], end - 1
        rows[b], rows[a] = replace(rows[b], allocation=rows[a].allocation), replace(rows[a], allocation=rows[b].allocation)
    elif defect == "stale free":
        rows[start + 3] = replace(rows[start + 3], allocation=rows[start].allocation)
    elif defect == "reused generation":
        rows[start + 2] = replace(rows[start + 2], allocation=rows[start].allocation)
        expected_error = "malformed or duplicate allocation"
    elif defect == "wrong size":
        rows[start] = replace(rows[start], bytes=2 * measurement.LIMB_BYTES)
    elif defect == "scratch owner":
        rows[start] = replace(rows[start], owner=site.ssa)
    elif defect == "foreign tail":
        other = next(row.pair[0][-1] for row in rows if row.site.ssa == (103 if q28 else 25)
                     and row.action in ("product_return", "operation_return"))
        rows[end - 1] = replace(rows[end - 1], allocation=other)
    with pytest.raises(ValueError, match=expected_error):
        measurement.reconstruct(0, 0, _renumber_events(rows) if resequence else rows, **mode, strict_drop=True)


@pytest.mark.parametrize("mode", REPLAY_MODES)
@pytest.mark.parametrize("exchange", ["same component", "cross component", "reverse tails"])
def test_drop_preserves_ordered_retained_backing(mode, exchange):
    baseline = list(measurement.generated_events(0, 0, **mode))
    sites = {3: 2, 114: 1}
    if mode.get("q28"):
        sites[measurement.W_FORK] = None  # Clone of the two-digit SSA103 return.
        sites[110] = None  # Plaintext operation followed by the fork-path drop.
    for ssa, digits in sites.items():
        rows = baseline.copy()
        returned = next(e for e in rows if e.site.ssa == ssa and e.action in ("product_return", "operation_return"))
        b, a = returned.pair
        if digits:
            assert sum(e.kind == "digits" for e in rows if e.site == returned.site) == digits
        b_tail = b[-1]
        other = {"same component": b[0], "cross component": a[0], "reverse tails": a[-1]}[exchange]
        indices = {e.allocation: i for i, e in enumerate(rows) if e.action == "retire" and e.allocation in (b_tail, other)}
        i, j = indices[b_tail], indices[other]
        assert rows[i].site == measurement.Site(ssa, "drop")
        assert rows[j].site.action == ("drop" if exchange == "reverse tails" else "after_last_use")
        rows[i] = replace(rows[i], allocation=other)
        rows[j] = replace(rows[j], allocation=b_tail)
        with pytest.raises(ValueError, match="returned last limbs in component order"):
            measurement.reconstruct(0, 0, rows, **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_checked_drop_cannot_retire_another_owners_backing(mode):
    rows = list(measurement.generated_events(0, 0, **mode))
    # On the fork path the original SSA103 and the fork have identical
    # starting bases, but the fork drops its own tail, not its source's.
    foreign, dropping = (103, measurement.W_FORK) if mode.get("q28") else (25, 26)
    pairs = {e.site.ssa: e.pair for e in rows if e.action in ("product_return", "operation_return")}
    tail = pairs[dropping][0][-1]
    other = pairs[foreign][0][0]
    i = next(i for i, e in enumerate(rows) if e.action == "retire" and e.allocation == tail)
    j = next(j for j, e in enumerate(rows) if e.action == "retire" and e.allocation == other)
    assert rows[i].site == measurement.Site(dropping, "drop") and i < j
    rows[i], rows[j] = replace(rows[i], allocation=other), replace(rows[j], allocation=tail)
    with pytest.raises(ValueError, match="ordered ciphertext backing retired before last use"):
        measurement.reconstruct(0, 0, rows, **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
@pytest.mark.parametrize("kind", ["transform", "part_p", "basis_switch", "down_expression"])
def test_a_mod_down_requires_its_own_buffers(mode, kind):
    rows = list(measurement.generated_events(0, 0, **mode))
    _, omitted = _at_second_rotation(rows, kind)
    rows = [e for e in rows if e.allocation != omitted.allocation]
    checkpoint = next(i for i, e in enumerate(rows) if e.site == SECOND_ROTATION and e.action == "checkpoint")
    rows[checkpoint] = replace(rows[checkpoint], counts=tuple(n - 1 for n in rows[checkpoint].counts))
    with pytest.raises(ValueError, match="missing ordered component mod-down"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
@pytest.mark.parametrize(("kind", "message"), [
    ("permutation", "permutation map retired before both"),
    ("transform", "transformed receiver retired before"),
    ("extended", "extension retired before its component"),
    ("mod_down", "mod-down result retired before both"),
])
def test_mod_down_rejects_early_retirement(mode, kind, message):
    rows = list(measurement.generated_events(0, 0, **mode))
    allocations = _at_second_rotation(rows, kind)
    target = allocations[-1] if kind in ("transform", "extended") else allocations[0]
    before_a = _at_second_rotation(rows, "transform")[-1]
    index = next((i for i, e in enumerate(rows) if e.site == SECOND_ROTATION and
                  e.allocation == target.allocation and e.action == "retire"), None)
    retire = (rows.pop(index) if index is not None else
              replace(target, action="retire", bytes=0, kind="", position=None))
    insert = rows.index(before_a) + (kind in ("transform", "extended"))
    rows.insert(insert, retire)
    with pytest.raises(ValueError, match=message):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_transform_cannot_start_before_map(mode):
    rows = list(measurement.generated_events(0, 0, **mode))
    auto_map, = _at_second_rotation(rows, "permutation")
    b_transform = _at_second_rotation(rows, "transform")[0]
    rows.remove(auto_map)
    rows.insert(rows.index(b_transform) + 1, auto_map)
    with pytest.raises(ValueError, match="transform requires a live permutation map"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_a_cannot_return_in_the_place_of_b(mode):
    rows = list(measurement.generated_events(0, 0, **mode))
    b, a = [i for i, e in enumerate(rows) if e.site == SECOND_ROTATION and e.action == "component_down_return"]
    rows[b], rows[a] = rows[a], rows[b]
    with pytest.raises(ValueError, match="missing ordered component mod-down"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_extension_cannot_be_allocated_before_digits(mode):
    rows = list(measurement.generated_events(0, 0, **mode))
    first = rows.index(_at_second_rotation(rows, "digit_copy")[0])
    extended = _at_second_rotation(rows, "extended")
    rows = [e for e in rows if e not in extended]
    rows[first:first] = extended
    with pytest.raises(ValueError, match="ordered B/A extension requires complete precomputed digits"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


@pytest.mark.parametrize("mode", REPLAY_MODES)
def test_second_expression_refusal_cannot_hide_behind_early_transform_retire(mode):
    rows = list(measurement.generated_events(0, 0, **mode))
    expression = _at_second_rotation(rows, "down_expression")[-1]
    rows[rows.index(expression)] = replace(expression, bytes=90 * measurement.MIB)
    with pytest.raises(measurement.CapExceeded) as failure:
        measurement.reconstruct(0, 0, rows, **mode)
    report = failure.value.report
    fixed = sum(measurement.RESERVATIONS.values()) + sum(measurement.EVALUATOR_MINIMUM.values())
    unsplit_digits = 124 if not mode.get("split") else 0
    physical_carry = 84 if mode.get("return_census") else 0
    local_peak = int((424.5 + unsplit_digits - physical_carry) * measurement.MIB) + fixed
    assert dict(report.second_down_sites)[SECOND_ROTATION] == local_peak
    if not mode.get("return_census"):
        assert report.scratch_site == SECOND_ROTATION
        assert report.scratch_bytes == local_peak
    assert len(report.second_down_sites) == 73

    transform = _at_second_rotation(rows, "transform")[-1]
    index = next(i for i, e in enumerate(rows) if e.allocation == transform.allocation and e.action == "retire")
    rows.insert(rows.index(transform) + 1, rows.pop(index))
    with pytest.raises(ValueError, match="transformed receiver retired before"):
        measurement.reconstruct(0, 0, _renumber_events(rows), **mode)


def test_strict_split_scratch_cap_is_inclusive_and_independent_of_towers():
    rows = list(measurement.generated_events(0, 0, split=True))
    peak = measurement.reconstruct(0, 0, rows, split=True)
    entry = measurement.Site(0, "enter")
    adjusted = measurement.SCRATCH_CAP - peak.scratch_bytes + measurement.EVALUATOR_MINIMUM["uses_vector"]
    _change_allocation(rows, "uses_vector", entry, bytes=adjusted)
    assert measurement.reconstruct(0, 0, rows, split=True).scratch_bytes == measurement.SCRATCH_CAP
    _change_allocation(rows, "uses_vector", entry, bytes=adjusted + 4)
    with pytest.raises(measurement.CapExceeded, match="ssa=3") as failure:
        measurement.reconstruct(0, 0, rows, split=True)
    assert failure.value.report.physical_towers < measurement.TOWER_CAP
