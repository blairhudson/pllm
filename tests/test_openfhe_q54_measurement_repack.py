from collections import Counter
from dataclasses import replace

import pytest

from examples.benchmarks import openfhe_q54_measurement_repack as model


@pytest.fixture(scope="module")
def events():
    return model.generated_events()


def test_repack_checks_actual_caps_with_rotation_carry(events):
    reports = model.replay(events)
    assert [report.shape for report in reports] == [(4, 4), (1, 5), (1, 6)]
    assert model.TOWER_CAP == 430
    assert model.SCRATCH_CAP == 416 * model.LIMB
    assert model.HYBRID_CAP == 296 * model.LIMB
    assert [report.tower_peak for report in reports] == [274, 274, 274]
    for report, strict in zip(reports, (502.75, 502.65625, 502.65625), strict=True):
        assert report.strict_peak == strict * model.LIMB
        assert report.strict_site.stage == "repack_k_baby_first_fill"
        assert report.peaks.arithmetic == (strict - 172) * model.LIMB
        assert report.peaks.hybrid == 192 * model.LIMB
        assert report.peaks.key_import == 296 * model.LIMB
        assert not report.strict_fits
        assert report.split_fits
        assert report.spool_peak == 136 * model.LIMB + 16


@pytest.mark.parametrize("phase,key_giants", [(0, 8), (1, 6), (2, 5)])
def test_physical_rotations_and_drops(events, phase, key_giants):
    rows = [event for event in events if event.site.ssa == phase]
    kv_babies = 12 if phase == 0 else 6
    for lane, giants, babies in (
        ("q0", 8, 0), ("q1", 9, 0), ("k", key_giants, kv_babies),
        ("v", key_giants + 1, kv_babies),
    ):
        shifts = Counter({-32: 1, 4: giants, 2048: 1})
        if babies:
            shifts[1] = babies
        assert Counter(
            row.site.rotation for row in rows
            if row.action == "allocate" and row.kind == "permutation"
            and row.site.stage.startswith(f"repack_{lane}_")
        ) == shifts
    assert [
        (event.site.stage, event.site.state, event.site.prime)
        for event in rows if event.kind == "drop"
    ] == [
        (site, (towers, 2), model.measurement.public_profile().q[towers - 1][0])
        for site, towers in [("q0_drop", 44), ("q1_drop", 44), ("v_drop", 25), ("score_drop", 44)]
        for _ in range(2)
    ]
    assert sum(event.kind == "digit_copy" for event in rows if event.site.stage.startswith("repack_v_")) == (
        key_giants + 1 + kv_babies + 2
    )


def test_custody_reloads_once_and_attention_keeps_only_four_owners(events):
    assert [(event.action, event.site.ssa, event.site.state)
            for event in events if event.action in {"restore", "seal"}] == [
        ("seal", 0, (4, 5)), ("restore", 1, (4, 5)), ("seal", 1, (5, 6)), ("restore", 2, (5, 6)),
    ]
    live = {}
    decoded = set()
    for event in events:
        if event.action == "allocate":
            live[event.backing] = event.kind, event.size
            if event.site.stage in {"restore_key_decode", "restore_value_decode"} and event.kind != "other":
                decoded.add(event.backing)
        elif event.action == "publish":
            live[event.backing] = "payload", live[event.backing][1]
        elif event.action == "retire":
            del live[event.backing]
        if event.action == "restore":
            # Q43 siblings, raw K44 append and reduced V24 append; no tile.
            assert {kind for kind, _ in live.values()} == {"payload", "observer"}
            assert sum(size for kind, size in live.values() if kind == "payload") == 308 * model.LIMB
        if event.site.stage == "restore_close":
            assert {live[backing][0] for backing in decoded} == {"operation_pair", "pre_drop"}
            assert sum(live[backing][1] for backing in decoded) == 136 * model.LIMB
        if event.site.stage == "restore_publish" and event.action == "publish":
            assert not any(kind == "other" for kind, _ in live.values())
            decoded.remove(event.backing)
        if event.action == "use" and event.site.stage == "attention_entry":
            assert {kind for kind, _ in live.values()} == {"payload"}
            assert sum(size for _, size in live.values()) == 2 * (43 + 43 + 43 + 24) * model.LIMB
    assert not live


@pytest.mark.parametrize("phase", [0, 1, 2])
def test_centered_checks_share_one_arena_until_score_drop(events, phase):
    rows = [event for event in events if event.site.ssa == phase]
    arena, = (row for row in rows if row.kind == "observer")
    assert (arena.site.stage, arena.size) == ("odd_root_enter", 2 * model.LIMB + 16_384)
    assert arena.size == model.measurement.OBSERVER_BYTES
    assert arena.size == model.rms.RMS_AUDIT_BYTES  # Equal size, independent reservation.
    uses = [row for row in rows if row.backing == arena.backing and row.action == "use"]
    assert [row.site.stage for row in uses] == [
        f"{name}_centered_check" for name in ("q0_drop", "q1_drop", "v_drop", "score_drop")
    ]
    released, = (row for row in rows if row.backing == arena.backing and row.action == "retire")
    assert released.site.stage == "odd_root_exit"
    assert rows.index(released) > max(i for i, row in enumerate(rows) if row.site.stage == "score_drop")
    assert rows.index(released) < next(
        i for i, row in enumerate(rows) if row.site.stage in {"seal_raw_key", "retire_raw_key"}
    )


@pytest.mark.parametrize("phase", [0, 1, 2])
def test_stage_imports_preserve_only_entry_operands(events, phase):
    rows = [event for event in events if event.site.ssa == phase]
    attention_ids = {row.backing for row in rows if row.site.stage == "attention_entry" and row.action == "use"}
    live = {}
    for row in rows:
        if row.action == "allocate":
            live[row.backing] = row.kind, row.size
            if row.kind == "key_import":
                is_attention = row.site.stage == "attention_keys_import"
                resident = {backing: size for backing, (kind, size) in live.items() if kind == "payload"}
                assert sum(resident.values()) == 2 * (153 if is_attention else 88) * model.LIMB
                if is_attention:
                    assert resident.keys() == attention_ids
                assert {kind for kind, _ in live.values()} == {"payload", "key_import"}
        elif row.action == "publish":
            live[row.backing] = "payload", live[row.backing][1]
        elif row.action == "retire":
            live.pop(row.backing)
    for stage, retired, imports, installed in [
        ("repack", (32,), (1, -32, 2048), (1, 4, -32, 2048)),
        ("attention", (1, -32, 2048), (0, 32, 512, 64, 256), (0, 4, 32, 512, 64, 256)),
    ]:
        prefix = f"{stage}_keys_"
        assert [(row.action, row.site.state) for row in rows if row.site.stage.startswith(prefix)
                and row.action in {"retire_keys", "keys_ready"}] == [
            ("retire_keys", retired), ("keys_ready", installed),
        ]
        assert [row.site.state[0] for row in rows if row.site.stage == prefix + "import"
                and row.kind == "key_import"] == list(imports)
        carried = {row.backing for row in rows if row.site.stage == prefix + "retire" and row.action == "use"}
        assert carried
        for key in imports:
            assert {row.backing for row in rows if row.site.stage == prefix + "import"
                    and row.site.state == (key,) and row.action == "use"} == carried


@pytest.mark.parametrize(("stage", "action", "mutation"), [
    ("repack_k_baby_return", "retire", "omit"),  # Lose an overlapping rotation input backing.
    ("restore_once", "restore", "repeat"),  # Replay a consumed seal.
    ("seal_raw_key", "use", "swap"),  # Wrong custody order.
    ("repack_v_multiply", "allocate", "level"),  # Uncorrected Q44 instead of Q25 encoding.
    ("score_drop", "allocate", "prime"),  # Wrong last limb.
    ("retire_raw_key", "retire", "omit"),  # Leak raw K through attention.
    ("odd_root_exit", "retire", "omit"),  # Leak checker arena into key import.
    ("attention_keys_import", "use", "omit"),  # Lose an operand during key import.
    ("restore_close", "close_spool", "omit"),  # Publish unchecked custody.
])
def test_repack_rejects_changed_lifetimes(events, stage, action, mutation):
    altered = list(events)
    i = next(i for i, event in enumerate(events) if event.site.stage == stage and event.action == action)
    if mutation == "omit":
        altered.pop(i)
    elif mutation == "repeat":
        altered.insert(i, events[i])
    elif mutation == "swap":
        altered[i], altered[i + 1] = altered[i + 1], altered[i]
    elif mutation == "level":
        altered[i] = replace(events[i], size=44 * model.LIMB)
    else:
        altered[i] = replace(events[i], site=replace(events[i].site, prime=events[i].site.prime + 1))
    with pytest.raises(ValueError, match="repack owner, operation, or custody order differs"):
        model.replay(altered)
