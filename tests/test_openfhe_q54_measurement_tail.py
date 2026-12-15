from dataclasses import replace

import pytest

from examples.benchmarks import openfhe_q54_measurement_tail as model


# Coefficient work, packed-use/shared_ptr ledger (121 records plus input),
# persistent rounding audit and the event arena coexist at first fill.
FIRST_FILL_ARITHMETIC = (161 * model.LIMB + 122 * (4 + 16)
                         + model.rms.RMS_AUDIT_BYTES + model.measurement.EVENT_ARENA_BYTES)


@pytest.fixture(scope="module")
def events():
    return model.generated_events()


@pytest.fixture(scope="module")
def reservations():
    *_, candidate = model._inputs()
    quote = model.U._sealed_continuation_quote(candidate)
    return (model.U._delayed_attention_quote(candidate), model.rms._limits(quote),
            quote["evaluation_owners"]["installed_keys"])


def test_three_phase_backing_and_disk_census(events):
    report = model.replay(events)
    assert [phase.shape for phase in report.phases] == [(4, 4), (1, 5), (1, 6)]
    assert [phase.ciphertext_disk_peak for phase in report.phases] == [228_589_600, 295_698_488, 278_921_280]
    assert (report.ciphertext_disk_peak, report.final_reply_bytes, report.disk_bytes, report.key_read_bytes) == (
        295_698_488, 201_326_664, 3_196_886_043, 11_173_625_856,
    )
    for phase in report.phases:
        assert not phase.violations
        assert [head.physical_towers for head in phase.heads] == [412, 389]
        assert not any(head.violations for head in phase.heads)
        assert {name: peak.bytes // model.LIMB for name, peak in phase.coefficient_peaks.items()} == {
            "handoff_and_codec": 306, "output0": 682, "output1": 636, "attention_skip_add": 120,
            "tail_rms": 423, "gate": 220, "up": 238, "silu": 182, "gated_product": 74,
            "down": 86, "mlp_skip_add": 108,
        }
        assert phase.installed_keys.bytes == 7 * model.rms.KEY_COEFFICIENT_BYTES
        assert phase.key_import.bytes == model.rms.KEY_COEFFICIENT_BYTES
        assert phase.hybrid.bytes == 82 * model.LIMB
        assert phase.arithmetic.bytes == FIRST_FILL_ARITHMETIC
        assert phase.payload.bytes == 682 * model.LIMB
        assert phase.represented.site.stage == "head0_enter"
        assert phase.represented.bytes == (
            phase.heads[0].simultaneous_bytes + 6 * model.rms.KEY_COEFFICIENT_BYTES
        )


def test_raw_prefix_repack_fits_existing_split_reservations(reservations):
    disk, limits, _ = reservations
    reports = model.repack.replay(raw_prefix=True)
    assert [phase.shape for phase in reports] == [(4, 4), (1, 5), (1, 6)]
    for phase in reports:
        assert phase.spool_peak == disk["ciphertext_spools"]["raw_kv"]
        assert phase.tower_peak == 274
        assert 2 * phase.tower_peak * model.LIMB <= limits.live
        assert phase.peaks.arithmetic <= limits.arithmetic
        assert max(phase.peaks.hybrid, phase.peaks.key_import) <= limits.shared
        assert not phase.strict_fits
        assert phase.split_fits


def test_separate_arithmetic_and_hybrid_caps_at_same_event(events, reservations):
    disk, limits, installed = reservations
    index = next(i for i, event in enumerate(events)
                 if event.site.ssa == 0 and event.site.stage == "tail_rms_multiply_first_fill"
                 and event.kind == "mod_down" and event.size == model.LIMB)
    at = events[index].site
    # At this checkpoint both digits and basis work coexist (60 MiB).
    scratch = model.rms.Event(at, "allocate", len(events) + 1, "other", limits.arithmetic - FIRST_FILL_ARITHMETIC)
    hybrid = model.rms.Event(at, "allocate", len(events) + 2, "digits", limits.shared - 60 * model.LIMB)
    retire = tuple(model.rms.Event(at, "retire", event.backing) for event in (hybrid, scratch))

    def collect(arithmetic, switch):
        return model._collect(events[:index + 1] + (arithmetic, switch) + retire + events[index + 1:],
                              disk, limits, installed)

    phase = collect(scratch, hybrid).phases[0]
    assert phase.arithmetic == model.Peak(limits.arithmetic, at)
    assert phase.hybrid == model.Peak(limits.shared, at)
    assert phase.strict == model.Peak(limits.arithmetic + limits.shared, at)
    with pytest.raises(model.CapExceeded) as failure:
        collect(replace(scratch, size=scratch.size + 1), replace(hybrid, size=hybrid.size + 1))
    assert failure.value.report.phases[0].violations == (
        model.Violation("arithmetic", model.Peak(limits.arithmetic + 1, at), limits.arithmetic),
        model.Violation("hybrid", model.Peak(limits.shared + 1, at), limits.shared),
    )


def test_transient_coefficients_do_not_consume_payload_reservation(events, reservations):
    disk, limits, installed = reservations
    index = max(i for i, event in enumerate(events)
                if event.site.ssa == 0 and event.site.stage == "output0_sum" and event.action == "publish")
    at = events[index].site
    scratch = model.rms.Event(at, "allocate", len(events) + 1, "operation_pair", model.LIMB)
    retire = model.rms.Event(at, "retire", scratch.backing)
    report = model._collect(events[:index + 1] + (scratch, retire) + events[index + 1:],
                            disk, replace(limits, live=682 * model.LIMB), installed)
    assert report.phases[0].coefficient_peaks["output0"].bytes == 683 * model.LIMB
    assert report.phases[0].payload.bytes == 682 * model.LIMB


@pytest.mark.parametrize(("category", "field", "peak_mib"), [
    ("payload", "live", 682),
    ("installed_keys", None, 7 * 296),
    ("key_import", "shared", 296),
])
def test_reservations_accept_exact_peak_and_refuse_one_byte_over(events, reservations, category, field, peak_mib):
    disk, limits, installed = reservations
    peak_bytes = peak_mib * model.LIMB

    def collect(cap):
        return model._collect(events, disk, replace(limits, **{field: cap}) if field else limits,
                              installed if field else cap)

    exact = collect(peak_bytes)
    with pytest.raises(model.CapExceeded, match=category) as failure:
        collect(peak_bytes - 1)
    for accepted, rejected in zip(exact.phases, failure.value.report.phases, strict=True):
        peak = getattr(accepted, category)
        assert peak.bytes == peak_bytes
        assert rejected.violations == (model.Violation(category, peak, peak_bytes - 1),)


@pytest.mark.parametrize("kind", ["other", "digits"])
def test_key_import_rejects_operation_scratch_overlap(events, reservations, kind):
    index = next(i for i, event in enumerate(events) if event.kind == "key_import")
    overlap = model.rms.Event(events[index].site, "allocate", len(events) + 1, kind, 1)
    with pytest.raises(ValueError, match="norm_keys_import.*key import overlaps operation scratch"):
        model._collect(events[:index + 1] + (overlap,) + events[index + 1:], *reservations)


def test_joint_head_violation_fails_tail_replay_with_head_diagnostics(events, reservations, monkeypatch):
    reconstruct = model.measurement.reconstruct

    def violated(phase, head, *args, **kwargs):
        report = reconstruct(phase, head, *args, **kwargs)
        if (phase, head) == (0, 0):
            raise model.measurement.CapExceeded(replace(
                report, violations=((report.scratch_site, 0, model.measurement.SCRATCH_CAP + 1),),
            ))
        return report

    monkeypatch.setattr(model.measurement, "reconstruct", violated)
    with pytest.raises(model.CapExceeded, match=r"\(4, 4\) joint head 0") as failure:
        model._collect(events, *reservations)
    report = failure.value.report
    assert report.phases[0].heads[0].violations
    assert len(report.phases[-1].heads) == 2
    assert all(not phase.violations for phase in report.phases)


def test_residual_is_borrowed_then_consumed_and_replies_retire_in_writer(events):
    live = {}
    original = restored = frozenset()
    audit, = (event.backing for event in events if event.kind == "rms_audit")
    checkpoints = []
    phases_finished = False
    for event in events:
        site, action, backing = event.site, event.action, event.backing
        if action == "allocate":
            live[backing] = (event.kind, event.size)
        elif action == "publish":
            live[backing] = ("payload", live[backing][1])
        elif action == "retire":
            del live[backing]
        payload = {key for key, (kind, _) in live.items() if kind == "payload"}
        if action == "seal_residual":
            original = frozenset(payload)
            assert sum(live[key][1] for key in original) == 40 * model.LIMB
            checkpoints.append((site.ssa, action))
        elif site.stage.startswith("mlp_keys_"):
            assert original == payload
            assert not any(kind == "other" for kind, _ in live.values())
            if action in {"retire_keys", "keys_ready"}:
                checkpoints.append((site.ssa, action))
        elif action == "append_borrowed_residual":
            assert original == payload
            assert sum(size for kind, size in live.values() if kind == "other") == model.repack.CODEC_BYTES
            checkpoints.append((site.ssa, action))
        elif action == "tail_close_residual":
            assert original.isdisjoint(live)
            restored = frozenset(live.keys() - payload - {audit})
            assert sum(live[key][1] for key in restored) == 40 * model.LIMB
        elif action in {"append_q10", "append_q2", "append_terminal_pair"}:
            assert original.isdisjoint(live) and restored.isdisjoint(live)
            expected = {"append_q10": 24, "append_q2": 4, "append_terminal_pair": 0}[action]
            assert sum(live[key][1] for key in payload) == expected * model.LIMB
            checkpoints.append((site.ssa, action))
        assert (audit in live) == (not phases_finished)
        if site.ssa == 2 and action == "append_terminal_pair":
            phases_finished = True
    assert not live
    assert checkpoints == [(phase, action) for phase in range(3)
                           for action in ("seal_residual", "retire_keys", "keys_ready", "append_borrowed_residual",
                                          "append_q10", "append_q2", "append_terminal_pair")]


def test_final_audit_and_reply_custody(events, reservations):
    last = max(i for i, event in enumerate(events) if event.action == "append_terminal_pair")
    suffix = events[last + 1:]
    assert [(event.site.stage, event.action) for event in suffix] == [
        ("session_audit_finish", "retire"),
        ("finish_keys_retire", "retire_keys"),
        ("finish_keys_ready", "keys_ready"),
        ("preverify_private_reply", "allocate"),
        ("preverify_private_reply", "retire"),
        ("replay_private_reply", "allocate"),
        ("replay_private_reply", "retire"),
        ("close_reply_spool", "close_reply_spool"),
        ("commit_reply", "commit_reply"),
    ]
    assert suffix[0].backing == events[0].backing
    with pytest.raises(ValueError, match="audit retired before final phase"):
        model._collect(events[:last] + (suffix[0], events[last]) + suffix[1:], *reservations)
    with pytest.raises(ValueError, match="audit still live"):
        model._collect(events[:last + 1] + (suffix[1], suffix[0]) + suffix[2:], *reservations)
    with pytest.raises(ValueError, match="commit before spool close"):
        model._collect(events[:-2] + events[-2:][::-1], *reservations)
    with pytest.raises(ValueError, match="incomplete tail replay"):
        model._collect(events[:-1], *reservations)


def test_silu_initializer_list_keeps_gate_through_final_add(events):
    for phase in range(3):
        silu = [event for event in events if event.site.ssa == phase and event.site.stage.startswith("silu_")]
        gate = next(event.backing for event in silu if event.action == "use")
        retirement, = (i for i, event in enumerate(silu) if event.action == "retire" and event.backing == gate)
        assert silu[retirement].site.stage == "silu_return"
        assert retirement > max(i for i, event in enumerate(silu) if event.site.stage == "silu_add")


def test_kv_and_sibling_backing_persists_across_both_output_projections(events):
    def uses(phase, stage):
        return {event.backing for event in events
                if event.site.ssa == phase and event.site.stage == stage and event.action == "use"}

    for phase in range(3):
        head0, head1 = (uses(phase, f"head{head}_enter") for head in range(2))
        # Each imported pair has three IDs. Q1 and resident K/V are shared;
        # the prior output has only its body after the in-place drop.
        assert (len(head0), len(head1)) == (12, 10)
        assert len(head0 & head1) == 9
        retired = {event.backing for event in events if event.site.ssa == phase
                   and event.site.stage == "retire_live_kv" and event.action == "retire"}
        assert len(retired) == 6
        assert retired <= head0 & head1
        assert retired.isdisjoint(uses(phase, "attention_skip_add"))


@pytest.mark.parametrize(("action", "stage"), [
    ("append_borrowed_residual", "append_borrowed_residual"),
    ("retire", "retire_live_kv"),
    ("retire", "append_q10"),
    ("retire", "append_q2"),
    ("retire", "decode_sealed_residual"),
    ("keys_ready", "mlp_keys_ready"),
    ("retire", "session_audit_finish"),
    ("close_reply_spool", "close_reply_spool"),
    ("commit_reply", "commit_reply"),
])
def test_missing_lifetime_or_custody_event_refused(events, action, stage):
    index = next(index for index, event in enumerate(events)
                 if (event.action, event.site.stage) == (action, stage))
    with pytest.raises(ValueError, match="owner, operation, key, or custody order"):
        model.replay(events[:index] + events[index + 1:])


def test_cloned_q20_append_and_wrong_key_basis_refused(events):
    append = next(index for index, event in enumerate(events) if event.action == "append_borrowed_residual")
    original = events[append - 1]
    clone = replace(original, action="allocate", backing=len(events) + 1, size=40 * model.LIMB, kind="payload")
    with pytest.raises(ValueError, match="custody order"):
        model.replay(events[:append] + (clone,) + events[append:])

    load = next(index for index, event in enumerate(events)
                if event.site.stage == "mlp_keys_import" and event.kind == "key_import")
    wrong_basis = replace(events[load], size=events[load].size - model.LIMB)
    with pytest.raises(ValueError, match="key"):
        model.replay(events[:load] + (wrong_basis,) + events[load + 1:])
