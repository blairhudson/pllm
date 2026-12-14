from dataclasses import replace

import pytest

from examples.benchmarks import openfhe_q54_measurement_tail as model


@pytest.fixture(scope="module")
def events():
    return model.generated_events()


def test_three_phase_backing_and_disk_census(events):
    report = model.replay(events)
    assert [phase.shape for phase in report.phases] == [(4, 4), (1, 5), (1, 6)]
    assert [phase.ciphertext_disk_peak for phase in report.phases] == [226492448, 293601336, 276824128]
    assert (report.ciphertext_disk_peak, report.final_reply_bytes, report.disk_bytes, report.key_read_bytes) == (
        293601336, 201326664, 3194788891, 11173625856,
    )
    for phase in report.phases:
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
        assert phase.represented.site.stage == "head0_enter"
        assert phase.represented.bytes == (
            phase.heads[0].simultaneous_bytes + 6 * model.rms.KEY_COEFFICIENT_BYTES
        )


def test_residual_is_borrowed_then_consumed_and_replies_retire_in_writer(events):
    live = {}
    original = restored = frozenset()
    audit, = (event.backing for event in events if event.kind == "rms_audit")
    checkpoints = []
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
        elif action == "append_borrowed_residual":
            assert original == payload
            assert sum(size for kind, size in live.values() if kind == "other") == model.repack.CODEC_BYTES
        elif action == "tail_close_residual":
            assert original.isdisjoint(live)
            restored = frozenset(live.keys() - payload - {audit})
            assert sum(live[key][1] for key in restored) == 40 * model.LIMB
        elif action in {"append_q10", "append_q2", "append_terminal_pair"}:
            assert original.isdisjoint(live) and restored.isdisjoint(live)
            expected = {"append_q10": 24, "append_q2": 4, "append_terminal_pair": 0}[action]
            assert sum(live[key][1] for key in payload) == expected * model.LIMB
            checkpoints.append((site.ssa, action))
        if site.stage != "commit_reply":
            assert audit in live
    assert not live
    assert checkpoints == [(phase, action) for phase in range(3)
                           for action in ("append_q10", "append_q2", "append_terminal_pair")]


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
    ("retire", "commit_reply"),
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
