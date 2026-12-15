"""CPU oracles for the standalone RMS allocation fixture; no native execution."""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from examples.benchmarks import openfhe_q54_measurement_rms as rms
from examples.benchmarks import openfhe_q54_measurement_repack as repack
from examples.benchmarks import openfhe_q54_rms_allocations as upstream_allocations


NATIVE = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"


@pytest.fixture(scope="module")
def phases():
    return rms._inputs()


def test_rms_native_inventory_matches_each_pinned_generated_phase(phases):
    fixture = (NATIVE / "q54_parser_rms_allocations.inc").read_text()
    inventory = fixture.split("q54_rms_live_at56{{", 1)[1].split("}};", 1)[0]
    native = tuple(tuple(map(int, row)) for row in re.findall(r"\{(\d+), (\d+), (\d+)\}", inventory))
    assert len(native) == 12 and sum(2 * q for _, q, _ in native) == 1172
    assert rms.energy.parameters.public_profile().q[48] == (4398021869569, 22785833)
    for _, records, ledger, drops, limits in phases:
        assert records[6] == (1, 6, 6) and records[55] == (1, 44, 46)
        assert [o.ssa for o in ledger.owners if o.ssa < 7 <= o.last] == [6]
        assert tuple((o.ssa, o.after.towers, o.last)
                     for o in ledger.owners if o.ssa < 56 <= o.last) == native
        assert [o.ssa for o in ledger.owners if o.last == 56] == [44]
        square, product = ledger.owners[7], ledger.owners[56]
        assert (square.before.towers, square.after.towers, square.after.degree) == (54, 54, 2)
        assert (product.before.towers, product.after.towers, product.after.degree) == (49, 48, 1)
        assert [(e.edge, e.prime) for e in drops if e.ssa == 56] == [("output", 4398021869569)]
        assert limits == rms.Limits(296 * rms.MIB, 416 * rms.MIB, 1268 * rms.MIB)


def test_rms_product_transfer_preserves_generation_and_counts(phases):
    phase = phases[0]
    events = rms._events(*phase[1:4])
    tail0, tail1 = (e for e in events if e.site == rms.Site(56, "convolution") and e.kind == "pre_drop")
    body, = (e for e in events if e.site == rms.Site(56, "convolution") and e.kind == "product_pair")
    held44, = (e for e in events if e.site == rms.Site(44, "publish"))
    assert [e.size // rms.MIB for e in (tail0, tail1, body)] == [1, 1, 96]
    positions = [
        events.index(rms.Event(rms.Site(56, stage, component), action, backing.backing))
        for stage, component, action, backing in (
            ("drop", 0, "retire", tail0), ("drop", 1, "retire", tail1),
            ("publish", 0, "publish", body), ("last_use", 0, "retire", held44),
        )
    ]
    assert positions == sorted(set(positions))
    sites = dict(rms._replay(*phase).site_peaks)
    assert [sites[rms.Site(56, stage, component)].live // rms.MIB for stage, component in (
        ("convolution", 0), ("drop", 0), ("drop", 1), ("publish", 0), ("last_use", 0),
    )] == [1172, 1172, 1172, 1268, 1170]

    first, second, publish, last = positions
    for changed in (
        events[:first] + events[first + 1:],  # missing tail
        (*events[:second], replace(events[second], backing=tail0.backing), *events[second + 1:]),
        (*events[:publish], replace(events[publish], backing=tail1.backing), *events[publish + 1:]),
        (*events[:publish], events[last], events[publish], *events[last + 1:]),
    ):
        with pytest.raises(ValueError, match="backing lifetime/order"):
            rms._replay(*phase, supplied=changed)


def test_ssa56_centered_site_matches_generated_drop_ordinal_and_constants(phases):
    fixture = (NATIVE / "q54_parser_rms_allocations.inc").read_text()
    ordinal = int(re.search(r"q54_rms_ssa56_ordinal = (\d+);", fixture)[1])
    degree, prime, root = map(int, re.search(r"q54_rms_ssa56_divisor\{\s*(\d+), (\d+)ULL, (\d+),", fixture).groups())
    assert ordinal == 25 and degree == 131072
    public = rms.energy.parameters.public_profile()
    assert (prime, root) == public.q[48]
    assert pow(root, degree, prime) == prime - 1
    a49 = float.fromhex(re.search(r"q54_rms_a49 = (.*);", fixture)[1])
    a48 = float.fromhex(re.search(r"q54_rms_a48 = (.*);", fixture)[1])
    for phase, records, ledger, drops, _ in phases:
        drop = drops[ordinal]
        assert drop.identity == ("input_norm", phase, 56, "output", 56)
        assert [i for i, event in enumerate(drops) if event.ssa == 56] == [ordinal]
        assert records[55] == (1, 44, 46)
        before, after = ledger.owners[56].before, ledger.owners[56].after
        assert (before.towers, before.degree, 54 - before.towers) == (49, 2, 5)
        assert (after.towers, after.degree, 54 - after.towers) == (48, 1, 6)
        assert (drop.source, drop.divisor_towers, drop.prime, drop.target, drop.scalar, drop.trim) == (
            49, 49, prime, 48, None, (),
        )
        assert a49 == float(public.scale(49))
        assert a49 * a49 == float(before.nominal) == float(drop.metadata)
        assert a48 == float(after.nominal) == float(drop.divided_metadata) == a49 * a49 / prime


def test_native_rms_selector_observes_stock_calls_and_reports_partition_separately():
    parser = (NATIVE / "q54_parser_test.cpp").read_text()
    provider = (NATIVE / "provider_probe.cpp").read_text()
    fixture = (NATIVE / "q54_parser_rms_allocations.inc").read_text()
    observer = (NATIVE / "q54_parser_allocations.cpp").read_text()
    selector = "check_generated_q54_rms_allocations"
    assert f'argc == 3 && selector == "{selector}"' in parser
    assert selector not in provider
    assert fixture.count("q54_ssa15_public_keys(") == 1
    assert fixture.count("->EvalMult(") == 1
    assert fixture.count("->ModReduceInternalInPlace(") == 1
    measured_report, inferred_report = fixture.split('"Q54 RMS SSA%u %s partition=inferred', 1)
    assert "aggregate_scratch_charge_bytes=%zu" in measured_report
    assert "arithmetic_limb_peak_bytes=%zu hybrid_limb_peak_bytes=%zu" in inferred_report
    assert "measured_nonlimb_peak_bytes=%zu arithmetic_upper_bytes=%zu hybrid_upper_bytes=%zu" in inferred_report
    assert "arithmetic_upper_bytes +" not in fixture and "hybrid_upper_bytes +" not in fixture
    assert "rms_count < slots" in observer
    ordered = (
        "read_generated_q54_plan(provider, context)", "provider.eof() && !provider.bad()",
        "alloc::enable()", "import_finished = alloc::rms_mark()", "multiply(7, 6, 6, 54", "retire(7)",
        "multiply(56, 44, 46, 49", "cover(product, product_ids)", "start = alloc::rms_mark()",
        "alloc::start_step(alloc::Phase::stock)", "before_observer = alloc::event()",
        "fit = q54_check_rms_ssa56_centered(", "after_observer = alloc::event()",
        'require(fit && before_observer == after_observer, "Q54 RMS centered pair refused")',
        "ModReduceInternalInPlace(product, 1)", "step = alloc::end_step()", "finish = alloc::event()",
        "check_q54_rms_serial_drop(start, finish, step, tails)", "reduced_ids = q54_endpoint_ids(product)",
        "cover(product, reduced_ids)", "check_q54_rms_partition({import_finished, start, finish}, step, reduced_ids,",
        "product_sample.resident_limb_bytes, RmsCapControl::Hybrid,",
        "[&raw = product_ids]", "replay_drop(journal, window, measurement, raw, output)",
        "values[56] = std::move(product)", "retire(44)",
        "alloc::require_retired(alloc::Arm::rms)", "alloc::disable()",
    )
    at = 0
    for token in ordered:
        at = fixture.index(token, at) + len(token)


def test_partition_replay_binds_real_multiply_evidence_and_negative_controls():
    fixture = (NATIVE / "q54_parser_rms_allocations.inc").read_text()
    multiply = fixture.split("const auto multiply =", 1)[1].split("admit(6, 54)", 1)[0]
    ordered = (
        "cover()", "start = alloc::rms_mark()", "alloc::start_step(alloc::Phase::stock)", "->EvalMult(",
        "step = alloc::end_step()", "finish = alloc::event()", "ids = q54_endpoint_ids(product, true, start)",
        "cover(product, ids)", "ssa == 7 ? RmsCapControl::Arithmetic : RmsCapControl::None",
        "check_q54_rms_partition({import_finished, start, finish}, step, ids, resident, cap_control",
        "replay_evalmult(journal, window, measurement, output, q)", "std::make_tuple(std::move(product), sample, ids)",
    )
    at = 0
    for token in ordered:
        at = multiply.index(token, at) + len(token)
    validation = fixture.split("Q54RmsSample check_q54_rms_partition(", 1)[1].split("void check_q54_rms_allocations(", 1)[0]
    for statement in (
        "journal = alloc::rms_lifetimes()",
        "window.import_finished < window.start",
        "bounds.has_value()",
        "bounds->observed_aggregate_scratch_bytes == step.peak - resident",
        "bounds->fits()",
        "duplicate[1][0] = duplicate[0][0]",
        "std::swap(reordered[0][0], reordered[0][1])",
        "--wrong_births.limb_births",
        "overlapping{window.start + 1, window.start, window.finish}",
        "arithmetic_cap - bounds->arithmetic_upper_bytes",
        "shared_cap - bounds->hybrid_upper_bytes",
        "target_headroom < other_headroom",
        "extra_metadata = target_headroom + 1",
        "inflated.peak += extra_metadata",
        "inflated.rms_nonlimb_peak_bytes += extra_metadata",
        "over_cap && !over_cap->fits()",
        "(over_cap->arithmetic_upper_bytes > rms_partition::arithmetic_cap) == arithmetic",
        "(over_cap->hybrid_upper_bytes > rms_partition::shared_cap) == !arithmetic",
    ):
        assert statement in validation


def test_rms_centered_borrow_shares_arena_and_reuses_precharged_budget():
    parser = (NATIVE / "q54_parser_test.cpp").read_text()
    fixture = (NATIVE / "q54_parser_rms_allocations.inc").read_text()
    allocation = (NATIVE / "q54_parser_allocations.h").read_text()
    assert parser.count("static odd_root::Arena arena") == 1
    assert "auto& arena = q54_centered_arena()" in parser and "auto& arena = q54_centered_arena()" in fixture
    assert "rms_fixed_bytes = observer_bytes + arena_bytes + 73 * (4 + 16)" in allocation
    assert "odd_root::payload_bytes + odd_root::overhead_budget == alloc::observer_bytes" in fixture
    pair = parser.split("bool q54_check_centered_pair(", 1)[1].split("void check_q54_odd_root_bound(", 1)[0]
    assert pair.index("c0 = scan(0)") < pair.index("c1 = scan(1)") < pair.index("return c0 && c1")
    assert "const NativePoly& tail = poly.GetElementAtIndex(48)" in fixture
    assert "const auto& words = tail.GetValues()" in fixture
    assert "q54_rms_ssa56_multiplier = 1" in fixture
    assert "tails == RmsTails{product_ids[0][48], product_ids[1][48]}" in fixture
    assert "alloc::limb_id(std::addressof(limb.GetValues()[0]), true) != product_ids[component][i]" in fixture
    assert "arena.cleared()" in fixture


def test_upstream_qkv_baby_publishes_successor_before_moving_predecessor_to_drop():
    fixture = (NATIVE / "q54_parser_upstream_allocations.inc").read_text()
    baby = fixture.split('run.rotate("qkv_baby_rotate", 46, 4, run.owner(7), next, false);', 1)[1]
    baby = baby.split("\n    }", 1)[0]
    # Publication covers resident slots only. The Q46 predecessor must still
    # be in slot 7, then enter the drop as scratch while slot 6 stays resident.
    assert baby.index("run.publish(next, 6);") < baby.index("auto raw = std::move(run.owner(7));")
    assert baby.index("auto raw = std::move(run.owner(7));") < baby.index(
        'run.drop("qkv_baby_drop", 46, raw, true);'
    ) < baby.index("run.publish(raw, 7);")


@pytest.fixture(scope="module")
def raw_prefix_events():
    return repack.generated_events(raw_prefix=True)


def test_raw_prefix_window_census_matches_native_live_overlaps(raw_prefix_events):
    windows = upstream_allocations.raw_prefix_windows(raw_prefix_events)
    for phase, result in enumerate(repack.replay(raw_prefix=True)):
        by_stage = {}
        for row in windows:
            if row.site.ssa == phase:
                by_stage.setdefault(row.site.stage, []).append(row)

        def row(stage):
            only, = by_stage[stage]
            return only

        def limbs(stage):
            window = row(stage)
            return window.entering_limbs, window.peak_limbs, window.closing_limbs

        assert result.split_fits
        assert ("restore_publish" in by_stage) == (phase > 0)
        if phase:
            assert limbs("restore_publish") == (448, 448, 448)
            assert limbs("key_append_raw") == (448, 448, 360)
            assert limbs("value_append_raw") == (360, 360, 310)
        assert limbs("score_clone") == (310, 398, 398)
        assert [w.peak_limbs for w in by_stage["score_drop"]] == [398, 397]
        assert [w.closing_limbs for w in by_stage["score_drop"]] == [397, 396]
        assert limbs("value_clone") == (396, 446, 446)
        assert [w.peak_limbs for w in by_stage["value_prefix_drop"]] == [446, 445]
        assert [w.closing_limbs for w in by_stage["value_prefix_drop"]] == [445, 444]
        assert {w.site.state for w in by_stage["score_drop"]} == {(44, 2)}
        assert {w.site.state for w in by_stage["value_prefix_drop"]} == {(25, 2)}
        assert {w.site.prime for w in by_stage["value_prefix_drop"]} == {
            repack.measurement.public_profile().q[24][0],
        }
        assert ("seal_once" in by_stage) == (phase < len(repack.U.TWO_DECODE_SHAPES) - 1)
        if "seal_once" in by_stage:
            assert limbs("seal_once") == (444, 444, 444)
        assert limbs("retire_raw_key") == (444, 444, 356)
        assert limbs("retire_raw_value") == (356, 356, 306)
        assert limbs("attention_entry") == (306, 306, 306)
        assert row("attention_entry").site.state == (43, 43, 43, 24)
        assert all((w.entering_limbs, w.peak_limbs, w.closing_limbs, w.key_import_peak_bytes)
                   == (306, 306, 306, 296 * repack.LIMB) for w in by_stage["attention_keys_import"])
        assert result.spool_peak == 138 * repack.LIMB + 16


def test_raw_prefix_analysis_refuses_old_value_and_early_key_import(raw_prefix_events):
    restore = next(i for i, e in enumerate(raw_prefix_events)
                   if e.site.stage == "restore_value_decode")
    import_birth = next(i for i, e in enumerate(raw_prefix_events)
                        if e.site.stage == "attention_keys_import" and e.kind == "key_import")
    premature = next(i for i, e in enumerate(raw_prefix_events) if e.site.stage == "retire_raw_value")
    for events in (
        repack.generated_events(),
        (*raw_prefix_events[:restore],
         replace(raw_prefix_events[restore], site=replace(raw_prefix_events[restore].site, state=(24, 1))),
         *raw_prefix_events[restore + 1:]),
        (*raw_prefix_events[:premature], raw_prefix_events[import_birth],
         *raw_prefix_events[premature:import_birth], *raw_prefix_events[import_birth + 1:]),
    ):
        with pytest.raises(ValueError, match="repack owner, operation, or custody order"):
            upstream_allocations.raw_prefix_windows(events)


def test_native_raw_prefix_selector_observes_real_custody_and_exclusive_import():
    parser = (NATIVE / "q54_parser_test.cpp").read_text()
    provider = (NATIVE / "provider_probe.cpp").read_text()
    fixture = (NATIVE / "q54_parser_upstream_allocations.inc").read_text()
    selector = "check_generated_q54_raw_prefix_allocations"
    assert f'argc == 2 && selector == "{selector}"' in parser and selector not in provider
    prefix = fixture.split("void check_q54_raw_prefix_allocations(", 1)[1]
    tokens = (
        "run.restore(*sealed", 'run.add("key_append_raw"', 'run.add("value_append_raw"',
        'run.clone("score_clone"', 'run.drop("score_drop"', 'run.clone("value_clone"',
        'run.drop("value_prefix_drop"', "run.seal(*sealed", "run.retire(run.owner(4))",
        "run.retire(run.owner(5))", "run.import_attention_key", "alloc::require_retired(alloc::Arm::rms)",
    )
    offset = 0
    for token in tokens:
        offset = prefix.index(token, offset) + len(token)
    assert "slot.take_raw_kv(binding)" in fixture
    assert "slot.seal_raw_kv(owners_.at(key), owners_.at(value))" in fixture
    assert "pllm::openfhe::read_eval_key(wire, context_, tag_)" in fixture
    assert "last_window.finish < retire_start && retired < window.events.start" in fixture
    assert "window.events.finish < death && death < ready" in fixture
    assert "bounds->arithmetic_upper_bytes <= rms_partition::arithmetic_cap" in fixture
    assert "bounds->hybrid_limb_peak_bytes == rms_partition::shared_cap" in fixture
