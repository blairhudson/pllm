"""CPU oracles for the standalone RMS allocation fixture; no native execution."""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from examples.benchmarks import openfhe_q54_measurement_rms as rms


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


def test_native_rms_selector_observes_stock_calls_and_reports_aggregate_only():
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
    assert "partition=unmeasured" in fixture and "split_fit" not in fixture
    assert "rms_count < slots" in observer
    ordered = (
        "read_generated_q54_plan(provider, context)", "provider.eof() && !provider.bad()",
        "alloc::enable()", "multiply(7, 6, 6, 54", "retire(7)", "multiply(56, 44, 46, 49",
        "ModReduceInternalInPlace(product, 1)", "check_q54_rms_serial_drop(start, finish, step, tails)",
        "cover(product, expected)", "values[56] = std::move(product)", "retire(44)",
        "alloc::require_retired(alloc::Arm::rms)", "alloc::disable()",
    )
    at = 0
    for token in ordered:
        at = fixture.index(token, at) + len(token)
