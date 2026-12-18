from itertools import product

import pytest

from scripts.probe_latency_aware_compiler import (
    ONE_WAY,
    Choice,
    Timeline,
    check_wan,
    compare,
    conveyor_choice,
    maverick,
    read_report,
    placement,
    select,
)


def transfer_time(edges, *, dependent=False):
    trace = Timeline()
    parents = ()
    for path in edges:
        step = trace.add(parents, size=5_000_000, path=path)
        if dependent:
            parents = (step,)
    return trace.elapsed()


def test_party_upload_is_shared_but_opposite_directions_are_independent():
    assert transfer_time([("a", "b"), ("a", "c")]) == pytest.approx(2 + ONE_WAY)
    assert transfer_time([("a", "b"), ("b", "a")]) == pytest.approx(1 + ONE_WAY)


def test_shared_download_redistributes_capacity_when_a_flow_finishes():
    trace = Timeline()
    # Three individually upload-limited senders compete at C's 12.5 MB/s.
    for left, size in (("a", 2_500_000), ("b", 5_000_000), ("d", 5_000_000)):
        trace.add(size=size, path=(left, "c"))
    # First finishes after .6s, other senders finish .5s later at 5 MB/s each.
    assert trace.elapsed() == pytest.approx(1.1 + ONE_WAY)


def test_relay_propagation_and_charged_setup_are_on_the_critical_path():
    route = ("a", "relay", "b")
    assert transfer_time([route, route[::-1]], dependent=True) == pytest.approx(2 + 4 * ONE_WAY)
    trace = Timeline()
    setup = trace.add(seconds=0.5)
    trace.add((setup,), size=5_000_000, path=route)
    trace.add(seconds=0.75)  # Unrelated work finishes while the critical path runs.
    assert trace.elapsed() == pytest.approx(1.5 + 2 * ONE_WAY)
    assert Timeline().elapsed() == 0


def test_fifo_serialization_does_not_charge_second_propagation_to_same_stream():
    trace = Timeline()
    serialized, first = trace.stream((), size=5_000_000, path=("a", "b"), wan=True)
    _, second = trace.stream((serialized,), size=5_000_000, path=("a", "b"), wan=True)
    trace.add((first, second), seconds=0.2)
    assert trace.elapsed() == pytest.approx(2.2 + ONE_WAY)


def test_exhaustive_tiny_grid_and_rejects_numeric_trust_and_resource_mismatches():
    candidates = []
    for route, width in product(("direct", "relay", "colluding"), (1, 2, 3)):
        trace = Timeline()
        setup = trace.add(seconds=0.1)
        path = ("a", "r", "b") if route == "relay" else ("a", "b")
        for _ in range(6 // width):
            setup = trace.add((setup,), size=500, path=path)
            setup = trace.add((setup,), size=500, path=path[::-1])
        candidates.append(Choice(f"{route}/{width}", trace, 6000 * (len(path) - 1), 100 * width,
                                 "q24", route))
    candidates.append(Choice("plaintext", Timeline(), 0, 0, "float", "direct"))
    result = select(candidates, fixed="direct/1", cap=200, contract="q24", allowed_trust={"direct", "relay"})
    expected = {
        f"{route}/{width}": 0.1 + (6 // width) * 2 * (hop_count * ONE_WAY + 500 / 5e6)
        for (route, hop_count), width in product((("direct", 1), ("relay", 2)), (1, 2))
    }
    assert {name: row["estimate_seconds"] for name, row in result["choices"].items()} == pytest.approx(expected)
    assert result["selected"] == {"latency": min(expected, key=expected.get),
                                  "fixed": "direct/1", "byte_only": "direct/1"}
    assert result["rejected"] == {
        "direct/3": "resource cap exceeded",
        "relay/3": "resource cap exceeded",
        **{f"colluding/{width}": "topology outside experiment trust contract" for width in (1, 2, 3)},
        "plaintext": "numeric or execution contract mismatch",
    }
    with pytest.raises(ValueError, match="fixed control is not admissible"):
        select(candidates, fixed="plaintext", cap=200, contract="q24", allowed_trust={"direct", "relay"})


def test_composition_resolves_ownership_and_refuses_unknown_semantic_region():
    from pllm import Model

    retained = read_report(placement.ARTIFACT)["retained_inputs"]
    model = Model.hf(placement.MODEL, revision=placement.REVISION)
    candidate = {"name": "invalid", "roles": ["no_such_semantic_region"], "prefix_layers": 0}
    with pytest.raises(ValueError, match="role|placement"):
        placement.verify_schedule(retained["config"], candidate, model)


def test_pipeline_byte_credits_and_phase_barriers_bound_depth():
    phases = maverick.schedule(8, 2)
    cap = phases[-1][-1].wire_bytes
    serial = conveyor_choice(phases, 1, cap, (0, 0, 0), wan=True)
    constrained = conveyor_choice(phases, 4, cap, (0, 0, 0), wan=True)
    assert constrained.trace.elapsed() == pytest.approx(serial.trace.elapsed())
    wide = conveyor_choice(phases, 4, 4 * cap, (0, 0, 0), wan=True)
    assert wide.bytes == serial.bytes
    assert 4 * ONE_WAY < wide.trace.elapsed() < serial.trace.elapsed()
    with pytest.raises(ValueError, match="single frame pair"):
        conveyor_choice(phases, 4, cap - 1, (0, 0, 0), wan=True)


def test_unshaped_or_different_rate_evidence_cannot_be_compared_as_wan():
    from scripts.probe_latency_aware_compiler import BENCHMARK_WAN, WAN_DELAY

    snapshot = {"backend": "native-shared-tcp-pacer", "enforced": True,
                "conditions": BENCHMARK_WAN.to_spec(), "link_conditions": WAN_DELAY.to_spec()}
    check_wan(snapshot)
    snapshot["conditions"]["upload_mbps"] = 39
    with pytest.raises(ValueError, match="shared 100/40"):
        check_wan(snapshot)
    with pytest.raises(ValueError, match="cover every admissible arm"):
        compare({"choices": {"fixed": {}, "candidate": {}}}, {"candidate": 1})
