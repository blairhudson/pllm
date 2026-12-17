from contextlib import ExitStack
import socket

import pytest

from examples.benchmarks.qwen_sigma_masked_projection import (
    round_batch_network,
    round_batch_traffic,
    validate_round_batch_report,
)
from pllm.deployment import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN


@pytest.mark.parametrize(
    ("rows", "lanes", "sizes", "exchanges", "waits"),
    [(7, 513, [19, 2], 231, 22), (1, 4864, [19], 209, 11)],
    ids=["prefill-cross-row-tail", "decode"],
)
def test_trained_probe_requires_requested_batch_and_observed_waits(
    rows, lanes, sizes, exchanges, waits
):
    report = {
        "execution": "local_separate_process_round_batch",
        "projection_batch_width": 19,
        "projection_batch_sizes": sizes,
        "projection_logical_exchanges": exchanges,
        "projection_sequential_waits": waits,
        "peer_rounds": waits + 1,
    }
    validate_round_batch_report(report, 19, rows, lanes)
    for field, incorrect in (
        ("projection_batch_width", 8),
        ("projection_batch_sizes", [sum(sizes) - 1, 1]),
        ("projection_logical_exchanges", waits),
        ("projection_sequential_waits", exchanges),
        ("peer_rounds", waits),
    ):
        with pytest.raises(RuntimeError, match="unexpected projection schedule or observed waits"):
            validate_round_batch_report({**report, field: incorrect}, 19, rows, lanes)


@pytest.mark.parametrize("topology", ["direct", "relay"])
def test_projection_bridges_all_role_streams_with_one_shared_party_profile(topology):
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.create_server(("127.0.0.1", 0)))
                     for _ in range(3)]
        targets = tuple(listener.getsockname()[1] for listener in listeners)
        ports, network = stack.enter_context(round_batch_network(topology, targets))
        pairs = []
        for port, listener in zip(ports, listeners, strict=True):
            listener.settimeout(3)
            outbound = stack.enter_context(socket.create_connection(("127.0.0.1", port), timeout=3))
            inbound = stack.enter_context(listener.accept()[0])
            inbound.settimeout(3)
            pairs.append((outbound, inbound))
        # Both client upload flows and the peer flow are active together.
        for (outbound, _), size in zip(pairs, (10, 12, 14), strict=True):
            outbound.sendall(b"a" * size)
        for (_, inbound), size in zip(pairs, (10, 12, 14), strict=True):
            with inbound.makefile("rb") as received:
                assert received.read(size) == b"a" * size
            inbound.sendall(b"b")
        for outbound, _ in pairs:
            assert outbound.recv(1) == b"b"
        snapshot = network.snapshot()

    assert snapshot["conditions"] == BENCHMARK_WAN.to_spec()
    assert snapshot["link_conditions"] == LinkConditions(latency_ms=15).to_spec()
    assert snapshot["parties"]["client"] == {
        "upload": {"bytes_per_second": 5_000_000, "admitted_bytes": 22},
        "download": {"bytes_per_second": 12_500_000, "admitted_bytes": 2},
    }
    peer_path = (("evaluator-0", "relay", "evaluator-1") if topology == "relay"
                 else ("evaluator-0", "evaluator-1"))
    for left, right in zip(peer_path, peer_path[1:]):
        assert snapshot["directed_stream_bytes"][f"{left}->{right}"] == 14
        assert snapshot["directed_stream_bytes"][f"{right}->{left}"] == 1
    assert snapshot["total_stream_bytes"] == 24 + 15 * (len(peer_path) - 1)


def test_projection_traffic_charges_fresh_keys_and_second_relay_hop():
    report = {"bytes": {
        "setup_geometry_session_and_public_weights": 10,
        "dealer_material": 40,
        "dealer_projection_correction": 30,
        "masked_client_inputs": 20,
        "projected_client_outputs": 8,
        "peer_projection_frames": 200,
        "peer_publish_ack": 2,
        "telemetry": 4,
    }}
    paths = {
        "client->evaluator-0": 45,
        "client->evaluator-1": 55,
        "evaluator-0->client": 6,
        "evaluator-1->client": 6,
        "evaluator-0->relay": 101,
        "relay->evaluator-0": 101,
        "relay->evaluator-1": 101,
        "evaluator-1->relay": 101,
    }
    report["wan_measurement"] = {
        "conditions": BENCHMARK_WAN.to_spec(),
        "link_conditions": LinkConditions(latency_ms=15).to_spec(),
        "enforced": True,
        "directed_stream_bytes": paths,
        "client_stream_bytes": 112,
        "total_stream_bytes": 516,
    }
    traffic = round_batch_traffic(report, "relay")
    assert traffic["fresh_key_delivery_bytes"] == 40
    assert traffic["fresh_projection_correction_bytes"] == 30
    assert traffic["client_link_bytes"] == 112
    assert traffic["all_link_bytes"] == 516
    assert traffic["online_only_payload_bytes_excluding_setup_keys_corrections_and_telemetry"] == {
        "all_link": 432, "client": 28,
    }
    paths["relay->evaluator-1"] -= 1
    with pytest.raises(RuntimeError, match="shaped per-edge bytes differ"):
        round_batch_traffic(report, "relay")
