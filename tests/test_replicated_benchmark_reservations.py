"""Model-free pricing and live transport/publisher reservation overlap."""
from contextlib import contextmanager
import json
from types import MethodType, SimpleNamespace

import pytest

from pllm import _native
from pllm.configuration import Deployment, ExecutionBudget, Experiment, Model
from pllm.deployment import resources
from pllm.profiles import PumaThreePartyCpu, resolve_runtime_composition
from pllm.protocols import PumaThreePartyDecoder
from pllm.runtime import benchmark_memory as memory
from pllm.runtime import replicated_source, replicated_transport
from pllm.runtime.replicated_protocol import REQUEST_MEMORY, STREAM_MEMORY, execution_binding


def _experiment(storage, transport="http"):
    return Experiment("reservation-floor", PumaThreePartyCpu(Model.path("/not-read/source"),
        linear=PumaThreePartyDecoder(weights="public", range_policy="checked",
            storage=storage, peer_transport=transport)), Deployment.local(root="/not-started"),
        ExecutionBudget(requests=1, max_input_tokens=2, max_new_tokens=2))


@pytest.mark.parametrize("payload", [12345, REQUEST_MEMORY, 3 * REQUEST_MEMORY])
@pytest.mark.parametrize("margin", [0, 25])
@pytest.mark.parametrize("storage,transport", [
    ("compact", "http"), ("expanded", "http"), ("expanded", "streams")])
def test_client_reservation_floor_before_slack_preserves_other_prices(
        monkeypatch, payload, margin, storage, transport):
    experiment = _experiment(storage, transport)
    stream = STREAM_MEMORY if transport == "streams" else 0
    contract = {
        "numeric_profile": resolve_runtime_composition(experiment.pipeline).numeric_profile,
        "execution": execution_binding(experiment),
        "weights": "public",
        "plan": {"config_digest": "a" * 64},
        "source_float32_bytes": 40,
        "execution_payload_estimate_bytes": payload,
        "peer_stream_workspace_bytes_per_worker": stream,
        "public_weight_snapshot_bytes_per_worker": 80,
        "public_weight_read_buffer_bytes": 65536,
    }
    encoded = json.dumps(contract).encode()
    calls = []

    def native_contract(actual, config, rows, outputs, source_pin, tokenizer_pin):
        assert Experiment.from_spec(json.loads(actual)).pipeline == experiment.pipeline
        assert json.loads(config) == {}
        assert (rows, outputs, source_pin, tokenizer_pin) == (2, 2, "0" * 64, "0" * 64)
        calls.append(actual)
        return encoded

    # Metadata double only: these regressions need no matching native build,
    # including when the checkout's installed extension predates this entry.
    monkeypatch.setattr(_native, "replicated_source_contract", native_contract, raising=False)
    monkeypatch.setattr(memory, "host_memory",
        lambda: pytest.fail("metadata estimate must not sample host or load model"))
    estimate = memory._replicated_memory({}, experiment.pipeline, 2, 2, 0, None, 17,
        margin, runtime_contract=encoded, experiment=experiment)
    geometry = memory.estimate_memory({}, experiment.pipeline, max_input_tokens=2,
        max_output_tokens=2, checkpoint_bytes=17, memory_safety_margin_percent=margin)
    assert len(calls) == 1
    assert geometry == estimate
    client_work = max(payload, REQUEST_MEMORY) + REQUEST_MEMORY if storage == "compact" else payload
    client = memory._slack(memory._PROCESS_BYTES + client_work + memory.RAW_PEAK_BYTES, margin)
    worker = memory._slack(memory._PROCESS_BYTES + payload + stream, margin)
    assert estimate["client_peak_bytes"] == client
    assert estimate["provider_peak_bytes"] == dict.fromkeys(
        ("worker_a", "worker_b", "worker_c"), worker)
    assert estimate["native_total_peak_bytes"] == client + 3 * worker
    components = estimate["components"]
    assert components["checkpoint_bytes"] == 17
    assert components["per_engine_compiled_disk_bytes"] == 80
    assert components["public_weight_read_buffer_bytes"] == 65536
    assert components["raw_client_bundle_bytes"] == 0
    if storage == "compact":
        assert components["client_request_reservation_floor_bytes"] == 2 * REQUEST_MEMORY
        assert "not RSS or extra native allocation" in components["client_request_reservation_floor_scope"]
        assert components["client_publisher_snapshot_disk_bytes"] == 200
    else:
        assert "client_request_reservation_floor_bytes" not in components
        assert "client_publisher_snapshot_disk_bytes" not in components
    if stream:
        assert components["peer_stream_workspace_bytes_per_worker"] == stream
    else:
        assert "peer_stream_workspace_bytes_per_worker" not in components


@pytest.mark.parametrize("weights", ["missing", "private", None])
@pytest.mark.parametrize("route", ["geometry", "bound"])
@pytest.mark.parametrize("storage", ["compact", "expanded"])
def test_only_compact_rejects_missing_or_nonpublic_contract_weights(
        monkeypatch, weights, route, storage):
    experiment = _experiment(storage)
    contract = {
        "numeric_profile": resolve_runtime_composition(experiment.pipeline).numeric_profile,
        "execution": execution_binding(experiment),
        "plan": {"config_digest": "a" * 64},
        "source_float32_bytes": 40,
        "execution_payload_estimate_bytes": 12345,
    }
    if weights != "missing":
        contract["weights"] = weights
    encoded = json.dumps(contract).encode()
    # This metadata-only double works even with an older installed extension.
    monkeypatch.setattr(_native, "replicated_source_contract", lambda *args: encoded, raising=False)

    def estimate():
        if route == "geometry":
            return memory.estimate_memory({}, experiment.pipeline,
                max_input_tokens=2, max_output_tokens=2)
        return memory._replicated_memory({}, experiment.pipeline, 2, 2, 0, None, 0,
            runtime_contract=encoded, experiment=experiment)

    if storage == "compact":
        with pytest.raises(memory.BenchmarkMemoryError,
                match="replicated source exceeds native admission") as caught:
            estimate()
        assert isinstance(caught.value.__cause__, ValueError)
        assert str(caught.value.__cause__) == "compact replicated memory requires public contract weights"
    else:
        # Do not strengthen expanded admission as part of this compact fix.
        result = estimate()
        assert result["client_peak_bytes"] == memory._slack(
            memory._PROCESS_BYTES + 12345 + memory.RAW_PEAK_BYTES)
        assert "client_request_reservation_floor_bytes" not in result["components"]
        assert "client_publisher_snapshot_disk_bytes" not in result["components"]
        assert result["components"]["per_engine_compiled_disk_bytes"] == 0


@pytest.mark.parametrize("storage", ["compact", "expanded"])
def test_real_transport_and_publisher_hold_reservations_through_native_retirement(
        monkeypatch, storage):
    """Real transport + publisher wrapper, fake peers/native factory, no model.

    Stop at first peer manifest after successful source publication. Both leases
    must still overlap at native close, not merely appear in a call-count spy.
    Expanded control has only the outer lease, including during native close.
    """
    experiment = _experiment(storage)
    capacity = resources._ClientCapacity()
    monkeypatch.setattr(resources, "_capacity", capacity)
    monkeypatch.setattr(capacity, "observe", lambda: SimpleNamespace(headroom_bytes=1 << 40))
    active = {}
    events = []
    expected = {"transport", "publisher"} if storage == "compact" else {"transport"}

    def snapshot(phase):
        events.append((phase, dict(active)))

    def reservation(label):
        @contextmanager
        def reserve(amount):
            assert amount == REQUEST_MEMORY
            assert label not in active
            active[label] = amount
            snapshot(label + "_enter")
            try:
                yield
            finally:
                snapshot(label + "_exit")
                del active[label]
        return reserve

    monkeypatch.setattr(replicated_transport, "reserve_incremental_memory", reservation("transport"))
    monkeypatch.setattr(replicated_source, "reserve_incremental_memory", reservation("publisher"))

    @contextmanager
    def disk(amount, *, directory):
        assert amount == 200 and directory == "/fake-native-snapshot"
        yield

    monkeypatch.setattr(replicated_source, "reserve_incremental_disk", disk)

    class NativeOwner:
        collection_disk_bytes = 200
        collection_disk_directory = "/fake-native-snapshot"
        shapes = ()

        def _compact_start(self):
            assert set(active) == expected

        def append(self, *args):
            pytest.fail("empty fake source must not append tensor values")

        def seal(self, ids):
            assert ids == b"\x02\0\0\0\x03\0\0\0"
            snapshot("seal")
            assert set(active) == expected
            return json.dumps({"session": [0] * 32,
                "execution": execution_binding(experiment)}).encode()

        def close(self):
            snapshot("native_close")
            assert set(active) == expected

    class NativeFactory:
        def __new__(cls, *args, **kwargs):
            assert storage == "expanded"
            assert set(active) == expected
            snapshot("factory")
            return NativeOwner()

        @staticmethod
        def _from_compact_source_request(*args):
            assert storage == "compact"
            assert set(active) == expected
            snapshot("factory")
            return NativeOwner()

    monkeypatch.setattr(replicated_source, "_native",
        SimpleNamespace(ReplicatedPublisher=NativeFactory))
    source = SimpleNamespace(experiment_bytes=experiment.canonical_bytes(), config_bytes=b"{}",
        source_lock_digest="a" * 64, contract={"weights": "public"},
        runtime_contract=lambda *args: None, _append_source=lambda *args: None)
    source.publisher = MethodType(replicated_source.ReplicatedSource.publisher, source)

    class StopAfterPublication(RuntimeError):
        pass

    class Peers:
        def start(self, *args, **kwargs):
            assert active == {"transport": REQUEST_MEMORY}

        def post(self, index, action, **kwargs):
            assert (index, action) == (0, "manifest")
            assert set(active) == expected
            snapshot("peer_manifest")
            raise StopAfterPublication("fake peer stops after publication")

        def close(self):
            assert active == {"transport": REQUEST_MEMORY}
            snapshot("peers_close")

        def audit(self):
            return {}

    class Attempt:
        def __init__(self):
            self.owner = SimpleNamespace(
                _new_compact_cleanup_scope=lambda attempt: resources.reserve_cleanup_slot())

        def __call__(self):
            return False

    monkeypatch.setattr(replicated_transport, "_Peers", Peers)
    with pytest.raises(StopAfterPublication, match="fake peer stops after publication"):
        replicated_transport.execute_request(experiment, source, [2, 3], 2, [], 1, Attempt())
    assert not active
    assert not capacity._cleanup
    phases = [phase for phase, _ in events]
    assert phases.index("factory") < phases.index("seal") < phases.index("native_close")
    assert phases.index("native_close") < phases.index("peers_close") < phases.index("transport_exit")
    if storage == "compact":
        assert phases.index("transport_enter") < phases.index("publisher_enter") < phases.index("factory")
        assert phases.index("native_close") < phases.index("publisher_exit") < phases.index("peers_close")
    assert max(sum(charges.values()) for _, charges in events) == len(expected) * REQUEST_MEMORY
