"""Source qualification and ordinary launcher ordering, with explicit native doubles.

No checkpoint tensors, material tapes, children, or network servers are created.
"""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace as NS

import pytest

from pllm import Deployment, ExecutionBudget, Experiment, Model
from pllm.profiles import FuseFssSourceCpu, MaskedLinearCpu
from pllm.runtime import benchmark_memory as memory, fss_source, servers
from test_fss_benchmark import metadata_price

GiB = 1 << 30
PROFILE = "fusefss.dense-rope-ring50-q12.v1"


@pytest.fixture
def setup(tmp_path, monkeypatch, request):
    from pllm import _native
    from pllm.deployment import resources
    from pllm.model_loader import expected_model_id

    experiment = Experiment("qualification-double", FuseFssSourceCpu(
        Model.path(str(tmp_path / "source")), numeric_profile=PROFILE, capacity="decoder"),
        Deployment.local(root=str(tmp_path / "roles")), ExecutionBudget(2, 2, 3))
    if getattr(request, "param", "legacy") == "selected":
        from test_fss_source import selected_experiment
        selected = selected_experiment(tmp_path / "source", rows=2, outputs=3)
        experiment = replace(experiment, pipeline=selected.pipeline)
    monkeypatch.setattr(Experiment, "resolve", lambda self: NS(model=expected_model_id(self.pipeline.model)))
    contract = {"schema_version": "pllm.fss.sdk-contract.v1", "runtime_kind": "fss",
        "capacity": "decoder", "numeric_profile": PROFILE, "ring_bits": 50, "fractional_bits": 12,
        "input_rows": 2, "output_tokens": 3, "vocabulary": 7, "width": 8,
        "plan": {"config_digest": "a" * 64}, "source_float32_bytes": GiB,
        "source_q12_value_bytes": 2 * GiB, "source_disk_bytes": 2 * GiB,
        "source_resident_bound_bytes": 8 << 20,
        "admission": {"source_minimum_owner_bytes": 1024, "numeric": "not_performed", "program_resources": None}}
    source = fss_source.FrozenFssSource(experiment.pipeline.model, tmp_path,
        experiment.canonical_bytes(), b'{"model_type":"qwen2"}', b'{"model_type":"qwen2"}',
        json.dumps(contract).encode(), "1" * 64, "2" * 64, "3" * 64,
        b"{}", b"{}", b"{}", (), ())
    pins = source.snapshot_pins
    state = NS(experiment=experiment, source=source, events=[], leases={}, loaded=None, topology=None,
        free=20 * GiB, fail_import=False, fail_price=False, fail_spawn=False, fail_stop=False,
        on_price=None, after_close=None, fail_graph_reservation=False,
        import_error=ValueError("native numeric/range rejection"),
        price_error=ValueError("native transport rejection"),
        reservation_error=ValueError("disk capacity changed before graph reservation"),
        spawn_error=ValueError("child creation failed"))

    def runtime_contract(self, exp, rows, outputs):
        assert self is source
        assert exp.canonical_bytes() == experiment.canonical_bytes()
        assert (rows, outputs) == (2, 3)
        return source.contract_bytes
    monkeypatch.setattr(fss_source.FrozenFssSource, "runtime_contract", runtime_contract)

    def resolve(exp, *, lifecycle=None, on_failure=None):
        assert exp is experiment
        if lifecycle is not None or on_failure is not None:
            assert callable(lifecycle) and callable(on_failure)
        state.events.append("source.metadata")
        return source
    monkeypatch.setattr(fss_source, "resolve_client_source", resolve)
    monkeypatch.setattr(memory, "host_memory", lambda: memory.HostMemory(24 * GiB, 20 * GiB, 0, state.free))
    monkeypatch.setattr("shutil.disk_usage", lambda path: NS(total=512 * GiB, free=state.free))
    capacity = resources._ClientCapacity()
    monkeypatch.setattr(resources, "_capacity", capacity)
    monkeypatch.setattr(capacity, "observe", lambda: NS(
        headroom_bytes=20 * GiB - sum(capacity._owners.values())))

    @contextmanager
    def reserve(kind, amount):
        assert type(amount) is int and amount > 0
        phase = "graph" if state.loaded is not None and state.loaded._closed else "qualification"
        label = f"{phase}.{kind}"
        if state.fail_graph_reservation and label == "graph.disk":
            raise state.reservation_error
        state.events.append(label + ".enter")
        assert label not in state.leases
        state.leases[label] = amount
        try:
            yield NS(clear_backing=lambda: None)
        finally:
            state.events.append(label + ".exit")
            del state.leases[label]

    monkeypatch.setattr(resources, "reserve_incremental_memory", lambda amount: reserve("memory", amount))
    def disk(amount, *, directory, minimum_free_bytes):
        assert directory.is_dir() and minimum_free_bytes == 2 * GiB
        return reserve("disk", amount)
    monkeypatch.setattr(resources, "reserve_incremental_disk", disk)

    manifest = {"schema": "pllm.fss.channel.program.v1", "contract": hashlib.sha256(source.contract_bytes).hexdigest(),
        "program": "4" * 64, "source": "5" * 64, "input_digest": "6" * 64}
    pricing = {"schema": "pllm.fss.program_transport_admission.v1", "capacity": "decoder",
        "scope": "program-pricing-not-request-admission", "numeric_profile": PROFILE,
        "contract_digest": manifest["contract"], "program_digest": manifest["program"],
        "source_digest": manifest["source"], "input_digest": manifest["input_digest"],
        "initial_tokens": 2, "selections": 3, "vocabulary": 7, "largest_packet_bytes": 512,
        "cumulative_packet_bytes_per_party_bound": 5000 * 512, "combined_reservation_bytes": 2048,
        "client_peak_bytes": 128, "peer_frame_bytes_bound": 1024, "kernels": 5000,
        "primitive_requests_per_party": 5000, "callback_metadata_bytes_bound": 1024,
        "input_frame_bytes": 128, "output_frame_bytes": 128, "guard_disk_bytes": 8192,
        "guard_reservation_bytes": 1024}
    program_metadata = {"schema": "pllm.fss.program_resources.v1", "program_digest": manifest["program"],
        "source_digest": manifest["source"], "original_input_digest": manifest["input_digest"],
        "numeric_profile": PROFILE, "initial_tokens": 2, "selections": 3, "vocabulary": 7}

    def load(exp, *, expected_pins, source, cancelled, lifecycle=None, on_failure=None, _custody=None):
        assert exp is experiment and source is state.source and expected_pins == pins
        if lifecycle is not None or on_failure is not None:
            assert callable(lifecycle) and callable(on_failure)
            assert _custody is not None
        assert not cancelled()
        assert state.leases == {"qualification.memory": metadata_price(), "qualification.disk": 2 * GiB}
        assert state.topology.memory_admission["estimate"]["native_total_peak_bytes"] > 384 << 20
        state.events.append("source.import")
        if state.fail_import:
            raise state.import_error
        def close():
            assert set(state.leases) == {"qualification.memory", "qualification.disk"}
            state.events.append("source.close")
            if state.after_close is not None:
                state.after_close()
        owner = NS(close=close, metadata=lambda: json.dumps(program_metadata).encode())
        state.loaded = fss_source.LoadedFssSource(source, source.contract_bytes, owner,
                                                 json.dumps(manifest).encode(), b"{}")
        if _custody is not None:
            assert _custody.source is source and _custody.pins == pins
            _custody.begin()
            _custody.acquired(3, state.loaded)
        return state.loaded
    monkeypatch.setattr(fss_source, "load_role_source", load)

    def native_price(program, raw):
        assert program is state.loaded.native_program and not state.loaded._closed
        assert raw == source.contract_bytes
        state.events.append("source.price")
        if state.fail_price:
            raise state.price_error
        if state.on_price is not None:
            state.on_price()
        return json.dumps(pricing).encode()
    monkeypatch.setattr(_native, "fss_transport_admission", native_price, raising=False)

    def spawn(self, role, command):
        assert state.loaded._closed and self._source_pins == pins
        assert set(state.leases) == {"graph.memory", "graph.disk"}
        assert self.memory_admission["admitted"] and self.memory_admission["full_topology_admitted"]
        state.events.append("spawn." + role)
        if state.fail_spawn:
            raise state.spawn_error
        proc = NS(dead=False, pid=100 + len(self._processes))
        proc.poll = lambda: 0 if proc.dead else None
        self._processes[role] = proc
        return proc
    monkeypatch.setattr(servers.LocalTopology, "_spawn", spawn)
    monkeypatch.setattr(servers.LocalTopology, "_wait", lambda *args: None)
    monkeypatch.setattr(servers.LocalTopology, "_free_port", staticmethod(lambda excluded: 18000 + len(excluded)))
    def stop(processes, *, _owners=(), _observe=None):
        state.events.append("children.stop")
        if state.fail_stop:
            raise ValueError("child failed to retire")
        assert not tuple(_owners)
        for proc in processes:
            proc.dead = True
    monkeypatch.setattr(servers.LocalTopology, "_stop_all", staticmethod(stop))
    yield state
    assert not capacity._cleanup and not capacity._owners


def build(state, **kwargs):
    state.topology = servers.build_roles(state.experiment, **kwargs)
    return state.topology


def test_qualification_price_funds_full_frozen_15_1_envelope_without_reresolve(setup, monkeypatch):
    state = setup
    exp = state.experiment.with_params(budget__max_input_tokens=15, budget__max_new_tokens=1)
    contract = {**state.source.contract, "input_rows": 15, "output_tokens": 1}
    frozen = replace(state.source, experiment_bytes=exp.canonical_bytes(),
                     contract_bytes=json.dumps(contract).encode())
    calls = []
    original = memory._fss_memory

    def price(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(memory, "_fss_memory", price)
    monkeypatch.setattr(fss_source, "resolve_client_source", lambda *a, **k: pytest.fail("fresh resolve"))
    result = servers._fss_qualification_price(exp, frozen, frozen.snapshot_pins, 70001, 25)
    assert calls[0][0][2:4] == (15, 1)
    assert calls[0][1]["contract"] == contract
    assert calls[0][1]["source_pins"] == frozen.snapshot_pins
    assert calls[0][1]["_qualification_control_bytes"] == 70001
    estimate, raw, other, p, disk = result
    assert p == metadata_price() and p <= raw
    assert estimate["client_peak_bytes"] == ((raw + 70001) * 125 + 99) // 100
    assert estimate["native_total_peak_bytes"] == estimate["client_peak_bytes"] + other
    assert disk == contract["source_disk_bytes"]
    with pytest.raises(fss_source.FssSourceError, match="exact admitted Experiment"):
        servers._fss_qualification_price(state.experiment, frozen, frozen.snapshot_pins, 0, 25)
    with pytest.raises(fss_source.FssSourceError, match="pins differ"):
        servers._fss_qualification_price(exp, frozen, {}, 0, 25)
    assert len(calls) == 1  # Binding refusals precede any quote/productive import.


@pytest.mark.parametrize("authority", ["missing", "scalars", "full_shaped", "wrapper_double", "unrelated",
                                       "closed", "unknown_native_close"])
def test_descriptive_or_unknown_owner_never_supplies_imported_pricing(setup, monkeypatch, authority):
    from pllm import _native
    from pllm.runtime import benchmark_delegated

    def forbidden(*args, **kwargs):
        pytest.fail("invalid owner must precede resolution, import, pricing, metadata and host probes")

    imported = {"extent": "complete", "resources": {"work": 3}, "execution_admitted": False}
    if authority == "missing":
        imported = {}
    elif authority == "full_shaped":
        imported = {"source": setup.source, "contract_bytes": setup.source.contract_bytes,
            "native_program": NS(metadata=forbidden, close=forbidden), "manifest_bytes": b"{}",
            "_rotary_source_bytes": b"{}", "_closed": False, "_close_unknown": False,
            "extent": "complete", "resources": setup.source.contract["admission"], "execution_admitted": False}
    elif authority == "wrapper_double":
        imported = NS(source=setup.source, contract_bytes=setup.source.contract_bytes,
            native_program=NS(metadata=forbidden, close=forbidden), manifest_bytes=b"{}",
            _rotary_source_bytes=b"{}", _closed=False, _close_unknown=False)
    elif authority == "unrelated":
        imported = object()
    elif authority == "closed":
        imported = fss_source.LoadedFssSource(setup.source, setup.source.contract_bytes,
                                            NS(close=lambda: None, metadata=forbidden), b"{}", b"{}")
        imported.close()
        assert imported._closed and not imported._close_unknown
    elif authority == "unknown_native_close":
        def failed_close():
            raise ValueError("consumed native")

        imported = fss_source.LoadedFssSource(setup.source, setup.source.contract_bytes,
                                            NS(close=failed_close, metadata=forbidden), b"{}", b"{}")
        with pytest.raises(ValueError, match="consumed native"):
            imported.close()
        assert not imported._closed and imported._close_unknown
    monkeypatch.setattr(Experiment, "resolve", forbidden)
    monkeypatch.setattr(fss_source, "resolve_client_source", forbidden)
    monkeypatch.setattr(fss_source, "load_role_source", forbidden)
    monkeypatch.setattr(fss_source.FrozenFssSource, "runtime_contract", forbidden)
    monkeypatch.setattr(benchmark_delegated, "inspect_fss_imported", forbidden)
    monkeypatch.setattr(_native, "fss_transport_admission", forbidden, raising=False)
    monkeypatch.setattr(memory, "host_memory", forbidden)
    with pytest.raises(memory.BenchmarkMemoryError) as caught:
        memory.benchmark_memory(setup.experiment, fss_imported=imported)
    assert str(caught.value) == "FuseFSS imported source pricing rejected"
    assert type(caught.value.__cause__) is ValueError
    assert str(caught.value.__cause__) == "FuseFSS pricing requires a live imported source owner"
    assert setup.events == [] and not setup.leases


@pytest.mark.parametrize("setup", ["legacy", "selected"], indirect=True)
def test_execution_phase_keeps_full_memory_and_watchdog_floor(setup):
    kwargs = {"memory_budget_bytes": 12 * GiB, "memory_safety_margin_percent": 40, "enforced_wan": True}
    ceiling = memory.benchmark_memory(setup.experiment, **kwargs)
    phase = memory.execution_memory_admission(setup.experiment, **kwargs)
    assert not ceiling["admitted"] and phase["admitted"]
    assert phase["admission_scope"] == "source_qualification_only" and not phase["full_topology_admitted"]
    assert phase["candidates"]["native"]["required_disk_bytes"] == 4 * GiB
    for field in ("required_host_bytes", "expected_peak_bytes", "safety_margin_bytes"):
        assert phase["candidates"]["native"][field] == ceiling["candidates"]["native"][field]
    assert phase["runtime_floor_bytes"] == ceiling["runtime_floor_bytes"]
    for field in ("client_peak_bytes", "provider_peak_bytes", "native_total_peak_bytes", "allocation_slack_percent"):
        assert phase["estimate"][field] == ceiling["estimate"][field]
    assert setup.events == ["source.metadata", "source.metadata"]


@pytest.mark.parametrize("kind", ["model", "tiny", "pipeline", "capsule"])
def test_execution_helper_preserves_generic_benchmark_mock_and_return(kind, monkeypatch, tmp_path):
    from pllm import metrics
    from pllm.sources import TinyModel
    model = {"model": Model.path(str(tmp_path)), "tiny": TinyModel(),
        "pipeline": MaskedLinearCpu(Model.path(str(tmp_path))),
        "capsule": Experiment("capsule", FuseFssSourceCpu(Model.path(str(tmp_path)), numeric_profile=PROFILE),
            Deployment.local(root=str(tmp_path / "roles")), ExecutionBudget(1, 2, 1))}[kind]
    calls, result = [], {"admitted": False}
    monkeypatch.setattr(metrics, "benchmark_memory", lambda *a, **k: calls.append((a, k)) or result)
    assert memory.execution_memory_admission(model, memory_budget_bytes=123, memory_safety_margin_percent=42) is result
    assert calls[0][0] == (model,) and calls[0][1]["memory_budget_bytes"] == 123
    assert calls[0][1]["memory_safety_margin_percent"] == 42


def test_capsule_start_keeps_metadata_gate_without_qualification(setup, monkeypatch):
    decoder = setup.experiment
    capsule = Experiment(decoder.name, FuseFssSourceCpu(decoder.pipeline.model, numeric_profile=PROFILE),
                         decoder.deployment, decoder.budget)
    contract = {key: value for key, value in setup.source.contract.items()
                if key not in {"capacity", "source_disk_bytes", "source_resident_bound_bytes"}}
    contract.update(source_float32_bytes=224, source_q12_value_bytes=448)
    estimate = memory._fss_memory({}, capsule.pipeline, 2, 3, 0, None, 224, contract=contract)
    monkeypatch.setattr(fss_source, "admit_source", lambda exp: setup.source)
    monkeypatch.setattr(memory, "estimate_memory", lambda *args, **kwargs: estimate)
    reports = []
    def spawn(self, role, command):
        report = self.memory_admission
        assert report["admitted"] and report["selected_backend"] == "native"
        assert report["estimate"] == estimate
        admission = report["estimate"]["fss_admission"]
        assert admission["metadata_only"] and not admission["serving_qualified"]
        assert admission["numeric_admission"] == "not_performed"
        assert admission["complete_program_resources"] is None
        assert self.source_qualification is None and "source_qualification" not in report
        assert "full_topology_admitted" not in report
        reports.append(report)
        assert self._source_pins == setup.source.snapshot_pins and not setup.leases
        setup.events.append("spawn." + role)
        proc = NS(dead=False, pid=100 + len(self._processes))
        proc.poll = lambda: 0 if proc.dead else None
        self._processes[role] = proc
        return proc
    monkeypatch.setattr(servers.LocalTopology, "_spawn", spawn)
    topology = servers.build_roles(capsule).start()
    assert setup.loaded is None and all(event.startswith("spawn.") for event in setup.events)
    assert reports and all(report == topology.memory_admission for report in reports)
    topology.close()


@pytest.mark.parametrize("free", [20 * GiB, 300 * GiB])
@pytest.mark.parametrize("setup", ["legacy", "selected"], indirect=True)
def test_always_qualifies_then_holds_actual_graph_leases_until_children_retire(setup, free):
    setup.free = free
    topology = build(setup, memory_budget_bytes=12 * GiB, memory_safety_margin_percent=40)
    assert topology.memory_admission is None
    topology.start()
    report = topology.memory_admission
    assert report["admission_scope"] == "complete_topology_before_children"
    assert report["estimate"]["allocation_slack_percent"] == 40
    assert report["host"]["admission_budget_bytes"] == 12 * GiB
    # Independent disk arithmetic: 3 sources + 2 tapes/guards + ordinary reserve.
    # Decoder metadata remains authenticated external AAD, not stored bytes.
    transport = 2 * (5000 * (512 + 40) + 8192)
    assert report["candidates"]["native"]["required_disk_bytes"] == 8 * GiB + transport
    assert setup.leases["graph.disk"] == 6 * GiB + transport
    assert setup.leases["graph.memory"] == report["candidates"]["native"]["required_host_bytes"]
    assert setup.events.count("source.import") == setup.events.count("source.price") == 1
    assert setup.events.index("source.close") < setup.events.index("qualification.disk.exit")
    assert setup.events.index("qualification.memory.exit") < setup.events.index("graph.memory.enter")
    assert setup.events.index("graph.disk.enter") < setup.events.index("spawn.worker_a")
    stats = topology.source_qualification
    assert stats == report["source_qualification"] and stats["completed"] and stats["included_in_cold_cpu"]
    assert stats["owner_retired"] and stats["native_program_priced"]
    assert stats["wall_seconds"] >= 0 and stats["process_cpu_seconds"] >= 0
    report["estimate"]["fss_admission"]["source_pins"].clear()
    assert topology.memory_admission["estimate"]["fss_admission"]["source_pins"] == setup.source.snapshot_pins
    topology.close()
    topology.close()
    assert not setup.leases
    assert setup.events.index("children.stop") < setup.events.index("graph.disk.exit")


@pytest.mark.parametrize("failure", ["import", "price", "disk", "reservation", "cancel", "spawn"])
@pytest.mark.parametrize("setup", ["legacy", "selected"], indirect=True)
def test_failure_retires_qualification_and_never_starts_unadmitted_children(setup, failure):
    topology = build(setup)
    if failure == "import":
        setup.fail_import = True
    elif failure == "price":
        setup.fail_price = True
    elif failure == "disk":
        setup.after_close = lambda: setattr(setup, "free", 6 * GiB)
    elif failure == "reservation":
        setup.fail_graph_reservation = True
    elif failure == "cancel":
        setup.on_price = topology.close
    else:
        setup.fail_spawn = True
    expected_type, expected_message = {
        "import": (ValueError, "native numeric/range rejection"),
        "price": (memory.BenchmarkMemoryError, "FuseFSS imported source pricing rejected"),
        "disk": (memory.BenchmarkMemoryError,
                 "benchmark memory preflight rejected: native: insufficient disk headroom for compiled caches, bundles and 2 GiB reserve"),
        "reservation": (ValueError, "disk capacity changed before graph reservation"),
        "cancel": (servers.TopologyError, "local topology stopped during source qualification"),
        "spawn": (ValueError, "child creation failed"),
    }[failure]
    with pytest.raises(expected_type) as caught:
        topology.start()
    assert type(caught.value) is expected_type
    assert str(caught.value) == expected_message
    if failure in {"import", "reservation", "spawn"}:
        assert caught.value is {
            "import": setup.import_error,
            "reservation": setup.reservation_error,
            "spawn": setup.spawn_error,
        }[failure]
    assert caught.value.__cause__ is (setup.price_error if failure == "price" else None)
    assert not setup.leases and topology.closed
    if setup.loaded is not None:
        assert setup.loaded._closed and topology.source_qualification["owner_retired"]
    if failure != "spawn":
        assert not any(event.startswith("spawn.") for event in setup.events)
        assert not topology.memory_admission["full_topology_admitted"]
    if failure == "disk":
        assert not topology.memory_admission["admitted"]
        assert topology.memory_admission["host"]["disk_free"] == 6 * GiB


@pytest.mark.parametrize("limited", ["memory", "source_disk"])
@pytest.mark.parametrize("setup", ["legacy", "selected"], indirect=True)
def test_source_stage_refuses_before_tensor_import(setup, limited):
    if limited == "source_disk":
        setup.free = 3 * GiB
    topology = build(setup, **({"memory_budget_bytes": 1 << 20} if limited == "memory" else {}))
    with pytest.raises(memory.BenchmarkMemoryError) as caught:
        topology.start()
    assert type(caught.value) is memory.BenchmarkMemoryError
    assert str(caught.value) == {
        "memory": "source qualification budget cannot fund base owners",
        "source_disk": "benchmark memory preflight rejected: native: insufficient disk headroom for compiled caches, bundles and 2 GiB reserve",
    }[limited]
    assert setup.loaded is None and not setup.leases and "source.import" not in setup.events
    assert not topology.memory_admission["admitted"]


def test_nondefault_margin_is_enforced_before_import_not_only_reported(setup):
    default = memory.execution_memory_admission(setup.experiment)
    tighter = memory.execution_memory_admission(setup.experiment, memory_safety_margin_percent=40)
    budget = (default["candidates"]["native"]["required_host_bytes"]
              + tighter["candidates"]["native"]["required_host_bytes"]) // 2
    assert memory.execution_memory_admission(setup.experiment, memory_budget_bytes=budget)["admitted"]
    topology = build(setup, memory_budget_bytes=budget, memory_safety_margin_percent=40)
    with pytest.raises(memory.BenchmarkMemoryError) as caught:
        topology.start()
    assert type(caught.value) is memory.BenchmarkMemoryError
    assert str(caught.value) == "source qualification budget cannot fund base owners"
    assert "source.import" not in setup.events and not setup.leases
    assert not topology.memory_admission["admitted"]


def test_failed_child_retirement_retains_complete_graph_leases(setup):
    topology = build(setup).start()
    setup.fail_stop = True
    with pytest.raises(ValueError, match="failed to retire"):
        topology.close()
    assert set(setup.leases) == {"graph.memory", "graph.disk"}
    setup.fail_stop = False
    topology.close()
    assert not setup.leases


@pytest.mark.parametrize("kwargs", [{"memory_budget_bytes": True}, {"memory_budget_bytes": 0},
    {"memory_safety_margin_percent": -1}, {"memory_safety_margin_percent": 101}])
def test_invalid_policy_rejects_without_source_work(setup, kwargs):
    with pytest.raises(ValueError, match="memory"):
        build(setup, **kwargs)
    assert setup.events == []


def test_native_wan_forwards_policy_without_changing_supported_graphs(setup):
    from pllm.deployment import WanConditions
    from pllm.profiles import ProprietaryGuarded
    from pllm.runtime.native_wan import NativeWanTopology
    topology = servers.build_roles(Model.hf("org/model"), wan=WanConditions(),
        memory_budget_bytes=12 * GiB, memory_safety_margin_percent=40)
    assert isinstance(topology, NativeWanTopology)
    assert topology._memory_budget_bytes == 12 * GiB and topology._memory_safety_margin_percent == 40
    assert topology._memory_enforced_wan
    assert topology.memory_admission is None
    topology.close()
    # FuseFSS now has admitted dealer/holder WAN routes; construction stays lazy.
    events_before_fss = tuple(setup.events)
    topology = build(setup, wan=WanConditions(),
        memory_budget_bytes=12 * GiB, memory_safety_margin_percent=40)
    try:
        assert isinstance(topology, NativeWanTopology)
        assert topology._privacy_mode == "fss_public"
        assert set(topology._role_ids) == {"dealer", "worker_a", "worker_b"}
        assert topology._memory_budget_bytes == 12 * GiB and topology._memory_safety_margin_percent == 40
        assert topology._memory_enforced_wan
        assert topology.memory_admission is None and topology.source_qualification is None
        assert tuple(setup.events) == events_before_fss
    finally:
        topology.close()
    with pytest.raises(servers.TopologyError, match="admitted public role topology"):
        servers.build_roles(ProprietaryGuarded(Model.hf("org/model")), wan=WanConditions())


def test_non_fss_topology_property_and_docker_forwarding_are_unchanged():
    from pllm.runtime.docker_roles import DockerTopology
    topology = servers.build_roles(Model.hf("org/model"), docker=True,
        memory_budget_bytes=12 * GiB, memory_safety_margin_percent=40)
    assert isinstance(topology, DockerTopology)
    assert topology._memory_budget_bytes == 12 * GiB and topology._memory_safety_margin_percent == 40
    assert topology.memory_admission is None and topology.source_qualification is None
