from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
import json

import pytest

from pllm import Deployment, ExecutionBudget, Experiment, Model
from pllm.kernels import AppleMetal
from pllm.profiles import MaskedLinearCpu, TwoOnlineOffsetCpu
from pllm.runtime import benchmark_memory as memory
from pllm.runtime.benchmark_memory import BenchmarkMemoryError, GiB, HostMemory, MiB
from pllm.sources import _tiny_model_config
from test_fss_benchmark import contract as retirement_contract
from test_fss_benchmark import metadata_price


@pytest.mark.parametrize("margin", [0, 25])
@pytest.mark.parametrize("control", [0, 1, 3, 65537])
def test_fss_qualification_controls_enter_raw_client_only(
    retirement_contract, margin, control,
):
    from pllm.profiles import FuseFssSourceCpu
    from pllm.runtime.fss_child_status import SUPERVISOR_MEMORY_BYTES, PROGRESS_SUPERVISOR_BYTES
    from test_fss_benchmark import decoder_contract

    contract = decoder_contract(deepcopy(retirement_contract))
    pipeline = FuseFssSourceCpu(Model.path("mock-only"), capacity="decoder",
                                numeric_profile=contract["numeric_profile"])
    args = ({}, pipeline, 2, 3, 0, None, 0, margin)
    default = memory._fss_memory(*args, contract=contract)
    zero = memory._fss_memory(*args, contract=contract, _qualification_control_bytes=0)
    assert zero == default
    charged = memory._fss_memory(*args, contract=contract, _qualification_control_bytes=control)
    work = max(sum(default["allocation_owners"]["client"].values()),
               default["incremental_owner_bounds"]["source_metadata_preflight"])
    raw = (3 * 256 * MiB + work + 32 * MiB + SUPERVISOR_MEMORY_BYTES
           + 2 * PROGRESS_SUPERVISOR_BYTES + (1 << 20))
    assert memory._fss_raw_client(work) == raw
    assert charged["client_peak_bytes"] == ((raw + control) * (100 + margin) + 99) // 100
    assert charged["native_total_peak_bytes"] == (charged["client_peak_bytes"]
                                                 + sum(default["provider_peak_bytes"].values()))
    # Entire unchanged record except client/total peaks: no graph surcharge,
    # provider adjustment, altered P, retirement-raw component or scope rewrite.
    normalized = deepcopy(charged)
    normalized["client_peak_bytes"] = default["client_peak_bytes"]
    normalized["native_total_peak_bytes"] = default["native_total_peak_bytes"]
    assert normalized == default
    assert default["components"]["owned_provider_retirement_raw_peak_bytes"] == 1 << 20
    assert default["incremental_owner_bounds"]["per_role"] == metadata_price()
    assert work >= default["incremental_owner_bounds"]["source_metadata_preflight"] == metadata_price()
    assert default["incremental_owner_bounds"]["per_role"] <= raw
    host = _host()
    report = memory.admit_memory(charged, host)
    assert report["candidates"]["native"]["required_host_bytes"] == charged["native_total_peak_bytes"]
    docker = memory.admit_memory(charged, host, backend="docker", docker_capacity=(64 * GiB, 0))
    assert not docker["admitted"]
    assert "selected runtime requires native role owners; Docker is not admitted" in docker["candidates"]["docker"]["reasons"]


@pytest.mark.parametrize("control", [True, False, -1, 1.5, None, 1 << 64])
def test_fss_qualification_control_validation_is_not_truthiness(retirement_contract, control):
    from pllm.profiles import FuseFssSourceCpu
    from test_fss_benchmark import decoder_contract

    contract = decoder_contract(deepcopy(retirement_contract))
    pipeline = FuseFssSourceCpu(Model.path("mock-only"), capacity="decoder",
                                numeric_profile=contract["numeric_profile"])
    with pytest.raises(ValueError, match="bounded nonnegative"):
        memory._fss_memory({}, pipeline, 2, 3, 0, None, 0, contract=contract,
                           _qualification_control_bytes=control)


@pytest.fixture
def selected_memory_controls(tmp_path, monkeypatch, retirement_contract):
    """Real estimator/admission adapters; explicit inert native/resource doubles."""
    from contextlib import contextmanager
    import hashlib
    from types import SimpleNamespace
    import weakref
    from pllm import _native
    from pllm.configuration import _DIGEST_DOMAIN
    from pllm.runtime import fss_source, tokenizer_admission
    from test_fss_source import selected_experiment

    exp = selected_experiment(tmp_path, rows=2, outputs=3)
    contract = deepcopy(retirement_contract)
    contract.update(numeric_profile="fusefss.dense-rope-ring50-q12.v1", capacity="decoder",
        source_disk_bytes=448, source_resident_bound_bytes=1024, rotary_shapes={},
        weights="public", composition=exp.pipeline.digest())
    contract["plan"]["prefill"] = {"operations": []}
    state = SimpleNamespace(experiment=exp, contract=contract, events=[], live=False,
                            owner=None, builders=[], fail=None, encoded=None)
    original = Experiment.canonical_bytes

    def canonical(actual):
        assert state.live and actual is exp
        state.events.append("serialize")
        state.encoded = original(actual)
        contract["configuration"] = hashlib.sha256(
            _DIGEST_DOMAIN + state.encoded).hexdigest()
        return state.encoded

    class Resolved:
        pass

    def resolve(encoded):
        assert state.live and encoded is state.encoded
        state.events.append("resolve")
        owner = Resolved()
        state.owner = weakref.ref(owner)
        return owner

    class Builder:
        def __init__(self, *args, **kwargs):
            pytest.fail("selected estimator used legacy native constructor")

        @classmethod
        def from_resolved(cls, owner, raw, rows, outputs):
            assert state.live and owner is state.owner()
            assert all(builder.closed for builder in state.builders)
            assert (rows, outputs) == (2, 3)
            state.events.append("builder")
            builder = object.__new__(cls)
            builder.closed = False
            state.builders.append(builder)
            return builder

        def source_contract(self, sourcepin, tokenizerpin):
            state.events.append("contract")
            if state.fail == "contract":
                raise ValueError("injected contract refusal")
            contract.update(source_lock=sourcepin, tokenizer=tokenizerpin)
            return json.dumps(contract).encode()

        def close(self):
            assert not self.closed and state.live
            self.closed = True
            state.events.append("close")

    @contextmanager
    def reserve(*, extra_bytes):
        assert extra_bytes == 128 + 6144 and not state.live
        state.live = True
        state.events.append("reserve")
        try:
            yield
        finally:
            assert state.owner is None or state.owner() is None
            assert all(builder.closed for builder in state.builders)
            state.events.append("retire")
            state.live = False

    monkeypatch.setattr(Experiment, "canonical_bytes", canonical)
    monkeypatch.setattr(_native, "resolve_experiment", resolve)
    monkeypatch.setattr(_native, "resolved_experiment_fixed_owner_bytes", lambda: 128, raising=False)
    monkeypatch.setattr(_native, "FssSourceBuilder", Builder)
    monkeypatch.setattr(_native, "fss_source_contract", lambda *a: pytest.fail("legacy contract"))
    monkeypatch.setattr(tokenizer_admission, "reserve_decoder_metadata", reserve)
    geometry = fss_source._geometry

    def checked_geometry(*args):
        geometry(*args)
        if state.fail == "geometry":
            raise ValueError("injected geometry refusal")

    monkeypatch.setattr(fss_source, "_geometry", checked_geometry)
    return state


def test_selected_estimator_reuses_original_admission_and_matches_supplied_contract(selected_memory_controls):
    state = selected_memory_controls
    exp = state.experiment
    result = memory.estimate_memory({}, exp.pipeline, max_input_tokens=2, max_output_tokens=3,
                                    experiment=exp)
    assert state.events == ["reserve", "serialize", "resolve", "builder", "close",
                            "builder", "contract", "close", "retire"]
    assert result["pipeline_digest"] == exp.pipeline.digest()
    assert result["fss_admission"]["experiment_identity_scope"] == "original_experiment"
    assert result["incremental_owner_bounds"]["source_metadata_preflight"] == (384 << 20) + 128 + 6144
    before = list(state.events)
    supplied = memory._fss_memory({}, exp.pipeline, 2, 3, 0, None, 0,
                                 contract=state.contract, experiment=exp)
    assert supplied == result and state.events == before


@pytest.mark.parametrize("failure", ["geometry", "contract"])
def test_selected_estimator_retires_resolved_owner_before_exception_lease_exit(selected_memory_controls, failure):
    state = selected_memory_controls
    state.fail = failure
    with pytest.raises(BenchmarkMemoryError) as caught:
        memory.estimate_memory({}, state.experiment.pipeline, max_input_tokens=2,
                               max_output_tokens=3, experiment=state.experiment)
    assert f"injected {failure} refusal" in str(caught.value.__cause__)
    assert not state.live and state.owner() is None
    assert state.events[-1] == "retire"
    assert state.events.count("serialize") == state.events.count("resolve") == 1


@pytest.mark.parametrize("field,value", [
    ("numeric_profile", "fusefss.gpt2-complete-ring50-q12.v1"), ("capacity", "capsule"),
    ("material_delivery", "batch-v1"), ("online_schedule", "wavefront-v1"),
])
def test_selected_supplied_contract_policy_mismatch_needs_no_owner(selected_memory_controls, field, value):
    state = selected_memory_controls
    bad = deepcopy(state.contract)
    bad[field] = value
    with pytest.raises(BenchmarkMemoryError):
        memory._fss_memory({}, state.experiment.pipeline, 2, 3, 0, None, 0, contract=bad)
    assert state.events == [] and state.owner is None


def test_selected_pipeline_only_estimate_keeps_twenty_slots_without_original_authority(
        tmp_path, monkeypatch, retirement_contract):
    from pllm.profiles import _fss_policy
    from pllm.runtime import fss_source
    from test_fss_source import selected_experiment

    exp = selected_experiment(tmp_path, rows=2, outputs=3)
    record = deepcopy(retirement_contract) | {"numeric_profile": _fss_policy(exp.pipeline).numeric_profile,
        "capacity": "decoder", "source_disk_bytes": 448, "source_resident_bound_bytes": 1024}
    seen = []

    def resolve(actual):
        assert actual is not exp and actual.pipeline is exp.pipeline
        assert len(actual.pipeline.components) == 20
        seen.append(actual)
        return fss_source._FssAdmission(actual.canonical_bytes(), actual.pipeline.model,
                                        _fss_policy(actual.pipeline), None)

    monkeypatch.setattr(fss_source, "_resolved_experiment", resolve)
    monkeypatch.setattr(fss_source, "_geometry", lambda *a: None)
    monkeypatch.setattr(fss_source, "_contract", lambda *a, **k: (b"", record))
    value = memory.estimate_memory({}, exp.pipeline, max_input_tokens=2, max_output_tokens=3)
    assert len(seen) == 1 and value["pipeline_digest"] == exp.pipeline.digest()
    assert value["fss_admission"]["experiment_identity_scope"] == (
        "pipeline_only_estimate; no_original_experiment_authority")
    assert value["fss_admission"]["synthetic_nonzero_pins_used"]
    assert not value["fss_admission"]["serving_qualified"]


@pytest.mark.parametrize("margin", [0, 25])
@pytest.mark.parametrize("route", [
    "ordinary-direct", "ordinary-dispatch", "fss-direct", "fss-dispatch", "fss-program",
    "fss-qualification", "replicated-direct", "replicated-dispatch", "gkm-direct",
    "gkm-dispatch", "gkm-batch-direct", "gkm-batch-dispatch",
])
def test_retirement_raw_estimate_is_client_only_once_on_every_pricing_route(
    tmp_path, monkeypatch, retirement_contract, route, margin,
):
    from pllm.modeling import lower_model
    from pllm.profiles import FuseFssSourceCpu
    from pllm.runtime import fss_source
    from pllm.runtime._retirement_observation import RAW_PEAK_BYTES
    from test_fss_benchmark import decoder_contract
    from test_fss_batch_memory import batch_quote
    from test_source_bound_memory_admission import make_source

    assert RAW_PEAK_BYTES == memory.RAW_PEAK_BYTES == 1 << 20
    contract, quote, source = None, None, None
    if route.startswith("fss"):
        config = {}
        contract = deepcopy(retirement_contract)
        pipeline = FuseFssSourceCpu(Model.path("unused-synthetic-source"),
                                    numeric_profile=contract["numeric_profile"])
        if route == "fss-qualification":
            contract = decoder_contract(contract)
            pipeline = pipeline.with_params(linear__capacity="decoder")
        elif route == "fss-program":
            contract["material_delivery"] = "batch-v1"
            pipeline = pipeline.with_params(linear__material_delivery="batch-v1")
            quote = batch_quote("capsule")  # Explicit native-price double, real shared repricing.
        monkeypatch.setattr(fss_source, "_geometry", lambda *a, **k: None)
        monkeypatch.setattr(fss_source, "_contract", lambda *a, **k: (b"", contract))
        from pllm.profiles import _fss_policy
        monkeypatch.setattr(fss_source, "_resolved_experiment", lambda exp: fss_source._FssAdmission(
            exp.canonical_bytes(), exp.pipeline.model, _fss_policy(exp.pipeline), None))
    elif route.startswith(("gkm", "replicated")):
        case = ("puma-public" if route.startswith("replicated") else
                "gkm-capsule-full-batch" if "batch" in route else "gkm-capsule-full")
        experiment, source, _ = make_source(tmp_path, case)
        config, pipeline = source.config, experiment.pipeline
    else:
        config, pipeline = _tiny_model_config(), MaskedLinearCpu(Model.tiny())
    original_config, original_pipeline = deepcopy(config), pipeline.to_spec()
    original_contract, original_quote = deepcopy(contract), deepcopy(quote)

    def price():
        if route.endswith("dispatch"):
            return memory.estimate_memory(config, pipeline, max_input_tokens=2,
                max_output_tokens=3, memory_safety_margin_percent=margin)
        if route.startswith("fss"):
            value = memory._fss_memory(config, pipeline, 2, 3, 0, None, 0,
                memory_safety_margin_percent=margin, contract=contract, transport_admission=quote)
            return memory._fss_source_qualification_estimate(value) if route == "fss-qualification" else value
        if route.startswith("replicated"):
            return memory._replicated_memory(config, pipeline, 2, 3, 0, None, 0,
                                             memory_safety_margin_percent=margin)
        if route.startswith("gkm"):
            return memory._delegated_memory(config, pipeline, 2, 3, 0, None, 0,
                                            memory_safety_margin_percent=margin)
        plan = lower_model(config, batch=1, max_input_tokens=2, max_new_tokens=3)
        return memory.estimate_plan_memory(plan, pipeline, max_input_tokens=2,
            max_output_tokens=3, memory_safety_margin_percent=margin)

    actual = price()
    with monkeypatch.context() as control:
        control.setattr(memory, "RAW_PEAK_BYTES", 0)
        baseline = price()
    delta = (1 << 20) * (100 + margin) // 100
    assert delta == (1 << 20 if margin == 0 else 1_310_720)
    assert actual["client_peak_bytes"] - baseline["client_peak_bytes"] == delta
    assert actual["native_total_peak_bytes"] - baseline["native_total_peak_bytes"] == delta
    assert actual["provider_peak_bytes"] == baseline["provider_peak_bytes"]
    assert actual["docker_provider_peak_bytes"] == baseline["docker_provider_peak_bytes"]
    assert actual["components"]["owned_provider_retirement_raw_peak_bytes"] == 1 << 20
    assert "not measured or hard RSS" in actual["components"]["owned_provider_retirement_scope"]
    normalized = deepcopy(actual)
    normalized["client_peak_bytes"] -= delta
    normalized["native_total_peak_bytes"] -= delta
    normalized["components"]["owned_provider_retirement_raw_peak_bytes"] = 0
    assert normalized == baseline  # No provider, reservation, transport or VM credit/drop.
    assert config == original_config and pipeline.to_spec() == original_pipeline
    assert contract == original_contract and quote == original_quote


@pytest.mark.parametrize("margin", [0, 25])
@pytest.mark.parametrize("platform_name", ["Darwin", "Linux"])
def test_retirement_admission_forwards_charged_client_without_vm_or_second_surcharge(
    monkeypatch, margin, platform_name,
):
    monkeypatch.setattr(memory.platform, "system", lambda: platform_name)
    estimate = memory.estimate_memory(_tiny_model_config(), MaskedLinearCpu(Model.tiny()),
        max_input_tokens=2, max_output_tokens=2, memory_safety_margin_percent=margin)
    before = deepcopy(estimate)
    baseline = deepcopy(estimate)
    delta = (1 << 20) * (100 + margin) // 100
    baseline["client_peak_bytes"] -= delta
    baseline["native_total_peak_bytes"] -= delta
    baseline["components"]["owned_provider_retirement_raw_peak_bytes"] = 0
    host = _host()
    for backend in ("native", "docker", "auto"):
        actual = memory.admit_memory(estimate, host, backend=backend, docker_capacity=(8 * GiB, 0))
        control = memory.admit_memory(baseline, host, backend=backend, docker_capacity=(8 * GiB, 0))
        for kind in ("native", "docker"):
            value, old = actual["candidates"][kind], control["candidates"][kind]
            assert value["required_host_bytes"] - old["required_host_bytes"] == delta
            assert value["expected_peak_bytes"] - old["expected_peak_bytes"] == 1 << 20
            assert value["docker"] == old["docker"]
    assert estimate == before


def test_retirement_report_is_read_after_handle_close_and_forwarded_by_existing_adapter(monkeypatch, tmp_path):
    import httpx
    from types import SimpleNamespace as NS
    import pllm
    from pllm._benchmark_worker import Measurement
    from pllm._benchmark_contract import digest
    from pllm.metrics import BenchmarkCase, BenchmarkSuite, BenchmarkTarget, Sampling, Scenario
    from pllm.metrics.benchmark_runner import _result
    from pllm.runtime import benchmark_cli, benchmark_resources, dashboard
    from pllm.runtime.benchmark_targets import execute_target
    from pllm.runtime._retirement_observation import Observation, report
    from test_provider_usage_report_integration import _record

    events, request_ids = [], []
    processes = {role: NS(pid=index + 1) for index, role in enumerate(("inference", "preparation"))}
    observation = Observation(tuple(processes), processes, {}, set())
    for process in processes.values():
        observation.record(id(process), 0, "wait")
    expected = report(observation.finish("completed"), "completed")

    class Runtime(dashboard.DashboardRuntime):
        @property
        def owned_provider_retirement(self):
            assert events == ["closed"]
            events.append("reported")
            return deepcopy(expected)

    def create_app(config):
        runtime = Runtime(config, dashboard.OTelStore())
        runtime.source_lock_digest = "a" * 64
        runtime.cold_process_cpu = lambda: {
            "startup": {role: .05 for role in ("client", "inference", "preparation")},
            "first_response": {role: .125 for role in ("client", "inference", "preparation")},
        }
        return NS(state=NS(dashboard_runtime=runtime))

    def transport(request):
        if request.url.path == "/api/run":
            request_ids.append(json.loads(request.content)["request_id"])
            return httpx.Response(200, json={})
        if request.url.path == "/api/snapshot":
            return httpx.Response(200, json={"run": {"phase": "ready",
                "run_id": request_ids[-1] if request_ids else None, "active_run": None}})
        if request.url.path.startswith("/api/runs/"):
            return httpx.Response(200, json=_record())
        pytest.fail("unexpected HTTP seam")

    client = httpx.Client
    monkeypatch.setattr(benchmark_cli.httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(transport), **kw))
    monkeypatch.setattr(dashboard, "create_dashboard_app", create_app)
    monkeypatch.setattr(benchmark_cli, "_DASHBOARD_PORT", 7300)
    monkeypatch.setattr(benchmark_cli, "_DASHBOARD_TOKEN", "fixture-only")
    monkeypatch.setattr(benchmark_cli, "_wait_for_dashboard_listener", lambda *a: None)
    handle = benchmark_cli._DashboardHandle
    close = handle.close

    def close_handle(self):
        close(self)
        events.append("closed")

    monkeypatch.setattr(handle, "start", lambda self, deadline: None)
    monkeypatch.setattr(handle, "poll", lambda self: None)
    monkeypatch.setattr(handle, "close", close_handle)
    monkeypatch.setattr(benchmark_resources.ProcessMemorySampler, "sample", lambda self: None)
    monkeypatch.setattr(memory, "process_memory", lambda: {"lifetime_peak_rss_bytes": 456})
    monkeypatch.setattr(pllm.metrics, "benchmark_memory", lambda *a, **kw: {"admitted": True})
    experiment = Experiment("report-forwarding", MaskedLinearCpu(Model.tiny()),
        Deployment.local(root=str(tmp_path / "roles")), ExecutionBudget(1, 128, 2))
    case = BenchmarkCase("report-forwarding", BenchmarkTarget.response(experiment,
                         scenario=Scenario.cold(max_output_tokens=2)))
    sampling = Sampling(processes=1, memory_bytes=2 << 30, timeout_seconds=5)
    suite = BenchmarkSuite((case,), sampling)
    measured = Measurement({"sampling": sampling.to_spec(), "salt": "ab" * 32,
                            "inputs": {"prompt": "synthetic"}, "directory": str(tmp_path)})
    execute_target(case.target, measured)
    assert events == ["closed", "reported"]
    assert measured.details["report"]["owned_provider_retirement"] == expected
    measured.finalize_workload(case.target, completed=True)
    result = _result(case, suite, 0, "d" * 64, {"attributes": {}, "digest": digest({})},
        {"status": "completed", "details": measured.details, "comparison": measured.comparison,
         "metrics": measured.metrics, "samples": measured.samples, "fixture": measured.fixture,
         "oracle": measured.oracle, "admission": measured.admission, "limitations": measured.limitations})
    assert json.loads(result.canonical_bytes())["execution"]["details"]["report"]["owned_provider_retirement"] == expected


def _estimate(pipeline=None, config=None):
    return memory.estimate_memory(config or _tiny_model_config(), pipeline or MaskedLinearCpu(Model.tiny()),
                                  max_input_tokens=16, max_output_tokens=2, inventory_rows=64)


def _host(**changes):
    return replace(HostMemory(32 * GiB, 24 * GiB, 0, 100 * GiB), **changes)


@pytest.mark.parametrize("shapes", [((5, 2), (2, 2), (2,)), ((7, 4), (4, 8), (4,))])
@pytest.mark.parametrize("margin", [0, 25])
@pytest.mark.parametrize("route", ["public-compact", "public-expanded", "private-expanded"])
def test_replicated_publisher_snapshot_disk_charge_and_threshold(monkeypatch, shapes, margin, route):
    """Metadata double of native 4W source / 8W worker / 20W publisher contract.

    Independent synthetic tensor shapes define W; no checkpoint values, source
    publication, worker launch or real disk reservation occurs here.
    """
    from math import prod
    from pllm import _native
    from pllm.profiles import PumaThreePartyCpu, resolve_runtime_composition
    from pllm.protocols import PumaThreePartyDecoder
    from pllm.runtime.replicated_protocol import execution_binding

    public = route.startswith("public")
    compact = route.endswith("compact")
    experiment = Experiment("snapshot-price", PumaThreePartyCpu(Model.path("/not-read/source"),
        linear=PumaThreePartyDecoder(weights="public" if public else "private",
            **({"range_policy": "checked", "storage": "compact" if compact else "expanded"}
               if public else {}))), Deployment.local(root="/not-started/roles"),
        ExecutionBudget(requests=1, max_input_tokens=2, max_new_tokens=2))
    words = sum(prod(shape) for shape in shapes)
    record = {
        "numeric_profile": resolve_runtime_composition(experiment.pipeline).numeric_profile,
        "source_float32_bytes": 4 * words,
        "execution_payload_estimate_bytes": 12345,
        "plan": {"config_digest": "a" * 64},
        # Deliberately misleading echo: canonical Experiment alone selects storage.
        "storage": "expanded" if compact else "compact",
    }
    if public:
        record.update(weights="public", public_weight_snapshot_bytes_per_worker=8 * words,
                      public_weight_read_buffer_bytes=65536)
    if execution_binding(experiment) is not None:
        record["execution"] = execution_binding(experiment)
    encoded = json.dumps(record).encode()
    calls = []

    def native_contract(actual, config, rows, outputs, source_pin, tokenizer_pin):
        restored = Experiment.from_spec(json.loads(actual))
        assert restored.pipeline == experiment.pipeline
        assert json.loads(config) == {"test_tensor_shapes": [list(shape) for shape in shapes]}
        assert (rows, outputs, source_pin, tokenizer_pin) == (2, 2, "0" * 64, "0" * 64)
        calls.append(actual)
        return encoded

    monkeypatch.setattr(_native, "replicated_source_contract", native_contract)
    config = {"test_tensor_shapes": shapes}
    geometry = memory.estimate_memory(config, experiment.pipeline, max_input_tokens=2,
        max_output_tokens=2, memory_safety_margin_percent=margin)
    bound = memory._replicated_memory(config, experiment.pipeline, 2, 2, 0, None, 0,
        memory_safety_margin_percent=margin, runtime_contract=encoded, experiment=experiment)
    assert len(calls) == 1 and bound == geometry
    components = geometry["components"]
    assert components["source_float32_bytes"] == 4 * words
    assert components["raw_client_bundle_bytes"] == 0
    publisher = 20 * words if compact else 0
    if compact:
        assert components["client_publisher_snapshot_disk_bytes"] == publisher
        note, = geometry["disk_estimate_limitations"]
        assert "home volume only" in note and "same device" in note
        assert "No snapshot prepayment, disk lease" in note and "across mounts" in note
    else:
        assert "client_publisher_snapshot_disk_bytes" not in components
        assert "disk_estimate_limitations" not in geometry
    assert geometry["limitations"] == []
    # Three worker Q18 files plus one publisher snapshot set, never 3 * 20W.
    required = 2 * GiB + (3 * 8 * words if public else 0) + publisher
    before = deepcopy(geometry)
    exact = memory.admit_memory(geometry, _host(disk_free=required))
    short = memory.admit_memory(geometry, _host(disk_free=required - 1))
    assert exact["admitted"] and exact["selected_backend"] == "native"
    assert not short["admitted"]
    assert short["candidates"]["native"]["reasons"] == [
        "insufficient disk headroom for compiled caches, bundles and 2 GiB reserve"]
    for kind in ("native", "docker"):
        assert exact["candidates"][kind]["required_disk_bytes"] == required
        assert short["candidates"][kind]["required_disk_bytes"] == required
    if compact:
        control = deepcopy(geometry)
        del control["components"]["client_publisher_snapshot_disk_bytes"]
        old = memory.admit_memory(control, _host(disk_free=required - publisher))
        assert old["admitted"]
        for kind in ("native", "docker"):
            candidate, previous = exact["candidates"][kind], old["candidates"][kind]
            assert candidate["required_disk_bytes"] - previous["required_disk_bytes"] == 20 * words
            assert candidate["required_host_bytes"] == previous["required_host_bytes"]
            assert candidate["expected_peak_bytes"] == previous["expected_peak_bytes"]
    assert geometry == before


def test_pinned_public_qwen_native_shapes_compose_with_snapshot_disk_admission(tmp_path):
    """Compose real metadata pricing, not checkpoint or physical-host admission."""
    from math import prod
    from pathlib import Path
    from examples.papers.puma_trained import exact_token_recipe
    from pllm import _native

    recipe = exact_token_recipe(str(tmp_path / "unopened-snapshot"))
    parameters = recipe["target"].to_spec()["parameters"]
    experiment = Experiment.from_spec(parameters["model"]["experiment"])
    assert experiment.pipeline.model.revision == "7ae557604adf67be50417f59c2c2f167def9a775"
    policy = experiment.pipeline.components["linear"].params
    assert (policy["weights"], policy["range_policy"], policy["storage"]) == (
        "public", "checked", "compact")
    assert (experiment.budget.max_input_tokens, experiment.budget.max_new_tokens) == (4, 2)
    config_bytes = (Path(__file__).parent / "fixtures/qwen25_0_5b_config.json").read_bytes()
    config = json.loads(config_bytes)
    # Placeholder commitments admit geometry only, never checkpoint/source authority.
    encoded = _native.replicated_source_contract(
        experiment.canonical_bytes(), config_bytes, 4, 2, "0" * 64, "0" * 64)
    contract = json.loads(encoded)
    assert contract["weights"] == "public"
    assert contract["selection_prefix_rows"] == [4, 5]
    shapes = contract["source_shapes"]
    assert config["tie_word_embeddings"] is True
    assert shapes["model.embed_tokens.weight"] == [config["vocab_size"], config["hidden_size"]]
    assert "lm_head.weight" not in shapes  # Tied embedding/head table is charged once.
    words = sum(prod(shape) for shape in shapes.values())
    assert words == 494_032_768
    assert contract["source_float32_bytes"] == 4 * words
    assert contract["public_weight_snapshot_bytes_per_worker"] == 8 * words

    estimate = memory._replicated_memory(
        config, experiment.pipeline, 4, 2, 0, None, 0,
        runtime_contract=encoded, experiment=experiment)
    components = estimate["components"]
    assert components["source_float32_bytes"] == 4 * words
    assert set(estimate["provider_peak_bytes"]) == {"worker_a", "worker_b", "worker_c"}
    assert components["per_engine_compiled_disk_bytes"] == 8 * words
    assert components["client_publisher_snapshot_disk_bytes"] == 20 * words
    assert components["raw_client_bundle_bytes"] == 0
    required = 3 * 8 * words + 20 * words + 2 * GiB
    assert required == 23_884_925_440
    # Deliberately sufficient synthetic RAM isolates disk; no real-host fit claim.
    capacity = 2 * estimate["native_total_peak_bytes"] + 8 * GiB
    host = HostMemory(total=capacity, available=capacity, swap_used=0, disk_free=required)
    before = deepcopy(estimate)
    exact = memory.admit_memory(estimate, host)
    short = memory.admit_memory(estimate, replace(host, disk_free=required - 1))
    assert exact["admitted"] and exact["selected_backend"] == "native"
    assert exact["candidates"]["native"]["reasons"] == []
    assert not short["admitted"] and short["selected_backend"] is None
    assert short["candidates"]["native"]["reasons"] == [
        "insufficient disk headroom for compiled caches, bundles and 2 GiB reserve"]
    for kind in ("native", "docker"):
        assert exact["candidates"][kind]["required_disk_bytes"] == required
        assert short["candidates"][kind]["required_disk_bytes"] == required
        assert (short["candidates"][kind]["required_host_bytes"]
                == exact["candidates"][kind]["required_host_bytes"])
    assert estimate == before


@pytest.mark.parametrize(("total", "reserve", "runtime_floor"), [
    (4 * GiB, GiB, GiB),
    (32 * GiB, 4 * GiB, 2 * GiB),
    (64 * GiB, 8 * GiB, 4 * GiB),
])
def test_host_reserve_admission_and_runtime_boundaries(total, reserve, runtime_floor):
    estimate = _estimate()
    required = estimate["native_total_peak_bytes"]
    host = _host(total=total, available=required + reserve)
    report = memory.admit_memory(estimate, host)
    assert report["admitted"]
    assert report["host"]["reserve_bytes"] == reserve
    assert report["host"]["admission_budget_bytes"] == required
    assert not memory.admit_memory(estimate, replace(host, available=host.available - 1))["admitted"]
    samples = iter((replace(host, available=runtime_floor), replace(host, available=runtime_floor - 1)))
    guard = memory.MemoryWatchdog(report, lambda reason: None, sample=lambda: next(samples))
    guard.check()
    with pytest.raises(BenchmarkMemoryError, match="runtime reserve"):
        guard.check()


def test_estimate_prices_complete_graph_and_native_copies():
    value = _estimate()
    assert set(value["provider_peak_bytes"]) == {"inference", "preparation"}
    assert value["components"]["per_engine_i8_and_native_bytes"] > 0
    assert value["native_total_peak_bytes"] == value["client_peak_bytes"] + sum(value["provider_peak_bytes"].values())
    assert value["components"]["legacy_client_mask_bytes"] > value["components"]["provider_correction_bytes"] > 0
    assert 0 < value["components"]["client_mask_bytes"] < value["components"]["legacy_client_mask_bytes"]
    assert value["components"]["client_mask_cursor_bytes"] > 0
    assert value["components"]["client_tensor_work_bytes"] > 0
    residency = value["components"]["per_role_i8_and_native_bytes"]
    assert residency["preparation"] < residency["inference"] < value["components"]["per_engine_i8_and_native_bytes"]
    assert all(n > 0 for n in value["components"]["per_role_loading_temporary_bytes"].values())
    json.dumps(value)  # every report field is a scalar/record, not a plan handle
    offset = _estimate(TwoOnlineOffsetCpu(Model.tiny()))
    assert set(offset["provider_peak_bytes"]) == {"worker_a", "worker_b"}
    assert offset["components"]["client_mask_bytes"] == 0


@pytest.mark.parametrize("window", [1, 4])
def test_digit_preparation_prices_every_concurrent_workspace(window):
    from pllm.preparation import ModelAwareCorrections, PreparedInventory

    ordinary = MaskedLinearCpu(Model.tiny(), inventory=PreparedInventory(stage_window=window))
    control = _estimate(ordinary)
    digit = _estimate(ordinary.with_params(preparation=ModelAwareCorrections(kernel="digit8")))
    assert digit["components"]["preparation_digit_workspace_bytes"] >= window * 224 * MiB
    assert digit["client_peak_bytes"] == control["client_peak_bytes"]
    assert digit["provider_peak_bytes"]["inference"] == control["provider_peak_bytes"]["inference"]
    assert (digit["provider_peak_bytes"]["preparation"] - control["provider_peak_bytes"]["preparation"]
            >= window * 224 * MiB)
    # Capacity sufficient for the old layout cannot silently admit the new owners.
    host = _host(available=control["native_total_peak_bytes"] + 4 * GiB)
    assert memory.admit_memory(control, host)["admitted"]
    assert not memory.admit_memory(digit, host)["admitted"]


def test_masked_wire_prices_chunk_and_all_worker_session_owners():
    from pllm.nonlinear import MaskedWireGatedMultiplyQ12

    plain = _estimate(TwoOnlineOffsetCpu(Model.tiny()))
    candidate = _estimate(TwoOnlineOffsetCpu(Model.tiny(), nonlinear=MaskedWireGatedMultiplyQ12()))
    assert candidate["components"]["client_nonlinear_work_bytes"] >= 64 * MiB
    assert candidate["components"]["per_provider_nonlinear_work_bytes"] >= 8 * 64 * MiB
    assert candidate["client_peak_bytes"] > plain["client_peak_bytes"]
    assert all(candidate["provider_peak_bytes"][p] > plain["provider_peak_bytes"][p]
        for p in ("worker_a", "worker_b"))
    overlap = _estimate(TwoOnlineOffsetCpu(Model.tiny(), nonlinear=MaskedWireGatedMultiplyQ12(dispatch="overlap")))
    assert overlap["components"]["client_nonlinear_work_bytes"] == 2 * candidate["components"]["client_nonlinear_work_bytes"]
    assert overlap["client_peak_bytes"] > candidate["client_peak_bytes"]
    assert overlap["provider_peak_bytes"] == candidate["provider_peak_bytes"]
    seeded = _estimate(TwoOnlineOffsetCpu(Model.tiny(), nonlinear=MaskedWireGatedMultiplyQ12(
        dispatch="overlap", material_encoding="seeded")))
    # Smaller packets still expand to complete keys at the same bounded owners.
    assert seeded["client_peak_bytes"] == overlap["client_peak_bytes"]
    assert seeded["provider_peak_bytes"] == overlap["provider_peak_bytes"]


def test_paged_client_prices_bounded_ram_and_distinct_disk_owners():
    from pllm.protocols import ClientBundleTransport
    resident = _estimate(MaskedLinearCpu(Model.tiny(), delivery=ClientBundleTransport("artifacts")))
    paged = _estimate(MaskedLinearCpu(Model.tiny(), delivery=ClientBundleTransport("artifacts", storage="paged")))
    assert paged["client_peak_bytes"] < resident["client_peak_bytes"]
    assert paged["provider_peak_bytes"] == resident["provider_peak_bytes"]
    assert paged["docker_provider_peak_bytes"] == resident["docker_provider_peak_bytes"]
    assert paged["components"]["raw_client_bundle_bytes"] == resident["components"]["raw_client_bundle_bytes"]
    assert paged["components"]["client_bundle_work_bytes"] < resident["components"]["client_bundle_work_bytes"]
    a = memory.admit_memory(resident, _host())["candidates"]["native"]
    b = memory.admit_memory(paged, _host())["candidates"]["native"]
    assert b["required_disk_bytes"] - a["required_disk_bytes"] == paged["components"]["client_additional_paged_disk_bytes"] > 0
    assert paged["components"]["client_additional_paged_disk_bytes"] == (
        paged["components"]["client_weight_snapshot_disk_bytes"] + 2 * (64 << 20))
    constrained = _host(disk_free=b["required_disk_bytes"] - 1)
    assert not memory.admit_memory(paged, constrained)["admitted"]


@pytest.mark.parametrize("profile", [MaskedLinearCpu, TwoOnlineOffsetCpu])
def test_provider_artifact_cache_prices_publish_readers_and_disk(profile):
    from pllm.protocols import ClientBundleTransport
    from pllm.runtime.encoded_artifacts import WORK_BYTES

    pipeline = profile(Model.tiny(), delivery=ClientBundleTransport("artifacts", compression="zlib"))
    before = _estimate(pipeline)
    after = _estimate(pipeline.with_params(delivery__provider_cache_bytes=64 << 20))
    owners = set(after["provider_peak_bytes"]) - {"preparation"}
    assert after["components"]["provider_artifact_cache_disk_bytes"] == {role: 64 << 20 for role in owners}
    assert after["components"]["provider_artifact_cache_work_bytes"] == {role: WORK_BYTES for role in owners}
    assert before["client_peak_bytes"] == after["client_peak_bytes"]
    if "preparation" in before["provider_peak_bytes"]:
        assert before["provider_peak_bytes"]["preparation"] == after["provider_peak_bytes"]["preparation"]
    assert all(after["provider_peak_bytes"][role] > before["provider_peak_bytes"][role] for role in owners)
    a = memory.admit_memory(before, _host())["candidates"]["native"]
    b = memory.admit_memory(after, _host())["candidates"]["native"]
    assert b["required_disk_bytes"] - a["required_disk_bytes"] == len(owners) * (64 << 20)
    rejected = memory.admit_memory(after, _host(disk_free=b["required_disk_bytes"] - 1))
    assert not rejected["admitted"]


def test_verified_memory_prices_native_payloads_and_actual_owners():
    from types import SimpleNamespace
    from pllm import _native
    from pllm.profiles import VerifiedMaskedLinearCpu

    stage = SimpleNamespace(in_features=3, out_features=2)
    allocation = memory._freivalds_memory(_native, [stage], rows=4, failure_bits=40, stage_window=1)
    policy = _native.FreivaldsPolicy(40, 4, 6, 100, 100, 100, 1000, 4, b"a" * 32, False)
    material = _native.prepare_freivalds(bytes([1, 2, 3, 4, 5, 6]), 2, 3, 4,
        b"s" * 32, b"memory-allocation-test", b"m" * 32, 127, 1905, policy)
    assert allocation["checks"] == material.checks == 2
    assert allocation["one_inventory_projection_bytes"] == len(material.payload())
    assert allocation["client_retained_bytes"] > 2 * len(material.payload())
    assert allocation["preparation_peak_bytes"] > 2 * 6 + len(material.payload())
    assert allocation["inference_peak_bytes"] == 0
    material.cancel()

    baseline = _estimate()
    verified = _estimate(VerifiedMaskedLinearCpu(Model.tiny()))
    assert verified["provider_peak_bytes"]["inference"] == baseline["provider_peak_bytes"]["inference"]
    assert verified["client_peak_bytes"] > baseline["client_peak_bytes"]
    assert verified["verification_allocation"]["checks"] == 2
    assert verified["native_total_peak_bytes"] < verified["client_peak_bytes"] + sum(verified["docker_provider_peak_bytes"].values())


def test_verified_memory_prices_output_challenges_windows_and_cache_union_once():
    from types import SimpleNamespace
    from pllm import _native
    from pllm.profiles import VerifiedMaskedLinearCpu, resolve_runtime_composition
    from pllm.state import ClientPrefixReuse

    a = memory._freivalds_memory(_native, [SimpleNamespace(in_features=2, out_features=2)],
        rows=64, failure_bits=40, stage_window=1)
    b = memory._freivalds_memory(_native, [SimpleNamespace(in_features=2, out_features=8192)],
        rows=64, failure_bits=40, stage_window=1)
    assert a["one_inventory_projection_bytes"] == b["one_inventory_projection_bytes"]
    assert b["client_claim_work_bytes"] > a["client_peak_bytes"]
    c = memory._freivalds_memory(_native, [SimpleNamespace(in_features=2, out_features=8192)],
        rows=64, failure_bits=40, stage_window=4)
    assert c["preparation_peak_bytes"] == 4 * b["preparation_peak_bytes"]
    assert c["client_import_work_bytes"] == 4 * b["client_import_work_bytes"]

    pipeline = VerifiedMaskedLinearCpu(Model.tiny(),
        cache=ClientPrefixReuse(max_bytes=MiB, fixed_input_tokens=32))
    value = _estimate(pipeline)["verification_allocation"]
    assert value["target_failure_bits"] == resolve_runtime_composition(pipeline).verification_target_failure_bits == 52
    assert value["checks"] == 2
    with pytest.raises(BenchmarkMemoryError, match="allocation policy"):
        memory._freivalds_memory(SimpleNamespace(), [SimpleNamespace(in_features=2, out_features=2)],
            rows=64, failure_bits=40, stage_window=1)


def test_preparation_and_public_artifacts_charge_distinct_disk_owners():
    from pllm.preparation import ModelAwareCorrections
    from pllm.quantization import SymmetricPerRow
    from pllm.state import ClientPrefixReuse, PublicPrefixCapsule
    from pllm.tokenization import IndexedTokenizer

    baseline = MaskedLinearCpu(Model.tiny(), quantization=SymmetricPerRow(causal_reduction="prefix_f32"),
                                cache=ClientPrefixReuse(max_bytes=MiB, fixed_input_tokens=32))
    resident = _estimate(baseline)
    candidate = _estimate(baseline.with_params(preparation=ModelAwareCorrections(storage="paged"),
        tokenizer=IndexedTokenizer("index", digest="a" * 64),
        public_prefix=PublicPrefixCapsule("prefix", digest="b" * 64, size_bytes=4096)))
    assert candidate["provider_peak_bytes"]["inference"] == resident["provider_peak_bytes"]["inference"]
    assert candidate["components"]["per_role_i8_and_native_bytes"]["preparation"] == 0
    assert candidate["client_peak_bytes"] > resident["client_peak_bytes"]
    before = memory.admit_memory(resident, _host())["candidates"]["native"]["required_disk_bytes"]
    after = memory.admit_memory(candidate, _host())["candidates"]["native"]["required_disk_bytes"]
    assert after > before
    constrained = memory.admit_memory(candidate, _host(disk_free=before))
    assert not constrained["admitted"]
    assert any("disk headroom" in reason for reason in constrained["candidates"]["native"]["reasons"])


def test_digit_preparation_prices_each_window_owner_and_rejects_docker():
    from pllm.preparation import ModelAwareCorrections, PreparedInventory
    baseline = MaskedLinearCpu(Model.tiny(), inventory=PreparedInventory(stage_window=4))
    original = _estimate(baseline)
    selected = _estimate(baseline.with_params(preparation=ModelAwareCorrections(kernel="digit8")))
    assert selected["components"]["preparation_digit_workspace_bytes"] == 4 * 224 * MiB
    assert selected["provider_peak_bytes"]["preparation"] > original["provider_peak_bytes"]["preparation"]
    assert selected["provider_peak_bytes"]["inference"] == original["provider_peak_bytes"]["inference"]
    admission = memory.admit_memory(selected, _host(), backend="docker", docker_capacity=(8 * GiB, 0))
    assert not admission["admitted"]
    assert any("digit8" in reason for reason in admission["candidates"]["docker"]["reasons"])


@pytest.mark.parametrize("storage", [None, object(), bytearray(b"\x00"), b"\x00"])
def test_snapshot_estimate_rejects_reference_stale_or_mutable_backend(monkeypatch, storage):
    from types import SimpleNamespace
    from pllm.runtime import _native_support
    backend = None if storage is None else SimpleNamespace(Matrix=lambda *_: storage)
    monkeypatch.setattr(_native_support, "extension", lambda: backend)
    with pytest.raises(BenchmarkMemoryError, match="native snapshot storage"):
        _estimate()


def test_large_dense_model_rejected_on_32gib_before_any_values(monkeypatch):
    config = _tiny_model_config() | {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 2560, "intermediate_size": 9728, "num_hidden_layers": 36,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "vocab_size": 151936, "attention_bias": False, "attention_dropout": 0.0,
        "max_position_embeddings": 40960, "use_sliding_window": False,
        "sliding_window": None, "max_window_layers": 36, "use_cache": True}
    value = _estimate(config=config)
    assert value["components"]["per_engine_i8_and_native_bytes"] > 4 * GiB
    assert value["components"]["legacy_per_engine_i8_and_native_bytes"] > 8 * GiB
    assert value["components"]["float_quantization_work_bytes"] <= 28 * MiB
    assert all(value["docker_provider_peak_bytes"][role] > value["provider_peak_bytes"][role]
               for role in value["provider_peak_bytes"])
    # A 32 GiB machine can admit a sufficiently small workload when otherwise
    # idle. This occupied-host fixture must still reject before tensor loading.
    report = memory.admit_memory(value, _host(available=18 * GiB), backend="auto", docker_capacity=(20 * GiB, 0))
    assert report["selected_backend"] is None
    assert not any(candidate["admitted"] for candidate in report["candidates"].values())
    with pytest.raises(BenchmarkMemoryError, match="exceeds safe headroom"):
        memory.require_admission(report)


def test_docker_vm_headroom_and_native_fallback_do_not_change_pipeline():
    estimate = _estimate()
    report = memory.admit_memory(estimate, _host(), backend="auto", docker_capacity=(GiB, 0))
    assert report["selected_backend"] == "native"
    assert report["estimate"]["pipeline_digest"] == estimate["pipeline_digest"]
    wan = memory.admit_memory(estimate, _host(), backend="auto", docker_capacity=(GiB, 0), enforced_wan=True)
    assert wan["selected_backend"] is None
    assert "enforced WAN" in wan["candidates"]["native"]["reasons"][0]
    occupied = memory.admit_memory(estimate, _host(), backend="docker", docker_capacity=(8 * GiB, 7 * GiB))
    assert not occupied["admitted"]


def test_swap_and_explicit_budget_cannot_increase_available_ram():
    estimate = _estimate()
    for budget in (None, 100 * GiB):
        report = memory.admit_memory(estimate, _host(available=4 * GiB, swap_used=64 * GiB),
                                     memory_budget_bytes=budget)
        assert not report["admitted"]
        assert report["host"]["admission_budget_bytes"] == 0
    assert not memory.admit_memory(estimate, _host(), memory_budget_bytes=MiB)["admitted"]
    with pytest.raises(ValueError, match="positive"):
        memory.admit_memory(estimate, _host(), memory_budget_bytes=True)


def test_docker_capacity_uses_bytes_instead_of_container_relative_percent(monkeypatch):
    from types import SimpleNamespace
    replies = iter((SimpleNamespace(stdout=str(8 * GiB)),
                    SimpleNamespace(stdout="200.0MiB / 400MiB\n1.50GB / 2GB\n")))
    monkeypatch.setattr(memory.subprocess, "run", lambda *_a, **_k: next(replies))
    total, used = memory._docker_capacity()
    assert total == 8 * GiB
    assert 200 * MiB + 1_500_000_000 < used < 210 * MiB + 1_520_000_000
    with pytest.raises(ValueError, match="unknown Docker memory unit"):
        memory._docker_usage_bytes("nanGiB")


def test_metal_prices_unified_gpu_copies_and_only_selects_native(monkeypatch):
    monkeypatch.setattr(memory.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(memory.platform, "machine", lambda: "arm64")
    cpu = _estimate()
    gpu = _estimate(MaskedLinearCpu(Model.tiny(), kernels=AppleMetal(min_rows=2)))
    assert gpu["components"]["per_provider_metal_bytes"] > 0
    assert gpu["native_total_peak_bytes"] > cpu["native_total_peak_bytes"]
    report = memory.admit_memory(gpu, _host(), backend="auto", docker_capacity=(8 * GiB, 0))
    assert report["selected_backend"] == "native"
    assert not report["candidates"]["docker"]["admitted"]


def test_header_only_probe_does_not_materialize_tiny_weights(monkeypatch):
    import pllm.sources
    monkeypatch.setattr(pllm.sources, "_materialize_tiny_model", lambda *a: pytest.fail("allocated tensors"))
    monkeypatch.setattr(memory, "host_memory", _host)
    experiment = Experiment("memory", MaskedLinearCpu(Model.tiny()), Deployment.local(root="local://memory"),
                            ExecutionBudget(requests=1, max_input_tokens=16, max_new_tokens=2))
    report = memory.benchmark_memory(experiment)
    assert report["admitted"] and report["estimate"]["max_input_tokens"] == 16


def test_native_probe_does_not_contact_docker(monkeypatch):
    monkeypatch.setattr(memory, "host_memory", _host)
    monkeypatch.setattr(memory, "_docker_capacity", lambda: pytest.fail("contacted Docker"))
    assert memory.benchmark_memory(Model.tiny(), backend="native")["admitted"]


def test_cache_compilation_bound_is_priced_separately_from_request_limit(monkeypatch):
    monkeypatch.setattr(memory, "host_memory", _host)
    narrow = memory.benchmark_memory(Model.tiny(), max_input_tokens=16)["estimate"]
    cached = memory.benchmark_memory(Model.tiny(), max_input_tokens=16, cache_bytes=MiB,
                                     cache_bound_tokens=256)["estimate"]
    assert cached["max_input_tokens"] == 16
    assert cached["compiled_input_bound"] == 256
    assert cached["client_peak_bytes"] > narrow["client_peak_bytes"] + MiB


@pytest.mark.parametrize("count", [0, False, -1])
def test_preflight_does_not_turn_invalid_explicit_counts_into_defaults(monkeypatch, count):
    monkeypatch.setattr(memory, "host_memory", _host)
    with pytest.raises(BenchmarkMemoryError, match="bounded positive"):
        memory.benchmark_memory(Model.tiny(), max_input_tokens=count)


@pytest.mark.parametrize("cause", ["pressure", "low_availability", "swap_growth", "sampling_exception"])
def test_watchdog_retains_abort_exception_diagnostics(monkeypatch, cause):
    from types import SimpleNamespace

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected host sampling or thread execution")

    class Stop:
        def __init__(self):
            self.waits = []

        def wait(self, seconds):
            self.waits.append(seconds)
            return len(self.waits) > 1

    monkeypatch.setattr(memory, "host_memory", forbidden)
    monkeypatch.setattr(memory, "threading", SimpleNamespace(Event=Stop,
        Thread=lambda **kwargs: SimpleNamespace(start=forbidden)))
    report = {"host": {"available": 4 * GiB, "swap_used": 0, "reserve_bytes": 2 * GiB}}
    current = {"pressure": _host(
        availability_source="macos_mach_dispatch_v1",
        pressure="critical",
        available=3 * GiB,
        free=3 * GiB,
        cached=0,
        purgeable=0,
        reusable=None,
    ),
        "low_availability": _host(available=0),
        "swap_growth": _host(available=2 * GiB, swap_used=257 * MiB)}.get(cause)
    messages = {"pressure": "benchmark stopped: macOS memory pressure is critical",
        "low_availability": "benchmark stopped: host memory fell below runtime reserve",
        "swap_growth": "benchmark stopped: host swap grew by more than 256 MiB",
        "sampling_exception": "sample unavailable"}
    samples, callbacks = [], []

    def sample():
        samples.append(True)
        if current is None:
            raise RuntimeError(messages[cause])
        return current

    def abort(reason):
        callbacks.append(reason)
        assert guard.error == reason
        assert guard.error_class == ("RuntimeError" if current is None else "BenchmarkMemoryError")
        assert guard.failure_observation == (None if current is None else {
            "pressure": current.pressure, "available_bytes": current.available,
            "swap_used_bytes": current.swap_used})
        assert guard.minimum_available_bytes == (4 * GiB if current is None else current.available)
        assert guard.maximum_swap_growth_bytes == (257 * MiB if cause == "swap_growth" else 0)

    guard = memory.MemoryWatchdog(report, abort, sample=sample)
    assert guard.error_class is None and guard.error is None
    assert guard._run() is None
    assert samples == [True] and callbacks == [messages[cause]]
    assert guard._stop.waits == [0.25]
    assert guard.failure_observation == (None if current is None else {
        "pressure": current.pressure, "available_bytes": current.available,
        "swap_used_bytes": current.swap_used})
    assert guard.minimum_available_bytes == (4 * GiB if current is None else current.available)
    assert guard.maximum_swap_growth_bytes == (257 * MiB if cause == "swap_growth" else 0)


def test_watchdog_stops_on_pressure_and_new_swap_after_recovery():
    report = memory.admit_memory(_estimate(), _host(swap_used=10 * GiB))
    samples = iter((_host(swap_used=2 * GiB), _host(swap_used=2 * GiB + 257 * MiB)))
    guard = memory.MemoryWatchdog(report, lambda reason: None, sample=lambda: next(samples))
    guard.check()
    with pytest.raises(BenchmarkMemoryError, match="swap grew"):
        guard.check()
    guard = memory.MemoryWatchdog(report, lambda reason: None, sample=lambda: _host(available=GiB))
    with pytest.raises(BenchmarkMemoryError, match="runtime reserve"):
        guard.check()


@pytest.mark.asyncio
async def test_dashboard_rejection_precedes_role_creation(monkeypatch):
    from pllm.runtime import dashboard
    from pllm.runtime.planned_client import _OwnedFatalCapsule

    monkeypatch.setattr(memory, "host_memory", lambda: _host(available=9 * GiB))
    monkeypatch.setattr(dashboard, "build_roles", lambda *a, **k: pytest.fail("started provider"))
    config = dashboard.DashboardConfig(host="127.0.0.1", port=9876, model_path=None,
        model_id="tiny", default_max_output_tokens=2, history_path=":memory:", memory_budget_bytes=MiB)
    runtime = dashboard.DashboardRuntime(config, dashboard.OTelStore())
    try:
        with pytest.raises(_OwnedFatalCapsule):
            await runtime.start()
        assert not runtime.memory_preflight["admitted"]
        assert runtime._topology is None
        assert "memory preflight rejected" in runtime.snapshot()["run"]["error"]
    finally:
        await runtime.stop()


def test_cli_preflight_only_and_insufficient_budget(tmp_path):
    import subprocess
    import sys
    output = tmp_path / "admission.json"
    result = subprocess.run([sys.executable, "-m", "pllm", "benchmark", "run", "--tiny",
        "--backend", "native", "--memory-budget-mib", "1", "--preflight-only", "--output", str(output)],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert report["preflight_only"] and not report["admitted"]
    assert report["candidates"][0]["host"]["admission_budget_bytes"] == MiB


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["auto", "docker"])
async def test_selected_docker_backend_receives_legacy_safe_limits(monkeypatch, backend):
    from pllm.runtime import dashboard
    from pllm.runtime.planned_client import _OwnedFatalCapsule

    estimate = _estimate()
    admission = memory.admit_memory(estimate, _host(), backend=backend, docker_capacity=(8 * GiB, 0))
    assert admission["selected_backend"] == "docker"
    monkeypatch.setattr(memory, "execution_memory_admission", lambda *a, **k: admission)
    captured = {}
    def build(*args, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after observing admitted role configuration")
    monkeypatch.setattr(dashboard, "build_roles", build)
    runtime = dashboard.DashboardRuntime(dashboard.DashboardConfig(
        host="127.0.0.1", port=9876, model_path=None, model_id="tiny",
        default_max_output_tokens=2, history_path=":memory:", backend=backend), dashboard.OTelStore())
    try:
        with pytest.raises(_OwnedFatalCapsule):
            await runtime.start()
        assert "stop after observing admitted role configuration" in runtime.snapshot()["run"]["error"]
        assert captured["docker"]
        assert captured["memory_limits"] == estimate["docker_provider_peak_bytes"]
        assert captured["memory_limits"] != estimate["provider_peak_bytes"]
    finally:
        await runtime.stop()


def test_watchdog_abort_callback_is_once_and_retires_thread():
    import threading
    report = memory.admit_memory(_estimate(), _host())
    called, reasons = threading.Event(), []
    samples = iter((_host(), _host(available=GiB)))
    def abort(reason):
        reasons.append(reason)
        called.set()
    guard = memory.MemoryWatchdog(report, abort, sample=lambda: next(samples))
    guard.start()
    assert called.wait(2)
    guard.close()
    assert len(reasons) == 1 and "runtime reserve" in reasons[0]
    assert not guard._thread.is_alive()


@pytest.mark.integration
@pytest.mark.skipif(memory.platform.system() != "Darwin" or memory.platform.machine() != "arm64",
                    reason="native Apple Metal")
def test_native_cpu_metal_benchmark_fallback_preserves_output(monkeypatch):
    pytest.importorskip("mlx.core")
    from pathlib import Path
    import runpy
    targets = runpy.run_path(str(Path(__file__).parents[1] / "examples/benchmarks/memory_safety.py"))
    from pllm.runtime.benchmark_cli import run_loopback_benchmark
    from pllm.runtime.dashboard import DashboardRuntime
    errors = []
    finish = DashboardRuntime._finish_run
    def collect_error(self, capture, status, error):
        if error is not None:
            errors.append(f"{type(error).__name__}: {error}")
        return finish(self, capture, status, error)
    monkeypatch.setattr(DashboardRuntime, "_finish_run", collect_error)
    monkeypatch.setattr(memory, "_docker_capacity", lambda: (GiB, 0))
    reports = []
    for experiment in (targets["cpu"], targets["metal"]):
        try:
            report = run_loopback_benchmark(model="unused", model_id=None, tiny=False,
                prompt="Hi", max_output_tokens=2, warmups=0, repetitions=1, timeout_seconds=90,
                experiment=experiment, backend="auto", temperature=0, capture_output_digest=True,
                _cohort_salt=b"memory-safety-matched-test")
        except RuntimeError as exc:
            pytest.fail(str(errors) if errors else str(exc))
        assert report["configuration"]["provider_backend"] == "native"
        assert report["checks"]["passed"]
        assert report["memory_preflight"]["selected_backend"] == "native"
        assert not report["memory_guard"]["tripped"]
        reports.append(report)
    assert (reports[0]["runs"][0]["generation"]["output_text_digest"]
            == reports[1]["runs"][0]["generation"]["output_text_digest"])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_runtime_pressure_abort_retires_real_native_roles(monkeypatch):
    import asyncio
    import threading
    import time
    import psutil
    from pllm.runtime.dashboard import DashboardConfig, DashboardRuntime, OTelStore
    trip = threading.Event()
    sample = memory.host_memory
    def pressure():
        current = sample()
        return HostMemory(current.total, 1, current.swap_used, current.disk_free) if trip.is_set() else current
    monkeypatch.setattr(memory, "host_memory", pressure)
    runtime = DashboardRuntime(DashboardConfig(host="127.0.0.1", port=9876, model_path=None,
        model_id="memory-abort", default_max_output_tokens=2, history_path=":memory:",
        backend="native", memory_input_tokens=32, startup_inventory_rows=1), OTelStore())
    try:
        await runtime.start()
        assert runtime.memory_preflight["admitted"]
        assert runtime._topology is not None and runtime._topology.started
        pids = [status.pid for status in runtime._topology.statuses]
        assert len(pids) == 2 and all(pid is not None for pid in pids)
        trip.set()
        deadline = time.monotonic() + 10
        while any(psutil.pid_exists(pid) for pid in pids) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert not any(psutil.pid_exists(pid) for pid in pids)
        assert "runtime reserve" in runtime._memory_guard.error
    finally:
        await runtime.stop()
    assert not runtime._memory_guard._thread.is_alive()


@pytest.mark.integration
def test_benchmark_retires_response_owned_kv_and_preserves_prefix_reuse(monkeypatch):
    from pllm.protocols import ClientBundleTransport
    from pllm.preparation import PreparedInventory
    from pllm.quantization import SymmetricPerRow
    from pllm.state import ClientPrefixReuse
    from pllm.runtime.benchmark_cli import run_loopback_benchmark
    from pllm.runtime.dashboard import DashboardRuntime
    requests = 2  # Fill the prefix cache, then reuse it.
    experiment = Experiment("bounded-client-history", MaskedLinearCpu(Model.tiny(model_id="bounded-client-history"),
        delivery=ClientBundleTransport("artifacts", storage="paged"),
        inventory=PreparedInventory("request-sized", rows=1, refill="on-demand"),
        quantization=SymmetricPerRow(causal_reduction="prefix_f32"),
        cache=ClientPrefixReuse(fixed_input_tokens=64, max_bytes=MiB)),
        Deployment.local(root="local://bounded-client-history"),
        ExecutionBudget(requests=requests, max_input_tokens=64, max_new_tokens=2))
    observed, errors, audits = [], [], []
    finish = DashboardRuntime._finish_run
    def capture(self, run, status, error):
        core = self._client._core
        observed.append((len(core._transformer_conversations), len(core.cache)))
        audits.append(self._client.privacy_audit.to_dict())
        if error is not None:
            errors.append(str(error))
        return finish(self, run, status, error)
    monkeypatch.setattr(DashboardRuntime, "_finish_run", capture)
    try:
        report = run_loopback_benchmark(model="unused", model_id=None, tiny=False,
            prompt="Hi", max_output_tokens=2, warmups=0, repetitions=requests, timeout_seconds=90,
            experiment=experiment, backend="native", temperature=0, capture_output_digest=True,
            _cohort_salt=b"bounded-client-history")
    except RuntimeError as exc:
        pytest.fail(str(errors) if errors else str(exc))
    assert not errors and report["checks"]["passed"]
    assert observed == [(0, 0)] * requests
    assert len({row["generation"]["output_text_digest"] for row in report["runs"]}) == 1
    assert audits[1]["prefill_cache_hits"] > audits[0]["prefill_cache_hits"]
