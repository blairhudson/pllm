"""Generated checkpoints and explicit bridge doubles; no SDK serving qualification."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
import struct

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from pllm import Deployment, ExecutionBudget, Model, _native, model_loader
from pllm.configuration import Experiment
from pllm.profiles import FuseFssSourceCpu
from pllm.runtime import fss_source as source
from pllm.runtime.safetensors_store import SafeTensorStore

GPT = "fusefss.gpt2-complete-ring50-q12.v1"
ROPE = "fusefss.dense-rope-ring50-q12.v1"
CHECKED = "fusefss.dense-rope-checked-ranges-ring50-q12.v1"
REAL_BRIDGE = callable(getattr(_native, "fss_source_contract", None)) and callable(getattr(_native, "FssSourceBuilder", None))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


@pytest.fixture
def funded_loader(monkeypatch):
    """Frozen-binding/producer tests with NO native methods or filesystem reads."""
    from types import SimpleNamespace as NS
    from pllm.runtime.servers import _FundedSourceLifetime

    exp = experiment(Path("unread"), profile=CHECKED, rows=15, outputs=1,
                     capacity="decoder", online_schedule="tensor-v1")
    record = {"capacity": "decoder", "source_float32_bytes": 4,
              "numeric_profile": CHECKED, "source_shapes": {}}
    frozen = source.FrozenFssSource(None, Path("unread"), b"saved", b"{}", b"{}",
        canonical(record), "a" * 64, "b" * 64, "c" * 64, b"{}", b"{}", b"{}", (), ())
    state = NS(exp=exp, source=frozen, events=[], stop=False, before_call=None,
               after_call=None, fail_constructor=False, fail_close=False, close_calls=0)
    payload = _FundedSourceLifetime(frozen, dict(frozen.snapshot_pins))
    state.payload = payload
    monkeypatch.setattr(source, "_experiment", lambda actual: (b"saved", None, CHECKED, "decoder"))
    monkeypatch.setattr(source, "_resolved_experiment", lambda actual:
        source._FssAdmission(b"saved", None, source._policy(exp), None))

    def contract(self, actual, rows, outputs, *, admission=None):
        assert self is frozen and actual is exp
        assert (rows, outputs) == (14, 1)
        state.events.append("contract14/1")
        return canonical(record)

    monkeypatch.setattr(source, "_runtime_contract_in_metadata", contract)
    monkeypatch.setattr(source, "_locked", lambda *args: ("a" * 64, "b" * 64, {}))
    monkeypatch.setattr(source, "resolve_client_source", lambda *a, **k: pytest.fail("fresh resolution"))
    monkeypatch.setattr(source, "_rotary_specs", lambda record: [])

    def store(*args, _custody=None):
        state.events.append("store")
        _custody.begin()
        owner = NS(clear_cache=lambda: state.events.append("store.close"))
        _custody.acquired(0, owner)
        return owner, ()

    monkeypatch.setattr(source, "_store", store)

    class Builder:
        def __init__(self, *args, **kwargs):
            assert payload.active and payload.owners[0] is not None
            state.events.append("constructor")
            if state.fail_constructor:
                raise ValueError("constructor primary")

        def describe_tensor(self, **options):
            assert payload.active and payload.owners[1] is self
            state.events.append("native.describe")
            if state.after_call is not None:
                state.after_call()
            return {"extent": "partial", "resources": {"work": (1 << 127) + 7},
                "first_material_refusal": {"limit": 19}, "material_wire_bytes": None}

        def close(self):
            state.close_calls += 1
            state.events.append("builder.close")
            if state.fail_close:
                raise ValueError("native close consumed then raised")

    monkeypatch.setattr(_native, "FssSourceBuilder", Builder)

    def run(**overrides):
        options = dict(_source=frozen, _expected_pins=payload.pins, _custody=payload,
            input_rows=14, outputs=1, cancelled=lambda: state.stop,
            on_failure=lambda: state.events.append("failure"))
        options.update(overrides)
        return source.describe_source(exp, **options)

    state.run = run
    yield state
    if not payload.active and not payload.unknown:
        payload.close()  # Explicit teardown of mock owners only, no reservation.


def test_funded_description_reuses_frozen_source_pins_and_defers_owned_cleanup(funded_loader):
    state = funded_loader
    description = state.run()
    assert description["material_wire_bytes"] is None and description["extent"] == "partial"
    assert description["first_material_refusal"] == {"limit": 19}
    assert state.events == ["contract14/1", "store", "constructor", "native.describe"]
    assert state.payload.source is state.source and not state.payload.retired
    assert state.payload.owners[1] is not None
    state.payload.close()
    state.payload.close()
    assert state.close_calls == 1
    assert state.events[-2:] == ["builder.close", "store.close"]


@pytest.mark.parametrize("cut", ["pins", "type"])
def test_funded_description_rejects_source_binding_before_productive_work(funded_loader, cut):
    state = funded_loader
    options = {"_expected_pins": {}} if cut == "pins" else {"_source": object()}
    with pytest.raises((TypeError, source.FssSourceError)):
        state.run(**options)
    assert state.events == ["failure"]


@pytest.mark.parametrize("cut", ["before", "after"])
def test_funded_description_checks_stop_on_both_sides_of_blocking_call(funded_loader, cut):
    state = funded_loader
    if cut == "before":
        state.stop = True
    else:
        state.after_call = lambda: setattr(state, "stop", True)
    with pytest.raises(source.FssSourceError, match="cancelled"):
        state.run()
    assert ("native.describe" in state.events) == (cut == "after")
    assert state.events[-1] == "failure"
    assert "builder.close" not in state.events
    state.payload.close()
    assert state.close_calls == (cut == "after")


def test_funded_description_constructor_unknown_never_refunds_or_retries(funded_loader):
    from pllm.runtime.servers import TopologyError
    state = funded_loader
    state.fail_constructor = True
    with pytest.raises(ValueError, match="constructor primary"):
        state.run()
    assert state.payload.active and state.payload.owners[0] is not None
    with pytest.raises(TopologyError, match="retirement unknown"):
        state.payload.close()
    assert state.close_calls == 0 and "store.close" not in state.events


def test_loaded_native_consume_then_raise_never_becomes_closed_or_empty_ack():
    from types import SimpleNamespace as NS
    calls = []

    def close():
        calls.append("consumed")
        raise ValueError("native consumed then raised")

    loaded = source.LoadedFssSource(None, b"{}", NS(close=close), b"{}", b"{}")
    with pytest.raises(ValueError, match="native consumed"):
        loaded.close()
    assert not loaded._closed and loaded._close_unknown
    with pytest.raises(source.FssSourceError, match="retirement unknown"):
        loaded.close()
    assert calls == ["consumed"]


def test_loaded_native_false_close_is_not_retirement_ack():
    from types import SimpleNamespace as NS
    calls = []

    def close():
        calls.append("close")
        return False

    loaded = source.LoadedFssSource(None, b"{}", NS(close=close), b"{}", b"{}")
    with pytest.raises(source.FssSourceError, match="did not acknowledge"):
        loaded.close()
    assert not loaded._closed and loaded._close_unknown
    with pytest.raises(source.FssSourceError, match="retirement unknown"):
        loaded.close()
    assert calls == ["close"]


@pytest.mark.skipif(not REAL_BRIDGE, reason="requires native FSS source bridge")
@pytest.mark.parametrize("work_policy", [None, "mixed-work-40"])
@pytest.mark.parametrize("observe_peer_frames", [False, True])
def test_native_description_is_scalar_and_consumes_success_and_failure(tmp_path, work_policy, observe_peer_frames):
    config, originals = write_checkpoint(tmp_path, vocabulary=3, all_f32=True)
    builder = _native.FssSourceBuilder(canonical(config), 1, 1, GPT)
    for name, (dtype, payload) in sorted(originals.items()):
        builder.append(name, dtype, 0, payload)
    # Invalid policy parsing does not begin native execution or retire custody.
    with pytest.raises(ValueError, match="^FuseFSS unsupported source-description work policy$"):
        builder.describe_tensor(work_policy="unknown")
    builder.metadata()
    for invalid_bool in [None, 0, 1, "true", []]:
        with pytest.raises(ValueError, match="^FuseFSS observe_peer_frames requires bool$"):
            builder.describe_tensor(observe_peer_frames=invalid_bool)
        builder.metadata()
    options = {} if work_policy is None else {"work_policy": work_policy}
    if observe_peer_frames:
        options["observe_peer_frames"] = True
    description = builder.describe_tensor(**options)
    assert type(description) is dict
    assert description["schema"] == "pllm.fss.source_description.v1"
    assert description["extent"] == "complete"
    assert description["first_material_refusal"] is None
    assert description["stop_error"] is None
    assert description["stop_context"] is None
    assert description["material_wire_bytes"] is None
    assert description["resources"]["private_material_cumulative_bytes"] > 0
    assert description["resources"]["peak_native_bytes"] > 0
    if work_policy is None:
        assert "work_policy" not in description and "work_ceiling" not in description
    else:
        assert description["work_policy"] == work_policy
        assert description["work_ceiling"] == 1 << 40
    if observe_peer_frames:
        assert description["observe_peer_frames"] is True
        assert description["first_frame_refusal"] is None
        assert description["first_frame_selection"] is None
    else:
        assert not {"observe_peer_frames", "first_frame_refusal", "first_frame_selection"} & description.keys()

    def scalars(value):
        if type(value) is dict:
            assert all(type(key) is str for key in value)
            for item in value.values():
                scalars(item)
        else:
            assert value is None or type(value) in (int, str, bool)
    scalars(description)
    assert not {"program", "source", "capsule", "execution_binding", "obligations"} & description.keys()
    with pytest.raises(ValueError, match="retired"):
        builder.describe_tensor(**options)
    with pytest.raises(ValueError, match="retired"):
        builder.metadata()
    failed = _native.FssSourceBuilder(canonical(config), 1, 1, GPT)
    with pytest.raises(ValueError, match="Context.*source_seal.*source_assembly"):
        failed.describe_tensor(**options)
    with pytest.raises(ValueError, match="retired"):
        failed.describe_tensor(**options)
    with pytest.raises(ValueError, match="retired"):
        failed.metadata()


@pytest.mark.skipif(not REAL_BRIDGE, reason="requires native FSS source bridge")
@pytest.mark.parametrize("work_policy", [None, "mixed-work-40"])
@pytest.mark.parametrize("observe_peer_frames", [False, True])
def test_describe_source_reuses_import_without_client_or_manifest(tmp_path, work_policy, observe_peer_frames):
    write_checkpoint(tmp_path, vocabulary=3, all_f32=True)
    phases = []
    description = source.describe_source(experiment(tmp_path, rows=1, outputs=1,
                                                   online_schedule="tensor-v1"), lifecycle=phases.append,
                                         work_policy=work_policy, observe_peer_frames=observe_peer_frames)
    assert type(description) is dict
    assert description["extent"] == "complete"
    assert description["material_wire_bytes"] is None
    assert "source_recheck" in phases
    assert phases[-1] == "source_description"
    assert "source_manifest" not in phases
    assert "qualification_seal" not in phases
    if work_policy is None:
        assert "work_policy" not in description and "work_ceiling" not in description
    else:
        assert (description["work_policy"], description["work_ceiling"]) == (work_policy, 1 << 40)
    if observe_peer_frames:
        assert description["observe_peer_frames"] is True
        assert description["first_frame_refusal"] is None
        assert description["first_frame_selection"] is None
    else:
        assert not {"observe_peer_frames", "first_frame_refusal", "first_frame_selection"} & description.keys()


@pytest.mark.skipif(not REAL_BRIDGE, reason="requires native FSS source bridge")
def test_describe_source_native_request_override_preserves_saved_envelope(tmp_path):
    write_checkpoint(tmp_path, vocabulary=3, all_f32=True)
    exp = experiment(tmp_path, rows=15, outputs=1, online_schedule="tensor-v1")
    saved = exp.canonical_bytes()
    phases = []

    description = source.describe_source(
        exp, input_rows=14, outputs=1, lifecycle=phases.append,
    )

    assert exp.canonical_bytes() == saved
    assert exp.budget.max_input_tokens == 15
    assert exp.budget.max_new_tokens == 1
    assert exp.pipeline.components["linear"].params["numeric_profile"] == GPT
    assert type(description) is dict
    assert description["schema"] == "pllm.fss.source_description.v1"
    assert description["extent"] == "complete"
    assert description["stop_error"] is None
    assert description["stop_context"] is None
    assert description["resources"]["private_material_cumulative_bytes"] > 0
    assert description["resources"]["peak_native_bytes"] > 0
    assert description["material_wire_bytes"] is None
    assert "work_policy" not in description
    assert "work_ceiling" not in description
    assert "source_recheck" in phases
    assert phases[-1] == "source_description"
    assert "source_manifest" not in phases
    assert "qualification_seal" not in phases


@pytest.mark.parametrize("work_policy", ["default", "mixed-work-41", "", True, 40])
def test_description_invalid_work_policy_precedes_cold_load(monkeypatch, work_policy):
    def forbidden_load(*args, **kwargs):
        pytest.fail("invalid policy must not enter source loading")
    monkeypatch.setattr(source, "_load_source", forbidden_load)
    with pytest.raises(ValueError, match="^FuseFSS unsupported source-description work policy$"):
        source.describe_source(object(), work_policy=work_policy)


@pytest.mark.parametrize("observe_peer_frames", [None, 0, 1, "true", []])
def test_description_invalid_frame_observer_precedes_cold_load(monkeypatch, observe_peer_frames):
    def forbidden_load(*args, **kwargs):
        pytest.fail("invalid frame option must not enter source loading")
    monkeypatch.setattr(source, "_load_source", forbidden_load)
    with pytest.raises(ValueError, match="^FuseFSS observe_peer_frames requires bool$"):
        source.describe_source(object(), observe_peer_frames=observe_peer_frames)


class _DescriptionInt(int):
    pass


@pytest.fixture
def description_boundary(tmp_path, monkeypatch):
    """Pure loader-boundary spies; no source acquisition or native fixture."""
    def install(*, rows=3, outputs=3, online_schedule="tensor-v1"):
        exp = experiment(tmp_path, rows=rows, outputs=outputs, online_schedule=online_schedule)
        events = []

        def validate(actual):
            assert actual is exp
            events.append("experiment")
            return b"admitted", None, GPT, "capsule"

        def no_acquisition(*args, **kwargs):
            events.append("acquisition")
            pytest.fail("geometry refusal must precede resolver/store/builder acquisition")

        monkeypatch.setattr(source, "_experiment", validate)
        def resolve(actual):
            encoded, model, _, _ = validate(actual)
            return source._FssAdmission(encoded, model, source._policy(actual), None)
        monkeypatch.setattr(source, "_resolved_experiment", resolve)
        monkeypatch.setattr(source, "resolve_client_source", no_acquisition)
        monkeypatch.setattr(source, "_store", no_acquisition)
        monkeypatch.setattr(_native, "FssSourceBuilder", no_acquisition, raising=False)
        return exp, events
    return install


@pytest.mark.parametrize("geometry", [{}, {"input_rows": None, "outputs": None}])
def test_description_default_geometry_preserves_exact_loader_kwargs(monkeypatch, geometry):
    exp, result = object(), object()
    cancelled, lifecycle, on_failure = object(), object(), object()
    calls = []

    def load(actual, **kwargs):
        assert actual is exp
        calls.append(kwargs)
        return result

    monkeypatch.setattr(source, "_load_source", load)
    assert source.describe_source(exp, cancelled=cancelled, lifecycle=lifecycle,
                                  on_failure=on_failure, **geometry) is result
    assert calls == [{"expected_pins": None, "cancelled": cancelled, "lifecycle": lifecycle,
                      "on_failure": on_failure, "describe_only": True,
                      "work_policy": None, "observe_peer_frames": False}]


@pytest.mark.parametrize("geometry", [
    {"input_rows": 14, "outputs": 1}, {"input_rows": 15, "outputs": 1},
    {"input_rows": 14}, {"outputs": 1},
    {"input_rows": 14, "outputs": None}, {"input_rows": None, "outputs": 1},
])
def test_description_override_forwards_options_unchanged(monkeypatch, geometry):
    exp, result = object(), object()
    cancelled, lifecycle, on_failure = object(), object(), object()
    calls = []

    def load(actual, **kwargs):
        assert actual is exp
        calls.append(kwargs)
        return result

    monkeypatch.setattr(source, "_load_source", load)
    assert source.describe_source(exp, cancelled=cancelled, lifecycle=lifecycle,
        on_failure=on_failure, work_policy="mixed-work-40", observe_peer_frames=True,
        **geometry) is result
    assert calls == [{"expected_pins": None, "input_rows": geometry.get("input_rows"),
        "outputs": geometry.get("outputs"), "cancelled": cancelled, "lifecycle": lifecycle,
        "on_failure": on_failure, "describe_only": True, "work_policy": "mixed-work-40",
        "observe_peer_frames": True}]


@pytest.mark.parametrize("budget_outputs,geometry,expected", [
    (1, {"input_rows": 14, "outputs": 1}, (14, 1)),
    (1, {"input_rows": 15, "outputs": 1}, (15, 1)),
    (2, {"input_rows": 14}, (14, 2)),
    (2, {"input_rows": 14, "outputs": None}, (14, 2)),
    (2, {"outputs": 1}, (15, 1)),
    (2, {"input_rows": None, "outputs": 1}, (15, 1)),
])
def test_description_override_inherits_budget_at_loader_boundary(
        monkeypatch, description_boundary, budget_outputs, geometry, expected):
    exp, events = description_boundary(rows=15, outputs=budget_outputs)
    budget = exp.budget
    envelope = source._request_envelope

    def check(actual, rows, outputs):
        assert actual is exp
        assert (rows, outputs) == expected
        events.append("envelope")
        return envelope(actual, rows, outputs)

    def resolve(actual, **kwargs):
        assert actual is exp and actual.budget is budget
        assert (budget.max_input_tokens, budget.max_new_tokens) == (15, budget_outputs)
        assert kwargs["expected_pins"] is None
        assert kwargs["lifecycle"] is None
        events.append("resolver")
        raise source.FssSourceError("test resolver boundary")

    monkeypatch.setattr(source, "_request_envelope", check)
    monkeypatch.setattr(source, "resolve_client_source", resolve)
    with pytest.raises(source.FssSourceError, match="^test resolver boundary$"):
        source.describe_source(exp, **geometry)
    assert events == ["experiment", "envelope", "resolver"]


@pytest.mark.parametrize("dimension", ["input_rows", "outputs"])
@pytest.mark.parametrize("value", [True, False, _DescriptionInt(1), 1.0, "1", 0, -1])
def test_description_invalid_override_precedes_acquisition(
        monkeypatch, description_boundary, dimension, value):
    exp, events = description_boundary()
    monkeypatch.setattr(source, "_request_envelope", forbidden)
    phases, failures = [], []
    with pytest.raises(source.FssSourceError, match="^FuseFSS invalid request geometry$"):
        source.describe_source(exp, **{dimension: value}, lifecycle=phases.append,
                               on_failure=lambda: failures.append("failure"))
    assert events == ["experiment"]
    assert phases == ["qualification_metadata"]
    assert failures == ["failure"]


@pytest.mark.parametrize("geometry", [
    {"input_rows": 4}, {"outputs": 4}, {"input_rows": 4, "outputs": 4},
])
def test_description_saved_envelope_precedes_acquisition(description_boundary, geometry):
    exp, events = description_boundary()
    phases, failures = [], []
    with pytest.raises(source.FssSourceError, match="^FuseFSS request exceeds saved envelope$"):
        source.describe_source(exp, **geometry, lifecycle=phases.append,
                               on_failure=lambda: failures.append("failure"))
    assert events == ["experiment"]
    assert phases == ["qualification_metadata"]
    assert failures == ["failure"]


@pytest.mark.parametrize("geometry", [
    {"input_rows": 17, "outputs": 1}, {"input_rows": 16, "outputs": 2},
    {"input_rows": 1, "outputs": 5},
])
def test_description_scalar_overflow_precedes_envelope_and_acquisition(
        monkeypatch, description_boundary, geometry):
    exp, events = description_boundary()
    monkeypatch.setattr(source, "_request_envelope", forbidden)
    with pytest.raises(source.FssSourceError, match="^FuseFSS invalid request geometry$"):
        source.describe_source(exp, **geometry)
    assert events == ["experiment"]


@pytest.mark.parametrize("geometry", [{}, {"input_rows": None, "outputs": None}])
def test_description_default_skips_early_envelope(monkeypatch, description_boundary, geometry):
    exp, events = description_boundary()
    monkeypatch.setattr(source, "_request_envelope", forbidden)

    def resolve(*args, **kwargs):
        events.append("resolver")
        raise source.FssSourceError("test resolver boundary")

    monkeypatch.setattr(source, "resolve_client_source", resolve)
    with pytest.raises(source.FssSourceError, match="^test resolver boundary$"):
        source.describe_source(exp, **geometry)
    assert events == ["experiment", "resolver"]


@pytest.mark.parametrize("stage,message,expected_events,expected_phases,expected_failures", [
    ("work_policy", "unsupported source-description work policy", [], [], []),
    ("peer_frames", "observe_peer_frames requires bool", [], [], []),
    ("lifecycle", "test lifecycle failure", [], ["qualification_metadata"], ["failure"]),
    ("cancelled", "source import cancelled", [], ["qualification_metadata"], ["failure"]),
    ("experiment", "test Experiment failure", ["experiment"], ["qualification_metadata"], ["failure"]),
    ("schedule", "description requires tensor-v1 or tensor-rms-v1", ["experiment"], ["qualification_metadata"], ["failure"]),
])
def test_description_override_preserves_error_precedence(
        monkeypatch, description_boundary, stage, message, expected_events, expected_phases,
        expected_failures):
    exp, events = description_boundary(online_schedule="serial" if stage == "schedule" else "tensor-v1")
    phases, failures = [], []

    def lifecycle(phase):
        phases.append(phase)
        if stage == "lifecycle":
            raise source.FssSourceError("test lifecycle failure")

    def validate(actual):
        assert actual is exp
        events.append("experiment")
        raise source.FssSourceError("test Experiment failure")

    if stage == "experiment":
        monkeypatch.setattr(source, "_experiment", validate)
    monkeypatch.setattr(source, "_request_envelope", forbidden)
    with pytest.raises(source.FssSourceError, match=f"^FuseFSS {message}$" if stage in {
            "work_policy", "peer_frames", "cancelled", "schedule"} else f"^{message}$"):
        source.describe_source(exp, input_rows=0, outputs=0, lifecycle=lifecycle,
            cancelled=lambda: stage == "cancelled", on_failure=lambda: failures.append("failure"),
            work_policy="unknown" if stage == "work_policy" else None,
            observe_peer_frames=None if stage in {"work_policy", "peer_frames"} else False)
    assert events == expected_events
    assert phases == expected_phases
    assert failures == expected_failures


@pytest.fixture
def inert_frozen_source():
    """Inert metadata object for runtime gate order; never touches source files."""
    return source.FrozenFssSource(None, Path("unused"), b"admitted", b"{}", b"{}", b"{}",
                                  "a" * 64, "b" * 64, "c" * 64, b"", b"{}", b"{}", (), ())


def test_runtime_contract_identity_precedes_shared_envelope(
        monkeypatch, description_boundary, inert_frozen_source):
    exp, events = description_boundary()
    monkeypatch.setattr(source, "_resolved_experiment", lambda actual:
        source._FssAdmission(b"different", None, source._policy(exp), None))
    monkeypatch.setattr(source, "_request_envelope", forbidden)
    monkeypatch.setattr(source, "_document", forbidden)
    with pytest.raises(source.FssSourceError, match="^FuseFSS requires exact admitted Experiment$"):
        inert_frozen_source.runtime_contract(exp, 0, 0)
    assert events == []


@pytest.mark.parametrize("rows,outputs", [
    (True, 1), (1, False), (_DescriptionInt(1), 1), (1, _DescriptionInt(1)),
    (1.0, 1), (1, 1.0), ("1", 1), (1, "1"),
    (0, 1), (1, 0), (-1, 1), (1, -1), (4, 1), (1, 4),
])
def test_runtime_contract_shared_envelope_precedes_source_integrity(
        monkeypatch, description_boundary, inert_frozen_source, rows, outputs):
    exp, events = description_boundary()
    monkeypatch.setattr(source, "_document", forbidden)
    monkeypatch.setattr(source, "_unchanged", forbidden)
    monkeypatch.setattr(source, "_contract", forbidden)
    with pytest.raises(source.FssSourceError, match="^FuseFSS request exceeds saved envelope$"):
        inert_frozen_source.runtime_contract(exp, rows, outputs)
    assert events == ["experiment"]


def test_runtime_contract_shared_envelope_then_source_integrity(
        monkeypatch, description_boundary, inert_frozen_source):
    exp, events = description_boundary()
    envelope = source._request_envelope

    def check(actual, rows, outputs):
        events.append("envelope")
        return envelope(actual, rows, outputs)

    def document(*args, **kwargs):
        events.append("source_integrity")
        raise source.FssSourceError("test integrity boundary")

    monkeypatch.setattr(source, "_request_envelope", check)
    monkeypatch.setattr(source, "_document", document)
    monkeypatch.setattr(source, "_unchanged", forbidden)
    monkeypatch.setattr(source, "_contract", forbidden)
    with pytest.raises(source.FssSourceError, match="^test integrity boundary$"):
        inert_frozen_source.runtime_contract(exp, 2, 2)
    assert events == ["experiment", "envelope", "source_integrity"]


def inventory(config, profile):
    """Independent source-storage fixture: complete one-block GPT-2/Qwen3 shapes."""
    h, v = config.get("n_embd", config.get("hidden_size")), config["vocab_size"]
    if profile == GPT:
        shapes = {"transformer.wte.weight": [v, h], "transformer.wpe.weight": [config["n_positions"], h]}
        for norm in ("transformer.h.0.ln_1", "transformer.h.0.ln_2", "transformer.ln_f"):
            shapes.update({norm + ".weight": [h], norm + ".bias": [h]})
        for name, shape in (("attn.c_attn", [h, 3*h]), ("attn.c_proj", [h, h]),
                            ("mlp.c_fc", [h, 2*h]), ("mlp.c_proj", [2*h, h])):
            shapes["transformer.h.0." + name + ".weight"] = shape
            shapes["transformer.h.0." + name + ".bias"] = [shape[-1]]
        layouts = {name: "features" if len(shape) == 1 else
                   "rows_features" if name in {"transformer.wte.weight", "transformer.wpe.weight"} else
                   "input_output" for name, shape in shapes.items()}
    else:
        shapes = {"model.embed_tokens.weight": [v, h], "model.norm.weight": [h]}
        for norm in ("input_layernorm", "post_attention_layernorm"):
            shapes["model.layers.0." + norm + ".weight"] = [h]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes["model.layers.0.self_attn." + proj + ".weight"] = [h, h]
        for norm in ("q_norm", "k_norm"):
            shapes["model.layers.0.self_attn." + norm + ".weight"] = [h]
        for name, shape in (("gate_proj", [2*h, h]), ("up_proj", [2*h, h]), ("down_proj", [h, 2*h])):
            shapes["model.layers.0.mlp." + name + ".weight"] = shape
        layouts = {name: "features" if len(shape) == 1 else
                   "rows_features" if name == "model.embed_tokens.weight" else "output_input"
                   for name, shape in shapes.items()}
    if not config.get("tie_word_embeddings", True):
        shapes["lm_head.weight"], layouts["lm_head.weight"] = [v, h], "output_input"
    return shapes, layouts


def write_checkpoint(root, *, profile=GPT, vocabulary=32, tied=True, all_f32=False, all_dtype=None):
    root.mkdir(parents=True, exist_ok=True)
    config = {"model_type": "gpt2", "n_layer": 1, "n_embd": 4, "n_head": 1, "n_inner": 8,
              "n_positions": 16, "vocab_size": vocabulary, "activation_function": "gelu_new",
              "layer_norm_epsilon": 1e-5, "bos_token_id": 0, "eos_token_id": 1,
              "tie_word_embeddings": tied}
    if profile in {ROPE, CHECKED}:
        config = {"model_type": "qwen3", "num_hidden_layers": 1, "hidden_size": 4,
                  "intermediate_size": 8, "num_attention_heads": 1, "num_key_value_heads": 1,
                  "head_dim": 4, "max_position_embeddings": 16, "vocab_size": vocabulary,
                  "hidden_act": "silu", "rms_norm_eps": 1e-6, "rope_theta": 10000,
                  "attention_bias": False, "attention_dropout": 0.0,
                  "use_sliding_window": False, "use_cache": True, "max_window_layers": 1,
                  "tie_word_embeddings": tied, "bos_token_id": 0, "eos_token_id": 1}
    (root / "config.json").write_text(json.dumps(config, indent=2))
    vocab = {"<bos>": 0, "<eos>": 1, "<unk>": 2}
    vocab.update({f"t{i}": i for i in range(3, vocabulary)})
    Tokenizer(WordLevel(vocab, unk_token="<unk>")).save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_bytes(canonical({"model_max_length": 16, "add_bos_token": False}))
    shapes, _ = inventory(config, profile)
    header, payload, originals = {}, bytearray(), {}
    for index, (name, shape) in enumerate(sorted(shapes.items())):
        dtype = all_dtype or ("F32" if all_f32 else ("F32", "F16", "BF16")[index % 3])
        raw = bytearray()
        for i in range(math.prod(shape)):
            value = 1.0 if len(shape) == 1 and name.endswith("weight") else (0.0, -0.0, 0.125, -0.125)[i % 4]
            if dtype == "BF16":
                raw.extend(struct.pack("<H", struct.unpack("<I", struct.pack("<f", value))[0] >> 16))
            else:
                raw.extend(struct.pack("<f" if dtype == "F32" else "<e", value))
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload.extend(raw)
        originals[name] = (dtype, bytes(raw))
    write_tensor_file(root / "model.safetensors", header, payload)
    return config, originals


def write_tensor_file(path, header, payload):
    encoded = canonical(header)
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


@pytest.mark.parametrize("with_index", [False, True])
def test_store_retires_document_roots_before_next_read_and_store(tmp_path, monkeypatch, with_index):
    """Observe root death and CPython 3.11–3.13 nested production-ref retirement."""
    import sys
    import weakref

    shards = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
    tensors = (("first.weight", [2, 3], "F32", 24), ("last.weight", [3], "BF16", 6))
    locations, expected_specs, identities = {}, {}, []
    for filename, (name, shape, dtype, size) in zip(shards, tensors):
        header = {"__metadata__": {"format": "pt"},
                  name: {"shape": shape, "dtype": dtype, "data_offsets": [0, size]}}
        write_tensor_file(tmp_path / filename, header, b"\0" * size)
        identity = source.io._checkpoint_identity(tmp_path / filename)
        identities.append((filename, identity))
        expected_specs[name] = (filename, tuple(shape), dtype, identity[9] - size, size)
        locations[name] = filename
    index_name = "model.safetensors.index.json"
    if with_index:
        (tmp_path / index_name).write_bytes(canonical({
            "weight_map": locations, "unknown_extra": {"nested": ["accepted", {"version": 1}]}}))
        identities.append((index_name, source.io._checkpoint_identity(tmp_path / index_name)))
    identities = tuple(identities)
    contract = {"source_shapes": {name: shape for name, shape, _, _ in tensors}}
    document, read_range = source._document, source.io._read_range
    read_bounded, admitted_store = source.io._read_bounded, source.checkpoint_shards._AdmittedTensorStore
    shard_refs, shard_bundles, index_refs, events = [], [], [], []

    class TrackedDict(dict):
        pass

    def observer_bundle(root):
        # Helper locals retire before any boundary measurement.
        last_name = next(name for name in reversed(root) if name != "__metadata__")
        item = root[last_name]
        return {"metadata": root["__metadata__"], "item": item, "offsets": item["data_offsets"]}

    def assert_shards_retired():
        assert all(ref() is None for ref in shard_refs)
        for bundle in shard_bundles:
            if not bundle:
                continue
            # Strong observer ownership deliberately delays nested object death.
            # Direct subscripts: only bundle ownership plus getrefcount argument.
            # Save counts before assert rewriting can introduce operand aliases.
            metadata_refs = sys.getrefcount(bundle["metadata"])
            item_refs = sys.getrefcount(bundle["item"])
            assert metadata_refs == 2
            assert item_refs == 2
            del bundle["item"]
            offsets_refs = sys.getrefcount(bundle["offsets"])
            assert offsets_refs == 2
            bundle.clear()

    def track_document(payload, label, limit=source._METADATA):
        parsed = document(payload, label, limit)
        assert_shards_retired()
        root = TrackedDict(parsed)
        if label == "Safetensors header":
            assert len(shard_refs) < 2
            # Exact builtin nested containers remain untouched for validation.
            shard_refs.append(weakref.ref(root))
            shard_bundles.append(observer_bundle(root))
            events.append(f"shard{len(shard_refs)}-parse")
        else:
            assert with_index and label == "tensor index" and len(shard_refs) == 2
            assert root["weight_map"] == locations
            extra = TrackedDict(root["unknown_extra"])
            root["unknown_extra"] = extra
            index_refs.extend((weakref.ref(root), weakref.ref(extra)))
            events.append("index-parse")
        return root

    def track_range(path, identity, offset, size, **kwargs):
        assert_shards_retired()
        if path.name in shards:
            shard = shards.index(path.name) + 1
            assert len(shard_refs) == shard - 1
            assert (offset, size) == ((0, 8) if offset == 0 else (8, identity[9] - 8 - tensors[shard - 1][3]))
            events.append(f"shard{shard}-{'prefix' if offset == 0 else 'header'}")
        else:
            assert with_index and path.name == index_name and len(shard_refs) == 2
        return read_range(path, identity, offset, size, **kwargs)

    def track_bounded(path, limit):
        assert with_index and path.name == index_name and len(shard_refs) == 2
        assert_shards_retired()
        events.append("index-read")
        return read_bounded(path, limit)

    def construct_store(root, actual_identities, specs):
        assert_shards_retired()
        assert len(shard_refs) == 2
        assert len(index_refs) == (2 if with_index else 0)
        assert all(ref() is None for ref in index_refs)
        assert root == tmp_path and actual_identities == identities
        assert specs == expected_specs
        events.append("store")
        return admitted_store(root, actual_identities, specs)

    monkeypatch.setattr(source, "_document", track_document)
    monkeypatch.setattr(source.io, "_read_range", track_range)
    monkeypatch.setattr(source.io, "_read_bounded", track_bounded)
    monkeypatch.setattr(source.checkpoint_shards, "_AdmittedTensorStore", construct_store)
    store, specs = source._store(tmp_path, identities, contract)
    assert len(shard_bundles) == 2 and all(not bundle for bundle in shard_bundles)
    assert type(store) is admitted_store
    assert specs == tuple(sorted(expected_specs.items()))
    assert {name: row[0] for name, row in specs} == locations
    for name, shape, dtype, _ in tensors:
        assert store.tensor_shape(name) == tuple(shape)
        assert store.tensor_dtype(name) == dtype
    assert events == ["shard1-prefix", "shard1-header", "shard1-parse",
                      "shard2-prefix", "shard2-header", "shard2-parse"] + (
                          ["index-read", "index-parse"] if with_index else []) + ["store"]


@pytest.mark.parametrize("header", [{}, {"__metadata__": {"format": "pt"}}])
def test_store_empty_header_rejects_before_container_retirement(tmp_path, monkeypatch, header):
    path = tmp_path / "model.safetensors"
    write_tensor_file(path, header, b"")
    identities = ((path.name, source.io._checkpoint_identity(path)),)
    monkeypatch.setattr(source.checkpoint_shards, "_AdmittedTensorStore", forbidden)
    with pytest.raises(source.FssSourceError, match="^FuseFSS source tensor cardinality differs$"):
        source._store(tmp_path, identities, {"source_shapes": {"weight": [1]}})


def experiment(root, profile=GPT, rows=3, outputs=3, capacity="capsule", material_delivery="single", online_schedule="serial"):
    return Experiment(name="generated-fss-source", pipeline=FuseFssSourceCpu(Model.path(str(root)),
                      numeric_profile=profile, capacity=capacity, material_delivery=material_delivery,
                      online_schedule=online_schedule),
                      deployment=Deployment.local(root="local://fss-source-test"),
                       budget=ExecutionBudget(requests=1, max_input_tokens=rows, max_new_tokens=outputs))


def selected_experiment(root, *, rows=1, outputs=2):
    """Independent pinned twenty-slot declaration; no production matcher table."""
    from pllm.configuration import ComponentRef, Pipeline
    members = {
        "embedding": ("fss-private-public-table-lookup/v1", {}),
        "linear": ("fss-public-dot/v1", {}), "rescale": ("fss-signed-trunc-floor/v1", {}),
        "activation": ("fss-silu/v1", {}), "normalization": ("fss-rmsnorm/v1", {}),
        "rotary": ("fss-rotary/v1", {}), "private_dot": ("fss-private-dot/v1", {}),
        "softmax": ("fss-softmax/v1", {}), "gated_multiply": ("fss-secret-gated-multiply/v1", {}),
        "residual": ("fss-add/v1", {}), "head": ("fss-public-dot/v1", {"capacity": "full-vocabulary"}),
        "selection": ("fss-argmax/v1", {}),
        "material": ("fss-one-use-material/v1", {"material_delivery": "single"}),
        "source": ("fss-source-binding/v1", {"capacity": "decoder"}),
        "numeric": ("ring50-q12-edges/v1", {"revision": ROPE, "ranges": "source-derived"}),
        "schedule": ("fss-online-schedule/v1", {"online_schedule": "serial"}),
        "transport": ("fss-authenticated-role-transport/v1", {}),
        "topology": ("trusted-dealer-two-share/v1", {}),
        "state": ("fixed-count-private-prefix/v1", {}), "kernels": ("cpu", {"threads": 1}),
    }
    return Experiment("selected-fss-source", Pipeline(Model.path(str(root)), components={
        name: ComponentRef("pllm/" + identity, params) for name, (identity, params) in members.items()}),
        Deployment.local(root="local://selected-fss-test"), ExecutionBudget(1, rows, outputs))


def test_selected_original_native_owner_binds_geometry_contract_and_import_once(tmp_path, monkeypatch):
    """Genuine native binding; retained observer owners do not prove final release."""
    from contextlib import contextmanager
    write_checkpoint(tmp_path, profile=ROPE, vocabulary=4, all_f32=True)
    exp = selected_experiment(tmp_path)
    encoded = exp.canonical_bytes()
    configuration = exp.configuration_digest()
    original_serialize = Experiment.canonical_bytes
    original_resolve = _native.resolve_experiment
    original_builder = _native.FssSourceBuilder
    original_reserve = source.tokenizer_admission.reserve_decoder_metadata
    state = {"active": False, "serializations": 0, "owners": [], "builders": []}

    @contextmanager
    def reserve(**kwargs):
        assert kwargs == {"extra_bytes": _native.resolved_experiment_fixed_owner_bytes() + 6144}
        with original_reserve(**kwargs):
            assert not state["active"]
            state["active"] = True
            try:
                yield
            finally:
                assert all(builder.closed for builder in state["builders"])
                state["active"] = False

    def serialize(actual):
        assert state["active"] and actual is exp
        state["serializations"] += 1
        return original_serialize(actual)

    def resolve(payload):
        assert state["active"] and payload == encoded
        owner = original_resolve(payload)
        state["owners"].append(owner)
        return owner

    class BoundOnly:
        def __new__(cls, *args, **kwargs):
            pytest.fail("selected composition used legacy constructor")

        @staticmethod
        def from_resolved(owner, config, rows, outputs):
            assert state["active"] and owner is state["owners"][-1]
            assert all(builder.closed for builder in state["builders"])
            native = original_builder.from_resolved(owner, config, rows, outputs)
            class Tracked:
                closed = False
                def __getattr__(self, name):
                    return getattr(native, name)
                def close(self):
                    assert state["active"]
                    native.close()
                    self.closed = True
            builder = Tracked()
            state["builders"].append(builder)
            return builder

    monkeypatch.setattr(source.tokenizer_admission, "reserve_decoder_metadata", reserve)
    monkeypatch.setattr(Experiment, "canonical_bytes", serialize)
    monkeypatch.setattr(_native, "resolve_experiment", resolve)
    monkeypatch.setattr(_native, "FssSourceBuilder", BoundOnly)
    monkeypatch.setattr(_native, "fss_source_contract", forbidden)
    frozen = source.resolve_client_source(exp)
    assert state["serializations"] == len(state["owners"]) == 1
    assert len(state["builders"]) == 2
    assert frozen.experiment_bytes == encoded
    assert frozen.contract["configuration"] == configuration
    assert frozen.contract["composition"] == exp.pipeline.digest()
    assert (frozen.contract["numeric_profile"], frozen.capacity, frozen.material_delivery) == (ROPE, "decoder", "single")
    frozen.runtime_contract(exp, 1, 2)
    assert state["serializations"] == len(state["owners"]) == 2
    assert len(state["builders"]) == 3
    loaded = source.load_role_source(exp, source=frozen, expected_pins=frozen.snapshot_pins,
                                     input_rows=1, outputs=2)
    try:
        assert state["serializations"] == len(state["owners"]) == 3
        assert len(state["builders"]) == 5
        assert loaded.manifest["profile"] == ROPE
        assert loaded.manifest["contract"] == hashlib.sha256(loaded.contract_bytes).hexdigest()
    finally:
        loaded.close()


@pytest.mark.parametrize("mismatch", ["experiment", "pins"])
def test_selected_supplied_source_rejects_original_identity_mismatch(tmp_path, mismatch):
    write_checkpoint(tmp_path, profile=ROPE, vocabulary=4, all_f32=True)
    exp = selected_experiment(tmp_path)
    frozen = source.resolve_client_source(exp)
    changed = exp.with_params(name="different-original") if mismatch == "experiment" else exp
    pins = {} if mismatch == "pins" else frozen.snapshot_pins
    with pytest.raises(source.FssSourceError, match="snapshot pins differ|exact admitted Experiment"):
        source.load_role_source(changed, source=frozen, expected_pins=pins, input_rows=1, outputs=2)


@pytest.fixture
def bridge(monkeypatch):
    """Explicit metadata/import double, never a native numerical/serving claim."""
    class Bridge:
        owners = []
        events = []
        fail = None
        mutation = None
        contract_mutation = None
        manifest_mutation = None
        experiment = None

    class Program:
        closed = False

        def __init__(self, builder):
            self.builder = builder

        def close(self):
            self.closed = True

        def manifest(self, contract):
            if Bridge.fail == "manifest":
                raise ValueError("injected manifest error")
            record = json.loads(contract)
            data = {"schema": "pllm.fss.channel.program.v1", "contract": hashlib.sha256(contract).hexdigest(),
                    "input_digest": self.builder.digest.hexdigest(), "profile": record["numeric_profile"],
                    "source": "a"*64, "program": "b"*64, "initial": record["input_rows"],
                    "selections": record["output_tokens"], "vocabulary": record["vocabulary"]}
            if Bridge.manifest_mutation:
                Bridge.manifest_mutation(data)
            return canonical(data)

    class Builder:
        def __init__(self, config, rows, outputs, profile, capacity="capsule"):
            config = json.loads(config)
            Bridge.events.append("geometry")
            if (rows + outputs - 1 > 16 or outputs > 4 or rows < 1 or outputs < 1
                    or (capacity == "capsule"
                        and config.get("n_embd", config.get("hidden_size")) * config["vocab_size"] > 32768)):
                raise ValueError("native geometry bound")
            self.config, self.profile = config, profile
            self.capacity = capacity
            self.rows, self.outputs = rows, outputs
            self.shapes, _ = inventory(config, profile)
            self.closed, self.frames, self.rotary_frames, self.program = False, [], [], None
            self.digest = hashlib.sha256(b"pllm.fss.original-ieee-stream.v1\0")
            Bridge.owners.append(self)

        def close(self):
            self.closed = True

        def append(self, name, dtype, offset, payload):
            Bridge.events.append("append")
            if Bridge.fail == "append":
                raise ValueError("injected append error")
            assert type(payload) is bytes and 0 < len(payload) <= 65536
            assert dtype in {"F32", "F16", "BF16"}
            if offset == 0:
                shape = self.shapes[name]
                self.digest.update(struct.pack("<Q", len(name.encode())) + name.encode())
                self.digest.update(bytes([{"F32": 0, "F16": 1, "BF16": 2}[dtype]]))
                self.digest.update(struct.pack("<Q", len(shape)))
                self.digest.update(b"".join(struct.pack("<Q", d) for d in shape))
            self.digest.update(payload)
            self.frames.append((name, dtype, offset, payload))
            if Bridge.mutation:
                Bridge.mutation()

        def append_rotary(self, operation, offset, cosine, sine):
            assert len(cosine) + len(sine) <= 65536
            if Bridge.fail == "rotary":
                raise ValueError("injected rotary error")
            if offset == 0:
                shape = [self.rows + self.outputs - 1, 4]
                self.digest.update(struct.pack("<Q", len(operation.encode())) + operation.encode())
                self.digest.update(struct.pack("<QQQ", 10000, *shape))
            for i in range(0, len(cosine), 4):
                self.digest.update(cosine[i:i+4] + sine[i:i+4])
            self.rotary_frames.append((operation, offset, cosine, sine))

        def seal(self):
            if Bridge.fail == "seal":
                raise ValueError("injected seal error")
            self.program = Program(self)
            return self.program

        def seal_wavefront(self):
            self.online_schedule = "wavefront-v1"
            return self.seal()

        def seal_tensor(self):
            self.online_schedule = "tensor-v1"
            return self.seal()

    def contract(encoded, config, rows, outputs, sourcepin, tokenizerpin):
        Bridge.events.append("pinned_contract")
        exp, config = Bridge.experiment, json.loads(config)
        root = Path(exp.pipeline.model.source)
        _, expected_pin, _ = model_loader._source_lock(root, exp.pipeline.model)
        assert sourcepin == expected_pin
        assert tokenizerpin == hashlib.sha256((root / "tokenizer.json").read_bytes()).hexdigest()
        assert encoded == exp.canonical_bytes()
        shapes, layouts = inventory(config, exp.pipeline.components["linear"].params["numeric_profile"])
        rotary_shapes, operations = {}, []
        if exp.pipeline.components["linear"].params["numeric_profile"] in {ROPE, CHECKED}:
            for operation in ("layer.0.key.rope", "layer.0.query.rope"):
                rotary_shapes[operation] = [rows + outputs - 1, 4]
                operations.append({"id": operation, "operator": "rotary_embedding", "output_shape": [1, 1, rows, 4],
                    "attributes": {"theta": 10000, "rotary_dimensions": 4, "pairing": "split_half",
                        "position_policy": "sequential_absolute", "coefficient_profile": "pllm.numeric.rope.q30.libm.v1",
                        "tail_policy": "unchanged", "frequency_scaling": None}})
        data = {"schema_version": "pllm.fss.sdk-contract.v1", "weights": "public", "source_lock": sourcepin,
                "tokenizer": tokenizerpin, "configuration": exp.configuration_digest(), "composition": exp.pipeline.digest(),
                "numeric_profile": exp.pipeline.components["linear"].params["numeric_profile"],
                "source_shapes": shapes, "source_layouts": layouts,
                "source_float32_bytes": sum(math.prod(s)*4 for s in shapes.values()),
                "rotary_shapes": rotary_shapes, "plan": {"prefill": {"operations": operations}},
                "input_rows": rows, "output_tokens": outputs, "maximum_sequence": rows + outputs - 1,
                "vocabulary": config["vocab_size"]}
        if exp.pipeline.components["linear"].params.get("capacity") == "decoder":
            # Explicit native metadata double, not measured resource admission.
            data.update(capacity="decoder", source_q12_value_bytes=2*data["source_float32_bytes"],
                        source_disk_bytes=sum(math.prod(s)*8 for s in shapes.values() if len(s) == 2),
                         source_resident_bound_bytes=65536 + 4096*len(shapes))
        if exp.pipeline.components["linear"].params.get("material_delivery") == "batch-v1":
            data["material_delivery"] = "batch-v1"
        if exp.pipeline.components["linear"].params.get("online_schedule") in {"wavefront-v1", "tensor-v1"}:
            data["online_schedule"] = exp.pipeline.components["linear"].params["online_schedule"]
        if Bridge.contract_mutation:
            Bridge.contract_mutation(data)
        return canonical(data)

    monkeypatch.setattr(_native, "resolve_experiment", lambda payload: Bridge.events.append("resolve"))
    monkeypatch.setattr(_native, "FssSourceBuilder", Builder, raising=False)
    monkeypatch.setattr(_native, "fss_source_contract", contract, raising=False)
    return Bridge


def admit(bridge, root, **kwargs):
    bridge.experiment = experiment(root, **kwargs)
    return source.resolve_client_source(bridge.experiment)


def forbidden(*args, **kwargs):
    raise AssertionError("unbounded or premature value read")


def test_missing_native_gate_before_filesystem(tmp_path, monkeypatch):
    monkeypatch.delattr(_native, "FssSourceBuilder", raising=False)
    monkeypatch.setattr(source.io, "_read_bounded", forbidden)
    with pytest.raises(ValueError, match="rebuild required"):
        source.resolve_client_source(experiment(tmp_path))


@pytest.mark.parametrize("rows,outputs", [(3, 3), (16, 2)])
def test_geometry_precedes_lock_hash_headers_and_tokenizer(tmp_path, monkeypatch, bridge, rows, outputs):
    write_checkpoint(tmp_path, vocabulary=8193 if rows == 3 else 32)
    monkeypatch.setattr(source.io, "_lock_checkpoint", forbidden)
    monkeypatch.setattr(source, "_store", forbidden)
    monkeypatch.setattr(source, "_tokenizer", forbidden)
    with pytest.raises(ValueError, match="native geometry bound"):
        admit(bridge, tmp_path, rows=rows, outputs=outputs)
    assert bridge.events == ["resolve", "geometry"]


def test_client_metadata_pins_original_bytes_without_value_decode(tmp_path, monkeypatch, bridge):
    write_checkpoint(tmp_path)
    for name in ("get", "get_slice", "get_linear", "iter_slices"):
        monkeypatch.setattr(SafeTensorStore, name, forbidden)
    admitted = admit(bridge, tmp_path)
    checkpoint, digest, _ = model_loader._source_lock(tmp_path, admitted.model)
    assert admitted.snapshot_pins == {"checkpoint": checkpoint, "source_lock": digest,
        "config": hashlib.sha256((tmp_path / "config.json").read_bytes()).hexdigest(),
        "tokenizer": hashlib.sha256((tmp_path / "tokenizer.json").read_bytes()).hexdigest()}
    assert admitted.config_source_bytes != admitted.config_bytes
    assert admitted.tokenizer_descriptor["bos_token_id"] == 0
    assert all(owner.closed and not owner.frames for owner in bridge.owners)
    view = admitted.contract
    view["source_shapes"].clear()
    assert admitted.contract["source_shapes"]
    assert "append" not in bridge.events


@pytest.mark.parametrize("capacity", ["capsule", "decoder"])
def test_tokenizer_document_retires_before_native_parse(tmp_path, monkeypatch, bridge, capacity):
    import weakref
    import tokenizers

    write_checkpoint(tmp_path)
    admission = source.tokenizer_admission
    document = admission._json_metadata
    validated = []
    native_parses = []

    class TokenizerDocument(dict):
        pass

    def track_document(payload, *, error, label):
        result = document(payload, error=error, label=label)
        result = TokenizerDocument(result)
        validated.append(weakref.ref(result))
        return result

    class NativeTokenizer:
        @staticmethod
        def from_buffer(raw):
            assert validated and validated[-1]() is None
            native_parses.append(raw)
            return Tokenizer.from_buffer(raw)

    monkeypatch.setattr(admission, "_json_metadata", track_document)
    monkeypatch.setattr(tokenizers, "Tokenizer", NativeTokenizer)
    admitted = admit(bridge, tmp_path, capacity=capacity)
    assert len(validated) == 1
    assert native_parses == [admitted.tokenizer_bytes]
    assert admitted.tokenizer_digest == hashlib.sha256(admitted.tokenizer_bytes).hexdigest()
    assert admitted.tokenizer_descriptor["vocab_size"] == 32


@pytest.mark.parametrize("profile,tied", [(GPT, True), (GPT, False), (ROPE, True), (ROPE, False), (CHECKED, True), (CHECKED, False)])
def test_original_dtype_signed_zero_storage_orientation_and_pins(tmp_path, bridge, profile, tied):
    _, originals = write_checkpoint(tmp_path, profile=profile, tied=tied)
    admitted = admit(bridge, tmp_path, profile=profile)
    with source.load_role_source(bridge.experiment, expected_pins=admitted.snapshot_pins, source=admitted) as loaded:
        owner = loaded.native_program.builder
        assert [row[0] for row in owner.frames] == sorted(originals)
        for name, dtype, offset, payload in owner.frames:
            assert (dtype, payload) == originals[name] and offset == 0
        assert {row[1] for row in owner.frames} == {"F32", "F16", "BF16"}
        assert loaded.manifest["contract"] == hashlib.sha256(loaded.contract_bytes).hexdigest()
        assert loaded.manifest["input_digest"] == owner.digest.hexdigest()
        assert bool(owner.rotary_frames) == (profile in {ROPE, CHECKED})
        descriptor = loaded.rotary_source
        assert len(descriptor["sha256"]) == 64
        assert bool(descriptor["tables"]) == (profile in {ROPE, CHECKED})
        if profile == GPT:
            assert admitted.contract["source_layouts"]["transformer.h.0.attn.c_attn.weight"] == "input_output"
    assert owner.closed and loaded.native_program.closed
    loaded.close()


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_large_tensor_streams_bounded_frames_without_full_reader(tmp_path, bridge, monkeypatch, dtype):
    _, originals = write_checkpoint(tmp_path, vocabulary=8192, all_dtype=dtype)
    admitted = admit(bridge, tmp_path)
    monkeypatch.setattr(SafeTensorStore, "get", forbidden)
    monkeypatch.setattr(source.checkpoint_shards, "_source_float_frame", forbidden)
    with source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins) as loaded:
        frames = [row for row in loaded.native_program.builder.frames if row[0] == "transformer.wte.weight"]
        assert [row[2] for row in frames] == ([0, 16384] if dtype == "F32" else [0])
        assert all(len(row[3]) == 65536 for row in frames)
        assert b"".join(row[3] for row in frames) == originals["transformer.wte.weight"][1]


def test_checked_profile_reuses_original_ieee_and_d13_rotary_frames(tmp_path, bridge):
    write_checkpoint(tmp_path, profile=ROPE)
    static = admit(bridge, tmp_path, profile=ROPE, capacity="decoder")
    with source.load_role_source(bridge.experiment, source=static, expected_pins=static.snapshot_pins) as loaded:
        static_frames = loaded.native_program.builder.frames
        rotary = loaded.rotary_source
        original_input = loaded.manifest["input_digest"]
        static_contract = loaded.manifest["contract"]
    checked = admit(bridge, tmp_path, profile=CHECKED, capacity="decoder")
    assert checked.snapshot_pins == static.snapshot_pins
    with source.load_role_source(bridge.experiment, source=checked, expected_pins=checked.snapshot_pins) as loaded:
        assert loaded.native_program.builder.profile == CHECKED
        assert loaded.native_program.builder.capacity == "decoder"
        assert loaded.native_program.builder.frames == static_frames
        assert loaded.rotary_source == rotary
        assert loaded.manifest["profile"] == CHECKED
        assert loaded.manifest["input_digest"] == original_input
        assert loaded.manifest["contract"] != static_contract


@pytest.mark.parametrize("requested,returned", [(CHECKED, ROPE), (ROPE, CHECKED), (CHECKED, None)])
def test_checked_and_static_native_contracts_cannot_be_substituted(tmp_path, bridge, requested, returned):
    write_checkpoint(tmp_path, profile=ROPE)
    bridge.contract_mutation = (lambda record: record.pop("numeric_profile")) if returned is None else (
        lambda record: record.update(numeric_profile=returned))
    with pytest.raises(source.FssSourceError, match="contract differs"):
        admit(bridge, tmp_path, profile=requested, capacity="decoder")
    assert all(owner.closed and not owner.frames for owner in bridge.owners)


def test_checked_manifest_cannot_relabel_static_program(tmp_path, bridge):
    write_checkpoint(tmp_path, profile=ROPE)
    admitted = admit(bridge, tmp_path, profile=CHECKED, capacity="decoder")
    bridge.manifest_mutation = lambda record: record.update(profile=ROPE)
    with pytest.raises(source.FssSourceError, match="manifest differs"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins)
    assert all(owner.closed and (owner.program is None or owner.program.closed) for owner in bridge.owners)


def test_checked_source_does_not_fall_back_when_native_profile_is_unavailable(tmp_path, bridge, monkeypatch):
    def unavailable(payload):
        assert json.loads(payload)["pipeline"]["components"]["linear"]["params"]["numeric_profile"] == CHECKED
        raise ValueError("native checked-range profile unavailable")
    monkeypatch.setattr(_native, "resolve_experiment", unavailable)
    monkeypatch.setattr(source.io, "_read_bounded", forbidden)
    with pytest.raises(ValueError, match="native checked-range profile unavailable"):
        source.resolve_client_source(experiment(tmp_path, profile=CHECKED, capacity="decoder"))
    assert not bridge.owners


def test_decoder_native_shapes_and_exact_ieee_frames_preserve_full_vocabulary(tmp_path, bridge, monkeypatch):
    _, originals = write_checkpoint(tmp_path, profile=ROPE, vocabulary=32769, all_dtype="BF16")
    for name in ("get", "get_slice", "iter_slices", "get_linear"):
        monkeypatch.setattr(SafeTensorStore, name, forbidden)
    with pytest.raises(ValueError, match="native geometry bound"):
        admit(bridge, tmp_path, profile=ROPE)
    admitted = admit(bridge, tmp_path, profile=ROPE, capacity="decoder")
    assert admitted.capacity == "decoder"
    assert admitted.contract["source_shapes"]["model.embed_tokens.weight"] == [32769, 4]
    assert admitted.tokenizer_descriptor["vocab_size"] == 32769
    assert admitted.tokenizer_digest == hashlib.sha256((tmp_path / "tokenizer.json").read_bytes()).hexdigest()
    with source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins) as loaded:
        builder = loaded.native_program.builder
        assert builder.capacity == "decoder" and loaded.manifest["vocabulary"] == 32769
        frames = [row for row in builder.frames if row[0] == "model.embed_tokens.weight"]
        assert len(frames) == 5 and max(len(row[3]) for row in frames) == 65536
        assert b"".join(row[3] for row in frames) == originals["model.embed_tokens.weight"][1]
    assert all(owner.closed for owner in bridge.owners)


@pytest.mark.parametrize("filename", ["tokenizer.json", "merges.txt", "vocab.json"])
def test_only_explicit_decoder_uses_shared_expanded_metadata_limits(tmp_path, bridge, filename):
    write_checkpoint(tmp_path, profile=ROPE)
    path = tmp_path / filename
    raw = path.read_bytes() if path.exists() else b"{}"
    path.write_bytes(raw + b" " * (256 << 10))
    with pytest.raises(ValueError, match="bounded geometry/metadata"):
        admit(bridge, tmp_path, profile=ROPE)
    admitted = admit(bridge, tmp_path, profile=ROPE, capacity="decoder")
    assert admitted.capacity == "decoder"
    assert admitted.snapshot_pins["source_lock"] == model_loader._source_lock(tmp_path, admitted.model)[1]


@pytest.mark.parametrize("profile", [ROPE, CHECKED])
@pytest.mark.parametrize("field", ["capacity", "source_q12_value_bytes", "source_disk_bytes", "source_resident_bound_bytes"])
def test_decoder_requires_native_storage_fields_without_fallback(tmp_path, bridge, field, profile):
    write_checkpoint(tmp_path, profile=profile)
    bridge.contract_mutation = lambda record: record.pop(field)
    with pytest.raises(ValueError, match="capacity differs|storage admission"):
        admit(bridge, tmp_path, profile=profile, capacity="decoder")
    assert all(owner.closed and not owner.frames for owner in bridge.owners)


@pytest.mark.parametrize("field,value", [("capacity", True), ("source_q12_value_bytes", True),
    ("source_disk_bytes", -1), ("source_disk_bytes", 1 << 34),
    ("source_resident_bound_bytes", 0), ("source_resident_bound_bytes", (8 << 20) + 1)])
def test_decoder_rejects_malformed_native_storage_bounds(tmp_path, bridge, field, value):
    write_checkpoint(tmp_path, profile=ROPE)
    bridge.contract_mutation = lambda record: record.update({field: value})
    with pytest.raises(ValueError, match="capacity|storage admission"):
        admit(bridge, tmp_path, profile=ROPE, capacity="decoder")
    assert all(owner.closed and not owner.frames for owner in bridge.owners)


def test_decoder_capacity_is_not_inferred_from_native_return(tmp_path, bridge):
    write_checkpoint(tmp_path)
    bridge.contract_mutation = lambda record: record.update(capacity="decoder")
    with pytest.raises(ValueError, match="capacity differs"):
        admit(bridge, tmp_path)


def test_decoder_padded_model_rows_keep_source_pins_and_model_vocabulary(tmp_path, bridge):
    write_checkpoint(tmp_path, profile=ROPE)
    path = tmp_path / "tokenizer.json"
    tokenizer = json.loads(path.read_bytes())
    del tokenizer["model"]["vocab"]["t31"]
    path.write_bytes(canonical(tokenizer))
    with pytest.raises(ValueError, match="complete table/head"):
        admit(bridge, tmp_path, profile=ROPE)
    admitted = admit(bridge, tmp_path, profile=ROPE, capacity="decoder")
    assert admitted.tokenizer().vocab_size == 31
    assert admitted.tokenizer_descriptor["vocab_size"] == admitted.contract["vocabulary"] == 32
    assert admitted.tokenizer().decode([3, 31, 4]) == "t3 t4"
    assert admitted.tokenizer().decode([31]) == ""
    with source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins) as loaded:
        assert loaded.manifest["vocabulary"] == 32
        assert loaded.native_program.builder.shapes["model.embed_tokens.weight"] == [32, 4]


@pytest.mark.parametrize("pin", ["checkpoint", "source_lock", "tokenizer", "config"])
def test_worker_rejects_coordinator_original_pin_mismatch(tmp_path, bridge, pin):
    write_checkpoint(tmp_path)
    admitted = admit(bridge, tmp_path)
    expected = admitted.snapshot_pins
    expected[pin] = "a"*64
    with pytest.raises(ValueError, match="original snapshot pins differ"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=expected)
    assert all(not owner.frames for owner in bridge.owners)


@pytest.mark.parametrize("rows,outputs,message", [
    (True, 2, "FuseFSS invalid request geometry"),
    (0, 2, "FuseFSS invalid request geometry"),
    (4, 2, "FuseFSS request exceeds saved envelope"),
    (2, 4, "FuseFSS request exceeds saved envelope"),
    (2, False, "FuseFSS invalid request geometry"),
])
def test_actual_request_cannot_relax_or_exceed_saved_envelope(tmp_path, bridge, rows, outputs, message):
    write_checkpoint(tmp_path)
    admitted = admit(bridge, tmp_path)
    with pytest.raises(ValueError, match=f"^{message}$"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins,
                               input_rows=rows, outputs=outputs)


@pytest.mark.parametrize("filename", ["config.json", "tokenizer.json", "model.safetensors"])
def test_snapshot_mutation_before_payload_rejected(tmp_path, bridge, filename):
    write_checkpoint(tmp_path)
    admitted = admit(bridge, tmp_path)
    path = tmp_path / filename
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed|differ"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins)
    assert all(not owner.frames for owner in bridge.owners)


@pytest.mark.parametrize("stage", ["append", "rotary", "seal", "manifest"])
def test_native_errors_close_pending_and_published_owners(tmp_path, bridge, stage):
    write_checkpoint(tmp_path, profile=ROPE)
    admitted = admit(bridge, tmp_path, profile=ROPE)
    bridge.fail = stage
    with pytest.raises(ValueError, match="injected"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins)
    assert all(owner.closed for owner in bridge.owners)
    assert all(owner.program is None or owner.program.closed for owner in bridge.owners)


def test_cancel_mid_import_closes_owner(tmp_path, bridge):
    write_checkpoint(tmp_path)
    admitted = admit(bridge, tmp_path)
    with pytest.raises(ValueError, match="cancelled"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins,
                               cancelled=lambda: "append" in bridge.events)
    assert bridge.owners[-1].frames and bridge.owners[-1].closed


def test_observed_mutation_mid_import_closes_owner(tmp_path, bridge):
    write_checkpoint(tmp_path)
    admitted = admit(bridge, tmp_path)
    def mutate():
        bridge.mutation = None
        path = tmp_path / "model.safetensors"
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
    bridge.mutation = mutate
    with pytest.raises(ValueError, match="changed"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins)
    assert bridge.owners[-1].frames and bridge.owners[-1].closed


def test_config_replacement_cannot_keep_original_source_pin(tmp_path, bridge):
    write_checkpoint(tmp_path)
    admitted = admit(bridge, tmp_path)
    changed = json.loads(admitted.config_bytes)
    changed["activation_function"] = "other"
    modified = replace(admitted, config_bytes=canonical(changed))
    with pytest.raises(ValueError, match="canonical config differs"):
        source.load_role_source(bridge.experiment, source=modified, expected_pins=admitted.snapshot_pins)


@pytest.mark.parametrize("profile", [GPT, ROPE, CHECKED])
def test_actual_request_contract_and_coefficient_geometry(tmp_path, bridge, profile):
    write_checkpoint(tmp_path, profile=profile)
    admitted = admit(bridge, tmp_path, profile=profile)
    with source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins,
                                input_rows=2, outputs=2) as loaded:
        actual = json.loads(loaded.contract_bytes)
        assert actual["input_rows"] == 2 and actual["output_tokens"] == 2
        assert actual["maximum_sequence"] == 3
        assert all(table["shape"] == [3, 4] for table in loaded.rotary_source["tables"])
        assert admitted.contract["maximum_sequence"] == 5


@pytest.mark.parametrize("invalid", [False, True])
def test_sharded_inventory_uses_exact_index_not_external_paths(tmp_path, bridge, invalid):
    write_checkpoint(tmp_path)
    path = tmp_path / "model.safetensors"
    data = path.read_bytes()
    size = int.from_bytes(data[:8], "little")
    header, payload = json.loads(data[8:8+size]), data[8+size:]
    locations = {}
    for i in range(2):
        shard, body = {}, bytearray()
        filename = f"model-{i}.safetensors"
        for j, (name, item) in enumerate(sorted(header.items())):
            if j % 2 == i:
                begin, stop = item["data_offsets"]
                shard[name] = {**item, "data_offsets": [len(body), len(body) + stop - begin]}
                body.extend(payload[begin:stop])
                locations[name] = filename
        write_tensor_file(tmp_path / filename, shard, body)
    path.unlink()
    if invalid:
        locations[next(iter(locations))] = "../external.safetensors"
    (tmp_path / "model.safetensors.index.json").write_bytes(canonical({"weight_map": locations}))
    if invalid:
        with pytest.raises(ValueError, match="shard index differs"):
            admit(bridge, tmp_path)
    else:
        admitted = admit(bridge, tmp_path)
        with source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins) as loaded:
            assert len(loaded.native_program.builder.frames) == len(header)


def test_hub_resolver_retains_original_model_and_ignores_unread_docs(tmp_path, bridge, monkeypatch):
    from pllm.runtime.hf_hub import ResolvedModelSource
    write_checkpoint(tmp_path)
    (tmp_path / "README.md").write_bytes(b"inert documentation")
    model = Model.hf("generated/fss", revision="a"*40, local_files_only=True)
    exp = replace(experiment(tmp_path), pipeline=FuseFssSourceCpu(model, numeric_profile=GPT))
    bridge.experiment = exp
    calls = []
    def resolve(name, **kwargs):
        calls.append((name, kwargs))
        return ResolvedModelSource(tmp_path, name, name, kwargs["revision"])
    monkeypatch.setattr("pllm.runtime.hf_hub.resolve_huggingface_source", resolve)
    # The double authenticates the actual locally resolved checkpoint, independent
    # of the public model identifier used in the immutable Experiment.
    # Source locks preserve the original Model, so test this resolver at the
    # metadata boundary without the path-specific contract double's assertion.
    def hf_contract(encoded, config, rows, outputs, pin, tokenpin):
        shapes, layouts = inventory(json.loads(config), GPT)
        assert pin == model_loader._source_lock(tmp_path, model)[1]
        return canonical({"schema_version": "pllm.fss.sdk-contract.v1", "weights": "public",
            "configuration": exp.configuration_digest(), "composition": exp.pipeline.digest(),
            "source_lock": pin, "tokenizer": tokenpin, "numeric_profile": GPT,
            "source_shapes": shapes, "source_layouts": layouts,
            "source_float32_bytes": sum(math.prod(s)*4 for s in shapes.values()), "rotary_shapes": {},
            "plan": {"prefill": {"operations": []}}, "input_rows": rows, "output_tokens": outputs,
            "maximum_sequence": rows+outputs-1, "vocabulary": 32})
    monkeypatch.setattr(_native, "fss_source_contract", hf_contract)
    admitted = source.resolve_client_source(exp)
    assert admitted.model == model and admitted.path == tmp_path
    assert calls == [(model.source, {"model_id": None, "revision": "a"*40, "local_files_only": True})]


def test_quantized_config_and_oversized_config_reject_before_geometry(tmp_path, bridge, monkeypatch):
    config, _ = write_checkpoint(tmp_path)
    config["quantization_config"] = {"bits": 4}
    (tmp_path / "config.json").write_bytes(canonical(config))
    monkeypatch.setattr(source, "_geometry", forbidden)
    with pytest.raises(ValueError, match="unquantized"):
        admit(bridge, tmp_path)
    (tmp_path / "config.json").write_bytes(b" " * 16385)
    with pytest.raises(ValueError, match="byte limit"):
        admit(bridge, tmp_path)


@pytest.mark.parametrize("kind", ["padding", "truncation", "sparse_ids", "incomplete", "null_model"])
def test_tokenizer_malformed_or_incomplete_rejects_before_source_payload(tmp_path, bridge, kind):
    write_checkpoint(tmp_path)
    path = tmp_path / "tokenizer.json"
    doc = json.loads(path.read_bytes())
    if kind == "padding":
        doc["padding"] = {"strategy": {"Fixed": 1000000000}}
    elif kind == "truncation":
        doc["truncation"] = {"max_length": 1}
    elif kind == "sparse_ids":
        doc["model"]["vocab"]["t3"] = 1000000000
    elif kind == "incomplete":
        del doc["model"]["vocab"]["t31"]
    else:
        doc["model"] = None
    path.write_bytes(canonical(doc))
    with pytest.raises(ValueError, match="tokenizer|complete"):
        admit(bridge, tmp_path)
    assert all(owner.closed and not owner.frames for owner in bridge.owners)


@pytest.mark.parametrize("changed", ["revision", "blob"])
def test_hub_original_snapshot_revision_and_blob_pin_checked(tmp_path, bridge, monkeypatch, changed):
    from pllm.runtime.hf_hub import ResolvedModelSource
    commit = "a"*40
    repo = tmp_path / "models--generated--fss"
    snapshot, blobs = repo / "snapshots" / commit, repo / "blobs"
    blobs.mkdir(parents=True)
    write_checkpoint(snapshot)
    for path in snapshot.iterdir():
        raw = path.read_bytes()
        target = blobs / hashlib.sha256(raw).hexdigest()
        path.rename(target)
        path.symlink_to(target)
    if changed == "blob":
        path = (snapshot / "model.safetensors").resolve()
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
    model = Model.hf("generated/fss", revision="b"*40 if changed == "revision" else commit, local_files_only=True)
    exp = replace(experiment(snapshot), pipeline=FuseFssSourceCpu(model, numeric_profile=GPT))
    bridge.experiment = exp
    monkeypatch.setattr("pllm.runtime.hf_hub.resolve_huggingface_source", lambda *a, **kw:
                        ResolvedModelSource(snapshot, model.source, model.source, commit))
    with pytest.raises(ValueError, match="pinned revision" if changed == "revision" else "blob digest"):
        source.resolve_client_source(exp)
    assert all(owner.closed and not owner.frames for owner in bridge.owners)


@pytest.mark.parametrize("field", ["contract", "input_digest", "profile", "source", "program", "initial"])
def test_manifest_cannot_substitute_contract_ieee_stream_or_geometry(tmp_path, bridge, field):
    write_checkpoint(tmp_path)
    admitted = admit(bridge, tmp_path)
    bridge.manifest_mutation = lambda doc: doc.update({field: 999 if field == "initial" else "0"*64})
    with pytest.raises(ValueError, match="manifest differs"):
        source.load_role_source(bridge.experiment, source=admitted, expected_pins=admitted.snapshot_pins)
    assert bridge.owners[-1].program.closed and bridge.owners[-1].closed


@pytest.mark.parametrize("mutation", ["transpose", "dtype", "extra", "gap", "bool_shape"])
def test_header_malformations_reject_without_decode(tmp_path, bridge, monkeypatch, mutation):
    write_checkpoint(tmp_path)
    path = tmp_path / "model.safetensors"
    data = path.read_bytes()
    size = int.from_bytes(data[:8], "little")
    header, payload = json.loads(data[8:8+size]), data[8+size:]
    row = header["transformer.h.0.attn.c_attn.weight"]
    if mutation == "transpose":
        row["shape"] = list(reversed(row["shape"]))
    elif mutation == "dtype":
        row["dtype"] = "I32"
    elif mutation == "extra":
        header["hidden.extra"] = row
    elif mutation == "bool_shape":
        row["shape"][0] = True
    else:
        row["data_offsets"][0] += 1
    write_tensor_file(path, header, payload)
    monkeypatch.setattr(SafeTensorStore, "get", forbidden)
    with pytest.raises(ValueError, match="FuseFSS source"):
        admit(bridge, tmp_path)
    assert all(not owner.frames for owner in bridge.owners)


@pytest.mark.parametrize("attribute,value", [("theta", 0), ("frequency_scaling", {"factor": 2}),
    ("rotary_dimensions", 2), ("pairing", "interleaved"), ("coefficient_profile", "caller-supplied")])
def test_rotary_unapproved_attributes_reject(tmp_path, bridge, attribute, value):
    write_checkpoint(tmp_path, profile=ROPE)
    bridge.contract_mutation = lambda doc: doc["plan"]["prefill"]["operations"][0]["attributes"].update({attribute: value})
    with pytest.raises(ValueError, match="approved unscaled full split-half"):
        admit(bridge, tmp_path, profile=ROPE)


def test_rotary_matches_all_frozen_example_f32_words_without_executing_oracle():
    # Inert frozen specification data only. No paper/author generator imports.
    cos_words = ["3f800000 3f800000", "3f0a5140 3f7ffcb9", "bed51133 3f7ff2e5",
                 "bf7d7026 3f7fe283", "bf275530 3f7fcb94", "3e913c2c 3f7fae19"]
    sin_words = ["00000000 00000000", "3f576aa4 3c23d657", "3f68c7b7 3ca3d43e",
                 "3e1081c3 3cf5b920", "bf41bdcf 3d23cbdb", "bf757c10 3d4cb6f5"]
    _, cosine, sine = next(source._rotary_frames([6, 4], 10000))
    def expected(rows):
        return b"".join(struct.pack("<I", int(word, 16)) for row in rows for word in row.split()*2)
    assert cosine == expected(cos_words)
    assert sine == expected(sin_words)


@pytest.mark.skipif(not REAL_BRIDGE, reason="requires rebuilt wheel with actual FssSourceBuilder/contract bridge")
def test_rebuilt_native_generated_gpt2_import(tmp_path):
    """Real native numeric admission, not network transport or SDK serving."""
    write_checkpoint(tmp_path, all_f32=True)
    exp = experiment(tmp_path)
    metadata = source.resolve_client_source(exp)
    with source.load_role_source(exp, source=metadata, expected_pins=metadata.snapshot_pins) as loaded:
        assert loaded.manifest["contract"] == hashlib.sha256(loaded.contract_bytes).hexdigest()
        for malformed in (b"x", b"{}", b"not-json"):
            with pytest.raises(ValueError):
                loaded.native_program.manifest(malformed)
        for key, wrong in (("numeric_profile", ROPE), ("input_rows", 15),
                           ("width", 999), ("setup_owner", "client"), ("persistent_kv", True)):
            changed = json.loads(loaded.contract_bytes)
            changed[key] = wrong
            with pytest.raises(ValueError):
                loaded.native_program.manifest(canonical(changed))


@pytest.mark.skipif(not REAL_BRIDGE, reason="requires rebuilt native audit-fixed source bridge")
@pytest.mark.parametrize("capacity", ["capsule", "decoder"])
def test_native_backing_is_local_owned_and_outside_program_identity(tmp_path, capacity):
    import os
    import tempfile

    write_checkpoint(tmp_path, profile=ROPE, all_f32=True)
    exp = experiment(tmp_path, profile=ROPE, rows=1, outputs=1, capacity=capacity)
    metadata = source.resolve_client_source(exp)
    with source.load_role_source(exp, source=metadata, expected_pins=metadata.snapshot_pins) as loaded:
        program = loaded.native_program
        original = program.metadata()
        backing = program.disk_backing()
        assert program.metadata() == original
        assert program.disk_backing() == backing
        identities = [(row["device"], row["file"]) for row in backing]
        assert len(identities) == len(set(identities))
        assert all(set(row) == {"device", "file", "allocated_bytes"} for row in backing)
        assert all(type(value) is int and value >= 0 for row in backing for value in row.values())
        if capacity == "capsule" or os.name != "posix":
            assert backing == []
        else:
            assert backing
            assert {row["device"] for row in backing} == {os.stat(tempfile.gettempdir()).st_dev}
            assert all(row["allocated_bytes"] % 512 == 0 for row in backing)
    with pytest.raises(ValueError, match="retired"):
        program.disk_backing()


@pytest.mark.skipif(not REAL_BRIDGE, reason="requires rebuilt native audit-fixed source bridge")
@pytest.mark.parametrize("layers", [36, 1024])
def test_rebuilt_native_rejects_metadata_amplification_before_any_append(layers):
    """Native gate evidence only when rebuilt; no mocked/native serving claim."""
    config = {"model_type": "qwen2", "hidden_size": 2, "intermediate_size": 2,
              "num_hidden_layers": layers, "num_attention_heads": 1, "num_key_value_heads": 1,
              "vocab_size": 3, "max_position_embeddings": 16, "hidden_act": "silu",
              "rope_theta": 10000, "rms_norm_eps": "0.000001" + "0" * 15000,
              "tie_word_embeddings": True}
    encoded = canonical(config)
    assert len(encoded) <= 16 * 1024
    with pytest.raises(ValueError, match="string"):
        _native.FssSourceBuilder(encoded, 1, 1, ROPE)
