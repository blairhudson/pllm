"""Source recipe regression definitions; no checkpoint admission or execution.

Pure cases never resolve a runtime. Separately guarded ``rust`` cases check
native configuration resolution and refusal propagation only, not trained
responses or capacity. The refusal double cannot establish native admission.
"""

import json
import sys
from pathlib import Path

import pytest

from pllm import ConfigurationError, ExecutionBudget, Experiment, Model, Pipeline
from pllm.kernels import Cpu
from pllm.profiles import PumaThreePartyCpu
from pllm.protocols import PumaThreePartyDecoder
from pllm.roles import ClientOnlyRoles

with pytest.MonkeyPatch.context() as _example_path:
    _example_path.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples.papers.common import BUDGET as PAPER_BUDGET, MODEL
    from examples.papers.puma import experiment as original_experiment
    from examples.papers.puma_trained import (
        BUDGET,
        benchmark,
        exact_token_benchmark,
        exact_token_recipe,
        experiment,
        qwen_constructor_probe,
        run_qwen,
        smollm2_recipe,
    )


@pytest.mark.parametrize(("required", "floor"), [(2 << 30, 384 << 20), (5 << 30, 1 << 30)])
def test_smollm2_runner_floors_use_source_quote(monkeypatch, required, floor):
    def quote(candidate, *, backend, memory_budget_bytes):
        assert candidate.pipeline.model.expected_checkpoint_digest
        assert candidate.budget is BUDGET
        assert backend == "native" and memory_budget_bytes == 8 << 30
        return {"admitted": True, "runtime_floor_bytes": floor,
                "candidates": {"native": {"required_host_bytes": required}}}

    monkeypatch.setattr("pllm.runtime.benchmark_memory.benchmark_memory", quote)
    policy = smollm2_recipe("/local/snapshot")["sampling"].resource_policy
    assert policy.launch_available_bytes == required
    assert policy.ongoing_available_bytes == floor
    assert policy.aggregate_rss_bytes == 8 << 30
    assert policy.allowed_swap_growth_bytes == 0


def test_qwen_runner_keeps_exact_token_recipe_with_priced_floors(monkeypatch, tmp_path):
    snapshot = tmp_path / "pinned"
    output = tmp_path / "run.json"
    recipe = exact_token_recipe(snapshot)
    required, floor = 3 << 30, 512 << 20

    def quote(candidate, *, backend, memory_budget_bytes):
        expected = recipe["target"].to_spec()["parameters"]["model"]["experiment"]
        assert candidate.to_spec() == expected
        assert backend == "native" and memory_budget_bytes == 8 << 30
        return {"admitted": True, "runtime_floor_bytes": floor,
                "candidates": {"native": {"required_host_bytes": required}}}

    def execute(suite, *, inputs, output):
        case, = suite.cases
        assert case.target == recipe["target"]
        assert inputs == {case.name: recipe["inputs"]}
        policy = suite.sampling.resource_policy
        assert (policy.launch_available_bytes, policy.ongoing_available_bytes) == (required, floor)
        assert policy.aggregate_rss_bytes == 8 << 30
        assert policy.allowed_swap_growth_bytes == 0
        return output

    monkeypatch.setattr("pllm.runtime.benchmark_memory.benchmark_memory", quote)
    monkeypatch.setattr("pllm.metrics.benchmark_suite", execute)
    assert run_qwen(snapshot, output=output) == output


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (ValueError("PUMA truncation rejected: Bounds"), "bounds"),
        (ValueError("private source path"), "unexpected_failure"),
        (RuntimeError("private source path"), "unexpected_failure"),
    ],
)
def test_qwen_constructor_probe_reports_only_static_outcomes(monkeypatch, error, outcome):
    from types import SimpleNamespace

    from pllm import _native
    from pllm.configuration import Experiment

    def prepare(encoded, config, rows, outputs, source, composition):
        candidate = Experiment.from_spec(
            exact_token_recipe("/synthetic/offline/qwen-4plus2/snapshot")["target"]
            .to_spec()["parameters"]["model"]["experiment"]
        )
        assert (encoded, rows, outputs, source, composition) == (
            candidate.canonical_bytes(), 4, 2, b"\x01" * 32, bytes.fromhex(candidate.pipeline.digest()),
        )
        assert isinstance(config, bytes) and config
        raise error

    monkeypatch.setattr(_native, "ReplicatedPublisher", SimpleNamespace(_from_compact_source_request=prepare))
    assert qwen_constructor_probe() == {"stage": "compact_publisher_prepare", "outcome": outcome}


@pytest.mark.parametrize("close_fails", [False, True])
def test_qwen_constructor_probe_closes_prepared_owner(monkeypatch, close_fails):
    from types import SimpleNamespace

    from pllm import _native

    closed = []

    def close():
        closed.append(True)
        if close_fails:
            raise ValueError("private cleanup detail")

    def prepare(*args):
        return SimpleNamespace(close=close)

    monkeypatch.setattr(_native, "ReplicatedPublisher", SimpleNamespace(_from_compact_source_request=prepare))
    result = qwen_constructor_probe()
    assert closed == [True]
    if close_fails:
        assert result == {"stage": "compact_publisher_close", "outcome": "unexpected_failure"}
    else:
        assert result == {"stage": "compact_publisher_prepare", "outcome": "prepared_and_closed"}


class StructuralModelSource:
    """Protocol wrapper whose serialized source, not attributes, is consumed."""

    def __init__(self, model):
        self.source = "not-the-serialized-source"
        self.kind = model.kind
        self.model_id = model.model_id
        self.model = model
        self.spec_calls = 0

    def to_spec(self):
        self.spec_calls += 1
        return self.model.to_spec()


def legacy_pipeline(factory, model=MODEL):
    if factory is original_experiment:
        return PumaThreePartyCpu(model)
    return PumaThreePartyCpu(
        model,
        linear=PumaThreePartyDecoder(
            weights="public", range_policy="checked", storage="compact"
        ),
    )


class TestPureRecipe:
    @pytest.fixture(autouse=True)
    def forbid_runtime_resolution(self, monkeypatch):
        def forbidden(*args, **kwargs):
            pytest.fail("pure recipe checks must not resolve a runtime")

        monkeypatch.setattr(Experiment, "resolve", forbidden)
        monkeypatch.setattr("pllm.profiles.resolve_runtime_composition", forbidden)

    def test_exact_pin_policy_and_budget(self):
        candidate = experiment()
        assert candidate.name == "puma-trained-candidate"
        assert candidate.pipeline.model is MODEL
        assert MODEL.to_spec() == {
            "source": "Qwen/Qwen2.5-0.5B-Instruct",
            "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
            "local_files_only": True,
        }
        assert candidate.budget is BUDGET
        assert BUDGET.to_spec() == {
            "requests": 1, "max_input_tokens": 32, "max_new_tokens": 2,
        }
        assert type(candidate.pipeline) is Pipeline
        assert candidate.pipeline.components["linear"].get_params() == {
            "weights": "public",
            "range_policy": "checked",
            "max_abs_activation": 256,
            "lookup": "per_token",
            "selection": "expanded",
            "peer_transport": "http",
            "storage": "compact",
        }
        assert candidate.deployment.to_spec() == {
            "kind": "local", "root": ".pllm/papers/puma-trained",
        }

    def test_canonical_roundtrip_without_resolution(self):
        candidate = experiment()
        restored = Experiment.from_spec(json.loads(candidate.canonical_bytes()))
        assert restored.canonical_bytes() == candidate.canonical_bytes()
        assert restored.configuration_digest() == candidate.configuration_digest()
        assert restored.pipeline.components == candidate.pipeline.components

    def test_exact_token_recipe_is_inline_declaration_with_unchanged_guards(self, monkeypatch):
        def forbidden(*args, **kwargs):
            pytest.fail("recipe declaration must not inspect sources or execute benchmarks")

        # A nonexistent locator must suffice: construction is not source admission.
        with monkeypatch.context() as declaration_only:
            declaration_only.setattr("builtins.open", forbidden)
            declaration_only.setattr(Path, "open", forbidden)
            declaration_only.setattr(Path, "stat", forbidden)
            declaration_only.setattr(Path, "resolve", forbidden)
            declaration_only.setitem(sys.modules, "pllm._native", None)
            declaration_only.setattr("pllm.metrics.benchmark_target", forbidden)
            recipe = exact_token_recipe("/nonexistent/puma-local-snapshot")
            suite = exact_token_benchmark("/nonexistent/puma-local-snapshot")
        assert set(recipe) == {"target", "sampling", "inputs"}
        assert recipe["inputs"] == {"prompt": {"kind": "token_ids", "ids": [1, 2, 3, 4]}}
        (case,) = suite.cases
        assert case.target.to_spec() == recipe["target"].to_spec()
        assert suite.sampling == recipe["sampling"]
        public_suite = json.dumps(suite.to_spec())
        for field in ("inputs", "prompt", "ids"):
            assert json.dumps(field) not in public_suite
        target = recipe["target"]
        assert target.kind == "response"
        parameters = target.to_spec()["parameters"]
        assert parameters["backend"] == "native"
        assert parameters["local_dispatch"] is True
        for declared_target in (target, case.target):
            declared_parameters = declared_target.to_spec()["parameters"]
            assert declared_parameters["expected_input_tokens"] == 4
            assert declared_parameters["expected_output_tokens"] == 2
        from pllm.metrics import BenchmarkTarget, Scenario

        assert parameters["scenario"] == Scenario.cold(max_output_tokens=2).to_spec()
        inline = parameters["model"]["experiment"]
        assert "factory" not in inline
        candidate = Experiment.from_spec(inline)
        assert candidate.name == "puma-trained-exact-token-candidate"
        assert parameters["model"]["_input_identity"] == {
            "canonical": candidate.canonical_bytes().decode("utf-8"),
            "profile": experiment().pipeline.profile,
        }
        assert BenchmarkTarget.from_spec(target.to_spec()).to_spec() == target.to_spec()
        assert candidate.pipeline.model.to_spec() == {
            "source": "/nonexistent/puma-local-snapshot",
            "expected_checkpoint_digest": "f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd",
            "model_id": MODEL.model_id or MODEL.source,
            "revision": MODEL.revision,
            "local_files_only": True,
        }
        assert candidate.budget.to_spec() == {
            "requests": 1, "max_input_tokens": 4, "max_new_tokens": 2,
        }
        assert candidate.pipeline.components == experiment().pipeline.components
        # Profile label is retained alongside, not inside canonical Experiment.
        assert parameters["model"]["profile"] == experiment().pipeline.profile
        assert candidate.deployment == experiment().deployment
        assert recipe["sampling"] == benchmark().sampling
        assert recipe["sampling"].resource_policy.to_spec() == {
            "launch_available_bytes": 12 << 30,
            "ongoing_available_bytes": 8 << 30,
            "aggregate_rss_bytes": 8 << 30,
            "allowed_swap_growth_bytes": 0,
            "interval_seconds": 0.1,
            "availability_identity": "pllm.darwin.HOST_VM_INFO64.rev1.free_count+inactive_count.v1",
        }
        assert recipe["sampling"].memory_bytes == 8 << 30
        assert recipe["sampling"].processes == recipe["sampling"].repetitions == 1
        assert recipe["sampling"].warmups == 0
        assert experiment().budget is BUDGET
        assert BUDGET.max_input_tokens == 32
        default_parameters = benchmark().cases[0].target.to_spec()["parameters"]
        for field in ("local_dispatch", "expected_input_tokens", "expected_output_tokens"):
            assert field not in default_parameters

    @pytest.mark.parametrize("locator", [
        "", ".", "relative/snapshot", "~/snapshot", "Qwen/Qwen2.5-0.5B-Instruct",
        "https://example.com/snapshot", "hf://Qwen/snapshot", "file:///snapshot",
        "//server/snapshot", None,
    ])
    @pytest.mark.parametrize("factory", [exact_token_recipe, exact_token_benchmark])
    def test_exact_token_factories_reject_nonabsolute_or_remote_locator(self, factory, locator):
        with pytest.raises(ConfigurationError, match="absolute local snapshot locator"):
            factory(locator)

    def test_exact_token_recipe_accepts_path_without_reusing_mutable_inputs(self):
        first = exact_token_recipe(Path("/nonexistent/puma-local-snapshot"))
        first["inputs"]["prompt"]["ids"].append(5)
        second = exact_token_recipe("/nonexistent/puma-local-snapshot")
        assert second["inputs"] == {"prompt": {"kind": "token_ids", "ids": [1, 2, 3, 4]}}

    @pytest.mark.parametrize("override", ["model", "budget", "both"])
    def test_overrides_are_not_qualified_trained_candidates(self, override):
        model = Model.tiny() if override in {"model", "both"} else MODEL
        budget = PAPER_BUDGET if override in {"budget", "both"} else BUDGET
        configured = experiment(model=model, budget=budget)
        assert configured.name == "puma-override"
        assert configured.pipeline.model is model
        assert configured.budget is budget
        assert configured.pipeline.components["linear"] == experiment().pipeline.components["linear"]

    def test_original_factory_keeps_existing_defaults(self):
        original = original_experiment()
        assert original.name == "puma"
        assert original.pipeline.model is MODEL
        assert original.budget is PAPER_BUDGET
        assert original.budget == ExecutionBudget(
            requests=32, max_input_tokens=64, max_new_tokens=8
        )
        assert type(original.pipeline) is Pipeline
        assert original.pipeline.components["linear"] == PumaThreePartyDecoder()
        assert original.pipeline.components["linear"].params == {}
        assert original.pipeline.components["linear"].storage == "expanded"
        assert original.deployment.to_spec() == {
            "kind": "local", "root": ".pllm/papers/puma",
        }

    @pytest.mark.parametrize("factory", [original_experiment, experiment])
    def test_legacy_composition_and_full_experiment_identity(self, factory):
        configured = factory()
        legacy = legacy_pipeline(factory)
        assert type(configured.pipeline) is Pipeline
        assert configured.pipeline.profile == legacy.profile == "research.puma_three_party_cpu"
        assert set(configured.pipeline.components) == {"linear", "topology", "state", "kernels"}
        assert configured.pipeline.components["kernels"] == Cpu()
        assert configured.pipeline.components == legacy.components
        assert configured.pipeline.to_spec() == legacy.to_spec()
        assert configured.pipeline.canonical_bytes() == legacy.canonical_bytes()
        assert configured.pipeline.digest() == legacy.digest()
        equivalent = Experiment(
            configured.name, legacy, configured.deployment, configured.budget
        )
        assert configured.to_spec() == equivalent.to_spec()
        assert configured.canonical_bytes() == equivalent.canonical_bytes()
        assert configured.configuration_digest() == equivalent.configuration_digest()

    @pytest.mark.parametrize("factory", [original_experiment, experiment])
    def test_generic_nested_overrides_and_reconstruction(self, factory):
        configured = factory()
        changed = configured.with_params(
            pipeline__components__linear__weights="public",
            pipeline__components__linear__range_policy="checked",
            pipeline__components__linear__max_abs_activation=128,
        )
        linear = changed.pipeline.components["linear"]
        assert linear.get_params()["weights"] == "public"
        assert linear.get_params()["range_policy"] == "checked"
        assert linear.get_params()["max_abs_activation"] == 128
        assert changed.pipeline.components["kernels"] == configured.pipeline.components["kernels"]
        assert changed.configuration_digest() != configured.configuration_digest()
        assert configured.pipeline.components["linear"].get_params()["max_abs_activation"] == 256
        params = changed.get_params()
        assert params["pipeline__components__linear__max_abs_activation"] == 128
        restored_pipeline = Pipeline(**changed.pipeline.get_params(deep=False))
        assert restored_pipeline.to_spec() == changed.pipeline.to_spec()
        assert restored_pipeline.profile == changed.pipeline.profile
        restored = Experiment(**changed.get_params(deep=False))
        assert restored.canonical_bytes() == changed.canonical_bytes()
        assert restored.configuration_digest() == changed.configuration_digest()

    @pytest.mark.parametrize("factory", [original_experiment, experiment])
    def test_factory_preserves_actual_model_identity(self, factory):
        model = Model.tiny()
        assert factory(model=model).pipeline.model is model

    @pytest.mark.parametrize("factory", [original_experiment, experiment])
    def test_structural_model_source_uses_exact_spec(self, factory):
        source = StructuralModelSource(MODEL)
        configured = factory(model=source)
        assert source.spec_calls == 1
        assert isinstance(configured.pipeline.model, Model)
        assert configured.pipeline.model.to_spec() == MODEL.to_spec()
        assert configured.pipeline.model.source != source.source
        assert configured.pipeline.components == legacy_pipeline(factory).components
        if factory is experiment:
            assert configured.name == "puma-override"

    @pytest.mark.parametrize("factory", [original_experiment, experiment])
    @pytest.mark.parametrize("model", [None, "not-a-model-source", object()])
    def test_factory_refuses_non_model_sources(self, factory, model):
        with pytest.raises(
            ConfigurationError, match="^model must satisfy the ModelSource contract$"
        ):
            factory(model=model)

    @pytest.mark.parametrize("change", [
        {"weights": "private"},
        {"range_policy": "static"},
        {"lookup": "tiled"},
        {"lookup": "trie"},
        {"selection": "tiled"},
        {"peer_transport": "streams"},
    ])
    def test_existing_validation_refuses_unsupported_compact_combinations(self, change):
        policy = {"weights": "public", "range_policy": "checked", "storage": "compact"}
        with pytest.raises(ConfigurationError, match="compact PUMA storage requires"):
            PumaThreePartyDecoder(**(policy | change))

    @pytest.mark.parametrize("bound", [0, 1025, True])
    def test_existing_validation_refuses_invalid_checked_bounds(self, bound):
        with pytest.raises(ConfigurationError, match="invalid PUMA public execution policy"):
            PumaThreePartyDecoder(
                weights="public", range_policy="checked", storage="compact",
                max_abs_activation=bound,
            )


@pytest.mark.rust
def test_native_configuration_resolution_only():
    native = pytest.importorskip("pllm._native")
    from pllm.profiles import resolve_runtime_composition

    candidate = experiment()
    resolved = native.resolve_experiment(candidate.canonical_bytes())
    assert resolved.canonical_composition == candidate.pipeline.canonical_bytes()
    assert resolved.composition_digest == candidate.pipeline.digest()
    assert resolved.configuration_digest == candidate.configuration_digest()
    options = resolve_runtime_composition(candidate.pipeline)
    assert options is not None
    assert options.runtime_kind == "replicated"
    assert options.numeric_profile == PumaThreePartyDecoder.CHECKED_NUMERIC_PROFILE
    assert options.generation_policy == "fixed_length_greedy"
    public = candidate.resolve()
    assert public.canonical_composition == resolved.canonical_composition
    assert public.composition_digest == resolved.composition_digest
    assert public.configuration_digest == resolved.configuration_digest
    assert public.client_runtime == "compiled_replicated_v1"
    assert public.privacy_protocol == "replicated_q18"
    assert not public.requires_preparation
    assert public.inventory_policy == "none"
    assert public.prepared_inventory_rows == 0
    assert not public.background_inventory_refill


@pytest.mark.rust
@pytest.mark.parametrize("factory", [original_experiment, experiment])
def test_native_legacy_and_plain_pipeline_resolution_identity(factory):
    pytest.importorskip("pllm._native")
    budget = (
        ExecutionBudget(requests=32, max_input_tokens=32, max_new_tokens=8)
        if factory is original_experiment else BUDGET
    )
    configured = factory(budget=budget)
    assert configured.budget == budget
    equivalent = Experiment(
        configured.name, legacy_pipeline(factory), configured.deployment, configured.budget
    )
    public = configured.resolve()
    legacy = equivalent.resolve()
    assert public.profile == legacy.profile == "research.puma_three_party_cpu"
    assert public.canonical_composition == legacy.canonical_composition
    assert public.composition_digest == legacy.composition_digest
    assert public.configuration_digest == legacy.configuration_digest
    assert public.client_runtime == legacy.client_runtime == "compiled_replicated_v1"
    assert public.privacy_protocol == legacy.privacy_protocol == "replicated_q18"


@pytest.mark.rust
def test_native_original_default_refusal_matches_legacy():
    pytest.importorskip("pllm._native")
    configured = original_experiment()
    assert configured.budget == ExecutionBudget(
        requests=32, max_input_tokens=64, max_new_tokens=8
    )
    assert configured.pipeline.model.to_spec() == {
        "source": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "local_files_only": True,
    }
    assert configured.deployment.to_spec() == {
        "kind": "local", "root": ".pllm/papers/puma",
    }
    assert configured.pipeline.to_spec()["components"] == {
        "linear": {"component": "pllm/puma-three-party-decoder/v1", "params": {}},
        "topology": {"component": "pllm/three-party-replicated/v1", "params": {}},
        "state": {"component": "pllm/replicated-private-prefix/v1", "params": {}},
        "kernels": {"component": "pllm/cpu", "params": {"threads": 1}},
    }
    assert configured.pipeline.components["linear"].get_params() == {
        "weights": "private", "range_policy": "static", "max_abs_activation": 256,
        "lookup": "per_token", "selection": "expanded", "peer_transport": "http",
        "storage": "expanded",
    }
    equivalent = Experiment(
        configured.name, legacy_pipeline(original_experiment), configured.deployment, configured.budget
    )
    assert configured.to_spec() == equivalent.to_spec()
    assert configured.canonical_bytes() == equivalent.canonical_bytes()
    for candidate in (configured, equivalent):
        with pytest.raises(ConfigurationError) as failure:
            candidate.resolve()
        assert str(failure.value) == "replicated source, deployment or workload is unsupported"
        assert isinstance(failure.value.__cause__, ValueError)


@pytest.mark.rust
def test_native_resolution_refuses_representative_component_identity_mismatch():
    pytest.importorskip("pllm._native")
    configured = experiment().with_params(
        pipeline__components__topology=ClientOnlyRoles()
    )
    assert configured.pipeline.components["topology"] == ClientOnlyRoles()
    # Generic construction is not admission; this mismatch fails at resolution.
    with pytest.raises(ConfigurationError):
        configured.resolve()


@pytest.mark.rust
def test_native_configuration_refusal_propagates_without_recipe_fallback(monkeypatch):
    native = pytest.importorskip("pllm._native")
    candidate = experiment()
    payloads = []
    refusal = ValueError("trained recipe native configuration refused")

    def reject(payload):
        payloads.append(payload)
        raise refusal

    # Failure-control test only: never substitute a successful runtime/model.
    monkeypatch.setattr(native, "resolve_experiment", reject)
    with pytest.raises(ConfigurationError, match="trained recipe native configuration refused") as failure:
        candidate.resolve()
    assert failure.value.__cause__ is refusal
    assert payloads == [candidate.canonical_bytes()]
    assert candidate.budget is BUDGET
