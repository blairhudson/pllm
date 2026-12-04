"""Research mappings live in the docs and cannot select SDK components."""

import ast
import importlib
import json
from pathlib import Path

import pytest

from pllm import Experiment
from pllm.components import ComponentRef, NotYetImplementedError, create_component, get
from pllm.configuration import ConfigurationError
from pllm.providers import discover_providers

from test_providers import provider_fixture

ROOT = Path(__file__).resolve().parents[1]
METHODS = json.loads((ROOT / "docs/data/research/planned_methods.json").read_text())["entries"]


def test_paper_mappings_match_the_public_sdk_boundary() -> None:
    assert not (ROOT / "python/pllm/components/planned_methods.json").exists()
    components = importlib.import_module("pllm.components")
    for name in ("PlannedComponent", "planned_component", "planned_components"):
        assert name not in components.__all__
        assert not hasattr(components, name)

    for method in METHODS:
        module = importlib.import_module(method["module"])
        name = method["name"]
        typed = {
            node.name
            for node in ast.parse(Path(module.__file__).with_suffix(".pyi").read_text()).body
            if isinstance(node, ast.ClassDef)
        }
        if method.get("status") == "implemented":
            assert name in module.__all__
            assert name in typed
            implementation = getattr(module, name)
            if method.get("kind", "candidate") == "candidate":
                assert issubclass(implementation, ComponentRef)
        else:
            assert name not in module.__all__
            assert name not in typed
            assert not hasattr(module, name)


def test_reserved_identities_fail_before_generic_configuration_or_search() -> None:
    identities = [
        "/".join(filter(None, ("pllm/planned", method["paper"], method.get("method_id"), "v1")))
        for method in METHODS
    ]
    for identity in (*identities, "pllm/planned/unknown/v1", "pllm/planned/ring-pcg/v2",
                     "pllm/planned/ring-pcg/forged/v1", "pllm/planned/"):
        for entry in (ComponentRef, lambda identifier: create_component(identifier, {}), get):
            with pytest.raises(ConfigurationError, match="(?:reserved planned component|retired planned)"):
                entry(identity)

    with pytest.raises(NotYetImplementedError, match="research method roadmap") as captured:
        Experiment.from_spec({
            "schema": "pllm.experiment.v2",
            "name": "cannot-search-pending",
            "pipeline": {
                "model": {"source": "org/model"},
                "components": {"correlation": {
                    "component": "pllm/planned/ring-pcg/v1",
                    "params": {},
                }},
            },
            "deployment": {"kind": "local", "root": "local://cannot-search-pending"},
            "budget": {"requests": 1, "max_input_tokens": 1, "max_new_tokens": 1},
        })
    assert captured.value.identity == "pllm/planned/ring-pcg/v1"


@pytest.mark.parametrize("suffix", ["ring-pcg/v1", "breaking-euston/v1", "maverick/coded-verification/v1",
                                   "not-in-catalog/v1"])
def test_provider_cannot_claim_a_reserved_identity_without_importing_factory(tmp_path, suffix: str) -> None:
    entry_point, *_ = provider_fixture(tmp_path, component=f"pllm/planned/{suffix}")
    with pytest.raises(ConfigurationError, match="reserved planned component identity"):
        discover_providers(entry_points=[entry_point])
    assert entry_point.loaded is False
