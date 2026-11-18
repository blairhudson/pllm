"""Frontend contracts only: stub components/runner, never load SDK or HE backends."""

import builtins
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "examples/benchmarks/paper_primitives.py"
PAYLOAD = '{ "unchanged": true }\n'
EXPECTED = {
    "torus-lwe-identity-key-switch": ("pllm.protocols", "TorusLweIdentityKeySwitch", {}, 4, None),
    "normalized-squaring-reference": ("pllm.operators", "PolynomialSoftmaxReference",
                                       {"mode": "normalized_squaring"}, 1, {"width": 4}),
    "raa-i8": ("pllm.protocols", "MaverickDelegatedLinear", {}, 8, {"rows": 64, "columns": 64}),
    "rescale16-floor": ("pllm.nonlinear", "SharedRescale",
                        {"bits": 16, "shift": 7, "rounding": "floor", "layout": "unfused",
                         "backend": "prefix_dpf"}, 64, None),
    "masked-wire-q12": ("pllm.nonlinear", "MaskedWireGatedMultiplyQ12", {"layout": "unfused"}, 64, None),
    "bfv-repacked-embedding": ("pllm.protocols", "PrivateEmbeddingLookup",
                               {"vocabulary_size": 256, "precision": "mixed_4_3_3",
                                "repacking": "pack_lwes", "conversion": "party_local"}, 64, None),
    "ckks-diagonal-reference": ("pllm.protocols", "PackedEncryptedLinear",
                                {"rotation_keys": "single"}, 4, {"rows": 8, "columns": 8}),
    "gkm-q11-linear-core": ("pllm.protocols", "OpenWeightVerifiableOutsourcing", {}, 1, {"size": 8}),
    "puma-ring-product": ("pllm.protocols", "ReplicatedSecretMultiply", {}, 4, {"primitive": "ring_product"}),
}
MAPPINGS = {
    "maverick": "raa-i8", "fusefss": "rescale16-floor", "sigma": "masked-wire-q12",
    "bumblebee": "bfv-repacked-embedding", "cachemir": "ckks-diagonal-reference",
    "nexus": "ckks-diagonal-reference", "gkm": "gkm-q11-linear-core",
    "puma": "puma-ring-product", "thor": "normalized-squaring-reference",
    "rosetta": "torus-lwe-identity-key-switch",
}


@pytest.fixture
def frontend(monkeypatch):
    # Test isolation only. Product refuses inherited values, never unsets them.
    monkeypatch.delenv("PLLM_HOST_SOURCE_CONFIG", raising=False)
    original = builtins.__import__
    original_import_module = importlib.import_module
    blocked_roots = {
        "pllm", "_sealapi_cpp", "tenseal", "torch", "transformers",
        "tokenizers", "safetensors", "examples",
    }

    def check_import(name):
        if name.split(".")[0] in blocked_roots:
            raise AssertionError(f"unexpected SDK/backend/model/paper import: {name}")

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        resolved = name
        if level and globals and globals.get("__package__"):
            resolved = importlib.util.resolve_name("." * level + name, globals["__package__"])
        check_import(resolved)
        return original(name, globals, locals, fromlist, level)

    def guarded_import_module(name, package=None):
        resolved = importlib.util.resolve_name(name, package) if name.startswith(".") else name
        check_import(resolved)
        return original_import_module(name, package)

    # Guard both entrypoints before module load, not merely after dispatch.
    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(importlib, "import_module", guarded_import_module)
    spec = importlib.util.spec_from_file_location("paper_primitives_under_test", SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def install_stubs(frontend, monkeypatch, capsys, runner=None):
    """Enforce frontend imports only, not the real runner's transitive boundary."""
    events = []
    report = SimpleNamespace(to_json=lambda: PAYLOAD)
    metrics = ModuleType("pllm.metrics")

    def benchmark(component, **kwargs):
        events.append(("runner", component, kwargs))
        return runner(component, **kwargs) if runner is not None else report

    metrics.benchmark_operator = benchmark
    # Capture the fixture's guards, never the unguarded import entrypoints.
    captured_guard = builtins.__import__
    captured_import_module_guard = importlib.import_module
    stubs = {"pllm.metrics": metrics}
    for name in ("pllm.protocols", "pllm.nonlinear", "pllm.operators"):
        adapter = ModuleType(name)
        for module, component, _, _, _ in EXPECTED.values():
            if module != name:
                continue

            def construct(_component=component, **kwargs):
                diagnostic = capsys.readouterr()
                assert diagnostic.out == ""
                assert "paper=" in diagnostic.err
                assert "shared case=" in diagnostic.err
                assert "numeric/trust scope=" in diagnostic.err
                assert "exclusions=" in diagnostic.err
                value = SimpleNamespace(component=_component, kwargs=kwargs)
                events.append(("factory", value))
                return value

            setattr(adapter, component, construct)
        stubs[name] = adapter

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in stubs:
            return stubs[name]
        return captured_guard(name, globals, locals, fromlist, level)

    def import_component(name, package=None):
        if name in stubs:
            return stubs[name]
        return captured_import_module_guard(name, package)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(importlib, "import_module", import_component)
    monkeypatch.setattr(frontend, "import_module", import_component)
    return events, report


def test_list_and_help_are_inert(frontend, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(frontend, "import_module", lambda name: pytest.fail(name))
    assert frontend.main(["--list"]) == 0
    listing = capsys.readouterr()
    assert listing.err == ""
    assert len(listing.out.splitlines()) == 10
    for paper, case_id in MAPPINGS.items():
        assert f"{paper}: case={case_id or 'none'};" in listing.out
    assert listing.out.count("exclusions=") == 10
    assert listing.out.count("static availability=") == 10
    assert listing.out.count("optional extra=") == 10
    assert "execution unqualified" in listing.out
    assert "_sealapi_cpp" in listing.out
    assert listing.out.count("static availability=defined, execution unqualified") == 10
    assert listing.out.count("static availability=unsupported") == 0
    for paper in ("gkm", "puma"):
        line = next(line for line in listing.out.splitlines() if line.startswith(f"{paper}:"))
        assert "declared source only" in line
        assert "matching rebuilt Python/Native exports" in line
        assert "authorized origin/correctness checks" in line
        assert "version equality insufficient; not probed" in line
    with pytest.raises(SystemExit) as help_exit:
        frontend.main(["--help"])
    assert help_exit.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Declared source cases are not installed availability" in help_text
    with pytest.raises(SystemExit) as invalid:
        frontend.main(["--list", "--output", str(tmp_path / "list.json")])
    assert invalid.value.code == 2


def test_exact_factory_kwargs_and_table(frontend):
    assert frontend.PAPER_CASES == MAPPINGS
    assert set(frontend.CASES) == set(EXPECTED)
    assert len(frontend.CASES) == 9
    assert frontend.UNSUPPORTED == {}
    for case_id, (module, component, kwargs, lanes, geometry) in EXPECTED.items():
        case = frontend.CASES[case_id]
        assert (case.module, case.component, dict(case.kwargs)) == (module, component, kwargs)
        assert (case.lanes, case.samples) == (lanes, 3)
        assert (None if case.geometry is None else dict(case.geometry)) == geometry


@pytest.mark.parametrize("paper", [paper for paper, case_id in MAPPINGS.items() if case_id])
def test_exact_runner_arguments(frontend, monkeypatch, capsys, paper):
    events, _ = install_stubs(frontend, monkeypatch, capsys)
    assert frontend.main(["--paper", paper]) == 0
    module, component, kwargs, lanes, geometry = EXPECTED[MAPPINGS[paper]]
    assert len(events) == 2
    assert events[0][0] == "factory"
    value = events[0][1]
    assert (value.component, value.kwargs) == (component, kwargs)
    expected_runner = {"lanes": lanes, "samples": 3}
    if geometry is not None:
        expected_runner["geometry"] = geometry
    assert events[1] == ("runner", value, expected_runner)
    assert capsys.readouterr().out == PAYLOAD


@pytest.mark.parametrize("paper", ["cachemir", "nexus"])
def test_ckks_alias_identity_and_one_call(frontend, monkeypatch, capsys, paper):
    assert frontend.PAPER_CASES["cachemir"] == frontend.PAPER_CASES["nexus"]
    assert frontend.CASES[frontend.PAPER_CASES["cachemir"]] is frontend.CASES[frontend.PAPER_CASES["nexus"]]
    events, _ = install_stubs(frontend, monkeypatch, capsys)
    assert frontend.main(["--paper", paper]) == 0
    assert sum(event[0] == "runner" for event in events) == 1
    assert capsys.readouterr().out == PAYLOAD


def test_rosetta_toy_scope_and_source_config_preflight(frontend, monkeypatch, capsys):
    monkeypatch.setattr(frontend, "import_module", lambda name: pytest.fail(name))
    case = frontend.CASES[frontend.PAPER_CASES["rosetta"]]
    assert case.component == "TorusLweIdentityKeySwitch"
    assert case.geometry is None
    assert case is not frontend.CASES[frontend.PAPER_CASES["nexus"]]
    assert case is not frontend.CASES[frontend.PAPER_CASES["bumblebee"]]
    assert "NONSECURE toy" in case.scope and "64->64" in case.scope
    assert "UNBUILT, UNRUN" in case.scope and "NOT Gaussian" in case.scope
    assert "not source-exact HE3DB 64->32, PBS, HomComp" in case.exclusions
    for inherited in ("", "public.json"):
        monkeypatch.setenv("PLLM_HOST_SOURCE_CONFIG", inherited)
        with pytest.raises(SystemExit) as invalid:
            frontend.main(["--paper", "rosetta"])
        assert invalid.value.code == 2
        diagnostic = capsys.readouterr()
        assert diagnostic.out == ""
        assert "PLLM_HOST_SOURCE_CONFIG must be absent" in diagnostic.err
        assert frontend.os.environ["PLLM_HOST_SOURCE_CONFIG"] == inherited


def test_thor_clear_scope_and_source_config_preflight(frontend, monkeypatch, capsys):
    monkeypatch.setattr(frontend, "import_module", lambda name: pytest.fail(name))
    assert frontend.PAPER_CASES["thor"] == "normalized-squaring-reference"
    case = frontend.CASES[frontend.PAPER_CASES["thor"]]
    assert case is not frontend.CASES[frontend.PAPER_CASES["nexus"]]
    assert case.module == "pllm.operators"
    assert "CLEAR component-reference" in case.scope
    assert "UNBUILT, UNRUN" in case.scope
    assert "not HE, full THOR" in case.exclusions
    for inherited in ("", "public.json"):
        monkeypatch.setenv("PLLM_HOST_SOURCE_CONFIG", inherited)
        with pytest.raises(SystemExit) as invalid:
            frontend.main(["--paper", "thor"])
        assert invalid.value.code == 2
        diagnostic = capsys.readouterr()
        assert diagnostic.out == ""
        assert "PLLM_HOST_SOURCE_CONFIG must be absent" in diagnostic.err
        assert frontend.os.environ["PLLM_HOST_SOURCE_CONFIG"] == inherited
    # List/help remain inert even with inherited source configuration.
    assert frontend.main(["--list"]) == 0


@pytest.mark.parametrize("flag", ["--model", "--backend", "--memory", "--geometry", "--profile", "--samples", "--lanes"])
def test_no_model_loading_or_overrides(frontend, monkeypatch, flag):
    monkeypatch.setattr(frontend, "import_module", lambda name: pytest.fail(name))
    with pytest.raises(SystemExit) as invalid:
        frontend.main(["--paper", "maverick", flag, "override"])
    assert invalid.value.code == 2


@pytest.mark.parametrize("paper", ["maverick", "fusefss", "sigma", "gkm", "puma", "thor", "rosetta"])
def test_non_he_optional_backend_isolation(frontend, monkeypatch, capsys, paper):
    # Fixture guards both import forms from module load through stubbed dispatch.
    # This does not execute or qualify the real SDK runner's transitive imports.
    events, _ = install_stubs(frontend, monkeypatch, capsys)
    assert frontend.main(["--paper", paper]) == 0
    assert len(events) == 2


@pytest.mark.parametrize("paper", ["bumblebee", "cachemir", "nexus"])
def test_runner_exception_propagates(frontend, monkeypatch, capsys, tmp_path, paper):
    # Generic injected runner failure; no actual CKKS/BFV backend is exercised.
    error = RuntimeError("encrypted operators require pllm.run[he]")

    def injected_failure(component, **kwargs):
        raise error

    events, _ = install_stubs(frontend, monkeypatch, capsys, runner=injected_failure)
    output = tmp_path / "missing.json"
    with pytest.raises(RuntimeError) as caught:
        frontend.main(["--paper", paper, "--output", str(output)])
    assert caught.value is error
    assert str(caught.value) == "encrypted operators require pllm.run[he]"
    assert len(events) == 2
    assert not output.exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("paper", ["gkm", "puma", "thor", "rosetta"])
def test_native_export_style_exception_propagates(frontend, monkeypatch, capsys, tmp_path, paper):
    # Stub propagation only, not evidence of an actual installed missing export.
    error = AttributeError("Native module has no attribute 'missing_primitive_export'")

    def injected_failure(component, **kwargs):
        raise error

    events, _ = install_stubs(frontend, monkeypatch, capsys, runner=injected_failure)
    output = tmp_path / "missing-export.json"
    with pytest.raises(AttributeError) as caught:
        frontend.main(["--paper", paper, "--output", str(output)])
    assert caught.value is error
    assert str(caught.value) == "Native module has no attribute 'missing_primitive_export'"
    assert len(events) == 2
    assert not output.exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("publish", [False, True])
def test_report_serialization_unchanged(frontend, monkeypatch, capsys, tmp_path, publish):
    _, report = install_stubs(frontend, monkeypatch, capsys)
    serializations = []

    def to_json():
        serializations.append(True)
        return PAYLOAD

    report.to_json = to_json
    output = tmp_path / "report.json"
    args = ["--paper", "thor"]
    if publish:
        args.extend(["--output", str(output)])
    assert frontend.main(args) == 0
    assert serializations == [True]
    assert capsys.readouterr().out == PAYLOAD
    if publish:
        assert output.read_text() == PAYLOAD


@pytest.mark.parametrize("kind", ["existing", "dangling", "directory", "missing-parent", "file-parent"])
def test_output_preflight_refuses_before_import(frontend, monkeypatch, capsys, tmp_path, kind):
    monkeypatch.setattr(frontend, "import_module", lambda name: pytest.fail(name))
    output = tmp_path / "output.json"
    if kind == "existing":
        output.write_text("keep")
    elif kind == "dangling":
        output.symlink_to(tmp_path / "absent")
    elif kind == "directory":
        output.mkdir()
    elif kind == "missing-parent":
        output = tmp_path / "absent" / "output.json"
    else:
        parent = tmp_path / "file"
        parent.write_text("keep")
        output = parent / "output.json"
    with pytest.raises(SystemExit) as invalid:
        frontend.main(["--paper", "maverick", "--output", str(output)])
    assert invalid.value.code == 2
    assert capsys.readouterr().out == ""
    if kind == "existing":
        assert output.read_text() == "keep"
    elif kind == "dangling":
        assert output.is_symlink() and not output.exists()
    elif kind == "missing-parent":
        assert not output.parent.exists()


def test_exclusive_create_race_refuses_publication(frontend, monkeypatch, capsys, tmp_path):
    output = tmp_path / "race.json"

    def race(component, **kwargs):
        output.write_text("racing writer")
        return SimpleNamespace(to_json=lambda: PAYLOAD)

    events, _ = install_stubs(frontend, monkeypatch, capsys, runner=race)
    with pytest.raises(FileExistsError):
        frontend.main(["--paper", "maverick", "--output", str(output)])
    assert len(events) == 2
    assert output.read_text() == "racing writer"
    assert capsys.readouterr().out == ""
