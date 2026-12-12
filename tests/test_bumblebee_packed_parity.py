"""Generated, checkpoint-free parity; native entry is explicitly opt-in."""

from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import stat
import sys
from types import SimpleNamespace

import pytest

from benchmarks.research import bumblebee_packed_parity as gate


def _record(tmp_path):
    files = {}
    for label in (*gate.EVIDENCE, *gate.MODULES):
        path = tmp_path / label
        if label == "seal_cmake_cache":
            content = "".join(f"{flag}:BOOL=OFF\n" for flag in (
                "SEAL_USE_GAUSSIAN_NOISE", "SEAL_USE_INTEL_HEXL", "BUILD_SHARED_LIBS",
            ))
        elif label == "seal_config":
            content = '#define SEAL_VERSION "4.3.3"\n/* #undef SEAL_USE_GAUSSIAN_NOISE */\n'
        else:
            content = label
        path.write_text(content)
        files[label] = {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}
    return {**gate.SOURCE_PROFILE, "pllm_commit": "a" * 40, "files": files}


def _write_record(path, record):
    raw = json.dumps(record).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def test_build_record_fails_closed(tmp_path):
    record = _record(tmp_path)
    path = tmp_path / "review"
    digest = _write_record(path, record)
    assert gate.reviewed_build(path, digest)[0] == record
    with pytest.raises(ValueError, match="record digest mismatch"):
        gate.reviewed_build(path, "b" * 64)
    (tmp_path / "sealapi_extension").write_text("different binary")
    with pytest.raises(ValueError, match="digest mismatch: sealapi_extension"):
        gate.reviewed_build(path, digest)
    digest = _write_record(path, {**record, "seal_build": "bazel-4.1.1"})
    with pytest.raises(ValueError, match="CMake SEAL 4.3.3"):
        gate.reviewed_build(path, digest)


@pytest.mark.parametrize("label,content,match", [
    ("seal_cmake_cache", "SEAL_USE_GAUSSIAN_NOISE:BOOL=ON\n", "CMake option"),
    ("seal_config", '#define SEAL_VERSION "4.3.3"\n#define SEAL_USE_GAUSSIAN_NOISE\n',
     "generated SEAL configuration"),
])
def test_pinned_record_cannot_enable_unsupported_sampler(tmp_path, label, content, match):
    record = _record(tmp_path)
    (tmp_path / label).write_text(content)
    record["files"][label]["sha256"] = sha256(content.encode()).hexdigest()
    path = tmp_path / "review"
    with pytest.raises(ValueError, match=match):
        gate.reviewed_build(path, _write_record(path, record))


def test_missing_link_evidence_refused(tmp_path):
    record = _record(tmp_path)
    path = tmp_path / "review"
    del record["files"]["seal_archive"]
    with pytest.raises(ValueError, match="incomplete reviewed build file set"):
        gate.reviewed_build(path, _write_record(path, record))


@pytest.mark.parametrize("preloaded", ["pllm", "pllm.runtime.coefficient_repacking", "examples.benchmarks",
                                      "_sealapi_cpp", "tenseal.sealapi._sealapi_cpp"])
def test_preloaded_packages_refused_before_module_resolution(preloaded, monkeypatch):
    monkeypatch.setitem(sys.modules, preloaded, None)
    monkeypatch.setattr(gate, "module_spec", lambda _: pytest.fail("reached origin discovery"))
    with pytest.raises(ValueError, match="already imported"):
        gate.preflight({})


@pytest.mark.parametrize("fault,reason", [
    ("editable", "expected installed PLLM wheel"),
    ("projection", "unreviewed import origin: projection"),
    ("nested_extension", "unreviewed import origin: sealapi_extension"),
])
def test_launch_origin_refused_before_import(tmp_path, monkeypatch, fault, reason):
    paths = {label: tmp_path / label for label in gate.MODULES}
    paths.update(
        pllm_package=tmp_path / "pllm/__init__.py",
        pllm_native=tmp_path / "pllm/_native.so",
        packing=tmp_path / "pllm/runtime/coefficient_repacking.py",
        projection=Path(gate.__file__).resolve().parents[2] / "examples/benchmarks/qwen_bumblebee_coefficient_pair.py",
        resource_runner=Path(gate.__file__).resolve().parents[2] / "examples/benchmarks/qwen_bumblebee_trained_key.py",
    )
    monkeypatch.setattr(gate.sysconfig, "get_path", lambda _: str(tmp_path))
    monkeypatch.setattr(gate.sys, "modules", {})
    if fault == "editable":
        paths["packing"] = tmp_path / "checkout/packing.py"

    def spec(name):
        label = next(label for label, module in gate.MODULES.items() if module == name)
        path = paths[label]
        if fault == "projection" and label == "projection":
            path = tmp_path / "shadow/projection.py"
        if fault == "nested_extension" and label == "sealapi_extension":
            return None
        return SimpleNamespace(origin=str(path), loader=gate.ExtensionFileLoader(name, str(path)))

    monkeypatch.setattr(gate, "module_spec", spec)
    with pytest.raises(ValueError, match=reason):
        gate.preflight(paths)


def test_missing_same_linked_inverse_api_refused():
    seal = SimpleNamespace(Encryptor=object, Ciphertext=object, SecretKey=object,
                           SEALContext=SimpleNamespace(ContextData=object))
    with pytest.raises(ValueError, match="inverse_ntt_negacyclic_harvey.*same-linked probe"):
        gate.validate_apis(seal, SimpleNamespace(NTTTables=object), None)


def test_wrong_key_context_refused_before_reading_rns():
    first = SimpleNamespace(parms_id=lambda: "data", prev_context_data=lambda: pytest.fail("read wrong chain"))
    key = SimpleNamespace(parms_id=lambda: "wrong-key")
    context = SimpleNamespace(parameters_set=lambda: True, using_keyswitching=lambda: True,
                              first_context_data=lambda: first, key_context_data=lambda: key,
                              first_parms_id=lambda: "data", key_parms_id=lambda: "key")
    with pytest.raises(ValueError, match="unexpected first-data/key context chain"):
        gate.validate_context(None, context)


def test_near_half_control_load_uses_memory_when_available(tmp_path):
    frame = bytes(4 * gate.phase.DEGREE * 8 + 113)
    context = object()
    calls = []
    control = SimpleNamespace(load_bytes=lambda *args: calls.append(args),
                              load=lambda *_: pytest.fail("reached filesystem loader"))
    gate.load_control_frame(control, context, frame, tmp_path)
    assert calls == [(context, frame)] and not list(tmp_path.iterdir())


def test_near_half_scratch_is_private_bounded_and_removed_on_failure(tmp_path):
    frame = bytes(4 * gate.phase.DEGREE * 8 + 113)

    def refuse(context, file):
        path = Path(file)
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert path.stat().st_size == len(frame)
        raise RuntimeError("SEAL load refused")

    control = SimpleNamespace(load=refuse)
    with pytest.raises(RuntimeError, match="SEAL load refused"):
        gate.load_control_frame(control, None, frame, tmp_path)
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="invalid near-half frame extent"):
        gate.load_control_frame(control, None, frame + b"x", tmp_path)
    assert not list(tmp_path.iterdir())


def test_origin_discovery_handles_namespace_packages_without_imports(tmp_path, monkeypatch):
    source = tmp_path / "parity_namespace" / "nested" / "projection.py"
    source.parent.mkdir(parents=True)
    source.touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = gate.module_spec("parity_namespace.nested.projection")
    assert Path(spec.origin) == source
    assert "parity_namespace" not in sys.modules


def test_copied_key_canonicalizes_lazy_inverse_on_all_limbs():
    class Plain:
        def __getitem__(self, i):
            return i % gate.phase.DEGREE

        def coeff_count(self):
            return len(gate.KEY_MODULI) * gate.phase.DEGREE

        def is_ntt_form(self):
            return True

    seal = SimpleNamespace(Modulus=int, is_valid_for=lambda key, context: True)
    context = SimpleNamespace(key_parms_id=lambda: 42)
    secret = SimpleNamespace(data=Plain, parms_id=lambda: 42)
    calls = []

    def inverse(words, table):
        power, q = table
        assert power == 12 and words == list(range(gate.phase.DEGREE))
        calls.append(q)
        return [q + 1, 2 * q - 1] + [q] * (gate.phase.DEGREE - 2)

    util = SimpleNamespace(NTTTables=lambda *args: args, inverse_ntt_negacyclic_harvey=inverse)
    assert gate.copied_key(seal, util, context, secret) == (1, -1) + (0,) * (gate.phase.DEGREE - 2)
    assert tuple(calls) == gate.KEY_MODULI
    util.inverse_ntt_negacyclic_harvey = lambda words, table: (
        [0] * gate.phase.DEGREE if table[1] == gate.phase.SPECIAL_MODULUS else inverse(words, table)
    )
    with pytest.raises(ValueError, match="inconsistent secret"):
        gate.copied_key(seal, util, context, secret)


def test_selected_check_reads_both_limbs_and_rejects_last_lane_errors():
    phase = gate.phase
    n = phase.DEGREE
    secret = (1, -1) + (0,) * (n - 2)
    dots = tuple(range(-128, 128))
    encoded = tuple((phase.Q * m + phase.T // 2) // phase.T for m in dots) + (0,) * (n - gate.LANES)
    c0 = tuple(tuple((v - s) % q for v, s in zip(encoded, secret, strict=True)) for q in phase.DATA_MODULI)
    c1 = (1,) + (0,) * (n - 1)
    plain = tuple(m % phase.T for m in dots)
    _, _, ceiling = phase.packed_error_bound("symmetric_q")
    gate.check_selected((c0, (c1, c1)), secret, dots, plain, ceiling, Random(3), lambda: None)
    bad = plain[:-1] + (plain[-1] + 1,)
    with pytest.raises(ValueError, match="dot/SEAL mismatch at lane 255"):
        gate.check_selected((c0, (c1, c1)), secret, dots, bad, ceiling, Random(3), lambda: None)
    with pytest.raises(ValueError, match="analytic rounding margin"):
        gate.check_selected((c0, (c1, c1)), secret, dots, plain, phase.Q, Random(3), lambda: None)
    changed = (*c0[0][:255], (c0[0][255] + 1) % phase.DATA_MODULI[0], *c0[0][256:])
    with pytest.raises(ValueError, match="error exceeds analytic envelope at lane 255"):
        gate.check_selected(((changed, c0[1]), (c1, c1)), secret, dots, plain, ceiling, Random(3), lambda: None)


def test_resource_quote_covers_raw_frontier_keys_and_pads():
    quote = gate.resource_quote()
    assert quote["traced_frontier_words"] == 32 << 20
    assert quote["galois_key_words"] == 9 << 19
    assert quote["four_pad_and_two_opening_words"] == 384 << 10
    assert quote["aggregate_peak_with_margin_estimate"] < 8 << 30


def test_terminal_veto_does_not_publish_parity(tmp_path, monkeypatch):
    from examples.benchmarks import qwen_bumblebee_trained_key as runner
    from pllm.runtime import benchmark_resources as scope, host_swap

    output = tmp_path / "report.json"
    events = []
    monkeypatch.setattr(gate, "reviewed_build", lambda *_: ({}, {}))
    monkeypatch.setattr(gate, "preflight", lambda _: None)
    monkeypatch.setattr(gate, "import_reviewed", lambda *_: runner)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: {
        "schema": "pllm.host_swap_observation.v1", "abi": host_swap.ABI,
        "counter_source": host_swap.COUNTER_SOURCE, "available_estimate_source": host_swap.AVAILABLE_SOURCE,
        "free_source": host_swap.FREE_SOURCE, "page_size_source": host_swap.PAGE_SOURCE,
        "headroom_metric": "available_estimate_bytes", "pressure": "normal", "page_bytes": 4096,
        "free_count_including_speculative": 0, "speculative_count": 0, "inactive_count": 1 << 23,
        "free_bytes": 0, "available_estimate_bytes": 32 << 30, "physical_total_bytes": 32 << 30,
        "swap_used_bytes": 0, "swapout_pages": 0, "swapout_bytes": 0, "pageout_bytes_diagnostic": 0,
    })

    def observe(record, digest, directory, resources):
        (directory / "discard").touch()
        events.append(directory)
        return {"lanes": gate.LANES}

    def veto(self):
        assert events and not events[0].exists()
        raise RuntimeError("terminal parity veto")

    monkeypatch.setattr(gate, "run_reviewed", observe)
    monkeypatch.setattr(scope.ExecutionResourceScope, "_success_handoff", veto)
    with pytest.raises(RuntimeError, match="terminal parity veto"):
        gate.execute(tmp_path / "review", "", tmp_path, output)
    assert not list(tmp_path.iterdir())


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PACKED_PARITY") != "1", reason="opt-in linked SEAL parity")
def test_live_generated_packed_parity(tmp_path, record_property):
    path = Path(os.environ["PLLM_BUMBLEBEE_PACKED_BUILD_RECORD"])
    digest = os.environ["PLLM_BUMBLEBEE_PACKED_BUILD_SHA256"]
    output = tmp_path / "generated-packed-parity.json"
    gate.execute(path, digest, tmp_path, output)
    report = json.loads(output.read_text())
    assert report["complete"] and set(report["modes"]) == {"symmetric_q", "public_qp_to_q"}
    assert all(data["lanes"] == gate.LANES for data in report["modes"].values())
    record_property("generated_packed_parity", json.dumps(report, allow_nan=False))
