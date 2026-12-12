"""Generated, checkpoint-free parity; native entry is explicitly opt-in."""

from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from benchmarks.research import bumblebee_packed_parity as gate


def _record(tmp_path):
    files = {}
    for label in (*gate.EVIDENCE, "tenseal", "sealapi", "sealapi_extension",
                  "tenseal_extension", "pllm_native", "packing", "projection"):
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


def test_import_origin_refused_before_extension_import(tmp_path, monkeypatch):
    record = _record(tmp_path)
    path = tmp_path / "review"
    _, paths = gate.reviewed_build(path, _write_record(path, record))
    monkeypatch.setattr(gate, "module_spec", lambda _: SimpleNamespace(origin=str(path)))
    monkeypatch.setattr(gate, "import_module", lambda _: pytest.fail("reached extension import"))
    with pytest.raises(ValueError, match="unreviewed import origin"):
        gate.load_reviewed_modules(record, paths)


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


@pytest.mark.he
@pytest.mark.skipif(os.getenv("PLLM_TEST_BUMBLEBEE_PACKED_PARITY") != "1", reason="opt-in linked SEAL parity")
def test_live_generated_packed_parity(tmp_path, record_property):
    from examples.benchmarks.qwen_bumblebee_trained_key import _controlled_report, _priced_policy

    path = Path(os.environ["PLLM_BUMBLEBEE_PACKED_BUILD_RECORD"])
    digest = os.environ["PLLM_BUMBLEBEE_PACKED_BUILD_SHA256"]
    quote = gate.resource_quote()
    policy = _priced_policy(quote["aggregate_peak_with_margin_estimate"], quote["host_reserve"])
    output = tmp_path / "generated-packed-parity.json"

    def run(resources):
        with TemporaryDirectory(prefix="packed-", dir=tmp_path) as scratch:
            return gate.run_reviewed(path, digest, Path(scratch), resources)

    _controlled_report(output, policy, run)
    report = json.loads(output.read_text())
    assert report["complete"] and set(report["modes"]) == {"symmetric_q", "public_qp_to_q"}
    assert all(data["lanes"] == gate.LANES for data in report["modes"].values())
    record_property("generated_packed_parity", json.dumps(report, allow_nan=False))
