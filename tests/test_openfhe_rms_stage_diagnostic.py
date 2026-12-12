from hashlib import blake2b
import json
import os
from subprocess import run
from tempfile import TemporaryFile
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_rms_stage_diagnostic as diagnostic


@pytest.fixture(scope="module")
def generated():
    data, plan, _, _ = diagnostic.fixture()
    clear, gamma = diagnostic._clear_stages(data, plan)
    return data, plan, clear, gamma


@pytest.mark.parametrize("comparison", diagnostic.COMPARISONS)
@pytest.mark.parametrize("phase,replicate", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_generated_stage_pairs_are_independent_full_slot_observations(
    monkeypatch, generated, comparison, phase, replicate,
):
    data, plan, clear, _ = generated
    calls = []
    scope = object()
    monkeypatch.setattr(diagnostic.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 << 30))

    def supervise(measure, quote, *, stage_report):
        assert quote["launch_available_bytes"] == 9_219_061_234
        assert quote["minimum_scratch_disk_bytes"] == 3 << 30
        return json.loads(stage_report(measure(scope)))

    def run_roles(probe, payload, **kwargs):
        arm, selected_phase, record = kwargs["rms_stage_42"]
        calls.append((arm, selected_phase, record))
        expected = clear[phase, tuple(x[0] for x in diagnostic.STAGES.values()).index(record)]
        identity = arm == "identity"
        assert probe == "pinned"
        assert kwargs["packed_plan"] == plan and kwargs["resources"] is scope
        assert kwargs["continuation_evaluator_threads"] == 1 and kwargs["timeout"] == diagnostic.TIMEOUT
        assert payload == (data + expected.astype("<f8").tobytes() if identity else data)
        actual = expected.copy()
        # Different errors for each fresh encryption. Downstream comparison
        # must propagate the upstream observation, not subtract the identity error.
        actual[0] += 2e-5 if identity else 1e-5
        if record == 114 and not identity:
            actual[diagnostic.ROWS] += 3e-5
        return actual.astype("<f8").tobytes()

    monkeypatch.setattr(diagnostic, "supervise_ckks_control", supervise)
    monkeypatch.setattr(diagnostic, "run_roles", run_roles)
    result = diagnostic.live("pinned", comparison, phase, replicate)
    stages = diagnostic.COMPARISONS[comparison]
    assert calls == [(arm, phase, diagnostic.STAGES[stage][0]) for stage in stages for arm in ("eval", "identity")]
    assert (result["phase"], result["replicate"]) == (phase, replicate)
    assert result["independent_encryptions"]
    for stage in stages:
        assert result["stages"][stage]["eval"]["checked_slots"] == diagnostic.SLOTS
        assert result["stages"][stage]["identity"]["max_abs"] == pytest.approx(2e-5)
    errors = result["downstream_vs_propagated_decoded_upstream"]
    if comparison == "square-sum":
        assert len(result["downstream_across_feature_spread_per_lane"]) == diagnostic.STRIDE
        assert result["downstream_across_feature_spread_per_lane"][0] == pytest.approx(1e-5)
        assert errors["max_abs"] == pytest.approx(1e-5)
    else:
        assert result["downstream_max_abs_where_gamma_mask_is_zero"] == pytest.approx(3e-5)
        assert errors["padding_max_abs"] == pytest.approx(3e-5)


@pytest.mark.parametrize("selection,kwargs,match", [
    (("eval", 0, 20), {}, "invalid generated RMS terminal"),
    (("eval", 2, 5), {}, "invalid generated RMS terminal"),
    (("eval", 0, 5), {"post_mlp_42": True}, "isolated Darwin"),
    (("eval", 0, 5), {"identity_floor_42": True}, "isolated Darwin"),
    (("eval", 0, 5), {"unary": True}, "isolated Darwin"),
])
def test_generated_selector_cannot_be_combined_with_existing_modes(monkeypatch, selection, kwargs, match):
    monkeypatch.setattr(roles.sys, "platform", "darwin")
    with pytest.raises(ValueError, match=match):
        roles.run_roles(
            "unused", b"", packed_plan=b"", resources=object(),
            rms_stage_42=selection, continuation_evaluator_threads=1, **kwargs,
        )


@pytest.mark.parametrize("selection,options", [
    ("--rms-stage-42=eval:1:21", {"rms_stage_42": ("eval", 1, 21)}),
    ("--rms-stage-42=identity:0:113", {"rms_stage_42": ("identity", 0, 113)}),
    ("--post-mlp-42", {"post_mlp_42": True}),
])
def test_both_roles_receive_the_same_isolated_selector(monkeypatch, selection, options):
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    processes = []

    def launch(_factory, argv, **kwargs):
        if not processes:
            assert argv[:2] == ["probe", "refresh-evaluator-v1"]
            assert argv[3:] == ["--packed-inputs", selection, "--evaluator-threads=1"]
            assert kwargs["pass_fds"] == (int(argv[2]),)
            assert os.pread(int(argv[2]), 4, 0) == b"plan"
        else:
            assert argv[:2] == ["probe", "refresh-client-v1"]
            assert argv[4:] == ["--packed-inputs", selection]
            assert kwargs["pass_fds"] == tuple(map(int, argv[2:4]))
        process = SimpleNamespace(returncode=0)
        processes.append(process)
        return process

    def communicate(process, payload=None, *, timeout):
        assert len(processes) == 2 and timeout == 1
        if process is processes[1]:
            assert payload == b"fixture"
            return b"terminal", None
        assert process is processes[0] and payload is None
        return None, None

    resources = SimpleNamespace(
        operation_deadline=lambda timeout: timeout, remaining=lambda _: 1,
        launch=launch, communicate=communicate,
    )
    assert roles.run_roles(
        "probe", b"fixture", packed_plan=b"plan", resources=resources,
        continuation_evaluator_threads=1, **options,
    ) == b"terminal"


@pytest.fixture
def native_probe():
    probe = os.environ.get("PLLM_OPENFHE_RMS_STAGE_PROBE")
    if not probe:
        pytest.skip("requires separately reviewed generated RMS probe")
    return probe


@pytest.mark.parametrize("target", ["plan", "truncated-plan", "fixture", "non-generated", "stage", "identity"])
def test_native_rejects_substituted_generated_inputs_before_role_io(native_probe, generated, target):
    data, plan, clear, _ = generated
    probe = [native_probe]
    if target in ("plan", "truncated-plan"):
        with TemporaryFile() as plan_fd:
            plan_fd.write(plan[:64] if target == "truncated-plan" else plan[:-1] + bytes([plan[-1] ^ 1]))
            plan_fd.seek(0)
            result = run(
                probe + ["refresh-evaluator-v1", str(plan_fd.fileno()), "--packed-inputs",
                         "--rms-stage-42=eval:0:5", "--evaluator-threads=1"],
                input=b"", pass_fds=(plan_fd.fileno(),), capture_output=True, timeout=10,
            )
        message = b"plan does not match the generated RMS plan"
    else:
        selector = "eval:0:5"
        message = b"input does not match the generated RMS fixture"
        if target == "fixture":
            data = data[:1] + bytes([data[1] ^ 1]) + data[2:]
        elif target == "non-generated":
            data = bytes(len(data))
        elif target == "stage":
            selector = "eval:0:6"
            message = b"invalid generated RMS terminal record"
        else:
            selector = "identity:0:5"
            data += clear[1, 0].astype("<f8").tobytes()  # correct stage, wrong phase
            message = b"input does not match the selected generated RMS identity"
        result = run(
            probe + ["refresh-client-v1", "2147483646", "2147483647", "--packed-inputs",
                     f"--rms-stage-42={selector}"],
            input=data, capture_output=True, timeout=10,
        )
    assert result.returncode != 0 and not result.stdout
    assert message in result.stderr


@pytest.mark.parametrize("substitution", ["stage", "phase", "arm", "fixture", "plan", "mode"])
def test_native_client_rejects_wrong_evaluator_binding(native_probe, generated, substitution):
    data, plan, _, _ = generated
    # A substituted local peer supplies admission but must never receive
    # even an echo, let alone key material.
    hashes = b"".join(blake2b(x, digest_size=32).hexdigest().encode() for x in (data, plan))
    payload = bytearray(bytes([125, 5, 0, 0]) + hashes + bytes(32))
    index = {"mode": 0, "stage": 1, "phase": 2, "arm": 3, "fixture": 4, "plan": 68}[substitution]
    payload[index] ^= 1
    req_r, req_w = os.pipe()
    reply_r, reply_w = os.pipe()
    try:
        os.write(reply_w, payload)
        result = run(
            [native_probe, "refresh-client-v1", str(req_w), str(reply_r), "--packed-inputs",
             "--rms-stage-42=eval:0:5"],
            input=data, pass_fds=(req_w, reply_r), capture_output=True, timeout=10,
        )
        os.set_blocking(req_r, False)
        with pytest.raises(BlockingIOError):
            os.read(req_r, 1)
    finally:
        for fd in (req_r, req_w, reply_r, reply_w):
            os.close(fd)
    assert result.returncode != 0 and not result.stdout
    assert b"generated RMS evaluator binding mismatch" in result.stderr


def test_native_evaluator_rejects_wrong_client_before_key_ingress(native_probe, generated):
    _, plan, _, _ = generated
    with TemporaryFile() as plan_fd:
        plan_fd.write(plan)
        plan_fd.seek(0)
        result = run(
            [native_probe, "refresh-evaluator-v1", str(plan_fd.fileno()), "--packed-inputs",
             "--rms-stage-42=eval:0:5", "--evaluator-threads=1"],
            input=bytes(163), pass_fds=(plan_fd.fileno(),), capture_output=True, timeout=30,
        )
    assert result.returncode != 0 and len(result.stdout) == 164  # admission only
    assert b"generated RMS client binding mismatch" in result.stderr
    assert b"eval_key_spool" not in result.stderr
