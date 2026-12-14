from hashlib import blake2b
import json
import os
from select import poll, POLLIN
from struct import iter_unpack, pack, unpack_from
from subprocess import PIPE, Popen, run
from tempfile import TemporaryFile
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks import openfhe_rms_stage_diagnostic as diagnostic
from examples.benchmarks.openfhe_ckks_continuation import _schedule_quote
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule


@pytest.fixture(scope="module")
def generated():
    data, plan, _, _ = diagnostic.fixture()
    clear, gamma = diagnostic._clear_stages(data, plan)
    return data, plan, clear, gamma


@pytest.mark.parametrize("comparison", ["square-sum", "gamma-mask"])
@pytest.mark.parametrize("phase,replicate", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_generated_stage_pairs_are_independent_full_slot_observations(
    monkeypatch, generated, comparison, phase, replicate, tmp_path,
):
    data, plan, clear, _ = generated
    calls = []
    scope = SimpleNamespace(remaining=lambda deadline: deadline)
    scratch_checks = []
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    def scratch_space(fd):
        scratch_checks.append(fd)
        assert os.fstat(fd).st_ino == tmp_path.stat().st_ino
        return SimpleNamespace(f_bavail=1 << 20, f_frsize=4096)

    monkeypatch.setattr(diagnostic.os, "fstatvfs", scratch_space)

    def supervise(measure, quote, *, stage_report, deadline):
        assert deadline == 285
        assert quote["launch_available_bytes"] == 9_219_061_234
        assert quote["estimated_peak_bytes"] == 5_294_436_970
        assert quote["minimum_scratch_disk_bytes"] == 3 << 30
        assert quote["terminal_reply_pair_bytes"] == 76 << 20
        assert quote["phase_basis_bytes"]["reply_after_keys_retire"] == (416 + 320 + 76) << 20
        return json.loads(stage_report(measure(scope)))

    def run_roles(probe, payload, **kwargs):
        arm, selected_phase, record = kwargs["rms_stage_42"]
        calls.append((arm, selected_phase, record))
        expected = clear[phase, tuple(x[0] for x in diagnostic.STAGES.values()).index(record)]
        identity = arm == "identity"
        assert probe == "pinned"
        assert kwargs["packed_plan"] == plan and kwargs["resources"] is scope
        assert kwargs["continuation_evaluator_threads"] == 1 and kwargs["deadline"] == 255
        assert kwargs["rms_scratch_fd"] == scratch_checks[0]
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
    result = diagnostic.live("pinned", comparison, phase, replicate, deadline=285)
    stages = diagnostic.COMPARISONS[comparison]
    assert calls == [(arm, phase, diagnostic.STAGES[stage][0]) for stage in stages for arm in ("eval", "identity")]
    assert (result["phase"], result["replicate"]) == (phase, replicate)
    assert result["independent_encryptions"]
    assert scratch_checks == [scratch_checks[0]] * 2
    with pytest.raises(OSError):
        os.fstat(scratch_checks[0])
    for stage in stages:
        assert result["stages"][stage]["eval"]["checked_slots"] == diagnostic.SLOTS
        assert result["stages"][stage]["identity"]["max_abs"] == pytest.approx(2e-5)
    errors = result["downstream_vs_propagated_decoded_upstream"]
    if comparison == "square-sum":
        assert len(result["downstream_across_feature_spread_per_lane"]) == diagnostic.STRIDE
        assert result["downstream_across_feature_spread_per_lane"][0] == pytest.approx(1e-5)
        assert errors["max_abs"] == pytest.approx(1e-5)
        for arm, delta in [("eval", 1e-5), ("identity", 2e-5)]:
            contrast = result["stages"]["reduced"][arm]["opposite_feature_contrast"]
            assert contrast["checked_pairs"] == diagnostic.SLOTS // 2
            assert contrast["max_abs"] == pytest.approx(delta)
            assert contrast["rms"] == pytest.approx(delta / np.sqrt(contrast["checked_pairs"]))
    else:
        assert result["downstream_max_abs_where_gamma_mask_is_zero"] == pytest.approx(3e-5)
        assert errors["padding_max_abs"] == pytest.approx(3e-5)


@pytest.mark.parametrize("phase,replicate", [(0, 0), (0, 1), (1, 0), (1, 1)])
@pytest.mark.parametrize("comparison", ["reduction", "reduction-order"])
def test_generated_matched_reduction_comparison(monkeypatch, generated, phase, replicate, comparison, tmp_path):
    data, plan, reference, _ = generated
    square, reduced = reference[phase, :2]
    operand = diagnostic._reduction_operand(reduced, phase)
    broadcast = np.frombuffer(operand, dtype="<f8").reshape(diagnostic.WIDTH, diagnostic.STRIDE)
    expected_sum = square.reshape(broadcast.shape).sum(axis=0)
    np.testing.assert_allclose(broadcast * 128, np.broadcast_to(expected_sum, broadcast.shape), rtol=1e-14, atol=0)
    np.testing.assert_array_equal(broadcast.ravel() * 128, reduced)
    with pytest.raises(ValueError, match="pinned generated RMS reduction operand"):
        diagnostic._reduction_operand(reduced, 1 - phase)

    calls, checks = [], []
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    scope = SimpleNamespace(remaining=lambda deadline: deadline)

    def scratch(fd):
        checks.append(fd)
        return SimpleNamespace(f_bavail=1 << 20, f_frsize=4096)

    def supervise(measure, quote, *, stage_report, deadline):
        assert deadline == 285
        assert quote["estimated_peak_bytes"] == 5_294_436_970
        assert quote["launch_available_bytes"] == 9_219_061_234
        return json.loads(stage_report(measure(scope)))

    def run_roles(probe, payload, **kwargs):
        arm, selected_phase, record = kwargs["rms_stage_42"]
        assert (selected_phase, record) == (phase, 21)
        assert kwargs["packed_plan"] == plan and kwargs["resources"] is scope
        assert kwargs["rms_scratch_fd"] == checks[0] and kwargs["deadline"] == 255
        calls.append(arm)
        actual = reduced.copy()
        if arm == "identity":
            assert payload == data + reduced.astype("<f8").tobytes()
            actual[0] += 1e-5
        else:
            assert payload == data + operand
            if arm in ("rotate", "forward"):
                # Opposite features in a padding lane: cover both halves and padding.
                actual[diagnostic.ROWS] += 3e-5
                actual[diagnostic.SLOTS // 2 + diagnostic.ROWS] -= 2e-5
            else:
                actual += 2e-5
        return actual.astype("<f8").tobytes()

    monkeypatch.setattr(diagnostic.os, "fstatvfs", scratch)
    monkeypatch.setattr(diagnostic, "supervise_ckks_control", supervise)
    monkeypatch.setattr(diagnostic, "run_roles", run_roles)
    report = diagnostic.live("pinned", comparison, phase, replicate, deadline=285)
    ordered = comparison == "reduction-order"
    first, second = ("forward", "reverse") if ordered else ("rotate", "double")
    assert calls == [first, second, "identity"] and len(checks) == (2 if ordered else 1)
    assert report["gain"] == 128
    assert report["operand_blake2b256"] == blake2b(operand, digest_size=32).hexdigest()
    assert report["clear_reduction_geometry"]["opposite_feature_contrast"]["max_abs"] == 0
    stage = report["stages"]["reduced"]
    assert (stage["record"], stage["towers"], stage["level"], stage["degree"]) == (21, 19, 35, 1)
    for arm, error, contrast in [(first, 3e-5, 5e-5), (second, 2e-5, 0), ("identity", 1e-5, 1e-5)]:
        assert stage[arm]["checked_slots"] == diagnostic.SLOTS
        assert stage[arm]["max_abs"] == pytest.approx(error)
        assert stage[arm]["opposite_feature_contrast"]["max_abs"] == pytest.approx(contrast)
    assert stage[first]["across_feature_spread_per_lane"][diagnostic.ROWS] == pytest.approx(5e-5)
    if ordered:
        assert report["matched_schedule"] == {
            "rotation_keys": [32, 64, 256, 512, 2048], "relinearization_keys": 1,
            "key_switches": 9, "additions": 7,
        }
        assert report["executable_suffix_blake2b256"] == diagnostic.REDUCTION_ORDER_DIGESTS
        assert report["independent_encryptions"]
        regions = stage[first]["errors_by_lane_region"]
        assert regions["active"]["checked_slots"] == diagnostic.WIDTH * diagnostic.ROWS
        assert regions["active"]["max_abs"] == 0
        assert regions["padding"]["checked_slots"] + regions["active"]["checked_slots"] == diagnostic.SLOTS
        assert regions["padding"]["max_abs"] == pytest.approx(3e-5)
        assert stage["identity"]["errors_by_lane_region"]["active"]["max_abs"] == pytest.approx(1e-5)


def test_ordered_suffix_pins_exact_feature_support_and_matched_schedule(generated):
    _, full_plan, _, _ = generated
    blocks = ((32,), (64,), (64, 64), (256,), (512,), (512, 512), (2048,))
    width, stride, rows = diagnostic.WIDTH, diagnostic.STRIDE, diagnostic.ROWS
    operand = np.zeros((width, stride), dtype=np.int64)
    operand[:, :rows] = np.arange(1, width + 1)[:, None] * np.arange(1, rows + 1)[None, :]
    for arm, order in (("forward", blocks), ("reverse", blocks[::-1])):
        packed = PackedSchedule(diagnostic.SLOTS, 19, unary=True)
        result = 0
        support = {0}
        for chain in order:
            rotated = result
            for step in chain:
                assert step % stride == 0
                rotated = packed.rotate(rotated, step)
            result = packed.add(result, rotated)
            shifted = {(feature + sum(chain) // stride) % width for feature in support}
            assert support.isdisjoint(shifted)
            support |= shifted
        assert support == set(range(width))
        assert _schedule_quote(packed, result) == {
            "input_towers": [19], "output_towers": 19, "live_towers": 57,
            "plan_bytes": 98, "operations": 16, "logical_rotations": [32, 64, 256, 512, 2048],
        }
        encoded = packed.encode(result, output_towers=19)
        assert blake2b(encoded, digest_size=32).hexdigest() == diagnostic.REDUCTION_ORDER_DIGESTS[arm]
        values = [operand.ravel()]
        for op, left, rhs in iter_unpack("<HHH", encoded[2:]):
            values.append(np.roll(values[left], -rhs) if op == 5 else values[left] + values[rhs])
        expected = np.broadcast_to(operand.sum(axis=0), operand.shape)
        np.testing.assert_array_equal(values[-1].reshape(operand.shape), expected)
        if arm == "forward":
            # The forward pin describes records 6–21 of both admitted RMS
            # programs, with record 5 replaced by the unary input.
            offset = 0
            for _ in range(2):
                count, = unpack_from("<H", full_plan, offset)
                offset += 2
                for record in range(1, count + 1):
                    op, left, rhs = unpack_from("<HHH", full_plan, offset)
                    offset += 6 + {2: 8, 3: diagnostic.SLOTS * 8, 6: diagnostic.SLOTS * 8}.get(op, 0)
                    if 6 <= record <= 21:
                        assert unpack_from("<HHH", encoded, 2 + 6 * (record - 6)) == (
                            op, left - 5, rhs - 5 if op == 0 else rhs,
                        )


@pytest.mark.parametrize("phase,replicate", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_generated_gain_matches_real_fixture_and_post_tree_negative(
    monkeypatch, generated, phase, replicate, tmp_path,
):
    data, plan, stages, _ = generated
    reference = diagnostic._gain_reference(data, phase)
    np.testing.assert_allclose(reference, stages[phase, 1], rtol=1e-14, atol=0)
    residual = np.frombuffer(data, dtype="<f8").reshape(2, diagnostic.WIDTH, diagnostic.STRIDE)[phase]
    assert np.all(np.ptp(residual[:, :diagnostic.ROWS] ** 2, axis=0) > 0)
    assert not reference.reshape(residual.shape)[:, diagnostic.ROWS:].any()
    with pytest.raises(ValueError, match="bounded generated RMS gain operand"):
        diagnostic._gain_reference(data[diagnostic.SLOTS * 8:] + data[:diagnostic.SLOTS * 8], phase)

    calls, checks = [], []
    scope = SimpleNamespace(remaining=lambda deadline: deadline)
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    def scratch(fd):
        checks.append(fd)
        return SimpleNamespace(f_bavail=1 << 20, f_frsize=4096)

    def supervise(measure, quote, *, stage_report, deadline):
        assert deadline == 285
        assert quote["launch_available_bytes"] == 9_219_061_234
        for arm, prefix in quote["gain_arms"].items():
            count = 21 if arm == "gain-baseline" else 25
            assert prefix["operations"] == count and prefix["plan_bytes"] == 2 + count * 6
            assert (prefix["input_towers"], prefix["live_towers"], prefix["output_towers"]) == ([20], 57, 19)
            assert prefix["estimated_peak_bytes"] == 5_294_436_970
            assert prefix["minimum_scratch_disk_bytes"] == 3 << 30
            assert prefix["terminal_reply_pair_bytes"] == 76 << 20
        return json.loads(stage_report(measure(scope)))

    def run_roles(probe, payload, **kwargs):
        arm, seen_phase, record = kwargs["rms_stage_42"]
        assert (seen_phase, record) == (phase, 21)
        assert payload == data and kwargs["packed_plan"] == plan
        assert kwargs["resources"] is scope and kwargs["deadline"] == 255
        assert kwargs["rms_scratch_fd"] == checks[-1]
        calls.append(arm)
        gain = 1 if arm == "gain-baseline" else 16
        actual = reference * gain
        error = 2**-20 * (gain if arm == "gain-post" else 1)
        actual[0] += error
        actual[diagnostic.ROWS] -= error
        return actual.astype("<f8").tobytes()

    monkeypatch.setattr(diagnostic.os, "fstatvfs", scratch)
    monkeypatch.setattr(diagnostic, "supervise_ckks_control", supervise)
    monkeypatch.setattr(diagnostic, "run_roles", run_roles)
    report = diagnostic.live("pinned", "reduction-gain", phase, replicate, deadline=285)
    assert calls == ["gain-baseline", "gain-pre", "gain-post"] and len(checks) == 3
    assert report["replicate"] == replicate and report["independent_encryptions"]
    stage = report["stages"]["reduced"]
    assert (stage["record"], stage["towers"], stage["level"], stage["degree"]) == (21, 19, 35, 1)
    for arm, error in zip(calls, (2**-20, 2**-24, 2**-20), strict=True):
        assert stage[arm]["unscaled"]["errors_by_lane_region"]["padding"]["max_abs"] == error
        assert stage[arm]["unscaled"]["opposite_feature_contrast"]["max_abs"] == error
        assert stage[arm]["raw"]["max_abs"] == error * stage[arm]["normalizer"]


@pytest.mark.parametrize("phase", [0, 1])
def test_gain_prefixes_apply_same_exact_gain_to_nonconstant_lanes(monkeypatch, generated, phase):
    _, plan, _, _ = generated
    encodings = []
    original_encode = PackedSchedule.encode

    def encode(schedule, *args, **kwargs):
        encoded = original_encode(schedule, *args, **kwargs)
        encodings.append(encoded)
        return encoded

    monkeypatch.setattr(PackedSchedule, "encode", encode)
    quotes = diagnostic._gain_prefix_quotes(plan, phase)
    width, stride, rows = diagnostic.WIDTH, diagnostic.STRIDE, diagnostic.ROWS
    numerators = np.zeros((width, stride), dtype=np.int64)
    numerators[:, :rows] = np.arange(1, width + 1)[:, None] * np.arange(1, rows + 1)[None, :]
    # Interpret input as dyadic numerators; all prefixes have exactly one
    # square, so every terminal shares the same squared denominator.
    expected = np.tile(((16 * numerators) ** 2).sum(axis=0), width)
    for encoded, quote in zip(encodings, quotes.values(), strict=True):
        values = [numerators.ravel()]
        for op, left, rhs in iter_unpack("<HHH", encoded[2:]):
            if op == 0:
                values.append(values[left] + values[rhs])
            elif op == 1:
                values.append(values[left] * values[rhs])
            else:
                assert op == 5
                values.append(np.roll(values[left], -rhs))
        np.testing.assert_array_equal(values[-1], expected * quote["normalizer"])


@pytest.mark.parametrize("selection,kwargs,match", [
    (("eval", 0, 20), {}, "invalid generated RMS terminal"),
    (("eval", 2, 5), {}, "invalid generated RMS terminal"),
    (("rotate", 0, 5), {}, "invalid generated RMS terminal"),
    (("double", 1, 114), {}, "invalid generated RMS terminal"),
    (("forward", 0, 5), {}, "invalid generated RMS terminal"),
    (("reverse", 1, 114), {}, "invalid generated RMS terminal"),
    (("gain-pre", 0, 5), {}, "invalid generated RMS terminal"),
    (("gain-post", 1, 113), {}, "invalid generated RMS terminal"),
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
    ("--rms-stage-42=rotate:0:21", {"rms_stage_42": ("rotate", 0, 21)}),
    ("--rms-stage-42=double:1:21", {"rms_stage_42": ("double", 1, 21)}),
    ("--post-mlp-42-bound-v2", {"post_mlp_42": True}),
    ("--post-mlp-gain-42=pre", {"composed_gain_42": "pre"}),
    ("--post-mlp-gain-42=pre64", {"composed_gain_42": "pre64"}),
    ("--post-mlp-gain-42=mixed-pre64", {"composed_gain_42": "mixed-pre64"}),
])
def test_both_roles_receive_the_same_isolated_selector(monkeypatch, selection, options):
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    processes = []

    def launch(_factory, argv, **kwargs):
        if not processes:
            assert argv[:2] == ["probe", "refresh-evaluator-v1"]
            extra = (options["rms_scratch_fd"],) if "rms_scratch_fd" in options else ()
            assert argv[3:] == [*map(str, extra), "--packed-inputs", selection, "--evaluator-threads=1"]
            assert kwargs["pass_fds"] == (int(argv[2]), *extra)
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
    scratch_fd = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        if "rms_stage_42" in options or "composed_gain_42" in options:
            options["rms_scratch_fd"] = scratch_fd
        assert roles.run_roles(
            "probe", b"fixture", packed_plan=b"plan", resources=resources,
            continuation_evaluator_threads=1, **options,
        ) == b"terminal"
    finally:
        os.close(scratch_fd)


@pytest.mark.parametrize("failure", ["scratch", "deadline"])
def test_generated_command_stops_before_next_spool_and_withholds_report(monkeypatch, tmp_path, failure):
    calls, checks = [], []
    now = 0
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    pinned = scratch.stat()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setattr(diagnostic, "monotonic", lambda: now)

    def scratch_space(fd):
        checks.append(fd)
        current = os.fstat(fd)
        assert (current.st_dev, current.st_ino) == (pinned.st_dev, pinned.st_ino)
        if len(checks) == 2:
            assert scratch.stat().st_ino != pinned.st_ino
        blocks = 0 if len(checks) == 2 else 1 << 20
        return SimpleNamespace(f_bavail=blocks, f_frsize=4096)

    def remaining(deadline):
        if now >= deadline:
            raise TimeoutError("shared deadline")
        return deadline - now

    def supervise(measure, quote, *, stage_report, deadline):
        assert deadline == 285
        return stage_report(measure(SimpleNamespace(remaining=remaining)))

    def role_pair(*args, rms_stage_42, deadline, **kwargs):
        nonlocal now
        calls.append(rms_stage_42)
        assert deadline == 255
        if failure == "scratch" and len(calls) == 1:
            scratch.rename(tmp_path / "pinned")
            scratch.mkdir()
        now += 130 if failure == "deadline" else 1
        return bytes(diagnostic.SLOTS * 8)

    monkeypatch.setattr(diagnostic.os, "fstatvfs", scratch_space)
    monkeypatch.setattr(diagnostic, "supervise_ckks_control", supervise)
    monkeypatch.setattr(diagnostic, "run_roles", role_pair)
    monkeypatch.setattr(diagnostic, "_encode_report", lambda _: pytest.fail("report must stay private"))
    error = pytest.raises(TimeoutError, match="shared deadline") if failure == "deadline" else pytest.raises(
        ValueError, match="insufficient temporary disk space",
    )
    with error:
        diagnostic.live("pinned", "square-sum", 0, 0)
    assert calls == [("eval", 0, 5), ("identity", 0, 5)]
    assert checks == [checks[0]] * (1 if failure == "deadline" else 2)
    with pytest.raises(OSError):
        os.fstat(checks[0])


@pytest.fixture
def native_probe():
    probe = os.environ.get("PLLM_OPENFHE_RMS_STAGE_PROBE")
    if not probe:
        pytest.skip("requires separately reviewed generated RMS probe")
    return probe


@pytest.fixture
def scratch_fd(tmp_path):
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield fd
    finally:
        os.close(fd)


@pytest.mark.parametrize("target", [
    "plan", "truncated-plan", "fixture", "non-generated", "stage", "identity",
    "wrong-operand-phase", "altered-operand", "wrong-matched-stage", "gain-extra-input", "gain-wrong-phase-bytes",
])
def test_native_rejects_substituted_generated_inputs_before_role_io(native_probe, generated, scratch_fd, target):
    data, plan, clear, _ = generated
    probe = [native_probe]
    if target in ("plan", "truncated-plan"):
        with TemporaryFile() as plan_fd:
            plan_fd.write(plan[:64] if target == "truncated-plan" else plan[:-1] + bytes([plan[-1] ^ 1]))
            plan_fd.seek(0)
            result = run(
                probe + ["refresh-evaluator-v1", str(plan_fd.fileno()), str(scratch_fd), "--packed-inputs",
                         "--rms-stage-42=eval:0:5", "--evaluator-threads=1"],
                input=b"", pass_fds=(plan_fd.fileno(), scratch_fd), capture_output=True, timeout=10,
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
        elif target == "wrong-matched-stage":
            selector = "double:0:5"
            message = b"generated RMS matched arms require record 21"
        elif target == "gain-extra-input":
            selector = "gain-pre:0:21"
            data += data[:diagnostic.SLOTS * 8]
            message = b"trailing"
        elif target == "gain-wrong-phase-bytes":
            selector = "gain-post:1:21"
            data = data[diagnostic.SLOTS * 8:] + data[:diagnostic.SLOTS * 8]
            message = b"input does not match the generated RMS fixture"
        elif target in ("wrong-operand-phase", "altered-operand"):
            selector = "rotate:0:21" if target == "wrong-operand-phase" else "double:0:21"
            operand = diagnostic._reduction_operand(clear[1, 1], 1) if target == "wrong-operand-phase" else (
                diagnostic._reduction_operand(clear[0, 1], 0)
            )
            if target == "altered-operand":
                operand = bytes([operand[0] ^ 1]) + operand[1:]
            data += operand
            message = b"input does not match the pinned generated RMS reduction operand"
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


@pytest.mark.parametrize("substitution", [
    "stage", "phase", "arm", "fixture", "plan", "mode", "matched-arm", "operand",
    "order-arm", "order-digest", "swapped-order-digest",
    "gain-arm", "gain-operand", "gain-prefix", "gain-frame", "gain-normalizer",
])
def test_native_client_rejects_wrong_evaluator_binding(native_probe, generated, substitution):
    data, plan, clear, _ = generated
    # A substituted local peer supplies admission but must never receive
    # even an echo, let alone key material.
    hashes = b"".join(blake2b(x, digest_size=32).hexdigest().encode() for x in (data, plan))
    if substitution in ("matched-arm", "operand", "order-arm", "order-digest", "swapped-order-digest"):
        ordered = substitution.startswith("order-") or substitution == "swapped-order-digest"
        selector = "reverse:0:21" if ordered else "rotate:0:21"
        operand = diagnostic._reduction_operand(clear[0, 1], 0)
        data += operand
        digest = blake2b(operand, digest_size=32).hexdigest().encode()
        if substitution == "matched-arm":
            # Legacy evaluator is still waiting for an echo after its smaller frame.
            payload = bytes([125, 21, 0, 0]) + hashes + bytes(32)
        elif substitution == "operand":
            payload = bytes([125, 21, 0, 2]) + hashes + b"!" + digest[1:] + bytes(32)
        else:
            arm = 4 if substitution == "order-arm" else 5
            suffix_arm = "forward" if substitution == "swapped-order-digest" else "reverse"
            suffix = diagnostic.REDUCTION_ORDER_DIGESTS[suffix_arm].encode()
            if substitution == "order-digest":
                suffix = b"!" + suffix[1:]
            payload = bytes([125, 21, 0, arm]) + hashes + digest + suffix + bytes(32)
    elif substitution.startswith("gain-"):
        selector = "gain-pre:0:21"
        prefix = diagnostic.REDUCTION_GAIN_PREFIXES["gain-pre"][2].encode()
        payload = bytearray(bytes([125, 21, 0, 7]) + hashes + diagnostic.GAIN_RESIDUAL_DIGESTS[0].encode()
                            + prefix + pack("<IH", 0x524D0E15, 16) + bytes(32))
        index = {"gain-arm": 3, "gain-operand": 132, "gain-prefix": 196, "gain-frame": 260,
                 "gain-normalizer": 264}[substitution]
        payload[index] ^= 1
    else:
        selector = "eval:0:5"
        payload = bytearray(bytes([125, 5, 0, 0]) + hashes + bytes(32))
        index = {"mode": 0, "stage": 1, "phase": 2, "arm": 3, "fixture": 4, "plan": 68}[substitution]
        payload[index] ^= 1
    req_r, req_w = os.pipe()
    reply_r, reply_w = os.pipe()
    try:
        os.write(reply_w, payload)
        result = run(
            [native_probe, "refresh-client-v1", str(req_w), str(reply_r), "--packed-inputs",
             f"--rms-stage-42={selector}"],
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


def test_native_evaluator_rejects_wrong_client_before_key_ingress(native_probe, generated, scratch_fd):
    _, plan, _, _ = generated
    with TemporaryFile() as plan_fd:
        plan_fd.write(plan)
        plan_fd.seek(0)
        result = run(
            [native_probe, "refresh-evaluator-v1", str(plan_fd.fileno()), str(scratch_fd), "--packed-inputs",
             "--rms-stage-42=eval:0:5", "--evaluator-threads=1"],
            input=bytes(163), pass_fds=(plan_fd.fileno(), scratch_fd), capture_output=True, timeout=30,
        )
    assert result.returncode != 0 and len(result.stdout) == 164  # admission only
    assert b"generated RMS client binding mismatch" in result.stderr
    assert b"eval_key_spool" not in result.stderr


def _receive_handshake(fd, size, timeout):
    pending = poll()
    pending.register(fd, POLLIN)
    deadline = monotonic() + timeout
    result = bytearray()
    while len(result) < size:
        time_left = deadline - monotonic()
        assert time_left > 0 and pending.poll(max(1, int(time_left * 1000))), "RMS handshake timed out"
        chunk = os.read(fd, size - len(result))
        assert chunk, "RMS handshake ended early"
        result.extend(chunk)
    return bytes(result)


def _confirmation(admission, epoch):
    domain = b"pllm-openfhe-generated-rms-epoch-v1:"
    return bytes([124]) + blake2b(domain + admission + epoch, digest_size=32).hexdigest().encode()


@pytest.mark.parametrize("selector,record,arm,fault", [
    ("identity:0:5", 5, 1, None),
    ("double:0:21", 21, 3, None),
    ("rotate:0:21", 21, 2, "operand"),
    ("rotate:0:21", 21, 2, "challenge"),
    ("rotate:0:21", 21, 2, "missing-epoch"),
    ("rotate:0:21", 21, 2, "invalid-epoch"),
    ("forward:0:21", 21, 4, "suffix"),
    ("reverse:0:21", 21, 5, "suffix"),
    ("gain-baseline:0:21", 21, 6, None),
    ("gain-pre:0:21", 21, 7, "normalizer"),
    ("gain-post:0:21", 21, 8, "prefix"),
])
def test_native_evaluator_confirms_only_exact_admission_and_valid_epoch(
    native_probe, generated, scratch_fd, selector, record, arm, fault,
):
    _, plan, _, _ = generated
    with TemporaryFile() as plan_fd:
        plan_fd.write(plan)
        plan_fd.seek(0)
        with Popen(
            [native_probe, "refresh-evaluator-v1", str(plan_fd.fileno()), str(scratch_fd), "--packed-inputs",
             f"--rms-stage-42={selector}", "--evaluator-threads=1"],
            stdin=PIPE, stdout=PIPE, stderr=PIPE, pass_fds=(plan_fd.fileno(), scratch_fd),
        ) as evaluator:
            reply, request = evaluator.stdout.fileno(), evaluator.stdin.fileno()
            pending = poll()
            pending.register(reply, POLLIN)
            try:
                admission_size = {1: 164, 2: 228, 3: 228, 4: 292, 5: 292}.get(arm, 298)
                admission = bytearray(_receive_handshake(reply, admission_size, 30))
                assert admission[:4] == bytes((125, record, 0, arm))
                if arm >= 6:
                    _, normalizer, prefix = diagnostic.REDUCTION_GAIN_PREFIXES[selector.split(":")[0]]
                    assert admission[132:196] == diagnostic.GAIN_RESIDUAL_DIGESTS[0].encode()
                    assert admission[196:260] == prefix.encode()
                    assert admission[260:266] == pack("<IH", 0x524D0015 | (arm << 9), normalizer)
                elif arm != 1:
                    assert admission[132:196] == diagnostic.REDUCTION_OPERAND_DIGESTS[0].encode()
                if fault == "operand":
                    admission[132] ^= 1
                if fault == "challenge":
                    admission[-1] ^= 1
                if fault == "suffix":
                    order = selector.split(":")[0]
                    assert admission[196:260] == diagnostic.REDUCTION_ORDER_DIGESTS[order].encode()
                    admission[196] ^= 1
                if fault in ("normalizer", "prefix"):
                    admission[264 if fault == "normalizer" else 196] ^= 1
                changed_binding = fault in ("operand", "challenge", "suffix", "normalizer", "prefix")
                assert os.write(request, admission[1:18]) == 17
                assert not pending.poll(50), "evaluator confirmed a partial echo"
                assert os.write(request, admission[18:]) == len(admission) - 18
                if not changed_binding:
                    assert not pending.poll(50), "evaluator confirmed before receiving an epoch"
                    if fault != "missing-epoch":
                        epoch = (b"x" if fault == "invalid-epoch" else b"1") * 32
                        assert os.write(request, epoch) == 32
                if fault is None:
                    assert _receive_handshake(reply, 65, 2) == _confirmation(admission[1:], epoch)
                # No ciphertext follows, even on successful admission.
                output, errors = evaluator.communicate(timeout=2)
                assert evaluator.returncode != 0 and not output
                if changed_binding:
                    assert b"generated RMS client binding mismatch" in errors
                elif fault is not None:
                    assert b"invalid generated RMS key epoch" in errors
                assert b"eval_key_spool" not in errors
            finally:
                if evaluator.poll() is None:
                    evaluator.kill()
                evaluator.wait(timeout=2)


@pytest.mark.parametrize("fault", ["missing", "marker", "challenge", "epoch", "suffix", "gain-normalizer"])
def test_native_client_sends_no_key_bytes_without_matching_confirmation(native_probe, generated, fault):
    data, plan, clear, _ = generated
    hashes = b"".join(blake2b(x, digest_size=32).hexdigest().encode() for x in (data, plan))
    if fault == "gain-normalizer":
        arm = "gain-post"
        _, normalizer, prefix = diagnostic.REDUCTION_GAIN_PREFIXES[arm]
        admission = (bytes([21, 0, 8]) + hashes + diagnostic.GAIN_RESIDUAL_DIGESTS[0].encode()
                     + prefix.encode() + pack("<IH", 0x524D1015, normalizer) + bytes(range(32)))
    else:
        operand = diagnostic._reduction_operand(clear[0, 1], 0)
        data += operand
        hashes += blake2b(operand, digest_size=32).hexdigest().encode()
        arm = "reverse" if fault == "suffix" else "rotate"
        suffix = diagnostic.REDUCTION_ORDER_DIGESTS[arm].encode() if fault == "suffix" else b""
        admission = bytes([21, 0, 5 if fault == "suffix" else 2]) + hashes + suffix + bytes(range(32))
    req_r, req_w = os.pipe()
    reply_r, reply_w = os.pipe()
    try:
        with TemporaryFile() as inputs:
            inputs.write(data)
            inputs.seek(0)
            with Popen(
                [native_probe, "refresh-client-v1", str(req_w), str(reply_r), "--packed-inputs",
                 f"--rms-stage-42={arm}:0:21"],
                stdin=inputs, stdout=PIPE, stderr=PIPE, pass_fds=(req_w, reply_r),
            ) as client:
                try:
                    os.write(reply_w, bytes([125]) + admission)
                    echo = _receive_handshake(req_r, len(admission) + 32, 30)
                    assert echo[:-32] == admission
                    epoch = echo[-32:]
                    assert all(byte in b"0123456789abcdef" for byte in epoch)
                    pending = poll()
                    pending.register(req_r, POLLIN)
                    assert not pending.poll(50), "client sent key bytes before confirmation"
                    if fault == "marker":
                        os.write(reply_w, b"x")
                    elif fault == "challenge":
                        os.write(reply_w, _confirmation(admission[:-1] + b"x", epoch))
                    elif fault == "epoch":
                        os.write(reply_w, _confirmation(admission, (b"0" if epoch[:1] != b"0" else b"1") + epoch[1:]))
                    elif fault == "suffix":
                        wrong = diagnostic.REDUCTION_ORDER_DIGESTS["forward"].encode()
                        os.write(reply_w, _confirmation(admission[:-96] + wrong + admission[-32:], epoch))
                    elif fault == "gain-normalizer":
                        wrong = admission[:-34] + pack("<H", 1) + admission[-32:]
                        os.write(reply_w, _confirmation(wrong, epoch))
                    if fault == "missing":
                        os.close(reply_w)
                        reply_w = None
                    output, errors = client.communicate(timeout=2)
                    assert client.returncode != 0 and not output
                    assert b"generated RMS evaluator did not confirm the key epoch binding" in errors
                    os.set_blocking(req_r, False)
                    with pytest.raises(BlockingIOError):
                        os.read(req_r, 1)
                finally:
                    if client.poll() is None:
                        client.kill()
                    client.wait(timeout=2)
    finally:
        for fd in (req_r, req_w, reply_r, reply_w):
            if fd is not None:
                os.close(fd)


def test_native_evaluator_leaves_payload_unread_on_first_key_epoch_mismatch(native_probe, generated):
    _, plan, _, _ = generated
    # Real scratch-device availability still applies, even to this header-only test.
    with TemporaryFile() as plan_fd:
        plan_fd.write(plan)
        plan_fd.seek(0)
        scratch = os.open(os.environ.get("TMPDIR", "/tmp"), os.O_RDONLY | os.O_DIRECTORY)
        req_r, req_w = os.pipe()
        try:
            with Popen(
                [native_probe, "refresh-evaluator-v1", str(plan_fd.fileno()), str(scratch), "--packed-inputs",
                 "--rms-stage-42=rotate:0:21", "--evaluator-threads=1"],
                stdin=req_r, stdout=PIPE, stderr=PIPE, pass_fds=(plan_fd.fileno(), scratch),
            ) as evaluator:
                try:
                    reply = evaluator.stdout.fileno()
                    admission = _receive_handshake(reply, 228, 30)[1:]
                    epoch = b"1" * 32
                    os.write(req_w, admission + epoch)
                    assert _receive_handshake(reply, 65, 2) == _confirmation(admission, epoch)
                    # First key is rotation 32: CKKS generator 5 modulo 2 * ring dimension.
                    # The spool serializes even uint32_t identities as 8-byte LE words.
                    identity = pow(5, 32, 2 * 131072).to_bytes(8, "little")
                    payload = b"unread key payload sentinel"
                    os.write(req_w, identity + b"2" * 32 + payload)
                    # Keep the writer open; a receiver trying to read a key would block.
                    output, errors = evaluator.communicate(timeout=2)
                    assert evaluator.returncode != 0 and not output
                    assert b"evaluation key epoch changed" in errors
                    assert b"eval_key_spool" not in errors
                    os.set_blocking(req_r, False)
                    assert os.read(req_r, len(payload)) == payload
                finally:
                    if evaluator.poll() is None:
                        evaluator.kill()
                    evaluator.wait(timeout=2)
        finally:
            for fd in (scratch, req_r, req_w):
                os.close(fd)
