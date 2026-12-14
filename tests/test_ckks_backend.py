import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import psutil
import pytest

from pllm.runtime.ckks_backend import Capability, Profile


def test_admission_requires_both_properties_and_capabilities():
    profile = Profile("test-ckks-v1", 4096, 40, 128, frozenset({Capability.RESIDUAL_ADD}))
    request = dict(slots=4096, scale_bits=40, classical_security_bits=128,
                   capabilities={Capability.RESIDUAL_ADD})
    profile.admit(**request)

    for capability in (Capability.REAL_REFRESH, Capability.CKKS_TO_FHEW, Capability.FHEW_TO_CKKS):
        with pytest.raises(ValueError, match=f"lacks: {capability.value}"):
            profile.admit(**(request | {"capabilities": {Capability.RESIDUAL_ADD, capability}}))
    for change in ({"slots": 8192}, {"scale_bits": 39}, {"classical_security_bits": 192}):
        with pytest.raises(ValueError, match="numeric requirements"):
            profile.admit(**(request | change))


def test_every_comparison_profile_is_admitted_before_setup(monkeypatch):
    from examples.benchmarks import qwen_ckks_backend_residual as experiment

    def unexpected_call(*args, **kwargs):
        pytest.fail("profile refusal must precede fixture and backend setup")

    refresh_capable_profile = Profile(
        "test-refresh-v1", experiment.SLOTS, experiment.SCALE_BITS, experiment.SECURITY_BITS,
        frozenset({Capability.RESIDUAL_ADD, Capability.REAL_REFRESH}),
    )
    arms = [(refresh_capable_profile, unexpected_call), (experiment.SEAL, unexpected_call)]
    with pytest.raises(ValueError, match="seal.*lacks: real-refresh"):
        experiment.benchmark(arms, require_refresh=True)


def test_projected_refresh_requires_projection_capability():
    from examples.benchmarks import qwen_ckks_backend_residual as experiment

    def unexpected_call(*args, **kwargs):
        pytest.fail("a residual-only profile must refuse projected refresh before backend setup")

    profile = experiment.OPENFHE_REFRESH
    with pytest.raises(ValueError, match="lacks: packed-public-projection"):
        experiment.benchmark([(profile, unexpected_call)], projected=True, scale_bits=profile.scale_bits)


def test_attention_refresh_requires_attention_capability():
    from examples.benchmarks import qwen_ckks_backend_residual as experiment

    def unexpected_call(*args, **kwargs):
        pytest.fail("a projection-only profile must refuse attention before backend setup")

    profile = experiment.OPENFHE_PROJECTED_REFRESH
    with pytest.raises(ValueError, match="lacks: packed-attention"):
        experiment.benchmark(
            [(profile, unexpected_call)], require_refresh=True, attention=True, scale_bits=profile.scale_bits,
        )


def test_resident_refresh_requires_backend_owned_state(monkeypatch):
    from examples.benchmarks import qwen_ckks_backend_residual as experiment

    def unexpected_call(*args, **kwargs):
        pytest.fail("resident KV refusal must precede fixture and backend setup")

    monkeypatch.setattr(experiment, "generated_layer", unexpected_call)
    profile = experiment.OPENFHE_ATTENTION_REFRESH
    with pytest.raises(ValueError, match="lacks: resident-encrypted-kv"):
        experiment.benchmark([(profile, unexpected_call)], resident=True, scale_bits=profile.scale_bits)


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
@pytest.mark.parametrize(
    ("step", "error", "flags"),
    [
        ((0, 0, 3), b"invalid packed right operand", ()),  # The add refers to its own output.
        ((5, 0, 5), b"packed rotation needs another key", ()),
        ((0, 0, 1), b"packed output did not reach the refresh entry", ()),
        ((0, 0, 1), b"packed output did not reach the refresh entry", ("--resident-kv",)),
        ((0, 0, 1), b"invalid packed right operand", ("--unary-packed",)),
        ((0, 0, 1), b"invalid packed right operand", ("--unary-dense",)),
    ],
)
def test_packed_plan_rejects_unadmitted_arithmetic_before_ack(step, error, flags):
    from struct import pack
    from tempfile import TemporaryFile

    from examples.benchmarks.openfhe_refresh_roles import _limited_command

    probe = Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve()
    with TemporaryFile() as plan:
        plan.write(pack("<4H", 1, *step))
        plan.seek(0)
        command = [str(probe), "refresh-evaluator-v1", str(plan.fileno()), "--packed-inputs", *flags]
        if sys.platform == "linux":
            command = _limited_command(command, 7)
        result = subprocess.run(command, input=b"", capture_output=True, pass_fds=(plan.fileno(),), timeout=10)
    assert result.returncode != 0
    assert result.stdout == b""
    assert error in result.stderr


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
def test_unary_rms_norm_at_energy_endpoints():
    import numpy as np

    from examples.benchmarks.openfhe_refresh_roles import run_roles
    from examples.benchmarks.qwen_ckks_rms_norm import HIDDEN, INPUT_GAIN, normalization_fixture

    epsilon = 1e-6
    energy = np.array([0.500001, 1.999999, 1.25, 0.75, 1.75, 0.6])
    features = np.arange(HIDDEN)
    signs = np.where(features % 2, 1, -1)
    rows = np.sqrt(energy / INPUT_GAIN**2 - epsilon)[:, None] * signs
    gamma = np.linspace(-1, 1, HIDDEN)
    fixture, plan, expected = normalization_fixture(rows, gamma, epsilon)
    output = run_roles(Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve(), fixture, packed_plan=plan,
                       unary=True, two_decodes=True)
    actual = np.frombuffer(output, dtype="<f8").reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)

    rows[-1] *= 2
    with pytest.raises(ValueError, match="exceeds the public CKKS RMSNorm energy profile"):
        normalization_fixture(rows, gamma, epsilon)


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
def test_two_decodes_checks_last_plan_before_ack():
    from struct import pack
    from tempfile import TemporaryFile

    from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
    from examples.benchmarks.openfhe_refresh_roles import _limited_command
    from examples.benchmarks.qwen_ckks_backend_residual import SLOTS, TWO_DECODE_SHAPES
    from pllm.runtime.ckks_diagonal_chain import OUTPUT_DEPTH, evaluate

    probe = Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve()
    with TemporaryFile() as plan:
        for ordinal in range(2):
            schedule = PackedSchedule(SLOTS, OUTPUT_DEPTH + 2)
            result = evaluate(schedule, 0, 1, 2, ordinal=ordinal, projected=True, shapes=TWO_DECODE_SHAPES)
            plan.write(schedule.encode(result))
        plan.write(pack("<4H", 1, 0, 0, 3))  # Last plan refers to its own output.
        plan.seek(0)
        command = [str(probe), "refresh-evaluator-v1", str(plan.fileno()),
                   "--packed-inputs", "--resident-kv", "--two-decodes"]
        if sys.platform == "linux":
            command = _limited_command(command, 7)
        result = subprocess.run(command, input=b"", capture_output=True, pass_fds=(plan.fileno(),), timeout=10)
    assert result.returncode != 0
    assert result.stdout == b""
    assert b"invalid packed right operand" in result.stderr


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
@pytest.mark.parametrize("evaluator_centered,composed_attention", [(False, False), (True, False), (True, True)])
def test_dense_attention_block_rejects_short_final_diagonal_before_ack(evaluator_centered, composed_attention):
    from tempfile import TemporaryFile

    import numpy as np

    from examples.benchmarks.openfhe_refresh_roles import _limited_command
    from examples.benchmarks.qwen_ckks_attention_block import FEATURES, block_fixture

    probe = Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve()
    qkv = [np.zeros((6, heads, FEATURES)) for heads in (2, 1, 1)]
    _, encoded, _ = block_fixture(
        qkv, np.zeros((6, 2 * FEATURES)), np.eye(2 * FEATURES), evaluator_centered=evaluator_centered,
        composed_attention=composed_attention,
    )
    with TemporaryFile() as plan:
        plan.write(encoded[:-1])
        plan.seek(0)
        command = [str(probe), "refresh-evaluator-v1", str(plan.fileno()),
                   "--packed-inputs", "--resident-kv", "--two-decodes", "--attention-block=2:1"]
        if evaluator_centered:
            command.append("--evaluator-centered")
        if composed_attention:
            command.append("--composed-attention")
        if sys.platform == "linux":
            command = _limited_command(command, 7)
        result = subprocess.run(command, input=b"", capture_output=True, pass_fds=(plan.fileno(),), timeout=10)
    assert result.returncode != 0
    assert result.stdout == b""
    assert b"short dense projection" in result.stderr


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
def test_evaluator_centered_plan_rejects_excess_live_rns_towers_before_ack():
    from tempfile import TemporaryFile

    from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
    from examples.benchmarks.openfhe_refresh_roles import BLOCK_SCORE_TOWERS, BLOCK_VALUE_TOWERS, _limited_command

    schedule = PackedSchedule(4096, BLOCK_SCORE_TOWERS, value_towers=BLOCK_VALUE_TOWERS)
    branches = [schedule.negate(0) for _ in range(9)]
    total = 1
    for branch in branches:
        total = schedule.add(total, branch)
    total = schedule.multiply(total, 2)
    total = schedule.multiply(total, total)
    total = schedule.multiply(total, total)
    encoded = schedule.encode(total, output_towers=3)

    probe = Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve()
    with TemporaryFile() as plan:
        plan.write(encoded)
        plan.seek(0)
        command = [
            str(probe), "refresh-evaluator-v1", str(plan.fileno()), "--packed-inputs",
            "--resident-kv", "--two-decodes", "--attention-block=2:1", "--evaluator-centered",
        ]
        if sys.platform == "linux":
            command = _limited_command(command, 7)
        result = subprocess.run(command, input=b"", capture_output=True, pass_fds=(plan.fileno(),), timeout=10)
    assert result.returncode != 0
    assert result.stdout == b""
    assert b"packed plan live RNS tower limit exceeded" in result.stderr


def test_evaluator_centered_block_plan_uses_only_public_shapes_and_weights():
    import numpy as np

    from examples.benchmarks.qwen_ckks_attention_block import FEATURES, SLOTS, block_fixture

    qkv = [np.zeros((6, heads, FEATURES)) for heads in (2, 1, 1)]
    inputs, weights = np.zeros((6, 2 * FEATURES)), np.eye(2 * FEATURES)
    old_request, _, _ = block_fixture(qkv, inputs, weights)
    request, plan, expected = block_fixture(qkv, inputs, weights, evaluator_centered=True)
    residual, composed_plan, composed = block_fixture(
        qkv, inputs, weights, evaluator_centered=True, composed_attention=True,
    )
    # Per phase: two query ciphertexts, one K/V pair, one residual.
    assert len(request) == 3 * 5 * SLOTS * 8
    assert len(residual) == 3 * SLOTS * 8
    assert composed_plan == plan
    np.testing.assert_array_equal(composed, expected)
    # The private-offset profile has two extra operands per phase and a prefill anchor.
    assert len(old_request) - len(request) == (3 * 2 + 1) * SLOTS * 8
    rng = np.random.default_rng(42)
    for operand in qkv:
        operand[:] = rng.normal(0, 0.5, size=operand.shape)
    changed_request, same_plan, changed = block_fixture(qkv, inputs, weights, evaluator_centered=True)
    same_residual, _, changed_composed = block_fixture(
        qkv, inputs, weights, evaluator_centered=True, composed_attention=True,
    )
    assert changed_request != request
    assert same_residual == residual
    np.testing.assert_array_equal(changed_composed, changed)
    assert same_plan == plan
    assert not np.array_equal(changed, expected)
    qkv[0][:] *= 1000
    with pytest.raises(ValueError, match="mean-centered polynomial profile"):
        block_fixture(qkv, inputs, weights, evaluator_centered=True)


@pytest.mark.parametrize("refined", [False, True])
def test_mean_centered_softmax_range_and_reciprocal_bounds(refined):
    import numpy as np
    from numpy.polynomial import Polynomial

    from pllm.runtime.ckks_diagonal_chain import (
        MEAN_CENTERED_SCORE_RANGE, _QUARTER_EXP, _QUARTER_FACTORS, _QUARTER_LEADING, _quarter_product,
    )
    from pllm.runtime.ckks_softmax import bounded_reciprocal

    low, high = MEAN_CENTERED_SCORE_RANGE
    poly = Polynomial(_QUARTER_EXP)
    if refined:
        poly = Polynomial([_QUARTER_LEADING])
        for shift, offset in _QUARTER_FACTORS:
            poly *= Polynomial([shift, 1])**2 + offset
    # Extrema of the relative error solve P' - 4P = 0.
    roots = (poly.deriv() - 4 * poly).roots()
    points = roots.real[(np.abs(roots.imag) < 1e-12) & (roots.real >= low / 16) & (roots.real <= high / 16)]
    points = np.r_[low / 16, points, high / 16]
    clear = SimpleNamespace(add_plain=np.add, multiply=np.multiply, negate=np.negative)
    values = poly(points)
    if refined:
        assert len(points) == 16
        factored = _QUARTER_LEADING * _quarter_product(clear, points, _QUARTER_FACTORS)
        np.testing.assert_allclose(factored, values, rtol=1e-13)
        values = factored
    assert np.max(np.abs(values * np.exp(-4 * points) - 1)) <= (2.7e-9 if refined else 2.5e-5)

    low, high = 0.999975, 10.613 * 1.000025
    for steps in (2, 3, 5 if refined else 4):
        u = 2 * np.linspace(low, high, 1024) / (high + low)
        inverse, factor, error = bounded_reciprocal(clear, u, steps, low, high, fuse_last=refined)
        assert np.max(np.abs(u * inverse / factor - 1)) <= error + 1e-13
        low, high = (1 - error)**2 / 6, (1 + error)**2
    assert error < (4.5e-12 if refined else 3e-6)


def test_mean_centered_softmax_keeps_inactive_scores_out_of_polynomial_powers(monkeypatch):
    import numpy as np

    from pllm.runtime import ckks_diagonal_chain as chain

    rows, slots = 4, 4096
    clear = SimpleNamespace(
        encoder=SimpleNamespace(slot_count=lambda: slots),
        add=np.add, add_plain=np.add, multiply=np.multiply, multiply_plain=np.multiply,
        negate=np.negative, rotate=lambda x, step: np.roll(x, -step),
    )
    shape = (rows, chain.FEATURES)
    operands = chain.pack_attention_operands(
        np.full(shape, 4.0), np.full(shape, 6.0), np.full(shape, 0.25),
        1 / 8, ordinal=0, slots=slots, resident=True,
    )
    polynomial = chain.polynomial

    def check_centered(arithmetic, scores, coefficients):
        # Every active row has constant, large raw scores. Both its centered
        # active scores and its inactive scores must be zero at polynomial entry.
        np.testing.assert_array_equal(scores, np.zeros(slots))
        return polynomial(arithmetic, scores, coefficients)

    monkeypatch.setattr(chain, "polynomial", check_centered)
    actual = chain.mean_centered_attention_context(
        clear, *operands, ordinal=0, shapes=chain.SHAPES,
    )
    diagonal_zero = actual.reshape(-1, chain.POSITIONS, chain.ROWS)[:, 0, :]
    np.testing.assert_allclose(diagonal_zero, 0.25, atol=5e-6, rtol=0)


@pytest.mark.parametrize("lane_count", [None, 4])
def test_dense_projection_bsgs_wraps_across_distinct_output_halves(lane_count):
    import numpy as np

    from pllm.runtime.ckks_diagonal_chain import FEATURES, dense_projection_diagonals

    rng = np.random.default_rng(42)
    lanes = () if lane_count is None else (lane_count,)
    activation = rng.normal(size=(*lanes, 2, FEATURES))
    weights = rng.normal(size=(*lanes, 4 * FEATURES, 2 * FEATURES))
    coefficients = dense_projection_diagonals(weights)
    tiles = []
    for tile in range(2):
        output = np.zeros((*lanes, 2 * FEATURES))
        for head in range(2):
            block = activation[..., head, :]
            repeated = np.concatenate((block, block), axis=-1)
            for step in range(FEATURES):
                giant = step // 8 * 8
                term = np.roll(repeated, -(step - giant), axis=-1) * coefficients[..., head, tile, step, :]
                output += np.roll(term, -giant, axis=-1)
        tiles.append(output)
    expected = np.einsum("...oi,...i->...o", weights, activation.reshape(*lanes, 2 * FEATURES))
    np.testing.assert_allclose(np.concatenate(tiles, axis=-1), expected, atol=1e-12, rtol=0)


def test_full_refresh_refuses_insufficient_headroom_before_launch(monkeypatch):
    from examples.benchmarks import openfhe_refresh_roles as roles

    def unexpected_launch(*args, **kwargs):
        pytest.fail("refresh roles must not launch before host admission")

    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(roles, "_limited_command", lambda command, gib: command)
    monkeypatch.setattr(Path, "read_text", lambda self: "MemAvailable: 3582192 kB\n")
    monkeypatch.setattr(roles.subprocess, "Popen", unexpected_launch)
    with pytest.raises(ValueError, match="needs 9 GiB"):
        roles.run_roles(Path("probe"), b"")


def test_packed_refresh_estimate_prices_payload_and_keeps_live_limits(monkeypatch):
    from examples.benchmarks import openfhe_refresh_roles as roles
    from pllm.runtime.benchmark_memory import ResourcePolicyReadings
    from pllm.runtime import host_swap

    monkeypatch.setattr(host_swap, "host_snapshot", lambda: {})
    monkeypatch.setattr(ResourcePolicyReadings, "observe", lambda *args, **kwargs: None)
    quote = roles.packed_refresh_memory_quote(1 << 20, 2 << 20)
    monitor = roles.DarwinRefreshMemory(quote=quote)
    assert quote["payload_allowance_bytes"] == 7 << 20
    assert 8.5 * roles.GiB < monitor.policy.launch_available_bytes < 9 * roles.GiB
    assert monitor.policy.ongoing_available_bytes == roles.GiB
    assert monitor.policy.aggregate_rss_bytes == 8 * roles.GiB
    assert monitor.policy.allowed_swap_growth_bytes == 0
    with pytest.raises(ValueError, match="estimate exceeds"):
        roles.packed_refresh_memory_quote(0, roles.GiB)


@pytest.mark.parametrize("exited", [True, False])
def test_native_refresh_only_omits_disappeared_task_after_exit(monkeypatch, exited):
    from examples.benchmarks import openfhe_refresh_roles as roles
    from pllm.runtime import host_swap

    def task_disappeared(pid):
        if pid == 456:
            return SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=256))
        raise psutil.NoSuchProcess(pid)

    monitor = object.__new__(roles.DarwinRefreshMemory)
    monitor.policy = SimpleNamespace(interval_seconds=0.05, aggregate_rss_bytes=1024)
    monitor.controller = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=128))
    monitor.readings = SimpleNamespace(previous=None, observe=lambda row, **kwargs: None)
    monitor.missing_since = {}
    monitor.peak_rss = 0
    monitor.role_peaks = [0, 0]
    child = Mock(pid=123)
    child.poll.return_value = None
    peer = Mock(pid=456)
    peer.poll.return_value = None
    ticks = iter([0, 1.1])
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: {})
    monkeypatch.setattr(psutil, "Process", task_disappeared)
    monkeypatch.setattr(roles.time, "monotonic", lambda: next(ticks))
    monitor.observe(child, peer)
    assert monitor.role_peaks == [0, 256]
    assert monitor.peak_rss == 384
    if exited:
        child.poll.return_value = 0
        monitor.observe(child, peer)
        assert not monitor.missing_since
    else:
        with pytest.raises(RuntimeError, match="lost RSS for a live refresh role"):
            monitor.observe(child)


def test_native_refresh_requires_host_admission_before_spawning(monkeypatch):
    from examples.benchmarks import openfhe_refresh_roles as roles
    from pllm.runtime.benchmark_memory import BenchmarkMemoryError, ResourcePolicyReadings
    from pllm.runtime import host_swap

    def refuse(self, row, *, launch):
        assert launch
        raise BenchmarkMemoryError("native headroom refused")

    def unexpected_launch(*args, **kwargs):
        pytest.fail("refresh roles must not launch before native host admission")

    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: {})
    monkeypatch.setattr(ResourcePolicyReadings, "observe", refuse)
    monkeypatch.setattr(roles.subprocess, "Popen", unexpected_launch)
    with pytest.raises(BenchmarkMemoryError, match="native headroom refused"):
        roles.run_roles(Path("probe"), b"")


def _refresh_observation(available_gib, *, pressure="normal", swap_used=1000, swapout_pages=100):
    from pllm.runtime import host_swap

    page = 16384
    available = available_gib << 30
    return dict(
        schema="pllm.host_swap_observation.v1", abi=host_swap.ABI,
        counter_source=host_swap.COUNTER_SOURCE, page_size_source=host_swap.PAGE_SOURCE,
        available_estimate_source=host_swap.AVAILABLE_SOURCE, free_source=host_swap.FREE_SOURCE,
        headroom_metric="available_estimate_bytes", page_bytes=page,
        free_count_including_speculative=available // page, inactive_count=0,
        speculative_count=0, free_bytes=available, available_estimate_bytes=available,
        physical_total_bytes=32 << 30, swap_used_bytes=swap_used, swapout_pages=swapout_pages,
        swapout_bytes=swapout_pages * page, pageout_bytes_diagnostic=0, pressure=pressure,
    )


def test_nexus_requires_fresh_launch_floor_before_inventory(monkeypatch):
    from examples.benchmarks import openfhe_ckks_continuation as continuation
    from examples.benchmarks import qwen_thor_diagonal_attention as thor
    from pllm.runtime.benchmark_memory import BenchmarkMemoryError, ResourcePolicyReadings

    quote = thor.nexus_resource_quote()
    assert quote["launch_available_bytes"] == 11_272_057_760
    readings = ResourcePolicyReadings(continuation.ckks_resource_policy(quote))
    readings.observe(_refresh_observation(11), launch=True)
    post_import = _refresh_observation(10)
    readings.observe(post_import, launch=False)
    inventory = Mock(side_effect=AssertionError("unexpected checkpoint inventory"))
    monkeypatch.setattr(continuation, "_checkpoint_inventory", inventory)
    resources = SimpleNamespace(check=Mock(), observe=lambda *, launch: readings.observe(post_import, launch=launch))
    with pytest.raises(BenchmarkMemoryError, match="available floor violated"):
        thor._load_pinned_model(None, resources, None, None, None)
    inventory.assert_not_called()


@pytest.mark.parametrize("fault", ["role", "origin", "content", "loader"])
def test_nexus_role_verification_refuses(fault, tmp_path, monkeypatch):
    from importlib.machinery import SourceFileLoader, SourcelessFileLoader
    from examples.benchmarks import nexus_seal_role_check as roles

    if fault == "role":
        monkeypatch.setattr(roles, "sys", SimpleNamespace(flags=SimpleNamespace(isolated=0)))
        with pytest.raises(ValueError, match="wrong role"):
            roles.check("evaluator", tmp_path)
        return
    path = tmp_path / "provider.py"
    path.write_bytes(b"pass\n")
    origin = str(tmp_path / "other.py" if fault == "origin" else path)
    loader = (SourcelessFileLoader if fault == "loader" else SourceFileLoader)("provider", origin)
    monkeypatch.setattr(roles, "find_spec", lambda _: SimpleNamespace(origin=origin, loader=loader))
    digest = hashlib.sha256(b"return\n" if fault == "content" else path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="wrong content" if fault == "content" else "wrong origin or loader"):
        roles.verify("provider", path, digest, SourceFileLoader)


def test_refresh_pressure_refusal_reports_through_role_retirement(monkeypatch):
    from examples.benchmarks import openfhe_refresh_roles as roles
    from pllm.runtime.benchmark_memory import BenchmarkMemoryError
    from pllm.runtime import host_swap

    readings = iter([
        _refresh_observation(12),
        _refresh_observation(6, pressure="warning"),
        _refresh_observation(5, pressure="critical", swap_used=1100, swapout_pages=101),
        _refresh_observation(4, swap_used=1200, swapout_pages=102),
        _refresh_observation(7, swap_used=1300, swapout_pages=103),
    ])
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: next(readings))
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    rss = {None: 100, 1: 200, 2: 300}
    monkeypatch.setattr(psutil, "Process", lambda pid=None: SimpleNamespace(
        memory_info=lambda: SimpleNamespace(rss=rss[pid]),
    ))

    evaluator = MagicMock(pid=1, returncode=None)
    client = MagicMock(pid=2, returncode=None)
    for process in (evaluator, client):
        process.poll.side_effect = lambda process=process: process.returncode
        process.kill.side_effect = lambda process=process: setattr(process, "returncode", -9)
    monkeypatch.setattr(roles.subprocess, "Popen", Mock(side_effect=[evaluator, client]))
    client.communicate.side_effect = AssertionError("pressure refusal must precede fixture delivery")

    report = {}
    with pytest.raises(BenchmarkMemoryError, match="memory pressure refusal") as failure:
        roles.run_roles(Path("probe"), b"private fixture", resource_report=report)
    assert report["status"] == "failed"
    assert report["failing_pressure"] == "warning"
    assert report["sampled_peak_aggregate_rss_bytes"] == 600
    assert report["sampled_peak_client_rss_bytes"] == 300
    assert report["sampled_peak_evaluator_rss_bytes"] == 200
    assert report["minimum_available_bytes"] == 4 * roles.GiB
    assert report["maximum_swap_used_growth_bytes"] == 300
    assert report["maximum_swapout_growth_bytes"] == 3 * 16384
    assert report["client_exit_code"] == report["evaluator_exit_code"] == -9
    for process in (client, evaluator):
        process.kill.assert_called_once()
        process.wait.assert_called_once()
    note, = failure.value.__notes__
    assert '"status": "failed"' in note
    assert "private fixture" not in note


@pytest.mark.parametrize("platform", ["linux", "darwin"])
@pytest.mark.parametrize("packed_plan", [b"plan", None], ids=["packed", "ordinary"])
def test_refresh_role_argv_preserves_wrapper_and_plan_descriptor(monkeypatch, platform, packed_plan):
    from examples.benchmarks import openfhe_refresh_roles as roles

    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(roles.shutil, "which", Mock(return_value="/usr/bin/prlimit"))
    headroom, swapout = Mock(), Mock(return_value=42)
    monkeypatch.setattr(roles, "_require_linux_headroom", headroom)
    monkeypatch.setattr(roles, "_swapout_pages", swapout)
    monkeypatch.setattr(roles, "DarwinRefreshMemory", Mock())
    monkeypatch.setattr(roles, "_collect", Mock(return_value=b"terminal"))

    def prefix(gib):
        size = gib << 30
        return ["/usr/bin/prlimit", f"--as={size}:{size}", "--"] if platform == "linux" else []

    mode = ["--packed-inputs"] if packed_plan is not None else []
    processes = []

    def launch(argv, **kwargs):
        fds = kwargs["pass_fds"]
        if not processes:
            if packed_plan is not None:
                (plan_fd,) = fds
                assert os.pread(plan_fd, len(packed_plan), 0) == packed_plan
            else:
                assert fds == ()
            assert argv == [*prefix(7), "probe", "refresh-evaluator-v1", *map(str, fds), *mode]
        else:
            assert len(fds) == 2
            assert argv == [*prefix(1), "probe", "refresh-client-v1", *map(str, fds), *mode]
        process = MagicMock(returncode=0)
        processes.append(process)
        return process

    monkeypatch.setattr(roles.subprocess, "Popen", launch)
    assert roles.run_roles("probe", b"fixture", packed_plan=packed_plan) == b"terminal"
    assert len(processes) == 2
    assert headroom.call_count == (platform == "linux")
    assert swapout.call_count == (2 if platform == "linux" else 0)


@pytest.mark.parametrize("threads", [1, 4])
def test_continuation_thread_option_is_evaluator_only(monkeypatch, threads):
    from examples.benchmarks import openfhe_refresh_roles as roles

    monitor = Mock()
    monkeypatch.setattr(roles, "DarwinRefreshMemory", lambda **kwargs: monitor)
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    client = MagicMock(returncode=0)
    evaluator = MagicMock(returncode=0)
    spawn = Mock(side_effect=[evaluator, client])
    monkeypatch.setattr(roles.subprocess, "Popen", spawn)
    monkeypatch.setattr(roles, "_collect", lambda *args: b"terminal")

    result = roles.run_roles(
        Path("probe"), b"fixture", packed_plan=b"plan", resident_kv=True, two_decodes=True,
        attention_block=(2, 1), evaluator_centered=True, composed_attention=True,
        continuation_quote={}, continuation_evaluator_threads=threads,
    )
    evaluator_cmd, client_cmd = [call.args[0] for call in spawn.call_args_list]
    assert evaluator_cmd[2].isdigit()
    assert evaluator_cmd[-1] == ("--evaluator-threads=1" if threads == 1 else "--continuation-43")
    assert client_cmd[-1] == "--continuation-43"
    assert "--evaluator-threads=1" not in client_cmd
    assert result == b"terminal"


def _trained_continuation_cli(monkeypatch, experiment, checkpoint=None):
    monkeypatch.setattr(sys, "argv", [
        "continuation", "--openfhe-probe", "probe", "--checkpoint", str(checkpoint or experiment.CHECKPOINT_REVISION),
        "--evaluator-threads", "1",
    ])


def test_trained_continuation_refuses_before_checkpoint_io(monkeypatch, capsys):
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ResourcePolicyViolation

    _trained_continuation_cli(monkeypatch, experiment)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(8))
    quote = Mock(side_effect=AssertionError("launch admission must precede packed quotation"))
    monkeypatch.setattr(experiment, "quote_control", quote)
    roles = Mock(side_effect=AssertionError("checkpoint gate must precede role launch"))
    monkeypatch.setattr(experiment, "run_roles", roles)
    reader = Mock(wraps=experiment._locked_checkpoint_reader)
    monkeypatch.setattr(experiment, "_locked_checkpoint_reader", reader)
    with pytest.raises(ResourcePolicyViolation, match="available floor violated"):
        experiment.main()
    reader.assert_not_called()
    roles.assert_not_called()
    quote.assert_not_called()
    assert not capsys.readouterr().out


@pytest.mark.parametrize("fault", ["pressure", "basis"])
def test_trained_continuation_materializes_quote_under_scope(monkeypatch, capsys, fault):
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    _trained_continuation_cli(monkeypatch, experiment)
    active = None
    pressure = "normal"
    start_scope = ExecutionResourceScope.start
    quote_control = experiment.quote_control

    def start(scope):
        nonlocal active
        start_scope(scope)
        active = scope

    def materialize(bits, *, trained):
        nonlocal pressure
        assert active is not None and not active.monitor_exited
        quote = quote_control(bits, trained=trained)
        if fault == "pressure":
            pressure = "warning"
        else:
            quote["memory"]["payload_allowance_bytes"] += 1
        return quote

    monkeypatch.setattr(ExecutionResourceScope, "start", start)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(10, pressure=pressure))
    monkeypatch.setattr(experiment, "quote_control", Mock(side_effect=materialize))
    monkeypatch.setattr(experiment, "_admit_fixture", Mock(side_effect=AssertionError("checkpoint staging")))
    monkeypatch.setattr(experiment, "run_roles", Mock(side_effect=AssertionError("native role launch")))
    with pytest.raises((RuntimeError, ValueError)) as refusal:
        experiment.main()
    if fault == "pressure":
        assert "memory pressure refusal" in str(refusal.value.__cause__)
    else:
        assert "differs from its trained admission" in str(refusal.value)
    experiment.quote_control.assert_called_once_with(43, trained=True)
    experiment._admit_fixture.assert_not_called()
    experiment.run_roles.assert_not_called()
    assert active.monitor_exited
    assert not capsys.readouterr().out


@pytest.fixture
def synthetic_ckks_source(tmp_path, monkeypatch):
    import numpy as np
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from pllm.runtime.safetensors_store import FLOAT_DTYPES

    checkpoint = tmp_path / experiment.CHECKPOINT_REVISION
    checkpoint.mkdir()
    config = json.dumps(dict(model_type="qwen2", hidden_size=896, num_attention_heads=14,
                             num_key_value_heads=2, vocab_size=151936, num_hidden_layers=24,
                             intermediate_size=4864, rope_theta=1e6, rms_norm_eps=1e-6)).encode()
    values = np.arange(12, dtype=FLOAT_DTYPES["BF16"]).reshape(4, 3)
    payload = values.tobytes()
    header = json.dumps({"matrix": {"dtype": "BF16", "shape": [4, 3],
                                    "data_offsets": [0, len(payload)]}}).encode()
    weights = len(header).to_bytes(8, "little") + header + payload
    (checkpoint / "config.json").write_bytes(config)
    blob = tmp_path / "blob"
    blob.write_bytes(weights)
    (checkpoint / "model.safetensors").symlink_to(blob)
    monkeypatch.setattr(experiment, "CHECKPOINT_BYTES", len(weights))
    monkeypatch.setattr(experiment, "CHECKPOINT_TENSORS", 1)
    monkeypatch.setattr(experiment, "CHECKPOINT_SHA256", hashlib.sha256(weights).hexdigest())
    monkeypatch.setattr(experiment, "CONFIG_SHA256", hashlib.sha256(config).hexdigest())
    return checkpoint, blob, values


def test_trained_ckks_reads_verified_slice_from_same_descriptor(monkeypatch, synthetic_ckks_source):
    import numpy as np
    from examples.benchmarks import openfhe_ckks_continuation as experiment

    checkpoint, _, values = synthetic_ckks_source
    pread = Mock(wraps=os.pread)
    monkeypatch.setattr(experiment.os, "pread", pread)
    with experiment._locked_checkpoint_reader(checkpoint, Mock()) as (_, read):
        count = pread.call_count
        actual = read("matrix", (4, 3), slice(1, 3))
        assert actual.dtype == np.float32
        np.testing.assert_array_equal(actual, values[1:3].astype(np.float32))
        assert pread.call_count == count + 1
        assert pread.call_args.args[1] == 12
        assert len({call.args[0] for call in pread.call_args_list[1:]}) == 1
        with pytest.raises(ValueError, match="tensor profile"):
            read("matrix", (3, 4), slice(1))
        with pytest.raises(ValueError, match="contiguous"):
            read("matrix", (4, 3), slice(None, None, 2))
    for fd in {call.args[0] for call in pread.call_args_list}:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("repeated", [False, True], ids=["hull", "repeated"])
@pytest.mark.parametrize("case", [
    "fit", "miss", "high", "endpoint", "nonfinite", "digest", "replacement", "budget", "launch", "late",
])
def test_monitored_public_ideal_screen(monkeypatch, tmp_path, capsys, case, repeated):
    import numpy as np
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from examples.benchmarks import openfhe_post_rms_ideal_screen as screen
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ExecutionResourceScope, ResourcePolicyViolation
    from pllm.runtime.safetensors_store import FLOAT_DTYPES

    checkpoint = tmp_path / experiment.CHECKPOINT_REVISION
    checkpoint.mkdir()
    config = json.dumps(dict(model_type="qwen2", hidden_size=896, num_attention_heads=14,
                             num_key_value_heads=2, vocab_size=151936, num_hidden_layers=24,
                             rope_theta=1e6, rms_norm_eps=1e-6)).encode()
    bf16 = FLOAT_DTYPES["BF16"]
    prefix = "model.layers.0.self_attn."
    x = np.full((2, 896), 1 / 16, dtype=bf16)
    if case == "nonfinite":
        x[1, 0] = np.nan
    weights = {
        "model.embed_tokens.weight": x,
        "model.layers.0.input_layernorm.weight": np.ones(896, dtype=bf16),
        prefix + "v_proj.weight": np.zeros((128, 896), dtype=bf16),
        prefix + "v_proj.bias": np.zeros(128, dtype=bf16),
        prefix + "o_proj.weight": np.zeros((896, 896), dtype=bf16),
    }
    if case == "miss":
        x[0] = 7 / 64
        weights[prefix + "v_proj.bias"][0] = 1
        weights[prefix + "o_proj.weight"][:128, 0] = -1 / 16
    if case == "high":
        x[0] = 1 / 8
    if case == "endpoint":
        monkeypatch.setattr(experiment, "SCALED_ENERGY_RANGE", (1 + 256e-6, 2.0))
    header, payload = {}, bytearray()
    for key, tensor in weights.items():
        start = len(payload)
        payload.extend(tensor.tobytes())
        header[key] = dict(dtype="BF16", shape=tensor.shape, data_offsets=[start, len(payload)])
    header = json.dumps(header).encode()
    shard = len(header).to_bytes(8, "little") + header + payload
    (checkpoint / "config.json").write_bytes(config)
    blob = tmp_path / "blob"
    blob.write_bytes(shard)
    (checkpoint / "model.safetensors").symlink_to(blob)
    monkeypatch.setattr(experiment, "CHECKPOINT_BYTES", len(shard))
    monkeypatch.setattr(experiment, "CHECKPOINT_TENSORS", len(weights))
    monkeypatch.setattr(experiment, "CHECKPOINT_SHA256",
                        "0" * 64 if case == "digest" else hashlib.sha256(shard).hexdigest())
    monkeypatch.setattr(experiment, "CONFIG_SHA256", hashlib.sha256(config).hexdigest())
    monkeypatch.setattr(screen, "VOCABULARY_SIZE", 2)
    monkeypatch.setattr(screen, "MAX_BATCH_ROWS", 1)
    argv = ["ideal-screen", "--checkpoint", str(checkpoint)]
    if repeated:
        argv.append("--repeated-tokens")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(experiment, "run_roles", Mock(side_effect=AssertionError("native role launch")))
    available = 0 if case == "launch" else 12
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(available))
    before_start = ExecutionResourceScope.start
    active = []
    elapsed = 0
    pread = os.pread
    reads = []

    def start(scope):
        active.append(scope)
        before_start(scope)

    def read(fd, count, offset):
        nonlocal elapsed
        raw = pread(fd, count, offset)
        reads.append((fd, count, offset))
        if case == "replacement" and count == 896 * 2 and offset > len(header):
            replacement = tmp_path / "replacement"
            replacement.write_bytes(shard)
            replacement.replace(blob)
        if case == "budget":
            elapsed = 286
        return raw

    monkeypatch.setattr(ExecutionResourceScope, "start", start)
    monkeypatch.setattr(os, "pread", read)
    monkeypatch.setattr(screen, "monotonic", lambda: elapsed)
    if case == "late":
        before_finish = ExecutionResourceScope.finish

        def finish(scope):
            nonlocal available
            for fd in {fd for fd, _, _ in reads}:
                with pytest.raises(OSError):
                    os.fstat(fd)
            available = 0
            return before_finish(scope)

        monkeypatch.setattr(ExecutionResourceScope, "finish", finish)
    faults = {
        "nonfinite": (ValueError, "nonfinite"), "digest": (ValueError, "SHA-256"),
        "replacement": (ValueError, "identity changed"), "budget": (TimeoutError, "work budget"),
        "launch": (ResourcePolicyViolation, "available floor"), "late": (ResourcePolicyViolation, "available floor"),
    }
    if case in faults:
        exc, match = faults[case]
        with pytest.raises(exc, match=match):
            screen.main()
        assert not capsys.readouterr().out
        if case == "launch":
            assert not reads
    else:
        screen.main()
        report = json.loads(capsys.readouterr().out)
        if repeated:
            assert report["status"] == {
                "fit": "passes-necessary-condition", "miss": "refused",
                "high": "refused", "endpoint": "indeterminate",
            }[case]
            assert set(report) == {
                "scope", "source", "geometry", "profile", "token_domain", "status",
                "ideal_min_scaled_energy_bounds", "ideal_max_scaled_energy_bounds",
            }
            expected = {"fit": (1, 1), "miss": (0, 9 / 16), "high": (1, 4), "endpoint": (1, 1)}[case]
            for name, energy in zip(("min", "max"), expected, strict=True):
                lo, hi = report[f"ideal_{name}_scaled_energy_bounds"]
                assert lo <= energy + 256e-6 <= hi
            # Even a witness in the first batch must not short-circuit source coverage.
            assert sum(count == 896 * 2 and offset > len(header) for _, count, offset in reads) == 3
        else:
            assert report["status"] == ("fits-ideal" if case == "fit" else "not-certified")
        assert "no CKKS error qualification" in report["scope"]
        assert report["profile"]["gain"] == 16
        assert "resource_policy" not in report and "resource_quote" not in report
        assert {fd for fd, _, _ in reads[1:]} == {reads[-1][0]}
        if not repeated and case == "fit":
            assert 0 < report["available_uniform_residual_error_l2"] < 1
        else:
            assert "available_uniform_residual_error_l2" not in report
    if case == "launch":
        assert active[0].thread is None
    else:
        assert active[0].monitor_exited
    assert not experiment.run_roles.called
    for fd in {fd for fd, _, _ in reads}:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("fault, match", [
    ("config digest", "config.json SHA-256"),
    ("weight digest", "model.safetensors SHA-256"),
    ("short read", "model.safetensors short read"),
    ("replacement", "model.safetensors identity changed"),
    ("extra shard", "single unindexed"),
    ("pressure", "memory pressure refusal"),
    ("swap", "swap growth"),
    ("headroom", "phase=ongoing"),
])
def test_trained_ckks_staging_fault_precedes_roles(monkeypatch, capsys, synthetic_ckks_source, fault, match):
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    checkpoint, blob, _ = synthetic_ckks_source
    _trained_continuation_cli(monkeypatch, experiment, checkpoint)
    monkeypatch.setattr(experiment.shutil, "disk_usage",
                        Mock(return_value=SimpleNamespace(free=4 << 30)))
    scope_start = ExecutionResourceScope.start
    active = None
    observation = _refresh_observation(26)

    def start(scope):
        nonlocal active
        scope_start(scope)
        active = scope

    def stage_inputs(read):
        if fault == "replacement":
            # Identical bytes at a new inode still refuse. The pinned
            # descriptor must not silently survive a changed snapshot path.
            replacement = blob.with_name("replacement")
            replacement.write_bytes(blob.read_bytes())
            replacement.replace(blob)
        else:
            observation.update({
                "pressure": _refresh_observation(26, pressure="warning"),
                "swap": _refresh_observation(26, swapout_pages=101),
                "headroom": _refresh_observation(0),
            }[fault])
            active.observe()
        read("matrix", (4, 3), slice(1))
        pytest.fail("reader accepted fault")

    if fault == "config digest":
        monkeypatch.setattr(experiment, "CONFIG_SHA256", "0" * 64)
    elif fault == "weight digest":
        monkeypatch.setattr(experiment, "CHECKPOINT_SHA256", "0" * 64)
    elif fault == "short read":
        pread = os.pread

        def short_pread(fd, count, offset):
            raw = pread(fd, count, offset)
            return raw[:-1] if count == experiment.CHECKPOINT_BYTES else raw

        monkeypatch.setattr(experiment.os, "pread", short_pread)
    elif fault == "extra shard":
        (checkpoint / "model.safetensors.index.json").write_text("{}")

    monkeypatch.setattr(ExecutionResourceScope, "start", start)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: observation.copy())
    monkeypatch.setattr(experiment, "read_normalization_inputs", stage_inputs)
    launch = Mock(side_effect=AssertionError("staging fault must precede native roles"))
    monkeypatch.setattr(experiment, "run_roles", launch)
    with pytest.raises((RuntimeError, ValueError)) as refusal:
        experiment.main()
    cause = refusal.value.__cause__ if fault in {"pressure", "swap"} else refusal.value
    assert match in str(cause)
    launch.assert_not_called()
    assert active.monitor_exited
    assert not capsys.readouterr().out


@pytest.mark.parametrize("refuse_client", [False, True])
def test_trained_roles_use_scope_and_withhold_fixture_until_both_registered(monkeypatch, capsys, refuse_client):
    from examples.benchmarks import openfhe_ckks_continuation as experiment, openfhe_refresh_roles as roles
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ExecutionResourceScope, ResourcePolicyViolation

    _trained_continuation_cli(monkeypatch, experiment)
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(roles, "DarwinRefreshMemory", Mock(side_effect=AssertionError("second monitor")))
    monkeypatch.setattr(roles, "_retire", Mock(side_effect=AssertionError("second process owner")))
    available = 26
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(available))
    scope_launch, scope_communicate = ExecutionResourceScope.launch, ExecutionResourceScope.communicate
    spawned, controller_fds, transfers = [], [], []

    def launch(scope, factory, command, **kwargs):
        nonlocal available
        controller_fds.extend(kwargs["pass_fds"])
        if command[1] == "refresh-evaluator-v1":
            controller_fds.extend((kwargs["stdin"], kwargs["stdout"]))
            script = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read(7))"
            command = [sys.executable, "-c", script]
        else:
            if refuse_client:
                available = 8  # Meets ongoing floor; second launch floor must veto.
            script = (
                "import os, sys; os.write(int(sys.argv[1]), sys.stdin.buffer.read());"
                "sys.stdout.buffer.write(os.read(int(sys.argv[2]), 7))"
            )
            command = [sys.executable, "-c", script, *command[2:4]]
        process = scope_launch(scope, factory, command, **kwargs)
        spawned.append(process)
        return process

    def communicate(scope, process, body=None, *, timeout):
        if body is not None:
            assert len(spawned) == 2
            assert {pid for pid, _ in scope.members} == {child.pid for child in spawned}
            transfers.append(body)
        return scope_communicate(scope, process, body, timeout=timeout)

    def measure(probe, checkpoint, timeout, *, evaluator_threads, resources):
        result = roles.run_roles(
            probe, b"fixture", packed_plan=b"plan", resident_kv=True, two_decodes=True,
            attention_block=(2, 1), evaluator_centered=True, composed_attention=True,
            continuation_quote={}, continuation_evaluator_threads=evaluator_threads, resources=resources,
        )
        assert result == b"fixture"
        return {"checked_terminal_slots": 1}

    monkeypatch.setattr(ExecutionResourceScope, "launch", launch)
    monkeypatch.setattr(ExecutionResourceScope, "communicate", communicate)
    monkeypatch.setattr(experiment, "_measure_live_control", measure)
    if refuse_client:
        with pytest.raises(ResourcePolicyViolation, match="available floor violated"):
            experiment.main()
        assert len(spawned) == 1 and not transfers
        assert not capsys.readouterr().out
    else:
        experiment.main()
        assert len(spawned) == 2 and transfers == [b"fixture"]
        assert '"checked_terminal_slots": 1' in capsys.readouterr().out
    assert all(process.returncode is not None for process in spawned)
    assert all(process.stdin is None or process.stdin.closed for process in spawned)
    assert all(process.stdout is None or process.stdout.closed for process in spawned)
    for fd in set(controller_fds):
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("fault", [None, "retirement", "serialization", "final observation"])
def test_trained_continuation_publishes_after_scope_handoff(monkeypatch, capsys, fault):
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    _trained_continuation_cli(monkeypatch, experiment)
    events, active = [], None

    def measure(*args, resources, **kwargs):
        nonlocal active
        active = resources
        return {"checked_terminal_slots": float("nan") if fault == "serialization" else 1}

    encode_report = experiment._encode_report

    def encode(report):
        assert not active.monitor_exited
        assert not capsys.readouterr().out
        events.append("serialize")
        return encode_report(report)

    def snapshot():
        final_sample = active is not None and active.final_request == 3
        pressure = "warning" if fault == "final observation" and final_sample else "normal"
        return _refresh_observation(26, pressure=pressure)

    def instrument(name):
        method = getattr(ExecutionResourceScope, name)

        def wrapped(scope, *args, **kwargs):
            assert not capsys.readouterr().out
            events.append(name)
            if name == "_retire" and fault == "retirement":
                raise RuntimeError("injected retirement failure")
            return method(scope, *args, **kwargs)

        monkeypatch.setattr(ExecutionResourceScope, name, wrapped)

    monkeypatch.setattr(experiment, "_measure_live_control", measure)
    monkeypatch.setattr(experiment, "_encode_report", encode)
    monkeypatch.setattr(host_swap, "host_snapshot", snapshot)
    for name in ("_retire", "publication_eligible", "finish", "_success_handoff"):
        instrument(name)
    if fault is None:
        experiment.main()
        assert events == ["_retire", "serialize", "publication_eligible", "finish", "_success_handoff"]
        assert active.finished and active.monitor_exited
        assert '"checked_terminal_slots": 1' in capsys.readouterr().out
    else:
        with pytest.raises((RuntimeError, ValueError),
                           match="injected retirement failure|memory pressure refusal|Out of range float"):
            experiment.main()
        assert events == {
            "retirement": ["_retire"],
            "serialization": ["_retire", "serialize"],
            "final observation": ["_retire", "serialize", "publication_eligible", "finish"],
        }[fault]
        assert not active.finished and active.monitor_exited
        assert not capsys.readouterr().out


@pytest.mark.parametrize("fault", [None, "range", "plan bytes", "nonfinite"])
def test_trained_checkpoint_plan_only(monkeypatch, capsys, fault):
    import hashlib
    import numpy as np
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from pllm.runtime import host_swap

    monkeypatch.setattr(sys, "argv", [
        "continuation", "--checkpoint-plan-only", "--checkpoint", experiment.CHECKPOINT_REVISION,
    ])
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(3))
    monkeypatch.setattr(experiment.shutil, "disk_usage", Mock(side_effect=AssertionError("native scratch")))
    monkeypatch.setattr(experiment, "run_roles", Mock(side_effect=AssertionError("native role launch")))
    quote = experiment.quote_control(43, trained=True)
    monkeypatch.setattr(experiment, "quote_control", Mock(return_value=quote))
    post_plans = [
        experiment.post_plan(19, np.ones(128), phase["rows"], experiment.TRAINED_POST_RMS)
        for phase in quote["phases"]
    ]
    tail = b"".join(post.encode(out, output_towers=10) for post, out in post_plans)
    tail += bytes(quote["phases"][0]["silu"]["plan_bytes"] + 3 * 128**2 * 8)
    plan = bytes(quote["public_plan_bytes"] - len(tail)) + tail
    active = None

    def fixture(checkpoint, *, resources):
        nonlocal active
        active = resources
        assert checkpoint.name == experiment.CHECKPOINT_REVISION
        resources.check()
        if fault == "range":
            raise ValueError("post-attention gate exceeds the fixed SiLU profile")
        expected = np.zeros((3, 4096))
        if fault == "nonfinite":
            expected[0, 0] = np.nan
        return b"fixture", plan[:-1] if fault == "plan bytes" else plan, expected, {}, {
            "post_rms_profile": quote["post_rms_profile"],
            "packed_plan_sha256": hashlib.sha256(plan).hexdigest(),
        }

    monkeypatch.setattr(experiment, "continuation_fixture", fixture)
    if fault is None:
        experiment.main()
        report = json.loads(capsys.readouterr().out)
        assert report["public_plan_bytes"] == quote["public_plan_bytes"]
        assert (report["oracle_phases"], report["oracle_slots_per_phase"]) == (3, 4096)
        assert "checked_terminal_slots" not in report
        assert active.finished
    else:
        with pytest.raises(ValueError, match="fixed SiLU profile|bytes differ from the exact quote|nonfinite"):
            experiment.main()
        assert not capsys.readouterr().out
    assert active.monitor_exited


def test_trained_ckks_quotes_fail_closed(monkeypatch):
    from examples.benchmarks import openfhe_ckks_continuation as continuation, qwen_thor_diagonal_attention as thor

    prep = continuation.trained_continuation_quote(live=False)
    live = continuation.trained_continuation_quote(live=True)
    nexus = thor.nexus_resource_quote()
    assert [quote["launch_available_bytes"] for quote in (prep, live, nexus)] == [
        2_894_798_112, 9_550_766_866, 11_272_057_760,
    ]
    for quote in (prep, live, nexus):
        policy = continuation.ckks_resource_policy(quote)
        assert policy.ongoing_available_bytes == 1 << 30
        assert policy.aggregate_rss_bytes == 8 << 30
        assert policy.allowed_swap_growth_bytes == 0

    monkeypatch.setattr(thor, "NEXUS_DENOMINATOR", 512)
    with pytest.raises(ValueError, match="no trained memory quote"):
        thor.nexus_resource_quote()
    with pytest.raises(ValueError, match="priced only for one evaluator thread"):
        continuation.live_control(None, object(), 2700, evaluator_threads=4)


@pytest.mark.parametrize("fault", [None, "admission", "disk", "post-import", "oracle", "exit", "final sample"])
@pytest.mark.parametrize("serial_heads", [False, True])
def test_supervised_nexus_feedback_publication(monkeypatch, tmp_path, fault, serial_heads):
    from tempfile import mkdtemp
    from time import monotonic_ns

    from examples.benchmarks import qwen_thor_diagonal_attention as experiment
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ExecutionResourceScope, ResourcePolicyViolation

    output = tmp_path / "nexus.json"
    active = None
    children, samples = [], []
    launch = ExecutionResourceScope.launch

    def snapshot():
        assert not output.exists()
        samples.append(monotonic_ns())
        pressure = ("warning" if fault == "final sample" and active is not None
                    and active.final_request == 3 else "normal")
        low = fault == "admission" or (fault == "post-import" and len(children) == 1)
        return _refresh_observation(10 if low else 11, pressure=pressure)

    def launch_fake(scope, factory, command, **kwargs):
        nonlocal active
        active = scope
        worker_option = "--nexus-serial-worker" if serial_heads else "--nexus-worker"
        if worker_option in command:
            assert command[1:7] == ["-B", "-X", "pycache_prefix=/dev/null", "-m", experiment.__name__,
                                    worker_option]
            assert command[-3] == str(tmp_path)
            assert kwargs["pass_fds"] == tuple(map(int, command[-2:]))
            code = """
import ctypes, json, socket, sys, time
from contextlib import closing
with closing(socket.socket(fileno=int(sys.argv[1]))) as control, \\
     closing(socket.socket(fileno=int(sys.argv[2]))) as client:
    control.sendall(b"L")
    if control.recv(1) != b"L":
        sys.exit(2)
    if sys.argv[3] == "oracle":
        print(json.dumps({"error": "independent FP32 oracle refused"}))
        sys.exit(0)
    start = time.monotonic_ns()
    # A native call that holds the worker's GIL must not stall the supervisor.
    ctypes.PyDLL(None).usleep(1_100_000)
    end = time.monotonic_ns()
    control.sendall(b"E")
    assert control.recv(1) == b"E"
    client.sendall(b"ciphertext")
    assert client.recv(1) == b"R"
    print(json.dumps({"report": {"selected_ids": [34208, 916], "held_gil_ns": [start, end]}}))
"""
            command = [sys.executable, "-c", code, *command[-2:], fault or ""]
        else:
            assert command[1:5] == ["-I", "-B", "-X", "pycache_prefix=/dev/null"]
            if serial_heads:
                assert Path(command[-3]).name == "nexus_seal_role_check.py"
                assert command[-2] == "--serial-evaluator"
            else:
                assert command[5:-1] == ["-m", "pllm.runtime.ckks_provider"]
            assert kwargs["pass_fds"] == (int(command[-1]),)
            code = ("import socket, sys; s=socket.socket(fileno=int(sys.argv[1]));"
                    "assert s.recv(4096) == b'ciphertext'; s.sendall(b'R');"
                    "assert not s.recv(1); sys.exit(int(sys.argv[2]))")
            command = [sys.executable, "-c", code, command[-1], str(int(fault == "exit"))]
        child = launch(scope, factory, command, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(host_swap, "host_snapshot", snapshot)
    monkeypatch.setattr(ExecutionResourceScope, "launch", launch_fake)
    monkeypatch.setattr(experiment, "mkdtemp", lambda **kwargs: mkdtemp(dir=tmp_path, **kwargs))
    monkeypatch.setattr(experiment.shutil, "disk_usage",
                        lambda _: SimpleNamespace(free=0 if fault == "disk" else 1 << 30))
    if fault is None:
        experiment.supervised_nexus(tmp_path, output, serial_heads=serial_heads)
        report = json.loads(output.read_text())
        assert report["selected_ids"] == [34208, 916]
        assert report["evaluator_exit_code"] == 0
        assert report["complete"] is True
        start, end = report["held_gil_ns"]
        assert sum(start < sample < end for sample in samples) >= 3
        assert active.finished
    else:
        errors = {"admission": (ResourcePolicyViolation, "available floor violated"),
                  "disk": (ValueError, "insufficient temporary disk space"),
                  "post-import": (ResourcePolicyViolation, "available floor violated"),
                  "oracle": (ValueError, "FP32 oracle refused"),
                  "exit": (RuntimeError, "evaluator retirement failed"),
                  "final sample": (ResourcePolicyViolation, "memory pressure refusal")}
        error, message = errors[fault]
        with pytest.raises(error, match=message):
            experiment.supervised_nexus(tmp_path, output, serial_heads=serial_heads)
        assert not output.exists()
    assert len(children) == {"admission": 0, "disk": 0, "post-import": 1, "oracle": 1}.get(fault, 2)
    assert all(child.returncode is not None for child in children)
    if len(children) == 2:
        assert [child.returncode for child in children] == [0, int(fault == "exit")]
    assert active is None or active.monitor_exited
    assert list(tmp_path.iterdir()) == ([output] if fault is None else [])


@pytest.mark.parametrize("fault", [False, True])
def test_supervised_nexus_generated_phase_observations(monkeypatch, tmp_path, fault):
    from examples.benchmarks import qwen_thor_diagonal_attention as experiment
    from pllm.runtime import host_swap
    from pllm.runtime.benchmark_resources import ExecutionResourceScope

    launch = ExecutionResourceScope.launch
    children = []
    scope = None
    output = tmp_path / "generated.json"

    def launch_fake(resources, factory, command, **kwargs):
        nonlocal scope
        scope = resources
        if "--nexus-generated-worker" in command:
            assert command[-3] == ("fault" if fault else "success")
            code = """
import json, socket, sys
with socket.socket(fileno=int(sys.argv[1])) as control, socket.socket(fileno=int(sys.argv[2])) as client:
    bad = sys.argv[3] == "fault"
    for marker in (b"L", b"S", b"E", b"P"):
        control.sendall(marker)
        assert control.recv(1) == marker
    client.sendall(b"F" if bad else b"C")
    assert client.recv(1) == b"X"
    for marker in ([b"R"] if bad else [b"D", b"R"]):
        control.sendall(marker)
        assert control.recv(1) == marker
    print(json.dumps({"error": "ValueError: generated NEXUS evaluator refused the wrong second head"}
                     if bad else {"report": {"input_ciphertexts": 8}}))
"""
            command = [sys.executable, "-c", code, *command[-2:], command[-3]]
        else:
            assert command[-2] == "--serial-evaluator"
            code = ("import socket, sys; s=socket.socket(fileno=int(sys.argv[1]));"
                    "bad=s.recv(1)==b'F'; s.sendall(b'X'); assert not s.recv(1); sys.exit(int(bad))")
            command = [sys.executable, "-c", code, command[-1]]
        child = launch(resources, factory, command, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(12))
    monkeypatch.setattr(ExecutionResourceScope, "launch", launch_fake)
    if fault:
        with pytest.raises(ValueError, match="wrong second head"):
            experiment.supervised_nexus(None, output, serial_heads=True, generated_fault=True)
        assert "decode" not in scope.phase_rss and not output.exists()
    else:
        experiment.supervised_nexus(None, output, serial_heads=True)
        report = json.loads(output.read_text())
        assert set(report["phase_rss"]) == {"startup", "setup", "prefill", "decode", "retirement", "retired"}
        assert all(row["samples"] >= 1 and row["sampled_peak_aggregate_rss_bytes"] > 0
                   for row in report["phase_rss"].values())
        assert report["complete"] and report["evaluator_exit_code"] == 0
    assert [child.returncode for child in children] == [0, int(fault)]
    assert scope.monitor_exited


@pytest.mark.parametrize("rows,prefix", [(4, 4), (1, 5)])
def test_nexus_feedback_generated_recipe(rows, prefix):
    from examples.benchmarks import qwen_thor_diagonal_attention as experiment
    import numpy as np

    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(13)
    q, k, v = (rng.normal(0, 0.03, size=(length, 64)) for length in (rows, prefix, prefix))
    scale = 0.125
    clear, recipe = [], []
    for row, query in enumerate(q):
        stop = prefix - rows + row + 1
        logits = (k[:stop] - k[0]) @ query * scale
        exp = np.exp(logits)
        clear.append(exp @ v[:stop] / sum(exp))
        power = 1 + logits / 256
        for _ in range(8):
            power *= power
        weights = power * (1.25 / stop)
        error = 1 - sum(weights)
        reciprocal = (1 + error) * (1 + error**2) * (1 + error**4)
        recipe.append((weights @ v[:stop]) * reciprocal)
    oracle = torch.tensor(np.asarray(clear)[None, :, None, :], dtype=torch.float64)
    phases = []
    context = Mock(return_value=np.asarray(recipe))
    engine = SimpleNamespace(operation_counts={}, nexus=True, resident_cache=False, context=context,
                             provider=SimpleNamespace(request_bytes=0, reply_bytes=0))
    experiment.encrypted_attention(
        engine, lambda *a, **kw: (oracle, None), phases, SimpleNamespace(layer_idx=0),
        *(torch.tensor(a[None, None]) for a in (q, k, v)), None, scale,
    )
    assert context.call_count == 1
    assert phases[0]["context_lanes_checked"] == rows * 64
    assert phases[0]["max_abs_ckks_error_vs_clear_recipe"] < 1e-14
    assert 0 < phases[0]["max_abs_approximation_error_vs_fp32"] < 1e-4


@pytest.fixture(scope="module")
def generated_post_rms_fixture():
    import numpy as np
    from examples.benchmarks import openfhe_ckks_continuation as experiment

    x, gamma, projections, output, _, mlp, epsilon, theta = experiment._generated_weights()
    post_gamma = np.linspace(0.75, 1.25, 128)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(experiment, "_generated_weights", lambda: (
            x, gamma, projections, output, post_gamma, mlp, epsilon, theta,
        ))
        packed = experiment.continuation_fixture()

    # Independent dense operations, including RoPE and row-by-row causal softmax.
    normalized = x * gamma / np.sqrt(np.sum(x**2, axis=1, keepdims=True) / 896 + epsilon)
    query, key, value = [
        (normalized @ w.T + b).reshape(6, -1, 64) for w, b in projections
    ]
    angles = np.outer(np.arange(6), theta ** (-np.arange(32) / 32))
    cosine, sine = np.cos(angles)[:, None, :], np.sin(angles)[:, None, :]

    def rotate(heads):
        left, right = np.split(heads, 2, axis=-1)
        return np.concatenate((left * cosine - right * sine, right * cosine + left * sine), axis=-1)

    query, key = rotate(query), rotate(key)
    oracle = np.zeros((3, 128, 32))
    for phase, positions in enumerate((range(4), range(4, 5), range(5, 6))):
        for row, position in enumerate(positions):
            logits = query[position] @ key[:position + 1, 0].T / 8
            mass = np.exp(logits - logits.max(axis=1, keepdims=True))
            attention = (mass / mass.sum(axis=1, keepdims=True)) @ value[:position + 1, 0]
            residual = x[position, :128] + output @ attention.ravel()
            z = post_gamma * residual / np.sqrt(residual @ residual / 128 + epsilon)
            gate = mlp[0] @ z
            oracle[phase, :, row] = residual + mlp[2] @ (gate / (1 + np.exp(-gate)) * (mlp[1] @ z))
    np.testing.assert_allclose(packed[2], oracle.reshape(3, 4096), atol=3e-12, rtol=0)
    quote = experiment.quote_control(43)
    end = len(packed[1]) - quote["phases"][0]["silu"]["plan_bytes"] - 3 * 128**2 * 8
    for phase in reversed(range(3)):
        active_rows = quote["phases"][phase]["rows"]
        assert not packed[2].reshape(3, 128, 32)[phase, :, active_rows:].any()
        encoded_gamma = np.frombuffer(packed[1], dtype="<f8", count=4096, offset=end - 4096 * 8).reshape(128, 32)
        np.testing.assert_array_equal(encoded_gamma[:, :active_rows], np.repeat(post_gamma[:, None], active_rows, axis=1))
        assert not encoded_gamma[:, active_rows:].any()
        end -= quote["phases"][phase]["post_attention_norm"]["plan_bytes"]
    return packed, oracle.reshape(3, 4096)


@pytest.mark.parametrize("fault", [
    None, "identity", "epsilon", "plan bytes", "same-size mutation", "gamma mutation", "terminal padding",
])
def test_generated_continuation_keeps_diagnostic_cli(monkeypatch, capsys, generated_post_rms_fixture, fault):
    from examples.benchmarks import openfhe_ckks_continuation as experiment
    from pllm.runtime import host_swap
    import numpy as np

    monkeypatch.setattr(sys, "argv", ["continuation", "--openfhe-probe", "probe"])
    monkeypatch.setattr(host_swap, "host_snapshot", Mock(side_effect=AssertionError("unexpected shared scope")))
    monkeypatch.setattr(experiment.shutil, "disk_usage",
                        Mock(return_value=SimpleNamespace(free=4 << 30)))
    (inputs, plan, expected, _, ranges), oracle = generated_post_rms_fixture
    if fault == "identity":
        ranges = dict(ranges, post_rms_profile={**ranges["post_rms_profile"], "identity": "unpriced"})
    elif fault == "epsilon":
        ranges = dict(ranges, post_rms_profile={**ranges["post_rms_profile"], "epsilon": 2e-6})
    elif fault == "plan bytes":
        plan = plan[:-1]
    elif fault in ("same-size mutation", "gamma mutation"):
        quote = experiment.quote_control(43)
        tail = quote["phases"][0]["silu"]["plan_bytes"] + 3 * 128**2 * 8
        last_post_bytes = quote["phases"][-1]["post_attention_norm"]["plan_bytes"]
        offset = len(plan) - tail - (last_post_bytes if fault == "same-size mutation" else 1)
        plan = bytearray(plan)
        plan[offset] ^= 1
    fixture = Mock(return_value=(inputs, plan, expected, None, ranges))
    monkeypatch.setattr(experiment, "continuation_fixture", fixture)
    actual = oracle.astype("<f8", copy=True)
    if fault == "terminal padding":
        actual[0, 4] = 2 * experiment.CONTEXT_CKKS_ATOL
    run = Mock(return_value=actual.tobytes())
    monkeypatch.setattr(experiment, "run_roles", run)
    if fault is not None:
        with pytest.raises(ValueError, match="differs|bytes differ"):
            experiment.main()
        assert run.call_count == (1 if fault == "terminal padding" else 0)
        assert not capsys.readouterr().out
        return
    experiment.main()
    fixture.assert_called_once_with(None, resources=None)
    assert run.call_args.kwargs["resources"] is None
    output = capsys.readouterr().out
    assert '"checked_terminal_slots": 12288' in output and '"memory": {}' in output
    assert '"resource_policy"' not in output


def test_post_rms_energy_boundaries_and_cancellation(monkeypatch, capsys):
    import numpy as np
    from examples.benchmarks import openfhe_ckks_continuation as experiment

    profile = experiment.GENERATED_POST_RMS
    edges = np.array([0.5, 2.0])
    np.testing.assert_array_equal(profile.require_energy(edges / profile.gain**2), edges)
    for energy in (np.nextafter(0.5, 0), np.nextafter(2.0, 3), np.nan):
        with pytest.raises(ValueError, match="fixed RMS energy profile"):
            profile.require_energy(energy / profile.gain**2)
    real_block = experiment.block_fixture

    def cancel_residual(*args, **kwargs):
        fixture, plan, expected = real_block(*args, **kwargs)
        expected[0, 0, 0] = 0  # Opposite projection and skip leave zero energy before epsilon.
        return fixture, plan, expected

    monkeypatch.setattr(sys, "argv", ["continuation", "--openfhe-probe", "probe"])
    monkeypatch.setattr(experiment.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 << 30))
    monkeypatch.setattr(experiment, "block_fixture", cancel_residual)
    monkeypatch.setattr(experiment, "run_roles", Mock())
    with pytest.raises(ValueError, match="fixed RMS energy profile"):
        experiment.main()
    experiment.run_roles.assert_not_called()
    assert not capsys.readouterr().out


def test_continuation_spool_quote_preserves_guard_and_separates_io():
    from examples.benchmarks.openfhe_ckks_continuation import quote_control
    from examples.benchmarks.openfhe_refresh_roles import REFRESH_RSS_CAP

    quote = quote_control(43)
    trained = quote_control(43, trained=True)
    assert trained["public_plan_bytes"] == quote["public_plan_bytes"] - 36
    assert trained["memory"] == quote["memory"]
    assert [phase["post_rms_profile_sha256"] for phase in quote["phases"]] == [
        "8526972cbdb2bbc116c5ed1c094addfa63cc3de81312abd9ff6a42a6c76c5e06",
        "e0bb15fdb42b82fee508c419e85294e977c43b9a7632765e1bcd5c2401835ebe",
        "e0bb15fdb42b82fee508c419e85294e977c43b9a7632765e1bcd5c2401835ebe",
    ]
    for bound, gain in ((quote, 64), (trained, 16)):
        profile = bound["post_rms_profile"]
        assert (profile["gain"], profile["epsilon"], profile["width"], profile["row_stride"]) == (gain, 1e-6, 128, 32)
        assert (profile["scaled_energy"], profile["degree"]) == ([0.5, 2.0], 12)
        assert all(phase["post_attention_norm"]["live_towers"] == 195 for phase in bound["phases"])
        assert all(phase["terminal_towers"] == 2 for phase in bound["phases"])
    spool = quote["key_spool"]
    key_bytes = quote["coefficient_bytes_per_key"]
    assert spool["stage_key_counts"] == [[7, 2, 4, 6, 6]] * 3
    assert spool["coefficient_bytes_on_disk"] == 9 * key_bytes == 2_755_657_728
    assert spool["pipe_binding_bytes"] == 648
    assert spool["read_bytes"] == 36 * key_bytes == 11_022_630_912
    assert spool["reload_bytes"] == 27 * key_bytes == 8_266_973_184
    assert quote["phase_owners_bytes"]["evaluation"]["evaluator_keys_at_max_stage"] == 7 * key_bytes
    memory = quote["memory"]
    assert memory["estimated_peak_bytes"] < REFRESH_RSS_CAP
    assert memory["launch_available_bytes"] >= 9_219_061_234
    assert memory["launch_available_bytes"] >= (
        memory["estimated_peak_bytes"] + memory["host_reserve_bytes"] + spool["cache_allowance_bytes"]
    )


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
def test_reduced_refresh_uses_both_roles_and_matches_the_squared_residual():
    import numpy as np

    from examples.benchmarks.openfhe_refresh_roles import run_roles

    probe = Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve()
    operands = np.zeros((2, 2, 256), dtype="<f8")
    operands[0, 0, :224] = (np.arange(224) % 33 - 16) / 128
    operands[0, 1, :224] = (np.arange(224) % 21 - 10) / 256
    operands[1, 0, :77] = -operands[0, 1, :77]
    operands[1, 1, :73] = operands[0, 0, :73]
    reply = run_roles(probe, operands.tobytes(), reduced=True)
    actual = np.frombuffer(reply, dtype="<f8").reshape(2, 256)
    np.testing.assert_allclose(actual, np.square(operands.sum(axis=1)), rtol=0, atol=5e-5)


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
def test_reduced_projected_refresh_executes_both_public_diagonals():
    import numpy as np

    from examples.benchmarks.openfhe_refresh_roles import run_roles

    probe = Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve()
    lanes = np.arange(256)
    operands = np.zeros((2, 4, 256), dtype="<f8")
    operands[0, 0] = (lanes % 33 - 16) / 64
    operands[1, 0] = (lanes % 19 - 9) / 48
    operands[0, 1, ::3] = 0.125
    operands[1, 1, 2::4] = -0.1
    operands[0, 2, ::3] = operands[1, 2, 2::4] = 0.5
    operands[0, 3, ::3] = operands[1, 3, 2::4] = -0.25
    reply = run_roles(probe, operands.tobytes(), reduced=True, projection_rotation=1)
    actual = np.frombuffer(reply, dtype="<f8").reshape(2, 256)
    projected = operands[:, 2] * operands[:, 0] + operands[:, 3] * np.roll(operands[:, 0], -1, axis=1)
    np.testing.assert_allclose(actual, np.square(projected + operands[:, 1]), rtol=0, atol=5e-5)
