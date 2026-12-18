"""Native compact DCF wire parity and one-use runtime tests."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from pllm.runtime import shared_compact_fss
from pllm.runtime.shared_compact_fss import (
    ArithmeticComparisons,
    arithmetic_key_bytes,
    issue_arithmetic_comparisons,
)
from pllm.runtime.shared_cycle_wide import packetize_wide_preparation
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_session import SessionStatus

from test_shared_compact_fss import _prepare
from test_shared_wide_truncation import _parties, _truncate


@pytest.fixture(scope="module")
def native():
    return NativeArithmeticExecutor(threads=4)


@pytest.mark.parametrize("bits", range(1, 11))
def test_exact_python_wire_and_same_key_eval(native, monkeypatch, bits):
    size = 1 << bits
    rng = np.random.default_rng(bits)
    edges = (0, 1, size // 2 - 1, size // 2, size - 1)
    lanes = np.concatenate((list(product(edges, repeat=2)), rng.integers(size, size=(500, 2))))
    points, queries = lanes.T  # Strided input, spanning three bounded native batches.
    with native.activate():
        issued = issue_arithmetic_comparisons(points.reshape(21, 25), bits)
    packed = tuple(key._take_body() for key in issued)
    width = arithmetic_key_bytes(bits)
    roots = iter(
        body[start:start + 16] for start in range(0, width * len(points), width) for body in packed
    )
    with monkeypatch.context() as patch:
        # Inject only into the reference to compare both encoders on identical roots.
        patch.setattr(shared_compact_fss.secrets, "token_bytes", lambda n: next(roots))
        reference = issue_arithmetic_comparisons(points, bits)
        assert tuple(key._take_body() for key in reference) == packed

    evaluated = []
    for party, body in enumerate(packed):
        expected = ArithmeticComparisons(body, bits, party).compare_once(queries)
        key = ArithmeticComparisons(body, bits, party)
        with native.activate():
            result = key.compare_once(queries)
            with pytest.raises(SharedMPCError, match="material is incomplete"):
                key.compare_once(queries)
        assert key.nbytes == 0 and result.dtype == np.uint64
        np.testing.assert_array_equal(result, expected)
        evaluated.append(result)
    np.testing.assert_array_equal(evaluated[0] + evaluated[1], queries < points)


def test_native_issuance_fresh_and_context_does_not_replace_control(native, monkeypatch):
    points = np.full(12, 17, dtype=np.uint64)
    width = arithmetic_key_bytes(8)
    calls = []
    python_issue = shared_compact_fss._dcf_keys

    def record_python(point, bits):
        calls.append(point)
        return python_issue(point, bits)

    monkeypatch.setattr(shared_compact_fss, "_dcf_keys", record_python)
    with native.activate():
        bodies = [key._take_body() for _ in range(2) for key in issue_arithmetic_comparisons(points, 8)]
    assert not calls
    roots = {body[i:i + 16] for body in bodies for i in range(0, len(body), width)}
    assert len(roots) == len(bodies) * points.size
    for key in issue_arithmetic_comparisons(points, 8):
        key.cancel()
    assert calls == points.tolist()


@pytest.mark.parametrize("query", [
    np.array([-1]), np.array([256]), np.array([65536]), np.array([1 << 63], dtype=np.uint64),
    np.array([[0]]), np.array([0.5]),
])
def test_bad_query_retires_key(native, query):
    key = ArithmeticComparisons(shared_compact_fss._dcf_keys(0, 8)[0], 8, 0)
    with native.activate(), pytest.raises(SharedMPCError, match="query is invalid"):
        key.compare_once(query)
    assert key.nbytes == 0


@pytest.mark.parametrize("failure, message", [
    ("flags", "evaluation failed"),
    ("length", "material is incomplete"),
    ("role", "domain is invalid"),
    ("width", "domain is invalid"),
])
def test_bad_key_retires_body(native, failure, message):
    body = bytearray(shared_compact_fss._dcf_keys(17, 8)[0])
    bits, party = 8, 0
    if failure == "flags":
        offset = shared_compact_fss._SEED_BYTES + shared_compact_fss._DCF_WORD.size - 1
        body[offset] = 4
    elif failure == "length":
        body.pop()
    elif failure == "role":
        party = 2
    else:
        bits = 11
    key = ArithmeticComparisons(bytes(body), bits, party)
    with native.activate(), pytest.raises(SharedMPCError, match=message):
        key.compare_once(np.array([0]))
    assert key.nbytes == 0


def test_bad_issuance_never_narrows_or_falls_back(native, monkeypatch):
    def unexpected(*args):
        pytest.fail("invalid input reached native issuance")

    monkeypatch.setattr(native, "_issue", unexpected)
    with native.activate():
        for points, bits in (([0], 0), ([0], 11), ([-1], 8), ([65536], 8), ([0.5], 8)):
            with pytest.raises(SharedMPCError, match="domain is invalid"):
                issue_arithmetic_comparisons(np.array(points), bits)
    for threads in (0, 9, True):
        with pytest.raises(SharedMPCError, match="threads"):
            NativeArithmeticExecutor(threads=threads)


def test_private_binding_bounds(native):
    binding = native._executor
    for indexes in (b"", b"\0", b"\0\0" * 257, b"\0\1"):
        with pytest.raises(ValueError, match="geometry|domain"):
            binding.issue(indexes, 8)
        with pytest.raises(ValueError, match="geometry|domain"):
            binding.evaluate(b"", 0, 8, indexes)
    key, _ = binding.issue(b"\0\0", 8)
    with pytest.raises(ValueError, match="party or key body length"):
        binding.evaluate(key, 2, 8, b"\0\0")
    with pytest.raises(ValueError, match="party or key body length"):
        binding.evaluate(key + key, 0, 8, b"\0\0")


def test_one_owner_cannot_evaluate_concurrently(native):
    body, _ = shared_compact_fss._dcf_keys(17, 8)
    key = ArithmeticComparisons(body, 8, 0)

    def compare():
        with native.activate():
            try:
                return int(key.compare_once(np.array([0]))[0])
            except SharedMPCError as exc:
                return str(exc)

    with ThreadPoolExecutor(max_workers=2) as threads:
        results = list(threads.map(lambda _: compare(), (0, 1)))
    assert results.count("compact arithmetic comparison material is incomplete") == 1
    assert sum(isinstance(value, int) for value in results) == 1
    assert key.nbytes == 0


@pytest.mark.asyncio
async def test_native_dealer_packet_and_online_exact_runtime(native, monkeypatch):
    values = np.array([-(1 << 62) + 1, -257, -256, -255, -1, 0, 255, 256, (1 << 62) - 1])
    values = np.concatenate((values, np.random.default_rng(7).integers(-(1 << 62) + 1, 1 << 62, 43)))

    def forbidden(*args):
        pytest.fail("compact execution fell back to Python")

    monkeypatch.setattr(shared_compact_fss, "_dcf_keys", forbidden)
    monkeypatch.setattr(shared_compact_fss, "_dcf_share", forbidden)
    with native.activate():
        prepared = _prepare(values.size, for_delivery=True)
    packets = packetize_wide_preparation(prepared)
    inventories = []
    for party, packet in enumerate(packets):
        packet.stage(prepared.admission.session_id, party)
        packet.prepare_offline()
        inventories.append(packet.take_inventory())
    assert all(inventory.remaining == 0 for inventory in prepared.inventories)
    parties = _parties(replace(prepared, inventories=tuple(inventories)), elements=1024)
    try:
        bodies = [party.preprocessing._direct["direct"]._comparison_table for party in parties]
        assert all(isinstance(body, ArithmeticComparisons) for body in bodies)
        shares = prepared.dealer.split(values, "input", scale=512)
        with native.activate():
            result = await _truncate(parties, shares, "direct", 8)
            np.testing.assert_array_equal(reconstruct(*result).view(np.int64), values // 256)
            assert all(output.scale == 2 for output in result)
            assert all(party.peer.stats.sent_frames == 1 for party in parties)
            assert all(body.nbytes == 0 for body in bodies)
            for party, share in zip(parties, shares, strict=True):
                with pytest.raises(SharedMPCError, match="unavailable or consumed"):
                    await party.truncate(share, "direct", bits=8, signed_bound=1 << 61)
        assert all(party.peer.state.status is SessionStatus.ABORTED for party in parties)
        assert all(party.preprocessing.remaining == 0 for party in parties)
    finally:
        for party in parties:
            await party.close()
