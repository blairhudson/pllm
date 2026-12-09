"""Numerical regressions for the bounded encrypted operator experiments."""
import json
from multiprocessing import Pipe
from unittest.mock import Mock

import numpy as np
import pytest

from pllm import _native


def test_interleaved_ckks_layout_uses_distinct_key_and_value_tiles():
    plan = json.loads(_native.ckks_interleaved_cache_layout(8, 2, 2, 5))
    assert plan["output_slots"] == [[0, 4], [2, 6]]
    assert plan["tokens"][3]["key"] == [[[1, 1], [1, 5]], [[1, 3], [1, 7]]]
    assert plan["tokens"][3]["value"] == [[[1, 1], [0, 5]], [[1, 3], [0, 7]]]
    assert plan["tokens"][4]["key"] == [[[2, 0], [2, 4]], [[2, 2], [2, 6]]]
    assert plan["tokens"][4]["value"] == [[[2, 0], [3, 4]], [[2, 2], [3, 6]]]
    assert all(op["retain_parent"] for op in plan["tokens"][3]["append"])
    assert not any(op["retain_parent"] for op in plan["tokens"][4]["append"])
    with pytest.raises(ValueError, match="geometry bound"):
        _native.ckks_interleaved_cache_layout(64, 2, 2, 5)


def test_encrypted_kv_append_and_attention_across_both_boundaries():
    pytest.importorskip("_sealapi_cpp")
    from examples.benchmarks.encrypted_interleaved_cache import benchmark

    report = benchmark()
    assert report["ciphertexts_before_append"] == {"key": 2, "value": 2}
    assert report["ciphertexts_after_append"] == {"key": 3, "value": 4}
    assert report["max_abs_ckks_error"] < 1e-5
    assert report["max_abs_softmax_error"] < 0.005
    assert report["remaining_depth"] == 0


def test_encrypted_affine_lookup_checks_every_cell_and_masks_unused_slots():
    pytest.importorskip("_sealapi_cpp")
    from examples.benchmarks.encrypted_affine_lookup import benchmark

    report = benchmark()
    assert report["checked_outputs"] == 48
    assert report["checked_zero_slots"] == report["degree"] - 48
    assert report["final_noise_budget_bits"] > 0
    assert report["max_abs_reciprocal_error"] < 0.01


def test_encrypted_denominator_selects_across_cell_boundaries():
    pytest.importorskip("_sealapi_cpp")
    from examples.benchmarks.encrypted_affine_lookup import benchmark_encrypted_denominator

    report = benchmark_encrypted_denominator()
    assert report["checked_outputs"] == 23
    assert report["checked_zero_slots"] == report["degree"] - 23
    assert report["final_noise_budget_bits"] > 0
    assert report["max_abs_reciprocal_error"] < 0.031


@pytest.mark.parametrize(
    "frame, error",
    [
        pytest.param(b"\x01" + b"\0" * 3, ValueError, id="short-legacy-lane"),
        pytest.param(b"\x01" + b"\0" * 7, ValueError, id="short-uint64-lane"),
        pytest.param(b"\0" * 17, OSError, id="oversized"),
        pytest.param(b"\x01" + b"\0" * 7 + b"\x02" + b"\0" * 7, None, id="exact"),
    ],
)
def test_bfv_reciprocal_requires_exact_provider_share_frame(monkeypatch, frame, error):
    from examples.benchmarks import qwen_bfv_reciprocal_shares as reciprocal

    denominators = [1, 1]
    slots = [slot + 1 for slot in reciprocal.reciprocal_slots(len(denominators))]
    decoded = np.zeros(reciprocal.DEGREE, dtype=np.uint64)
    decoded[slots] = [1023, 1022] if error is None else [1023, 1023]
    seal, decryptor, encoder, connection = Mock(), Mock(), Mock(), Mock()
    decryptor.invariant_noise_budget.return_value = 1
    encoder.decode_uint64.return_value = decoded
    connection.poll.return_value = True
    connection.recv.return_value = (b"masked", 0.0)
    monkeypatch.setattr(reciprocal, "_load_with_context", Mock())

    oracle, sender = Pipe(duplex=False)
    with oracle, sender:
        sender.send_bytes(frame)
        args = seal, decryptor, encoder, None, connection, oracle, denominators, lambda _: b"bit"
        if error is None:
            assert reciprocal._check_phase(*args)["oracle_share_bytes"] == 16
        elif error is ValueError:
            with pytest.raises(ValueError, match="invalid BFV reciprocal oracle share frame length"):
                reciprocal._check_phase(*args)
        else:
            with pytest.raises(OSError, match="bad message length"):
                reciprocal._check_phase(*args)


def test_nexus_softmax_keeps_logit_spread_and_excludes_padding():
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm.runtime.encrypted_attention import _ckks_rows

    rows = [np.array([0., -1., -3.]), np.array([4., -12., -100.]), np.zeros(8)]
    results = _ckks_rows(seal, rows, "repeated_squaring", b"\0" * 32)
    for row, actual in zip(rows, results, strict=True):
        expected = np.exp(row - row.max())
        np.testing.assert_allclose(actual, expected / expected.sum(), atol=0.001)


def test_ckks_diagonal_attention_matches_dense_at_full_and_partial_prefixes(tmp_path):
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm.runtime import ckks_provider
    from pllm.runtime.ckks_diagonal_attention import FEATURES, POSITIONS, QUERIES, SLOTS, DiagonalAttention

    client, provider = ckks_provider.open_session(
        seal, _native, tmp_path, operator=ckks_provider.DIAGONAL_ATTENTION,
        width=SLOTS, queries=QUERIES, binding=b"\0" * 32,
    )
    rng = np.random.default_rng(1)
    try:
        attention = DiagonalAttention(client, provider)
        for rows, prefix in ((3, 3), (1, POSITIONS)):
            query = rng.uniform(-1, 1, (rows, FEATURES))
            key, value = rng.uniform(-1, 1, (2, prefix, FEATURES))
            scale = 1 / np.sqrt(FEATURES)
            expected_scores = np.zeros((POSITIONS, POSITIONS))
            expected_scores[:rows, :prefix] = query @ key.T * scale
            np.testing.assert_allclose(attention.scores(query, key, scale), expected_scores, atol=1e-5, rtol=0)
            weights = rng.uniform(0, 1, (rows, prefix))
            weights /= weights.sum(axis=1, keepdims=True)
            expected_values = np.zeros((POSITIONS, FEATURES))
            expected_values[:rows] = weights @ value
            np.testing.assert_allclose(attention.values(weights, value), expected_values, atol=1e-5, rtol=0)
        assert attention.operation_counts["rotations"] == 22
        assert attention.operation_counts["rescales"] == QUERIES
    finally:
        client.retire()
        provider.close()
    assert provider.process.returncode == 0


@pytest.mark.parametrize("recipe", ["thor", "nexus", "resident"])
def test_ckks_diagonal_chain_preserves_causal_context_through_decode(tmp_path, recipe, monkeypatch):
    seal = pytest.importorskip("_sealapi_cpp")
    from pllm.runtime import ckks_provider
    from pllm.runtime.ckks_diagonal_attention import FEATURES, POSITIONS
    from pllm.runtime.ckks_diagonal_chain import (
        CONTEXT_CKKS_ATOL,
        EXP_COEFFICIENTS,
        NEXUS_RECIPROCAL_ITERATIONS,
        NEXUS_ROW_SCALE,
        OUTPUT_DEPTH,
        RECIPROCAL_ITERATIONS,
        ROW_SCALE,
        ROWS,
        SHAPES,
        EncryptedDiagonalAttention,
    )
    from pllm.runtime.ckks_softmax import NEXUS_DENOMINATOR

    operator = {
        "thor": ckks_provider.ENCRYPTED_DIAGONAL_ATTENTION,
        "nexus": ckks_provider.NEXUS_DIAGONAL_ATTENTION,
        "resident": ckks_provider.RESIDENT_DIAGONAL_ATTENTION,
    }[recipe]
    nexus, resident = recipe == "nexus", recipe == "resident"
    client, provider = ckks_provider.open_session(
        seal, _native, tmp_path, operator=operator,
        width=POSITIONS, queries=len(SHAPES), binding=b"\0" * 32,
    )
    decoded = []
    receive = client.receive

    def capture_reply(frame, depth):
        assert depth == OUTPUT_DEPTH
        slots = receive(frame, depth)
        decoded.append(np.asarray(slots).reshape(-1, FEATURES, POSITIONS, ROWS))
        return slots

    monkeypatch.setattr(client, "receive", capture_reply)
    rng = np.random.default_rng(1)
    key, value = rng.uniform(-0.45, 0.45, (2, 5, FEATURES))
    if resident:
        # Raw padding minus a large anchor would put inactive scores
        # outside the exponential's domain. Valid relative scores are unchanged.
        key[:, 0] -= 512
    try:
        attention = EncryptedDiagonalAttention(client, provider, nexus=nexus, resident_cache=resident)
        for rows, prefix in SHAPES:
            query = rng.uniform(-0.45, 0.45, (rows, FEATURES))
            if resident:
                query[:, 0] = 0.5
            scale = 1 / np.sqrt(FEATURES)
            scores = query @ (key[:prefix] - key[0]).T * scale
            active = np.arange(prefix - rows + 1, prefix + 1)
            valid = np.arange(prefix)[None, :] < active[:, None]
            weights = np.where(valid, np.exp(scores), 0)
            weights /= weights.sum(axis=1, keepdims=True)
            if nexus:
                exponential = (1 + scores / NEXUS_DENOMINATOR) ** NEXUS_DENOMINATOR
                row_scale, iterations = NEXUS_ROW_SCALE, NEXUS_RECIPROCAL_ITERATIONS
            else:
                exponential = np.polynomial.polynomial.polyval(scores / 2, EXP_COEFFICIENTS)**2
                row_scale, iterations = ROW_SCALE, RECIPROCAL_ITERATIONS
            scaled = np.where(valid, exponential * row_scale / active[:, None], 0)
            denominator = scaled.sum(axis=1)
            inverse = (1 - (1 - denominator)**(2**iterations)) / denominator
            expected = (scaled @ value[:prefix]) * inverse[:, None]
            np.testing.assert_allclose(expected, weights @ value[:prefix], atol=2e-5 if nexus else 1e-6, rtol=0)
            first = prefix - rows if resident else 0
            np.testing.assert_allclose(
                attention.context(query, key[first:prefix], value[first:prefix], scale),
                # Synthetic V reaches ±0.45; repeated squaring amplifies
                # ciphertext noise before the contraction into these values.
                expected, atol=1e-4 if nexus else CONTEXT_CKKS_ATOL, rtol=0,
            )
            assert len(decoded) == client.next_ordinal
            # Circular reduction crosses diagonal/feature boundaries. Only
            # diagonal zero and live query rows may survive the evaluator mask.
            packed = np.zeros((FEATURES, POSITIONS, ROWS))
            packed[:, 0, :rows] = expected.T
            np.testing.assert_allclose(decoded[-1], np.broadcast_to(packed, decoded[-1].shape), atol=0.003, rtol=0)
            np.testing.assert_allclose(decoded[-1][:, :, 1:, :], 0, atol=1e-6, rtol=0)
            np.testing.assert_allclose(decoded[-1][:, :, 0, rows:], 0, atol=1e-6, rtol=0)
            if resident:
                entry_level = client.context.first_context_data().chain_index()
                assert attention.cache_remaining_levels == [entry_level, entry_level]
        assert client.next_ordinal == len(SHAPES)
        assert not client.alive and client.decryptor is None
        assert attention.operation_counts["rotations"] == 56
        if resident:
            # 40 per attention, two anchor shifts, two cache additions.
            assert attention.operation_counts["ciphertext_additions"] == 84
    finally:
        client.retire()
        provider.close()
    assert provider.process.returncode == 0
