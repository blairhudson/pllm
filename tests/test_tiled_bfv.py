from __future__ import annotations

import importlib.util
import threading
from unittest.mock import Mock

import msgpack
import numpy as np
import pytest

from pllm.runtime.tiled_bfv import (
    TiledBFVClient,
    TiledBFVError,
    TiledBFVServer,
    _pack,
    handoff_bfv_slots_to_shares,
    import_tenseal,
    mask_bfv_slots_to_shares,
)


pytestmark = [
    pytest.mark.he,
    pytest.mark.skipif(
        importlib.util.find_spec("tenseal") is None,
        reason="TenSEAL test wheel unavailable",
    ),
]
MODULUS = 65537


@pytest.fixture(scope="module")
def dense_client() -> TiledBFVClient:
    return TiledBFVClient(11, 9, plain_modulus=MODULUS, threads=1)


def test_random_w4_and_w8_exact_parity_and_grouping(
    dense_client: TiledBFVClient,
) -> None:
    rng = np.random.default_rng(6107)
    masks = rng.integers(0, MODULUS, size=(7, 11), dtype=np.int64)
    payloads = dense_client.encrypt_many(masks)
    group_sizes = dense_client.group_sizes(len(masks))

    assert dense_client.capacity == 4
    assert group_sizes == [4, 3]
    assert len(payloads) == 2

    for low, high in [(-8, 8), (-128, 128)]:
        weight = rng.integers(low, high, size=(9, 11), dtype=np.int16)
        server = TiledBFVServer(dense_client.public_context, weight, threads=1)
        responses = server.evaluate_many(payloads)
        clear = dense_client.decrypt_many(responses, group_sizes)
        expected = (masks % MODULUS @ (weight.astype(np.int64) % MODULUS).T) % MODULUS
        np.testing.assert_array_equal(clear, expected)
        assert len(responses) == len(group_sizes)


def test_largest_configured_w8_modulus_is_exact() -> None:
    modulus = 1_073_692_673
    rng = np.random.default_rng(6207)
    weight = rng.integers(-127, 128, size=(5, 7), dtype=np.int16).astype(np.int8)
    masks = rng.integers(0, modulus, size=(4, 7), dtype=np.int64)
    client = TiledBFVClient(7, 5, plain_modulus=modulus)
    server = TiledBFVServer(client.public_context, weight)

    actual = client.decrypt_many(server.evaluate_many(client.encrypt_many(masks)), [4])
    expected = (masks @ weight.astype(np.int64).T) % modulus
    assert np.array_equal(actual, expected)


def test_ciphertext_conversion_keeps_separate_fresh_output_shares(dense_client):
    weight = (np.arange(99, dtype=np.int16).reshape(9, 11) % 15 - 7).astype(np.int8)
    activation = np.arange(-38, 39, dtype=np.int8).reshape(7, 11)
    server = TiledBFVServer(dense_client.public_context, weight)
    payloads = dense_client.encrypt_many(activation)
    group_sizes = dense_client.group_sizes(len(activation))
    expected = activation @ weight.astype(np.int64).T % MODULUS

    responses, provider_share = server.evaluate_to_shares(payloads)
    client_share = dense_client.decrypt_many(responses, group_sizes)
    np.testing.assert_array_equal((client_share + provider_share) % MODULUS, expected)
    assert not np.array_equal(client_share, expected)

    fresh_responses, fresh_provider_share = server.evaluate_to_shares(payloads)
    fresh_client_share = dense_client.decrypt_many(fresh_responses, group_sizes)
    np.testing.assert_array_equal((fresh_client_share + fresh_provider_share) % MODULUS, expected)
    assert not np.array_equal(fresh_provider_share, provider_share)


def test_sparse_slot_share_masks_full_ciphertext_in_layout_order(dense_client, monkeypatch):
    client = dense_client
    seal, slot_count = client.seal, client.slot_count
    plain, ciphertext = seal.Plaintext(), seal.Ciphertext()
    original = np.arange(slot_count, dtype=np.int64)
    mask = ((23 * original + 1) % MODULUS).astype(np.uint32)
    client.encoder.encode(original.tolist(), plain)
    client._encryptor.encrypt_symmetric(plain, ciphertext)
    evaluator = seal.Evaluator(client.context)
    calls = []

    def sample(modulus, shape):
        calls.append((modulus, shape))
        return mask

    monkeypatch.setattr("pllm.runtime.tiled_bfv.uniform_residues", sample)
    for invalid in ([], [0, 0], [slot_count], [-1], [True]):
        with pytest.raises(TiledBFVError, match="distinct in-range"):
            mask_bfv_slots_to_shares(seal, client.context, evaluator, client.encoder, ciphertext, invalid)
    with pytest.raises(TiledBFVError, match="parameters"):
        mask_bfv_slots_to_shares(
            seal, client.context, evaluator, client.encoder, seal.Ciphertext(), [0],
        )
    assert calls == []

    # Nonmonotonic selection spanning both BFV rows, with nonzero unreleased slots.
    live = [slot_count - 1, 0, client.row_size]
    provider = mask_bfv_slots_to_shares(seal, client.context, evaluator, client.encoder, ciphertext, live)
    assert calls == [(MODULUS, (slot_count,))]
    client._decryptor.decrypt(ciphertext, plain)
    actual = np.asarray(client.encoder.decode_uint64(plain), dtype=np.int64)
    np.testing.assert_array_equal(actual, (original - mask) % MODULUS)
    np.testing.assert_array_equal(provider, mask[live])
    np.testing.assert_array_equal((actual[live] + provider) % MODULUS, original[live])


def test_guarded_handoff_rotates_both_rows_then_masks_every_slot(monkeypatch):
    client = TiledBFVClient(11, 9, plain_modulus=MODULUS, guarded_handoff=True)
    server = TiledBFVServer(client.public_context, np.ones((9, 11), dtype=np.int8))
    seal, slots, row = client.seal, client.slot_count, client.row_size
    plain, ciphertext = seal.Plaintext(), seal.Ciphertext()
    values = np.arange(slots, dtype=np.int64)
    mask = ((23 * values + 1) % MODULUS).astype(np.uint32)
    client.encoder.encode(values.tolist(), plain)
    client._encryptor.encrypt_symmetric(plain, ciphertext)
    calls = []

    def sample(modulus, shape):
        calls.append((modulus, shape))
        return mask

    monkeypatch.setattr("pllm.runtime.tiled_bfv.uniform_residues", sample)

    def handoff(source, destination, galois=server.galois_keys):
        return handoff_bfv_slots_to_shares(
            seal, server.context, server.evaluator, server.encoder, ciphertext,
            source, destination, galois=galois,
        )

    with pytest.raises(TiledBFVError, match="cannot wrap"):
        handoff([row - 1], [row])
    with pytest.raises(TiledBFVError, match="does not match"):
        handoff([row + 2, 5, 0], [6, row + 3, 1])
    with pytest.raises(TiledBFVError, match="missing guarded BFV rotation key"):
        handoff([0], [1], seal.GaloisKeys())
    assert calls == []

    source, destination = [row + 2, 5, 0], [row + 3, 6, 1]
    shifted, provider = handoff(source, destination)
    assert calls == [(MODULUS, (slots,))]
    client._decryptor.decrypt(shifted, plain)
    decoded = np.asarray(client.encoder.decode_uint64(plain), dtype=np.int64)
    rotated = np.roll(values.reshape(2, row), 1, axis=1).ravel()
    np.testing.assert_array_equal(decoded, (rotated - mask) % MODULUS)
    np.testing.assert_array_equal((decoded[destination] + provider) % MODULUS, values[source])
    client._decryptor.decrypt(ciphertext, plain)
    np.testing.assert_array_equal(client.encoder.decode_uint64(plain), values)


def test_guarded_decoder_rejects_legacy_response_before_loading_ciphertext(dense_client, monkeypatch):
    response = _pack(
        "response",
        input_width=dense_client.input_width,
        output_width=dense_client.output_width,
        streams=1,
        output_tiles=dense_client.output_tiles,
        ciphertexts=[b"unused"],
    )
    load_ciphertext = Mock()
    monkeypatch.setattr("pllm.runtime.tiled_bfv._load_with_context", load_ciphertext)

    with pytest.raises(TiledBFVError, match="invalid envelope kind, expected guarded-share-response"):
        dense_client.decrypt_many([response], [1], guarded_handoff=True)
    load_ciphertext.assert_not_called()


def test_public_server_context_has_no_secret_key(
    dense_client: TiledBFVClient,
) -> None:
    weight = np.ones((9, 11), dtype=np.int8)
    server = TiledBFVServer(dense_client.public_context, weight, threads=1)
    envelope = msgpack.unpackb(dense_client.public_context, raw=False)

    assert not server.has_secret_key
    assert "secret_key" not in envelope
    assert "public_key" not in envelope
    assert not hasattr(server, "_secret_key")
    seal = import_tenseal()
    with pytest.raises(ValueError, match="secret key is not valid"):
        seal.Decryptor(server.context, seal.SecretKey())


def test_server_honors_cooperative_cancellation(dense_client: TiledBFVClient) -> None:
    event = threading.Event()
    event.set()
    payloads = dense_client.encrypt_many(np.ones((1, 11), dtype=np.int64))
    server = TiledBFVServer(
        dense_client.public_context, np.ones((9, 11), dtype=np.int8), threads=1
    )

    with pytest.raises(TiledBFVError, match="cancelled"):
        server.evaluate_many(payloads, cancel_event=event)


def test_both_matrix_dimensions_are_tiled_and_match_modular_cleartext() -> None:
    width = 2051
    client = TiledBFVClient(width, width, plain_modulus=MODULUS, threads=1)
    assert client.input_tile_width < width
    assert client.output_tile_width < width
    assert client.segment_width == 2048
    assert client.input_tiles > 1
    assert client.output_tiles > 1

    rng = np.random.default_rng(8172)
    masks = rng.integers(0, MODULUS, size=(1, width), dtype=np.int64)
    weight = rng.integers(-8, 8, size=(width, width), dtype=np.int16).astype(np.int8)

    server = TiledBFVServer(client.public_context, weight, threads=1)
    responses = server.evaluate_many(client.encrypt_many(masks))
    clear = client.decrypt_many(responses, [1])
    expected = (masks @ (weight.astype(np.int64) % MODULUS).T) % MODULUS
    np.testing.assert_array_equal(clear, expected)


def test_context_is_reused_across_stage_shapes(dense_client: TiledBFVClient) -> None:
    reshaped = dense_client.for_shape(7, 5)
    assert reshaped.public_context is dense_client.public_context

    masks = np.arange(14, dtype=np.int64).reshape(2, 7)
    weight = np.arange(35, dtype=np.int16).reshape(5, 7) % 15 - 7
    responses = TiledBFVServer(reshaped.public_context, weight, threads=1).evaluate_many(
        reshaped.encrypt_many(masks)
    )
    actual = reshaped.decrypt_many(responses, reshaped.group_sizes(len(masks)))
    expected = (masks @ weight.astype(np.int64).T) % MODULUS
    np.testing.assert_array_equal(actual, expected)


def test_malformed_and_mismatched_dimensions_are_rejected(
    dense_client: TiledBFVClient,
) -> None:
    server = TiledBFVServer(dense_client.public_context, np.ones((9, 11), dtype=np.int8), threads=1)
    payload = dense_client.encrypt_many(np.ones((1, 11), dtype=np.int64))[0]
    envelope = msgpack.unpackb(payload, raw=False)
    envelope["input_width"] += 1
    malformed = msgpack.packb(envelope, use_bin_type=True)

    with pytest.raises(TiledBFVError, match="dimensions"):
        server.evaluate_many([malformed])
    other_server = TiledBFVServer(
        dense_client.public_context, np.ones((9, 12), dtype=np.int8), threads=1
    )
    with pytest.raises(TiledBFVError, match="dimensions"):
        other_server.evaluate_many([payload])
    with pytest.raises(TiledBFVError, match="signed W8"):
        TiledBFVServer(
            dense_client.public_context, np.full((9, 11), 128, dtype=np.int16), threads=1
        )
