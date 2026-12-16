"""Generated 4+1+1 parity for one protected attention/O-plus-skip block.

The shared decoder supplies projected inputs and consumes the opened residual
tile via a test-only splice. Only head zero and the second O-plus-skip tile use
SEAL. The other tile, QKV, MLP and head remain clear. This does not qualify a
protected decoder request or trained weights. The separate OpenFHE Q54/K4
route has its own fixed profile and terminal-only opening.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import reduce
from inspect import getclosurevars
import os
from queue import SimpleQueue
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic
from pllm.runtime import ckks_diagonal_chain as chain, ckks_provider, ckks_reference as ckks


PHASES = ((4, 4), (1, 5), (1, 6))
TILE_SLOTS = chain.FEATURES * chain.POSITIONS * chain.ROWS
KV_ATOL = 1e-6  # Absolute tolerance for fresh SEAL encodings and additive appends.


def _fixture():
    rng = np.random.default_rng(259)
    q, k, v = rng.integers(-32, 33, (3, 6, chain.FEATURES)) / 128
    skip = rng.integers(-32, 33, (6, chain.INPUT_WIDTH)) / 128
    return q, k, v, skip


def _dense_block(q, k, v, skip, start, stop):
    """Causal dense reference for the declared approximation, without slot ops."""
    projection = 0.5 * np.eye(chain.FEATURES)
    for feature in range(chain.FEATURES):
        projection[feature, (feature + 1) % chain.FEATURES] = -0.25
    rows = []
    for end in range(start + 1, stop + 1):
        scores = (k[:end] - k[0]) @ q[end - 1] / np.sqrt(chain.FEATURES)
        if np.max(np.abs(scores)) > 2:
            pytest.fail("fixture scores exceed the polynomial domain", pytrace=False)
        root = np.polynomial.polynomial.polyval(scores / 2, chain.EXP_COEFFICIENTS)
        weights = root**2 * chain.ROW_SCALE / end
        denominator = weights.sum()
        if not 0 < denominator < 2:
            pytest.fail("fixture denominator exceeds the reciprocal domain", pytrace=False)
        gain = (1 - (1 - denominator) ** (2**chain.RECIPROCAL_ITERATIONS)) / denominator
        rows.append(projection @ (gain * (weights @ v[:end])) + skip[end - 1, chain.FEATURES:])
    return np.asarray(rows)


def _expected_slots(key, value, block, slots):
    """Map logical rows independently, including inactive slots and all copies."""
    copies, remainder = divmod(slots, TILE_SLOTS)
    if remainder or not copies:
        pytest.fail("fixture has incomplete CKKS slot tiles", pytrace=False)
    token_at = (np.arange(chain.POSITIONS)[:, None] + np.arange(chain.ROWS)) % chain.POSITIONS
    planes = []
    for history in (key, value):
        padded = np.zeros((chain.POSITIONS, chain.FEATURES))
        padded[:len(history)] = history
        planes.append(padded[token_at].transpose(2, 0, 1))
    output = np.zeros((chain.FEATURES, chain.POSITIONS, chain.ROWS))
    output[:, 0, :len(block)] = block.T
    return tuple(np.tile(plane.ravel(), copies) for plane in (*planes, output))


def _check(actual, expected, *, phase, name, atol):
    actual = np.asarray(actual)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        pytest.fail(f"phase {phase} {name}: invalid shape or nonfinite values", pytrace=False)
    if np.max(np.abs(actual - expected)) > atol:
        pytest.fail(f"phase {phase} {name}: absolute tolerance {atol:g} exceeded", pytrace=False)


def _check_phase(actual, expected, ordinal):
    for observed, reference, name, tolerance in zip(
        actual, expected,
        ("resident key", "resident value", "output block"),
        (KV_ATOL, KV_ATOL, chain.CONTEXT_CKKS_ATOL),
        strict=True,
    ):
        _check(observed, reference, phase=ordinal, name=name, atol=tolerance)


class _Slots(RoundedArithmetic):
    """CPU surrogate; no ciphertext, noise, modulus chain, or key custody."""

    encoder = SimpleNamespace(slot_count=lambda: TILE_SLOTS)

    def level(self, _):
        return 1  # Projection API check only; this surrogate does not track depth.

    def rotate(self, value, step):
        return np.roll(value, -step)

    def sum_products(self, pairs, *, rotations=()):
        product = reduce(self.add, (self.multiply(left, right) for left, right in pairs))
        return ckks.sum_rotated(self, product, rotations)


def _fixed_slots():
    arithmetic = _Slots(40)
    key = value = np.zeros(TILE_SLOTS)
    anchor = None

    def run(ordinal, q, k, v, skip):
        nonlocal anchor, key, value
        if ordinal == 0:
            anchor = arithmetic.encode(chain.pack_attention_anchor(k[0], TILE_SLOTS))
        query, new_key, new_value = chain.pack_attention_operands(
            q, k, v, chain.FEATURES**-0.5,
            ordinal=ordinal, slots=TILE_SLOTS, resident=True, shapes=PHASES,
        )
        key = arithmetic.add(key, arithmetic.encode(new_key))
        value = arithmetic.add(value, arithmetic.encode(new_value))
        projection = chain.evaluate(
            arithmetic, arithmetic.encode(query), arithmetic.add(key, -anchor), value,
            ordinal=ordinal, projected=True, shapes=PHASES,
        )
        residual = chain.pack_diagonal_zero(skip[:, chain.FEATURES:], TILE_SLOTS)
        output = arithmetic.add(projection, arithmetic.encode(residual))
        result = output.reshape(chain.FEATURES, chain.POSITIONS, chain.ROWS)[:, 0, :len(q)].T
        return (key, value, output), result

    return run


@pytest.mark.parametrize("fault", ["resident key", "resident value", "output block"])
def test_fixed_slot_decoder_state_parity(fault):
    q, k, v, skip = _fixture()
    run = _fixed_slots()
    for ordinal, (rows, stop) in enumerate(PHASES):
        start = stop - rows
        actual, _ = run(ordinal, q[start:stop], k[start:stop], v[start:stop], skip[start:stop])
        block = _dense_block(q, k, v, skip, start, stop)
        expected = _expected_slots(k[:stop], v[:stop], block, TILE_SLOTS)
        _check_phase(actual, expected, ordinal)

        if ordinal == 2:
            # Corrupt a retained old row while preserving the valid terminal
            # output, or corrupt the terminal while preserving both KV owners.
            index = ("resident key", "resident value", "output block").index(fault)
            corrupted = list(actual)
            corrupted[index] = corrupted[index].copy()
            corrupted[index][0] += 1 / 16
            with pytest.raises(pytest.fail.Exception, match=f"phase 2 {fault}: absolute tolerance"):
                _check_phase(corrupted, expected, ordinal)


@pytest.fixture
def decoder(tmp_path):
    from safetensors.numpy import load_file, save_file
    from pllm.runtime.tiny_llama import create_tiny_llama_checkpoint
    from test_decoder_continuation import bound_checkpoint, runtime_for

    root = create_tiny_llama_checkpoint(
        tmp_path / "generated", hidden_size=chain.INPUT_WIDTH, intermediate_size=192,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=chain.FEATURES,
    )
    # Bound the generated scores within the fixed polynomial profile.
    path = root / "model.safetensors"
    tensors = load_file(path)
    tensors["model.layers.0.input_layernorm.weight"] *= 0.25
    save_file(tensors, path, metadata={"format": "pt"})
    engine, compiled, _, _ = bound_checkpoint(root, bound=6)
    return lambda: runtime_for(compiled, engine)[0]


def _splice(runtime, project):
    """Use semantic operator inputs, not model-specific operation IDs."""
    local = runtime._local
    trace = {}

    def observe(operation, values, *args, **kwargs):
        result = local(operation, values, *args, **kwargs)
        kind = operation["operator"]
        inputs = operation["inputs"]
        if kind == "attention_scores":
            trace.clear()
            trace["query"] = values[inputs[0]][0, 0]
            trace["key"] = values[inputs[1]][0, 0]
        elif kind == "attention_values":
            trace["value"] = values[inputs[1]][0, 0]
            trace["context"] = result[0, 0]
        elif kind == "residual_add":
            if "block" not in trace:
                trace["skip"] = values[inputs[0]]
                trace["block"] = project(trace)
                result[:, chain.FEATURES:] = trace["block"]
            else:
                trace["layer"] = result.copy()
        return result

    runtime._local = observe
    return trace


def _decoder_parity(decoder, run, slots):
    ids = [23, 4, 9, 12, 42, 7]
    candidate = decoder()
    opened_blocks = []

    def clear(trace):
        # The ordinary causal softmax and weighted values are independent of
        # the CKKS polynomial, diagonal packing and reciprocal implementation.
        head = trace["context"]
        return trace["skip"][:, chain.FEATURES:] + 0.5 * head - 0.25 * np.roll(head, -1, axis=1)

    def protected(trace):
        for name in ("query", "skip"):
            _check(trace[name], reference[name][-rows:], phase=ordinal, name=name, atol=KV_ATOL)
        state, block = run(
            ordinal, trace["query"], trace["key"][-rows:], trace["value"][-rows:], trace["skip"],
        )
        key, value = cache.key[:, 0], cache.value[:, 0]
        polynomial = _dense_block(reference["query"], key, value, reference["skip"], stop - rows, stop)
        target = reference["block"][-rows:]
        _check(polynomial, target, phase=ordinal, name="dense approximation", atol=chain.CONTEXT_CKKS_ATOL)
        _check_phase(state, _expected_slots(key, value, polynomial, slots), ordinal)
        _check(block, target, phase=ordinal, name="client output", atol=chain.CONTEXT_CKKS_ATOL)
        opened_blocks.append(block.copy())
        return block

    actual = _splice(candidate, protected)
    for ordinal, (rows, stop) in enumerate(PHASES):
        fresh = decoder()
        reference = _splice(fresh, clear)
        expected = fresh.prepare_ids(ids[:stop])[1]
        cache, = fresh.snapshot().caches
        if ordinal == 0:
            logits = candidate.prepare_ids(ids[:stop])[1]
        else:
            logits = candidate.decode_step(ids[stop - 1], candidate.caches)[0]
        current, = candidate.snapshot().caches
        for name in ("key", "value"):
            _check(getattr(current, name), getattr(cache, name), phase=ordinal, name=name, atol=KV_ATOL)
        # A small, valid CKKS error can cross a W8A8 rounding boundary. Check
        # the downstream computation bit-for-bit on the same opened inputs,
        # then compare final logits independently against the dense reference.
        replay = decoder()
        tail = _splice(replay, lambda _: np.concatenate(opened_blocks))
        replay_logits = replay.prepare_ids(ids[:stop])[1]
        _check(actual["layer"], tail["layer"][-rows:], phase=ordinal, name="layer replay", atol=0)
        _check(logits, replay_logits, phase=ordinal, name="logit replay", atol=0)
        _check(logits, expected, phase=ordinal, name="logits", atol=chain.CONTEXT_CKKS_ATOL)
        assert np.argmax(logits) == np.argmax(expected)


def test_shared_decoder_fixed_slots(decoder):
    _decoder_parity(decoder, _fixed_slots(), TILE_SLOTS)


@pytest.mark.he
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("PLLM_RUN_ENCRYPTED_DECODER_PARITY") != "1",
    reason="opt in to the native SEAL attention allocation",
)
def test_seal_encrypted_decoder_state_parity(monkeypatch, tmp_path, decoder):
    import _sealapi_cpp as seal
    from pllm import _native

    # The shipped SEAL provider admits only 4+1. Extend its public geometry in
    # this process only, including defaults bound when the module was imported.
    evaluate = chain.evaluate
    pack = chain.pack_attention_operands
    monkeypatch.setattr(chain, "SHAPES", PHASES)
    monkeypatch.setattr(chain, "evaluate", lambda *a, **kw: evaluate(*a, **kw, shapes=PHASES))
    monkeypatch.setattr(
        chain, "pack_attention_operands", lambda *a, **kw: pack(*a, **kw, shapes=PHASES),
    )

    snapshots = SimpleQueue()
    provider_evaluate = ckks.Provider.evaluate

    def observe_resident(receiver, frame, operation):
        ordinal = receiver.next_ordinal
        reply = provider_evaluate(receiver, frame, operation)
        # Test-only observer of the actual raw pair, before anchor subtraction.
        # Hand over ciphertext handles only, without changing the wire reply.
        pair = getclosurevars(operation).nonlocals["resident_pair"]
        snapshots.put((ordinal, pair))
        return reply

    monkeypatch.setattr(ckks.Provider, "evaluate", observe_resident)
    provider_dir = tmp_path / "provider"
    provider_dir.mkdir()

    client_sock, provider_sock = socket.socketpair()

    def serve():
        with provider_sock:
            ckks_provider._serve(provider_sock, provider_dir)

    with ThreadPoolExecutor(max_workers=1) as executor, client_sock, provider_sock:
        served = executor.submit(serve)
        try:
            client, connection = ckks_provider.open_session(
                seal, _native, tmp_path, operator=ckks_provider.RESIDUAL_RESIDENT_ATTENTION,
                width=chain.POSITIONS, queries=len(PHASES), binding=b"decoder-state-parity".ljust(32),
                connect=lambda: client_sock,
            )
            try:
                _verify_seal_phases(client, connection, snapshots, decoder, monkeypatch)
            finally:
                connection.close()
                client.retire()
        except BaseException:
            client_sock.close()
            served.result()  # If the provider failed, surface its error.
            raise
        served.result()
    assert snapshots.empty()


def _verify_seal_phases(client, connection, snapshots, decoder, monkeypatch):
    engine = chain.EncryptedDiagonalAttention(client, connection, resident_cache=True)
    slots = client.encoder.slot_count()
    decryptor = client.decryptor  # Retained only for the generated-fixture audit.
    receive = client.receive
    opened = []

    def capture_output(frame, output_depth):
        decoded = receive(frame, output_depth)
        opened.append(decoded)
        return decoded

    monkeypatch.setattr(client, "receive", capture_output)

    def run(ordinal, q, k, v, skip):
        result = engine.context(q, k, v, chain.FEATURES**-0.5, residual_input=skip)
        cache_ordinal, pair = snapshots.get_nowait()
        assert cache_ordinal == ordinal
        assert engine.cache_remaining_levels == [chain.OUTPUT_DEPTH] * 2
        assert engine.output_state == {"remaining_levels": 0, "scale": float(2**40)}
        assert len(opened) == 1

        # Outside the evaluator and wire protocol, using only the fixture's key.
        state = []
        for ciphertext in pair:
            assert ciphertext.size() == 2
            assert ciphertext.scale == 2**40
            assert ciphertext.parms_id() == client.context.first_parms_id()
            plain = client.seal.Plaintext()
            decryptor.decrypt(ciphertext, plain)
            state.append(client.encoder.decode_double(plain))
        del pair, ciphertext  # Release audit handles before staging the next append.
        return (*state, opened.pop()), result

    _decoder_parity(decoder, run, slots)
