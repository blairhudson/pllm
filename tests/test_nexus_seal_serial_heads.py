"""Generated CPU checks of the proposed NEXUS dispatch, without SEAL or Qwen."""
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from examples.benchmarks import nexus_seal_serial_heads as serial
from pllm.runtime import ckks_diagonal_chain as chain, ckks_provider, ckks_reference as ckks


SLOTS = 16_384
INPUT_BYTES = SLOTS * 8
SESSION = b"s" * 32
BINDING = b"b" * 32


class Cipher:
    """Clear slot stand-in; input and terminal metadata are synthetic."""

    scale = float(2**40)

    def __init__(self, slots=None, *, level=0):
        self.slots, self.level = slots, level

    def size(self):
        return 2

    def parms_id(self):
        return self.level


class Slots:
    def __init__(self):
        self.encoder = SimpleNamespace(slot_count=lambda: SLOTS)
        self.rotations = []

    @staticmethod
    def add(x, y):
        return Cipher(x.slots + (y.slots if isinstance(y, Cipher) else y))

    add_plain = add

    @staticmethod
    def multiply(x, y):
        return Cipher(x.slots * (y.slots if isinstance(y, Cipher) else y))

    multiply_plain = multiply
    negate = staticmethod(lambda x: Cipher(-x.slots))

    def rotate(self, x, steps):
        self.rotations.append(steps)
        return Cipher(np.roll(x.slots, -steps))

    def sum_products(self, pairs, *, rotations):
        (x, y), = pairs
        return ckks.sum_rotated(self, self.multiply(x, y), rotations)


@pytest.fixture
def session(monkeypatch, tmp_path):
    parameters = {"degree": 32768, "depth": 14, "ciphertext_frame_bytes": INPUT_BYTES}
    context = SimpleNamespace(
        first_parms_id=lambda: 14,
        get_context_data=lambda level: SimpleNamespace(
            chain_index=lambda: level, parms=lambda: SimpleNamespace(coeff_modulus=lambda: [None]),
        ),
        key_context_data=lambda: SimpleNamespace(
            parms=lambda: SimpleNamespace(poly_modulus_degree=lambda: parameters["degree"]),
        ),
    )
    seal = SimpleNamespace(
        CKKSEncoder=lambda _: SimpleNamespace(slot_count=lambda: SLOTS, decode_double=lambda plain: plain.slots),
        Encryptor=lambda *_: object(),
        Decryptor=lambda *_: SimpleNamespace(decrypt=lambda cipher, plain: setattr(plain, "slots", cipher.slots)),
        Ciphertext=Cipher,
        Plaintext=SimpleNamespace,
    )
    arithmetic = Slots()
    monkeypatch.setattr(ckks, "Arithmetic", lambda *_: arithmetic)
    inputs, encrypted = [], []

    def load(cipher, _, frame, path, capacity):
        assert len(frame) == capacity
        cipher.slots = np.frombuffer(frame, dtype="<f8", count=SLOTS).copy()
        if path.name == "request":
            cipher.level = 14
            inputs.append(weakref.ref(cipher))
        return cipher

    def save(cipher, _, capacity):
        data = cipher.slots.astype("<f8").tobytes()
        return data.ljust(capacity, b"\0")

    def encrypt(client, values):
        encrypted.append(len(values))
        assert client.alive
        return np.asarray(values, dtype="<f8").tobytes()

    monkeypatch.setattr(ckks, "load_frame", load)
    monkeypatch.setattr(ckks, "save_frame", save)
    monkeypatch.setattr(ckks.Client, "encrypt_frame", encrypt)
    # One client and one provider for all four real CKKS envelope transitions.
    client = ckks.Client(seal, context, None, None, tmp_path, parameters, SESSION, BINDING, serial.EXCHANGES)
    provider = ckks.Provider(seal, context, None, None, None, tmp_path, parameters, SESSION, BINDING, serial.EXCHANGES)
    evaluator = serial.SerialHeadEvaluator(provider, base_correction=1)
    return client, provider, evaluator, arithmetic, inputs, encrypted


def test_pinned_provider_has_no_serial_nexus_dispatch():
    options = ckks_provider._options(ckks_provider.NEXUS_DIAGONAL_ATTENTION, 8, 2)
    assert options["rotation_steps"] == (4, 32, 256)
    assert (options["depth"], options["live_ciphertexts"]) == (14, 32)
    with pytest.raises(ValueError, match="invalid CKKS provider schedule"):
        ckks_provider._options(ckks_provider.NEXUS_DIAGONAL_ATTENTION, 8, serial.EXCHANGES)
    with pytest.raises(ValueError, match="requires the polynomial softmax"):
        chain.EncryptedDiagonalAttention(None, None, nexus=True, resident_cache=True)


def clear_contexts(query, key, value, scaling):
    exact, recipe = [], []
    for row, q in enumerate(query):
        stop = len(key) - len(query) + row + 1
        logits = key[:stop] @ q * scaling
        mass = np.exp(logits - logits.max())
        exact.append((mass / mass.sum()) @ value[:stop])
        shifted = logits - logits[0]
        assert np.max(np.abs(shifted)) <= 2
        weighted = (1 + shifted / 256)**256 * (1.25 / stop)
        error = 1 - weighted.sum()
        assert abs(error) < 1
        recipe.append((weighted @ value[:stop]) * (1 + error) * (1 + error**2) * (1 + error**4))
    return np.asarray(exact), np.asarray(recipe)


def test_serial_heads_share_one_phase_pair_and_match_separate_clear_contexts(session, monkeypatch):
    client, provider, evaluator, arithmetic, inputs, encrypted = session
    exchange = evaluator.exchange
    calls = []

    def checked_exchange(phase, head, payload):
        if head == 1:
            # First query has already died. Only its two K/V imports persist.
            assert [ref() is not None for ref in inputs[-3:]] == [False, True, True]
        else:
            assert all(ref() is None for ref in inputs)
        reply = exchange(phase, head, payload)
        calls.append((phase, head, len(payload), len(reply)))
        if head == 1:
            assert all(ref() is None for ref in inputs)
        return reply

    monkeypatch.setattr(evaluator, "exchange", checked_exchange)
    rng = np.random.default_rng(19)
    q = rng.normal(0, 0.18, (2, 5, 64))
    k, v = rng.normal(0, 0.18, (2, 5, 64))
    for phase, (rows, prefix) in enumerate(chain.SHAPES):
        queries = q[:, prefix - rows:prefix]
        contexts = serial.serial_phase(
            client, evaluator, phase, queries, k[:prefix], v[:prefix], 0.125, base_correction=1,
        )
        for query, context in zip(queries, contexts, strict=True):
            exact, recipe = clear_contexts(query, k[:prefix], v[:prefix], 0.125)
            np.testing.assert_allclose(context, recipe, atol=1e-12, rtol=0)
            np.testing.assert_allclose(context, exact, atol=1e-4, rtol=0)
        # Contexts must be distinguishable on both phases, including cached decode.
        assert np.max(np.abs(contexts[0] - contexts[1])) > chain.CONTEXT_CKKS_ATOL

    assert calls == [
        (phase, head, ckks.HEADER_BYTES + (3 if head == 0 else 1) * INPUT_BYTES, 528_465)
        for phase in (0, 1) for head in (0, 1)
    ]
    assert len(inputs) == len(encrypted) == 8  # four Q, two K, two V
    assert arithmetic.rotations == ([32] * 7 + [256] * 7 + [4] * 14) * 4
    assert provider.next_ordinal == client.next_ordinal == serial.EXCHANGES
    assert not provider.alive and not client.alive and client.decryptor is None
    with pytest.raises(ValueError, match="evaluator is retired"):
        exchange(1, 1, b"")
    with pytest.raises(ValueError, match="client is retired"):
        client.request([0])


@pytest.mark.parametrize("fault", ["wrong head", "extra pair", "replayed query", "stale session", "stale binding",
                                   "stale phase", "disconnect", "failed circuit"])
def test_evaluator_burns_phase_state(session, fault, monkeypatch):
    client, provider, evaluator, _, inputs, _ = session
    operand = bytes(INPUT_BYTES)
    first = client.request([0] * SLOTS) + operand * 2
    client.receive(evaluator.exchange(0, 0, first), chain.OUTPUT_DEPTH)
    second = client.request([0] * SLOTS)
    phase, head, payload = 0, 1, second
    if fault == "wrong head":
        head = 0
    elif fault == "extra pair":
        payload += operand * 2
    elif fault == "replayed query":
        payload = first[:-2 * INPUT_BYTES]
    elif fault == "stale session":
        payload = ckks._header(b"x" * 32, BINDING, 1, 0) + operand
    elif fault == "stale binding":
        payload = ckks._header(SESSION, b"x" * 32, 1, 0) + operand
    elif fault == "stale phase":
        client.receive(evaluator.exchange(0, 1, second), chain.OUTPUT_DEPTH)
        phase, head, payload = 1, 0, first
    elif fault == "disconnect":
        evaluator.close()
    else:
        def refuse(*args, **kwargs):
            raise ValueError("circuit failed")

        monkeypatch.setattr(chain, "evaluate", refuse)
    loads = len(inputs)
    with pytest.raises(ValueError):
        evaluator.exchange(phase, head, payload)
    assert len(inputs) == loads + (fault == "failed circuit")
    assert not provider.alive and all(ref() is None for ref in inputs)
    with pytest.raises(ValueError, match="evaluator is retired"):
        evaluator.exchange(0, 1, second)
    client.retire()


def test_replayed_first_head_reply_burns_both_roles(session, monkeypatch):
    client, provider, evaluator, _, inputs, _ = session
    exchange = evaluator.exchange
    replies = []

    def replay(phase, head, payload):
        replies.append(exchange(phase, head, payload))
        return replies[0]

    monkeypatch.setattr(evaluator, "exchange", replay)
    generated = np.zeros((4, 64))
    with pytest.raises(ValueError, match="response context, sequence or shape differs"):
        serial.serial_phase(client, evaluator, 0, (generated, generated), generated, generated, 0.125, base_correction=1)
    assert len(replies) == 2
    assert not client.alive and client.pending is None and client.decryptor is None
    assert not provider.alive and all(ref() is None for ref in inputs)


def test_decode_cannot_start_without_its_new_phase_pair(session):
    client, provider, evaluator, _, inputs, _ = session
    generated = np.zeros((4, 64))
    serial.serial_phase(client, evaluator, 0, (generated, generated), generated, generated, 0.125, base_correction=1)
    assert all(ref() is None for ref in inputs)
    with pytest.raises(ValueError, match="requires K/V only on the first head"):
        evaluator.exchange(1, 0, client.request([0] * SLOTS))
    assert len(inputs) == 4 and not provider.alive
    client.retire()
