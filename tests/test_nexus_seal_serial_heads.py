"""Generated CPU checks of NEXUS dispatch, without SEAL or Qwen."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from examples.benchmarks import nexus_seal_serial_heads as serial
from examples.benchmarks import nexus_seal_preflight as preflight
from examples.benchmarks import nexus_seal_role_check as roles
from examples.benchmarks import qwen_thor_diagonal_attention as benchmark
from pllm.runtime import ckks_diagonal_chain as chain, ckks_provider, ckks_reference as ckks


SLOTS = 16_384
INPUT_BYTES = 528_384  # Small synthetic staging capacity; fits a real terminal envelope.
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
    scale = Cipher.scale

    def __init__(self):
        self.encoder = SimpleNamespace(slot_count=lambda: SLOTS)
        self.rotations = []

    @property
    def counts(self):
        return {"rotation": len(self.rotations)}

    @staticmethod
    def level(cipher):
        return cipher.level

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
        return np.asarray(values, dtype="<f8").tobytes().ljust(INPUT_BYTES, b"\0")

    monkeypatch.setattr(ckks, "load_frame", load)
    monkeypatch.setattr(ckks, "save_frame", save)
    monkeypatch.setattr(ckks.Client, "encrypt_frame", encrypt)
    # One client and one provider for all four real CKKS envelope transitions.
    client = ckks.Client(seal, context, None, None, tmp_path, parameters, SESSION, BINDING, serial.EXCHANGES)
    provider = ckks.Provider(seal, context, None, None, None, tmp_path, parameters, SESSION, BINDING, serial.EXCHANGES)
    return client, provider, arithmetic, inputs, encrypted


def test_serial_operator_keeps_legacy_schedule_and_key_geometry():
    options = ckks_provider._options(ckks_provider.NEXUS_DIAGONAL_ATTENTION, 8, 2)
    assert options["rotation_steps"] == (4, 32, 256)
    assert (options["depth"], options["live_ciphertexts"]) == (14, 32)
    assert ckks_provider._options(ckks_provider.SERIAL_NEXUS_ATTENTION, 8, serial.EXCHANGES) == options
    with pytest.raises(ValueError, match="invalid CKKS provider schedule"):
        ckks_provider._options(ckks_provider.NEXUS_DIAGONAL_ATTENTION, 8, serial.EXCHANGES)
    with pytest.raises(ValueError, match="invalid CKKS provider schedule"):
        ckks_provider._options(ckks_provider.SERIAL_NEXUS_ATTENTION, 8, 2)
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


@pytest.fixture
def transport(session, monkeypatch, tmp_path):
    client, provider, _, _, _ = session
    frames = {"parameters": b"p", "public": b"pp", "galois": b"ggg", "relinearization": b"rrrr"}
    setup = []
    monkeypatch.setitem(sys.modules, "_sealapi_cpp", client.seal)
    monkeypatch.setattr(chain, "seal_nexus_base_correction", lambda _: 1)
    monkeypatch.setattr(ckks, "_parameters", lambda *_args, **_kwargs: {"parameters": provider.parameters})
    monkeypatch.setattr(ckks, "public_frame_sizes", lambda _: {name: len(data) for name, data in frames.items()})

    def setup_client(*_args, **options):
        assert options["queries"] == serial.EXCHANGES and options["binding"] == BINDING
        setup.append("client")
        return client, frames.copy(), None

    def import_provider(seal, directory, parameters, session_id, binding, queries, read):
        assert (seal, parameters, session_id, binding, queries) == (
            client.seal, client.parameters, SESSION, BINDING, serial.EXCHANGES,
        )
        for name, data in frames.items():
            assert read(name, len(data)) == data
        setup.append("evaluator")
        return provider

    monkeypatch.setattr(ckks, "setup_client", setup_client)
    monkeypatch.setattr(ckks, "import_provider", import_provider)
    with ThreadPoolExecutor(max_workers=1) as executor:
        # Exercise real open_session, Connection, framing and evaluator entry.
        local, remote = socket.socketpair()
        with local, remote:
            exited = executor.submit(ckks_provider._main, remote.detach())
            opened, connection = ckks_provider.open_session(
                client.seal, None, tmp_path, operator=ckks_provider.SERIAL_NEXUS_ATTENTION,
                width=8, queries=serial.EXCHANGES, binding=BINDING, connect=lambda: local,
            )
            assert opened is client and setup == ["client", "evaluator"]
            assert connection.setup_bytes > sum(map(len, frames.values()))
            try:
                yield connection, exited
            finally:
                connection.close()


def test_serial_heads_share_one_phase_pair_and_match_separate_clear_contexts(session, transport, monkeypatch):
    client, provider, arithmetic, inputs, encrypted = session
    connection, exited = transport
    exchange = connection.exchange
    calls = []

    def checked_exchange(operation, payload, *, phase, head):
        if head == 1:
            # First query has already died. Only its two K/V imports persist.
            assert [ref() is not None for ref in inputs[-3:]] == [False, True, True]
        else:
            assert all(ref() is None for ref in inputs)
        reply = exchange(operation, payload, phase=phase, head=head)
        calls.append((phase, head, len(payload), len(reply.payload)))
        if head == 1:
            assert all(ref() is None for ref in inputs)
        return reply

    monkeypatch.setattr(connection, "exchange", checked_exchange)
    rng = np.random.default_rng(19)
    q = rng.normal(0, 0.18, (2, 5, 64))
    k, v = rng.normal(0, 0.18, (2, 5, 64))
    counts = {}
    for phase, (rows, prefix) in enumerate(chain.SHAPES):
        queries = q[:, prefix - rows:prefix]
        contexts, metrics, counts = serial.serial_phase(
            client, connection, phase, queries, k[:prefix], v[:prefix], 0.125, base_correction=1, counts=counts,
        )
        assert [metric["input_ciphertexts"] for metric in metrics] == [3, 1]
        assert [metric["operation_counts"] for metric in metrics] == [{"rotation": 28}] * 2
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
    assert exited.result(timeout=1) == 0
    with pytest.raises(ValueError, match="client is retired"):
        client.request([0])


@pytest.mark.parametrize("fault", ["wrong head", "extra pair", "replayed query", "stale session", "stale binding",
                                   "stale phase", "disconnect", "failed circuit"])
def test_evaluator_burns_phase_state(session, transport, fault, monkeypatch):
    client, provider, _, inputs, _ = session
    connection, exited = transport
    operand = bytes(INPUT_BYTES)
    first = client.request([0] * SLOTS) + operand * 2
    client.receive(connection.exchange("evaluate", first, phase=0, head=0).payload, chain.OUTPUT_DEPTH)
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
        client.receive(connection.exchange("evaluate", second, phase=0, head=1).payload, chain.OUTPUT_DEPTH)
        phase, head, payload = 1, 0, first
    elif fault == "disconnect":
        connection.close()
    else:
        def refuse(*args, **kwargs):
            raise ValueError("circuit failed")

        monkeypatch.setattr(chain, "evaluate", refuse)
    loads = len(inputs)
    if fault != "disconnect":
        with pytest.raises((ValueError, OSError)):
            connection.exchange("evaluate", payload, phase=phase, head=head)
    assert exited.result(timeout=1) == 1
    assert len(inputs) == loads + (fault == "failed circuit")
    assert not provider.alive and all(ref() is None for ref in inputs)
    client.retire()


def test_replayed_first_head_reply_burns_both_roles(session, transport, monkeypatch):
    client, provider, _, inputs, _ = session
    connection, exited = transport
    exchange = connection.exchange
    replies = []

    def replay(operation, payload, **header):
        replies.append(exchange(operation, payload, **header))
        return replies[0]

    monkeypatch.setattr(connection, "exchange", replay)
    generated = np.zeros((4, 64))
    with pytest.raises(ValueError, match="response context, sequence or shape differs"):
        serial.serial_phase(client, connection, 0, (generated, generated), generated, generated, 0.125,
                            base_correction=1, counts={})
    assert len(replies) == 2
    assert not client.alive and client.pending is None and client.decryptor is None
    assert exited.result(timeout=1) == 1
    assert not provider.alive and all(ref() is None for ref in inputs)


def test_decode_cannot_start_without_its_new_phase_pair(session, transport):
    client, provider, _, inputs, _ = session
    connection, exited = transport
    generated = np.zeros((4, 64))
    serial.serial_phase(client, connection, 0, (generated, generated), generated, generated, 0.125,
                        base_correction=1, counts={})
    assert all(ref() is None for ref in inputs)
    with pytest.raises(ValueError, match="provider refused"):
        connection.exchange("evaluate", client.request([0] * SLOTS), phase=1, head=0)
    assert exited.result(timeout=1) == 1
    assert len(inputs) == 4 and not provider.alive
    client.retire()


class Tensor(np.ndarray):
    """Enough of the Qwen eager hook tensor interface for generated inputs."""

    def numpy(self):
        return np.asarray(self)

    def new_tensor(self, values):
        return np.asarray(values, dtype=self.dtype)


@pytest.mark.parametrize("fault", [None, "swapped heads", "wrong second head"])
def test_benchmark_phase_feeds_back_both_heads_atomically(session, transport, monkeypatch, fault):
    client, _, _, _, _ = session
    connection, _ = transport
    rng = np.random.default_rng(19)
    query = rng.normal(0, 0.18, (1, 14, 4, 64)).view(Tensor)
    key, value = rng.normal(0, 0.18, (2, 1, 2, 4, 64)).view(Tensor)
    eager_output = np.zeros((1, 4, 14, 64), dtype=np.float32).view(Tensor)
    exact, recipe = zip(*(clear_contexts(query[0, head], key[0, 0], value[0, 0], 0.125)
                          for head in serial.QUERY_HEADS), strict=True)
    eager_output[0, :, :2] = np.stack(exact, axis=1)
    eager_output[0, :, 2:] = 17
    original = eager_output.copy()
    phases, counts = [], {}
    weights = object()
    profile = benchmark._serial_profile({"num_attention_heads": 14, "num_key_value_heads": 2}, "a" * 64)
    phase = serial.serial_phase

    def mixed_up(*args, **kwargs):
        contexts, metrics, totals = phase(*args, **kwargs)
        wrong = contexts[::-1] if fault == "swapped heads" else (contexts[0], contexts[0])
        return wrong, metrics, totals

    def run():
        return benchmark.serial_encrypted_attention(
            client, connection, 1, profile, counts, lambda *_args, **_kwargs: (eager_output, weights), phases,
            SimpleNamespace(layer_idx=0, num_key_value_groups=7), query, key, value, None, 0.125,
        )

    if fault:
        monkeypatch.setattr(serial, "serial_phase", mixed_up)
        with pytest.raises(ValueError, match="encrypted attention exceeds tolerance"):
            run()
        np.testing.assert_array_equal(eager_output, original)
        assert phases == [] and counts == {}
    else:
        output, returned_weights = run()
        assert returned_weights is weights
        np.testing.assert_array_equal(output[0, :, :2], np.stack(recipe, axis=1).astype(np.float32))
        np.testing.assert_array_equal(output[:, :, 2:], original[:, :, 2:])
        assert [(row["phase"], row["query_head"], row["kv_head"], row["context_lanes_checked"])
                for row in phases] == [("prefill", 0, 0, 256), ("prefill", 1, 0, 256)]
    client.retire()


def test_locked_topology_and_head_order_bind_a_distinct_session(monkeypatch):
    config = {"num_attention_heads": 14, "num_key_value_heads": 2}
    profile = benchmark._serial_profile(config, "a" * 64)
    binding = benchmark._serial_binding(profile)
    assert len(binding) == 32
    for field, value in (("query_heads", (1, 0)), ("kv_head", 1), ("config_sha256", "b" * 64),
                         ("shapes", ((4, 4), (1, 6)))):
        assert benchmark._serial_binding(profile | {field: value}) != binding
    with pytest.raises(ValueError, match="locked Qwen GQA topology"):
        benchmark._serial_profile(config | {"num_key_value_heads": 7}, "a" * 64)
    monkeypatch.setattr(serial, "QUERY_HEADS", (6, 7))
    with pytest.raises(ValueError, match="must share KV head 0"):
        benchmark._serial_profile(config, "a" * 64)


def test_serial_role_pins_current_provider_in_both_import_modes(monkeypatch, tmp_path):
    digest = sha256(Path(ckks_provider.__file__).read_bytes()).hexdigest()
    checked = {}
    monkeypatch.setattr(roles, "verify", lambda name, path, digest, loader: checked.update({name: (path, digest)}))
    for role, root in (("controller", Path.cwd() / "python"), ("evaluator", tmp_path)):
        monkeypatch.setattr(roles, "sys", SimpleNamespace(
            flags=SimpleNamespace(isolated=role == "evaluator"), dont_write_bytecode=True, pycache_prefix="/dev/null",
        ))
        roles.check(role, tmp_path, serial_heads=True)
        assert checked["pllm.runtime.ckks_provider"] == (root / "pllm/runtime/ckks_provider.py", digest)


def test_serial_quote_prices_extended_pair_lifetime(monkeypatch):
    metadata = {
        "degree": 32768, "depth": 14, "scale_bits": 40, "rotation_keys": 3, "relinearization": True,
        "live_ciphertexts": 32, "ciphertext_frame_bytes": 7868416, "public_key_frame_bytes": 8392704,
        "switching_key_frame_bytes": 125894656, "coefficient_bits": [50, *([40] * 14), 50],
    }
    monkeypatch.setattr(benchmark, "_native", SimpleNamespace(
        ckks_attention_parameters=lambda: json.dumps({"parameters": metadata}),
    ))
    single = benchmark.nexus_resource_quote()
    two = benchmark.nexus_resource_quote(serial_heads=True)
    assert single["estimated_peak_bytes"] == 8_454_825_600
    assert two["serial_retained_pair_bytes"] == 15_736_832
    assert two["estimated_peak_bytes"] == 8_474_496_640
    assert two["sampled_rss_cap_slack_bytes"] == 115_437_952 == (8 << 30) - two["estimated_peak_bytes"]
    assert two["launch_available_bytes"] == preflight.SERIAL_FLOOR == 11_291_728_800
    with pytest.raises(SystemExit, match="reason=quote"):
        preflight.check(single, None, None, None, serial_heads=True)


@pytest.mark.parametrize("fault", [False, True])
def test_generated_entry_checks_lanes_and_stops_before_decode(session, transport, monkeypatch, tmp_path, fault):
    client, provider, _, inputs, encrypted = session
    connection, exited = transport
    marks = []
    resources = SimpleNamespace(
        observe=lambda *, launch: marks.append(("admission", launch)), phase=marks.append, connect=object(),
    )
    opened = []

    def open_session(*args, **kwargs):
        opened.append(kwargs)
        return client, connection

    # Socket setup has already gone through the real entry with fake keys.
    monkeypatch.setattr(ckks_provider, "open_session", open_session)
    if fault:
        with pytest.raises(ValueError, match="evaluator refused the wrong second head"):
            serial.generated_control(None, None, tmp_path, resources, fault=True)
        assert exited.result(timeout=1) == 1
        assert marks == [("admission", True), b"S", b"P", b"R"]
        assert len(inputs) == 3 and len(encrypted) == 4
    else:
        report = serial.generated_control(None, None, tmp_path, resources)
        assert exited.result(timeout=1) == 0
        assert marks == [("admission", True), b"S", b"P", b"D", b"R"]
        assert (report["setup_count"], report["exchanges"], report["input_ciphertexts"],
                report["context_lanes_checked"]) == (1, 4, 8, 640)
        assert len(inputs) == len(encrypted) == 8
    assert len(opened) == 1 and opened[0]["queries"] == 4
    assert not client.alive and not provider.alive and all(ref() is None for ref in inputs)
