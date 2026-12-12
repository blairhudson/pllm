"""Envelope and retirement tests. Model backend is not native evidence."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from os import environ
from threading import Barrier

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from benchmarks.research import bumblebee_authenticated_return as auth
from benchmarks.research import bumblebee_blinded_phase as phase
from benchmarks.research import bumblebee_packed_parity as packed
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_session import PeerFrame
from test_bumblebee_private_return import binding, generated_polynomials, oracle_crt


class ModelBlock:
    """Framing stand-in, including provider completion before client decode."""

    def __init__(self):
        self.pending = ([], [])
        self.retired = False
        self.releases = 0
        self.provider_completions = 0
        self.fail_final_client = False

    def issue(self, plan, channel, operation):
        assert len(plan) == len(channel) == len(operation) == 32 and not self.retired
        self.context = operation
        self.claimed = set()
        self.words = {}
        self.rounds = [0, 0]

    def claim(self, role, operation):
        assert operation == self.context and role not in self.claimed
        self.claimed.add(role)

    def start(self, role, words):
        assert self.claimed == {0, 1}
        self.words[role] = words
        return self.context.ljust(auth.FRAME_SIZES[role][0], b"I")

    def advance(self, role, frame):
        assert frame.startswith(self.context)
        self.rounds[role] += 1
        if self.rounds[role] == 1:
            return self.context.ljust(auth.FRAME_SIZES[role][1], b"L")
        mask = int.from_bytes(sha256(self.context).digest()[:8], "little")
        if role == auth.PROVIDER:
            self.provider_completions += 1
            self.pending[role].append(mask)
        else:
            if self.fail_final_client and len(self.pending[role]) == packed.LANES - 1:
                raise auth.ReturnRefused("injected client evaluation failure")
            share, _ = phase.carry_circuit(self.words[auth.PROVIDER], self.words[auth.CLIENT], mask)
            self.pending[role].append(share)

    def release(self):
        assert tuple(map(len, self.pending)) == (packed.LANES, packed.LANES)
        self.releases += 1
        return tuple(tuple(words) for words in self.pending)

    def cancel(self):
        self.pending = ([], [])
        self.words = {}
        self.retired = True


@pytest.fixture(scope="module")
def polynomials():
    return generated_polynomials()


@pytest.fixture
def fixture(monkeypatch, polynomials):
    signers = tuple(Ed25519PrivateKey.generate() for _ in range(3))
    keys = tuple(key.public_key().public_bytes_raw() for key in signers)
    identities = tuple(bytes([i]) * 32 for i in range(4, 10))
    admission = auth.Admission(binding(), *identities[:3], (0, 1), *identities[3:],
                               b"\x0a" * 32, keys, 100)
    model = ModelBlock()
    monkeypatch.setattr(auth, "_native_block", lambda: model)
    monkeypatch.setattr(auth, "monotonic_ns", lambda: 1)
    c0, c1, secret, _ = polynomials
    issuer = auth.GeneratedReturnIssuer(signers[auth.ISSUER])

    def run(scope=admission, **kwargs):
        return issuer.run(scope, *signers[:2], c0=c0, c1=c1, secret=secret, **kwargs)

    return admission, signers, model, run


@pytest.mark.parametrize("mode", packed.MODES)
def test_signed_block_releases_once_after_both_done(fixture, polynomials, mode):
    admission, _, model, run = fixture
    scope = replace(admission, binding=binding(mode))
    result = run(scope)
    assert model.releases == 1 and model.retired
    c0, c1, secret, targets = polynomials
    for lane, (client, provider) in enumerate(zip(result.client, result.provider, strict=True)):
        value = oracle_crt(*(phase.phase_oracle(x, y, secret, q, lane)
                             for q, x, y in zip(phase.DATA_MODULI, c0, c1, strict=True)))
        assert value == targets[lane]
        assert (client + provider) % phase.RING64 == phase.rounding_oracle(value, phase.Q, phase.T) % phase.RING64
    sizes = result.accounting
    assert sizes == auth.Accounting(
        handshake_bytes=834,
        confirmation_bytes=468,
        opening_payload_bytes=131_072,
        carry_payload_bytes=1_396_992,
        opening_and_carry_envelope_bytes=209_396,
        done_bytes=676,
        pad_delivery_payload_bytes=262_144,
        delivery_proof_bytes=138_188,
    )
    with pytest.raises(SharedMPCError, match="already consumed"):
        run(scope)


@pytest.mark.parametrize("kind", ("hello", "opening", "labels", "done"))
def test_same_header_modified_bytes_refused(fixture, monkeypatch, kind):
    _, _, model, run = fixture

    def deliver(self, sender, stage, packet):
        if stage == kind and sender == auth.PROVIDER:
            return packet[:-1] + bytes([packet[-1] ^ 1])
        return packet

    monkeypatch.setattr(auth._Link, "_deliver", deliver)
    with pytest.raises(auth.ReturnRefused, match="signature"):
        run()
    assert model.retired and not model.releases and model.pending == ([], [])


@pytest.mark.parametrize("fault", ("wrong signer", "wrong role", "wrong stage", "wrong channel",
                                  "wrong operation", "foreign mode", "wrong consumer", "empty DONE"))
def test_refuses_wrong_signed_headers(fixture, monkeypatch, fault):
    admission, signers, model, run = fixture

    def deliver(self, sender, kind, packet):
        if fault == "empty DONE" and kind == "done":
            return b""
        if kind != "opening" or sender != auth.PROVIDER:
            return packet
        frame = PeerFrame.unpack(packet[64:], max_payload_bytes=auth.LIMBS.size)
        changed = {
            "wrong role": {"sender_party": auth.CLIENT},
            "wrong stage": {"kind": "labels"},
            "wrong channel": {"channel_id": bytes(32)},
            "wrong operation": {"operation_id": auth.OPENINGS[auth.CLIENT]},
        }.get(fault, {})
        signed_scope = self._scope
        if fault == "foreign mode":
            signed_scope = replace(admission, binding=binding(packed.MODES[1])).schedule(bytes(32))
        if fault == "wrong consumer":
            signed_scope = replace(admission, consumer=b"x" * 32).schedule(bytes(32))
        signer = signers[auth.CLIENT if fault == "wrong signer" else sender]
        return auth._sign(signer, signed_scope, sender, kind, replace(frame, **changed).pack())

    monkeypatch.setattr(auth._Link, "_deliver", deliver)
    with pytest.raises((auth.ReturnRefused, SharedMPCError)):
        run()
    assert model.retired and not model.releases


@pytest.mark.parametrize("fault", ("client decode", "after DONE", "incomplete issue", "claim expiry", "duplicate claim"))
def test_whole_batch_retires_after_fault(fixture, monkeypatch, fault):
    _, _, model, run = fixture
    cancelled = False
    if fault == "client decode":
        model.fail_final_client = True
    elif fault == "after DONE":
        done = auth._Link.done

        def cancel_after_done(self, channel):
            nonlocal cancelled
            done(self, channel)
            cancelled = True

        monkeypatch.setattr(auth._Link, "done", cancel_after_done)
    elif fault == "incomplete issue":
        def fail(*_):
            raise auth.ReturnRefused("incomplete issuance")

        monkeypatch.setattr(model, "issue", fail)
    elif fault == "claim expiry":
        claim = model.claim

        def expire(role, operation):
            claim(role, operation)
            monkeypatch.setattr(auth, "monotonic_ns", lambda: 100)

        monkeypatch.setattr(model, "claim", expire)
    else:
        claim = auth._IssuerSlots.claim

        def duplicate(self, role, signer):
            claim(self, role, signer)
            claim(self, role, signer)

        monkeypatch.setattr(auth._IssuerSlots, "claim", duplicate)
    with pytest.raises(auth.ReturnRefused):
        run(cancelled=lambda: cancelled)
    assert model.retired and model.pending == ([], []) and not model.releases
    if fault in ("client decode", "after DONE"):
        assert model.provider_completions == packed.LANES
    with pytest.raises(SharedMPCError, match="already consumed"):
        run()


def test_concurrent_replay_fails_reservation(fixture):
    _, _, model, run = fixture
    barrier = Barrier(2)

    def attempt():
        barrier.wait()
        try:
            run()
            return True
        except SharedMPCError:
            return False

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(lambda _: attempt(), range(2))) == [False, True]
    assert model.releases == 1 and model.retired


def test_batch_and_request_reservation_is_atomic():
    ledger = auth.PreprocessingBurnLedger(capacity=2)
    request = ("test", 0, "request", "old")
    ledger.burn(*request)
    batch = ("test", 0, "batch", "new")
    with pytest.raises(SharedMPCError, match="already consumed"):
        ledger.burn_batch((batch, request))
    ledger.burn(*batch)
    with pytest.raises(SharedMPCError, match="full"):
        ledger.burn("test", 0, "batch", "extra")


def test_validly_signed_substitute_slot_refused_before_import(fixture, monkeypatch):
    _, signers, model, run = fixture

    def deliver(self, kind, packet):
        if kind != "carry-delivery":
            return packet
        role, recipient, slot, ordinal, address, commitment = auth.msgpack.unpackb(packet[64:])
        statement = auth._pack((role, recipient, bytes([slot[0] ^ 1]) + slot[1:], ordinal, address, commitment))
        return auth._sign(signers[auth.ISSUER], self._scope, auth.ISSUER, kind, statement)

    monkeypatch.setattr(auth._IssuerSlots, "_deliver", deliver)
    with pytest.raises(auth.ReturnRefused, match="manifest differs"):
        run()
    assert not model.claimed and model.retired and not model.releases


def test_replays_done_from_other_product(fixture, monkeypatch):
    admission, _, model, run = fixture
    packets = {}

    def save(self, sender, kind, packet):
        if kind == "done":
            packets[sender] = packet
        return packet

    monkeypatch.setattr(auth._Link, "_deliver", save)
    run()
    fresh = ModelBlock()
    monkeypatch.setattr(auth, "_native_block", lambda: fresh)

    def replay(self, sender, kind, packet):
        return packets[sender] if kind == "done" else packet

    monkeypatch.setattr(auth._Link, "_deliver", replay)
    with pytest.raises(auth.ReturnRefused, match="signature"):
        run(replace(admission, product=b"z" * 32))
    assert fresh.provider_completions == packed.LANES
    assert fresh.retired and not fresh.releases


@pytest.mark.skipif(environ.get("PLLM_RUN_GENERATED_BUMBLEBEE_NATIVE") != "1",
                    reason="requires serialized generated native validation")
@pytest.mark.parametrize("fault", (False, True))
def test_native_generated_authenticated_block(fault, fixture, monkeypatch, polynomials):
    admission, signers, _, run = fixture
    from pllm._native import generated_coefficient_carry

    if fault:
        block = generated_coefficient_carry()
        provider_completions = 0
        damaged = None
        refusal = None
        native_refusal = "generated carry block refused"

        class ObservedBlock:
            def __getattr__(self, name):
                return getattr(block, name)

            def advance(self, role, frame):
                nonlocal provider_completions, refusal
                if role == auth.CLIENT and damaged is not None and frame == damaged.payload:
                    # Earlier errors cannot satisfy this check: only the exact
                    # re-signed final payload reaches this observed native call.
                    assert provider_completions == packed.LANES
                    try:
                        block.advance(role, frame)
                    except ValueError as error:
                        assert str(error) == native_refusal
                        refusal = error
                        raise
                    pytest.fail("native client accepted a malformed selected label")
                progress = block.advance(role, frame)
                if role == auth.PROVIDER and progress is None:
                    provider_completions += 1
                return progress

            def release(self):
                pytest.fail("joint release after corrupted final label")

        def corrupt(self, sender, kind, packet):
            nonlocal damaged
            if sender != auth.PROVIDER or kind != "labels":
                return packet
            frame = PeerFrame.unpack(packet[64:], max_payload_bytes=auth.FRAME_SIZES[sender][1])
            if frame.operation_id != f"{packed.LANES - 1}:labels":
                return packet
            assert damaged is None and provider_completions == packed.LANES
            assert self._admission == admission and frame.sender_party == auth.PROVIDER
            assert frame.channel_id == self._states[auth.PROVIDER].channel_id
            # The final OT pair encodes the top quotient bit in choice order.
            # Client hints are <= T-1, so only choice 0's 16 bytes are read.
            assert (phase.T - 1) >> (phase.INPUT_WIDTHS[-1] - 1) == 0
            lo, hi = len(frame.payload) - 32, len(frame.payload) - 16
            bad_label = bytes(byte ^ 0xff for byte in frame.payload[lo:hi])
            damaged = replace(frame, payload=frame.payload[:lo] + bad_label + frame.payload[hi:])
            return auth._sign(signers[sender], self._scope, sender, kind, damaged.pack())

        monkeypatch.setattr(auth, "_native_block", ObservedBlock)
        monkeypatch.setattr(auth._Link, "_deliver", corrupt)
        monkeypatch.setattr(phase, "rounding_oracle", lambda *_: pytest.fail("oracle called on refused block"))
        with pytest.raises(ValueError, match=f"^{native_refusal}$") as caught:
            run(admission)
        assert damaged is not None and refusal is caught.value
        with pytest.raises(ValueError, match=f"^{native_refusal}$"):
            block.issue(admission.binding.plan, damaged.channel_id, admission.consumer)
        with pytest.raises(SharedMPCError, match="already consumed"):
            run(admission)
    else:
        monkeypatch.setattr(auth, "_native_block", generated_coefficient_carry)
        result = run(admission)
        _, _, _, targets = polynomials
        assert tuple((c + p) % phase.RING64 for c, p in zip(result.client, result.provider, strict=True)) == tuple(
            phase.rounding_oracle(target, phase.Q, phase.T) % phase.RING64 for target in targets
        )
