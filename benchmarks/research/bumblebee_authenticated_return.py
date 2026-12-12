"""Generated BumbleBee block over a synchronous, private in-process link."""

from dataclasses import dataclass, field
from hashlib import sha256
from operator import sub
from random import SystemRandom
from secrets import token_bytes
from struct import Struct
from time import monotonic_ns

import msgpack
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from benchmarks.research import bumblebee_blinded_phase as phase
from benchmarks.research import bumblebee_packed_parity as packed
from benchmarks.research import bumblebee_private_return as local
from pllm.runtime.shared_mpc import PreprocessingBurnLedger
from pllm.runtime.shared_session import PeerFrame, SharedSessionCommitment, SharedSessionState


DOMAIN = b"pllm/bumblebee/generated-return/v1\0"
CLIENT, PROVIDER, ISSUER = range(3)
OPENINGS = ("secret-minus-b", "c1-minus-a")
LIMBS = Struct(f"<{2 * phase.DEGREE}Q")
# Transpose Resources.phase_bytes to [physical role][phase].
FRAME_SIZES = ((183, 78), (78, 5118))
BLOCK_SHAPE = (packed.LANES,)


def _pack(value):
    return msgpack.packb(value, use_bin_type=True)


def _digest(value):
    return sha256(DOMAIN + _pack(value)).digest()


class ReturnRefused(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Admission:
    binding: local.Binding
    session: bytes
    product: bytes
    projection: bytes
    digits: tuple[int, int]
    consumer: bytes
    destination: bytes
    material_epoch: bytes
    peer_epoch: bytes
    keys: tuple[bytes, bytes, bytes]
    expires_at: int

    def __post_init__(self):
        if (
            type(self.binding) is not local.Binding
            or self.binding != local.Binding(self.binding.plan, self.binding.mode,
                                             self.binding.key_epoch, self.binding.request)
            or type(self.keys) is not tuple or len(self.keys) != 3
            or type(self.digits) is not tuple or len(self.digits) != 2
            or any(type(d) is not int or d not in (0, 1) for d in self.digits)
            or type(self.expires_at) is not int or not 0 < self.expires_at < 2**64
        ):
            raise ReturnRefused("invalid generated admission")
        for identity in (self.session, self.product, self.projection, self.consumer, self.destination,
                         self.material_epoch, self.peer_epoch, *self.keys):
            if type(identity) is not bytes or len(identity) != 32:
                raise ReturnRefused("invalid generated identity")
        if len(set(self.keys)) != 3:
            raise ReturnRefused("generated signers must be distinct")

    def schedule(self, batch):
        binding = self.binding
        return _digest((
            "scope", binding.plan, self.session, binding.request, self.product, self.projection,
            self.digits, self.consumer, self.destination, BLOCK_SHAPE, "ring64-unit",
            binding.profile, binding.mode, binding.key_epoch, self.material_epoch, self.peer_epoch,
            self.keys, self.expires_at, batch, binding.addresses, "coefficient-carry-v1",
            phase.INPUT_WIDTHS, OPENINGS, ("input", "labels", "done"),
        ))

    def commitment(self, scope):
        return SharedSessionCommitment(
            self.session.hex(), "generated-bumblebee-return", self.binding.plan.hex(),
            self.consumer.hex(), _digest(("ring64-unit", BLOCK_SHAPE)).hex(),
            tuple(sha256(key).hexdigest() for key in self.keys[:2]),
            2 * packed.LANES + 3, schedule_digest=scope.hex(),
        )


def _sign(key, scope, sender, kind, payload):
    return key.sign(DOMAIN + _pack((scope, sender, kind)) + payload) + payload


def _verify(key, scope, sender, kind, packet):
    if type(packet) is not bytes or not 64 <= len(packet) <= 64 + LIMBS.size + 4096:
        raise ReturnRefused("invalid signed envelope size")
    payload = packet[64:]
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(
            packet[:64], DOMAIN + _pack((scope, sender, kind)) + payload,
        )
    except InvalidSignature:
        raise ReturnRefused("invalid generated signature") from None
    return payload


def _require_signer(key, pinned):
    if key.public_key().public_bytes_raw() != pinned:
        raise ReturnRefused("unexpected generated signer")


def _limbs_bytes(limbs):
    return LIMBS.pack(*limbs[0], *limbs[1])


def _native_block():
    from pllm._native import generated_coefficient_carry

    return generated_coefficient_carry()


@dataclass(frozen=True, slots=True)
class Accounting:
    handshake_bytes: int
    confirmation_bytes: int
    opening_payload_bytes: int
    carry_payload_bytes: int
    opening_and_carry_envelope_bytes: int
    done_bytes: int
    pad_delivery_payload_bytes: int
    delivery_proof_bytes: int


@dataclass(frozen=True, slots=True)
class ReleasedBlock:
    client: tuple[int, ...] = field(repr=False)
    provider: tuple[int, ...] = field(repr=False)
    accounting: Accounting


class _Link:
    """Strict synchronous exchange using the shared commitment/channel/sequence owner."""

    def __init__(self, admission, scope, signers, check):
        self._admission = admission
        self._scope = scope
        self._signers = signers
        self._check = check
        commitment = admission.commitment(scope)
        self._states = tuple(SharedSessionState(commitment, party=role) for role in (CLIENT, PROVIDER))
        self._transcript = sha256(DOMAIN + b"transcript")
        self._bytes = {kind: 0 for kind in ("hello", "confirm", "opening", "input", "labels", "done")}

    def _deliver(self, sender, kind, packet):
        return packet

    def _exchange(self, sender, kind, payload):
        self._check()
        packet = _sign(self._signers[sender], self._scope, sender, kind, payload)
        delivered = self._deliver(sender, kind, packet)
        body = _verify(self._admission.keys[sender], self._scope, sender, kind, delivered)
        self._bytes[kind] += len(delivered)
        if kind != "done":
            self._transcript.update(_pack((sender, kind, delivered)))
        return body

    def establish(self):
        commitment = self._states[CLIENT].commitment
        nonces = (token_bytes(32), token_bytes(32))
        for sender in (CLIENT, PROVIDER):
            hello = self._exchange(sender, "hello", nonces[sender] + commitment.pack())
            peer_commitment = SharedSessionCommitment.unpack(hello[32:])
            if peer_commitment.pack() != hello[32:]:
                raise ReturnRefused("noncanonical generated handshake")
            peer = 1 - sender
            self._states[peer].establish(
                peer_commitment, local_nonce=nonces[peer], peer_nonce=hello[:32],
                authenticated_peer_fingerprint=commitment.party_fingerprints[sender],
            )
        channel = self._states[CLIENT].channel_id
        for sender in (CLIENT, PROVIDER):
            if self.frame(sender, "confirm", "confirm", channel, 32) != channel:
                raise ReturnRefused("channel confirmation disagrees")
        return channel

    def frame(self, sender, kind, operation, payload, size):
        outbound = self._states[sender].outbound(kind, operation, payload)
        body = self._exchange(sender, kind, outbound.pack())
        frame = PeerFrame.unpack(body, max_payload_bytes=size)
        if frame.pack() != body or frame.operation_id != operation or len(frame.payload) != size:
            raise ReturnRefused("unexpected generated frame operation or encoding")
        self._states[1 - sender].accept(frame, expected_kind=kind)
        return frame.payload

    def done(self, channel):
        expected = _pack((channel, self._scope, self._transcript.digest(),
                          packed.LANES, self._admission.consumer))
        for sender in (CLIENT, PROVIDER):
            if self.frame(sender, "done", "done", expected, len(expected)) != expected:
                raise ReturnRefused("generated DONE differs")

    def close(self):
        for state in self._states:
            state.close()

    def abort(self):
        for state in self._states:
            state.abort("generated return retired")

    def accounting(self, delivery_proofs):
        opening = 2 * LIMBS.size
        carry = packed.LANES * sum(map(sum, FRAME_SIZES))
        return Accounting(
            self._bytes["hello"], self._bytes["confirm"], opening, carry,
            self._bytes["opening"] + self._bytes["input"] + self._bytes["labels"] - opening - carry,
            self._bytes["done"], 4 * LIMBS.size, delivery_proofs,
        )


class _IssuerSlots:
    """The fixture owns all opaque slots; delivery never accepts a material object."""

    def __init__(self, admission, scope, issuer_key, check):
        _require_signer(issuer_key, admission.keys[ISSUER])
        self._admission = admission
        self._scope = scope
        self._key = issuer_key
        self._check = check
        self._native = _native_block()
        self._pads = {}
        self._commitments = None
        self._pending = {}
        self.proof_bytes = 0

    def prepare_pads(self):
        self._check()
        rng = SystemRandom()
        a, b, cp = (tuple(phase.uniform(rng, phase.DEGREE, q) for q in phase.DATA_MODULI)
                    for _ in range(3))
        cc = tuple(phase.combine(q, sub, phase.negacyclic(x, y, q), p)
                   for q, x, y, p in zip(phase.DATA_MODULI, a, b, cp, strict=True))
        self._pads = {CLIENT: (b, cc), PROVIDER: (a, cp)}
        self._commitments = tuple(sha256(b"".join(map(_limbs_bytes, self._pads[r]))).digest()
                                  for r in (CLIENT, PROVIDER))
        self._check()

    def _deliver(self, kind, packet):
        return packet

    def _authorize(self, role, signer, kind, statement):
        _require_signer(signer, self._admission.keys[role])
        manifest = _sign(self._key, self._scope, ISSUER, kind, statement)
        manifest = self._deliver(kind, manifest)
        if _verify(self._admission.keys[ISSUER], self._scope, ISSUER, kind, manifest) != statement:
            raise ReturnRefused("delivery manifest differs")
        proof = _sign(signer, self._scope, role, "claim", sha256(manifest).digest())
        if _verify(self._admission.keys[role], self._scope, role, "claim", proof) != sha256(manifest).digest():
            raise ReturnRefused("delivery proof differs")
        self.proof_bytes += len(manifest) + len(proof)

    def take_pads(self, role, signer):
        self._check()
        pads = self._pads.pop(role, None)
        if pads is None:
            raise ReturnRefused("pad delivery already consumed")
        self._authorize(role, signer, "pad-delivery", _pack((role, self._admission.keys[role],
                                                             self._commitments[role])))
        self._check()
        return pads

    def issue(self, channel, ordinal, address):
        self._check()
        if self._pending:
            raise ReturnRefused("unclaimed lane material")
        slot = _digest(("slot", self._scope, channel, ordinal, address))
        operation = _digest(("carry", self._scope, slot, address))
        self._native.issue(self._admission.binding.plan, channel, operation)
        self._pending = {
            role: (operation, _pack((role, self._admission.keys[role], slot, ordinal, address,
                                    self._commitments[role])))
            for role in (CLIENT, PROVIDER)
        }
        self._check()

    def claim(self, role, signer):
        self._check()
        delivery = self._pending.pop(role, None)
        if delivery is None:
            raise ReturnRefused("carry delivery already consumed")
        operation, statement = delivery
        self._authorize(role, signer, "carry-delivery", statement)
        self._check()
        self._native.claim(role, operation)
        self._check()

    def retire(self):
        self._pending.clear()
        self._pads.clear()
        self._native.cancel()


class GeneratedReturnIssuer:
    """Trusted local fixture. No endpoint or pending output escapes the block."""

    def __init__(self, issuer_key, *, capacity=64):
        self._issuer_key = issuer_key
        self._ledger = PreprocessingBurnLedger(capacity=capacity)

    def run(self, admission, client_signer, provider_signer, *, secret, c0, c1, cancelled=lambda: False):
        batch = token_bytes(32)
        request = _digest(("request", admission.binding.request, admission.product, admission.consumer))
        self._ledger.burn_batch((
            ("bumblebee-generated", 0, "batch", batch.hex()),
            ("bumblebee-generated", 0, "request", request.hex()),
        ))

        def check():
            if cancelled() or monotonic_ns() >= admission.expires_at:
                raise ReturnRefused("generated return cancelled or expired")

        signers = (client_signer, provider_signer)
        for role, signer in enumerate(signers):
            _require_signer(signer, admission.keys[role])
        scope = admission.schedule(batch)
        link = _Link(admission, scope, signers, check)
        slots = _IssuerSlots(admission, scope, self._issuer_key, check)
        owners = []
        try:
            channel = link.establish()
            slots.prepare_pads()
            binding = admission.binding
            owners.append(local.ClientReturn(binding, secret, *slots.take_pads(CLIENT, client_signer)))
            owners.append(local.ProviderReturn(binding, c0, c1, *slots.take_pads(PROVIDER, provider_signer)))
            openings = []
            for role, owner in enumerate(owners):
                payload = link.frame(role, "opening", OPENINGS[role], _limbs_bytes(owner.offer().limbs), LIMBS.size)
                coefficients = LIMBS.unpack(payload)
                openings.append(local.Opening(binding, owner.role, OPENINGS[role],
                                              (coefficients[:phase.DEGREE], coefficients[phase.DEGREE:])))
            words = tuple(owner.finish(openings[1 - role]).words for role, owner in enumerate(owners))
            native = slots._native
            for ordinal, address in enumerate(binding.addresses):
                slots.issue(channel, ordinal, address)
                for role, signer in enumerate(signers):
                    slots.claim(role, signer)
                inputs = tuple(native.start(role, words[role][ordinal]) for role in (CLIENT, PROVIDER))
                labels = tuple(
                    native.advance(1 - role, link.frame(role, "input", f"{ordinal}:input",
                                                        inputs[role], FRAME_SIZES[role][0]))
                    for role in (CLIENT, PROVIDER)
                )
                # Provider completes first. Neither call can return its share.
                for role in (CLIENT, PROVIDER):
                    frame = link.frame(role, "labels", f"{ordinal}:labels", labels[1 - role], FRAME_SIZES[role][1])
                    if native.advance(1 - role, frame) is not None:
                        raise ReturnRefused("unexpected carry completion")
            link.done(channel)
            accounting = link.accounting(slots.proof_bytes)
            check()
            link.close()
            client, provider = native.release()
            return ReleasedBlock(tuple(client), tuple(provider), accounting)
        finally:
            for owner in owners:
                owner.abort()
            slots.retire()
            link.abort()
