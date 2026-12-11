"""One generated trusted-dealer label edge, with no decoder or OT.

Fixture only. Dealer can see both circuit encoding sets during setup.
Evaluator must get exactly one active predecessor label from a trusted
execution path; this module does not implement that path or a successor.
"""

from dataclasses import dataclass
from hashlib import sha256
from secrets import token_bytes
from sqlite3 import Error as SQLiteError
from struct import pack

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from benchmarks.research.rosetta_split_owner_ingress import (
    AttestedOwnerInputs,
    IngressBinding,
    IngressRefused,
    _word,
)
from pllm.runtime.shared_mpc import BurnLedger, SharedMPCError

DOMAIN = b"pllm/rosetta/generated-label-link/v1/"
ROW_BYTES = 12 + 16 + 16  # AES-GCM nonce, opaque successor label, tag.
CAPSULE_BYTES = 2 * ROW_BYTES + 64


@dataclass(frozen=True, slots=True)
class Link:
    binding: IngressBinding
    attested: AttestedOwnerInputs
    predecessor: bytes
    successor: bytes
    output_position: int
    input_position: int
    owner_role: int
    evaluator: bytes
    channel: bytes

    def digest(self):
        binding = self.binding.digest()
        if (
            self.attested.binding_digest != binding
            or len(self.attested.commitments) != 2
            or self.predecessor == self.successor
            or type(self.owner_role) is not int
            or self.owner_role not in (0, 1)
            or any(type(pos) is not int or not 0 <= pos < 1 << 32
                   for pos in (self.output_position, self.input_position))
            or not all(_word(value) for value in (
                *self.attested.commitments, self.predecessor, self.successor,
                self.evaluator, self.channel,
            ))
        ):
            raise IngressRefused("label link refused")
        return sha256(
            DOMAIN + b"context/" + binding + b"".join(self.attested.commitments)
            + self.predecessor + self.successor
            + pack(">IIB", self.output_position, self.input_position, self.owner_role)
            + self.evaluator + self.channel
        ).digest()


def _row_cipher(link_digest: bytes, active: bytes, slot: int):
    aad = DOMAIN + b"row/" + link_digest + bytes([slot])
    return AESGCM(sha256(aad + active).digest()), aad


def issue_fixture_link(
    link: Link,
    dealer: Ed25519PrivateKey,
    predecessor_pair: tuple[bytes, bytes],
    successor_pair: tuple[bytes, bytes],
) -> bytes:
    """Dealer only: each pair is ordered by semantic bit, not signal bit."""
    digest = link.digest()
    pairs = (*predecessor_pair, *successor_pair)
    if (
        len(predecessor_pair) != 2 or len(successor_pair) != 2
        or not all(type(label) is bytes and len(label) == 16 for label in pairs)
        or len(set(pairs)) != 4
    ):
        raise IngressRefused("label link refused")
    prior_delta = int.from_bytes(pairs[0]) ^ int.from_bytes(pairs[1])
    next_delta = int.from_bytes(pairs[2]) ^ int.from_bytes(pairs[3])
    if prior_delta == next_delta or not (prior_delta & 1) or not (next_delta & 1):
        raise IngressRefused("label link refused")

    rows = [b"", b""]
    for predecessor, successor in zip(predecessor_pair, successor_pair, strict=True):
        slot = predecessor[-1] & 1
        cipher, aad = _row_cipher(digest, predecessor, slot)
        nonce = token_bytes(12)
        rows[slot] = nonce + cipher.encrypt(nonce, successor, aad)
    payload = b"".join(rows)
    return payload + dealer.sign(DOMAIN + b"capsule/" + digest + payload)


def translate_fixture_label(
    admitted: Link,
    authenticated_evaluator: bytes,
    dealer: Ed25519PublicKey,
    capsule: bytes,
    active: bytes,
    ledger: BurnLedger,
) -> bytes:
    """One pre-admitted single-edge cohort; output is only the active label."""
    try:
        # Local admission selects the one-use cohort before reading wire data.
        ledger.burn("rosetta-generated-label", 0, "edge", admitted.binding.material_id.hex())
    except (SQLiteError, SharedMPCError):
        # Refuse before translation. A failed ledger operation does not
        # confirm that the burn was recorded.
        raise IngressRefused("label link refused") from None
    try:
        if (
            not _word(authenticated_evaluator)
            or authenticated_evaluator != admitted.evaluator
            or type(capsule) is not bytes or len(capsule) != CAPSULE_BYTES
            or type(active) is not bytes or len(active) != 16
        ):
            raise IngressRefused("label link refused")
        digest = admitted.digest()
        payload, signature = capsule[:-64], capsule[-64:]
        dealer.verify(signature, DOMAIN + b"capsule/" + digest + payload)
        slot = active[-1] & 1
        row = payload[slot * ROW_BYTES:(slot + 1) * ROW_BYTES]
        cipher, aad = _row_cipher(digest, active, slot)
        return cipher.decrypt(row[:12], row[12:], aad)
    except (InvalidSignature, InvalidTag):
        raise IngressRefused("label link refused") from None
