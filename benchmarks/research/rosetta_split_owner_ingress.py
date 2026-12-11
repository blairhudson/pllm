"""Generated-only owner attestation; no MPC execution or Q25 publication.

The verifier receives signatures over hiding commitments, never their openings.
This authenticates which owner committed, not the share's origin or its use by
a later secure computation. No HE, LWE, or HYBRID keys are constructed here.
"""

import sqlite3
from dataclasses import dataclass
from hashlib import sha256
from struct import pack

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from benchmarks.research.rosetta_split_owner import M, Q25
from pllm.runtime.shared_mpc import BurnLedger, SharedMPCError

_DOMAIN = b"pllm/rosetta/split-owner-ingress/v1/"
FRAME_BYTES = 32 + 64


def _word(value: bytes) -> bool:
    return type(value) is bytes and len(value) == 32


@dataclass(frozen=True, slots=True)
class IngressBinding:
    """Fixed-width public fields from a locally admitted issuance.

    ``source`` commits the exact dense carrier and its descriptor. ``plan``
    commits the numeric and execution profile; epochs identify key domains and
    key generations. ``owner_keys`` are pinned by issuance, never by a frame.
    """

    request: bytes
    source: bytes
    plan: bytes
    source_epoch: bytes
    target_epoch: bytes
    material_id: bytes
    lane: int
    owner_keys: tuple[bytes, bytes]

    def __post_init__(self) -> None:
        if (
            type(self.owner_keys) is not tuple
            or len(self.owner_keys) != 2
            or self.owner_keys[0] == self.owner_keys[1]
            or self.source_epoch == self.target_epoch
            or type(self.lane) is not int
            or not 0 <= self.lane < 1 << 32
            or not all(_word(value) for value in (
                self.request, self.source, self.plan, self.source_epoch,
                self.target_epoch, self.material_id, *self.owner_keys,
            ))
        ):
            raise ValueError("invalid split-owner issuance")

    def digest(self) -> bytes:
        return sha256(
            _DOMAIN + b"binding/" + pack(">IQQ", self.lane, M, Q25)
            + self.request + self.source + self.plan + self.source_epoch
            + self.target_epoch + self.material_id + b"".join(self.owner_keys)
        ).digest()


def _statement(binding_digest: bytes, role: int) -> bytes:
    return _DOMAIN + b"attest/" + binding_digest + bytes([role])


def _phase_prefix(binding_digest: bytes, role: int) -> bytes:
    return _DOMAIN + b"phase/" + binding_digest + bytes([role])


def _phase_preimage(binding_digest: bytes, role: int, phase: int, blind: bytes) -> bytes:
    if (
        type(role) is not int
        or role not in (0, 1)
        or type(phase) is not int
        or not 0 <= phase < M
        or not _word(blind)
    ):
        raise ValueError("invalid split-owner input")
    return _phase_prefix(binding_digest, role) + blind + pack(">Q", phase)


def attest_owner_input(
    binding: IngressBinding, role: int, signer: Ed25519PrivateKey, phase: int, blind: bytes,
) -> bytes:
    """Owner-side only. Caller keeps the phase and a fresh private 32-byte blind."""
    digest = binding.digest()
    preimage = _phase_preimage(digest, role, phase, blind)
    if signer.public_key().public_bytes_raw() != binding.owner_keys[role]:
        raise ValueError("invalid split-owner input")
    commitment = sha256(preimage).digest()
    return commitment + signer.sign(_statement(digest, role) + commitment)


class IngressRefused(ValueError):
    """Fixed public refusal with no owner or failure-position diagnostics."""


@dataclass(frozen=True, slots=True)
class AttestedOwnerInputs:
    """Public record, neither a share-bearing value nor authorization to publish."""

    binding_digest: bytes
    commitments: tuple[bytes, bytes]


def admit_owner_inputs(
    issued: IngressBinding, frames: tuple[bytes, bytes], ledger: BurnLedger,
) -> AttestedOwnerInputs:
    """Verify one locally admitted pair. Never select an issuance from wire data."""
    try:
        # One atomic burn owns both roles. Keep the ledger key independent of
        # context fields so a material ID cannot be reused under any new binding.
        ledger.burn("rosetta-split-owner", 0, "ingress-pair", issued.material_id.hex())
        if (
            type(frames) is not tuple
            or len(frames) != 2
            or any(type(frame) is not bytes or len(frame) != FRAME_BYTES for frame in frames)
        ):
            raise IngressRefused("split-owner ingress refused")
        digest = issued.digest()
        commitments = (frames[0][:32], frames[1][:32])
        for role, (key, frame, commitment) in enumerate(
            zip(issued.owner_keys, frames, commitments, strict=True)
        ):
            Ed25519PublicKey.from_public_bytes(key).verify(
                frame[32:], _statement(digest, role) + commitment,
            )
    except (InvalidSignature, SharedMPCError, sqlite3.Error):
        raise IngressRefused("split-owner ingress refused") from None
    return AttestedOwnerInputs(digest, commitments)
