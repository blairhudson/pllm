"""Generated-only ROSETTA committed-input relation and literal circuit wire floor.

Only call the clear verifier with public fixture witnesses. It models an
internal circuit check; it is not transport, secure computation or admission.
"""

from hashlib import sha256
from hmac import compare_digest

from benchmarks.research.rosetta_split_owner_ingress import (
    AttestedOwnerInputs,
    IngressBinding,
    IngressRefused,
    _phase_prefix,
    _phase_preimage,
)

# Shared reference limit, crates/pllm-garble/src/shared_circuit.rs.
SHARED_CIRCUIT_MAX_WIRES = 65_536


def check_fixture_openings(
    issued: IngressBinding,
    attested: AttestedOwnerInputs,
    openings: tuple[tuple[int, bytes], tuple[int, bytes]],
) -> None:
    """Match both public test witnesses to ordered, already admitted commitments."""
    digest = issued.digest()
    if attested.binding_digest != digest or type(openings) is not tuple or len(openings) != 2:
        raise IngressRefused("split-owner opening refused")
    try:
        actual = tuple(
            sha256(_phase_preimage(digest, role, phase, blind)).digest()
            for role, (phase, blind) in enumerate(openings)
        )
    except (TypeError, ValueError):
        raise IngressRefused("split-owner opening refused") from None
    left = compare_digest(actual[0], attested.commitments[0])
    right = compare_digest(actual[1], attested.commitments[1])
    if not (left and right):
        raise IngressRefused("split-owner opening refused")


def literal_sha256_wire_floor() -> int:
    """Lower bound for two independent SHA-256 checks using full ripple adds.

    Fold whole public prefix blocks. In each remaining block price only five
    32-bit additions per round: h+Σ1, then +Ch, Σ0+Maj, d+T1, T1+T2.
    Ignore the other T1 terms, message expansion, feed-forward, digest checks,
    and all ingress arithmetic. This prices a specified direct lowering, not
    all SHA-256 circuits.
    """
    digest = bytes(32)
    prefix_bytes = len(_phase_prefix(digest, 0))
    message_bytes = len(_phase_preimage(digest, 0, 0, bytes(32)))
    padded_blocks = (message_bytes + 1 + 8 + 63) // 64
    private_blocks = padded_blocks - prefix_bytes // 64
    # BooleanCircuitBuilder::add_unsigned allocates one initial carry wire
    # and five gate-output wires per bit, even when dropping the final carry.
    return 2 * private_blocks * 64 * 5 * (1 + 5 * 32)


if __name__ == "__main__":
    print(
        f"ROSETTA source model: literal two-owner SHA-256 checks require "
        f">= {literal_sha256_wire_floor():,} wires; shared cap "
        f"{SHARED_CIRCUIT_MAX_WIRES:,}"
    )
