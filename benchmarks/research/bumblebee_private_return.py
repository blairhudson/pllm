"""Generated-only role-local inputs for pllm_garble::shared_coefficient_carry.

In-memory envelopes describe expected peers and work; equality is not peer
authentication. No key, ciphertext backend, or carry evaluator is loaded here.
"""

from dataclasses import dataclass, field
from operator import sub

from benchmarks.research import bumblebee_blinded_phase as phase
from benchmarks.research import bumblebee_packed_parity as packed


BFV_PROFILE = ("BFV", phase.DEGREE, phase.T, phase.DATA_MODULI, packed.KEY_MODULI, phase.SEAL_GAMMA)


@dataclass(frozen=True)
class Binding:
    plan: bytes
    mode: str
    key_epoch: bytes
    request: bytes
    profile: tuple = field(default=BFV_PROFILE, init=False)
    addresses: tuple = field(default=packed.PACKED_ADDRESSES, init=False)

    def __post_init__(self):
        if type(self.mode) is not str or self.mode not in packed.MODES:
            raise ValueError("unknown generated mode")
        for identity in (self.plan, self.key_epoch, self.request):
            if type(identity) is not bytes or len(identity) != 32:
                raise ValueError("malformed generated identity")


@dataclass(frozen=True)
class Opening:
    binding: Binding
    sender: str
    stage: str
    limbs: tuple = field(repr=False)


@dataclass(frozen=True)
class CarryInput:
    """Local words in packed address order: [lo36, hi36, quotient] per lane."""

    binding: Binding
    role: str
    words: tuple = field(repr=False)


def _canonical_limbs(limbs):
    return (
        type(limbs) is tuple and len(limbs) == len(phase.DATA_MODULI)
        and all(type(poly) is tuple and len(poly) == phase.DEGREE
                and all(type(value) is int and 0 <= value < modulus for value in poly)
                for poly, modulus in zip(limbs, phase.DATA_MODULI, strict=True))
    )


class _LocalReturn:
    def __init__(self, binding, state):
        if type(binding) is not Binding:
            raise ValueError("missing generated binding")
        self._binding = binding
        self._state = state
        self._offered = False

    def abort(self):
        self._state = None

    def offer(self):
        if self._state is None or self._offered:
            self.abort()
            raise ValueError("local return already offered or retired")
        self._offered = True
        try:
            limbs = self._opening(self._state)
            return Opening(self._binding, self.role, self.stage, limbs)
        except BaseException:
            self.abort()
            raise

    def finish(self, peer):
        state = self._state
        self.abort()
        if state is None or not self._offered:
            raise ValueError("local return not offered or retired")
        if (
            type(peer) is not Opening
            or type(peer.binding) is not Binding
            or peer.binding != self._binding
            or type(peer.sender) is not str
            or peer.sender != self.peer_role
            or type(peer.stage) is not str
            or peer.stage != self.peer_stage
            or not _canonical_limbs(peer.limbs)
        ):
            raise ValueError("unexpected generated opening")
        limbs = self._phase_share(state, peer.limbs)
        words = tuple(
            phase.local_words(packed.crt(limbs[0][lane], limbs[1][lane]), phase.Q, phase.T,
                              phase.LIMB_BITS, round_here=self.role == "provider")
            for _, lane in self._binding.addresses
        )
        return CarryInput(self._binding, self.role, words)


class ProviderReturn(_LocalReturn):
    role, stage = "provider", "c1-minus-a"
    peer_role, peer_stage = "client", "secret-minus-b"

    def __init__(self, binding, c0, c1, a, cp):
        if not all(map(_canonical_limbs, (c0, c1, a, cp))):
            raise ValueError("noncanonical provider limbs")
        super().__init__(binding, (c0, c1, a, cp))

    def _opening(self, state):
        _, c1, a, _ = state
        return tuple(phase.combine(q, sub, c, mask)
                     for q, c, mask in zip(phase.DATA_MODULI, c1, a, strict=True))

    def _phase_share(self, state, peer_limbs):
        c0, _, a, cp = state
        return tuple(phase.provider_phase_share(q, c, mask, product, e)
                     for q, c, mask, product, e in zip(phase.DATA_MODULI, c0, a, cp, peer_limbs, strict=True))


class ClientReturn(_LocalReturn):
    role, stage = "client", "secret-minus-b"
    peer_role, peer_stage = "provider", "c1-minus-a"

    def __init__(self, binding, secret, b, cc):
        if (type(secret) is not tuple or len(secret) != phase.DEGREE
                or any(type(s) is not int or s not in (-1, 0, 1) for s in secret)
                or not _canonical_limbs(b) or not _canonical_limbs(cc)):
            raise ValueError("invalid client secret or limbs")
        super().__init__(binding, (secret, b, cc))

    def _opening(self, state):
        secret, b, _ = state
        return tuple(phase.combine(q, sub, secret, mask)
                     for q, mask in zip(phase.DATA_MODULI, b, strict=True))

    def _phase_share(self, state, peer_limbs):
        secret, _, cc = state
        return tuple(phase.client_phase_share(q, secret, product, d)
                     for q, product, d in zip(phase.DATA_MODULI, cc, peer_limbs, strict=True))
