"""Exact public dyadic rewrites after a party-local ring64 Beaver product."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import prod

from .shared_carry import carry_tree_schedule
from .shared_mpc import SharedMPCError, SharedTensor, _bounded_elements, _shape, ring_opening_payload_bytes
from .shared_party import SharedComputeParty


def common_dyadic_factor(coefficients: tuple[int, ...], scale: int) -> int:
    """Largest power of two dividing every coefficient and the dyadic scale."""
    return min(scale, min((abs(c) & -abs(c) for c in coefficients if c), default=scale))


@dataclass(frozen=True, slots=True)
class _Floor:
    name: str
    bits: int
    bound: int


@dataclass(frozen=True, slots=True)
class ExactProductRescale:
    """Compute ``((left * right) // scale) * coefficients // scale``.

    Coefficients are public, per last-axis lane. Bounds are certified by the
    calling graph; they are not range proofs over the supplied private shares.
    ``cancel`` reduces the second shift by a common power of two. ``fuse``
    removes the first floor as well, only for zero or positive dyadic
    coefficients at most ``scale``. Both preserve signed floor.
    """

    shape: tuple[int, ...]
    scale: int
    left_bound: int
    right_bound: int
    coefficients: tuple[int, ...]
    rewrite: str
    broadcast_right: bool = False
    prefix: str = "product-rescale"
    digest: str = field(init=False)
    _multiplier: tuple[int, ...] = field(init=False, repr=False)
    _floors: tuple[_Floor, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.shape) is not tuple or not self.shape:
            raise SharedMPCError("product rescale requires a fixed non-scalar shape")
        _bounded_elements(_shape(self.shape), 16_384)
        if (
            type(self.scale) is not int or not 2 <= self.scale <= 1 << 61
            or self.scale & (self.scale - 1) or type(self.broadcast_right) is not bool
            or type(self.prefix) is not str or not self.prefix
            or type(self.coefficients) is not tuple or len(self.coefficients) != self.shape[-1]
            or any(type(c) is not int or not -(1 << 63) <= c < 1 << 63 for c in self.coefficients)
            or self.rewrite not in ("separate", "cancel", "fuse")
            or any(type(b) is not int or not 0 < b < 1 << 62
                   for b in (self.left_bound, self.right_bound))
        ):
            raise SharedMPCError("invalid product rescale scale, coefficients, bounds or rewrite")

        bits = self.scale.bit_length() - 1
        raw_bound = self.left_bound * self.right_bound
        normalized_bound = (raw_bound + self.scale - 1) // self.scale
        original_bound = normalized_bound * max(map(abs, self.coefficients))
        if max(raw_bound, original_bound) >= 1 << 62:
            raise SharedMPCError("original product rescale exceeds the strict signed gap")

        # Include the denominator when taking the common dyadic factor, so
        # this also handles a zero vector and exact integral public scaling.
        factor = 1
        if self.rewrite != "separate":
            factor = common_dyadic_factor(self.coefficients, self.scale)
        if self.rewrite == "cancel" and factor == 1:
            raise SharedMPCError("public coefficients have no common dyadic factor to cancel")
        multiplier = tuple(c // factor for c in self.coefficients)
        trailing_bits = bits - (factor.bit_length() - 1)
        if self.rewrite == "fuse":
            if any(c < 0 or c > self.scale or c & (c - 1) for c in self.coefficients):
                raise SharedMPCError("adjacent floor fusion requires zero or positive dyadic coefficients at most scale")
            # For a lane with coefficient 2**k, the two original floors
            # equal floor(raw / 2**(2*bits-k)). Align those shifts by locally
            # multiplying the unrounded product by each reduced coefficient.
            fused_bound = raw_bound * max(multiplier)
            floors = (_Floor("fused", bits + trailing_bits, max(1, fused_bound)),)
        else:
            floors = (_Floor("product", bits, raw_bound),)
            if trailing_bits:
                bound = normalized_bound * max(map(abs, multiplier))
                floors += (_Floor("public", trailing_bits, max(1, bound)),)
        if any(
            f.bound >= 1 << 62 or not 1 <= f.bits <= 62 or prod(self.shape) * f.bits > 1_048_576
            for f in floors
        ):
            raise SharedMPCError("rewritten product rescale exceeds the signed gap or shift capacity")
        # Commit both the public numeric contract and the selected schedule.
        manifest = ("pllm.exact-product-rescale.v1", self.prefix, self.shape, self.scale, self.left_bound,
                    self.right_bound, self.coefficients, self.rewrite, self.broadcast_right)
        object.__setattr__(self, "digest", sha256(json.dumps(manifest).encode()).hexdigest())
        object.__setattr__(self, "_multiplier", multiplier)
        object.__setattr__(self, "_floors", floors)

    @property
    def product_id(self) -> str:
        return f"{self.digest}.multiply"

    @property
    def right_shape(self) -> tuple[int, ...]:
        return (*self.shape[:-1], 1) if self.broadcast_right else self.shape

    def schedule(self) -> tuple[tuple[tuple[str, tuple[int, ...], int], ...], dict[str, tuple[int, ...]]]:
        """Return ordered floor slots and core Beaver shapes for exact admission."""
        return (tuple((f"{self.digest}.{f.name}", self.shape, f.bits) for f in self._floors),
                {self.product_id: self.shape})

    async def run(
        self, party: SharedComputeParty, left: SharedTensor, right: SharedTensor,
    ) -> SharedTensor:
        """Execute only the selected rewrite, with one local share per party."""
        rt = party.runtime
        peer = party.peer
        source = party.preprocessing
        floors, _ = self.schedule()
        try:
            admission = source.exact_admission
            methods = {
                "exact": ("beaver",),
                "fss": ("fss",),
                "fss_lowbits_exact_highbits": ("fss", "hybrid"),
                "fss_lowbits_tree_highbits": ("fss", "hybrid_tree"),
            }.get(party.truncation_method, ())
            if (
                not methods or admission is None
                or left.shape != self.shape or right.shape != self.right_shape
                or any(t.scale != self.scale or t.party != rt.party or t.session_id != rt.session_id
                       for t in (left, right))
            ):
                raise SharedMPCError("product rescale input or exact admission differs")
            names = {name for name, _, _ in floors}
            slots = tuple(s for s in admission.slots if s.operation_id in names)
            # Operation IDs commit the plan's arithmetic and instance prefix.
            # The enclosing graph can admit other components' slots as well.
            if tuple((s.operation_id, s.shape, s.bits) for s in slots) != floors:
                raise SharedMPCError("product rescale floors differ from exact admission")
            openings = [(self.product_id, self.shape, True)]
            for slot in slots:
                if slot.method not in methods:
                    raise SharedMPCError("product rescale floor kernel differs from exact admission")
                preflight = (source.preflight_exact_truncation if slot.method == "beaver"
                             else source.preflight_fss_truncation)
                preflight(rt.session_id, slot.operation_id, slot.shape, rt.party, slot.bits)
                openings.append((slot.operation_id, slot.shape, False))
                if slot.method == "hybrid_tree":
                    carries = carry_tree_schedule(slot.operation_id, slot.shape, slot.bits - slot.low_bits)
                else:
                    first = 1 if slot.method == "beaver" else slot.low_bits or slot.bits
                    carries = ((f"{slot.operation_id}.carry.{bit}", slot.shape)
                               for bit in range(first, slot.bits))
                openings.extend((name, dims, True) for name, dims in carries)
            rounds = len(openings) + sum(slot.method != "beaver" for slot in slots)
            if peer.stats.sent_frames + rounds > peer.state.commitment.maximum_operations:
                raise SharedMPCError("product rescale exceeds peer operation budget")
            for operation, shape, multiply in openings:
                if (
                    prod(shape) > party.max_opening_elements
                    or ring_opening_payload_bytes(rt.session_id, operation, rt.party, shape,
                                                  multiply=multiply) > peer.max_payload_bytes
                ):
                    raise SharedMPCError("product rescale opening exceeds peer limit")

            await peer.handshake()
            if self.broadcast_right:
                right = rt.broadcast_last(right, self.shape[-1], f"{self.digest}.broadcast")
            value = await party.multiply(left, right, self.product_id)
            if self.rewrite == "fuse":
                value = rt.mul_public_tensor(value, self._multiplier, f"{self.digest}.public")
            for (name, _, bits), contract in zip(floors, self._floors, strict=True):
                # Physical denominator determines the temporary scale; the
                # semantic output always stays at the original fixed scale.
                value = rt.reinterpret_scale(value, self.scale << bits, f"{name}.scaled")
                value = await party.truncate(value, name, bits=bits, signed_bound=contract.bound)
                if contract.name == "product":
                    value = rt.mul_public_tensor(value, self._multiplier, f"{self.digest}.public")
            return value
        except BaseException as exc:
            source.cancel()
            peer.state.abort(f"product rescale failed: {type(exc).__name__}")
            raise
