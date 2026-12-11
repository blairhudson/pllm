"""Dry generated RMSNorm handoff. Grants carry no execution authority."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from threading import Lock

import numpy as np

from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_rmsnorm_screen as screen
from pllm.runtime.shared_context import ExactDecodeContext


_PROVISIONAL_PROOF_BYTES = 158_924_800
_resident = screen.resident
_key = _resident.key
_wide = _resident.wide


def _digest(domain, fields):
    encoded = json.dumps([f"pllm.bumblebee.dry-rmsnorm.{domain}.v1", fields], separators=(",", ":"))
    return sha256(encoded.encode("ascii")).hexdigest()


def _require_canonical(array, dtype, shape):
    if (type(array) is not np.ndarray or array.dtype.str != dtype or array.shape != shape
            or not array.flags.c_contiguous):
        raise ValueError("noncanonical generated array type, shape or order")


def _array_digest(array, dtype, shape):
    _require_canonical(array, dtype, shape)
    return _digest("array", [dtype, shape, "C", sha256(array.tobytes()).hexdigest()])


def _planes_digest(planes):
    _wide.validate_radix_activation_planes(planes)
    for plane in planes:
        screen.box._require_bytes_backing(plane)
    return tuple(_array_digest(plane, "|i1", (_key.WIDTH,)) for plane in planes)


@dataclass(frozen=True)
class _Pins:
    fixture: str
    gamma: str
    contract: str
    execution: str


@dataclass(frozen=True)
class _Role:
    owner: object
    peer: bytes


@dataclass(frozen=True, eq=False)
class _Grant:
    role: int
    binding: str


def _freeze_fixture(inputs, gamma, sources):
    if (type(sources) is not tuple or len(sources) != 3
            or any(type(pair) is not tuple or len(pair) != 2 for pair in sources)):
        raise ValueError("invalid dry RMSNorm projection sources")
    flat = (inputs, gamma, *(array for projection in sources for array in projection))
    shapes = [(len(_key.SCHEDULE), _key.WIDTH), (_key.WIDTH,)]
    for channels in (_key.CHANNELS, _key.CHANNELS, _key.WIDTH):
        shapes.extend(((channels, _key.WIDTH), (channels,)))
    frozen = []
    for array, shape in zip(flat, shapes, strict=True):
        _require_canonical(array, "<f4", shape)
        frozen.append(_resident._source_array(array, shape))
    raw, gamma, kw, kb, vw, vb, qw, qb = frozen
    return raw, gamma, ((kw, kb), (vw, vb), (qw, qb))


def _fixture_pins(raw, gamma, sources, epsilon):
    book = _wide.codebook("radix255", gamma)
    gamma_pin = _array_digest(gamma, "<f4", (_key.WIDTH,))
    fixture = _digest("fixture", [_array_digest(raw, "<f4", raw.shape), gamma_pin,
                                  tuple(tuple(_array_digest(a, "<f4", a.shape) for a in projection)
                                        for projection in sources)])
    slack = Fraction(_wide.DOMAIN_SLACK)
    contract = _digest("contract", [
        "generated-layer0-input-rmsnorm", screen.NORMALIZATION, (epsilon.numerator, epsilon.denominator),
        np.asarray(float(epsilon), dtype="<f4").tobytes().hex(), gamma_pin,
        _key.WIDTH, (slack.numerator, slack.denominator), "zero-gamma-zero",
        "nearest-even", book.profile, (book.scale.numerator, book.scale.denominator),
        _wide.RADIX, _wide.PROFILES[book.profile], _key.SCHEDULE, _wide.RADIX_FLOOR_BITS,
    ])
    return fixture, gamma_pin, contract


def _execution_pin(prepared):
    owner = prepared.composition
    _, bindings, products, packed, steps, _, k_rows = prepared.keys
    q = owner.projection
    if (bindings != owner.kv.keys or tuple(row for row, _ in k_rows) != owner.kv.keys
            or tuple((row.phase, row.position) for row, _ in k_rows) != _key.SCHEDULE
            or (q.phase, q.position) != ("decode", 4)
            or prepared.query_planes is not k_rows[-1][1]):
        raise ValueError("dry RMSNorm Q/K position-4 row handle differs")
    emitted = prepared.rows
    _require_canonical(emitted, "<f4", (len(_key.SCHEDULE), _key.WIDTH))
    screen.box._require_bytes_backing(emitted)
    rows = tuple((row.phase, row.position, row.operation().hex(), row.floor_scale,
                  _array_digest(values, "<f4", (_key.WIDTH,)), _planes_digest(planes))
                 for (row, planes), values in zip(k_rows, emitted, strict=True))
    expected = tuple((product, planes[product.digits[0]], (row.phase, row.position))
                     for row, planes in k_rows for product in row.bfv_products())
    if any(actual != product or plane is not expected_plane or step != expected_step
           for (actual, plane, step), (product, expected_plane, expected_step)
           in zip(zip(products, packed, steps, strict=True), expected, strict=True)):
        raise ValueError("dry RMSNorm packed K input differs from sealed plane")
    return _digest("execution", [
        owner.operation().hex(), q.plan.hex(), q.session.hex(), q.request.hex(),
        rows, ("shared-K-index", len(rows) - 1, q.operation().hex(), q.floor_scale),
    ])


def _dry_quote(context):
    quote = generated.resource_quote(context, approved=True, pinned=False)
    subtotal = quote["subtotal_bytes"] + _PROVISIONAL_PROOF_BYTES
    margin = (subtotal + 3) // 4
    return {
        **quote, "provisional_rmsnorm_proof_bytes": _PROVISIONAL_PROOF_BYTES,
        "subtotal_bytes": subtotal, "margin_bytes": margin,
        "launch_available_bytes": subtotal + margin + quote["reserve_bytes"],
    }


class _DryHandoff:
    """One issued preparation, one claim, one all-or-nothing inert pair."""

    def __reduce_ex__(self, protocol):
        # Copying the issuer would fork the state protected by its lock.
        raise TypeError("dry RMSNorm issuers cannot be copied or serialized")

    def __init__(self, inputs, gamma, sources, *, pins, roles, session, request, epsilon=screen.EPSILON):
        if (type(pins) is not _Pins or type(epsilon) is not Fraction or epsilon != screen.EPSILON
                or type(roles) is not tuple or len(roles) != 2
                or any(type(role) is not _Role or role.owner is None or type(role.peer) is not bytes
                       or len(role.peer) != 32 or not any(role.peer) for role in roles)
                or roles[0].owner is roles[1].owner or roles[0].peer == roles[1].peer):
            raise ValueError("invalid dry RMSNorm independent expectations")
        raw, gamma, sources = _freeze_fixture(inputs, gamma, sources)
        if _fixture_pins(raw, gamma, sources, epsilon) != (pins.fixture, pins.gamma, pins.contract):
            raise ValueError("dry RMSNorm fixture, gamma or numeric contract differs")
        self._screen = screen._GeneratedScreen(raw, gamma, sources, session=session, request=request, epsilon=epsilon)
        self.prepared = self._screen._prepared
        if _execution_pin(self.prepared) != pins.execution:
            raise ValueError("dry RMSNorm ordered execution planes differ from pin")
        self._pins = pins
        self._roles = roles
        self._lock = Lock()
        self._state = "issued"
        self._grants = ()

    def claim(self, prepared, reprice):
        with self._lock:
            if prepared is not self._screen._prepared or self._state != "issued":
                raise ValueError("dry RMSNorm preparation not issued or already consumed")
            self._state = "retired"
        if _execution_pin(prepared) != self._pins.execution:
            raise ValueError("dry RMSNorm ordered execution planes differ from pin")
        report = self._screen.run(prepared)
        owner = prepared.composition
        values = owner.kv.values
        context = ExactDecodeContext(
            f"{owner.score_operation()}.sum", owner.projection.floor_scale * owner.kv.keys[0].floor_scale,
            report["intersected_bounds"], tuple(row.operation().hex() for row in values),
            values[0].floor_scale, tuple(row.floor_bounds for row in values),
        )
        quote = tuple(sorted(_dry_quote(context).items()))
        if reprice(quote) is not True:
            raise ValueError("dry RMSNorm reprice refused")
        if _execution_pin(prepared) != self._pins.execution:
            raise ValueError("dry RMSNorm ordered execution planes differ from pin")
        binding = _digest("claim", [
            self._pins.contract, self._pins.execution, context.operation("context"), quote,
            tuple(role.peer.hex() for role in self._roles),
        ])
        with self._lock:
            self._grants = tuple(_Grant(role, binding) for role in range(2))
            self._state = "claimed"
            return self._grants

    def bind_pair(self, first=None, second=None):
        """Each candidate is (grant, inert owner identity, independently pinned peer)."""
        with self._lock:
            if self._state != "claimed":
                raise ValueError("dry RMSNorm pair not claimable")
            # No valid grant survives either success or any partial pair fault.
            grants, self._grants = self._grants, ()
            self._state = "retired"
            for candidate, grant, expected in zip((first, second), grants, self._roles, strict=True):
                if (type(candidate) is not tuple or len(candidate) != 3 or candidate[0] is not grant
                        or candidate[1] is not expected.owner or type(candidate[2]) is not bytes
                        or candidate[2] != expected.peer):
                    raise ValueError("dry RMSNorm missing or wrong role grant, owner or peer")
            if _execution_pin(self._screen._prepared) != self._pins.execution:
                raise ValueError("dry RMSNorm ordered execution planes differ from pin")
