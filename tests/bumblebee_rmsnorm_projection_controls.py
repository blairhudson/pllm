"""Pure regression at the generated Q/KV encoding and reply seams."""

from contextlib import ExitStack
from copy import copy
import json
from unittest.mock import patch

import numpy as np

from bumblebee_rmsnorm_handoff_controls import _candidates, _forbidden, _issue, _refuse, _roles, handoff


SESSION, REQUEST = b"s" * 32, b"r" * 32
KEY, WIRE = handoff._key, handoff._resident.handoff


def _enroll(roles, **issue):
    dry = _issue(roles, **issue)
    grants = dry.claim(dry.prepared, lambda quote: dict(quote)["provisional_rmsnorm_proof_bytes"] == 158_924_800)
    pair = _candidates(grants, roles)
    enrolled = dry.enroll(*pair)
    _refuse("not claimable", lambda: dry.enroll(*pair))
    return dry.prepared, enrolled


def _expected(prepared):
    kv = prepared.composition.kv
    return tuple(product for k, v in zip(kv.keys, kv.values, strict=True)
                 for binding in (k, v) for product in binding.bfv_products()) + prepared.composition.projection.bfv_products()


def _dispatch(enrolled, product, *, inspect=lambda plane: None, saved=None, second=True):
    def encode(plane, client, provider):
        assert plane.dtype == np.int8 and plane.shape == (KEY.WIDTH,) and not plane.flags.writeable
        inspect(plane)
        if saved is not None:
            saved.extend((client, provider))
        marker = np.zeros(product.projection.shape, dtype=KEY.linear.SHARE_DTYPE)
        client(marker)
        if second:
            provider(marker)

    return enrolled.dispatch(product, encode)


def _accept(enrolled, roles, role, reply, *, session=SESSION, request=REQUEST):
    return enrolled.accept(role, roles[role].owner, roles[role].peer, session, request, *reply)


def _pair(enrolled, roles, replies):
    # Arrival order is role-local; the next product still needs both.
    for role in (1, 0):
        _accept(enrolled, roles, role, replies[role])


def _foreign_source(roles):
    fixture = handoff.generated.fixture()
    fixture[0][-1] *= np.float32(-1)
    raw, gamma, *sources = fixture
    sources = tuple(sources)
    # Independent synthetic fixture authority, established before admission.
    produced = handoff.screen._GeneratedScreen(raw, gamma, sources, session=SESSION, request=REQUEST)
    pins = handoff._Pins(*handoff._fixture_pins(raw, gamma, sources, handoff.screen.EPSILON),
                         handoff._execution_pin(produced._prepared))
    return _enroll(roles, inputs=fixture, pins=pins)


def main():
    roles = _roles()
    prepared, enrolled = _enroll(roles)
    products = _expected(prepared)
    saved, observed = [], []
    assert len(products) == 44
    handles = {(row.phase, row.position): planes for row, planes in prepared.keys[-1]}
    for index in range(32, 40):
        assert enrolled._kv_rows[index] is enrolled._query_planes[products[index].digits[0]]
    for i, product in enumerate(products):
        step = product.projection.phase, product.projection.position
        expected = handles[step][product.digits[0]]

        def inspect(plane):
            assert np.shares_memory(plane, expected)
            if step == KEY.SCHEDULE[-1]:
                observed.append(plane.base)

        replies = _dispatch(enrolled, product, inspect=inspect, saved=saved if i == 0 else None)
        if i == 1:
            _refuse("stale sender", lambda: saved[0](None))
        _pair(enrolled, roles, replies)
    assert len(observed) == 12 and all(observed[i] is observed[i + 4] is observed[i + 8] for i in range(4))
    enrolled.close()
    faults = {
        "completed_replay": _refuse("already retired", lambda: _accept(enrolled, roles, 0, replies[0])),
        "late_callback": _refuse("stale sender", lambda: saved[1](None)),
        "copy": _refuse("cannot be copied", lambda: copy(enrolled), error_type=TypeError),
    }

    first = products[0]
    for case in ("session", "request", "body", "operation", "ticket", "role_swap", "role", "owner", "peer",
                 "duplicate", "missing_ingress", "missing_sender", "cursor"):
        _, attempt = _enroll(roles)
        saved = []
        if case == "missing_sender":
            faults[case] = _refuse("missing sender", lambda: _dispatch(attempt, first, saved=saved, second=False))
        else:
            pair = _dispatch(attempt, first, saved=saved)
            ticket, frame = pair[0]
            body_swap = bytearray(frame)
            body_swap[-KEY.linear.SHARE_DTYPE.itemsize] = 1
            body_swap = bytes(body_swap)
            altered = frame
            if case == "operation":
                other = products[1]
                marker = np.zeros(other.projection.shape, dtype=KEY.linear.SHARE_DTYPE)
                altered = WIRE.radix_frame(other.projection, 0, other.digits, marker,
                                           join=prepared.composition.operation())
            controls = {
                "session": ("attribution", lambda: _accept(attempt, roles, 0, pair[0], session=b"x" * 32)),
                "request": ("attribution", lambda: _accept(attempt, roles, 0, pair[0], request=b"x" * 32)),
                "body": ("bytes differ", lambda: _accept(attempt, roles, 0, (ticket, body_swap))),
                "operation": ("frame binding", lambda: _accept(attempt, roles, 0, (ticket, altered))),
                "ticket": ("attribution", lambda: _accept(attempt, roles, 0, (object(), frame))),
                "role_swap": ("attribution", lambda: _accept(attempt, roles, 1, pair[0])),
                "role": ("role, owner or peer", lambda: attempt.accept(True, roles[0].owner, roles[0].peer,
                                                                       SESSION, REQUEST, *pair[0])),
                "owner": ("role, owner or peer", lambda: attempt.accept(0, object(), roles[0].peer,
                                                                        SESSION, REQUEST, *pair[0])),
                "peer": ("role, owner or peer", lambda: attempt.accept(0, roles[0].owner, roles[1].peer,
                                                                       SESSION, REQUEST, *pair[0])),
                "duplicate": ("attribution", lambda: _accept(attempt, roles, 0, pair[0])),
                "missing_ingress": ("missing delivery", attempt.close),
                "cursor": ("dispatch order", lambda: _dispatch(attempt, products[1])),
            }
            if case in ("duplicate", "missing_ingress", "cursor"):
                _accept(attempt, roles, 0, pair[0])
            faults[case] = _refuse(*controls[case])
            if case in ("role", "owner", "peer"):
                # Unauthenticated outsiders cannot burn the enrolled owner.
                _pair(attempt, roles, pair)
                _refuse("missing delivery", attempt.close)
            faults[f"{case}_retired"] = _refuse("already retired", lambda: _dispatch(attempt, first))
        faults[f"{case}_late"] = _refuse("stale sender", lambda: saved[1](None))

    # Cancellation during encoding cannot be undone by an in-flight sender.
    _, inflight = _enroll(roles)

    def cancel(plane, client, provider):
        _refuse("missing delivery", inflight.close)
        _refuse("stale sender", lambda: provider(None))

    faults["inflight_cancel"] = _refuse("missing sender", lambda: inflight.dispatch(first, cancel))
    _, duplicated = _enroll(roles)

    def repeat(plane, client, provider):
        marker = np.zeros(first.projection.shape, dtype=KEY.linear.SHARE_DTYPE)
        client(marker)
        _refuse("duplicate sender", lambda: client(marker))
        _refuse("stale sender", lambda: provider(marker))

    faults["duplicate_sender"] = _refuse("missing sender", lambda: duplicated.dispatch(first, repeat))

    for target, role in ((32, 0), (40, 1)):  # First final-K and first Q product.
        original, local = _enroll(roles)
        changed, foreign = _foreign_source(roles)
        assert _expected(original) == _expected(changed)
        assert not np.array_equal(original.query_planes[0], changed.query_planes[0])
        for product in products[:target]:
            _pair(local, roles, _dispatch(local, product))
            _pair(foreign, roles, _dispatch(foreign, product))
        local_pair = _dispatch(local, products[target])
        foreign_pair = _dispatch(foreign, products[target])
        assert local_pair[role][1] == foreign_pair[role][1]
        faults[f"same_byte_foreign_{target}"] = _refuse(
            "attribution", lambda: _accept(local, roles, role, foreign_pair[role]),
        )
        _refuse("already retired", lambda: _accept(local, roles, role, local_pair[role]))
        _pair(foreign, roles, foreign_pair)
        _refuse("missing delivery", foreign.close)
    print(json.dumps({"products": len(products), "accepted_inert_replies": len(products) * 2,
                      "terminal_k_q_shared_planes": True, "faults": faults}, indent=2, sort_keys=True))


if __name__ == "__main__":
    with ExitStack() as blocked:
        for name in ("pllm.runtime.shared_mpc.ReferenceDealer", "subprocess.Popen", "os.posix_spawn", "os.fork",
                     "socket.socketpair", "multiprocessing.Pipe", "threading.Thread.start"):
            blocked.enter_context(patch(name, _forbidden))
        for module, name in ((KEY, "_read_bounded_checkpoint"), (handoff._resident, "_read_joined_source"),
                             (WIRE.NativeKeyCache, "__init__")):
            blocked.enter_context(patch.object(module, name, _forbidden))
        main()
