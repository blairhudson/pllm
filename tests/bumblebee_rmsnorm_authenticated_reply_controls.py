"""In-memory authentication discriminator for generated radix replies."""

from contextlib import ExitStack
from dataclasses import replace
import json
from math import isfinite
from secrets import token_bytes
from unittest.mock import patch

from bumblebee_rmsnorm_projection_controls import (
    KEY, REQUEST, SESSION, WIRE, _accept, _dispatch, _enroll, _expected, _forbidden, _refuse, _roles, handoff,
)
from pllm.runtime.framing import PREFIX
from pllm.runtime.protocol import ProtocolEnvelope, ProtocolError


KIND = "generated.bfv.radix255-residue.v1"
MODEL = KEY.linear.MODEL


class _AuthenticatedLocal(handoff._LocalProjection):
    """Transport seam for this test only; no envelope serialization or sender provisioning."""

    def __init__(self, prepared, roles, lock, *, expected):
        super().__init__(prepared, roles, lock)
        self._expected = expected
        self._channel = token_bytes(32)
        self._reply_keys = token_bytes(32), token_bytes(32)
        self._reverse_keys = token_bytes(32), token_bytes(32)

    def _retire(self):
        super()._retire()
        self._reply_keys = self._reverse_keys = ()

    def _seal_reply(self, role, product, index, frame):
        binding = product.projection
        self._bound(frame, binding)
        return ProtocolEnvelope.create(
            request_id=binding.request.hex(), session_id=binding.session.hex(),
            model=MODEL, kind=KIND, sequence=index, payload=frame,
            metadata={
                "plan": binding.plan, "channel": self._channel, "sender": role,
                "sink": f"role-{role}-ingress", "operation": binding.product_order().operation(*product.digits),
            },
            key=self._reply_keys[role],
        )

    @staticmethod
    def _bound(frame, binding):
        limit = PREFIX.size + KEY.linear.SHARE_HEADER_LIMIT + binding.heads * KEY.DIM * KEY.linear.SHARE_DTYPE.itemsize
        if type(frame) is not bytes or not PREFIX.size <= len(frame) <= limit:
            raise ProtocolError("envelope body outside radix bound")

    def _open_reply(self, role, product, index, reply):
        if type(reply) is not ProtocolEnvelope:
            raise ProtocolError("expected authenticated reply")
        expected = self._expected[index]
        self._bound(reply.payload, expected.projection)
        metadata = {
            "plan": expected.projection.plan, "channel": self._channel, "sender": role,
            "sink": ("role-0-ingress", "role-1-ingress")[role],
            "operation": expected.projection.product_order().operation(*expected.digits),
        }
        fields = (
            (reply.request_id, REQUEST.hex()), (reply.session_id, SESSION.hex()),
            (reply.model, MODEL), (reply.kind, KIND), (reply.sequence, index),
        )
        if (any(type(value) is not type(wanted) or value != wanted for value, wanted in fields)
                or type(reply.metadata) is not dict or len(reply.metadata) != len(metadata)
                or any(type(reply.metadata.get(name)) is not type(wanted) or reply.metadata[name] != wanted
                       for name, wanted in metadata.items())
                or type(reply.nonce) is not bytes or len(reply.nonce) != 16
                or type(reply.mac) is not bytes or len(reply.mac) != 32
                or type(reply.created_at) is not float or not isfinite(reply.created_at)):
            raise ProtocolError("authenticated reply context differs")
        # Verify an owned snapshot of mutable envelope metadata. Payload is the
        # same immutable bytes object produced at the trusted completion.
        verified = replace(reply, metadata=metadata)
        verified.verify(self._reply_keys[role])
        return verified.payload


def main():
    roles = _roles()
    reference, unused = _enroll(roles)
    _refuse("missing delivery", unused.close)
    products = _expected(reference)
    assert len(products) == 44

    def begin():
        def create(prepared, owners, lock):
            return _AuthenticatedLocal(prepared, owners, lock, expected=products)

        with patch.object(handoff, "_LocalProjection", create):
            return _enroll(roles)[1]

    attempt = begin()
    saved = []
    for ordinal, product in enumerate(products):
        pair = _dispatch(attempt, product, saved=saved if ordinal == 0 else None)
        for role in (1, 0):
            envelope = pair[role][1]
            assert envelope.payload is attempt._replies[role][2]
            with patch.object(WIRE, "_check_radix_reply", wraps=WIRE._check_radix_reply) as validate:
                _accept(attempt, roles, role, pair[role])
            validate.assert_called_once()
            assert validate.call_args.args[-1] is envelope.payload
            assert attempt._cursor == ordinal + int(role == 0)
    attempt.close()
    assert not attempt._reply_keys and not attempt._reverse_keys
    faults = {
        "success_replay": _refuse("already retired", lambda: _accept(attempt, roles, 0, pair[0])),
        "success_late_sender": _refuse("stale sender", lambda: saved[0](None)),
    }

    for case in (
        "changed_body", "reflection", "cross_sink", "cross_request", "cross_session", "cross_plan",
        "cross_channel", "cross_sender", "cross_operation", "wrong_kind", "future_ordinal", "oversize",
        "signed_bad_frame", "signed_changed_residue", "duplicate", "early_dispatch", "missing_second",
        "wrong_second",
    ):
        attempt = begin()
        saved = []
        pair = _dispatch(attempt, products[0], saved=saved)
        role = int(case == "wrong_second")
        receipt, envelope = pair[role]
        key = attempt._reply_keys[role]
        altered_body = envelope.payload[:-1] + bytes([envelope.payload[-1] ^ 1])
        if case in ("duplicate", "missing_second", "early_dispatch", "wrong_second"):
            _accept(attempt, roles, 0, pair[0])
        metadata = {
            "cross_sink": ("sink", "role-1-ingress"),
            "cross_plan": ("plan", b"x" * 32),
            "cross_channel": ("channel", b"x" * 32),
            "cross_sender": ("sender", 1),
            "cross_operation": ("operation", products[1].projection.product_order().operation(*products[1].digits)),
            "wrong_second": ("sink", "role-0-ingress"),
        }
        if case in metadata:
            name, value = metadata[case]
            bad = replace(envelope, metadata=envelope.metadata | {name: value}).sign(key)
        elif case == "changed_body":
            bad = replace(envelope, payload=altered_body)
        elif case == "reflection":
            bad = envelope.sign(attempt._reverse_keys[role])
        elif case == "cross_request":
            bad = replace(envelope, request_id="e" * 64).sign(key)
        elif case == "cross_session":
            bad = replace(envelope, session_id="e" * 64).sign(key)
        elif case == "wrong_kind":
            bad = replace(envelope, kind="generated.radix.request.v1").sign(key)
        elif case == "future_ordinal":
            bad = replace(envelope, sequence=1).sign(key)
        elif case == "oversize":
            bad = replace(envelope, payload=envelope.payload + bytes(KEY.linear.SHARE_HEADER_LIMIT)).sign(key)
        elif case == "signed_bad_frame":
            bad = replace(envelope, payload=b"BAD!" + envelope.payload[4:]).sign(key)
        elif case == "signed_changed_residue":
            body = bytearray(envelope.payload)
            body[-KEY.linear.SHARE_DTYPE.itemsize] = 1
            bad = replace(envelope, payload=bytes(body)).sign(key)
        else:
            bad = envelope
        error = {
            "changed_body": "invalid envelope MAC", "reflection": "invalid envelope MAC",
            "oversize": "outside radix bound", "signed_bad_frame": "invalid frame magic",
            "signed_changed_residue": "reply bytes differ", "duplicate": "attribution",
            "early_dispatch": "dispatch order", "missing_second": "missing delivery",
        }.get(case, "authenticated reply context differs")
        with patch.object(WIRE, "_check_radix_reply", wraps=WIRE._check_radix_reply) as validate:
            if case == "early_dispatch":
                faults[case] = _refuse(error, lambda: _dispatch(attempt, products[1]))
            elif case == "missing_second":
                faults[case] = _refuse(error, attempt.close)
            else:
                faults[case] = _refuse(error, lambda: _accept(attempt, roles, role, (receipt, bad)))
        assert validate.call_count == int(case in ("signed_bad_frame", "signed_changed_residue"))
        assert attempt._cursor == 0 and not attempt._reply_keys and not attempt._reverse_keys
        faults[f"{case}_replay"] = _refuse("already retired", lambda: _accept(attempt, roles, 1, pair[1]))
        faults[f"{case}_late_sender"] = _refuse("stale sender", lambda: saved[1](None))

    for ordinal, role in ((32, 0), (40, 1)):
        local, foreign = begin(), begin()
        for product in products[:ordinal]:
            for attempt in (local, foreign):
                pair = _dispatch(attempt, product)
                for sender in (0, 1):
                    _accept(attempt, roles, sender, pair[sender])
        receipt, authentic = _dispatch(local, products[ordinal])[role]
        _, borrowed = _dispatch(foreign, products[ordinal])[role]
        assert authentic.payload == borrowed.payload and local._channel != foreign._channel
        assert set(local._reply_keys + local._reverse_keys).isdisjoint(foreign._reply_keys + foreign._reverse_keys)
        label = f"same_byte_foreign_{ordinal}"
        with patch.object(WIRE, "_check_radix_reply", _forbidden):
            faults[label] = _refuse("context differs", lambda: _accept(local, roles, role, (receipt, borrowed)))
        faults[f"{label}_replay"] = _refuse(
            "already retired", lambda: _accept(local, roles, role, (receipt, authentic)),
        )
        _refuse("missing delivery", foreign.close)

    attempt = begin()
    prior = _dispatch(attempt, products[0])
    for role in (0, 1):
        _accept(attempt, roles, role, prior[role])
    current = _dispatch(attempt, products[1])
    with patch.object(WIRE, "_check_radix_reply", _forbidden):
        faults["prior_ordinal"] = _refuse(
            "context differs", lambda: _accept(attempt, roles, 0, (current[0][0], prior[0][1])),
        )
    assert attempt._cursor == 1 and not attempt._reply_keys
    faults["prior_ordinal_replay"] = _refuse("already retired", lambda: _accept(attempt, roles, 0, current[0]))

    local, foreign = begin(), begin()
    receipt, authentic = _dispatch(local, products[0])[0]
    _, borrowed = _dispatch(foreign, products[0])[0]
    # Give the foreign signer the correct channel and every other expected
    # field. Identical body and valid MAC under the other attempt still fail.
    remapped = replace(borrowed, metadata=authentic.metadata).sign(foreign._reply_keys[0])
    remapped.verify(foreign._reply_keys[0])
    assert remapped.payload == authentic.payload
    with patch.object(WIRE, "_check_radix_reply", _forbidden):
        faults["foreign_key_matching_context"] = _refuse(
            "invalid envelope MAC", lambda: _accept(local, roles, 0, (receipt, remapped)),
        )
    assert not local._reply_keys and local._cursor == 0
    _refuse("missing delivery", foreign.close)

    print(json.dumps({"products": len(products), "accepted_inert_replies": len(products) * 2,
                      "same_body_object_at_radix_ingress": True, "faults": faults}, indent=2, sort_keys=True))


if __name__ == "__main__":
    with ExitStack() as blocked:
        for name in ("pllm.runtime.shared_mpc.ReferenceDealer", "subprocess.Popen", "os.posix_spawn", "os.fork",
                     "socket.socket", "socket.socketpair", "multiprocessing.Pipe", "threading.Thread.start"):
            blocked.enter_context(patch(name, _forbidden))
        for module, name in ((KEY, "_read_bounded_checkpoint"), (handoff._resident, "_read_joined_source"),
                             (WIRE.NativeKeyCache, "__init__")):
            blocked.enter_context(patch.object(module, name, _forbidden))
        main()
