"""Clear Boolean count and inert one-slot custody controls; no HE or garbling."""

from dataclasses import dataclass
from fractions import Fraction
import json

from bumblebee_rmsnorm_projection_controls import KEY, REQUEST, WIRE, _accept, _dispatch, _enroll, _expected, _roles
from pllm.runtime.shared_mpc import PreprocessingBurnLedger, SharedMPCError


P = 1073692673
RING = 1 << 64
BOUND = 392960
LANE, WEIGHT, DOT = 7, 888, 895
WRAPPED = (RING - 1, RING - 32639)
REFUSAL = "slot refused"
PARITY_FAULTS = ("altered_masked_residue", "wrong_return_share", "wrong_return_sign", "wrong_coefficient_slot")


def bits(value, width):
    return tuple((value >> i) & 1 for i in range(width))


def word(wires):
    return sum(bit << i for i, bit in enumerate(wires))


class ClearCircuit:
    def __init__(self):
        self.ands = 0

    def both(self, a, b):
        self.ands += 1
        return a & b

    def either(self, a, b):
        return a ^ b ^ self.both(a, b)

    def add(self, left, right, carry=0):
        out = []
        for a, b in zip(left, right, strict=True):
            parity = a ^ b
            out.append(parity ^ carry)
            carry = self.both(a, b) ^ self.both(parity, carry)
        return tuple(out), carry

    def ge_public(self, left, threshold):
        carry = 1
        for bit, constant in zip(left, bits(threshold, len(left)), strict=True):
            carry = self.both(bit, carry) if constant else self.either(bit, carry)
        return carry

    def subtract(self, left, right):
        return self.add(left, tuple(bit ^ 1 for bit in right), carry=1)

    def select(self, flag, left, right):
        return tuple(a ^ self.both(flag, a ^ b) for a, b in zip(left, right, strict=True))


def convert(shares, shifted_pads):
    c = ClearCircuit()
    counts = []
    x, _ = c.add(*(bits(share, 64) for share in shares))
    counts.append(c.ands)
    ordered = (*x[:-1], x[-1] ^ 1)
    valid = c.both(c.ge_public(ordered, (1 << 63) - BOUND),
                   c.ge_public(ordered, (1 << 63) + BOUND + 1) ^ 1)
    counts.append(c.ands)
    left = c.either(c.either(x[0], x[1]), c.either(x[2], x[3]))
    right = c.either(c.either(x[4], x[5]), x[6])
    inc = c.both(x[7], c.either(c.either(left, right), x[8]))
    k, _ = c.add(x[8:20], bits(0, 12), carry=inc)
    counts.append(c.ands)
    n, _ = c.add(k, bits(1912, 12))
    a, b = n[8:], n[:8]
    s, _ = c.add((*a, *bits(0, 5)), (*b, 0))
    reduced, at_least_255 = c.subtract(s, bits(255, 9))
    low_offset = c.select(at_least_255, s[:8], reduced[:8])
    high_offset, _ = c.add((*a, *bits(0, 4)), bits(120, 8), carry=at_least_255)
    counts.append(c.ands)
    masked = []
    for digit, pad in zip((low_offset, high_offset), shifted_pads, strict=True):
        difference, ge = c.subtract((*digit, *bits(0, 22)), bits(pad, 30))
        corrected, _ = c.add(difference, tuple((ge ^ 1) if bit else 0 for bit in bits(P, 30)))
        masked.append(word(corrected))
    counts.append(c.ands)
    assert counts == [128, 257, 289, 373, 613]
    return bool(valid), tuple(masked)


@dataclass(frozen=True, eq=False)
class InertInput:
    owner: object
    word: int


class PadFixture:
    """Deterministic candidates for rejection-map testing, never entropy."""

    def __init__(self):
        self.candidates = iter((P + 1, P - 1, 256))
        self.draws = 0
        self.insertions = 0

    def draw(self):
        for candidate in self.candidates:
            self.draws += 1
            assert 0 <= candidate < 1 << 30
            if candidate < P:
                return candidate
        raise AssertionError("test pad candidates exhausted")

    def provider_projection(self, masked_input, pad):
        assert tuple(masked_input) == (LANE,)
        self.insertions += 1
        # Inert coefficient map lives only inside the provider simulation.
        return {lane + WEIGHT: (residue + pad) % P for lane, residue in masked_input.items()}


class OracleMismatch(AssertionError):
    pass


def oracle(final_dot):
    expected = tuple(127 if i == DOT else 0 for i in range(KEY.coefficient.DEGREE))
    if final_dot != expected:
        raise OracleMismatch("synthetic polynomial differs")


class Refused(ValueError):
    pass


def attempt(ledger, expected, presented, request, roles, enrolled, prepared, mode, events):
    source_id = "synthetic/issued-invocation-0/prefill-0/coefficient-7"
    pads = PadFixture()
    products = _expected(prepared)
    replies = None
    callbacks = []
    failure = "already consumed"
    try:
        # Fixed issuer namespace and source ID; request is not part of burn.
        ledger.burn("q18-slot-source", 0, "source-use", source_id)
        failure = ""
        if (len(presented) != 2 or any(found is not sealed or sealed.owner is not role.owner
                                      for found, sealed, role in zip(presented, expected, roles, strict=True))):
            raise Refused
        assert request == REQUEST  # Inert enrollment already pins the first request.
        digit_pads = pads.draw(), pads.draw()
        accepted, masked_digits = convert(tuple(handle.word for handle in presented),
                                          tuple((pad + 127) % P for pad in digit_pads))
        if not accepted:
            raise Refused

        masked_off_target = []
        return_shares = []

        def complete(_unused_clear_fixture_plane, decryptor, provider):
            callbacks.append(provider)
            projected = pads.provider_projection({LANE: masked_digits[0]}, digit_pads[0])
            if mode == "wrong_coefficient_slot":
                projected[DOT + 1] = projected.pop(DOT)
            return_mask = [(i * 8317 + 17) % P for i in range(KEY.coefficient.DEGREE)]
            masked_dot = (projected.get(DOT, 0) - return_mask[DOT]) % P
            if mode == "altered_masked_residue":
                masked_dot = (masked_dot + 1) % P
            # The radix marker carries the dot only; stage remaining modeled
            # masked coefficients separately for the final fixture observer.
            masked_off_target.extend((projected.get(i, 0) - mask) % P
                                     for i, mask in enumerate(return_mask) if i != DOT)
            if mode == "wrong_return_share":
                return_mask[DOT] = (return_mask[DOT] + 1) % P
            if mode == "wrong_return_sign":
                return_mask[DOT] = -return_mask[DOT] % P
            return_shares.extend(return_mask)
            for send, residue in ((decryptor, masked_dot), (provider, return_mask[DOT])):
                marker = KEY.np.zeros(products[0].projection.shape, dtype=KEY.linear.SHARE_DTYPE)
                marker.flat[0] = residue
                send(marker)

        replies = enrolled.dispatch(products[0], complete)
        assert replies[0][0] is not replies[1][0]
        _accept(enrolled, roles, 0, replies[0])
        assert enrolled._cursor == 0
        if mode == "missing":
            raise Refused
        if mode == "successor_early":
            failure = "dispatch order"
            enrolled.dispatch(products[1], lambda *_: events.append("unexpected successor"))
            raise AssertionError("successor dispatched with one receipt")
        if mode == "duplicate":
            failure = "reply attribution"
            _accept(enrolled, roles, 0, replies[0])
            raise AssertionError("duplicate receipt accepted")
        if mode == "mismatch":
            failure = "reply attribution"
        _accept(enrolled, roles, 1, replies[0] if mode == "mismatch" else replies[1])
        assert mode != "mismatch"
        assert enrolled._cursor == 1
        events.append("both receipts")

        # Test observer only, after both receipts. Read the actual accepted
        # role-0 marker, never the provider's unmasked projection.
        product = products[0]
        _, decryptor_marker = WIRE._check_radix_reply(
            product.projection, 0, product.digits, prepared.composition.operation(), replies[0][1])
        _, provider_marker = WIRE._check_radix_reply(
            product.projection, 1, product.digits, prepared.composition.operation(), replies[1][1])
        assert int(provider_marker[0]) == return_shares[DOT]
        masked_off_target.insert(DOT, int(decryptor_marker[0]))
        final = tuple((residue + share) % P for residue, share in zip(masked_off_target, return_shares, strict=True))
        try:
            oracle(final)
        except OracleMismatch:
            assert mode in PARITY_FAULTS
            events.append("oracle parity mismatch")
            return {"outcome": "oracle parity mismatch", "pad_draws": pads.draws,
                    "provider_insertions": pads.insertions}
        events.append("oracle dot")
        for role, receipt in enumerate(_dispatch(enrolled, products[1])):
            _accept(enrolled, roles, role, receipt)
        assert enrolled._cursor == 2
        events.append("inert successor")
        return {"outcome": "accepted", "pad_draws": pads.draws, "provider_insertions": pads.insertions}
    except Refused:
        return {"outcome": REFUSAL, "pad_draws": pads.draws, "provider_insertions": pads.insertions}
    except (SharedMPCError, ValueError) as error:
        assert failure and failure in str(error), str(error)
        return {"outcome": REFUSAL, "pad_draws": pads.draws, "provider_insertions": pads.insertions}
    finally:
        # Closing after ordinal zero deliberately retires unused products.
        try:
            enrolled.close()
        except ValueError as error:
            assert str(error) == "local projection closed with missing delivery"
        if replies is not None:
            for call, reason in (
                (lambda: _accept(enrolled, roles, 1, replies[1]), "already retired"),
                (lambda: callbacks[0](None), "stale sender"),
            ):
                try:
                    call()
                except ValueError as error:
                    assert reason in str(error)
                else:
                    raise AssertionError(f"late callback did not refuse: {reason}")


def main():
    assert KEY.MODULUS == P and KEY.coefficient.DOT_COEFFICIENT == DOT == LANE + WEIGHT
    checked = 0
    for signed in (-BOUND - 1, -BOUND, -32897, -32896, -32895, -32641, -32640, -32639,
                   -128, 0, 128, 384, BOUND, BOUND + 1, -(1 << 63), (1 << 63) - 1):
        for shares in ((RING - 1, (signed + 1) % RING), (0, signed % RING)):
            for pads in ((0, P - 1), (P - 1, 0), (127, 0)):
                accepted, masked = convert(shares, tuple((pad + 127) % P for pad in pads))
                assert accepted == (-BOUND <= signed <= BOUND)
                if accepted:
                    nearest = round(Fraction(signed, 256))
                    high = (nearest + 127) // 255
                    assert tuple((z + p) % P for z, p in zip(masked, pads, strict=True)) == (
                        (nearest - 255 * high) % P, high % P)
                checked += 1
    assert convert(WRAPPED, (127, 127)) == (True, (127, P - 1))
    cases = {}
    for mode in ("success", "missing", "mismatch", "successor_early", "duplicate", "range", "foreign_input",
                 *PARITY_FAULTS):
        ledger = PreprocessingBurnLedger(capacity=4)
        roles = _roles()
        prepared, enrolled = _enroll(roles)
        product = _expected(prepared)[0]
        assert (product.projection.phase, product.projection.position, product.digits) == ("prefill", 0, (0, 0))
        metadata, _, _, _ = KEY._radix_kv_schedule(
            (prepared.keys[0], prepared.keys[-1]), (prepared.values[0], prepared.values[-1]))
        assert metadata == prepared.composition.kv
        header = KEY._header("coefficient_query", "prefill", 0, product)
        assert len(KEY.encode_frame(header)) == 210
        values = WRAPPED if mode != "range" else (RING - 1, BOUND + 2)
        expected = tuple(InertInput(role.owner, value) for role, value in zip(roles, values, strict=True))
        supplied = expected if mode != "foreign_input" else (expected[0], InertInput(roles[1].owner, values[1]))
        events = []
        result = attempt(ledger, expected, supplied, REQUEST, roles, enrolled, prepared, mode, events)
        if mode == "success":
            assert result["outcome"] == "accepted"
            assert events == ["both receipts", "oracle dot", "inert successor"]
        elif mode in PARITY_FAULTS:
            assert result["outcome"] == "oracle parity mismatch"
            assert events == ["both receipts", "oracle parity mismatch"]
        else:
            assert result["outcome"] == REFUSAL and not events
        assert result["provider_insertions"] == (0 if mode in ("range", "foreign_input") else 1)
        first_trace = tuple(events)
        for replay_request in (REQUEST, b"f" * 32):
            replay = attempt(ledger, expected, expected, replay_request, roles, enrolled, prepared, mode, events)
            assert replay == {"outcome": REFUSAL, "pad_draws": 0, "provider_insertions": 0}
            assert tuple(events) == first_trace
        cases[mode] = {**result, "trace": events, "same_and_fresh_request_replay": REFUSAL}
    print(json.dumps({"classification": "clear circuit and inert custody only", "ands": 613,
                      "ands_by_stage": [128, 129, 32, 84, 240],
                      "arithmetic_cases": checked, "final_oracle_nonzeros": [[DOT, 127]],
                      "oracle_off_target_zeros": KEY.coefficient.DEGREE - 1,
                      "ordinal": 0, "phase": "prefill", "position": 0, "digits": [0, 0],
                      "empty_query_frame_bytes": 210, "ciphertext_bytes": None,
                      "query_lane": LANE, "weight_exponent": WEIGHT, "controls": cases}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
