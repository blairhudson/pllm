"""Synthetic polynomial openings and modeled carry; no native or HE imports."""

from dataclasses import replace
from operator import sub
from random import Random

import pytest

from benchmarks.research import bumblebee_blinded_phase as phase
from benchmarks.research import bumblebee_packed_parity as packed
from benchmarks.research import bumblebee_private_return as private


def binding(mode=packed.MODES[0]):
    return private.Binding(bytes([1]) * 32, mode, bytes([2]) * 32, bytes([3]) * 32)


class GeneratedTestDealer:
    def __init__(self, seed):
        self.rng = Random(seed)
        self.issued = set()

    def issue(self, context):
        if context in self.issued:
            raise ValueError("dealer binding already issued")
        self.issued.add(context)
        a, b, cp = (tuple(phase.uniform(self.rng, phase.DEGREE, q) for q in phase.DATA_MODULI)
                    for _ in range(3))
        cc = tuple(phase.combine(q, sub, phase.negacyclic(x, y, q), p)
                   for q, x, y, p in zip(phase.DATA_MODULI, a, b, cp, strict=True))
        return (a, cp), (b, cc)


def oracle_crt(lo, hi):
    # Reconstruct in reverse modulus order from the role implementation.
    q0, q1 = phase.DATA_MODULI
    return hi + q1 * ((lo - hi) * pow(q1, -1, q0) % q0)


def generated_polynomials():
    rng = Random(314)
    secret = tuple(rng.randrange(-1, 2) for _ in range(phase.DEGREE))
    c1 = tuple(phase.uniform(rng, phase.DEGREE, q) for q in phase.DATA_MODULI)
    half = phase.T // 2
    edge_dots = (0, 1, -1, 14_451_584, -14_451_584, half, -half)
    targets = [(phase.Q * (dot % phase.T) + phase.T // 2) // phase.T for dot in edge_dots]
    # Include the exact control where ideal rounding differs from modeled SEAL.
    targets += [phase.Q - 1, 1_267_804_416_154_685_797_943]
    targets += [rng.randrange(phase.Q) for _ in range(packed.LANES - len(targets))]
    lifted = tuple(targets) + (0,) * (phase.DEGREE - packed.LANES)
    c0 = tuple(phase.combine(q, sub, lifted, phase.negacyclic(c, secret, q))
               for q, c in zip(phase.DATA_MODULI, c1, strict=True))
    return c0, c1, secret, targets


def roles(context, dealer, c0, c1, secret):
    provider_pads, client_pads = dealer.issue(context)
    return (private.ProviderReturn(context, c0, c1, *provider_pads),
            private.ClientReturn(context, secret, *client_pads))


def stage_return(provider, client, provider_opening, client_opening, rng, publish):
    """Test-only carry stand-in with a single joint publication point."""
    try:
        provider_input = provider.finish(client_opening)
        client_input = client.finish(provider_opening)
        assert provider_input.binding == client_input.binding
        assert (provider_input.role, client_input.role) == ("provider", "client")
        provider_shares, client_shares = [], []
        for left, right in zip(provider_input.words, client_input.words, strict=True):
            mask = rng.getrandbits(64)
            masked, _ = phase.carry_circuit(left, right, mask)
            provider_shares.append(mask)
            client_shares.append(masked)
        publish(tuple(provider_shares), tuple(client_shares))
    finally:
        provider.abort()
        client.abort()


@pytest.fixture(scope="module")
def polynomials():
    return generated_polynomials()


@pytest.mark.parametrize("mode", packed.MODES)
def test_generated_return_matches_independent_polynomial_and_rounding_oracle(mode, polynomials):
    c0, c1, secret, targets = polynomials
    context = binding(mode)
    mode_index = packed.MODES.index(mode)
    dealer = GeneratedTestDealer(mode_index)
    provider, client = roles(context, dealer, c0, c1, secret)
    published = []
    stage_return(provider, client, provider.offer(), client.offer(), Random(914 + mode_index),
                 lambda *shares: published.append(shares))
    assert len(published) == 1
    provider_shares, client_shares = published[0]
    assert len(provider_shares) == len(client_shares) == packed.LANES
    outputs = []
    for (_, lane), provider_share, client_share in zip(
        packed.PACKED_ADDRESSES, provider_shares, client_shares, strict=True
    ):
        value = oracle_crt(*(phase.phase_oracle(x, y, secret, q, lane)
                             for q, x, y in zip(phase.DATA_MODULI, c0, c1, strict=True)))
        assert value == targets[lane]
        expected = phase.rounding_oracle(value, phase.Q, phase.T)
        assert (provider_share + client_share) % phase.RING64 == expected % phase.RING64
        outputs.append(expected)
    half = phase.T // 2
    assert outputs[:9] == [0, 1, -1, 14_451_584, -14_451_584, half, -half, 0, 288_253_495]
    with pytest.raises(ValueError, match="already issued"):
        dealer.issue(context)


def test_native_carry_handoff_words(polynomials):
    c0, c1, secret, _ = polynomials
    provider, client = roles(binding(), GeneratedTestDealer(0), c0, c1, secret)
    p, c = provider.offer(), client.offer()
    left, right = provider.finish(c), client.finish(p)
    # Mirrored in generated_role_local_crt_divmod_handoff, using the exact
    # CoefficientCarryParty::start word order. This test runs no Rust.
    assert [(left.words[i], right.words[i]) for i in (3, 4, 8)] == [
        ((5_145_896_379, 14_367_649_644, 185_795_773), (4_330_766_764, 19_991_928_981, 902_348_484)),
        ((43_698_795_267, 49_429_757_602, 624_057_014), (51_782_165_911, 53_648_978_272, 435_184_074)),
        ((42_682_382_716, 62_369_582_303, 1_010_802_892), (44_156_167_813, 6_349_574_946, 351_143_275)),
    ]


def test_role_local_words_encode_canonical_crt_and_only_provider_offset(polynomials, monkeypatch):
    c0, c1, secret, _ = polynomials
    provider, client = roles(binding(), GeneratedTestDealer(51), c0, c1, secret)
    p, c = provider.offer(), client.offer()
    # Observe each role's local CRT boundary separately. Neither supplies
    # an opposite-role phase, and the joint phase oracle is never called here.
    for role, peer, offset in ((provider, c, phase.Q // 2), (client, p, 0)):
        selected = [0, 1, phase.DATA_MODULI[0] - 1, *phase.DATA_MODULI, phase.Q - 1]
        selected = tuple(selected + [phase.Q - 2] * (packed.LANES - len(selected)))
        local_limbs = tuple(tuple(value % q for value in selected) + (0,) * (phase.DEGREE - packed.LANES)
                            for q in phase.DATA_MODULI)
        monkeypatch.setattr(role, "_phase_share", lambda _own, _peer: local_limbs)
        result = role.finish(peer)
        for value, (lo, hi, hint) in zip(selected, result.words, strict=True):
            assert 0 <= lo < (1 << 36) and 0 <= hi < (1 << 36)
            remainder = lo + (hi << 36)
            assert 0 <= remainder < phase.Q
            assert hint <= phase.T - (offset == 0)
            assert hint * phase.Q + remainder == phase.T * value + offset


@pytest.fixture
def offered(polynomials):
    c0, c1, secret, _ = polynomials
    provider, client = roles(binding(), GeneratedTestDealer(71), c0, c1, secret)
    return provider, client, provider.offer(), client.offer()


def foreign_context(context, field, value):
    # Manufacture a malformed immutable envelope in a test, bypassing
    # the local constructor's fixed profile and address order.
    wrong = replace(context)
    object.__setattr__(wrong, field, value)
    return wrong


@pytest.mark.parametrize("fault", (
    "missing", "plan", "mode", "key_epoch", "request", "profile", "order", "address",
    "role", "stage", "limb_count", "extent", "noncanonical", "boolean",
))
def test_rejects_opening_before_local_processing_and_retires(offered, fault, monkeypatch):
    provider, _, p, c = offered
    monkeypatch.setattr(provider, "_phase_share", lambda *_: pytest.fail("processed invalid opening"))
    context = c.binding
    if fault in ("plan", "mode", "key_epoch", "request"):
        value = packed.MODES[1] if fault == "mode" else bytes([9]) * 32
        peer = replace(c, binding=replace(context, **{fault: value}))
    elif fault == "profile":
        peer = replace(c, binding=foreign_context(context, fault, private.BFV_PROFILE[:-1]))
    elif fault == "order":
        peer = replace(c, binding=foreign_context(context, "addresses", context.addresses[::-1]))
    elif fault == "address":
        peer = replace(c, binding=foreign_context(context, "addresses", ((1, 0),) + context.addresses[1:]))
    elif fault in ("limb_count", "extent", "noncanonical", "boolean"):
        q0 = phase.DATA_MODULI[0]
        lo, hi = c.limbs
        bad = {"limb_count": (lo,), "extent": (lo[:-1], hi),
               "noncanonical": ((q0,) + lo[1:], hi), "boolean": ((False,) + lo[1:], hi)}
        peer = replace(c, limbs=bad[fault])
    else:
        peer = {"missing": None, "role": p, "stage": replace(c, stage=p.stage)}[fault]
    with pytest.raises(ValueError, match="unexpected generated opening"):
        provider.finish(peer)
    with pytest.raises(ValueError, match="retired"):
        provider.finish(c)


def test_duplicate_offer_aborts_and_replay_retires(offered):
    provider, client, p, c = offered
    with pytest.raises(ValueError, match="already offered"):
        provider.offer()
    with pytest.raises(ValueError, match="retired"):
        provider.finish(c)
    client.finish(p)
    with pytest.raises(ValueError, match="retired"):
        client.finish(p)


def test_second_role_failure_prevents_joint_publication(offered, monkeypatch):
    provider, client, p, c = offered
    completed = []
    finish = provider.finish

    def provider_finishes(peer):
        result = finish(peer)
        completed.append(True)
        return result

    monkeypatch.setattr(provider, "finish", provider_finishes)
    monkeypatch.setattr(phase, "carry_circuit", lambda *_: pytest.fail("started carry after peer failure"))
    with pytest.raises(ValueError, match="unexpected generated opening"):
        stage_return(provider, client, replace(p, stage=c.stage), c, Random(4),
                     lambda *_: pytest.fail("published after peer failure"))
    assert completed == [True]
    with pytest.raises(ValueError, match="retired"):
        provider.finish(c)
    with pytest.raises(ValueError, match="retired"):
        client.finish(p)
