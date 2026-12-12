from fractions import Fraction
from itertools import product
from math import ceil
from random import Random

import pytest

from benchmarks.research import bumblebee_blinded_phase as phase


def test_toy_phase_and_repeated_openings():
    secret = (1, -1)
    c0, c1 = (2, 0), (1, 2)
    ring = list(product(range(3), repeat=2))
    expected = tuple(phase.phase_oracle(c0, c1, secret, 3, i) for i in range(2))
    for a, b, cp in product(ring, repeat=3):
        provider, client = phase.exchange_fixture(3, a, b, cp, c0, c1, secret)
        assert tuple((p + c) % 3 for p, c in zip(provider.phase_share, client.phase_share)) == expected
        assert provider.sent_d == client.received_d
        assert client.sent_e == provider.received_e
    counts = phase.exact_opening_counts(secret, c1, (1, 1))
    assert counts == phase.exact_opening_counts((0, 1), (0, 0), c1)
    assert len(counts) == 3**8
    assert set(counts.values()) == {3**4}


def test_slots_consumed_on_success_failure_and_burn():
    dealer = phase.GeneratedDealer(2, 17, Random(2))
    first, second, third = (dealer.issue() for _ in range(3))
    c0, c1, secret = (1, 1), (2, 3), (-1, 1)
    dealer.exchange(first, c0, c1, secret)
    with pytest.raises(ValueError):
        dealer.exchange(second, (), c1, secret)
    dealer.burn(third)
    for slot in (first, second, third):
        with pytest.raises(ValueError, match="consumed"):
            dealer.exchange(slot, c0, c1, secret)
    # Negative control: reusing a pad forces a fixed difference across c1
    # and repeats e when the secret is reused.
    a, b, cp = (5, 6), (7, 9), (11, 8)
    next_c1 = (9, 15)
    p1, _ = phase.exchange_fixture(17, a, b, cp, c0, c1, secret)
    p2, _ = phase.exchange_fixture(17, a, b, cp, c0, next_c1, secret)
    assert p1.received_e == p2.received_e
    assert tuple((x - y) % 17 for x, y in zip(p2.sent_d, p1.sent_d)) == (7, 12)


@pytest.mark.parametrize("q,t", [(17, 5), (16, 6), (16, 5)])
def test_exhaustive_toy_rounding(q, t):
    for a, b in product(range(q), repeat=2):
        phase.carry_check(a, b, q, t, 3)


def test_pinned_words_adjacent_to_carry_and_center_boundaries():
    q, t = phase.Q, phase.T
    inv = pow(t, -1, q)
    radix = 1 << phase.LIMB_BITS
    # Construct exact remainder sums Q-1, Q, Q+1 across both radix carry paths.
    for remainder in (2, radix - 1, radix + 1, q - 2):
        for total in (q - 1, q, q + 1):
            a = (remainder - q // 2) * inv % q
            b = (total - remainder) * inv % q
            words, expected = phase.carry_check(a, b)
            assert sum(lo + radix * hi for lo, hi, _ in words) == total
            masked, _ = phase.carry_circuit(*words, 0xF0123456789ABCDE)
            assert (masked + 0xF0123456789ABCDE) % phase.RING64 == expected % phase.RING64
    with pytest.raises(ValueError, match="canonical"):
        phase.carry_check(q, 0)


def test_seal_source_model_mismatch_and_honest_margin():
    q, t = phase.Q, phase.T
    above_half = 1_267_804_416_154_685_797_943
    assert t * above_half % q == (q + 1) // 2
    assert phase.rounding_oracle(above_half, q, t) == 288_253_495
    assert phase.seal_rounding_model(above_half) == 288_253_494
    assert not phase.seal_rounding_margin(above_half, 288_253_495)
    words, expected = phase.carry_check(q - 1, above_half + 1)
    masked, _ = phase.carry_circuit(*words, 7)
    assert masked + 7 == expected == 288_253_495
    for message in (0, 1, t // 2, t // 2 + 1, t - 1):
        for error in (-(q // t) // 4, -1, 0, 1, (q // t) // 4):
            value = (q * message + t // 2) // t + error
            assert phase.seal_rounding_margin(value, message)
            assert phase.seal_rounding_model(value) == phase.rounding_oracle(value, q, t) % t == message


def test_pinned_experiment_and_costs():
    report = phase.run()
    assert report["measured_clear"]["phase_coefficients"] == 4096
    assert report["measured_clear"]["pinned_circuit_cases"] == 5442
    for pack in report["modeled_packed_phases"].values():
        assert pack["lanes"] == 256
        assert pack["first_address"] == [0, 0]
        assert pack["last_address"] == [0, 255]
        assert pack["automorphisms"] == 1279
        assert pack["dot_extrema"] == [-14_451_584, 14_451_584]
        assert 0 < pack["max_generated_residual"] < pack["error_ceiling"]
    quote = report["estimated_only"]
    assert quote["polynomial_bytes"] == 65_536
    assert quote["dealer_payload_total_bytes"] == 14 << 20
    assert quote["polynomial_online_total_bytes"] == 7 << 20
    assert quote["carry_words_per_role"] == 3
    assert quote["carry_wires_per_slot"] < 65_536
    assert quote["carry_online_per_slot_bytes"] == 5457
    assert quote["carry_online_total_bytes"] == 47_497_728


@pytest.mark.parametrize("count,traces,pairs", [(128, 5, 7), (256, 4, 8)])
def test_all_selected_addresses_backtrack_to_their_own_embedded_constant(count, traces, pairs):
    elements, operations = phase.packing_schedule(count)
    assert len(elements) == traces + pairs == 12
    assert operations == count * traces + count - 1
    for address in range(count):
        source, weights = phase.backtrack_lane(count, address)
        assert source == (address, 0, 4096)
        assert weights == tuple(2**step for step in range(traces + pairs))
        assert sum(weights) == 4095


def test_exact_source_bounds_and_failed_margin():
    symmetric = phase.packed_error_bound("symmetric_q")
    public = phase.packed_error_bound("public_qp_to_q")
    assert symmetric[0] == public[0] == Fraction(24_206_929_936_912_385, 274_877_644_802)
    assert symmetric[0] < 88_065
    assert symmetric[1:] == (22, 389_889_589_795_728_127)
    assert public[1] == Fraction(563_361_733_365_805, 274_877_644_802)
    assert public[1] < 2050
    assert public[2] == 637_665_836_913_848_575
    assert Fraction(public[2], phase.Q) < Fraction(136, 1_000_000)
    boundary = Fraction((phase.SEAL_GAMMA - 3) * phase.Q, 2 * phase.SEAL_GAMMA)
    assert phase.has_rounding_margin(ceil(boundary) - 1)
    assert not phase.has_rounding_margin(boundary)
    assert not phase.has_rounding_margin(ceil(boundary))
    with pytest.raises(ValueError, match="failed analytic"):
        phase.packed_error_bound("public_qp_to_q", switch_ceiling=phase.Q)
    with pytest.raises(ValueError, match="invalid key-switch ceiling"):
        phase.packed_error_bound("public_qp_to_q", switch_ceiling=88_064)
    with pytest.raises(ValueError, match="unsupported fresh"):
        phase.packed_error_bound("public_q_at_q")


def test_generated_premise_rejections():
    activation, rows = phase.generated_packed_fixture(256)
    phase.check_packed_fixture(activation, rows, scale=1)
    zeros = (0,) * phase.WIDTH
    for bad in (zeros, (-127, *zeros[1:]), (127, *zeros[1:])):
        with pytest.raises(ValueError, match="zero or singleton"):
            phase.check_packed_fixture(activation, (bad, *rows[1:]), scale=1)
    with pytest.raises(ValueError, match="signed digit"):
        phase.check_packed_fixture((128, *activation[1:]), rows, scale=1)
    with pytest.raises(ValueError, match="signed digit"):
        phase.check_packed_fixture(activation, ((-128, *rows[0][1:]), *rows[1:]), scale=1)
    with pytest.raises(ValueError, match="scale"):
        phase.check_packed_fixture(activation, rows, scale=2)
    with pytest.raises(ValueError, match="without fillers"):
        phase.check_packed_fixture(activation, rows[:-1], scale=1)
