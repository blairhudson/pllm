from fractions import Fraction as F

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_repack_support as support


def _brute_counts():
    """Independent physical oracle: explicitly place clear channels and rotate."""
    orbit = 65536
    k_hits, v_hits = bytearray(orbit), bytearray(orbit)
    terms = 0
    for rows, offsets in (
        (4, (3, 6, 9, 23, 26, 29, 32)),
        (1, (16, 19, 22, 25)),
        (1, (12, 15, 18, 21)),
    ):
        clear = bytearray(orbit)
        for replica in range(16):
            for feature in range(64):
                for row in range(rows):
                    start = 4096 * replica + 32 * feature + row
                    clear[start] = 1
                    clear[start + 4] = 2
        for offset in offsets:
            giant, baby = divmod(offset, 4)
            shift = (-32 + baby + 4 * giant + 4) % orbit
            leg = clear[shift:] + clear[:shift]
            repeated_leg = leg[2048:] + leg[:2048]
            for j, (left, right) in enumerate(zip(leg, repeated_leg, strict=True)):
                k_hits[j] += (left == 1) + (right == 1)
                v_hits[j] += (left == 2) + (right == 2)
            terms += 2
        yield bytes(k_hits), bytes(v_hits), terms


def test_support_matches_independent_brute_physical_reference():
    v_extent, kv_extent, radius = F(5, 13), F(19, 7), F(1, 1009)
    for prefix, (want_k, want_v, want_terms) in zip((4, 5, 6), _brute_counts(), strict=True):
        k_hits, v_hits, terms = support._prefix_counts(prefix)
        assert k_hits.tolist() == list(want_k)
        assert v_hits.tolist() == list(want_v)
        assert terms == want_terms
        pairs = set(zip(want_k, want_v, strict=True))
        want = max(k * kv_extent + v * v_extent for k, v in pairs) + terms * radius
        result = support.prefix_mask_mass(
            prefix, clear_v_extent=v_extent, clear_kv_extent=kv_extent, global_radius=radius
        )
        assert type(result) is F and result == want


def test_zero_lanes_replica_boundary_and_cumulative_disks():
    k_hits, v_hits, terms = support._prefix_counts(4)
    boundary = [2047, 2048, 4095, 4096, 65535, 0]
    assert list(zip(k_hits[boundary], v_hits[boundary], strict=True)) == [(2, 1), (1, 2)] * 3
    assert (k_hits[16], v_hits[16], terms) == (0, 0, 14)
    # Prefix 4's separate K and V maxima do not coincide.
    mass = support.prefix_mask_mass
    assert mass(4, clear_v_extent=1, clear_kv_extent=2, global_radius=0) == 5
    assert mass(6, clear_v_extent=1, clear_kv_extent=2, global_radius=0) == 6
    assert mass(6, clear_v_extent=0, clear_kv_extent=2, global_radius=0) == 4
    assert mass(6, clear_v_extent=0, clear_kv_extent=0, global_radius=F(1, 7)) == F(30, 7)
    assert mass(6, clear_v_extent=0, clear_kv_extent=0, global_radius=0) == 0


def test_stride_16_restriction_covers_exact_subring_roots_with_conjugates():
    exponent = 1
    restricted = []
    for _ in range(8192):
        restricted.append(exponent % 16384)
        exponent = 5 * exponent % 262144
    first_period = set(restricted[:4096])
    assert restricted[:4096] == restricted[4096:]
    assert len(first_period) == 4096
    assert first_period | {-root % 16384 for root in first_period} == set(range(1, 16384, 2))


@pytest.mark.parametrize("prefix", [0, 3, 7, True, 4.0, F(4), np.int64(4)])
def test_refuses_invalid_prefix(prefix):
    with pytest.raises(ValueError, match="prefix"):
        support.prefix_mask_mass(prefix, clear_v_extent=1, clear_kv_extent=2, global_radius=0)


@pytest.mark.parametrize("field", ["clear_v_extent", "clear_kv_extent", "global_radius"])
@pytest.mark.parametrize("invalid", [-1, F(-1, 3), True, 0.0, np.int64(0), "0", None])
def test_refuses_inexact_or_negative_bounds(field, invalid):
    arguments = dict(clear_v_extent=1, clear_kv_extent=2, global_radius=0)
    arguments[field] = invalid
    with pytest.raises(ValueError, match="exact nonnegative"):
        support.prefix_mask_mass(4, **arguments)


def test_refuses_non_nested_extents_and_corrupted_fraction():
    with pytest.raises(ValueError, match="cover clear V extent"):
        support.prefix_mask_mass(4, clear_v_extent=1, clear_kv_extent=F(1, 2), global_radius=0)
    radius = F(1, 2)
    object.__setattr__(radius, "_denominator", 0)
    with pytest.raises(ValueError, match="exact nonnegative global"):
        support.prefix_mask_mass(4, clear_v_extent=1, clear_kv_extent=2, global_radius=radius)
