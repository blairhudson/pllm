"""Physical support for conditional Q54 source-side repack leakage.

Each ideal plaintext mask has one real correction on its support and zero
elsewhere. Its support repeats every 4096 slots. In the degree-131072 ring,
writing Y = X**16 embeds the degree-8192 ring (Y**8192 = -1). On the physical
orbit of odd-root exponents 5**j, restriction to Y depends on the exponent
modulo 16384, where 5 has order 4096. These exponents are 1 modulo 4;
their conjugates are 3 modulo 4 and cover the other half of the subring roots.
Thus the real periodic masks have exact inverse embeddings
supported only at coefficient indices divisible by 16. Exact nearest
rounding at scale A25 preserves the other coefficients as zero and costs
at most 8192/(2*A25) = 4096/A25 at any root, by the triangle inequality.
Nearest rounding is sufficient, not required. The separate key-free
check_generated_q54_value_masks fixture checks the same root-error limit
directly on the stock encoder's polynomials.
"""

from fractions import Fraction as F

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_repack as repack


def _prefix_counts(prefix):
    orbit, period, degree = repack.ORBIT, repack.PERIOD, repack.N
    stride, block_rows, features, half = repack.STRIDE, repack.ROWS, repack.FEATURES, repack.HALF
    rotations = repack.ROTATIONS
    require = repack.require
    require((orbit, period, degree, stride, block_rows, features, half)
            == (65536, 4096, 131072, 32, 4, 64, 2048)
            and rotations == (-stride, 1, block_rows, half)
            and repack.SHAPES == ((4, 4), (1, 5), (1, 6)),
            "wrong physical repack support geometry")
    embedding_stride = orbit // period
    subring_degree = degree // embedding_stride
    require(embedding_stride == 16 and subring_degree == 2 * period
            and pow(5, period, 2 * subring_degree) == 1
            and pow(5, period // 2, 2 * subring_degree) != 1,
            "wrong periodic mask subring embedding")

    slots = np.arange(orbit)
    local = slots % period
    replicas = np.arange(0, orbit, period)[:, None, None]
    feature_starts = np.arange(features)[None, :, None] * stride
    k_hits = np.zeros(orbit, dtype=np.int64)
    v_hits = np.zeros_like(k_hits)
    terms = 0
    common = rotations[0] + rotations[2]
    for rows, phase_prefix in repack.SHAPES:
        if phase_prefix > prefix:
            break
        # Same structural zeros as qkv._dense: only channels 8f and 8f+1
        # can be nonzero, and only in the phase's active rows.
        active = (local < half) & (local % block_rows < rows)
        lane = local % stride // block_rows
        clear_k, clear_v = active & (lane == 0), active & (lane == 1)
        require(np.array_equal(clear_v, repack._selected_source(rows)),
                "wrong clear V support")
        dest, source_row = repack._destination(rows, phase_prefix)
        offsets = stride + source_row - dest
        routed_tags = np.zeros_like(slots)
        for offset in np.unique(offsets):
            selected = offsets == offset
            mask = np.zeros(orbit, dtype=bool)
            at = (replicas + feature_starts + dest[selected] + offset + common) % orbit
            mask[at] = True
            require(np.count_nonzero(mask) == at.size and not (mask & ~clear_v).any()
                    and np.array_equal(mask, np.tile(mask[:period], embedding_stride)),
                    "source mask aliases, selects non-V, or is not periodic")
            for repeat_shift in (0, half):
                source = (slots + offset + common + repeat_shift) % orbit
                live = mask[source]
                require(not routed_tags[live].any(), "overlapping ideal mask routes")
                routed_tags[live] = 1 + source[live]
                # Encoding leakage reaches all slots, even where mask is zero.
                # Even structural zeros may carry the global complex error.
                k_hits += clear_k[source]
                v_hits += clear_v[source]
                terms += 1
        require(np.array_equal(routed_tags, repack._expected_tags(rows, phase_prefix, 0)),
                "physical mask routes differ from repack")
    require(terms == {4: 14, 5: 22, 6: 30}[prefix]
            and k_hits.max() <= 2 and v_hits.max() <= 2,
            "wrong physical repack mask multiplicities")
    return k_hits, v_hits, terms


def prefix_mask_mass(prefix, *, clear_v_extent, clear_kv_extent, global_radius):
    """Return the exact maximum slotwise leakage mass through prefix 4, 5 or 6.

    Bounds refer to the same post-bias Q44 KV tile and clear reference for
    each phase, covering every physical replica and conjugate. The clear
    tile must have the structural zeros verified by qkv._dense. Each mask
    ancestry term charges its source clear extent (K or V, if present) and
    the global error disk even in padding. No mask error or normalized gain
    is applied here.
    """
    repack.require(type(prefix) is int and prefix in (4, 5, 6), "invalid repack prefix")
    snapshot = repack.base._snapshot_radius
    v_extent = snapshot(clear_v_extent, "expected exact nonnegative clear V extent")
    kv_extent = snapshot(clear_kv_extent, "expected exact nonnegative clear KV extent")
    radius = snapshot(global_radius, "expected exact nonnegative global KV radius")
    repack.require(kv_extent >= v_extent, "clear KV extent must cover clear V extent")
    k_hits, v_hits, terms = _prefix_counts(prefix)
    pairs = np.unique(np.column_stack((k_hits, v_hits)), axis=0)
    clear_mass = max(int(k) * kv_extent + int(v) * v_extent for k, v in pairs)
    return F(clear_mass + terms * radius)
