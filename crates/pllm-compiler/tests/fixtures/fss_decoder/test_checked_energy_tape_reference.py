"""Checkpoint-free record and tape bounds for ordinary TensorV1 1+2.

Prices scalar material steps, not wavefront peer exchanges. Each virtual
material step gets one record per holder. SiLU's source-dependent sign width
and optional clamps are priced at their extremes to bound tape bytes.
"""

from collections import Counter
from math import prod

import pytest

from program_pin_reference import silu_width
from semantic_plan_reference import pinned_semantic_plan, semantic_plan
from test_semantic_plan_reference import pinned_metadata


ENVELOPE = 120
PRODUCT = ENVELOPE + 24  # Multiply, Phi and B2A carry one ring triple.
TAPE_OVERHEAD = 40  # External AAD: 24-byte record header and 16-byte tag.
LOCAL_OPERATORS = {
    "reshape", "kv_cache_append", "cache_suffix", "causal_mask",
    "residual_add", "last_token", "token_feedback",
}


def conversion(shift, input_bits, output_bits):
    key_widths = ([input_bits] if input_bits - shift < output_bits else [])
    if shift:
        key_widths.append(shift)
    return ENVELOPE + 16 + sum(dcf_key(bits) for bits in key_widths)


def dcf_key(bits):
    # RingComparison stores u64 corrections even for a one-bit output.
    return 24 + 26 * bits


def predicate(bits):
    # Nontrivial comparison: two queries and five expression ops inside
    # a four-op single-interval wrapper, including one Boolean AND triple.
    return ENVELOPE + 8 + 2 * (16 + dcf_key(bits)) + 9 * 16 + 24


def lookup(entries):
    return ENVELOPE + ((entries + 255) // 256) * (dcf_key(50) + 24)


def one_hot(entries):
    bits = (entries - 1).bit_length()
    return ENVELOPE + (8 + dcf_key(bits) if bits else 0)


def silu_packets(lo, hi):
    """Price a generated signed38/Q12 input corridor after ledger tightening."""
    bits, clamp = silu_width(lo, hi)
    packets = [conversion(6, bits + 6, bits), predicate(bits), PRODUCT, PRODUCT]
    if clamp:
        packets.extend((predicate(bits), PRODUCT, PRODUCT))
    return packets + [one_hot(1024), PRODUCT, PRODUCT]


ARS12 = conversion(12, 50, 50)
COMPARE50 = predicate(50)


def norm_row(width):
    packets = (
        # Screen, keep and square; merge with checked sum and validity.
        [COMPARE50, PRODUCT, COMPARE50, PRODUCT, PRODUCT, PRODUCT, PRODUCT] * width
        + [COMPARE50, PRODUCT, PRODUCT, PRODUCT, PRODUCT] * (width - 1)
        # Fixed 50-bin index, rsqrt, gate coordinates and apply affine.
        + [COMPARE50, PRODUCT, PRODUCT, PRODUCT] * 49
        + [conversion(shift, 50, 50 - shift) for shift in range(1, 43)]
        + [conversion(0, 50 - shift, 50) for shift in range(1, 43)]
        + [lookup(8192)]
        + [PRODUCT, PRODUCT, ARS12, ARS12] * width
    )
    return Counter(packets)


def softmax_row(active):
    def positive_floor(shift):
        return [conversion(shift, 50, 50 - shift), conversion(0, 50 - shift, 50)]

    compare = [COMPARE50, PRODUCT]
    exp = [conversion(0, 8, 50), *positive_floor(8), lookup(256), lookup(256),
           PRODUCT, *positive_floor(12)]
    return Counter(
        (compare + [PRODUCT]) * (active - 1)
        + (compare + [PRODUCT] + exp) * active
        + positive_floor(6) + [lookup(1 << (6 + active.bit_length()))]
        + ([PRODUCT] + positive_floor(12)) * active
    )


def selection_packets(plan, prefix, padded_rows, *, by_node=False):
    """Return minimum packet histogram by operation and optional clamp lanes."""
    # Fixed-prefix lowering widens the pinned prefill graph to both physical
    # rows. Only the softmax support and last-row extraction use the prefix.
    operations = plan["prefill"]["operations"]
    rotary_width = next(op["output_shape"][-1] for op in operations
                        if op["operator"] == "rotary_embedding")
    vocabulary = next(op["output_shape"][-1] for op in operations
                      if op["operator"] == "output_head")
    packets = {}
    optional_clamps = 0
    for node, op in enumerate(operations):
        kind = op["operator"]
        if kind in LOCAL_OPERATORS:
            continue
        shape = op["output_shape"]
        lanes = prod(shape) * padded_rows
        if kind == "token_lookup":
            recipe, copies = Counter([one_hot(vocabulary)]), padded_rows
        elif kind == "rms_norm":
            recipe = norm_row(shape[-1])
            recipe[PRODUCT] += 1  # Sticky AND after every padded row.
            copies = padded_rows
        elif kind in ("linear", "output_head", "attention_scale"):
            copies = {
                "linear": lanes, "output_head": shape[-1],
                "attention_scale": lanes * padded_rows,
            }[kind]
            recipe = Counter([ARS12])
        elif kind == "rotary_embedding":
            recipe, copies = Counter([ARS12]), 2 * lanes
        elif kind in ("attention_scores", "attention_values", "multiply"):
            inner = {"attention_scores": rotary_width, "attention_values": padded_rows,
                     "multiply": 1}[kind]
            copies = lanes * padded_rows if kind == "attention_scores" else lanes
            recipe = Counter([ARS12, *([PRODUCT] * inner)])
        elif kind == "softmax":
            recipe = Counter()
            for query in range(padded_rows):
                recipe.update(softmax_row(min(query + 1, prefix)))
            copies = shape[1]
        elif kind == "silu":
            recipe = Counter(silu_packets(0, 0))
            copies = lanes
            optional_clamps += lanes
        elif kind == "greedy_token_selection":
            recipe = Counter([COMPARE50, PRODUCT, PRODUCT, PRODUCT])
            copies = vocabulary - 1
        else:
            raise ValueError(f"unpriced operator: {kind}")
        packets.setdefault(node if by_node else kind, Counter()).update({
            size: count * copies for size, count in recipe.items()
        })
    return packets, optional_clamps


def tape_bounds(plan):
    selections = (1, 2)
    packets = Counter()
    optional_clamps = 0
    for prefix in selections:
        by_operator, clamps = selection_packets(plan, prefix, max(selections))
        for recipe in by_operator.values():
            packets.update(recipe)
        optional_clamps += clamps
    packets[PRODUCT] += len(selections)  # Final unscaled mask over both tokens.
    records = packets.total()
    packet_floor = sum(size * count for size, count in packets.items())
    file_floor = packet_floor + TAPE_OVERHEAD * records
    # Signed38 input floors into signed32 with TR6. TR's only DCF key is
    # six bits at either width, and both B2A packets are one ring triple.
    # Charge the widest sign predicate plus the full clamp on every lane.
    small = silu_packets(0, 0)
    wide = silu_packets(-(1 << 37), (1 << 37) - 1)
    max_records = records + (len(wide) - len(small)) * optional_clamps
    max_packets = packet_floor + (sum(wide) - sum(small)) * optional_clamps
    return records, file_floor, max_records, max_packets, max(max(packets), max(wide))


def test_generated_norm_matches_existing_native_packet_census():
    # exact_energy_packet_tests.rs: old 10,137 + WIDTH + 4*(WIDTH-1).
    assert norm_row(896).total() + 1 == 14_613
    assert softmax_row(1).total() == 17
    assert softmax_row(2).total() == 34
    assert ARS12 == 1796
    # exact-energy.md: published static comparison (predicate then B2A).
    assert COMPARE50 + PRODUCT == 3120


def test_generated_schedule_counts_both_selections_and_causal_masks():
    plan = semantic_plan()
    first, _ = selection_packets(plan, 1, 2)
    second, _ = selection_packets(plan, 2, 2)
    assert first["rms_norm"].total() == 6 * (norm_row(2).total() + 1)
    assert first["token_lookup"].total() == second["token_lookup"].total() == 2
    assert first["greedy_token_selection"].total() == second["greedy_token_selection"].total() == 8
    assert first["softmax"].total() == 34
    assert second["softmax"].total() == 51
    # transport_tests.rs pins seven material steps per unclamped SiLU scalar.
    assert first["silu"].total() == second["silu"].total() == 4 * 7


def test_generated_silu_corridor_pricing_uses_signed_floor_and_absolute_clamp():
    assert silu_packets(-512 * 64, 511 * 64)[:2] == [316, predicate(10)]
    assert silu_packets(-512 * 64 - 1, 511 * 64)[:2] == [316, predicate(11)]
    assert len(silu_packets(-1023 * 64, 1024 * 64 - 1)) == 7
    assert len(silu_packets(-1023 * 64 - 1, 0)) == 10
    assert silu_packets(0, 1024 * 64)[4:7] == [predicate(12), PRODUCT, PRODUCT]


def test_silu_signed38_endpoints_have_widest_clamped_recipe():
    limit = 1 << 37
    max_recipe = silu_packets(-limit, limit - 1)
    assert max_recipe[:2] == [conversion(6, 38, 32), predicate(32)]
    assert max_recipe[4:7] == [predicate(32), PRODUCT, PRODUCT]
    assert silu_packets(-limit, 0) == silu_packets(0, limit - 1) == max_recipe
    for lo, hi in ((-limit - 1, 0), (0, limit)):
        with pytest.raises(ValueError, match="exceeds signed38"):
            silu_packets(lo, hi)


def test_pinned_full_width_tape_bounds(pinned_metadata):
    plan = pinned_semantic_plan(*pinned_metadata)
    records, tape, maximum, payload_ceiling, largest = tape_bounds(plan)
    assert (records, tape, maximum) == (10_463_138, 9_240_362_688, 11_863_970)
    # Compare with the existing pinned request-device formula. Both ends of
    # the record interval use the same indexed replay bucket.
    guard = 33 * (1 << (2 * records - 1).bit_length())
    assert guard == 33 * (1 << (2 * maximum - 1).bit_length()) == 1_107_296_256
    assert 3 * 3_973_580_800 + 2 * (tape + guard) + (2 << 30) == 34_763_543_936
    assert largest == 43_256 < 16 << 20
    assert payload_ceiling == 10_443_066_736
    file_ceiling = payload_ceiling + maximum * TAPE_OVERHEAD
    assert file_ceiling == 10_917_625_536 < 32 << 30
    assert 3 * 3_973_580_800 + 2 * (file_ceiling + guard) + (2 << 30) == 38_118_069_632
