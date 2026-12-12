from collections import Counter
from dataclasses import replace
from decimal import Decimal, localcontext
from hashlib import sha256
from struct import pack, unpack_from

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_post_mlp_42 as tail_control
from examples.benchmarks import openfhe_post_mlp_gain as tail_packed
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.qwen_ckks_qkv import folded_projection, projection_table
from examples.benchmarks.qwen_ckks_rms_norm import normalization_plan
from pllm.runtime.ckks_diagonal_chain import _QUARTER_EXP, mean_centered_attention_context
from pllm.runtime.ckks_normalization import _INVERSE_RMS
from pllm.runtime.rotary_coefficients import default_rotary_coefficients
from test_openfhe_fixed_tail_source import _decimal_residuals


@pytest.fixture(scope="module")
def control():
    staged, binding, skip = upstream.generated_control()
    return staged, binding, skip, upstream.serialize_candidate(staged, binding, skip)


@pytest.fixture(scope="module")
def in_domain(control):
    # Separate fixture; seed 642 remains unchanged and below the energy floor.
    staged, binding, _, _ = control
    bits = np.random.default_rng(643).integers(0, 2, (6, upstream.HIDDEN))
    embeddings = np.copysign((15 + bits) / 1024, staged[0]).astype(np.float32)
    staged = (embeddings, *staged[1:])
    return staged, replace(binding, sha256=upstream.descriptor_operand_digest(staged)), embeddings[:, :128].copy()


def test_seed_642_refuses_out_of_range_without_retuning(control):
    report = upstream.discriminate(*control)
    assert report["tower_path"] == (54, 45, 44, (43, 24), 21, 20)
    assert report["status"] == "input-energy-refusal"
    assert report["positions"] == list(range(6))
    assert all(0.35 < lo <= hi < 0.41 for lo, hi in report["scaled_energy"])
    assert report["sha256"] == "188f8bd9a52a2b6a13dae37c85c540675b17d74c52964d29b9361c1becd6c2c3"


def _wire_graph(wire, offset, inputs):
    # Independently read record lengths, fingerprint ordered operands, and
    # record last-use intervals directly from the bytes in the manifest.
    count, = unpack_from("<H", wire, offset)
    offset += 2
    nodes = [sha256(pack("<H", i)).digest() for i in range(len(inputs))]
    towers, last = list(inputs), [None] * len(inputs)
    for _ in range(count):
        op, left, rhs = unpack_from("<HHH", wire, offset)
        size = {2: 8, 3: 32768, 6: 32768}.get(op, 0)
        end = offset + 6 + size
        binary = op in (0, 1)
        deps = (left, rhs) if binary else (left,)
        descriptor = pack("<HH", op, 0 if binary else rhs) + wire[offset + 6:end]
        for i in deps:
            descriptor += nodes[i]
            last[i] = len(nodes)
        nodes.append(sha256(descriptor).digest())
        towers.append(min(towers[i] for i in deps) - (op in (1, 3)))
        last.append(None)
        offset = end
    assert all(use is not None for use in last[:-1])
    return offset, nodes, towers, last


def _wire_peak(graph, input_count, *, reserved=0, retain=()):
    _, _, towers, last = graph
    active = [
        [t for i, t in enumerate(towers[:step + 1]) if i == step or i in retain or last[i] >= step]
        for step in range(input_count, len(towers))
    ]
    return max(map(sum, active)), max(map(len, active)) + reserved


def test_frozen_upstream_wire_counts_and_ordered_graph_equivalence(control):
    staged, binding, skip, wire = control
    report = upstream.discriminate(*control)
    assert len(wire) == 104_042_758
    position = len(upstream._MANIFEST) + 8 + 32
    legacy = bytearray(wire)
    legacy[len(upstream._MANIFEST) - 2] = ord("1")
    counts = ((4, 4, 67_174_400), (1, 5, 16_842_752), (1, 6, 16_842_752))
    for ordinal, ((rows, prefix, table_bytes), phase) in enumerate(zip(counts, report["phases"], strict=True)):
        assert (phase["rows"], phase["prefix"], phase["qkv_bytes"]) == (rows, prefix, table_bytes)
        assert wire[position:position + 8] == pack("<4H", ordinal, rows, prefix, prefix - rows)
        norm_start = position + 2 * (10 + rows)
        attn_start, *_ = norm = _wire_graph(wire, norm_start, (54,))
        attn_start += table_bytes
        attn_end, *_ = attn = _wire_graph(wire, attn_start, (43, 43, 24))
        position = attn_end + 32_768

        legacy_norm = normalization_plan(staged[1], staged[-2], rows, input_towers=54,
                                         rotation_keys=upstream.ROTATION_KEYS)
        schedule = PackedSchedule(4096, 43, value_towers=24)
        out = mean_centered_attention_context(schedule, 0, 1, 2, ordinal=ordinal, shapes=upstream.TWO_DECODE_SHAPES)
        legacy_attn = schedule.encode(out, output_towers=21)
        for stage, graph, start, old_wire, inputs, values in (
            ("input_norm", norm, norm_start, legacy_norm, (54,), (72, 128, 634, 671, 13, 0, 45, 491_962, 685)),
            ("attention", attn, attn_start, legacy_attn, (43, 43, 24), (136, 144, 402, 430, 13, 2, 21, 492_482, 442)),
        ):
            ops, op_cap, peak, cap, live, reserved, terminal, size, old_peak = values
            end, nodes, towers, _ = graph
            old_graph = _wire_graph(old_wire, 0, inputs)
            assert Counter(nodes) == Counter(old_graph[1])
            assert nodes[-1] == old_graph[1][-1]
            assert (len(nodes) - len(inputs), towers[-1], end - start) == (ops, terminal, size)
            assert _wire_peak(graph, len(inputs), reserved=reserved) == (peak, live)
            assert _wire_peak(old_graph, len(inputs), reserved=reserved)[0] == old_peak
            assert phase[stage] == {
                "sha256": sha256(wire[start:end]).hexdigest(), "input_towers": list(inputs),
                "output_towers": terminal, "plan_bytes": size, "operations": ops, "operation_cap": op_cap,
                "live_values": live, "live_value_cap": 24, "live_towers": peak, "live_tower_cap": cap,
                "logical_rotations": ([4, 32, 64, 256, 512, 2048] if stage == "input_norm"
                                      else [4, 16, 32, 64, 256, 512, 1024]),
            }
            with pytest.raises(ValueError, match=rf"{old_peak}/{cap} towers"):
                upstream._packed_admission(old_wire, stage, inputs, terminal, operation_cap=op_cap,
                                           tower_cap=cap, retained_values=reserved)
            legacy[start:end] = old_wire

        # Parser reserves two value slots, but its tower cap excludes the
        # caller's K/V references and the other head/output tile.
        assert _wire_peak(attn, 3, reserved=2, retain=(1, 2)) == (445, 14)
    assert len(wire) - position == 131_072
    assert sha256(legacy).hexdigest() == "4339188984c3c3d67c1bad3590cef1513e70652fb7fc2fee8238b205286d4794"
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream.discriminate(staged, binding, skip, bytes(legacy))


def test_first_reduction_moves_to_dependency_and_only_opt_in_changes_wire():
    schedule = PackedSchedule(4, 10, unary=True)
    first = schedule.multiply(0, 0)
    second = schedule.rotate(first, 1)
    other = schedule.multiply(first, first)
    reduction = schedule.first_reduction_add(first, second)
    result = schedule.add(reduction, other)
    legacy = pack("<16H", 5, 1, 0, 0, 5, 1, 1, 1, 1, 1, 0, 1, 2, 0, 4, 3)
    early = pack("<16H", 5, 1, 0, 0, 5, 1, 1, 0, 1, 2, 1, 1, 1, 0, 3, 4)
    assert schedule.encode(result, output_towers=8) == legacy
    assert schedule.encode(result, output_towers=8, early_reductions=True) == early
    assert schedule.encode(result, output_towers=8) == legacy


def test_fixed_tail_still_refuses_at_continuation_coefficient_gate(control):
    gamma, weights = control[0][4:6]
    coefficients, _ = tail.control.chebyshev_seed(tail.control.REPEATED_CONTROL)
    suffix, _ = tail.control._mlp_suffix(weights)
    silu_end, *_ = silu = _wire_graph(suffix, 0, (9,))
    assert (silu_end, len(silu[1]) - 1, silu[2][-1]) == (295_078, 26, 4)
    assert _wire_peak(silu, 1, reserved=2) == (57, 12)
    for rows in (4, 1, 1):
        plan, _, _ = tail.control.replacement_plan(
            lambda a, t, _: tail.control.blocked_chebyshev(a, t, coefficients),
            tail.control.REPEATED_CONTROL, 0, 20, gamma, rows,
        )
        encoded, *_ = tail.packed._build(plan.records, tail.packed.SQUARE_RECORD, 64)
        rms = _wire_graph(encoded, 0, (20,))
        assert (rms[0], len(rms[1]) - 1, rms[2][-1]) == (983_874, 120, 10)
        assert _wire_peak(rms, 1, reserved=1)[0] == 193
        assert _wire_peak(rms, 1, retain=(0,))[0] == 213
        records, _ = tail.packed._records(encoded, 0, 120)
        over_bound = [
            (ordinal, float(peak)) for ordinal, record in enumerate(records, 1)
            if len(record) > 6 and (peak := np.max(np.abs(np.frombuffer(record, dtype="<f8", offset=6)))) > 2
        ]
        assert over_bound == [(31, 3.1032801523424496), (42, 4.683978311947074)]
        with pytest.raises(ValueError, match="tail RMS coefficient outside profile"):
            upstream._packed_admission(encoded, "Q54 tail RMS", (20,), 10, operation_cap=128,
                                       tower_cap=195, retained_values=1)


@pytest.mark.parametrize(("word", "value"), [(0, 53), (2, 43), (3, 1), (7, 3), (8, 4)])
def test_fixed_candidate_rejects_wrong_profile_position_or_append(control, word, value):
    staged, binding, skip, wire = control
    offset = len(upstream._MANIFEST) + 2 * word + (32 if word >= 4 else 0)
    changed = wire[:offset] + pack("<H", value) + wire[offset + 2:]
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream.discriminate(staged, binding, skip, changed)


def test_fixed_candidate_rejects_changed_operand_and_skip(control):
    staged, binding, skip, wire = control
    with pytest.raises(ValueError, match="operand digest differs"):
        upstream.discriminate((*staged[:3], -staged[3], *staged[4:]), binding, skip, wire)
    with pytest.raises(ValueError, match="skip differs"):
        upstream.discriminate(staged, binding, -skip, wire)


def test_fixed_candidate_rejects_stale_decode_cache_prefix(control):
    staged, binding, skip, wire = control
    report = upstream.discriminate(*control)
    prefill = report["phases"][0]
    decode = len(upstream._MANIFEST) + 8 + 32 + 28 + (
        prefill["rms_bytes"] + prefill["qkv_bytes"] + prefill["attention"]["plan_bytes"] + prefill["skip_bytes"]
    )
    assert wire[decode:decode + 8] == pack("<4H", 1, 1, 5, 4)
    cache_prefix = decode + 6
    stale = wire[:cache_prefix] + pack("<H", 3) + wire[cache_prefix + 2:]
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream.discriminate(staged, binding, skip, stale)


@pytest.mark.parametrize("opcode", [2, 3, 6])
def test_packed_wire_domains_are_inclusive_and_finite(opcode):
    count = 1 if opcode == 2 else upstream.SLOTS

    def wire(value):
        return pack("<4H", 1, opcode, 0, 0) + np.full(count, value, dtype="<f8").tobytes()

    for value in (-2, 2):
        upstream._audit_packed_wire(wire(value), "Q54 packed")
    for value in (np.nextafter(-2., -np.inf), np.nextafter(2., np.inf), np.inf, np.nan):
        with pytest.raises(ValueError, match="Q54 packed coefficient outside profile"):
            upstream._audit_packed_wire(wire(value), "Q54 packed")


@pytest.mark.parametrize(("index", "bound", "label"), [(0, 2, "QKV"), (-1, 256, "QKV bias")])
def test_qkv_wire_domains_are_inclusive_and_finite(index, bound, label):
    values = np.zeros(2 * upstream.TILE_WIDTH**2 + 2 * upstream.SLOTS, dtype="<f8")
    for value in (-bound, bound):
        values[index] = value
        upstream._audit_qkv_wire(values.tobytes(), 1)
    for value in (np.nextafter(-float(bound), -np.inf), np.nextafter(float(bound), np.inf), -np.inf, np.nan):
        values[index] = value
        with pytest.raises(ValueError, match=f"Q54 {label} coefficient outside profile"):
            upstream._audit_qkv_wire(values.tobytes(), 1)


@pytest.mark.parametrize(("bound", "label"), [(2, "QKV"), (256, "QKV bias")])
def test_qkv_rejects_post_fold_domain_overflow(in_domain, bound, label):
    staged, binding, skip = in_domain
    q, k, v = staged[2]
    weights, bias = (value.copy() for value in q)
    operand = weights[:, 0] if bound == 2 else bias
    # Position zero is identity; position one folds these individually
    # admissible source values into bound * (cos(1) + sin(1)).
    operand[0], operand[32] = bound, -bound
    staged = (*staged[:2], ((weights, bias), k, v), *staged[3:])
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))
    with pytest.raises(ValueError, match=f"Q54 {label} coefficient outside profile"):
        upstream.serialize_candidate(staged, binding, skip)


@pytest.mark.parametrize(("bound", "label"), [(2, "QKV"), (256, "QKV bias")])
def test_qkv_post_fold_audit_preserves_binary64_boundary(in_domain, bound, label):
    staged, _, _ = in_domain
    q, k, v = staged[2]
    weights, bias = (np.zeros_like(value) for value in q)
    operand = weights[:, 0] if bound == 2 else bias
    c, s = default_rotary_coefficients(np.arange(6), upstream.FEATURES, upstream.THETA)
    c, s = (value[0, 0, 1:2].astype(np.float64) for value in (c, s))
    operand[0] = bound * 0.75
    partner = (bound - c[0, 0] * float(operand[0])) / s[0, 0]
    operand[32] = -np.nextafter(np.float32(partner), np.float32(np.inf))
    folded = c[0, 0] * float(operand[0]) - s[0, 0] * float(operand[32])
    assert folded > bound and np.float32(folded) == bound
    table = projection_table(((weights, bias), k, v), c, s, attention_layout=True)
    with pytest.raises(ValueError, match=f"Q54 {label} coefficient outside profile"):
        upstream._audit_qkv_wire(table, 1)


def test_rebound_in_domain_o_accepts_boundary_and_refuses_next_float32(in_domain, monkeypatch):
    staged, binding, skip = in_domain
    output = staged[3].copy()
    staged = (*staged[:3], output, *staged[4:])
    output[0, :2] = 2, -2
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))
    wire = upstream.serialize_candidate(staged, binding, skip)
    output[0, 0] = np.nextafter(np.float32(2), np.float32(np.inf))
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))

    def unexpected(*args, **kwargs):
        pytest.fail("coefficient refusal must precede replay")

    monkeypatch.setattr(upstream, "_program", unexpected)
    with pytest.raises(ValueError, match="Q54 O coefficient outside profile"):
        upstream.discriminate(staged, binding, skip, wire)


def _dense_decimal(staged, skip):
    """Independent dense evaluation of the serialized scalar semantics."""
    d = lambda x: Decimal.from_float(float(x))

    def dot(left, right):
        return sum(a * b for a, b in zip(left, right, strict=True))

    def polynomial(x, coefficients):
        result = Decimal(0)
        for coefficient in reversed(coefficients):
            result = result * x + d(coefficient)
        return result

    def reciprocal(u, iterations, low, high):
        e = 1 - u
        product = 1 + e
        amplitude = (high - low) / (high + low)
        at_zero = 1.0
        for _ in range(1, iterations):
            amplitude = amplitude**2 / 2
            at_zero = at_zero**2 - amplitude
            e = e**2 - d(amplitude)
            product *= e + d(at_zero)
        amplitude = amplitude**2 / 2
        factor = at_zero**2 - amplitude
        return product, factor, amplitude / factor

    def square_normalize(values, iterations, low, high):
        inverse, factor, error = reciprocal(sum(values), iterations, low, high)
        low, high = (1 - error)**2 / 6, (1 + error)**2
        scale = d(2 / ((low + high) * factor**2))
        return [v**2 * scale * inverse**2 for v in values], low, high

    embeddings, gamma, projections, output, _, _, epsilon, theta = staged
    cos, sin = default_rotary_coefficients(np.arange(6), 64, theta)
    projected = []
    with localcontext() as ctx:
        ctx.prec = 70
        norm = []
        for row in embeddings:
            scaled = [64 * d(x) for x in row]
            x = dot(scaled, scaled) * d(1 / (0.75 * 896)) + d((epsilon * 4096 - 1.25) / 0.75)
            norm.append([v * polynomial(x, _INVERSE_RMS) * d(g) for v, g in zip(scaled, gamma, strict=True)])
        for index, (w, b) in enumerate(projections):
            if index < 2:
                w, b = folded_projection(w, b, cos[0, 0].astype(float), sin[0, 0].astype(float))
            else:
                w, b = np.broadcast_to(w, (6, *w.shape)), np.broadcast_to(b, (6, *b.shape))
            projected.append([[dot(row, map(d, coeff)) + d(bias) for coeff, bias in zip(wi, bi, strict=True)]
                              for row, wi, bi in zip(norm, w, b, strict=True)])
        q, k, v = projected
        answer = []
        for position, query in enumerate(q):
            joined = []
            count = position + 1
            for head in range(2):
                scores = [dot(query[head * 64:(head + 1) * 64], key) / 128 for key in k[:count]]
                shift = sum(scores) * d(-1 / count)
                low, high = 0.999975, 10.613 * 1.000025
                coeffs = [c * (2 / (low + high)) / count for c in _QUARTER_EXP]
                quarter = [polynomial(score + shift, coeffs) for score in scores]
                half, low, high = square_normalize(quarter, 2, low, high)
                weights, low, high = square_normalize(half, 3, low, high)
                inverse, factor, _ = reciprocal(sum(weights), 4, low, high)
                joined.extend(dot(weights, column) * d(1 / factor) * inverse
                              for column in zip(*v[:count], strict=True))
            answer.append([dot(joined, map(d, coeff)) + d(residual)
                           for coeff, residual in zip(output, skip[position], strict=True)])
    return answer


def test_separate_in_domain_dense_fixture_checks_every_replayed_coordinate(in_domain, monkeypatch):
    staged, binding, skip = in_domain
    expected = _dense_decimal(staged, skip)
    compare = upstream._row_deficits

    def check(candidate, ideal, prefix, rows):
        lo, hi = (upstream._packed_rows(v, rows) for v in candidate)
        for lower, upper, row in zip(lo, hi, expected[prefix - rows:prefix], strict=True):
            assert all(Decimal.from_float(a) <= x <= Decimal.from_float(b)
                       for a, b, x in zip(lower, upper, row, strict=True))
        return compare(candidate, ideal, prefix, rows)

    monkeypatch.setattr(upstream, "_row_deficits", check)
    wire = upstream.serialize_candidate(staged, binding, skip)
    report = upstream.discriminate(staged, binding, skip, wire)
    assert report["status"] == "deterministic-slack"
    assert [row["position"] for row in report["rows"]] == list(range(6))
    assert all(0 <= row["l2_lower"] <= row["l2_upper"] < 0.001 and row["remaining_slack"] > 0
               for row in report["rows"])
    assert max(row["l2_upper"] for row in report["rows"]) == pytest.approx(
        9.140600058213551e-8, rel=0, abs=1e-14
    )
    assert min(row["remaining_slack"] for row in report["rows"]) == pytest.approx(
        0.0009999085939994177, rel=0, abs=1e-14
    )


@pytest.fixture(scope="module")
def composed():
    staged, binding, skip = upstream._generated_composition_operands()
    return staged, binding, skip, upstream.serialize_candidate(staged, binding, skip)


def test_generated_composition_replays_packed_residuals_against_dense_oracles(composed, monkeypatch):
    staged, _, skip, _ = composed
    ideal = np.asarray(_decimal_residuals(staged), dtype=np.float64)
    replayed = np.asarray(_dense_decimal(staged, skip), dtype=np.float64)
    replay_rms = tail_packed._replay_rms
    terminal_report = tail_packed._mixed_terminal_report
    offset = 0

    def check_source(source, records, gain, rows):
        actual = source.reshape(128, 32).T
        np.testing.assert_allclose(actual[:rows], replayed[offset:offset + rows], rtol=0, atol=2e-15)
        assert np.max(np.abs(actual[:rows] - ideal[offset:offset + rows])) > 1e-11
        assert not actual[rows:].any()
        return replay_rms(source, records, gain, rows)

    def check_terminals(actual, expected, rows):
        nonlocal offset
        dense, _ = tail_control._oracle(ideal[offset:offset + rows], staged[4], staged[5], active_rows=rows)
        np.testing.assert_allclose(expected, dense, rtol=0, atol=2e-12)
        terminal_report(actual, dense, rows)
        offset += rows
        return terminal_report(actual, expected, rows)

    monkeypatch.setattr(tail_packed, "_replay_rms", check_source)
    monkeypatch.setattr(tail_packed, "_mixed_terminal_report", check_terminals)
    report = upstream.generated_composition()
    assert offset == 6
    assert report["status"] == "fixed-token-pass"
    assert report["operand_sha256"] == "98777c568b7c4591dd096cb446e9146ece01736c301dabca8329977e03da3e41"
    assert report["upstream"]["sha256"] == "29b5f198fdd41f71e6ebef651e95b5527ceb83b5e0fe69655323ab305ffa7d1b"
    assert report["upstream"]["status"] == "deterministic-slack"
    assert 0 < max(row["l2_upper"] for row in report["upstream"]["rows"]) <= 2.857e-9
    assert report["tail"]["checked_terminal_slots"] == 24_576
    phases = report["tail"]["phases"]
    assert [(phase["prefix"], phase["rows"]) for phase in phases] == [(4, 4), (5, 1), (6, 1)]
    for phase in phases:
        assert max(phase["rms_relative_l2_per_row"]) <= 1e-7
        assert phase["mlp_max_abs_error_all_slots"] <= 5e-5
        assert phase["max_abs_inactive_by_terminal"] == [0, 0]
        for domain in phase["domains"]:
            lo, hi = domain["energy_with_error"]
            assert 0.0581516 <= lo <= hi <= 0.0601297


def test_unscaled_output_projection_fails_composed_rms(in_domain, monkeypatch):
    staged, binding, skip = in_domain
    wire = upstream.serialize_candidate(staged, binding, skip)
    assert upstream.discriminate(staged, binding, skip, wire)["status"] == "deterministic-slack"
    terminal_report = tail_packed._mixed_terminal_report
    observed = []

    def check(actual, expected, rows):
        rms, oracle = (v[0].reshape(128, 32)[:, :rows] for v in (actual, expected))
        observed.extend(np.linalg.norm(rms - oracle, axis=0) / np.linalg.norm(oracle, axis=0))
        return terminal_report(actual, expected, rows)

    monkeypatch.setattr(tail_packed, "_mixed_terminal_report", check)
    with pytest.raises(ValueError, match="mixed generated RMS exceeds output bounds"):
        upstream._composed_clear(staged, binding, skip, wire)
    assert 5e-7 < max(observed) < 5.3e-7


def test_composition_detects_dropped_prior_kv(composed, monkeypatch):
    program, repack = upstream._program, upstream._repack
    latest_kv = []

    def retain_latest(box, rows, prefix, *, query, gain):
        slots = repack(box, rows, prefix, query=query, gain=gain)
        if not query:
            latest_kv.append(slots)
        return slots

    def omit_prior(data, inputs, towers, terminal, *, rows, prefix=None):
        if prefix is not None and prefix > rows:
            inputs = (inputs[0], *latest_kv[-2:])
        return program(data, inputs, towers, terminal, rows=rows, prefix=prefix)

    monkeypatch.setattr(upstream, "_repack", retain_latest)
    monkeypatch.setattr(upstream, "_program", omit_prior)
    with pytest.raises(ValueError, match="mixed generated RMS exceeds output bounds"):
        upstream._composed_clear(*composed)


def test_composition_detects_wrong_output_projection(composed, monkeypatch):
    dense_weights = upstream._dense_weights

    def wrong_output(diagonals, rows, cols, width, tile):
        weights = dense_weights(diagonals, rows, cols, width, tile)
        return -weights if tile == upstream.WIDTH else weights

    monkeypatch.setattr(upstream, "_dense_weights", wrong_output)
    report = upstream._composed_clear(*composed)
    assert report["status"] == "deterministic-deficit"
    assert "tail" not in report


def test_composition_rejects_misordered_decode_phases(composed):
    staged, binding, skip, wire = composed
    _, phases, _, _, _ = upstream._candidate(staged, binding, skip)
    start = len(upstream._MANIFEST) + 8 + 32
    lengths = [2 * (10 + rows) + sum(map(len, phase[1:]))
               for phase, (rows, _) in zip(phases, upstream.TWO_DECODE_SHAPES, strict=True)]
    first = start + lengths[0]
    second = first + lengths[1]
    end = second + lengths[2]
    swapped = wire[:first] + wire[second:end] + wire[first:second] + wire[end:]
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream._composed_clear(staged, binding, skip, swapped)
