import ast
import json
import os
import re
import select
import sys
from collections import Counter
from dataclasses import replace
from decimal import Decimal, localcontext
from hashlib import blake2b, sha256
from pathlib import Path
from struct import pack, unpack_from
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_post_mlp_42 as tail_control
from examples.benchmarks import openfhe_post_mlp_gain as tail_packed
from examples.benchmarks import openfhe_q54_error_bound as q54_bound
from examples.benchmarks import openfhe_refresh_roles as roles
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.qwen_ckks_qkv import folded_projection, projection_table
from examples.benchmarks.qwen_ckks_rms_norm import normalization_plan
from pllm.runtime.ckks_diagonal_chain import _QUARTER_EXP, mean_centered_attention_context, output_projection_terms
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
        coowned_peak, coowned_values = _wire_peak(attn, 3, reserved=2, retain=(1, 2))
        assert (coowned_peak, coowned_values) == (445, 14)
        assert (coowned_peak + 43, coowned_peak + 20) == (488, 465)  # Other Q or prior O tile.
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


def _expected_lowered_rms(legacy):
    # Independent byte oracle: old result IDs >=31 shift by one and IDs
    # >=42 shift by three. All records except the two replacements are intact.
    remap = lambda old: old + (old >= 31) + 2 * (old >= 42)
    offset, records = 2, []
    for index in range(1, 121):
        op, left, rhs = unpack_from("<HHH", legacy, offset)
        end = offset + 6 + {2: 8, 3: 32_768, 6: 32_768}.get(op, 0)
        payload = legacy[offset + 6:end]
        left = remap(left)
        if op in (0, 1):
            rhs = remap(rhs)
        if index == 31:
            assert op == 3
            half = (np.frombuffer(payload, dtype="<f8") / 2).astype("<f8").tobytes()
            records.extend([pack("<HHH", 3, left, 0) + half, pack("<HHH", 0, 31, 31)])
        elif index == 42:
            assert op == 2
            shift, = unpack_from("<d", payload)
            records.extend(pack("<HHHd", 2, operand, 0, value)
                           for operand, value in zip((left, 43, 44), (2, 2, shift - 4), strict=True))
        else:
            records.append(pack("<HHH", op, left, rhs) + payload)
        offset = end
    assert offset == len(legacy)
    return pack("<H", len(records)) + b"".join(records)


def test_continuation_exact_wire_and_version_binding():
    staged, binding, skip = upstream._generated_composition_operands()
    profile = upstream.TailProfile.CONTINUATION_PRE64
    legacy = upstream.serialize_candidate(staged, binding, skip)
    wire = upstream.serialize_candidate(staged, binding, skip, tail_profile=profile)
    assert wire.startswith(b"pllm/ckks-fixed-continuation-pre64-clear/v1\0" + pack("<4H", 54, 20, 42, 0)
                           + bytes.fromhex(binding.sha256))
    tail_start = len(legacy) - len(upstream._MANIFEST) + len(profile.value)
    assert wire[len(profile.value):tail_start] == legacy[len(upstream._MANIFEST):]
    assert len(wire) == 107_682_786
    assert sha256(wire).hexdigest() == "b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0"

    offset = tail_start
    coefficients, _ = tail_control.chebyshev_seed(tail_control.REPEATED_CONTROL)
    for rows in (4, 1, 1):
        old, _ = tail._rms_plan(staged[4], rows, coefficients)
        end, nodes, towers, _ = graph = _wire_graph(wire, offset, (20,))
        encoded = wire[offset:end]
        assert encoded == _expected_lowered_rms(old)
        assert (len(encoded), len(nodes) - 1, towers[-1]) == (983_908, 123, 10)
        assert _wire_peak(graph, 1, reserved=1) == (193, 13)
        assert _wire_peak(graph, 1, reserved=1, retain=(0,))[0] == 213
        with pytest.raises(ValueError, match="213/195 towers"):
            upstream._packed_admission(encoded, "Q54 tail RMS", (20,), 10, operation_cap=128,
                                       tower_cap=195, retained_values=1, retained_inputs=(0,))
        records = upstream._audit_packed_wire(encoded, "Q54 tail RMS")
        assert [unpack_from("<H", record, 4)[0] for record in records if record[:2] == pack("<H", 5)] == [
            unpack_from("<H", record, 4)[0] for record in tail_packed._records(old, 0, 120)[0]
            if record[:2] == pack("<H", 5)
        ]
        offset = end
    assert wire[offset:] == tail_control._mlp_suffix(staged[5])[0]
    end, nodes, towers, _ = graph = _wire_graph(wire, offset, (9,))
    assert (end - offset, len(nodes) - 1, towers[-1], _wire_peak(graph, 1, reserved=2)) == (295_078, 26, 4, (57, 12))
    silu = upstream._audit_packed_wire(wire[offset:end], "Q54 tail SiLU")
    assert max(np.abs(np.frombuffer(record, dtype="<f8", offset=6)).max() for record in silu if len(record) > 6) == (
        1.1249768163454372
    )

    wrong_version = len(profile.value) - 2
    digest_start = len(profile.value) + 8
    for start, stop, replacement in (
        (wrong_version, wrong_version + 1, b"2"),
        (digest_start, digest_start + 1, bytes([wire[digest_start] ^ 1])),
        (tail_start + 1, tail_start + 2, b"\xff"),
        (-1, len(wire), b""),
        (len(wire), len(wire), b"\0"),
    ):
        with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
            upstream._composed_clear(staged, binding, skip, wire[:start] + replacement + wire[stop:], tail_profile=profile)
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream._composed_clear(staged, binding, skip, legacy, tail_profile=profile)
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream._composed_clear(staged, binding, skip, wire)


@pytest.fixture(scope="module")
def sealed():
    candidate = upstream._checked_generated_candidate(*upstream._generated_composition_operands())
    return candidate, *upstream._split_generated_candidate(candidate)


def test_q54_reply_selector_build_guard():
    native = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
    reply = "PLLM_OPENFHE_Q54_REPLY_TEST"
    custody = "PLLM_OPENFHE_Q54_CUSTODY_TEST"
    helper = "check_private_reply_spool"
    selector = "check_generated_q54_reply_retirement"

    for name, count in (("eval_key_ingress.h", 2), ("eval_key_ingress.cpp", 1)):
        text = (native / name).read_text()
        guarded = re.findall(rf"^#ifdef {reply}\n(.*?)^#endif$", text, re.M | re.S)
        assert sum(block.count(f"void {helper}(") for block in guarded) == text.count(helper) == count
        custody_blocks = re.findall(rf"^#ifdef {custody}\n(.*?)^#endif$", text, re.M | re.S)
        assert any("void check_q54_ciphertext_custody(" in block for block in custody_blocks)
    parser = (native / "q54_parser_test.cpp").read_text()
    assert parser.index(f"#ifndef {reply}\n#error ") < parser.index('#include "provider_probe.cpp"')
    assert f'selector == "{selector}"' in parser
    assert f"{selector}(context);" in parser
    assert f"{helper}({{" in parser
    ordinary = (native / "CMakeLists.txt").read_text()
    assert "add_library(pllm_openfhe_probe STATIC eval_key_ingress.cpp provider_probe.cpp)" in ordinary
    assert all(word not in ordinary for word in (reply, custody, "q54_parser_test.cpp", "q54_custody_test.cpp"))


def test_q54_private_endpoint_order_and_transport():
    native = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
    provider = (native / "provider_probe.cpp").read_text()
    client = provider.split("[[maybe_unused]] StagedQ54Result generated_q54_client(", 1)[1].split(
        "[[maybe_unused]] void generated_q54_evaluator(", 1,
    )[0]
    evaluator = provider.split("[[maybe_unused]] void generated_q54_evaluator(", 1)[1].split(
        "enum class RmsArm", 1,
    )[0]
    for endpoint, milestones in (
        (client, ("read_generated_q54_client_fixture", "epoch.read_admission", "KeyGen()",
                  "keys.publicKey.reset()", "epoch.bind_client", "write_refresh_keys",
                  "write_generated_q54_request", "request.finish()", "send_fd.close_checked", "stage_generated_q54_reply",
                  "receive_fd.close_checked", "check_continuation_state(context, ciphertext, towers, true)",
                  "GetScalingFactor()", "context->Decrypt", "GetLogError()", "GetRealPackedValue()", "return staged")),
        (evaluator, ("PipeInputBuffer plan_buffer", "GeneratedQ54Evaluator evaluator", "plan.eof()",
                     "plan_fd.close_checked", "select_generated_scratch", "scratch.close_checked",
                     "PipeInputBuffer request_buffer",
                      "bind_evaluator_session(admission_binding, request,",
                     "ContinuationKeys keys(request,", "evaluator.evaluate(keys, request,",
                     "receive_fd.close_checked", "require_no_evaluation_keys", "reply.finish()",
                     "send_fd.close_checked")),
    ):
        positions = [endpoint.index(milestone) for milestone in milestones]
        assert positions == sorted(positions)
        assert "std::cout" not in endpoint and "/dev/fd/" not in endpoint
    assert client.count("context->Decrypt") == 1
    assert "fresh_tail, diagnostics != nullptr, balanced_mlp, rotation_parity, fourfold, early_value)" in client
    assert "fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value)" in evaluator
    retire = provider.split("spool.finish(request, wire, [&] {", 1)[1].split("});", 1)[0]
    assert retire.index("keys.finish()") < retire.index("close_request()")
    rust = (native / "src/main.rs").read_text()
    for role, checks in (
        ("client", ("OwnedProbeFd", "require_generated_q54_pipes", "require_generated_q54_null",
                    "fixture_buffer(STDIN_FILENO)", "result(STDOUT_FILENO)",
                     "generated_q54_client(", "write_generated_q54_slots", "write_q54_decode_diagnostics",
                     "result.finish()", "return 0")),
        ("evaluator", ("OwnedProbeFd", "require_generated_q54_plan_fd", "S_IFDIR",
                       "require_generated_q54_pipes", "require_generated_q54_null",
                       "generated_q54_evaluator(plan_fd", "return 0")),
    ):
        symbol = f"pllm_openfhe_probe_generated_q54_{role}"
        entry = provider.split(f'extern "C" int {symbol}(', 1)[1].split("\n}\n", 1)[0]
        assert f"noexcept {{\n    return run_generated_q54_{role}(" in entry
        boundary = provider.split(f"int run_generated_q54_{role}(", 1)[1].split("\n}\n", 1)[0]
        milestones = ("noexcept", "try {", "require_generated_q54_owned_fds", *checks,
                      "catch (...)", "return 1")
        positions = [boundary.index(milestone) for milestone in milestones]
        assert positions == sorted(positions)
        assert rust.count(f"{symbol}(") == 2
        assert symbol not in (native / "eval_key_ingress.h").read_text()


@pytest.fixture
def q54_role_arguments(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Q54 argument validation touched a process or descriptor")

    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(roles, "os", SimpleNamespace(pipe=unexpected, close=unexpected))
    monkeypatch.setattr(roles, "subprocess", SimpleNamespace(Popen=unexpected))
    checks = []
    options = dict(mode=["--packed-inputs", "--generated-q54-v1"], evaluator_threads=1,
                   resources=SimpleNamespace(remaining=checks.append, launch=unexpected), deadline=42,
                   request_read=3, request_write=4, reply_read=5, reply_write=6, plan_fd=7, scratch_fd=8)
    return options, checks


@pytest.mark.parametrize("selector", [
    "--generated-q54-v1", "--generated-q54-fresh-tail-v1", "--generated-q54-fresh-tail-diagnostics-v1",
    "--generated-q54-fresh-tail-balanced-mlp-v1",
    "--generated-q54-rotation-parity-v1",
    "--generated-q54-fourfold-v1",
    "--generated-q54-early-value-v1",
    "--generated-q54-delayed-attention-v1",
])
def test_q54_fake_role_arguments_and_inheritance(q54_role_arguments, selector):
    options, checks = q54_role_arguments
    options["mode"] = ["--packed-inputs", selector]
    client, evaluator = roles._generated_q54_role_args(Path("fake probe"), **options)
    assert client == (["fake probe", "refresh-client-v1", "4", "5",
                       "--packed-inputs", selector], (4, 5))
    assert evaluator == (["fake probe", "refresh-evaluator-v1", "7", "8", "3", "6",
                          "--packed-inputs", selector, "--evaluator-threads=1"], (7, 8, 3, 6))
    assert checks == [42]


@pytest.mark.parametrize("change, error", [
    ({"mode": ["--packed-inputs"]}, "requires only"),
    ({"mode": ["--generated-q54-v1"]}, "requires only"),
    ({"mode": ["--generated-q54-v1", "--packed-inputs"]}, "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-v1", "--packed-inputs"]}, "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-v1", "--continuation-43"]}, "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-v1", "--evaluator-threads=1"]}, "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-v1", "--generated-q54-rotation-parity-v1"]}, "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-early-value-v1", "--generated-q54-rotation-parity-v1"]},
     "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-delayed-attention-v1", "--generated-q54-early-value-v1"]},
     "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-delayed-value-v1"]}, "requires only"),
    ({"mode": ["--packed-inputs", "--generated-q54-delayed-attention-v1"], "evaluator_threads": 4},
     "one evaluator thread"),
    ({"evaluator_threads": 4}, "one evaluator thread"),
    ({"evaluator_threads": True}, "one evaluator thread"),
    ({"resources": None}, "shared resource deadline"),
    ({"deadline": None}, "shared resource deadline"),
    ({"deadline": float("nan")}, "shared resource deadline"),
    ({"deadline": float("inf")}, "shared resource deadline"),
    ({"request_write": 5}, "distinct inherited descriptors"),
    ({"plan_fd": 8}, "distinct inherited descriptors"),
    ({"scratch_fd": 4}, "distinct inherited descriptors"),
    ({"request_read": 2}, "distinct inherited descriptors"),
    ({"reply_write": 1 << 31}, "distinct inherited descriptors"),
    ({"reply_read": "5"}, "distinct inherited descriptors"),
])
def test_q54_fake_roles_refuse_invalid_arguments(q54_role_arguments, change, error):
    options, checks = q54_role_arguments
    with pytest.raises(ValueError, match=error):
        roles._generated_q54_role_args("fake probe", **(options | change))
    assert not checks


def test_q54_fake_roles_require_darwin_and_propagate_expired_scope(q54_role_arguments, monkeypatch):
    options, checks = q54_role_arguments
    monkeypatch.setattr(roles.sys, "platform", "linux")
    with pytest.raises(ValueError, match="requires Darwin"):
        roles._generated_q54_role_args("fake probe", **options)
    assert not checks
    monkeypatch.setattr(roles.sys, "platform", "darwin")
    expired = TimeoutError("shared deadline expired")

    def remaining(deadline):
        checks.append(deadline)
        raise expired

    options["resources"].remaining = remaining
    with pytest.raises(TimeoutError) as refused:
        roles._generated_q54_role_args("fake probe", **options)
    assert refused.value is expired and checks == [42]


def test_q54_rust_argument_validation_precedes_legacy_flag_stripping():
    root = Path(__file__).resolve().parents[1]
    rust = (root / "benchmarks/native/openfhe_refresh/src/main.rs").read_text()
    parser = rust.split("fn parse_generated_q54_role(", 1)[1].split("fn run_generated_q54_role(", 1)[0]
    main = rust.split("fn main()", 1)[1]
    assert "[role, send, receive, packed, profile]" in parser
    assert "[role, plan, scratch, receive, send, packed, profile, threads]" in parser
    for guard in ('role == "refresh-client-v1"', 'role == "refresh-evaluator-v1"',
                  'packed == "--packed-inputs"', 'is_generated_q54_selector(profile)'):
        assert guard in parser
    selector = rust.split("fn is_generated_q54_selector(", 1)[1].split("\n}", 1)[0]
    assert 'arg == "--generated-q54-v1"' in selector
    assert 'arg == "--generated-q54-fresh-tail-v1"' in selector
    assert "arg == Q54_FRESH_TAIL_DIAGNOSTICS" in selector
    assert "arg == Q54_ROTATION_PARITY" in selector
    assert "arg == Q54_EARLY_VALUE" in selector
    assert "arg == Q54_DELAYED_ATTENTION" in selector
    assert (main.index("is_generated_q54_selector(arg)")
            < main.index("return finish(run_generated_q54_role(&args))") < main.index("args.pop()"))
    assert parser.count('threads == "--evaluator-threads=1"') == 1
    assert "generated_fd(arg)?" in parser and "fds[..index].contains(&fd)" in parser
    assert "descriptors([send, receive])?" in parser
    assert "descriptors([plan, scratch, receive, send])?" in parser
    assert 'filter(|&value| value >= 3)' in rust.split("fn generated_fd(", 1)[1].split("enum GeneratedQ54Role", 1)[0]
    python = (root / "examples/benchmarks/openfhe_refresh_roles.py").read_text()
    assert python.count("_run_generated_q54_roles(") == 1
    assert "_generated_q54_role_args(" not in python.split("def run_roles(", 1)[1]


@pytest.mark.parametrize("profile", ["full", "fresh", "diagnostic", "parity", "fourfold", "early-value", "delayed-attention"])
@pytest.mark.parametrize("fault, refusal", [
    ("none", None),
    ("plan", "plan pin"),
    ("scratch", "disk space"),
    ("evaluator_launch", "launch refused"),
    ("client_launch", "launch refused"),
    ("close", "close refused"),
    ("pipe_close", "close refused"),
    ("scratch_close", "close refused"),
    ("role_pipe_plan_close", "broken fixture pipe"),
    ("role_scratch_close", "broken fixture pipe"),
    ("epipe", "broken fixture pipe"),
    ("stall", "deadline"),
    ("no_eof", "deadline"),
    ("cancel", "cancelled"),
    ("early_eof", "premature"),
    ("short", "premature"),
    ("wrong_mode", "byte limit|premature"),
    ("overflow", "byte limit"),
    ("nonfinite", "nonfinite"),
    ("peer_exit", r"^generated Q54 observed evaluator exit status \+7$"),
    ("late_client_exit", r"^generated Q54 observed client exit status -13$"),
    ("replay", r"^generated Q54 observed client exit status \+1$"),
    ("early_zero", "before fixture EOF"),
    ("wait_mismatch", "exit changed"),
    ("terminal", "terminal veto"),
    ("post_plan", "provider plan pin"),
    ("unpriced_slots", "quoted allowances"),
    ("unpriced_transport", "quoted allowances"),
])
def test_q54_mocked_role_lifecycle(monkeypatch, fault, refusal, profile):
    from examples.benchmarks import openfhe_ckks_continuation as ckks
    from examples.benchmarks import openfhe_six_row_comparison as comparison
    from pllm.runtime import benchmark_resources

    fresh_tail = profile in {"fresh", "diagnostic"}
    delayed_attention = profile == "delayed-attention"
    early_value = profile == "early-value"
    fourfold = early_value or delayed_attention or profile == "fourfold"
    diagnostics = fourfold or profile == "diagnostic"
    rotation_parity = profile == "parity"
    trailer = b"".join(pack("<diBBBB", 2.0**42 + 1, 20, 1, phase, terminal, level)
                       for phase in range(3) for terminal, level in enumerate((44, 52)))
    metadata = trailer if diagnostics else b""
    residuals = b"".join(pack("<d", value) * 4096 for value in (2.5, 3.5, 4.5)) if delayed_attention else b""
    expected_size = 196_608 + len(residuals) + len(metadata)

    def pin(data):
        return len(data), sha256(data).hexdigest(), blake2b(data, digest_size=32).hexdigest()

    request = comparison._generated_delayed_comparison() if delayed_attention else None
    fixture = request.fixture if delayed_attention else b"fixture bytes"
    if delayed_attention:
        quote = request._delayed_role_quote()
        if fault == "unpriced_slots":
            quote["common_bytes"]["client_slot_workspace"] -= 1
        elif fault == "unpriced_transport":
            quote["common_bytes"]["pipe_buffers"] -= 1
    else:
        quote = {"common_bytes": {"pipe_buffers": 2_170_880 - int(fault == "unpriced_transport"),
                                   "client_slot_workspace": 3 * expected_size + 1 + (32 << 10)
                                   - int(fault == "unpriced_slots")},
                 "minimum_scratch_disk_bytes": 4096, "memory": {}}
    plan = b"plan bytes"
    monkeypatch.setattr(upstream, "_FRESH_TAIL_FIXTURE_PIN" if fresh_tail else "_CLIENT_PIN", pin(fixture))
    monkeypatch.setattr(upstream, "_FRESH_TAIL_PLAN_PIN" if fresh_tail else "_PROVIDER_PIN", pin(plan))
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    assert roles._Q54_RESULT_BYTES == 196_608
    terminals = pack("<d", float("nan") if fault == "nonfinite" else 1.5) * 24_576
    wire = terminals + residuals + metadata
    if fault == "wrong_mode":
        # Mode 8 can receive a complete legacy diagnostic frame from a wrong client.
        wire = terminals + (trailer if delayed_attention or not diagnostics else b"")
    if fault == "overflow":
        wire += b"x"
    elif fault == "short":
        wire = wire[:-1]
    elif fault == "early_eof":
        wire = b""

    events, live, registered, sent, children, waits = [], set(), {}, bytearray(), [], []
    roster = iter(range(3, 13))
    ticks = writes = reads = received = 0
    plan_offset = 0
    role_error = BrokenPipeError("broken fixture pipe")
    close_errors = {
        fd: OSError(f"close refused for fd {fd}")
        for fd in {
            "close": (4,),
            "pipe_close": (5,),
            "scratch_close": (3,),
            "role_pipe_plan_close": (11, 4),
            "role_scratch_close": (3,),
        }.get(fault, ())
    }
    if fault in {"epipe", "role_pipe_plan_close", "role_scratch_close"}:
        expected_error = role_error
    else:
        expected_error = next(iter(close_errors.values()), None)

    def acquire():
        fd = next(roster)
        live.add(fd)
        return fd

    def close(fd):
        events.append(("close", fd))
        assert fd in live
        live.remove(fd)
        if fd in close_errors:
            raise close_errors[fd]

    def open_fd(path, flags):
        assert path in ("pinned-plan", "pinned-scratch")
        assert flags & os.O_NOFOLLOW
        assert bool(flags & os.O_DIRECTORY) == (path == "pinned-scratch")
        return acquire()

    def read_plan(fd, size):
        nonlocal plan_offset
        assert fd == 4 and fd in live
        payload = b"x" * len(plan) if fault == "plan" or (fault == "post_plan" and waits) else plan
        data = payload[plan_offset:plan_offset + min(size, 3)]
        plan_offset += len(data)
        return data

    def rewind(fd, offset, whence):
        nonlocal plan_offset
        assert (fd, offset, whence) == (4, 0, os.SEEK_SET)
        plan_offset = 0

    def set_blocking(fd, blocking):
        assert fd in {10, 11} and fd in live and blocking is False

    def pipe_write(fd, view):
        nonlocal writes
        assert fd == 10 and fd in live and len(view) <= roles._Q54_IO_CHUNK
        writes += 1
        if expected_error is role_error:
            raise role_error
        if writes == 1:
            raise BlockingIOError
        count = min(roles._Q54_IO_CHUNK if delayed_attention else 3, len(view))
        sent.extend(view[:count])
        return count

    def pipe_read(fd, vectors):
        nonlocal reads, received
        assert fd == 11 and fd in live
        view, = vectors
        assert len(view) == expected_size + 1 - received
        reads += 1
        if reads == 1 or (10 in live and fault != "early_eof"):
            raise BlockingIOError
        if fault == "no_eof" and received == expected_size:
            raise BlockingIOError
        # Make a trailing byte arrive separately, after a full valid-length result.
        available = expected_size if fault == "overflow" and received < expected_size else len(wire)
        count = min(70_000, len(view), available - received)
        view[:count] = wire[received:received + count]
        received += count
        return count

    monkeypatch.setattr(roles, "os", SimpleNamespace(
        O_RDONLY=os.O_RDONLY, O_NOFOLLOW=os.O_NOFOLLOW, O_DIRECTORY=os.O_DIRECTORY,
        O_NONBLOCK=os.O_NONBLOCK, SEEK_SET=os.SEEK_SET, pipe=lambda: (acquire(), acquire()),
        open=open_fd, close=close, fstat=lambda fd: SimpleNamespace(st_mode=0o100600, st_size=len(plan)),
        fstatvfs=lambda fd: SimpleNamespace(
            f_frsize=4096,
            f_bavail=(quote["minimum_scratch_disk_bytes"] + 4095) // 4096 if fault != "scratch" else 0,
        ),
        read=read_plan, lseek=rewind, set_blocking=set_blocking, write=pipe_write, readv=pipe_read,
    ))

    def poll_events(timeout_ms):
        nonlocal ticks
        assert 0 < timeout_ms <= 100
        ticks += 1
        return [] if fault == "stall" else list(registered.items())

    monkeypatch.setattr(roles, "select", SimpleNamespace(
        POLLOUT=select.POLLOUT, POLLIN=select.POLLIN, POLLNVAL=select.POLLNVAL,
        poll=lambda: SimpleNamespace(register=registered.__setitem__, unregister=registered.pop, poll=poll_events),
    ))

    def acknowledge(process, *, deadline):
        remaining(deadline)
        if process.role == "evaluator" and fault in {"peer_exit", "early_zero"}:
            waits.append(process.role)
            return 7 if fault == "peer_exit" else 0
        if 10 in live or 11 in live:
            return None
        if fault == "wait_mismatch":
            raise RuntimeError("exit changed")
        waits.append(process.role)
        if process.role == "client":
            return {"late_client_exit": -13, "replay": 1}.get(fault, 0)
        return 0

    def launch(factory, argv, *, stdin, stdout, stderr, pass_fds, exact_exit_deadline):
        remaining(exact_exit_deadline)
        assert factory is roles.subprocess.Popen
        assert stderr == roles.subprocess.DEVNULL
        evaluator = not children
        role = "evaluator" if evaluator else "client"
        events.append(("launch", role))
        if evaluator:
            assert (stdin, stdout) == (roles.subprocess.DEVNULL,) * 2
            assert pass_fds == (4, 3, 5, 8) and live == set(range(3, 13))
        else:
            assert (stdin, stdout) == (9, 12)
            assert pass_fds == (6, 7) and live == {3, 4, 6, 7, 9, 10, 11, 12}
        selector = {
            "full": "--generated-q54-v1", "fresh": "--generated-q54-fresh-tail-v1",
            "diagnostic": "--generated-q54-fresh-tail-diagnostics-v1",
            "parity": "--generated-q54-rotation-parity-v1",
            "fourfold": "--generated-q54-fourfold-v1",
            "early-value": "--generated-q54-early-value-v1",
            "delayed-attention": "--generated-q54-delayed-attention-v1",
        }[profile]
        assert argv == ["fake probe", f"refresh-{role}-v1", *map(str, pass_fds), "--packed-inputs", selector,
                        *(["--evaluator-threads=1"] if evaluator else [])]
        if fault == f"{role}_launch":
            raise OSError("launch refused")
        process = SimpleNamespace(role=role, returncode=99)
        children.append(process)
        return process

    def remaining(deadline):
        assert deadline in (60, 90)
        if deadline == 60 and ticks >= 15:
            raise TimeoutError("deadline")
        return 0.1

    def check(*, deadline):
        assert deadline == 60
        if fault == "cancel" and ticks:
            raise RuntimeError("cancelled")

    def run_record(record):
        if record == "retire":
            assert waits == ["evaluator", "client"] and not live
            events.append("retire")
            return
        raise AssertionError(record)

    def fail(exc):
        assert not live
        assert scope.custody_incomplete == entry.incomplete == bool(close_errors)
        if expected_error is not None:
            assert exc is expected_error
        events.append("fail")

    entry = SimpleNamespace(run=run_record, records={"retire": "retire", "result": "result"},
                            fail=fail, isolated_launch_attempted=False, incomplete=False)

    def handoff():
        events.append("handoff")
        if fault == "terminal":
            raise RuntimeError("terminal veto")

    scope = SimpleNamespace(
        _scopefull=entry, policy=SimpleNamespace(interval_seconds=0.1), launch=launch, remaining=remaining,
        check=check, acknowledge_child_exit=acknowledge, child_work_deadline=lambda deadline: deadline - 30,
        start=lambda: events.append("start"), begin_terminal=lambda: events.append("begin_terminal"),
        freeze_diagnostics=lambda: {}, _action=lambda record, action: action(),
        publication_eligible=lambda: events.append("eligible"), finish=lambda: events.append("finish"),
        _success_handoff=handoff, custody_incomplete=False,
    )
    def new_scope(policy):
        assert not events
        if delayed_attention:
            scope.policy = policy
        return scope

    launch_checks = []

    def observe(*, launch, _deadline):
        assert launch is True and _deadline == 60
        assert not children
        launch_checks.append(_deadline)

    monkeypatch.setattr(benchmark_resources, "ExecutionResourceScope", new_scope)
    if delayed_attention:
        scope.observe = observe
    else:
        monkeypatch.setattr(ckks, "ckks_resource_policy", lambda quote: object())

    def publish(result):
        assert events[-1] == "handoff" and fault == "none"
        events.append("publish")
        return result

    def run_roles():
        def measure(resources):
            assert resources is scope and events == ["start"]
            with roles._generated_q54_scratch("pinned-scratch", resources) as scratch:
                result = roles._run_generated_q54_roles(
                    "fake probe", fixture, "pinned-plan", scratch, quote=quote, resources=resources,
                    deadline=resources.child_work_deadline(90), assessment_bytes=0, fresh_tail=fresh_tail,
                    rotation_parity=rotation_parity,
                    diagnostics=diagnostics, fourfold=fourfold, early_value=early_value,
                    delayed_attention=delayed_attention, _comparison=request,
                )
                if delayed_attention:
                    assert type(result) is roles._Q54DelayedResult
                    frame = result._take_frame(request._launch_identity)
                    assert len(frame) == 295_008
                    assert frame[:196_608] == terminals
                    assert frame[196_608:294_912] == residuals
                    assert frame[294_912:] == trailer
                    with pytest.raises(ValueError, match="delayed result already consumed"):
                        result._take_frame(request._launch_identity)
                    result = True
            return {"result": result}

        staged = ckks.supervise_ckks_control(measure, quote["memory"], deadline=90,
                                             stage_report=lambda report: report["result"])
        return publish(staged)

    if refusal is None:
        result = run_roles()
        if delayed_attention:
            assert result is True
        else:
            slots, received_metadata = result if diagnostics else (result, b"")
            assert bytes(received_metadata) == metadata
            assert slots.dtype.str == "<f8" and slots.shape == (24_576,) and not slots.flags.writeable
            assert (slots == 1.5).all()
        assert sent == fixture and received == expected_size and writes > 2 and reads > 2
        assert events[-6:] == ["begin_terminal", "retire", "eligible", "finish", "handoff", "publish"]
    else:
        with pytest.raises((ValueError, OSError, RuntimeError), match=refusal) as caught:
            # An ambient handled exception is not a failed descriptor scope.
            try:
                raise LookupError("ambient exception")
            except LookupError:
                run_roles()
        if expected_error is not None:
            assert caught.value is expected_error
        if close_errors:
            assert all(events.count(("close", fd)) == 1 for fd in range(3, 13))
            assert "begin_terminal" not in events
        assert "publish" not in events
        assert events.count("fail") == 1
        assert ("retire" in events) == (fault == "terminal")
    if delayed_attention:
        assert launch_checks == ([] if fault in {"unpriced_slots", "unpriced_transport"} else [60])
    assert not live


@pytest.mark.parametrize("invalid", [
    {"fresh_tail": True}, {"diagnostics": False}, {"balanced_mlp": True},
    {"rotation_parity": True}, {"fourfold": False}, {"early_value": True},
])
def test_q54_delayed_attention_refuses_incompatible_modes_before_artifact_access(monkeypatch, invalid):
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(upstream, "_require_generated_payload",
                        lambda *args: pytest.fail("invalid mode accessed the fixture"))
    mode = dict(diagnostics=True, fourfold=True, delayed_attention=True)
    with pytest.raises(ValueError, match="delayed attention requires full fourfold with diagnostics alone"):
        roles._run_generated_q54_roles(
            "fake probe", b"fixture", "plan", 3, quote=None, resources=None, deadline=42,
            assessment_bytes=0, **(mode | invalid),
        )


def test_q54_delayed_attention_has_no_public_benchmark_cli(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["openfhe_fixed_upstream.py", "--generated-q54-delayed-attention-probe", "probe"])
    monkeypatch.setattr(upstream, "run_generated_q54_benchmark",
                        lambda *args, **kwargs: pytest.fail("unqualified delayed mode launched"))
    with pytest.raises(SystemExit) as exit_info:
        upstream.main()
    assert exit_info.value.code == 2
    assert "unrecognized arguments: --generated-q54-delayed-attention-probe probe" in capsys.readouterr().err


def test_q54_early_value_signed_cross_plane_and_padding_poison(sealed):
    candidate, _, _ = sealed
    for (rows, _), (_, _, _, program, _) in zip(upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True):
        records = upstream._audit_packed_wire(program, "Q54 original value")
        rewritten = upstream._early_value_records(records)
        slots = np.arange(upstream.SLOTS)
        # Distinct signed tags in both 2048-slot planes, including near their ends.
        x = np.where(slots % 3 == 0, -slots - 1, slots + 1).astype(np.int64)
        mask = np.asarray(output_projection_terms(rows, upstream.SLOTS, diagonals=(1, 0))[0][1], dtype=bool)
        poison = np.where(slots % 4 >= rows, (1 << 21) * (2 * (slots % 2) - 1), 0)

        def reduce(schedule, start):
            nodes = {126: start}
            for node, record in enumerate(schedule[124:134], start=127):
                op, left, right = unpack_from("<HHH", record)
                nodes[node] = nodes[left] + nodes[right] if op == 0 else np.roll(nodes[left], -right)
            return nodes[136]

        for operand in (x, x + poison):
            expected = 8 * sum(operand[(slots + 4 * term) % upstream.SLOTS] for term in range(8))
            np.testing.assert_array_equal(reduce(records, operand), expected)
            np.testing.assert_array_equal(reduce(rewritten, operand), expected)
            local_wrap = 8 * sum(operand[slots // 2048 * 2048 + (slots + 4 * term) % 2048] for term in range(8))
            assert np.any(expected[2020:2048] != local_wrap[2020:2048])
            assert np.any(expected[-28:] != local_wrap[-28:])
        # The unchanged O mask discards both the poisoned row lanes and the
        # other diagonals. Active diagonal-zero lanes remain exact.
        clean, poisoned = reduce(rewritten, x), reduce(rewritten, x + poison)
        np.testing.assert_array_equal(np.where(mask, poisoned, 0), np.where(mask, clean, 0))
        if rows < 4:
            assert np.any(poisoned[~mask] != clean[~mask])
        for index, wrong in ((124, (5, 126, 16)), (125, (0, 126, 126))):
            bad = records.copy()
            bad[index] = pack("<HHH", *wrong)
            with pytest.raises(ValueError, match="value suffix differs"):
                upstream._early_value_records(bad)


def test_q54_early_value_replays_two_heads_and_keeps_clear_headroom(sealed):
    _, _, fixture = sealed
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._checked_generated_candidate(staged, binding, skip)
    phases = []
    program = upstream._program

    def check(frame, event, _):
        if event == "return" and frame.f_code is program.__code__:
            state = frame.f_locals
            prefix = state["prefix"]
            if prefix is None or unpack_from("<HHH", state["records"][124]) != (0, 126, 126):
                return
            phases.append((state["rows"], prefix))
            values = state["values"]
            scale_extent, scalar_extent, terminal_extent = (10, 20, 0.759) if prefix == 4 else (1, 2, 0.362)
            for nodes, cap in ((range(127, 137), scale_extent), ((137,), scalar_extent), ((138,), terminal_extent)):
                assert all(np.max(np.abs(values[node])) < cap for node in nodes)
            assert state["levels"][126:139] == [23] * 11 + [22, 21]

    old = sys.getprofile()
    sys.setprofile(check)
    try:
        terminals = upstream._generated_q54_early_value_clear(staged, binding, candidate, fixture)
    finally:
        sys.setprofile(old)
    assert phases == [(4, 4), (4, 4), (1, 5), (1, 5), (1, 6), (1, 6)]
    assert sum(terminal.size for terminal in terminals) == 24_576


@pytest.mark.parametrize("mode", [
    (False, True, False, False, False),
    (True, True, False, False, True),
    (False, False, False, False, True),
    (False, True, True, False, True),
    (False, True, False, True, True),
])
def test_q54_early_value_requires_full_fourfold(mode):
    with pytest.raises(ValueError, match="fourfold"):
        roles._check_q54_mode(*mode, early_value=True)


def test_q54_delayed_value_contract_refuses_state_and_schedule_drift(sealed):
    candidate, _, _ = sealed
    for _, _, _, program, _ in candidate.phases:
        schedule = upstream._delayed_value_schedule(program)
        assert [step.ssa for step in schedule if step.reduce_after] == [133]
        assert [step.rotations for step in schedule] == [
            (), (4,), (), (4,), (4,), (), (4, 4, 4, 4), (),
        ]
        product, last = schedule[0], schedule[-1]
        state = product.output
        assert all(step.before_reduce == state for step in schedule)
        assert (len(state.q), state.degree, state.components, state.scale) == (
            24, 2, 2, upstream._Q24_SCALE**2,
        )
        assert last.output.q == state.q[:-1]
        assert (last.output.degree, last.output.components, last.output.scale) == (1, 2, upstream._Q23_SCALE)
        assert last.reduced_scale == state.scale / 4398239711233
        for wrong in (
            replace(state, q=state.q[:-1]),
            replace(state, q=state.q[::-1]),
            replace(state, degree=1),
            replace(state, scale=upstream._Q24_SCALE),
            replace(state, components=3),
        ):
            with pytest.raises(ValueError, match="state or reduction order differs"):
                upstream._check_delayed_value_schedule(program, (replace(product, output=wrong), *schedule[1:]))
        for wrong in (
            (replace(product, reduce_after=True), *schedule[1:]),
            (*schedule[:-1], replace(last, reduce_after=False)),
            (*schedule, last),
            (schedule[1], schedule[0], *schedule[2:]),
            (*schedule[:6], replace(schedule[6], rotations=(16,)), last),
        ):
            with pytest.raises(ValueError, match="state or reduction order differs"):
                upstream._check_delayed_value_schedule(program, wrong)
        with pytest.raises(ValueError, match="value suffix differs"):
            upstream._delayed_value_schedule(upstream._early_value_program(program))
        with pytest.raises(ValueError, match="445/430 towers"):
            upstream._packed_admission(
                program, "Q54 delayed value",
                (upstream.SCORE_TOWERS, upstream.SCORE_TOWERS, upstream.VALUE_TOWERS), upstream.CONTEXT_TOWERS,
                operation_cap=upstream._ATTENTION_OPERATIONS, tower_cap=upstream._ATTENTION_LIVE_TOWERS,
                retained_values=2, retained_inputs=(1, 2),
                value_schedule=upstream._check_delayed_value_schedule(program, schedule),
            )


@pytest.mark.parametrize(("selector", "route"), [
    (6, upstream.TailProfile.CONTINUATION_PRE64),
    (7, upstream.TailProfile.CONTINUATION_PRE64),
    ("delayed-product-rescale", None),
])
def test_q54_delayed_replay_refuses_other_selectors_and_routes(selector, route):
    with pytest.raises(ValueError, match="selector or route differs"):
        upstream._generated_q54_delayed_value_clear(None, None, None, None, selector=selector, route=route)


def test_q54_delayed_value_clear_matches_all_terminal_words(sealed):
    _, _, fixture = sealed
    terminals, quotes = upstream._generated_q54_delayed_value_clear(
        *upstream._generated_composition_operands(), fixture,
        selector="delayed-product-rescale", route=upstream.TailProfile.CONTINUATION_PRE64,
    )
    assert [terminal.size for terminal in terminals] == [8192] * 3
    for heads in quotes:
        assert [quote["output_towers"] for quote in heads] == [21, 21]
        assert [quote["live_towers_after_drop"] for quote in heads] == [411, 388]
        assert [quote["live_towers"] for quote in heads] == [412, 389]
        assert [quote["live_tower_cap"] for quote in heads] == [430, 430]


def test_q54_delayed_value_order_recomputes_distinct_owner_peaks(sealed):
    candidate, _, _ = sealed
    original = tuple(range(3, 139))
    first_only = (*range(3, 34), 46, *range(34, 46), *range(47, 139))
    both = (*range(3, 34), 46, 47, *range(34, 46), *range(48, 139))
    assert both == upstream._DELAYED_VALUE_ORDER
    for _, _, _, program, _ in candidate.phases:
        records = upstream._audit_packed_wire(program, "test")
        nodes = {ssa: unpack_from("<HHH", record) for ssa, record in enumerate(records, 3)}
        assert (nodes[46], nodes[47]) == ((0, 29, 31), (0, 46, 33))
        for order, expected in ((original, (488, 465)), (first_only, (449, 426)), (both, (411, 388))):
            towers = {0: 43, 1: 43, 2: 24}
            last = {}
            pre_drop = {}
            for position, ssa in enumerate(order):
                op, left, rhs = nodes[ssa]
                deps = (left, rhs) if op in (0, 1) else (left,)
                for dep in deps:
                    last[dep] = position
                pre_drop[ssa] = min(towers[dep] for dep in deps)
                drop = (op in (1, 3) and ssa != 126) or ssa == 133
                towers[ssa] = pre_drop[ssa] - drop
            allocated = {0, 1, 2}
            peak = raw_peak = 0
            for position, ssa in enumerate(order):
                # Borrowed K/V are already counted once. Keep them after
                # last SSA use; add the distinct sibling only at the end.
                live = sum(towers[dep] for dep in allocated)
                peak = max(peak, live + towers[ssa])
                raw_peak = max(raw_peak, live + pre_drop[ssa])
                allocated.add(ssa)
                allocated.difference_update(dep for dep in last if last[dep] == position and dep not in (1, 2))
            assert tuple(peak + sibling for sibling in (43, 20)) == expected
            if order == both:
                assert (raw_peak + 43, raw_peak + 20) == (412, 389)


def test_q54_delayed_value_refuses_original_packed_block_ownership(sealed):
    candidate, _, _ = sealed
    # The block retains resident K/V across both head calls. Head zero also
    # retains head one's query; head one retains the first output projection.
    for _, _, _, program, _ in candidate.phases:
        input_towers = (upstream.SCORE_TOWERS, upstream.SCORE_TOWERS, upstream.VALUE_TOWERS)
        schedule = upstream._delayed_value_schedule(program)
        arguments = dict(operation_cap=upstream._ATTENTION_OPERATIONS, retained_values=2,
                         retained_inputs=(1, 2),
                         value_schedule=upstream._check_delayed_value_schedule(program, schedule))
        # Reserve the external towers when testing the same shared admission limit.
        for sibling_towers, combined_peak in ((upstream.SCORE_TOWERS, 488), (upstream.RESIDUAL_TOWERS, 465)):
            remaining = upstream._ATTENTION_LIVE_TOWERS - sibling_towers
            assert combined_peak == 445 + sibling_towers > upstream._ATTENTION_LIVE_TOWERS
            with pytest.raises(ValueError, match=rf"445/{remaining} towers"):
                upstream._packed_admission(
                    program, "Q54 delayed value with block owners", input_towers, upstream.CONTEXT_TOWERS,
                    tower_cap=remaining, **arguments,
                )


def test_q54_delayed_value_execution_refuses_order_dependency_coowner_and_pin_drift(sealed):
    candidate, _, _ = sealed
    program = candidate.phases[0][3]
    records = upstream._audit_packed_wire(program, "test")
    order = upstream._DELAYED_VALUE_ORDER
    remap = {ssa: index for index, ssa in enumerate((0, 1, 2, *order))}
    for ssa, remapped in upstream._ordered_packed_records(records, 3, order):
        record = records[ssa - 3]
        op, left, rhs = unpack_from("<HHH", record)
        assert remapped == pack("<HHH", op, remap[left], remap[rhs] if op in (0, 1) else rhs) + record[6:]
    swapped = (*order[:31], 47, 46, *order[33:])
    with pytest.raises(ValueError, match="dependency is not available"):
        upstream._ordered_packed_records(records, 3, swapped)
    duplicate = (*order[:31], 46, 46, *order[33:])
    with pytest.raises(ValueError, match="invalid packed execution permutation"):
        upstream._ordered_packed_records(records, 3, duplicate)
    with pytest.raises(ValueError, match="execution order differs"):
        upstream._check_delayed_value_order(program, tuple(range(3, 139)))
    with pytest.raises(ValueError, match="program pin differs"):
        upstream._check_delayed_value_order(program[:-1] + bytes([program[-1] ^ 1]), order)

    schedule = upstream._delayed_value_schedule(program)
    arguments = dict(
        operation_cap=144, tower_cap=430, retained_values=2, retained_inputs=(1, 2),
        external_towers=43, execution_order=order, value_schedule={step.ssa: step for step in schedule},
    )
    for drift in ({"retained_inputs": (1,)}, {"retained_inputs": (1, 2, 2)},
                  {"external_towers": 0}, {"retained_values": 1}):
        with pytest.raises(ValueError, match="coowners differ"):
            upstream._packed_admission(program, "test", (43, 43, 24), 21, **(arguments | drift))
    with pytest.raises(ValueError, match="state or reduction order differs"):
        upstream._packed_admission(program, "test", (43, 43, 24), 21, **(arguments | {"value_schedule": {}}))


def test_q54_delayed_native_arithmetic_seam_stays_private_and_pinned():
    native = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
    source = (native / "provider_probe.cpp").read_text()
    assert source.count("evaluate_packed_plan(context_, plan_, std::move(inputs), true, nullptr, nullptr, this)") == 1
    assert "const Q54DelayedValueAttention* delayed_q54 = nullptr" in source
    assert "Q54DelayedValueAttention" not in (native / "q54_parser_test.cpp").read_text()
    delayed = source.split("class Q54DelayedValueAttention {", 1)[1].split("\n};", 1)[0]
    assert delayed.lstrip().startswith("private:\n    friend class GeneratedQ54Evaluator;")
    assert "public:" not in delayed
    assert delayed.count(" = delete;") == 4
    assert (delayed.index("OpenFHEParallelControls.GetNumThreads() == 1")
            < delayed.index("remap_q54_delayed_attention(canonical, q54_reordered_attention_order())")
            < delayed.index("admit_q54_reordered_attention(attention, 0, {1, 2}, q54_block.score_towers()) == 412")
            < delayed.index("admit_q54_reordered_attention(attention, 1, {1, 2}, q54_block.residual_towers()) == 389")
            < delayed.index("plan_ = std::move(attention.plan)")
            < delayed.index("evaluate_packed_plan("))
    for guard in ("inputs.push_back(std::move(query))", "inputs.push_back(resident.key)", "inputs.push_back(resident.value)",
                  "inputs[0].use_count() == 1", "inputs[1].use_count() == 2", "inputs[2].use_count() == 2"):
        assert guard in delayed

    evaluator = source.split("Ciphertext<DCRTPoly> evaluate_packed_plan(", 1)[1].split("\n}", 1)[0]
    assert "delayed_q54 && ssa >= 126 && ssa <= 133" in evaluator
    assert "const bool drop_delayed = raw && ssa == 133;" in evaluator
    assert evaluator.count("ModReduceInternalInPlace(result, 1)") == 1
    assert evaluator.index("check_raw(values[step.rhs])") < evaluator.index("context->EvalAdd(left")
    rotate = evaluator.split("case PackedOp::Rotate: {", 1)[1].split("case PackedOp::AddSlots:", 1)[0]
    split, legacy = rotate.split("keys.before(step_index, 0, step.rhs / count)", 1)
    loop = "for (unsigned i = 1; i < count; ++i) {"
    repeat = split.split(loop, 1)[1]
    assert (repeat.index("split_q54_rotation(result, key, index)")
            < repeat.index("check_attention_owner(next, modeled->raw)")
            < repeat.index("result = std::move(next)"))
    repeat = legacy.split(loop, 1)[1]
    assert (repeat.index("keys.before(step_index, i, step.rhs / count)")
            < repeat.index("context->EvalRotate(result, step.rhs / count)")
            < repeat.index("check_raw(result)"))
    assert (evaluator.index('result.use_count() == 1, "wrong Q54 delayed evaluator result owner"')
            < evaluator.index("ModReduceInternalInPlace(result, 1)")
            < evaluator.index("result->GetScalingFactor() == product_scale / prime")
            < evaluator.index("result->SetScalingFactor(scale)")
            < evaluator.index("--uses[step.left]"))

    state = source.split("void check_packed_ciphertext_state(", 1)[1].split("\n}", 1)[0]
    assert state.index("params &&") < state.index("params->GetParams().size() == towers")
    assert state.index("params->GetParams().size() == towers") < state.index("params->GetParams()[limb]")
    assert state.index("expected && aggregate && element.GetParams()") < state.index("*aggregate == *expected")
    assert state.index("!element.IsEmpty()") < state.index("element.GetLength()")
    assert "element.GetValues().GetModulus() == expected->GetModulus()" in state


def test_q54_attention_key_witness_stays_private_and_spool_bound():
    native = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
    source = (native / "provider_probe.cpp").read_text()
    witness = source.split("class WeakOwnerWitness {", 1)[1].split("\n};", 1)[0]
    # Same address with a different control block, a different address in
    # the same block, and an additional strong owner are distinct failures.
    assert "owner.get() == address_" in witness
    assert "owner.use_count() == expected_owners" in witness
    assert "!owner_.owner_before(owner) && !owner.owner_before(owner_)" in witness
    assert "std::weak_ptr<T> owner_" in witness and ".lock()" not in witness

    keys = source.split("class ContinuationKeys {", 1)[1].split("\n};", 1)[0]
    assert source.count("require_loaded_attention_keys(") == 4
    assert keys.index("private:") < keys.index("void require_loaded_attention_keys(")
    phase = keys.split("void require_attention_phase(", 1)[1].split("\n    }", 1)[0]
    for guard in ("attention_phase_ == phase", "phase * stages", "context == context_"):
        assert guard in phase
    check = keys.split("void require_loaded_attention_keys(", 1)[1].split("\n    }", 1)[0]
    for guard in ("require_attention_phase(context, phase)", "context->FindAutomorphismIndex(4)",
                  "loaded_relin_.matches(relin_key, 1)", "relin_key->GetKeyTag() == tag()",
                  "loaded_attention_rotations_.size() == q54_attention_shifts.size()",
                  "require_spooled_attention_rotation(*registered, loaded_attention_rotations_, context, tag(), index)"):
        assert guard in check
    # Address equality alone admits a foreign control block; matching
    # control blocks alone still admits extra strong owners.
    for guard in ("const auto& automorphism = Context::GetAllEvalAutomorphismKeys()",
                  "const auto& registered = rotations->second", "registered.get() == rotations_.get()",
                  "!registered.owner_before(rotations_)", "!rotations_.owner_before(registered)",
                  "registered.use_count() == 2"):
        assert guard in check
    assert "GetEvalAutomorphismKeyMapPtr(" not in check
    enter = keys.split("void enter(", 1)[1].split("\n    }", 1)[0]
    assert enter.index("attention_phase_.reset()") < enter.index("require(")
    assert enter.index("replace(desired)") < enter.index("attention_phase_ = next_ / stages")
    finish = keys.split("void finish()", 1)[1].split("\n    }", 1)[0]
    assert finish.index("attention_phase_.reset()") < finish.index("require(") < finish.index("spool_.close()")
    replace = keys.split("void replace(", 1)[1].split("\n    }", 1)[0]
    assert "replace_registry(desired);" in replace
    registry = keys.split("void replace_registry(", 1)[1].split("\n    }", 1)[0]
    assert registry.index("spool_.load(id)") < registry.index("loaded_relin_.record(key)")
    assert registry.index("spool_.load(id)") < registry.index("loaded_attention_rotations_[id].record(key)")
    ingress = (native / "eval_key_ingress.cpp").read_text().split("KeySpool::Key KeySpool::load(", 1)[1]
    assert ingress.index("hash.finish() == record.digest") < ingress.index("return key;")


def test_q54_repack_handoff_uses_verified_lexical_lineage():
    provider = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/provider_probe.cpp"
    source = provider.read_text()
    role = source.split("[[maybe_unused]] void generated_q54_evaluator(", 1)[1].split("\n}", 1)[0]
    assert (role.index("epoch.bind_evaluator_session(")
            < role.index("ContinuationKeys keys(request, context, indices, fresh_tail ? two_decode_phases : 0, binding.tag)")
            < role.index("evaluator.evaluate(keys, request, reply.stream(), binding,"))
    evaluator = source.split("class GeneratedQ54Evaluator {", 1)[1].split("\n};", 1)[0]
    assert evaluator.index("private:") < evaluator.index("void evaluate(")
    assert "keys.tag() == confirmed.tag" in evaluator
    assert (evaluator.index("rms_audit.emplace(context_, confirmed.tag)")
            < evaluator.index("const Session session{keys, confirmed, rms_audit ? &*rms_audit : nullptr}")
            < evaluator.index("evaluate_phase(session, request, spool, phase)")
            < evaluator.index("rms_audit->finish()")
            < evaluator.index("spool.finish(request, wire"))
    assert "session.confirmed.session," in evaluator
    assert "std::shared_ptr" not in evaluator
    prefix = evaluator.split("Ciphertext<DCRTPoly> evaluate_prefix(", 1)[1].split("\n    }", 1)[0]
    assert (prefix.index("Q54RequestOperand::Source, &source")
             < prefix.index("const PhaseLineage lineage{session, plan_.attention.at(phase), phase, source}")
             < prefix.index("if (session.rms_audit)")
             < prefix.index("evaluate_modeled_projection(lineage, std::move(input))")
            < prefix.index("evaluate_modeled_attention(lineage, std::move(operands), read_skip)")
            < prefix.index("evaluate_packed_prefix(lineage, std::move(input), read_skip)")
            < prefix.index("bind_q54_reply_inputs(lineage.source, *skip)"))
    packed_prefix = evaluator.split("Ciphertext<DCRTPoly> evaluate_packed_prefix(", 1)[1].split("\n    }", 1)[0]
    assert (packed_prefix.index("evaluate_packed_plan(context_, plan_.normalization[phase]")
            < packed_prefix.index("keys.enter(KeyStage::Qkv)")
            < packed_prefix.index("return HeadPair(*this, lineage, attention, repack_phase, active_keys,")
            < packed_prefix.index("evaluate_packed_block("))
    handoff = evaluator.split("void check_repack_handoff(", 1)[1].split("\n    }", 1)[0]
    for guard in ("!fresh_tail_", "phase == lineage.phase", "&attention == &plan_.attention.at(phase)",
                  "keys == &lineage.session.keys", "keys->tag() == lineage.session.confirmed.tag",
                  "keys->require_loaded_attention_keys(context_, lineage.phase)"):
        assert guard in handoff
    packed = source.split("void evaluate_packed_block(", 1)[1].split("\n}", 1)[0]
    assert (packed.index("qkv.clear()") < packed.index("keys->enter(KeyStage::Attention)")
            < packed.index("after_repack(plan, phase, keys, queries, cache)")
            < packed.index("const auto& key = state.negative_anchor"))
    assert "remap_q54_delayed_attention" not in evaluator


def test_q54_head_pair_source_guards_burn_and_finish_before_kv_retirement():
    provider = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/provider_probe.cpp"
    source = provider.read_text()
    pair = source.split("class HeadPair {", 1)[1].split("\n    };", 1)[0]
    for deleted in ("HeadPair(const HeadPair&)", "HeadPair(HeadPair&&)",
                    "operator=(const HeadPair&)", "operator=(HeadPair&&)"):
        assert f"{deleted} = delete;" in pair
    for guard in ("&query0, &query1, &state.key, &state.value",
                  "owner.use_count() == 1", "owner.get() != owners[j]->get()",
                  "operands_[i].record(owner)", "operands_[2].matches(state.key, 1)",
                  "operands_[3].matches(state.value, 1)",
                  "i == 3 ? q54_block.value_towers() : q54_block.score_towers(), true"):
        assert guard in pair
    run = pair.split("void run_head(", 1)[1].split("\n        }", 1)[0]
    assert (run.index("std::exchange(next_, burned)") < run.index("group == 0 && head < 2 && head == next")
            < run.index("check_lineage()") < run.index("check_resident(state)")
            < run.index("&key == &state.key && operands_[head].matches(query, 1)")
            < run.index("evaluate()") < run.index("next_ = head + 1"))
    modeled = pair.split("void run_modeled_head(", 1)[1].split("\n        }", 1)[0]
    assert (modeled.index("run_head(0, head, query, state.key, state, [&]")
            < modeled.index("!projection && operands_[1].matches(other_query, 1)")
            < modeled.index("!other_query && projection_.matches(projection, 1)")
            < modeled.index("evaluate()") < modeled.index('require(!query, "Q54 evaluated query still live")')
            < modeled.index("projection_.record(projection)"))
    assert "WeakOwnerWitness<CiphertextImpl<DCRTPoly>> projection_;" in pair
    finish = pair.split("void finish(", 1)[1].split("\n        }", 1)[0]
    assert (finish.index("std::exchange(next_, burned)") < finish.index("group == 0 && next == 2")
            < finish.index("check_lineage()") < finish.index("check_resident(state)"))
    packed = source.split("void evaluate_packed_block(", 1)[1].split("\n}", 1)[0]
    assert (packed.index("const auto& key = state.negative_anchor ? centered_key : state.key")
            < packed.index("accumulate_attention_output(context, std::move(activation)")
            < packed.index("witness.run_head(group, head, queries.at(head), key, state, evaluate_head)")
            < packed.index("witness.finish(group, state)")
            < packed.index("sealed_kv->retire_after_heads(")
            < packed.index("add_attention_residual(context, block,"))
    evaluator = source.split("class GeneratedQ54Evaluator {", 1)[1].split("\n};", 1)[0]
    assert (evaluator.index("evaluate_phase(session, request, spool, phase)")
            < evaluator.index("spool.finish(request, wire")
            < evaluator.index('require(kv_.empty() && !raw_kv_, "Q54 final KV custody is live")')
            < evaluator.index("tail_retirement_.require_retired()")
            < evaluator.index("keys.finish()"))


def test_q54_bound_source_assumptions_refuse_region_drift():
    provider = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/provider_probe.cpp"
    source = provider.read_text()
    q54_bound.check_source(source)
    for start, _, _ in q54_bound.SOURCE_PINS:
        split = source.index(start) + len(start)
        changed = source[:split] + " " + source[split:]
        with pytest.raises(ValueError) as refused:
            q54_bound.check_source(changed)
        assert str(refused.value) == f"audited source region changed: {start}"
    changed = source.replace("q54_attention_index = 625;", "q54_attention_index = 626;", 1)
    assert changed != source
    with pytest.raises(ValueError, match="audited source region changed: constexpr uint32_t q54_attention_index"):
        q54_bound.check_source(changed)


def test_q54_epoch_wire_golden(sealed):
    _, plan, client = sealed
    native = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
    parser = (native / "q54_parser_test.cpp").read_text()
    golden = parser.split("constexpr char golden[] =", 1)[1].split(";", 1)[0]
    encoded = ast.literal_eval(f"({golden})").encode("latin-1")
    pins = b"".join(blake2b(payload, digest_size=32).hexdigest().encode() for payload in (plan, client))
    fields = [17, 4096, 60, 42, 2, 74, 128]
    for ordinal, (rows, prefix) in enumerate(upstream.TWO_DECODE_SHAPES):
        append = prefix - rows
        fields.extend((ordinal, rows, prefix, append, *range(append, prefix)))
    fields.extend((54, 45, 44, 43, 24, 21, 20, 10, 2))
    assert encoded == b"\x01" + pins + pack(f"<{len(fields)}H", *fields)
    assert len(encoded) == 197
    session = blake2b(b"pllm-openfhe-generated-q54-epoch-v1:" + encoded + bytes(range(32)) + b"a" * 32,
                      digest_size=32).digest()
    ack = parser.split('const std::string ack = ', 1)[1].split(";", 1)[0]
    assert ast.literal_eval(ack).encode("latin-1") == bytes([120]) + session.hex().encode()
    provider = (native / "provider_probe.cpp").read_text()
    assert 'q54_epoch{121, 120, 1, "pllm-openfhe-generated-q54-epoch-v1:"' in provider

    # Q53 retains the exact existing domain and hex confirmation.
    fixture_pin = re.search(r'rms_fixture_digest\[\] = "([0-9a-f]{64})"', provider)[1]
    plan_pin = re.search(r'\{3, 2656042, "([0-9a-f]{64})"', provider)[1]
    legacy = b"\x03" + (fixture_pin + plan_pin).encode() + bytes(range(32)) + b"a" * 32
    legacy_hex = blake2b(b"pllm-openfhe-composed-gain-epoch-v1:" + legacy, digest_size=32).hexdigest()
    legacy_ack = parser.split('const std::string legacy_ack = ', 1)[1].split(";", 1)[0]
    assert ast.literal_eval(legacy_ack) == chr(122) + legacy_hex


def test_generated_q54_ssa3_public_drop_source(sealed):
    candidate, _, _ = sealed
    for _, _, _, program, _ in candidate.phases:
        records = upstream._audit_packed_wire(program, "generated SSA3 public drop")
        assert unpack_from("<HHH", records[0]) == (1, 0, 1)  # Multiply Q and K.
    parser = (Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/q54_parser_test.cpp").read_text()
    selector = "check_generated_q54_ssa3_public_drop"
    assert f'argc == 3 && selector == "{selector}"' in parser
    assert 'argc == 3 && selector == "check_generated_q54_public_centered_drop"' in parser
    fixture = parser.split("void check_q54_ssa3_public_drop(", 1)[1].split("\n}\n", 1)[0]
    assert "before_towers = 43, before_level = 11, after_towers = 42, after_level = 12" in fixture
    assert "2 * 42 * composed_ring == 11010048" in fixture
    assert "q[before_towers - 1]" in fixture and "GetModReduceFactor(before_towers - 1)" in fixture
    assert 'expect_refusal(context, "wrong Q54 SSA3 divisor"' in fixture
    assert fixture.count("check_no_keys(context)") == 2
    drop = parser.split("void run_q54_public_drop(", 1)[1].split("void check_q54_delayed_public_drop(", 1)[0]
    assert "basis->GetParams()[after.towers - 1]" in drop  # q[41] quotient wrap.
    assert drop.index("q54_drop_addresses(fixture)") < drop.index("ModReduceInternalInPlace")
    assert "q54_round_drop(input(component, (i + 1) / spacing - 1), divisor)" in drop
    assert "++checked_words" in drop
    assert "cout" not in fixture + drop and "cerr" not in fixture + drop


def test_generated_q54_ssa15_rotation_plan(sealed):
    from examples.benchmarks.openfhe_q54_execution_error_parameters import public_profile

    candidate, _, _ = sealed
    assert upstream.ROTATION_CHAINS[1024] == (512, 512)
    assert pow(5, 512, 2 * 131072) == 63489
    assert pow(5, 1024, 2 * 131072) != 63489
    for _, _, _, program, _ in candidate.phases:
        records = upstream._audit_packed_wire(program, "generated SSA15 rotation")
        assert [unpack_from("<HHH", r) for r in records[11:14]] == [(0, 12, 13), (5, 14, 1024), (0, 14, 15)]
        towers = [upstream.SCORE_TOWERS, upstream.SCORE_TOWERS, upstream.VALUE_TOWERS]
        uses = [0] * (len(records) + 3)
        for record in records:
            op, left, rhs = unpack_from("<HHH", record)
            basis = towers[left]
            uses[left] += 1
            if op in (0, 1):
                uses[rhs] += 1
                basis = min(basis, towers[rhs])
            towers.append(basis - (op in (1, 3)))
        assert towers[14:17] == [42, 42, 42]
        assert uses[14:16] == [2, 1]
    profile = public_profile()
    assert float(profile.scale(42)).hex() == "0x1.0000c91ed8b0dp+42"
    assert float(profile.scale(43)).hex() == "0x1.0000c00f6c4f6p+42"
    assert float(profile.big(43)) / profile.q[42][0] == float(profile.scale(42))


def test_generated_q54_ssa15_rotation_is_parser_only():
    root = Path(__file__).resolve().parents[1]
    native = root / "benchmarks/native/openfhe_refresh"
    parser = (native / "q54_parser_test.cpp").read_text()
    provider = (native / "provider_probe.cpp").read_text()
    for selector in ("check_generated_q54_ssa15_rotation", "check_generated_q54_modeled_rotations"):
        assert f'argc == 3 && selector == "{selector}"' in parser
        assert f"{selector} PROVIDER_PLAN" in parser
        assert selector not in provider
        assert selector not in Path(upstream.__file__).read_text()

    split = provider.split("Ciphertext<DCRTPoly> split_q54_rotation(", 1)[1].split("\n}", 1)[0]
    ordered = ("Q54HybridSwitch split(source, key, 1)", "split.extend(source, 1, key, observer)",
               "split.add_c0", "PrecomputeAutoMap", "AutomorphismTransform", "split.down(transformed)",
               "ba[c] = std::move(down)", "CloneEmpty", "SetElements(std::move(ba))")
    for token in ordered:
        _, split = split.split(token, 1)
    pair = parser.split("void run_q54_rotation_pair(", 1)[1].split("void check_q54_ssa15_rotation(", 1)[0]
    for token in ("auto next = run(i, i ? candidate : original)",
                  "context->EvalAutomorphism(i ? reference : original, index, keys)",
                  "check_q54_ssa15_words(params, towers, stock, next)", "Q54 SSA15 original words changed",
                  "candidate = std::move(next)", "candidate_predecessor.expired() && stock_predecessor.expired()"):
        _, pair = pair.split(token, 1)
    fixture = parser.split("void check_q54_ssa15_rotation(", 1)[1].split("struct Q54RotationFixtureCase", 1)[0]
    assert "provider.eof() && !provider.bad()" in fixture
    assert fixture.count("check_no_keys(context)") == 2
    assert fixture.index("Release the parsed plan") < fixture.index("q54_ssa15_public_keys(context")
    assert "keys, tag, 512, 2, 42, 1, a42, true)" in fixture
    assert "keys, tag, 512, 2, 43, 2, a43 * a43, true)" in fixture


@pytest.mark.parametrize(
    "q, split, stock",
    [
        (42, (287_853_276, 375_933_660), (417_876_700, 505_957_084)),
        (43, (293_096_156, 383_273_692), (425_216_732, 515_394_268)),
    ],
)
def test_generated_q54_ssa15_allocation_floor_bytes(q, split, stock):
    from examples.benchmarks import openfhe_q54_measurement as measure

    reservation = sum(measure.RESERVATIONS.values()) + sum(measure.EVALUATOR_MINIMUM.values())
    assert reservation == 3_164_892
    stock_terms = measure._first_down_footprint(dict(measure._switch_footprint(q, rotate=True)))
    stock_first = sum(stock_terms.values()) + reservation
    split_first = stock_first - stock_terms["digits"]
    carry = 2 * q * measure.LIMB_BYTES
    assert (split_first, split_first + carry) == split
    assert (stock_first, stock_first + carry) == stock
    assert split[1] <= measure.SCRATCH_CAP < stock[1]


@pytest.mark.parametrize(
    "q, clang_phases, fallback_phases, totals",
    [
        (42, (248, 124, 0, 0, 62, 146, 62, 146, 0), (290, 124, 0, 0, 62, 166, 62, 166, 0), (788, 870)),
        (43, (252, 126, 0, 0, 63, 149, 63, 149, 0), (295, 126, 0, 0, 63, 169, 63, 169, 0), (802, 885)),
        (24, (88, 88, 0, 0, 44, 92, 44, 92, 0), (112, 88, 0, 0, 44, 112, 44, 112, 0), (448, 512)),
    ],
)
def test_generated_q54_ssa15_allocation_births_by_phase(q, clang_phases, fallback_phases, totals):
    p = upstream.P
    # Pinned HYBRID partitions: first 27 Q limbs, then the remaining Q limbs.
    # Each copies its input, builds a complement, and copies both into the
    # output digit. std::move on the const complement accessor still copies.
    digit_births = 0
    complement_copies = 0
    for partition in (min(q, 27), max(q - 27, 0)):
        if not partition:
            continue
        complement = q + p - partition
        digit_births += partition + complement + partition + complement
        complement_copies += complement
    qp = q + p
    for extra, expected, total in zip((0, 1), (clang_phases, fallback_phases), totals):
        down = p + extra * p + q + 2 * q
        phases = (digit_births + extra * q, 2 * qp, 0, 0, qp, down, qp, down, 0)
        assert phases == expected and sum(phases) == total
        # An inflated later phase cannot conceal missed complement copies.
        missing_complement = (phases[0] - complement_copies, *phases[1:5],
                              phases[5] + complement_copies, *phases[6:])
        assert sum(missing_complement) == total and missing_complement != expected


def test_generated_q54_ssa15_allocation_scope_and_coverage_contract():
    native = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
    parser = (native / "q54_parser_test.cpp").read_text()
    observer = (native / "q54_parser_allocations.cpp").read_text()
    header = (native / "q54_parser_allocations.h").read_text()
    for selector in ("check_generated_q54_ssa15_allocations", "check_generated_q54_modeled_rotation_allocations"):
        assert f'argc == 3 && selector == "{selector}"' in parser
        assert f"{selector} PROVIDER_PLAN" in parser
        assert selector not in (native / "provider_probe.cpp").read_text()
        assert selector not in Path(upstream.__file__).read_text()
    assert '#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS\n#include "q54_parser_allocations.h"' in parser
    assert "sizeof(registry) <= arena_bytes" in observer
    assert "observer_bytes = 2 * mib + 16 * 1024" in header
    assert "evaluator_bytes = 139 * (4 + 16)" in header
    assert "Q54_REPLACE_NEW_DELETE()" in observer and "Q54_REPLACE_NEW_DELETE([])" in observer
    for token in ("malloc_size(base)", "::posix_memalign", "std::free", "std::align_val_t",
                  "std::nothrow_t", "std::__type_descriptor_t", "pthread_is_threaded_np()",
                  "unrecognized free during trial", "operator overload coverage differs"):
        assert token in observer
    births = parser.split("constexpr auto q54_split_phase_births(", 1)[1].split("void run_q54_rotation_pair(", 1)[0]
    assert "digits = 2 * ((q + 26) / 27) * qp + switch_limb_per_input * q" in births
    assert "split[i].phase_limb_births == phase_births" in births
    for token in ("alloc::begin(arm)", "q54_endpoint_ids(original, false)", "q54_endpoint_ids(next, true, start)",
                  "check_q54_live_limbs(carry_ids[0], carry_ids[1], next_ids[0], next_ids[1])",
                  "carry = std::move(next)", "predecessor.expired()", "check_q54_live_limbs(carry_ids[0], carry_ids[1])",
                  "alloc::seal(arm)", "digits.reset()", "carry.reset()", "alloc::require_retired(arm)"):
        _, births = births.split(token, 1)
    plan = parser.split("void check_q54_ssa15_rotation(", 1)[1].split("void check_q54_odd_root_bound(", 1)[0]
    assert plan.index("provider.eof() && !provider.bad()") < plan.index("Release the parsed plan") < plan.index("alloc::enable()")


@pytest.fixture(scope="module")
def q54_reference():
    staged, binding, _ = upstream._generated_composition_operands()
    return upstream._generated_q54_reference(staged, binding)


@pytest.mark.parametrize("fault", ["none", "phase", "rms", "mlp", "padding", "short", "nan", "endian", "extreme"])
def test_generated_q54_benchmark_numeric_verdict(q54_reference, fault):
    actual = np.asarray(q54_reference, dtype="<f8").copy().reshape(3, 2, upstream.WIDTH, upstream.STRIDE)
    if fault == "phase":
        actual[[1, 2]] = actual[[2, 1]]
    elif fault == "rms":
        actual[0, 0] *= 1 + 2 * tail_control.RELATIVE_TARGET
    elif fault == "mlp":
        actual[1, 1, 0, 0] += 2 * tail_control.CONTEXT_CKKS_ATOL
    elif fault == "padding":
        actual[2, 0, 0, 1] = 2 * tail_control.RELATIVE_TARGET
    elif fault == "nan":
        actual[2, 1, -1, -1] = np.nan
    elif fault == "extreme":
        actual[0, 0, 0, 0] = np.finfo(float).max
    elif fault == "none":
        actual[2, 0, 0, 1] = tail_control.RELATIVE_TARGET / 2
    slots = actual.ravel()
    if fault == "endian":
        slots = slots.astype(">f8")
    if fault == "short":
        slots = slots[:-1]
    if fault in {"short", "nan", "endian"}:
        with pytest.raises(ValueError, match="invalid generated Q54 result"):
            upstream._generated_q54_report(slots, q54_reference)
        return
    report = upstream._generated_q54_report(slots, q54_reference)
    assert report["checked_terminal_slots"] == 24_576
    assert [(p["prefix"], p["rows"]) for p in report["phases"]] == [(4, 4), (5, 1), (6, 1)]
    assert report["numeric_pass"] == (fault == "none")
    if fault in {"rms", "mlp", "padding"}:
        phase = ("rms", "mlp", "padding").index(fault)
        assert not report["phases"][phase][f"{fault}_pass"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("fault, rotation_parity", [
    *((fault, False) for fault in (
        "none", "numeric", "platform", "isolation", "fixture", "plan", "replay", "role", "terminal", "disk", "rss",
        "quote", "monitor", "cutoff", "disk_before", "disk_handoff", "disk_after", "fixture_after",
    )),
    *((fault, True) for fault in ("none", "role", "terminal", "cleanup")),
])
def test_generated_q54_cli_stages_report_or_publishes_nothing(
        monkeypatch, tmp_path, capsys, sealed, q54_reference, fault, rotation_parity):
    from pllm.runtime import benchmark_resources

    candidate, _, fixture = sealed
    quote = upstream._sealed_continuation_quote(candidate)
    fixture_path = tmp_path / "client.fixture"
    fixture_path.write_bytes(fixture if fault != "fixture" else fixture[:-1] + bytes([fixture[-1] ^ 1]))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    selector = "--generated-q54-rotation-parity-probe" if rotation_parity else "--generated-q54-probe"
    argv = ["q54", selector, str(tmp_path / "probe"), "--provider-plan", "provider.plan",
            "--client-fixture", str(fixture_path), "--scratch", str(scratch)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(upstream, "sys", SimpleNamespace(
        platform="linux" if fault == "platform" else "darwin",
        stdout=sys.stdout,
    ))
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    events = []
    scopes = []
    now = 100
    command_deadline = now + 2700
    cutoff = command_deadline - 30
    fixture_read = upstream._read_generated_q54_fixture
    price = upstream._sealed_continuation_quote
    oracle = upstream._generated_q54_reference

    def prepare_fixture(path):
        assert scopes == [scope] and "start" in events
        events.append("fixture")
        return fixture_read(path)

    def prepare_quote(candidate):
        assert scopes == [scope] and events[-1] == "fixture"
        events.append("quote")
        if fault == "none":
            return price(candidate)
        return dict(
            quote, conservative_disk_bytes=quote["minimum_scratch_disk_bytes"]
            if fault == "disk" else quote["conservative_disk_bytes"],
            memory=dict(quote["memory"], launch_available_bytes=quote["memory"]["launch_available_bytes"] + 1)
            if fault == "quote" else quote["memory"],
            common_bytes=dict(quote["common_bytes"], client_slot_workspace=1_015_808)
            if fault == "rss" else quote["common_bytes"],
        )

    def prepare_oracle(*args):
        nonlocal now
        assert scopes == [scope] and events[-1] == "quote"
        events.append("oracle")
        if fault == "cutoff":
            # A non-cooperative CPU call returns a valid oracle after cutoff.
            # The remaining 29 seconds are still inside the command deadline.
            now = cutoff + 1
        return oracle(*args) if fault == "none" else q54_reference

    def disk(fd):
        assert os.fstat(fd).st_ino == scratch.stat().st_ino
        boundary = "after" if "roles" in events else "handoff" if "oracle" in events else "before"
        events.append(f"disk_{boundary}")
        return SimpleNamespace(f_frsize=4096, f_bavail=0 if fault == f"disk_{boundary}" else 3 << 18)

    if fault != "none":
        monkeypatch.setattr(upstream, "_checked_generated_candidate", lambda *args: object())
    monkeypatch.setattr(upstream, "_read_generated_q54_fixture", prepare_fixture)
    monkeypatch.setattr(upstream, "_sealed_continuation_quote", prepare_quote)
    monkeypatch.setattr(upstream, "_generated_q54_reference", prepare_oracle)
    monkeypatch.setattr(upstream, "monotonic", lambda: now)
    monkeypatch.setattr(roles.os, "fstatvfs", disk)

    def measure(probe, data, plan, scratch_fd, pin, floor, resources, deadline, **mode):
        assert mode == ({"rotation_parity": True} if rotation_parity else {})
        assert resources is scope and events[-1] == "disk_handoff"
        assert os.fstat(scratch_fd).st_ino == scratch.stat().st_ino
        events.append("roles")
        assert probe == tmp_path / "probe" and data == fixture
        assert (plan, pin, floor, deadline) == (
            Path("provider.plan"), upstream._PROVIDER_PIN, quote["minimum_scratch_disk_bytes"], cutoff,
        )
        if fault in {"plan", "replay", "role"}:
            raise ValueError(f"{fault} refused")
        if fault == "fixture_after":
            fixture_path.write_bytes(fixture[:-1] + bytes([fixture[-1] ^ 1]))
        if fault == "cleanup":
            (scratch / "residue").touch()
        actual = np.asarray(q54_reference, dtype="<f8")
        if fault == "numeric":
            actual[2, 1, 0] += 2 * tail_control.CONTEXT_CKKS_ATOL
        return bytearray(actual.tobytes() + b"\0")

    def new_scope(policy):
        assert not scopes and not events
        assert policy.launch_available_bytes == (9_370_016_708 if rotation_parity else 9_219_061_234)
        assert policy.ongoing_available_bytes == 1 << 30
        assert policy.aggregate_rss_bytes == 8 << 30 and policy.allowed_swap_growth_bytes == 0
        scopes.append(scope)
        return scope

    def start():
        assert scope.command_deadline == command_deadline
        if fault == "isolation":
            raise ValueError("isolation refused")
        events.append("start")

    def remaining(deadline):
        assert deadline in (cutoff, command_deadline)
        if now >= deadline:
            raise ValueError("work cutoff refused")
        return deadline - now

    def check(*, deadline):
        assert deadline == cutoff
        if fault == "monitor" and "oracle" in events:
            raise ValueError("monitor refused")

    def action(record, stage):
        assert record == "result" and events[-2:] == ["disk_after", "retire"]
        report = stage()
        events.append("staged")
        assert capsys.readouterr().out == ""
        return report

    def finish():
        assert events[-1] == "staged"
        if fault == "terminal":
            raise ValueError("terminal veto")

    entry = SimpleNamespace(
        run=lambda record: events.append(record), records={"retire": "retire", "result": "result"},
        fail=lambda exc: events.append("fail"), isolated_launch_attempted=False,
    )
    scope = SimpleNamespace(
        _scopefull=entry, start=start, remaining=remaining, check=check,
        child_work_deadline=lambda deadline: deadline - 30, begin_terminal=lambda: None,
        freeze_diagnostics=lambda: {}, _action=action, publication_eligible=lambda: None,
        finish=finish, _success_handoff=lambda: events.append("handoff"),
    )
    monkeypatch.setattr(roles, "_measure_generated_q54_roles", measure)
    monkeypatch.setattr(benchmark_resources, "ExecutionResourceScope", new_scope)
    if fault in {"none", "numeric"}:
        upstream.main()
        report = json.loads(capsys.readouterr().out)
        assert report["numeric_pass"] == (fault == "none")
        assert report["checked_terminal_slots"] == 24_576
        estimate = report["admission_estimate"]
        assert estimate["memory"]["estimated_peak_bytes"] == (8_229_166_020 if rotation_parity else 7_893_621_700)
        if rotation_parity:
            assert report["same_operand_rotation_parity"] is True
            assert estimate["allowance_bytes"]["rotation_parity_workspace"] == 256 << 20
        else:
            assert "same_operand_rotation_parity" not in report
        assert report["resource_quote"] == estimate["memory"]
        assert estimate["conservative_disk_bytes"] == 3_159_235_626
        assert events == ["start", "disk_before", "fixture", "quote", "oracle", "disk_handoff",
                          "roles", "fixture", "disk_after", "retire", "staged", "handoff"]
    else:
        diagnostic = {
            "platform": "requires Darwin", "fixture": "fixture pin", "fixture_after": "fixture pin",
            "disk": "disk floor", "rss": "buffers exceed", "terminal": "terminal veto",
            "cutoff": "work cutoff refused", "quote": "quote differs",
            "disk_before": "disk space", "disk_handoff": "disk space", "disk_after": "disk space",
            "cleanup": "rotation parity scratch is not empty",
        }.get(fault, f"{fault} refused")
        with pytest.raises(ValueError, match=diagnostic):
            upstream.main()
        assert capsys.readouterr().out == ""
        assert ("staged" in events) == (fault == "terminal")
        assert ("roles" in events) == (fault in {"plan", "replay", "role", "terminal", "disk_after", "fixture_after", "cleanup"})
        assert "handoff" not in events
        assert len(scopes) == (fault != "platform")
        if fault in {"monitor", "cutoff"}:
            assert events[-2:] == ["oracle", "fail"]


@pytest.mark.parametrize("fault", ["pressure", "swap"])
def test_q54_real_scope_observes_oracle_preparation_and_refuses_roles(sealed, q54_reference, monkeypatch, tmp_path, fault):
    from pllm.runtime import benchmark_resources, host_swap
    from test_ckks_backend import _refresh_observation

    candidate, _, fixture = sealed
    quote = upstream._sealed_continuation_quote(candidate)
    prep_active = Event()
    observed = Event()
    scopes = []
    scope_type = benchmark_resources.ExecutionResourceScope

    def snapshot():
        if prep_active.is_set() and not observed.is_set() and current_thread() is scopes[0].thread:
            return _refresh_observation(26, pressure="warning" if fault == "pressure" else "normal",
                                        swap_used=1001 if fault == "swap" else 1000)
        return _refresh_observation(26)

    def create_scope(policy):
        assert not scopes
        scope = scope_type(policy)
        scopes.append(scope)
        observe = scope.observe

        def observe_and_signal(**kwargs):
            try:
                return observe(**kwargs)
            except benchmark_resources.ResourcePolicyViolation:
                if prep_active.is_set() and current_thread() is scope.thread:
                    observed.set()
                raise

        scope.observe = observe_and_signal
        return scope

    def oracle(*args):
        assert len(scopes) == 1
        prep_active.set()
        # Let the real sampler register its refusal before returning valid slots.
        assert observed.wait(timeout=3)
        return q54_reference

    def unexpected_roles(*args, **kwargs):
        pytest.fail("refused preparation reached the role supervisor")

    monkeypatch.setattr(upstream, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(host_swap, "host_snapshot", snapshot)
    monkeypatch.setattr(benchmark_resources, "ExecutionResourceScope", create_scope)
    monkeypatch.setattr(roles.os, "fstatvfs", lambda fd: SimpleNamespace(f_frsize=4096, f_bavail=3 << 18))
    monkeypatch.setattr(upstream, "_read_generated_q54_fixture", lambda path: fixture)
    monkeypatch.setattr(upstream, "_checked_generated_candidate", lambda *args: candidate)
    monkeypatch.setattr(upstream, "_sealed_continuation_quote", lambda candidate: dict(quote))
    monkeypatch.setattr(upstream, "_generated_q54_reference", oracle)
    monkeypatch.setattr(upstream, "_run_generated_q54_roles", unexpected_roles)

    with pytest.raises(benchmark_resources.ResourcePolicyViolation, match=fault):
        upstream.run_generated_q54_benchmark("probe", "plan", "fixture", tmp_path, timeout=2700)
    scope, = scopes
    assert scope.peak_rss > 0 and scope.monitor_joined
    assert scope._scopefull.launches is None


def test_sealed_generated_wire_and_independent_client_pairing(sealed):
    candidate, plan, client = sealed
    assert (len(plan), sha256(plan).hexdigest()) == (
        107_584_483, "836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd",
    )
    assert (len(client), sha256(client).hexdigest()) == (
        196_608, "98b0a0c200a8301320b6ac490215ce45548935d1f546d494f997a92df9038745",
    )
    provider_cpp = (Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh/provider_probe.cpp").read_text()
    native_plan_pin = provider_cpp.split("q54_generated_plan_digest{", 1)[1].split("};", 1)[0]
    assert bytes(int(word, 16) for word in native_plan_pin.split(",") if word.strip()) == blake2b(
        plan, digest_size=32,
    ).digest()
    assert f'q54_generated_fixture_digest[] = "{blake2b(client, digest_size=32).hexdigest()}";' in provider_cpp

    manifest = b"pllm/ckks-fixed-continuation-pre64-sealed/v1\0"
    assert plan[:len(manifest)] == manifest
    offset = len(manifest) + 40
    assert unpack_from("<4H", plan, len(manifest)) == (54, 20, 42, 0)
    assert plan[len(manifest) + 8:offset].hex() == "98777c568b7c4591dd096cb446e9146ece01736c301dabca8329977e03da3e41"
    rebuild = [upstream.TailProfile.CONTINUATION_PRE64.value]
    start = len(manifest)
    for phase, (rows, prefix, dense_bytes) in enumerate(((4, 4, 67_174_400), (1, 5, 16_842_752), (1, 6, 16_842_752))):
        append = prefix - rows
        assert unpack_from(f"<{10 + rows}H", plan, offset) == (
            phase, rows, prefix, append, *range(append, prefix), 45, 44, 43, 24, 21, 20,
        )
        graph = _wire_graph(plan, offset + (10 + rows) * 2, (54,))
        offset, nodes, towers, _ = graph
        assert (len(nodes) - 1, towers[-1], _wire_peak(graph, 1)[0]) == (72, 45, 634)
        graph = _wire_graph(plan, offset + dense_bytes, (43, 43, 24))
        offset, nodes, towers, _ = graph
        assert (len(nodes) - 3, towers[-1], _wire_peak(graph, 3, reserved=2)) == (136, 21, (402, 13))
        source_offset = phase * 65_536
        source = np.frombuffer(client, dtype="<f8", count=4096, offset=source_offset).reshape(1024, 4)
        skip_bytes = memoryview(client)[source_offset + 32_768:source_offset + 65_536]
        skip = np.frombuffer(skip_bytes, dtype="<f8").reshape(128, 32)
        np.testing.assert_array_equal(source[:896, :rows].T, candidate.embeddings[append:prefix])
        np.testing.assert_array_equal(skip[:, :rows], source[:128, :rows])
        assert not source[:, rows:].any() and not source[896:].any() and not skip[:, rows:].any()
        rebuild.extend((memoryview(plan)[start:offset], skip_bytes))
        start = offset
    offset += 128**2 * 8
    for _ in range(3):
        graph = _wire_graph(plan, offset, (20,))
        offset, nodes, towers, _ = graph
        assert (len(nodes) - 1, towers[-1], _wire_peak(graph, 1, reserved=1)) == (123, 10, (193, 13))
    graph = _wire_graph(plan, offset, (9,))
    offset, nodes, towers, _ = graph
    assert (len(nodes) - 1, towers[-1], _wire_peak(graph, 1, reserved=2)) == (26, 4, (57, 12))
    assert offset + 3 * 128**2 * 8 == len(plan)
    rebuild.append(memoryview(plan)[start:])
    digest = sha256()
    for part in rebuild:
        digest.update(part)
    assert digest.hexdigest() == "b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0"


@pytest.mark.parametrize("field", ["manifest", "binding", "phase", "append", "position", "order",
                                   "coefficient", "graph", "length", "eof"])
def test_sealed_generated_provider_exact_pin_refuses_mutations(sealed, field):
    _, plan, _ = sealed
    header = len(b"pllm/ckks-fixed-continuation-pre64-sealed/v1\0")
    phase = header + 40
    graph = phase + 28
    if field == "length":
        changed = plan[:-1]
    elif field == "eof":
        changed = plan + b"\0"
    else:
        changed = bytearray(plan)
        if field == "order":
            second = _wire_graph(plan, _wire_graph(plan, graph, (54,))[0] + 67_174_400, (43, 43, 24))[0]
            changed[phase:phase + 2], changed[second:second + 2] = changed[second:second + 2], changed[phase:phase + 2]
        elif field == "coefficient":
            cursor = graph + 2
            while unpack_from("<H", plan, cursor)[0] not in (2, 3, 6):
                cursor += 6
            changed[cursor + 6:cursor + 14] = pack("<d", 2.01)
        else:
            changed[{"manifest": 0, "binding": header + 8, "phase": phase, "append": phase + 6,
                     "position": phase + 8, "graph": graph + 4}[field]] ^= 1
    with pytest.raises(ValueError, match="provider plan pin differs"):
        upstream._require_generated_payload(changed, upstream._PROVIDER_PIN, "provider plan")


def test_sealed_generated_client_and_clear_predecessor_pins(sealed, monkeypatch):
    candidate, plan, client = sealed
    for changed in (plan, client[32768:] + client[:32768], client[:-1], client + b"\0"):
        with pytest.raises(ValueError, match="client fixture pin differs"):
            upstream._require_generated_payload(changed, upstream._CLIENT_PIN, "client fixture")
    staged, binding, skip = upstream._generated_composition_operands()
    with pytest.raises(ValueError, match="operand digest differs"):
        upstream._checked_generated_candidate(staged, replace(binding, sha256="0" * 64), skip)
    monkeypatch.setattr(upstream, "_candidate", lambda *a, **kw: replace(candidate, wire=plan))
    with pytest.raises(ValueError, match="clear plan pin differs"):
        upstream._checked_generated_candidate(staged, binding, skip)


def test_sealed_generated_quote_cadence_and_refusals(sealed, monkeypatch):
    candidate, _, _ = sealed
    quote = upstream._sealed_continuation_quote(candidate)
    assert quote["stage_towers"] == {
        "input_rms": 634, "qkv_dense": 539, "kv_restore_append": 264, "repack": 462,
        "attention_with_coowners": 488, "output_dense": 341, "residual_add_seal": 60,
        "tail_rms": 193, "tail_mlp": 119,
    }
    assert quote["kv_spool_prefixes"] == [(4, 5), (5, 6)]
    mib = 1 << 20
    assert quote["stage_towers"]["tail_mlp"] - (8 * 10 + 4 * 9) == 3
    assert quote["tail_towers"] == {"dense": 119, "silu": 76, "skip_add": 56, "internal_pair": 12}
    assert quote["stage_coefficient_bytes"]["tail_rms"] == (2 * 193 + 20) * mib
    assert quote["tail_coefficient_bytes"] == {
        "dense": (2 * 119 + 10) * mib, "silu": (2 * 76 + 9) * mib,
        "skip_add": 2 * 56 * mib, "internal_pair": 2 * 12 * mib,
    }
    assert quote["stage_coefficient_bytes"]["tail_mlp"] - 2 * 116 * mib == (6 + 10) * mib
    assert quote["stage_coefficient_bytes"]["qkv_dense"] == (2 * 539 + 45) * mib
    assert quote["stage_coefficient_bytes"]["repack"] == (2 * 462 + 44) * mib + 36 * 32768
    assert quote["stage_coefficient_bytes"]["output_dense"] == (2 * 341 + 21) * mib
    assert max(quote["stage_coefficient_bytes"].values()) == 2 * 634 * mib
    assert quote["key_spool"]["stage_key_counts"] == [[7, 2, 4, 6, 6]] * 3
    assert quote["key_spool"]["read_bytes"] == 36 * (296 << 20)
    assert quote["ciphertext_spool_bytes"] == (246 << 20) + 72
    assert quote["ciphertext_spools"] == {
        "kv": 134 * mib + 16, "residual": 40 * mib + 8, "replies": 72 * mib + 48,
    }
    assert quote["ciphertext_spool_live_peak"] == 198 * mib + 40
    assert quote["reply_buffers"] == {"append_codec": 4096, "replay_codec": 4096, "spool_stdio": 0}
    assert quote["allowance_bytes"]["ciphertext_spool_cache"] == sum(quote["ciphertext_spools"].values())
    assert quote["disk_bytes"] == 3_158_940_715
    assert quote["conservative_disk_bytes"] == 3_159_039_018 < quote["minimum_scratch_disk_bytes"] == 3 << 30
    assert quote["client_encrypt_bytes"] == {"source": 432 * mib, "skip": 214 * mib}
    assert quote["evaluation_owners"] == {
        "installed_keys": 7 * 296 * mib,
        "key_import_or_hybrid_scratch": 296 * mib,
        "evaluator_arithmetic_scratch": 416 * mib,
        "evaluator_live_coefficients": 2 * 634 * mib,
        "client_ingress_encryption": 8 * 54 * mib,
        "client_streamed_ciphertext": 2 * 54 * mib,
    }
    assert quote["concurrent_stage_bytes"]["evaluation"] == 4_815_060_992
    assert quote["concurrent_stage_bytes"]["key_ingress"] == (2 * 296 + 512) * mib
    assert quote["concurrent_stage_bytes"]["client_reply_decode"] == 75_497_520 + 242 * mib + 4 * 196_608
    assert quote["plan_copy_bytes"] == dict.fromkeys(
        ("parent_payload", "native_read_buffer", "native_stream", "decoded_tables"), 107_682_786,
    )
    assert quote["allowance_bytes"]["plan_copies"] == 430_731_144
    assert quote["allowance_bytes"]["decoded_plan_metadata"] == mib
    subtotal = sum(quote["common_bytes"].values()) + 4_815_060_992 + sum(quote["allowance_bytes"].values())
    assert subtotal == 6_314_897_360
    assert quote["memory"]["estimated_peak_bytes"] == subtotal + (subtotal + 3) // 4 == 7_893_621_700
    assert (8 << 30) - quote["memory"]["estimated_peak_bytes"] == 696_312_892
    assert quote["memory"]["launch_available_bytes"] == 9_219_061_234
    assert quote["memory"]["host_reserve_bytes"] == 1 << 30
    with pytest.raises(ValueError, match="ciphertext cadence has unpriced overlap"):
        upstream._sealed_continuation_quote(replace(
            candidate, tail_ownership=dict(candidate.tail_ownership, dense_stage_towers=120),
        ))
    with pytest.raises(ValueError, match="ciphertext cadence has unpriced overlap"):
        upstream._sealed_continuation_quote(replace(
            candidate, tail_ownership=dict(candidate.tail_ownership, skip_stage_towers=57),
        ))
    with monkeypatch.context() as patch:
        patch.setattr(upstream, "TRAINED_LIVE_SCRATCH_FLOOR", quote["conservative_disk_bytes"] - 1)
        with pytest.raises(ValueError, match="scratch estimate exceeds"):
            upstream._sealed_continuation_quote(candidate)
    monkeypatch.setattr("examples.benchmarks.openfhe_refresh_roles.REFRESH_RSS_CAP", 7_893_621_699)
    with pytest.raises(ValueError, match="sampled RSS cap"):
        upstream._sealed_continuation_quote(candidate)


def _pre64_source_records(gamma):
    coeff, _ = tail_control.chebyshev_seed(tail_control.REPEATED_CONTROL)
    plan, _, _ = tail_control.replacement_plan(
        lambda a, t, _: tail_control.blocked_chebyshev(a, t, coeff),
        tail_control.REPEATED_CONTROL, 0, 20, gamma, 4,
    )
    return list(plan.records)


@pytest.mark.parametrize("sign", [-1, 1])
def test_pre64_lowering_accepts_signed_inclusive_edges(control, sign):
    records = _pre64_source_records(control[0][4])
    multiply, scalar = 24, 35  # Pre-gain indexes for records 31 and 42.
    assert records[multiply][:2] == pack("<H", 3) and records[scalar][:2] == pack("<H", 2)
    records[multiply] = records[multiply][:6] + pack("<d", sign * 4) * 4096
    records[scalar] = records[scalar][:6] + pack("<d", sign * 6)
    wire, *_ = tail_packed._build(records, tail_packed.SQUARE_RECORD, 64, continuation=True)
    lowered = upstream._audit_packed_wire(wire, "Q54 tail RMS")
    assert np.all(np.frombuffer(lowered[30], dtype="<f8", offset=6) == sign * 2)
    assert lowered[31] == pack("<HHH", 0, 31, 31)
    assert [unpack_from("<d", rec, 6)[0] for rec in lowered[42:45]] == [sign * 2] * 3

    records[multiply] = records[multiply][:-8] + pack("<d", np.nextafter(0., 1.))
    with pytest.raises(ValueError, match="cannot be halved exactly"):
        tail_packed._build(records, tail_packed.SQUARE_RECORD, 64, continuation=True)


def test_continuation_serializer_refuses_unsupported_tail_table(control):
    staged, binding, skip, _ = control
    gate, up, down = staged[5]
    up = up.copy()
    up[0, 0] = np.nextafter(np.float32(2), np.float32(np.inf))
    staged = (*staged[:5], (gate, up, down), *staged[6:])
    binding = replace(binding, sha256=upstream.descriptor_operand_digest(staged))
    with pytest.raises(ValueError, match="Q54 tail dense coefficient outside profile"):
        upstream.serialize_candidate(staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64)


@pytest.mark.parametrize(("opcode", "value"), [
    (2, 3.0), (2, -4.0), (2, np.nextafter(6., np.inf)), (2, np.nan),
    (3, np.nextafter(4., np.inf)), (3, -np.inf), (6, np.nextafter(2., np.inf)), (6, np.nan),
])
def test_pre64_lowering_refuses_unsupported_coefficients(control, opcode, value):
    records = _pre64_source_records(control[0][4])
    # The first MultiplySlots is the energy affine and already divided by 64
    # as part of the original pre64 schedule. Mutate a polynomial coefficient.
    index = next(i for i, rec in enumerate(records) if rec[:2] == pack("<H", opcode) and i + 1 != tail_packed.AFFINE_RECORD)
    record = records[index]
    records[index] = record[:6] + pack("<d", value) * ((len(record) - 6) // 8)
    with pytest.raises(ValueError, match="unsupported pre64 continuation"):
        tail_packed._build(records, tail_packed.SQUARE_RECORD, 64, continuation=True)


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


@pytest.fixture(scope="module", params=[None, upstream.TailProfile.CONTINUATION_PRE64], ids=["legacy", "continuation"])
def tail_profile(request):
    return request.param


@pytest.fixture(scope="module")
def composed(tail_profile):
    staged, binding, skip = upstream._generated_composition_operands()
    return staged, binding, skip, upstream.serialize_candidate(staged, binding, skip, tail_profile=tail_profile)


def test_generated_composition_replays_packed_residuals_against_dense_oracles(composed, tail_profile, monkeypatch):
    staged, _, skip, _ = composed
    ideal = np.asarray(_decimal_residuals(staged), dtype=np.float64)
    replayed = np.asarray(_dense_decimal(staged, skip), dtype=np.float64)
    replay_rms = tail_packed._replay_rms
    terminal_report = tail_packed._terminal_metrics
    offset = 0

    def check_source(source, records, gain, rows):
        actual = source.reshape(128, 32).T
        np.testing.assert_allclose(actual[:rows], replayed[offset:offset + rows], rtol=0, atol=2e-15)
        assert np.max(np.abs(actual[:rows] - ideal[offset:offset + rows])) > 1e-11
        assert not actual[rows:].any()
        values, energies, error = replay_rms(source, records, gain, rows)
        if tail_profile is not None:
            coeff, _ = tail_control.chebyshev_seed(tail_control.REPEATED_CONTROL)
            legacy, _ = tail._rms_plan(staged[4], rows, coeff)
            legacy_records, _ = tail_packed._records(legacy, 0, 120)
            baseline, _, _ = replay_rms(source, legacy_records, gain, rows)
            np.testing.assert_allclose(values[-1], baseline[-1], rtol=0, atol=2**-41)
        return values, energies, error

    def check_terminals(actual, expected, rows):
        nonlocal offset
        dense, _ = tail_control._oracle(ideal[offset:offset + rows], staged[4], staged[5], active_rows=rows)
        np.testing.assert_allclose(expected, dense, rtol=0, atol=2e-12)
        terminal_report(actual, dense, rows)
        offset += rows
        return terminal_report(actual, expected, rows)

    monkeypatch.setattr(tail_packed, "_replay_rms", check_source)
    monkeypatch.setattr(tail_packed, "_terminal_metrics", check_terminals)
    report = upstream.generated_composition(tail_profile=tail_profile)
    assert offset == 6
    assert report["status"] == "fixed-token-pass"
    assert report["operand_sha256"] == "98777c568b7c4591dd096cb446e9146ece01736c301dabca8329977e03da3e41"
    expected_digest = ("29b5f198fdd41f71e6ebef651e95b5527ceb83b5e0fe69655323ab305ffa7d1b" if tail_profile is None
                       else "b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0")
    assert report["upstream"]["sha256"] == expected_digest
    assert report["upstream"]["status"] == "deterministic-slack"
    assert 0 < max(row["l2_upper"] for row in report["upstream"]["rows"]) <= 2.857e-9
    assert report["tail"]["checked_terminal_slots"] == 24_576
    phases = report["tail"]["phases"]
    assert [(phase["prefix"], phase["rows"]) for phase in phases] == [(4, 4), (5, 1), (6, 1)]
    for phase in phases:
        assert max(phase["rms_relative_l2_per_row"]) <= 1.701e-8
        assert phase["mlp_max_abs_error_all_slots"] <= 3.608e-8
        assert phase["max_abs_inactive_by_terminal"] == [0, 0]
        for domain in phase["domains"]:
            lo, hi = domain["energy_with_error"]
            assert 0.0581516 <= lo <= hi <= 0.0601297
    if tail_profile is None:
        assert "ownership_model" not in report["tail"]
        return
    assert report["tail"]["profile"]["wire_profile"] == "CONTINUATION_PRE64"
    assert report["tail"]["sha256"] == "376f8dc4d6da057686c08ddacabb302d0c89cd503c28cc7f804a14e4653c4fae"
    owners = report["tail"]["ownership_model"]
    assert owners["residual_spool"]["frame_bytes"] == 41_943_048
    assert owners["kv_spool"]["tower_pair"] == [43, 24]
    assert owners["kv_spool"]["pair_frame_bytes"] == 140_509_200
    assert (owners["silu"]["live_towers"], owners["silu_with_rms_and_up_towers"]) == (57, 76)
    assert (owners["dense_stage_towers"], owners["skip_stage_towers"]) == (119, 56)
    owner_phases = owners["phases"]
    assert [p["rms_with_unspooled_prior_reply_towers"] for p in owner_phases] == [193, 205, 217]
    assert [p["rms_with_resident_kv_towers"] for p in owner_phases] == [260, 260, 193]
    assert [p["input_rms_with_resident_prior_kv_towers"] for p in owner_phases] == [634, 701, 701]
    assert [p["kv_spool_after_attention_towers"] for p in owner_phases] == [67, 67, 0]
    assert [p["kv_restore_before_append_towers"] for p in owner_phases] == [0, 67, 67]
    for phase in owner_phases:
        assert phase["rms_retained_residual"] == {
            "live_towers": 213, "live_tower_cap": 195, "status": "tower-limit-refusal",
        }


def test_unscaled_output_projection_fails_composed_rms(in_domain, monkeypatch):
    staged, binding, skip = in_domain
    wire = upstream.serialize_candidate(staged, binding, skip)
    assert upstream.discriminate(staged, binding, skip, wire)["status"] == "deterministic-slack"
    terminal_report = tail_packed._terminal_metrics
    observed = []

    def check(actual, expected, rows):
        rms, oracle = (v[0].reshape(128, 32)[:, :rows] for v in (actual, expected))
        observed.extend(np.linalg.norm(rms - oracle, axis=0) / np.linalg.norm(oracle, axis=0))
        return terminal_report(actual, expected, rows)

    monkeypatch.setattr(tail_packed, "_terminal_metrics", check)
    with pytest.raises(ValueError, match="mixed generated RMS exceeds output bounds"):
        upstream._composed_clear(staged, binding, skip, wire)
    assert 5e-7 < max(observed) < 5.3e-7


def test_composition_detects_dropped_prior_kv(composed, tail_profile, monkeypatch):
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
        upstream._composed_clear(*composed, tail_profile=tail_profile)


def test_composition_detects_wrong_output_projection(composed, tail_profile, monkeypatch):
    dense_weights = upstream._dense_weights

    def wrong_output(diagonals, rows, cols, width, tile):
        weights = dense_weights(diagonals, rows, cols, width, tile)
        return -weights if tile == upstream.WIDTH else weights

    monkeypatch.setattr(upstream, "_dense_weights", wrong_output)
    report = upstream._composed_clear(*composed, tail_profile=tail_profile)
    assert report["status"] == "deterministic-deficit"
    assert "tail" not in report


def test_composition_rejects_misordered_decode_phases(composed, tail_profile):
    staged, binding, skip, wire = composed
    phases = upstream._candidate(staged, binding, skip).phases
    manifest = upstream._MANIFEST if tail_profile is None else tail_profile.value
    start = len(manifest) + 8 + 32
    lengths = [2 * (10 + rows) + sum(map(len, phase[1:]))
               for phase, (rows, _) in zip(phases, upstream.TWO_DECODE_SHAPES, strict=True)]
    first = start + lengths[0]
    second = first + lengths[1]
    end = second + lengths[2]
    swapped = wire[:first] + wire[second:end] + wire[first:second] + wire[end:]
    with pytest.raises(ValueError, match="profile, position, append or operand binding differs"):
        upstream._composed_clear(staged, binding, skip, swapped, tail_profile=tail_profile)
