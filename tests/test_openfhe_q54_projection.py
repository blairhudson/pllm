"""CPU source and public-profile checks for the generated Q54 projection."""

import re
from dataclasses import replace
from pathlib import Path
from struct import unpack_from

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_qk as qk
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv
from examples.benchmarks import openfhe_q54_execution_error_repack as repack
from examples.benchmarks import openfhe_q54_measurement as measurement


NATIVE = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"
HEADER = (NATIVE / "q54_projection.h").read_text()
PROVIDER = (NATIVE / "provider_probe.cpp").read_text()
PARSER = (NATIVE / "q54_parser_test.cpp").read_text()
HELPER = PROVIDER.split("class Q54ModeledProjection {", 1)[1].split("\n};", 1)[0]
EVALUATOR = PROVIDER.split("class GeneratedQ54Evaluator {", 1)[1].split("\n};", 1)[0]
MODE_8 = "PLLM_OPENFHE_Q54_DELAYED_ATTENTION"
ROLE_ABI = PROVIDER.split("#ifndef PLLM_OPENFHE_Q54_PARSER_TEST\n#ifdef __APPLE__", 1)[1]
LEGACY_ROLES, DELAYED_ROLES = ROLE_ABI.split(f"#ifdef {MODE_8}\n", 1)
ENABLED_ROLES, REFUSING_ROLES = DELAYED_ROLES.split("#else\n", 1)


def _rotations(text, name):
    return tuple(map(int, re.search(rf"{name}\{{([^}}]+)\}}", text)[1].split(",")))


@pytest.mark.parametrize(("role", "arguments"), [("client", 2), ("evaluator", 4)])
def test_delayed_attention_abi_refuses_without_touching_descriptors(role, arguments):
    signature = ", ".join(["int"] * arguments)
    assert re.search(
        rf'extern "C" int pllm_openfhe_probe_generated_q54_delayed_attention_{role}'
        rf'\({signature}\) noexcept \{{\s*return 1;\s*\}}',
        REFUSING_ROLES.split("#endif", 1)[0],
    )


def test_delayed_attention_probe_opt_in_is_target_private_and_serial_macos_only():
    cmake = (NATIVE / "CMakeLists.txt").read_text()
    assert re.search(rf'^option\({MODE_8} "[^"]+" OFF\)$', cmake, re.M)
    definition = f"target_compile_definitions(pllm_openfhe_probe PRIVATE {MODE_8})"
    assert cmake.count(definition) == 1
    omp, guarded = cmake.split(f"elseif({MODE_8} OR PLLM_OPENFHE_Q54_K4_PRE64)", 1)
    assert f"if(NOT PLLM_OPENFHE_Q54_K4_PRE64 OR {MODE_8} OR" in omp
    assert 'if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin" OR OpenFHE_OPENMP OR OpenFHE_REDUCEDNOISE)' in guarded
    assert guarded.index("message(FATAL_ERROR") < guarded.index(f"if({MODE_8})\n") < guarded.index(definition)
    omp, profile = PROVIDER.split(f"#elif defined({MODE_8})", 1)
    assert f"!defined(PLLM_OPENFHE_Q54_K4_PRE64) || defined({MODE_8})" in omp
    profile = profile.split("#endif", 1)[0]
    for macro in ("__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__", "WITH_OPENMP",
                  "_OPENMP", "PARALLEL", "WITH_REDUCED_NOISE"):
        assert f"defined({macro})" in profile
    assert "#error " in profile


@pytest.mark.parametrize(("role", "descriptors"), [
    ("client", "send, receive"), ("evaluator", "plan, scratch, receive, send"),
])
def test_private_delayed_attention_only_enters_through_fixed_abi(role, descriptors):
    config = ENABLED_ROLES.split("constexpr GeneratedQ54RoleOptions q54_delayed_attention_role{", 1)[1]
    flags = re.findall(r"/\*(\w+)=\*/(true|false)", config.split("};", 1)[0])
    assert flags == [
        ("fresh_tail", "false"), ("diagnostics", "true"), ("balanced_mlp", "false"),
        ("rotation_parity", "false"), ("fourfold", "true"), ("early_value", "false"),
    ]
    assert config.split("};", 1)[0].endswith("Q54RoleProfile::DelayedK1")
    fields = LEGACY_ROLES.split("struct GeneratedQ54RoleOptions {", 1)[1].split("};", 1)[0]
    assert re.findall(r"bool (\w+);", fields) == [field for field, _ in flags]
    assert "Q54RoleProfile profile;" in fields
    entry = ENABLED_ROLES.split(f'extern "C" int pllm_openfhe_probe_generated_q54_delayed_attention_{role}(', 1)[1]
    args = ", ".join(f"int {fd}" for fd in descriptors.split(", "))
    assert re.fullmatch(
        rf"\s*{args}\) noexcept \{{\s*"
        rf"return run_generated_q54_{role}\({descriptors}, q54_delayed_attention_role\);\s*",
        entry.split("\n}", 1)[0],
    )
    legacy = LEGACY_ROLES.split(f'extern "C" int pllm_openfhe_probe_generated_q54_{role}(', 1)[1]
    assert re.search(
        rf"return run_generated_q54_{role}\({descriptors},\s*"
        r"\{fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value, Q54RoleProfile::Standard\}\);",
        legacy.split("\n}", 1)[0],
    )


def test_private_delayed_attention_uses_shared_fd_checks_and_publishes_only_after_staging():
    for role, milestones in (
        ("client", (
            "require_generated_q54_owned_fds(std::array{send, receive})", "OwnedProbeFd send_fd",
            "require_generated_q54_pipes(std::array{send, receive, STDIN_FILENO, STDOUT_FILENO}",
            "require_generated_q54_null(STDERR_FILENO)", "fixture_buffer(STDIN_FILENO)",
            "GeneratedQ54Output result(STDOUT_FILENO)", "const auto staged = generated_q54_client(",
            "options.diagnostics ? &decode_diagnostics : nullptr",
            "options.profile, checked_launch ? &*checked_launch : nullptr);",
            "if (options.profile != Q54RoleProfile::Standard)",
            "write_generated_q54_delayed_result(result.stream(), staged, decode_diagnostics);",
            "} else {", "write_generated_q54_slots(result.stream(), staged);", "if (options.diagnostics)",
            "write_q54_decode_diagnostics(result.stream(), decode_diagnostics);", "result.finish()",
        )),
        ("evaluator", (
            "require_generated_q54_owned_fds(std::array{plan, scratch, receive, send})", "OwnedProbeFd plan_fd",
            "require_generated_q54_plan_fd(plan, options.fresh_tail, options.profile)",
            "generated_q54_fd_stat(scratch, S_IFDIR, O_RDONLY)",
            "require_generated_q54_pipes(std::array{receive, send}", "{STDIN_FILENO, STDOUT_FILENO, STDERR_FILENO}",
            "require_generated_q54_null(fd)", "generated_q54_evaluator(plan_fd, scratch_fd, receive_fd, send_fd,",
            "options.profile, threads, checked_launch ? &*checked_launch : nullptr);",
        )),
    ):
        body = LEGACY_ROLES.split(f"int run_generated_q54_{role}(", 1)[1].split("\n}", 1)[0]
        if role == "client":
            assert "result.stream()" not in body.split("checked_launch ? &*checked_launch : nullptr);", 1)[0]
        for step in ("noexcept", "try {", *milestones, "return 0;", "catch (...)", "return 1;"):
            _, body = body.split(step, 1)
    plan_fd = PROVIDER.split("void require_generated_q54_plan_fd(", 1)[1].split("\n}", 1)[0]
    assert "generated_q54_fd_stat(fd, S_IFREG, O_RDONLY)" in plan_fd
    assert "q54_plan_bytes(fresh_tail, role)" in plan_fd and "lseek(fd, 0, SEEK_CUR) == 0" in plan_fd


def test_q54_modeled_attention_split_product_checks_ownership():
    helper = PROVIDER.split("class Q54ModeledAttention {", 1)[1].split("\n};", 1)[0]
    assert helper.lstrip().startswith("private:\n    friend class GeneratedQ54Evaluator;")
    assert EVALUATOR.count("Q54ModeledAttention") == 1
    steps = (
        "keys.require_loaded_attention_keys(context_, phase)",
        "check_q54_attention_owner(context_, *crypto, tag, query, score)",
        "check_q54_attention_owner(context_, *crypto, tag, resident.key, score)",
        "check_q54_attention_owner(context_, *crypto, tag, resident.value, value)",
        "!resident.negative_anchor && query != resident.key && query != resident.value",
        "resident.key != resident.value",
        "inputs.push_back(std::move(query))",
        "inputs.push_back(resident.key)",
        "inputs.push_back(resident.value)",
        "evaluate_packed_plan(",
        "schedule_.program().plan",
        "Q54AttentionExecution{schedule_, keys, phase}",
        "check_q54_attention_owner(context_, *crypto, tag, activation, schedule_.program().modeled.back().output)",
        "resident.key.use_count() == 1 && resident.value.use_count() == 1",
    )
    for step in steps:
        _, helper = helper.split(step, 1)
    evaluator = PROVIDER.split("Ciphertext<DCRTPoly> evaluate_packed_plan(", 1)[1].split("\n}", 1)[0]
    product, legacy = evaluator.split("case PackedOp::Multiply:", 1)[1].split("} else if (aligned) {", 1)
    steps = (
        "keys.before(step_index, 0, 0);",
        "const auto& key = attention_execution->owner.borrow_attention_relin(context, attention_execution->phase)",
        "eval_q54_attention_raw_product(context, left, align_right ? aligned : values[step.rhs]",
        "check_attention_owner(result, modeled->raw, 1, 3)",
        "split_q54_product_relinearize(result, key)",
    )
    assert [product.index(step) for step in steps] == sorted(product.index(step) for step in steps)
    assert "RelinearizeInPlace" not in product
    assert "context->RelinearizeInPlace(result)" in legacy.split("case PackedOp::MultiplySlots:", 1)[0]
    raw = PROVIDER.split("Ciphertext<DCRTPoly> eval_q54_attention_raw_product(", 1)[1].split("\n}", 1)[0]
    assert raw.index("EvalMultNoRelin(left, right)") < raw.index("aligned.reset()") < raw.index(
        "alignment_owner.expired()"
    )
    assert "left" not in raw.split("aligned.reset()", 1)[1]
    assert evaluator.index("uses[operand] == 1") < evaluator.index("auto fork = owner->Clone()")
    assert evaluator.index("drop_attention(fork,") < evaluator.index("owner = std::move(fork)")
    assert "unfinished Q54 modeled attention owner" in evaluator


def test_q54_split_product_uses_active_c2_basis_and_retires_digits_before_down():
    split = PROVIDER.split("void split_q54_product_relinearize(", 1)[1].split("\n}", 1)[0]
    shared = PROVIDER.split("class Q54HybridSwitch {", 1)[1].split("\n};", 1)[0]
    steps = (
        "raw.use_count() == 1",
        "Q54HybridSwitch split(raw, key, 2)",
        "split.extend(raw, 2, key, observer)",
        "component = split.down(component)",
        "cv[0] += ba[0];",
        "cv[1] += ba[1];",
        "cv.resize(2);",
    )
    assert [split.index(step) for step in steps] == sorted(split.index(step) for step in steps)
    steps = (
        "source->GetElements().at(component).GetParams()",
        "EvalKeySwitchPrecomputeCore(source->GetElements()[component], crypto_)",
        "digits->size() == (towers() + 26) / 27",
        "EvalFastKeySwitchCoreExt(digits, key, active_)",
        "digits.reset()",
        "digit_owner.expired()",
    )
    assert [shared.index(step) for step in steps] == sorted(shared.index(step) for step in steps)
    assert "crypto_->GettInvModpPrecon(), 0," in shared
    assert "SetFormat(" not in split + shared
    assert "Automorphism" not in split


def test_q54_modeled_attention_rotation_borrows_spooled_keys_and_leaves_legacy_path():
    binding = PROVIDER.split("const EvalKey<DCRTPoly>& borrow_attention_rotation(", 1)[1].split("\n    }", 1)[0]
    assert "q54_attention_shifts" in binding
    assert binding.index("require_loaded_attention_keys(context, phase)") < binding.index(
        "rotations_->at(context->FindAutomorphismIndex(shift))"
    )
    identity = PROVIDER.split("void require_spooled_attention_rotation(", 1)[1].split("\n}", 1)[0]
    for token in ("registered.find(index)", "loaded.find(index)", "matches(rotation->second, 1)",
                  "rotation->second->GetCryptoContext() == context", "rotation->second->GetKeyTag() == tag"):
        assert token in identity
    loader = PROVIDER.split("void replace_registry(", 1)[1].split("\n    }", 1)[0]
    assert loader.index("if (installed_.count(id))") < loader.index("auto key = spool_.load(id)") < loader.index(
        "loaded_attention_rotations_[id].record(key)"
    )
    evaluator = PROVIDER.split("Ciphertext<DCRTPoly> evaluate_packed_plan(", 1)[1].split("\n}", 1)[0]
    case = evaluator.split("case PackedOp::Rotate: {", 1)[1].split("case PackedOp::AddSlots:", 1)[0]
    modeled, legacy = case.split("keys.before(step_index, 0, step.rhs / count);", 1)
    for token in ("if (modeled)", "borrow_attention_rotation", "split_q54_rotation(left, key, index)",
                  "split_q54_rotation(result, key, index)", "check_attention_owner(next, modeled->raw)",
                  "result = std::move(next)", "break;"):
        _, modeled = modeled.split(token, 1)
    assert "parity->claim.rotate" in legacy and legacy.count("context->EvalRotate") == 2


def test_q54_modeled_attention_native_scale_pins_match_public_profile():
    scale_check = PROVIDER.split("void check_q54_modeled_attention_scales(", 1)[1].split("\n}", 1)[0]
    public = parameters.public_profile()
    pins = re.findall(r"\{(\d+), (\d+)\.0, (0x[0-9a-f.]+p\+42)\}", scale_check)
    assert [(int(n), int(prime), float.fromhex(scale)) for n, prime, scale in pins] == [
        (n, public.q[n - 1][0], float(public.scale(n))) for n in (43, 28, 24)
    ]


def test_q54_modeled_rotations_default_serial_and_only_k4_can_switch_after_plan_validation():
    profile = PROVIDER.split("void check_q54_modeled_attention_profile(", 1)[1].split("\n}", 1)[0]
    assert re.search(
        r"#if defined\(WITH_REDUCED_NOISE\) \|\| \(defined\(WITH_OPENMP\) && "
        r"!defined\(PLLM_OPENFHE_Q54_K4_OPENMP\)\)\s+require\(false,", profile
    )
    assert "int threads = 1" in profile and "OpenFHEParallelControls.GetNumThreads() == threads" in profile
    assert "check_q54_modeled_attention_scales(context)" in profile
    evaluator = PROVIDER.split("class Q54ModeledAttention {", 1)[1].split("\n};", 1)[0]
    assert "check_q54_modeled_attention_profile(context_, threads)" in evaluator
    role = PROVIDER.split("[[maybe_unused]] void generated_q54_evaluator(", 1)[1].split("\n}", 1)[0]
    for step in (
        "GeneratedQ54Evaluator evaluator(", "require(plan.eof() && !plan.bad()", "plan_fd.close_checked(",
        "#ifdef PLLM_OPENFHE_Q54_K4_OPENMP", "if (role == Q54RoleProfile::RefinedK4Pre64)",
        "threads == 1 || threads == 4", 'set_continuation_threads("K4 evaluator", threads) == threads',
        "evaluator.evaluator_threads_ = threads;", "else", "#endif", "require(threads == 1,",
    ):
        _, role = role.split(step, 1)
    fixture = PARSER.split("void check_q54_modeled_rotations(", 1)[1].split("\n}", 1)[0]
    assert fixture.index("check_q54_modeled_attention_profile(context)") < fixture.index("open_fixture(plan_path)")
    assert fixture.index("for (const auto& attention : plan.attention)") < fixture.index(
        "check_q54_modeled_rotation_coverage(modeled.plan, modeled.modeled, q54_modeled_rotation_cases)"
    ) < fixture.index("run_q54_rotation_pair(")


def _native_rotation_tables():
    native_rotations = PROVIDER.split("q54_attention_rotations{{", 1)[1].split("}};", 1)[0]
    pins = [tuple(map(int, match)) for match in re.findall(r"\{(\d+), (\d+), (\d+)\}", native_rotations)]
    fixture = PARSER.split("q54_modeled_rotation_cases{{", 1)[1].split("}};", 1)[0]
    cases = [tuple(map(int, match)) for match in re.findall(r"\{(\d+), (\d+), (\d+), (\d+), (\d+)\}", fixture)]
    return pins, cases


def _check_rotation_shapes(pins, cases, boundaries):
    physical = {}
    for boundary in boundaries:
        if boundary.site.action == "rotate":
            assert boundary.site not in physical, "duplicate physical rotation site"
            physical[boundary.site] = boundary
    assert len(physical) == 43

    shapes = {}
    for ssa, count, shift in pins:
        for substep in range(count):
            boundary = physical.pop(measurement.Site(ssa, "rotate", substep))
            q, remainder = divmod(dict(boundary.footprint)["basis_switch"], measurement.LIMB_BYTES)
            assert remainder == 0 and q > 0
            assert boundary.rotation_carry == (2 * q * measurement.LIMB_BYTES if substep + 1 < count else 0)
            if boundary.score_state is not None:
                assert len(boundary.score_state.basis) == q
                degree = boundary.score_state.degree
            else:
                # The reciprocal and value windows defer their own product drops.
                degree = 2 if 103 <= ssa <= 110 or 126 <= ssa <= 133 else 1
            shape = (shift, count, q, degree)
            assert shapes.setdefault(ssa, shape) == shape
    assert len(shapes) == 27 and not physical
    tested = {tuple(shape) for _, *shape in cases}
    for ssa, *shape in cases:
        assert shapes[ssa] == tuple(shape), "fixture representative state differs"
    assert set(shapes.values()) <= tested, "missing modeled rotation fixture shape"
    assert len(tested) == len(cases) == 15


@pytest.mark.parametrize(("fault", "diagnostic"), [
    ("missing_shape", "missing modeled rotation fixture shape"),
    ("duplicate_single", "duplicate physical rotation site"),
])
def test_q54_modeled_rotation_coverage_refuses_shape_and_site_drift(fault, diagnostic):
    pins, cases = _native_rotation_tables()
    boundaries = list(measurement.attention_boundaries(0, 0, q28=True, delayed_score=True, joint=True))
    if fault == "missing_shape":
        cases.pop()
    else:
        # Same shape, unchanged count of physical steps.
        index = next(i for i, b in enumerate(boundaries) if b.site == measurement.Site(8, "rotate"))
        boundaries[index] = replace(boundaries[index], site=measurement.Site(6, "rotate"))
    with pytest.raises(AssertionError, match=diagnostic):
        _check_rotation_shapes(pins, cases, boundaries)


@pytest.mark.parametrize("phase", range(3))
def test_q54_modeled_attention_rotation_order_and_fork_match_joint_census(phase):
    pins, cases = _native_rotation_tables()
    upstream = measurement.upstream
    wire = upstream._audit_packed_wire(measurement._attention_program(phase), "test")
    rotations = []
    for ssa in upstream._DELAYED_VALUE_ORDER:
        op, _, rhs = unpack_from("<HHH", wire[ssa - 3])
        if op == 5:
            chain = upstream.ROTATION_CHAINS.get(rhs, (rhs,))
            assert len(set(chain)) == 1
            rotations.append((ssa, len(chain), chain[0]))
    assert pins == rotations
    assert len(pins) == 27 and sum(count for _, count, _ in pins) == 43
    shifts = _rotations(PROVIDER, "q54_attention_shifts")
    assert set(shifts) == {shift for _, _, shift in pins}
    assert f"case KeyStage::Attention: return {{{', '.join(map(str, shifts))}}};" in PROVIDER

    for head, peak in enumerate((412, 389)):
        boundaries = tuple(measurement.attention_boundaries(phase, head, q28=True, delayed_score=True, joint=True))
        _check_rotation_shapes(pins, cases, boundaries)
        owners = {boundary.site: dict(boundary.owners) for boundary in boundaries}
        assert max(map(sum, (entry.values() for entry in owners.values()))) == peak
        assert owners[measurement.Site(18, "after_last_use")][16] == 43
        assert owners[measurement.Site(16, "drop")][16] == 42
        assert owners[measurement.Site(23, "after_last_use")][23] == 43
        assert owners[measurement.Site(23, "drop")][23] == 42
        fork = measurement.W_FORK
        assert owners[measurement.Site(110, "drop")][110] == 27
        assert owners[measurement.Site(fork, "fork")][103] == owners[measurement.Site(fork, "fork")][fork] == 28
        assert owners[measurement.Site(fork, "drop")][fork] == 27
        assert 103 not in owners[measurement.Site(fork, "after_last_use")]
        assert fork not in owners[measurement.Site(126, "after_last_use")]


def test_q54_projection_raw_schedule_uses_existing_stage_keys():
    qkv._check_geometry()
    repack._check_layout()
    qkv._check_arm(qkv.RAW)
    dense = _rotations(HEADER, "dense_rotations")
    physical = _rotations(HEADER, "repack_rotations")
    assert dense == (qkv.RAW.baby_step, qkv.RAW.giant_step)
    assert physical == repack.ROTATIONS
    for stage, shifts in [("Qkv", dense), ("Repack", physical)]:
        assert shifts == _rotations(PROVIDER, rf"case KeyStage::{stage}: return ")
    assert "check(gamma, gamma_towers, 2, big(gamma_towers))" in HELPER
    assert HELPER.index("next = rotate(gamma,") < HELPER.index("inputs[baby] = drop(std::move(gamma)")
    assert HELPER.index("inputs[baby] = drop(std::move(gamma)") < HELPER.index("gamma = std::move(next)")
    assert HELPER.index("outputs[tile] = drop(") < HELPER.index("EvalAddInPlace(outputs[tile], plain)")


def test_delayed_rms_moves_actual_gamma_into_private_head_pair():
    bridge, prefix = EVALUATOR.split("ModeledAttentionOperands evaluate_modeled_projection(", 1)[1].split(
        "Ciphertext<DCRTPoly> evaluate_prefix(", 1
    )
    projection, _ = bridge.split("ModeledAttentionOperands repack_modeled_attention(", 1)
    assert "const auto& dense = plan_.qkv.at(phase);" in bridge
    begin = PROVIDER.split("Q54DelayedRms begin_q54_modeled_prefix(", 1)[1].split("\n}", 1)[0]
    assert begin.index("audit.profile() == profile && plan.attention_profile == attention") < begin.index(
        "audit.begin_phase(phase, gamma, dense.diagonals)"
    ) < begin.index("audit.require_phase(context, epoch, phase, gamma)")
    assert bridge.index("begin_q54_modeled_prefix(context_, session.confirmed.tag, role_, audit, plan_, phase)") < (
        bridge.index("auto gamma = evaluate_packed_plan(")
    )
    assert "&delayed_rms);" in bridge
    assert bridge.index("auto gamma = evaluate_packed_plan(") < bridge.index("audit.finish_phase();")
    assert bridge.index("audit.finish_phase();") < bridge.index("session.keys.enter(KeyStage::Qkv);")
    stages = [
        "session.keys.enter(KeyStage::Qkv);",
        "projection.project(std::move(gamma), dense);",
        "session.keys.enter(KeyStage::Repack);",
        "repack_modeled_attention(lineage, projection, std::move(tiles));",
        "session.keys.enter(KeyStage::Attention);",
        "check_repack_handoff(lineage, lineage.attention, phase, &session.keys);",
        "return operands;",
    ]
    assert [projection.index(stage) for stage in stages] == sorted(projection.index(stage) for stage in stages)
    assert "Clone" not in projection
    assert "&lineage.attention == &plan_.attention.at(phase)" in projection
    assert "session.keys.tag() == session.confirmed.tag" in projection
    before_norm = prefix.split("keys.enter(KeyStage::Norm);", 1)[0]
    assert "bool modeled_prefix() const { return role_ != Q54RoleProfile::Standard; }" in EVALUATOR
    assert "(session.rms_audit != nullptr) == modeled_prefix()" in before_norm
    assert "kv_.empty() == (modeled_prefix() || phase == 0)" in before_norm
    assert "static_cast<bool>(raw_kv_) == (modeled_prefix() && phase != 0)" in before_norm
    assert "kv_.empty() == (phase == 0)" not in before_norm
    assert "const auto rows = q54_phase_shape(phase_).rows;" in HELPER
    assert "plan.rows == rows" in HELPER

    assert prefix.index("auto operands = evaluate_modeled_projection(lineage, std::move(input));") < prefix.index(
        "residual = evaluate_modeled_attention(lineage, std::move(operands), read_skip);"
    )
    assert prefix.index("keys.enter(KeyStage::Norm);") < prefix.index("Q54RequestOperand::Source")
    assert (
        prefix.index("Q54RequestOperand::Source")
        < prefix.index("const PhaseLineage lineage{session, plan_.attention.at(phase), phase, source};")
        < prefix.index("evaluate_modeled_projection(")
    )


def test_k4_rotates_raw_activation_before_rescaling_each_projection_input():
    project = PROVIDER.split("class Q54ModeledAttention {", 1)[1].split("void project(", 1)[1].split("\n    }", 1)[0]
    for step in (
        "if (schedule_.program().modeled.back().output.degree == 1)",
        "accumulate_attention_output(context_, std::move(activation), q54_block, diagonals, rows, head, tiles);",
        "return;",
        "project_q54_raw_head(context_, keys.tag(), std::move(activation), diagonals, rows, head, tiles);",
    ):
        _, project = project.split(step, 1)
    project = PROVIDER.split("void project_q54_raw_head(", 1)[1].split("\n}", 1)[0]
    for step in (
        "for (uint32_t baby = 0; baby < babies.size(); ++baby)",
        "check_q54_attention_owner(context, *crypto, tag, activation, {22, 2});",
        "if (baby + 1 < babies.size())",
        "next = context->EvalRotate(activation, stride);",
        "ModReduceInternalInPlace(activation, 1);",
        "check_q54_attention_owner(context, *crypto, tag, activation, {21, 1});",
        "babies[baby] = std::move(activation);",
        "activation = std::move(next);",
        "accumulate_dense_babies(context, babies, diagonals.data() + head * q54_block.heads * width * width,",
    ):
        _, project = project.split(step, 1)


def test_modeled_attention_finishes_both_heads_before_bound_skip_and_checked_residual():
    modeled = EVALUATOR.split("Ciphertext<DCRTPoly> evaluate_modeled_attention(", 1)[1].split("\n    }", 1)[0]
    steps = [
        "require(modeled_prefix() && lineage.session.rms_audit",
        "const auto& keys = lineage.session.keys;",
        "HeadPair witness(*this, lineage, lineage.attention, lineage.phase, &lineage.session.keys,",
        "const Q54ModeledAttention attention(context_, lineage.attention, plan_.attention_profile, evaluator_threads_);",
        "witness.run_modeled_head(head, queries[head], queries[1 - head], resident, tiles.front()",
        "attention.evaluate(std::move(queries[head]), resident, keys, lineage.phase)",
        "attention.project(std::move(activation), keys, plan_.output_projection, rows, head, tiles);",
        "witness.finish(0, resident);",
        "resident = {};",
        "kv_.empty() && static_cast<bool>(raw_kv_) == (lineage.phase + 1 < two_decode_phases)",
        "read_skip(q54_block.residual_towers());",
        "add_attention_residual(context_, q54_block, std::move(tiles.front()), std::move(skip));",
    ]
    assert [modeled.index(step) for step in steps] == sorted(modeled.index(step) for step in steps)
    assert "std::vector<Ciphertext<DCRTPoly>> tiles(1);" in modeled
    assert "head < queries.size()" in modeled
    assert "Clone" not in modeled

    prefix = EVALUATOR.split("Ciphertext<DCRTPoly> evaluate_prefix(", 1)[1].split("\n    }", 1)[0]
    steps = [
        "Q54RequestOperand::Source, &source",
        "require(towers == q54_skip_towers && !skip",
        "request, context, epoch, phase, Q54RequestOperand::Skip, &skip.emplace()",
        "evaluate_modeled_attention(lineage, std::move(operands), read_skip)",
        "require(skip.has_value()",
        "check_q54_tail_operand(context, residual, epoch, q54_skip_towers);",
        "bind_q54_reply_inputs(lineage.source, *skip)",
        "return residual;",
    ]
    assert [prefix.index(step) for step in steps] == sorted(prefix.index(step) for step in steps)
    assert prefix.count("Q54RequestOperand::Skip") == 1
    phase = EVALUATOR.split("void evaluate_phase(", 1)[1].split("\n    }", 1)[0]
    assert phase.index("evaluate_prefix(session, request, phase, input)") < phase.index(
        "evaluate_tail(session.keys, spool, phase, input, std::move(residual))"
    )


def test_private_delayed_attention_binds_full_fourfold_admission_and_reply():
    admission = PROVIDER.split("std::string q54_admission_binding(", 1)[1].split("\n}", 1)[0]
    assert "require(role == Q54RoleProfile::Standard ||" in admission
    assert "fourfold && diagnostics && !(fresh_tail || balanced_mlp || rotation_parity || early_value)" in admission
    k1, k4 = admission.split("if (role == Q54RoleProfile::DelayedK1)", 1)[1].split(
        "else if (role == Q54RoleProfile::RefinedK4Pre64)", 1
    )
    assert r"selector = '\x08';" in k1 and "pllm/openfhe/q54-private-delayed-attention-admission/v1:" in k1
    assert r"selector = '\x0a';" in k4 and "pllm/openfhe/q54-private-refined-k4-pre64-admission/v1:" in k4
    assert "std::string(1, selector) + domain + digest_hex(q54_plan_digest(fresh_tail, role, launch))" in admission
    assert '127, 126, 1, "pllm-openfhe-generated-q54-private-delayed-attention-epoch-v1:"' in PROVIDER
    assert "profile == Q54RoleProfile::DelayedK1 ? q54_private_delayed_epoch" in PROVIDER
    transcript = PROVIDER.split("ReplyTranscript q54_reply_transcript(", 1)[1].split("\n}", 1)[0]
    delayed = transcript.split("if (role != Q54RoleProfile::Standard)", 1)[1].split("\n    }", 1)[0]
    assert "ReplyTranscript::with_residual(" in delayed
    assert "pllm/openfhe/q54-private-delayed-attention-reply/v1:" in delayed
    assert "pllm/openfhe/q54-private-refined-k4-pre64-reply/v1:" in delayed
    assert "domain + digest_hex(q54_plan_digest(fresh_tail, role, launch)) + digest_hex(session)" in delayed
    assert re.search(r"plan_\(read_generated_q54_role_plan\(plan, context, fresh_tail, balanced_mlp, "
                     r"rotation_parity, fourfold,\s+early_value, role, launch\)\)", EVALUATOR)
    assert re.findall(r"plan_\s*=", EVALUATOR) == ["plan_ ="]


def test_private_delayed_attention_borrows_residual_before_consuming_tail_and_retiring_pair():
    tail = PROVIDER.split("class GeneratedQ54TailInput {", 1)[1].split("\n};", 1)[0]
    for step in (
        "sealed_->seal_residual(original_);",
        "auto token = std::move(*this);",
        "check_q54_tail_operand(context, original, expected.epoch, post_mlp_input_towers);",
        "borrow_residual(std::as_const(*original));",
        "normalized = normalize(std::move(original));",
        "require(before_rms.expired()",
        "slot->take_residual(expected)",
        "slot.reset();",
    ):
        _, tail = tail.split(step, 1)
    evaluate_tail = EVALUATOR.split("void evaluate_tail(", 1)[1].split("\n    }", 1)[0]
    for step in (
        "GeneratedQ54TailInput tail(context, tail_binding, std::move(residual));",
        "std::move(tail).evaluate",
        "[&](const CiphertextImpl<DCRTPoly>& original)",
        "spool.append_residual(phase, input",
        "write_refresh_ciphertext_payload(frame, context, original, post_mlp_input_towers)",
        "tail_retirement_.require_retired();",
        "retire_q54_reply_pair(spool, context, epoch, phase, input, std::move(replies));",
        "tail_retirement_.require_retired();",
    ):
        _, evaluate_tail = evaluate_tail.split(step, 1)
    evaluate = EVALUATOR.split("void evaluate(ContinuationKeys&", 1)[1].split("void evaluate_phase(", 1)[0]
    for step in (
        "keys.tag() == confirmed.tag",
        "q54_reply_transcript(context_, confirmed.session, confirmed.tag,",
        "early_value_, role_",
        "rms_audit->finish();",
        "spool.finish(request, wire",
        "kv_.empty() && !raw_kv_",
        "tail_retirement_.require_retired();",
        "keys.finish();",
        "plan_ = {};",
        "close_request();",
    ):
        _, evaluate = evaluate.split(step, 1)


def test_private_delayed_attention_stages_terminal_then_residual_slots_and_terminal_diagnostics():
    provider = PROVIDER.split("struct Q54ReplyFrame {", 1)[1]
    layout, provider = provider.split("StagedQ54Result stage_generated_q54_reply(", 1)
    assert "kind == 0 ? ReplyTranscript::count + phase : 2 * phase + kind - 1" in layout
    assert "{q54_delayed_reply_towers[kind], output, kind != 1}" in layout
    stage, provider = provider.split("StagedQ54Result generated_q54_client(", 1)
    assert "slots.size() == refresh_slots" in stage and "std::isfinite(slot)" in stage
    assert "std::copy(slots.begin(), slots.end(), staged.begin() + output * refresh_slots)" in stage
    client = provider.split("void generated_q54_evaluator(", 1)[0]
    for step in (
        "q54_admission_binding(fresh_tail, diagnostics != nullptr, balanced_mlp, rotation_parity, fourfold, early_value,",
        "role, launch);",
        "epoch.read_admission", "epoch.bind_client", "write_generated_q54_request",
        "send_fd.close_checked", "stage_generated_q54_reply",
        "receive_fd.close_checked", "check_continuation_state(context, ciphertext, towers, true)",
        "ciphertext->GetLevel() == q54_delayed_reply_levels[index % 3]", "context->Decrypt",
        "layout.output < decoded_diagnostics.size()", "decoded_diagnostics[layout.output]",
        "fourfold && layout.divide_by_four", "std::ldexp(slot, -2)", "*diagnostics = decoded_diagnostics",
    ):
        _, client = client.split(step, 1)
    ingress = (NATIVE / "eval_key_ingress.cpp").read_text()
    receive = ingress.split("void receive_private_reply(", 1)[1].split("\n}", 1)[0]
    assert receive.index("transcript.read_commit(wire)") < receive.index("accept();") < receive.index("decode(frame, index)")
    commit = ingress.split("void ReplyTranscript::read_commit(", 1)[1].split("\n}", 1)[0]
    assert "require_end_of_key_stream(wire);" in commit
    writer = PROVIDER.split("void write_generated_q54_delayed_result(", 1)[1].split("\n}", 1)[0]
    assert "== 295008" in writer
    assert writer.index("entry.level == q54_delayed_reply_levels[1 + index % 2]") < writer.index(
        "write_generated_q54_slots(wire, staged, true)"
    ) < writer.index("write_q54_decode_diagnostics")
    slots = PROVIDER.split("void write_generated_q54_slots(", 1)[1].split("\n}", 1)[0]
    assert slots.index("staged.size() == slots") < slots.index("std::isfinite(slot)") < slots.index("write_f64")


def test_q54_rounding_checks_projection_and_repack_drops():
    assert "inputs[baby] = drop(std::move(gamma), gamma_towers, *rounding);" in HELPER
    assert "outputs[tile] = drop(std::move(sum), dense_towers, *rounding);" in HELPER
    assert "return drop(std::move(repeated), q54_project::routes.at(static_cast<std::size_t>(lane)).towers, rounding);" in HELPER
    prefix = HELPER.split(" attention_prefix(", 1)[1].split("\n    }", 1)[0]
    assert re.findall(r"clone_and_drop\((\w+), q54_project::(\w+), rounding\)", prefix) == [
        ("key", "projected_towers"), ("value", "value_mask_towers"),
    ]
    clone = HELPER.split(" clone_and_drop(const ", 1)[1].split("\n    }", 1)[0]
    assert clone.count("drop(") == 1
    assert clone.index("resident->Clone()") < clone.index("&original.GetValues()[0] != &copy.GetValues()[0]") < (
        clone.index("drop(std::move(clone), towers, rounding)")
    ) < clone.rindex("check(resident, towers, 2, big(towers))")
    checked_drop = HELPER.split("Ciphertext<DCRTPoly> drop(Ciphertext<DCRTPoly>", 1)[1].split(
        "void check_centered_rounding(", 1
    )[0]
    assert checked_drop.index("check(value, towers, 2, big(towers))") < checked_drop.index("check_centered_rounding(")
    assert checked_drop.index("check_centered_rounding(") < checked_drop.index("ModReduceInternalInPlace(value, 1)")
    assert checked_drop.index("ModReduceInternalInPlace(value, 1)") < checked_drop.index(
        "check(value, towers - 1, 1, scale(towers - 1))"
    )
    assert "value.GetElements()[1].GetElementAtIndex(towers - 1)" in HELPER
    assert "rounding.check_centered(observed, expected, 1," in HELPER
    assert "bounds.verdict() == q54_odd_root::Verdict::Fit" in HELPER


def test_q54_repack_preserves_modeled_scale_and_drop_order():
    route_table = HEADER.split("routes{{", 1)[1].split("}};", 1)[0]
    assert re.findall(r"\{([^{}]+)\}", route_table) == [
        "0, 0, projected_towers, 1.0 / 16, true",
        "0, rows_per_lane, projected_towers, 1.0 / 16, true",
        "1, 0, projected_towers, 1.0 / 8, false",
        "1, rows_per_lane, value_mask_towers, 1.0, false",
    ]
    assert "gamma_towers = 46, dense_towers = 45, projected_towers = 44, value_mask_towers = 25" in HEADER
    assert "return {stride + source_row - destination, route.lane_offset + source_row, true};" in HEADER
    assert "const auto correction = scale(route.towers) / scale(projected_towers)" in HELPER
    assert "check(trimmed, route.towers, 1, scale(projected_towers))" in HELPER
    assert HELPER.index("auto term = multiply(input, mask") < HELPER.index("term = rotate(term,")
    assert HELPER.index("add(sum, rotate(sum, repack_rotations[3]") < HELPER.index("drop_repack(")

    public = qkv.parameters.public_profile()
    for towers in (46, 45, 44, 25):
        assert qkv.binary64(public.big(towers) / public.q[towers - 1][0]) == public.scale(towers - 1)
    value = repack._profile(public)
    assert value.source_scale != value.mask_scale
    assert value.correction == qkv.binary64(value.mask_scale / value.source_scale)


def test_q54_repack_retires_tiles_and_spends_previous_raw_kv_before_append():
    repack_body = EVALUATOR.split("ModeledAttentionOperands repack_modeled_attention(", 1)[1].split(
        "\n    }", 1
    )[0]
    steps = [
        "projection.drop_repack(projection.repack(tiles, Lane::Query0), Lane::Query0, *rounding)",
        "projection.repack(tiles, Lane::Query1);",
        "tiles[0].reset();",
        "projection.drop_repack(std::move(query1), Lane::Query1, *rounding)",
        "projection.repack(tiles, Lane::Key);",
        "projection.repack(tiles, Lane::Value);",
        "tiles[1].reset();",
        "auto slot = std::move(raw_kv_);",
        "require(slot != nullptr,",
        "slot->take_raw_kv(q54_role_custody_binding(role_, fresh_tail_, epoch, phase - 1, kind, launch_))",
        "projection.append_raw_kv(raw_key, raw_value, std::move(key_append), std::move(value_append));",
        "projection.attention_prefix(raw_key, raw_value, *rounding);",
        "rounding.reset();",
        "if (phase + 1 < two_decode_phases) {",
        "q54_role_custody_binding(role_, fresh_tail_, epoch, phase, kind, launch_)",
        "next->seal_raw_kv(raw_key, raw_value);",
        "raw_key.reset();",
        "raw_value.reset();",
        "raw_kv_ = std::move(next);",
        "return {{std::move(query0), std::move(query1)}, {std::move(score_key), std::move(attention_value), {}}};",
    ]
    assert [repack_body.index(step) for step in steps] == sorted(repack_body.index(step) for step in steps)
    assert "return q54_binding(q54_plan_digest(fresh_tail, profile, launch), epoch, phase, kind);" in PROVIDER
    assert "constexpr auto kind = Q54Custody::Kind::RawKv;" in repack_body
    assert "if (phase != 0) {" in repack_body
    assert repack_body.count("projection.drop_repack(") == 2
    assert repack_body.count("projection.attention_prefix(") == 1
    assert "prefix + (kind == Q54Custody::Kind::Kv || kind == Q54Custody::Kind::RawKv)" in PROVIDER
    assert "require(kv_.empty() && !raw_kv_" in EVALUATOR
    assert "kv_.abort();\n            raw_kv_.reset();" in EVALUATOR
    assert "add(key, std::move(key_append), q54_project::projected_towers);" in HELPER
    assert "add(value, std::move(value_append), q54_project::value_mask_towers);" in HELPER
    assert "require(lane == q54_project::Lane::Query0 || lane == q54_project::Lane::Query1," in HELPER


@pytest.mark.parametrize("rows,prefix", qkv.U.TWO_DECODE_SHAPES)
@pytest.mark.parametrize("lane", range(4))
def test_q54_projection_source_masks_cover_physical_replicas(rows, prefix, lane):
    stride, half, period, orbit = repack.STRIDE, repack.HALF, repack.PERIOD, repack.ORBIT
    shifts = _rotations(HEADER, "repack_rotations")
    rows_per_lane = repack.ROWS
    lane_offset = (lane % 2) * rows_per_lane
    slots = np.arange(orbit)
    bases = slots[(slots % period < half) & (slots % stride == 0)]
    masks = {}
    for destination in range(stride):
        row = destination % rows_per_lane
        token = (destination // rows_per_lane + row) % (stride // rows_per_lane)
        append = prefix - rows
        if lane < 2:
            if row >= rows or token > append + row:
                continue
            source_row = row
        else:
            if not append <= token < prefix:
                continue
            source_row = token - append
        masks.setdefault(stride + source_row - destination, []).append(bases + lane_offset + source_row)

    result = np.zeros(orbit, dtype=int)
    for giant in range(max(masks) // rows_per_lane, -1, -1):
        result = np.roll(result, -shifts[2])
        for baby in range(rows_per_lane):
            groups = masks.get(giant * rows_per_lane + baby)
            if groups:
                at = np.concatenate(groups)
                assert len(np.unique(at)) == len(at)
                term = np.zeros_like(result)
                term[at] = at + 1
                term = np.roll(term, -baby * shifts[1])
                assert not np.any((result != 0) & (term != 0))
                result += term
    result = np.roll(result, -shifts[0])
    if lane_offset:
        result = np.roll(result, -shifts[2])
    repeated = result + np.roll(result, -shifts[3])

    if lane == 3:
        expected = repack._expected_tags(rows, prefix, 0)
    else:
        _, first_half, _ = qk._route_inputs(rows, prefix, lane if lane < 2 else None, slots)
        expected = first_half + np.roll(first_half, -half)
    np.testing.assert_array_equal(repeated, expected)
