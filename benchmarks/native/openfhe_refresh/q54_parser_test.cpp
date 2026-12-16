// Standalone translation unit: reuse the private readers without exporting
// the probe ABI or adding a selector to any production target.
#ifndef PLLM_OPENFHE_Q54_REPLY_TEST
#error "Build the parser fixture and eval_key_ingress.cpp with -DPLLM_OPENFHE_Q54_REPLY_TEST"
#endif

#define PLLM_OPENFHE_Q54_PARSER_TEST
#include "provider_probe.cpp"
#include "odd_root_bound.h"
#include "q54_mask_bound.h"
#include "scheme/ckksrns/ckksrns-leveledshe.h"

#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
#include "q54_parser_allocations.h"
#include "q54_rms_partition.h"
#ifdef WITH_OPENMP
#error "Q54 parser allocation fixture requires the serial OpenFHE profile"
#endif
#include <cstring>
#include <streambuf>
#endif

#include <cfenv>
#include <cstdio>
#include <cstdint>
#include <fcntl.h>
#include <iterator>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <type_traits>

namespace {

std::ifstream open_fixture(const char* path) {
    std::ifstream wire(path, std::ios::binary);
    require(wire.is_open(), "could not open Q54 generated input");
    return wire;
}

void check_no_keys(const CryptoContext<DCRTPoly>& context) {
    // Context generation installs the HYBRID key-switch implementation.
    // Only enable LEVELEDSHE for FindAutomorphismIndex; without PKE, KeyGen
    // cannot run, and the evaluation-key registries must remain empty.
    require(context->GetScheme()->GetEnabled() == (KEYSWITCH | LEVELEDSHE), "unexpected Q54 parser features");
    require_no_evaluation_keys();
}

template <class Read>
void expect_refusal(const CryptoContext<DCRTPoly>& context, std::string_view expected, Read read) {
    std::string diagnostic;
    try {
        read();
    } catch (const std::exception& error) {
        diagnostic = error.what();
    }
    // A return from the reader, including an unexpected published result,
    // leaves the diagnostic empty and fails this check.
    require(diagnostic == expected, "Q54 parser did not refuse at the expected boundary");
    check_no_keys(context);
}

void check_program(const PackedPlan& plan, std::size_t count, uint32_t final_towers,
                   const std::set<uint16_t>& rotations) {
    require(plan.steps.size() == count && plan.steps.back().towers == final_towers,
            "wrong Q54 program length or final cut");
    std::set<uint16_t> observed;
    for (const auto& step : plan.steps) {
        if (step.op == PackedOp::Rotate) {
            observed.insert(step.rhs);
        }
    }
    require(observed == rotations, "wrong Q54 program rotations");
}

void check_generated_plan(const GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context) {
    require(plan.normalization.size() == 3 && plan.qkv.size() == 3 && plan.attention.size() == 3 &&
                plan.residual_normalization.size() == 3 && plan.output_projection.size() == 128 * 128,
            "wrong Q54 phase or dense table count");
    for (std::size_t phase = 0; phase < 3; ++phase) {
        check_program(plan.normalization[phase], 72, 45, {4, 32, 64, 256, 512, 2048});
        check_program(plan.attention[phase], 136, 21, {4, 16, 32, 64, 256, 512, 1024});
        check_program(plan.residual_normalization[phase], 123, 10, {32, 64, 256, 512, 2048});
        const auto rows = phase == 0 ? 4 : 1;
        require(plan.qkv[phase].rows == rows && plan.qkv[phase].diagonals.size() == 2 * 1024 * 1024 * rows &&
                    plan.qkv[phase].biases.size() == 8192 && plan.mlp[phase].size() == 128 * 128,
                "wrong Q54 dense shape");
    }
    check_program(plan.silu, 26, 4, {});
    const auto indices = operator_indices(context, refresh_slots, false, 0, UnaryMode::Continuation);
    // Independent oracle: 5**rotation mod 262144, in admission order.
    const std::vector<uint32_t> expected{217217, 5, 625, 61313, 139009, 162817, 63489, 253953};
    require(indices == expected, "wrong Q54 rotation admission");
}

using Q54ValueMasks = std::array<std::vector<double>, q54_project::stride + q54_project::rows_per_lane>;

struct Q54ValueMaskShape {
    uint32_t rows, prefix;
    std::array<int32_t, 7> offsets;  // Zero pads the singleton-phase lists.
};

struct Q54ExpectedValueRoute {
    int32_t offset, source_column;
};

Q54ExpectedValueRoute q54_expected_value_route(int32_t column, const Q54ValueMaskShape& shape) {
    constexpr int32_t stride = 32, block_rows = 4;
    const uint32_t token = (column / block_rows + column % block_rows) % (stride / block_rows);
    const auto append = shape.prefix - shape.rows;
    if (token < append || token >= shape.prefix) {
        return {-1, -1};
    }
    const auto source_row = static_cast<int32_t>(token - append);
    return {stride + source_row - column, block_rows + source_row};
}

void check_q54_value_mask_geometry(const Q54ValueMasks& masks, const Q54ValueMaskShape& shape, double correction) {
    // Independent physical tag oracle from openfhe_q54_repack_support.py:
    // positive rotations read later slots; the +2048 repeat at a second-half
    // destination reads the first half of the next replica, including wrap.
    constexpr int32_t orbit = 65536, period = 4096, stride = 32, half = 2048;
    for (int32_t offset = 0; offset < static_cast<int32_t>(masks.size()); ++offset) {
        const auto present = offset != 0 &&
            std::find(shape.offsets.begin(), shape.offsets.end(), offset) != shape.offsets.end();
        require(masks[offset].size() == (present ? std::size_t{period} : 0), "wrong Q54 V mask offset roster or length");
    }

    for (int32_t dest = 0; dest < orbit; ++dest) {
        const auto local = dest % half;
        const auto column = local % stride;
        const auto [expected_offset, source_column] = q54_expected_value_route(column, shape);
        const auto expected_repeat = dest % period >= half ? half : 0;
        const auto replica = dest - dest % period;
        const auto source_replica = (replica + 2 * expected_repeat) % orbit;
        const auto feature_start = local - column;
        const auto expected_source = source_replica + feature_start + source_column;
        // Match each offset and repeat separately, even when their encoded
        // source supports are identical. The net common V rotation is -28.
        for (const auto offset : shape.offsets) {
            if (offset == 0) {
                break;
            }
            for (const auto repeat : {0, half}) {
                const auto source = (dest + orbit + offset - 28 + repeat) % orbit;
                const bool active = offset == expected_offset && repeat == expected_repeat;
                require(masks[offset][source % period] == (active ? correction : 0.0) &&
                            (!active || source == expected_source),
                        "physical Q54 V mask routes differ from repack");
            }
        }
    }
}

std::vector<int64_t> q54_value_mask_coefficients(const CryptoContext<DCRTPoly>& context,
                                                 const std::vector<double>& mask, uint32_t level, double scale) {
    constexpr auto towers = q54_project::value_mask_towers;
    const auto& q = context->GetElementParams()->GetParams();
    const auto plain = context->MakeCKKSPackedPlaintext(mask, 1, level, nullptr, refresh_slots);
    require(plain && plain->IsEncoded() && plain->GetEncodingType() == CKKS_PACKED_ENCODING &&
                plain->GetSlots() == refresh_slots && plain->GetLength() == refresh_slots &&
                plain->GetLevel() == level && plain->GetNoiseScaleDeg() == 1 && plain->GetScalingFactor() == scale,
            "wrong Q54 V mask plaintext metadata");
    const auto& encoded = plain->GetElement<DCRTPoly>();
    const auto& basis = encoded.GetParams()->GetParams();
    require(encoded.GetFormat() == Format::EVALUATION && encoded.GetRingDimension() == composed_ring &&
                encoded.GetParams()->GetCyclotomicOrder() == 2 * composed_ring &&
                encoded.GetNumOfElements() == towers && basis.size() == towers,
            "wrong Q54 V mask plaintext shape");

    std::vector<int64_t> coefficients(composed_ring);
    // At most 256 nonzero slots out of 4096, at gain near 1 and scale near
    // 2^42. A 2^39 cap leaves room for rounding and stays below half each prime.
    constexpr int64_t small = int64_t{1} << 39;
    for (uint32_t tower = 0; tower < towers; ++tower) {
        // Inverse NTT on a single-limb copy; leave stock plaintext untouched.
        auto limb = encoded.GetElementAtIndex(tower);
        require(*basis[tower] == *q[tower] && *limb.GetParams() == *q[tower] &&
                    limb.GetFormat() == Format::EVALUATION && limb.GetLength() == composed_ring,
                "wrong Q54 V mask ordered modulus, root or limb shape");
        limb.SetFormat(Format::COEFFICIENT);
        const auto prime = q[tower]->GetModulus().ConvertToInt();
        require(limb.GetFormat() == Format::COEFFICIENT && prime > static_cast<uint64_t>(2 * small),
                "wrong Q54 V mask coefficient limb");
        for (uint32_t i = 0; i < composed_ring; ++i) {
            const auto word = limb[i].ConvertToInt();
            require(word < prime, "noncanonical Q54 V mask residue");
            const auto centered = word <= prime / 2
                ? static_cast<int64_t>(word) : -static_cast<int64_t>(prime - word);
            require(centered >= -small && centered <= small, "Q54 V mask coefficient is not small");
            if (tower == 0) {
                coefficients[i] = centered;
            } else {
                require(coefficients[i] == centered, "Q54 V mask coefficients differ across limbs");
            }
        }
    }
    return coefficients;
}

void check_generated_q54_value_masks(const CryptoContext<DCRTPoly>& context) {
    using namespace q54_project;
    static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53 &&
                  composed_ring == 131072 && refresh_slots == slots && slots == 4096 &&
                  features == 64 && stride == 32 && rows_per_lane == 4 && half == 2048);
    static_assert(repack_rotations[0] == -32 && repack_rotations[1] == 1 &&
                  repack_rotations[2] == 4 && repack_rotations[3] == 2048);
    constexpr auto route = routes[static_cast<std::size_t>(Lane::Value)];
    static_assert(route.tile == 1 && route.lane_offset == 4 && route.towers == 25 && route.gain == 1.0 && !route.query);
    constexpr auto source_level = q54_source_towers - projected_towers;
    constexpr auto mask_level = q54_source_towers - value_mask_towers;
    static_assert(source_level == 10 && mask_level == 29 && q54_source_towers == 54);

    const auto crypto = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    require(context->GetRingDimension() == composed_ring && context->GetCyclotomicOrder() == 2 * composed_ring &&
                crypto->GetBatchSize() == slots && crypto->GetPlaintextModulus() == 42 &&
                crypto->GetCKKSDataType() == REAL && crypto->GetScalingTechnique() == FLEXIBLEAUTO &&
                crypto->GetCompositeDegree() == 1 && std::fegetround() == FE_TONEAREST,
            "wrong Q54 V mask context");
    const auto& q = crypto->GetElementParams()->GetParams();
    const auto p = crypto->GetParamsP();
    require(q.size() == 54 && p && p->GetParams().size() == 20 &&
                generated_digest(q54_basis_words(q) + q54_basis_words(p->GetParams())) == q54_ordered_basis_digest,
            "wrong Q54 V mask context basis");
    const auto a44 = nominal_scale(context, source_level);
    const auto a25 = nominal_scale(context, mask_level);
    const auto correction = a25 / a44;
    require(a44 == 0x1.0000c607b635ep+42 && a25 == 0x1.00013cce3fb06p+42 &&
                correction == 0x1.000076c62d99ap+0 &&
                crypto->GetScalingFactorRealBig(mask_level) == a25 * a25,
            "wrong Q54 V mask scale or correction");

    const auto expect_mask_refusal = [&](const auto& coefficients, const auto& mask, const char* diagnostic) {
        bool refused = false;
        try {
            pllm::openfhe::q54_mask::check(coefficients, mask);
        } catch (const std::exception&) {
            refused = true;
        }
        require(refused, diagnostic);
        check_no_keys(context);
    };
    // Pinned physical shapes and mask offset indices, independent of move().
    constexpr std::array<Q54ValueMaskShape, 3> shapes{{
        {4, 4, {3, 6, 9, 23, 26, 29, 32}},
        {1, 5, {16, 19, 22, 25}},
        {1, 6, {12, 15, 18, 21}},
    }};
    constexpr uint64_t cap_q46 = uint64_t{1} << (46 - 29);
    uint32_t checked = 0;
    for (uint16_t phase = 0; phase < shapes.size(); ++phase) {
        const auto& expected = shapes[phase];
        const auto shape = q54_phase_shape(phase);
        require(shape.rows == expected.rows && shape.prefix == expected.prefix &&
                    shape.append == expected.prefix - expected.rows,
                "wrong Q54 V mask phase shape");
        // Same source-side masks Q54ModeledProjection::repack multiplies
        // before baby, giant, common or repeat rotations.
        Q54ValueMasks masks{};
        for (uint32_t dest = 0; dest < stride; ++dest) {
            const auto route_move = q54_project::move(route, dest, shape.rows, shape.prefix);
            const auto [expected_offset, expected_source] = q54_expected_value_route(dest, expected);
            require(route_move.active == (expected_offset >= 0) &&
                        (!route_move.active ||
                            (route_move.offset == static_cast<uint32_t>(expected_offset) &&
                             route_move.source == static_cast<uint32_t>(expected_source) &&
                             std::find(expected.offsets.begin(), expected.offsets.end(), expected_offset) !=
                                 expected.offsets.end())),
                    "wrong Q54 V mask source or destination offset");
            if (!route_move.active) {
                continue;
            }
            auto& mask = masks.at(route_move.offset);
            if (mask.empty()) {
                mask.resize(slots);
            }
            for (uint32_t feature = 0; feature < features; ++feature) {
                mask.at(feature * stride + route_move.source) = route.gain * correction;
            }
        }
        check_q54_value_mask_geometry(masks, expected, correction);
        if (phase == 0) {
            auto wrong_assignment = masks;
            std::swap(wrong_assignment[3], wrong_assignment[32]);
            expect_refusal(context, "physical Q54 V mask routes differ from repack",
                           [&] { check_q54_value_mask_geometry(wrong_assignment, expected, correction); });
        } else if (phase == 1) {
            auto wrong_offset = masks;
            std::swap(wrong_offset[16], wrong_offset[17]);
            expect_refusal(context, "wrong Q54 V mask offset roster or length",
                           [&] { check_q54_value_mask_geometry(wrong_offset, expected, correction); });
        }
        for (const auto& mask : masks) {
            if (mask.empty()) {
                continue;
            }
            const auto coefficients = q54_value_mask_coefficients(context, mask, mask_level, a25);
            const auto upper_q46 = pllm::openfhe::q54_mask::check(coefficients, mask);
            require(upper_q46 > 0 && upper_q46 <= cap_q46, "wrong Q54 V mask Q46 upper bound");
            if (checked == 0) {
                auto changed = coefficients;
                changed[1] += 1;
                expect_mask_refusal(changed, mask, "accepted Q54 V mask off-subring corruption");
                changed[1] = coefficients[1];
                changed[0] += int64_t{1} << 16;  // Constant shift > 2^-29 after scaling.
                expect_mask_refusal(changed, mask, "accepted Q54 V mask constant shift above cap");
                auto wrong_support = mask;
                const auto live = std::find(wrong_support.begin(), wrong_support.end(), correction);
                require(live != wrong_support.end() && wrong_support[half] == 0.0, "missing Q54 V mask control slots");
                std::swap(*live, wrong_support[half]);
                expect_mask_refusal(coefficients, wrong_support, "accepted Q54 V mask with wrong support");
            }
            ++checked;
        }
    }
    require(checked == 15, "wrong total Q54 V mask count");
}

// Public parameter predicates for the conditional Q54 value/projection bounds.
void check_q54_bound_parameters(const GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 bound fixture requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    require(params->GetNumPartQ() == 2 && params->GetNumberOfQPartitions() == 2 &&
                params->GetNumPerPartQ() == 27 && params->GetCompositeDegree() == 1 &&
                params->GetRegisterWordSize() == 64 && params->GetPlaintextModulus() == 42 &&
                params->GetNoiseScale() == 1 && params->GetDistributionParameter() == 3.19f &&
                params->GetDiscreteGaussianGenerator().GetStd() == static_cast<double>(3.19f) &&
                params->GetExecutionMode() == EXEC_EVALUATION && params->GetDecryptionNoiseMode() == FIXED_NOISE_DECRYPT,
            "wrong Q54 bound configuration");
    const auto p = params->GetParamsP();
    const auto& q = params->GetElementParams()->GetParams();
    require(q.size() == 54 && p && p->GetParams().size() == 20, "wrong Q54 bound basis shape");
    const auto basis_words = q54_basis_words;
    const auto q_words = basis_words(q);
    const auto ordered = q_words + basis_words(p->GetParams());
    const auto check_order = [](const std::string& words) {
        // b59e1f29: Q then P, (prime, least primitive root) as two LE u64s per limb.
        require(generated_digest(words) == q54_ordered_basis_digest,
                "Q54 bound ordered basis differs");
    };
    check_order(ordered);
    auto swapped = ordered;
    std::rotate(swapped.begin(), swapped.begin() + 16, swapped.begin() + 32);
    expect_refusal(context, "Q54 bound ordered basis differs", [&] { check_order(swapped); });
    require(basis_words(params->GetParamsQP()->GetParams()) == ordered, "Q54 bound extended basis differs");
    for (uint32_t digit = 0; digit < 2; ++digit) {
        require(basis_words(params->GetParamsPartQ(digit)->GetParams()) == q_words.substr(digit * 27 * 16, 27 * 16),
                "Q54 bound digit order differs");
    }

    // Check the cuts from the parsed program, which numbers SSA values after three inputs.
    for (const auto& attention : plan.attention) {
        const auto step = [&](uint32_t node) -> const PackedStep& { return attention.steps.at(node - 3); };
        const auto& c = step(137);
        require(step(103).towers == 27 && q54_block.value_towers() == 24 &&
                    step(125).towers == 23 && step(126).towers == 23 && step(133).towers == 23 &&
                    c.op == PackedOp::MultiplySlots && c.towers == 22 && c.coefficients.size() == 4096 &&
                    std::all_of(c.coefficients.begin(), c.coefficients.end(),
                                [](double value) { return value == 1.9388229855976111; }) &&
                    step(138).towers == 21 && q54_block.residual_towers() == 20,
                "Q54 bound generated cuts or clear multiplier differ");
    }

    for (const auto n : {24U, 23U, 22U, 21U, 20U}) {
        require(basis_words(params->GetParamsQlHybrid(n)->GetParams()) == q_words.substr(0, n * 16),
                "Q54 bound active HYBRID basis differs");
    }
    // Existing OpenFHE exact products; checked limb pins bound the operands
    // (including after shifts) to less than 1400 bits.
    const auto q_product = [&](uint32_t n) { return params->GetParamsQlHybrid(n)->GetModulus(); };
    const auto& p_product = p->GetModulus();
    const auto projection_floor = BigInteger(1).LShift(90);
    require(q_product(24).LShift(140) <= p_product && q_product(21).LShift(290) <= p_product &&
                q_product(21) > projection_floor && q_product(20) > projection_floor,
            "Q54 bound public modulus products differ");

    // In this band every binary64 scale is an integer multiple of 2^-11.
    // Cross-multiplication stays below 2^110; divide the RHS to avoid overflow.
    using Wide = unsigned __int128;
    constexpr uint64_t unit = 1U << 11, center = uint64_t{1} << 53;
    const auto scale = [&](uint32_t n) {
        const auto a = nominal_scale(context, 54 - n);
        require(a >= 0x1p41 && a < 0x1p43, "Q54 bound scale is outside binary64 band");
        const auto words = static_cast<uint64_t>(a * unit);
        require(Wide{9999} * center <= Wide{10000} * words && Wide{10000} * words <= Wide{10001} * center,
                "Q54 bound scale window differs");
        return words;
    };
    const auto drop = [&](uint32_t n) {
        const auto prime = q[n - 1]->GetModulus().ConvertToInt();
        require(params->GetModReduceFactor(n - 1) == static_cast<double>(prime), "Q54 bound rescale prime differs");
        return prime;
    };
    const auto drift_fits = [](Wide lhs, Wide rhs) {
        const auto difference = lhs > rhs ? lhs - rhs : rhs - lhs;
        return difference <= rhs / 500000000000ULL;  // 2e-12, exactly.
    };
    for (const auto n : {24U, 23U, 22U, 21U}) {
        const auto a = scale(n);
        require(drift_fits(Wide{a} * a, Wide{drop(n)} * scale(n - 1) * unit), "Q54 bound product drift");
    }
    const auto check_alignment = [&](uint32_t n, uint32_t m, uint64_t h, uint64_t expected) {
        require(h == expected && drift_fits(Wide{scale(n)} * h, Wide{drop(m + 1)} * scale(m)),
                "Q54 bound rounded alignment differs");
    };
    struct Alignment {
        uint32_t source_towers, target_towers;
        uint64_t rounded;
    };
    const LeveledSHECKKSRNS leveled;
    for (const auto& alignment : {Alignment{27, 24, 4398132405201ULL}, Alignment{23, 22, 4398235842758ULL}}) {
        const auto n = alignment.source_towers;
        const auto m = alignment.target_towers;
        // Same operand as the degree-one FLEXIBLEAUTO alignment branches.
        // The scalar encoder reads level and basis only; no coefficients are allocated.
        const auto a = nominal_scale(context, 54 - n);
        const auto scalar = params->GetScalingFactorRealBig(54 - (m + 1)) / a / a;
        require(scalar * a > 0x1p41 && scalar * a < 0x1p43, "Q54 bound alignment outside integer band");
        auto metadata = std::make_shared<CiphertextImpl<DCRTPoly>>(context);
        std::vector<DCRTPoly> limbs;
        limbs.emplace_back(ciphertext_basis(context, n), Format::EVALUATION, false);
        metadata->SetElements(std::move(limbs));
        // CKKS SetLevel validates depth against the first element's tower count.
        metadata->SetLevel(54 - n);
        ConstCiphertext<DCRTPoly> operand = metadata;
        const auto factors = leveled.GetElementForEvalMult(operand, scalar);
        // Positive h < 2^43 < q_1, so the first residue is h itself.
        const auto h = factors.at(0).ConvertToInt();
        check_alignment(n, m, h, alignment.rounded);
        if (n == 27) {
            expect_refusal(context, "Q54 bound rounded alignment differs",
                           [&] { check_alignment(n, m, h + 1, alignment.rounded); });
        }
    }
}

// Public stand-in for a single acquisition site; no switch core or live owner.
void check_q54_public_acquisition(const GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context) {
    constexpr uint32_t q_count = 23, p_count = 20, level = 31, step_index = 124, index = 625;
    constexpr auto degree = composed_ring;
    static_assert(degree == 131072 && q54_block.continuation && q54_block.heads == 2 && q54_block.groups == 1);
    const auto& program = plan.attention.at(0);
    const auto& step = program.steps.at(step_index);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    const auto p_basis = params->GetParamsP();
    const auto& p = p_basis->GetParams();
    require(q.size() == 54 && p.size() == p_count, "wrong Q54 acquisition basis shape");
    require(step.op == PackedOp::Rotate && step.rhs == 4 && step.left >= 3 && step.coefficients.empty() &&
                program.steps.at(step.left - 3).towers == step.towers,
            "wrong Q54 acquisition rotation");

    struct Site {
        Q54Binding binding;
        uint32_t head, step, input, output, substep, index, level, towers, component;
    };
    const Site observed{q54_binding(q54_generated_plan_digest, std::string(32, 'c'), 0, Q54Custody::Kind::Kv),
                        0, step_index, step.left, step_index + 3, 0, context->FindAutomorphismIndex(step.rhs),
                        static_cast<uint32_t>(q.size()) - step.towers, step.towers, 1};
    const auto claim = [&](bool& spent, const Site& site) {
        require(!std::exchange(spent, true), "spent Q54 acquisition claim");
        constexpr std::string_view expected_plan = "0b079e8b008ff3a3289c922c165916d94560c9c18ce4a927d5e26e9f288aac9e";
        require(digest_hex(site.binding.plan) == expected_plan &&
                    site.binding.epoch == "cccccccccccccccccccccccccccccccc",
                "wrong Q54 acquisition mock plan or epoch");
        require(site.binding.phase == 0 && site.binding.group == 0 && site.head == 0 && site.step == 124 &&
                    site.input == 126 && site.output == 127 && site.substep == 0 && site.index == index &&
                    site.level == level && site.towers == q_count && site.component == 1,
                "wrong Q54 acquisition site");
    };
    const auto reject_site = [&](const Site& changed, const char* diagnostic) {
        bool spent = false;
        expect_refusal(context, diagnostic, [&] { claim(spent, changed); });
        expect_refusal(context, "spent Q54 acquisition claim", [&] { claim(spent, observed); });
    };
    for (const auto field : {&Site::head, &Site::step, &Site::input, &Site::output, &Site::substep,
                             &Site::index, &Site::level, &Site::towers, &Site::component}) {
        auto changed = observed;
        ++(changed.*field);
        reject_site(changed, "wrong Q54 acquisition site");
    }
    for (const auto field : {&Q54Binding::phase, &Q54Binding::group}) {
        auto changed = observed;
        ++(changed.binding.*field);
        reject_site(changed, "wrong Q54 acquisition site");
    }
    auto changed = observed;
    changed.binding.epoch[0] = 'd';
    reject_site(changed, "wrong Q54 acquisition mock plan or epoch");
    changed = observed;
    changed.binding.plan[0] ^= 1;
    reject_site(changed, "wrong Q54 acquisition mock plan or epoch");
    bool spent = false;
    claim(spent, observed);
    const auto check_basis = [&](const DCRTPoly& poly, Format format) {
        require(poly.GetFormat() == format && poly.GetRingDimension() == degree &&
                    poly.GetNumOfElements() == q_count + p_count &&
                    poly.GetParams()->GetParams().size() == q_count + p_count,
                "wrong Q54 acquisition extended shape");
        for (uint32_t t = 0; t < q_count + p_count; ++t) {
            const auto& expected = t < q_count ? q.at(t) : p.at(t - q_count);
            const auto& limb = poly.GetElementAtIndex(t);
            require(*poly.GetParams()->GetParams().at(t) == *expected && *limb.GetParams() == *expected &&
                        limb.GetFormat() == format && limb.GetLength() == degree,
                    "wrong Q54 acquisition ordered modulus, root or limb shape");
        }
    };
    const auto tag = [](uint32_t tower, uint32_t i, uint64_t prime) -> uint64_t {
        if (i == 0)
            return 0;
        if (i == 1)
            return prime - 1;
        return 2 + uint64_t{tower} * degree + i;
    };
    const auto permuted = [&] {
        const DCRTPoly active(params->GetParamsQlHybrid(q_count), Format::COEFFICIENT, false);
        DCRTPoly public_poly(active.GetExtendedCRTBasis(p_basis), Format::COEFFICIENT, true);
        check_basis(public_poly, Format::COEFFICIENT);
        auto& limbs = public_poly.GetAllElements();
        std::swap(limbs.at(q_count), limbs.at(q_count + 1));
        expect_refusal(context, "wrong Q54 acquisition ordered modulus, root or limb shape",
                       [&] { check_basis(public_poly, Format::COEFFICIENT); });
        std::swap(limbs.at(q_count), limbs.at(q_count + 1));
        for (uint32_t t = 0; t < p_count; ++t) {
            const auto prime = p.at(t)->GetModulus().ConvertToInt();
            require(tag(t, degree - 1, prime) < prime - 1, "noncanonical Q54 acquisition tags");
            auto& limb = limbs.at(q_count + t);
            for (uint32_t i = 0; i < degree; ++i)
                limb[i] = NativeInteger(tag(t, i, prime));
        }
        public_poly.SetFormat(Format::EVALUATION, 1);
        check_basis(public_poly, Format::EVALUATION);
        std::vector<uint32_t> map(degree);
        PrecomputeAutoMap(degree, observed.index, &map);
        return public_poly.AutomorphismTransform(observed.index, map);
    }();
    check_basis(permuted, Format::EVALUATION);

    // Native64 payload only: 43 MiB per extended polynomial, 86 MiB plus
    // 512 KiB of map at permutation. Then 43 MiB plus one 1 MiB tower at a
    // time, 20 MiB cumulative copied. 43 forward and 20 inverse NTTs.
    // These counts exclude context, plan and library scratch; no RSS claim.
    uint32_t compared = 0;
    for (uint32_t t = 0; t < p_count; ++t) {
        auto copy = permuted.GetElementAtIndex(q_count + t);
        copy.SetFormat(Format::COEFFICIENT);
        require(copy.GetFormat() == Format::COEFFICIENT && copy.GetLength() == degree &&
                    *copy.GetParams() == *p.at(t),
                "wrong Q54 acquisition coefficient limb");
        const auto prime = p.at(t)->GetModulus().ConvertToInt();
        // Independent coefficient-domain oracle; no OpenFHE permutation table.
        const auto compare = [&](uint32_t exponent, bool signed_wrap) {
            for (uint32_t i = 0; i < degree; ++i) {
                const auto target = (exponent * i) % (2 * degree);
                const auto word = tag(t, i, prime);
                const auto expected = signed_wrap && target >= degree && word != 0 ? prime - word : word;
                require(copy[target % degree].ConvertToInt() == expected, "wrong Q54 acquisition signed scatter");
            }
        };
        if (t == 0) {
            expect_refusal(context, "wrong Q54 acquisition signed scatter", [&] { compare(625, false); });
            expect_refusal(context, "wrong Q54 acquisition signed scatter", [&] { compare(1, true); });
        }
        compare(625, true);
        compared += degree;
    }
    require(compared == 2621440, "wrong Q54 acquisition comparison count");
    expect_refusal(context, "spent Q54 acquisition claim", [&] { claim(spent, observed); });
}

void check_wrong_context(const char* plan_path) {
    {
        const auto wrong = refresh_context(continuation_profile, composed_ring, refresh_slots, HEStd_128_classic, 53);
        wrong->Enable(LEVELEDSHE);
        auto wire = open_fixture(plan_path);
        expect_refusal(wrong, "wrong generated Q54 context", [&] { read_generated_q54_plan(wire, wrong); });
        require(wire.tellg() == std::streampos(0), "wrong context consumed the plan");
    }
    CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();
}

auto synthetic_q54_operand(const CryptoContext<DCRTPoly>& context, const std::string& epoch, uint32_t towers) {
    const auto level = 54 - towers;
    const auto basis = ciphertext_basis(context, towers);
    auto value = std::make_shared<CiphertextImpl<DCRTPoly>>(context, epoch, CKKS_PACKED_ENCODING);
    std::vector<DCRTPoly> elements;
    elements.emplace_back(basis, Format::EVALUATION, true);
    elements.emplace_back(basis, Format::EVALUATION, true);
    value->SetElements(std::move(elements));
    value->SetSlots(refresh_slots);
    value->SetLevel(level);
    value->SetNoiseScaleDeg(1);
    value->SetScalingFactor(nominal_scale(context, level));
    return value;
}

void check_q54_rotation_parity_boundaries(const GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context) {
    const std::string epoch(32, 'a');
    const auto full = q54_admission_binding();
    const auto parity = q54_admission_binding(false, false, false, true);
    require(parity.front() == '\x05' && parity.substr(1) == full.substr(1), "wrong Q54 parity admission");
    expect_refusal(context, "generated Q54 rotation parity requires full fixture",
                   [] { q54_admission_binding(true, false, false, true); });
    std::istringstream old_admission(std::string(1, q54_epoch.admit) + full + std::string(32, 'c'));
    expect_refusal(context, "generated Q54 rotation parity evaluator binding mismatch",
                   [&] { q54_parity_epoch.read_admission(old_admission, parity); });
    const auto admission = parity + std::string(32, 'c');
    const auto session = q54_parity_epoch.confirmation(admission, epoch);
    const auto ordinary_reply = q54_reply_transcript(context, session, epoch);
    const auto parity_reply = q54_reply_transcript(context, session, epoch, false, true);
    require(q54_epoch.confirmation(admission, epoch) != session &&
                ordinary_reply.root() != parity_reply.root() && ordinary_reply.bytes() == parity_reply.bytes(),
            "wrong Q54 parity transcript separation");

    // Mock lineage only. A live claim must additionally validate the registry and same operand.
    const Q54ParityLineage lineage{&plan.attention.at(0), nullptr, session, generated_digest_bytes("public mock frame")};
    const auto enter = [](auto& claim, const auto& binding, uint32_t head = 0) {
        claim.enter(binding, 0, 0, head, 124, 127, 1);
    };
    Q54ParityClaim wrong_frame(lineage);
    auto changed = lineage;
    changed.source.front() ^= 1;
    expect_refusal(context, "wrong Q54 parity frame or owner", [&] { enter(wrong_frame, changed); });
    expect_refusal(context, "spent Q54 parity claim", [&] { enter(wrong_frame, lineage); });
    Q54ParityClaim wrong_head(lineage);
    expect_refusal(context, "wrong Q54 parity invocation", [&] { enter(wrong_head, lineage, 1); });
    Q54ParityClaim claim(lineage);
    enter(claim, lineage);
    expect_refusal(context, "spent Q54 parity claim", [&] { enter(claim, lineage); });
    expect_refusal(context, "missing Q54 rotation parity", [&] { claim.require_passed(); });

    auto expected = synthetic_q54_operand(context, epoch, 23);
    auto actual = expected->Clone();
    require_q54_parity_metadata(expected, actual);
    require_q54_parity_words(context, expected, actual);
    auto& last = actual->GetElements().back().GetAllElements().back();
    last[composed_ring - 1] = NativeInteger(1);
    expect_refusal(context, "Q54 rotation parity word mismatch",
                   [&] { require_q54_parity_words(context, expected, actual); });
    auto& first = actual->GetElements().front().GetAllElements().front();
    first[0] = first.GetModulus();
    expected->GetElements().front().GetAllElements().front()[0] = first.GetModulus();
    expect_refusal(context, "Q54 rotation parity word mismatch",
                   [&] { require_q54_parity_words(context, expected, actual); });
    actual->SetScalingFactor(std::nextafter(expected->GetScalingFactor(), std::numeric_limits<double>::infinity()));
    expect_refusal(context, "wrong Q54 parity ciphertext metadata",
                   [&] { require_q54_parity_metadata(expected, actual); });
}

void check_q54_fourfold_boundaries(const GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context) {
    const std::string epoch(32, 'a');
    const auto admission = q54_admission_binding(false, true, false, false, true);
    const auto full = q54_admission_binding();
    const auto parity = q54_admission_binding(false, false, false, true);
    require(admission.front() == '\x06' && admission.substr(1) == full.substr(1),
            "wrong Q54 fourfold admission");
    for (const auto& other : {full, parity}) {
        std::istringstream stale(std::string(1, q54_fourfold_epoch.admit) + other + std::string(32, 'c'));
        expect_refusal(context, "generated Q54 fourfold evaluator binding mismatch",
                       [&] { q54_fourfold_epoch.read_admission(stale, admission); });
    }
    expect_refusal(context, "generated Q54 fourfold requires full fixture and diagnostics alone",
                   [] { q54_admission_binding(false, true, false, true, true); });
    const auto session = q54_fourfold_epoch.confirmation(admission, epoch);
    const auto transcript = q54_reply_transcript(context, session, epoch, false, false, true);
    const auto ordinary = q54_reply_transcript(context, session, epoch);
    require(transcript.bytes() == ordinary.bytes() && transcript.root() != ordinary.root() &&
                transcript.root() != q54_reply_transcript(context, session, epoch, false, true).root(),
            "wrong Q54 fourfold transcript separation");

    for (const auto& original : plan.residual_normalization) {
        auto rms = original;
        fourfold_generated_q54_rms(rms);
        require(rms.steps.size() == 121 && rms.uses.size() == 122 &&
                    rms.steps[2].left == 2 && rms.steps[2].rhs == 2 && rms.steps[119].left == 2 &&
                    rms.steps.back().coefficients == original.steps.back().coefficients &&
                    std::all_of(rms.uses.begin(), rms.uses.end() - 1, [](uint32_t uses) { return uses > 0; }),
                "wrong Q54 fourfold RMS remapping");
        auto bad = original;
        bad.steps[121].left = 3;
        expect_refusal(context, "wrong generated Q54 fourfold RMS consumers",
                       [&] { fourfold_generated_q54_rms(bad); });
    }
}

void check_q54_early_value_boundaries(const GeneratedQ54Plan& plan, const CryptoContext<DCRTPoly>& context) {
    const std::string tag(32, 'a');
    const auto admission = q54_admission_binding(false, true, false, false, true, true);
    const auto fourfold = q54_admission_binding(false, true, false, false, true);
    const auto parity = q54_admission_binding(false, false, false, true);
    require(admission.front() == '\x07' && admission.substr(1) == fourfold.substr(1),
            "wrong Q54 early value admission");
    for (const auto& stale : {fourfold, parity}) {
        std::istringstream wire(std::string(1, q54_early_value_epoch.admit) + stale + std::string(32, 'c'));
        expect_refusal(context, "generated Q54 early value evaluator binding mismatch",
                       [&] { q54_early_value_epoch.read_admission(wire, admission); });
    }
    expect_refusal(context, "generated Q54 early value requires fourfold",
                   [] { q54_admission_binding(false, true, false, false, false, true); });
    expect_refusal(context, "generated Q54 fourfold requires full fixture and diagnostics alone",
                   [] { q54_admission_binding(false, true, false, true, true, true); });
    const auto session = q54_early_value_epoch.confirmation(admission, tag);
    require(session != q54_fourfold_epoch.confirmation(admission, tag), "wrong Q54 early value epoch domain");
    const auto reply = q54_reply_transcript(context, session, tag, false, false, true, true);
    const auto old = q54_reply_transcript(context, session, tag, false, false, true);
    require(reply.bytes() == old.bytes() && reply.root() != old.root(), "wrong Q54 early value reply domain");
    for (const auto& original : plan.attention) {
        auto attention = original;
        early_scale_generated_q54_value(attention);
        require(attention.uses[126] == 2 && attention.uses[127] == 2 && attention.uses[128] == 2 &&
                    attention.steps[134].coefficients == original.steps[134].coefficients &&
                    attention.steps[135].rhs == 125,
                "wrong Q54 early value uses or terminal");
        auto bad = original;
        bad.steps[125].rhs = 126;
        expect_refusal(context, "wrong generated Q54 value suffix",
                       [&] { early_scale_generated_q54_value(bad); });
        bad = original;
        bad.steps[124].rhs = 16;
        expect_refusal(context, "wrong generated Q54 value suffix",
                       [&] { early_scale_generated_q54_value(bad); });
        bad = original;
        bad.steps[134].coefficients[0] = 1.0;
        expect_refusal(context, "wrong generated Q54 value scalar",
                       [&] { early_scale_generated_q54_value(bad); });
        bad = original;
        --bad.uses[133];
        expect_refusal(context, "wrong generated Q54 original value uses",
                       [&] { early_scale_generated_q54_value(bad); });
    }
}

// Synthetic canonical RNS words exercise ownership and transport only.
void check_generated_q54_prefix_boundaries(const CryptoContext<DCRTPoly>& context) {
    const std::string epoch(32, 'a');
    const auto make = [&](uint32_t towers) { return synthetic_q54_operand(context, epoch, towers); };
    const auto binding = [&](uint32_t phase) {
        return q54_binding(q54_generated_plan_digest, epoch, phase, Q54Custody::Kind::Kv);
    };
    ResidentKV state;
    GeneratedQ54Kv kv;
    expect_refusal(context, "missing or spent Q54 KV pair", [&] { kv.restore_before_append(state, binding(0)); });
    state.key = make(43);
    state.value = make(24);
    {
        auto alias = state.value;
        expect_refusal(context, "Q54 retirement needs sole KV owners", [&] {
            kv.retire_after_heads(context, state, binding(0), false);
        });
        require(kv.empty(), "alias refusal sealed a KV pair");
    }
    kv.retire_after_heads(context, state, binding(0), false);
    expect_refusal(context, "Q54 custody binding differs", [&] { kv.restore_before_append(state, binding(1)); });
    require(kv.empty() && !state.key && !state.value, "stale restore released a pair or left a replayable slot");

    state.key = make(43);
    state.value = make(24);
    kv.retire_after_heads(context, state, binding(0), false);
    state.key = make(43);
    expect_refusal(context, "Q54 restore needs an empty KV owner", [&] { kv.restore_before_append(state, binding(0)); });
    require(kv.empty() && state.key && !state.value, "occupied restore changed resident KV or left a replayable slot");
    state.key.reset();

    state.key = make(43);
    state.value = make(24);
    kv.retire_after_heads(context, state, binding(0), false);
    require(!kv.empty(), "Q54 abort did not start with a sealed pair");
    kv.abort();
    expect_refusal(context, "missing or spent Q54 KV pair", [&] { kv.restore_before_append(state, binding(0)); });
    require(kv.empty() && !state.key && !state.value, "Q54 abort left a releasable pair");

    state.key = make(43);
    state.value = make(24);
    for (uint32_t phase = 0; phase < 2; ++phase) {
        const auto expected = binding(phase);
        kv.retire_after_heads(context, state, expected, false);
        require(!state.key && !state.value, "Q54 original KV survived retirement");
        kv.restore_before_append(state, expected);
        require(kv.empty() && state.key.use_count() == 1 && state.value.use_count() == 1,
                "Q54 restore did not transfer sole KV ownership");
        check_continuation_state(context, state.key, 43, true);
        check_continuation_state(context, state.value, 24, true);
    }
    kv.retire_after_heads(context, state, binding(2), true);
    expect_refusal(context, "missing or spent Q54 KV pair", [&] { kv.restore_before_append(state, binding(1)); });
    require(kv.empty() && !state.key && !state.value, "Q54 final discard retained KV");

    for (const auto role : {Q54RequestOperand::Source, Q54RequestOperand::Skip}) {
        const auto other = role == Q54RequestOperand::Source ? Q54RequestOperand::Skip : Q54RequestOperand::Source;
        const auto towers = role == Q54RequestOperand::Source ? 54 : 20;
        auto bytes = [&] {
            std::ostringstream writer(std::ios::binary);
            write_q54_request_operand(writer, context, epoch, 1, role, make(towers));
            return writer.str();
        }();
        const auto read = [&](const std::string& tag, uint32_t phase, Q54RequestOperand expected) {
            std::istringstream frame(bytes, std::ios::binary);
            auto operand = read_q54_request_operand(frame, context, tag, phase, expected);
            pllm::openfhe::require_end_of_key_stream(frame);
            return operand;
        };
        expect_refusal(context, "Q54 request role or phase differs", [&] { read(epoch, 1, other); });
        expect_refusal(context, "Q54 request role or phase differs", [&] { read(epoch, 2, role); });
        expect_refusal(context, "Q54 request frame binding differs", [&] { read(std::string(32, 'b'), 1, role); });
        // Flip an in-range coefficient, past the role/phase byte and scale.
        bytes.at(1 + 8) ^= 1;
        expect_refusal(context, "Q54 request frame binding differs", [&] { read(epoch, 1, role); });
        bytes.at(1 + 8) ^= 1;
        const char last = bytes.back();
        bytes.pop_back();
        expect_refusal(context, "Q54 request frame binding differs", [&] { read(epoch, 1, role); });
        bytes.push_back(last);
        const auto suffix = bytes.substr(bytes.size() - 33);
        bytes.resize(bytes.size() - suffix.size());  // Last coefficient and digest are incomplete.
        expect_refusal(context, "short evaluation key record", [&] { read(epoch, 1, role); });
        bytes += suffix;
        bytes.push_back('\0');
        expect_refusal(context, "evaluation key record did not end at the expected length", [&] { read(epoch, 1, role); });
        bytes.pop_back();
        auto operand = read(epoch, 1, role);
        require(operand.use_count() == 1 && operand->GetKeyTag() == epoch, "Q54 operand has a second owner or wrong tag");
        check_continuation_state(context, operand, towers, true);
    }

    const auto residual_binding = q54_binding(q54_generated_plan_digest, epoch, 1, Q54Custody::Kind::Residual);
    {
        auto skip = make(20);
        auto alias = skip;
        expect_refusal(context, "Q54 custody requires a sole ciphertext owner", [&] {
            GeneratedQ54TailInput tail(context, residual_binding, std::move(skip));
        });
        require(!skip && alias.use_count() == 1, "Q54 rejected tail retained a ciphertext");
    }
    const auto final_binding = q54_binding(q54_generated_plan_digest, epoch, 2, Q54Custody::Kind::Residual);
    GeneratedQ54TailRetirement retirement;
    Ciphertext<DCRTPoly> into_rms;
    {
        auto residual = make(20);
        std::weak_ptr<CiphertextImpl<DCRTPoly>> original = residual;
        GeneratedQ54TailInput tail(context, final_binding, std::move(residual));
        retirement.track(tail);
        expect_refusal(context, "Q54 previous tail token is live", [&] { retirement.require_retired(); });
        into_rms = tail.take_original_for_tail();
        require(!residual && !original.owner_before(into_rms) && !into_rms.owner_before(original) &&
                    into_rms.use_count() == 1, "Q54 tail failed to transfer the identical sole residual");
        expect_refusal(context, "Q54 tail needs the sole residual owner", [&] { tail.take_original_for_tail(); });
    }
    expect_refusal(context, "Q54 previous residual original is live", [&] { retirement.require_retired(); });
    into_rms.reset();
    retirement.require_retired();
    {
        GeneratedQ54TailInput tail(context, residual_binding, make(20));
        retirement.track(tail);
        tail.take_original_for_tail().reset();
        expect_refusal(context, "Q54 previous tail token is live", [&] { retirement.require_retired(); });
    }
    retirement.require_retired();
}

void check_generated_q54_tail_boundaries(const CryptoContext<DCRTPoly>& context) {
    const std::string epoch(32, 'a');
    const auto binding = q54_binding(q54_generated_plan_digest, epoch, 1, Q54Custody::Kind::Residual);
    const auto make = [&](uint32_t towers) { return synthetic_q54_operand(context, epoch, towers); };
    const auto mark = [](const Ciphertext<DCRTPoly>& value, uint64_t word) {
        auto& limb = value->GetElements().back().GetAllElements().back();
        limb[composed_ring - 1] = NativeInteger(word);
    };

    // The callbacks are arithmetic stand-ins. Exercise the actual consume,
    // verify, one-use restore and all-or-nothing return implementation.
    enum class Fault { None, Alias, Rms, RetainedOriginal, BadNorm, Delta, BadDelta, Add, BadFinal };
    auto run = [&](const Q54Binding& expected, Fault fault, const char* diagnostic) {
        auto original = make(20);
        mark(original, 1);
        std::weak_ptr<CiphertextImpl<DCRTPoly>> original_identity = original;
        GeneratedQ54TailInput token(context, binding, std::move(original));
        GeneratedQ54TailRetirement retirement;
        retirement.track(token);
        auto survivor = fault == Fault::Alias ? original_identity.lock() : Ciphertext<DCRTPoly>{};
        std::weak_ptr<CiphertextImpl<DCRTPoly>> norm_owner, update_owner, skip_owner, final_owner;
        unsigned entered = 0;
        const auto normalize = [&](Ciphertext<DCRTPoly> value) {
            require(++entered == 1 && value.use_count() == 1 && !original_identity.owner_before(value) &&
                        !value.owner_before(original_identity), "Q54 RMS received another residual");
            require(fault != Fault::Rms, "injected Q54 RMS failure");
            // Mutate the consumed original after sealing. The restored
            // coefficient must still be 1, not 2.
            mark(value, 2);
            if (fault == Fault::RetainedOriginal) {
                survivor = std::move(value);
            }
            auto norm = make(fault == Fault::BadNorm ? 9 : 10);
            norm_owner = norm;
            return norm;
        };
        const auto delta = [&](const Ciphertext<DCRTPoly>& value) {
            require(++entered == 2 && value && original_identity.expired(), "Q54 original survived into MLP");
            require(fault != Fault::Delta, "injected Q54 MLP failure");
            auto update = make(fault == Fault::BadDelta ? 3 : 2);
            update_owner = update;
            return update;
        };
        const auto add = [&](Ciphertext<DCRTPoly> update, Ciphertext<DCRTPoly> skip) {
            skip_owner = skip;
            require(++entered == 3 && update && skip.use_count() == 1 && original_identity.expired() &&
                        skip->GetElements().back().GetAllElements().back()[composed_ring - 1].ConvertToInt() == 1,
                    "Q54 final add received another residual");
            require(fault != Fault::Add, "injected Q54 final add failure");
            auto result = make(fault == Fault::BadFinal ? 3 : 2);
            final_owner = result;
            return result;
        };
        const auto evaluate = [&] { return std::move(token).evaluate(context, expected, normalize, delta, add); };
        if (diagnostic) {
            expect_refusal(context, diagnostic, evaluate);
            require(norm_owner.expired() && update_owner.expired() && skip_owner.expired() && final_owner.expired(),
                    "Q54 refusal retained a pending result");
            survivor.reset();
        } else {
            auto replies = evaluate();
            require(entered == 3 && !norm_owner.owner_before(replies[0]) && !replies[0].owner_before(norm_owner) &&
                        !final_owner.owner_before(replies[1]) && !replies[1].owner_before(final_owner) &&
                        skip_owner.expired() && update_owner.expired(), "Q54 did not commit the complete pair");
            retirement.require_retired();
            retirement.track_replies(replies);
            expect_refusal(context, "Q54 previous reply pair is live", [&] { retirement.require_retired(); });
            replies[0].reset();
            expect_refusal(context, "Q54 previous reply pair is live", [&] { retirement.require_retired(); });
        }
        retirement.require_retired();
        expect_refusal(context, "Q54 tail needs the sole residual owner", evaluate);
    };
    run(binding, Fault::None, nullptr);
    run(binding, Fault::Alias, "Q54 tail needs the sole residual owner");
    run(binding, Fault::Rms, "injected Q54 RMS failure");
    run(binding, Fault::RetainedOriginal, "Q54 tail RMS kept the original alive");
    run(binding, Fault::BadNorm, "continuation ciphertext differs from its scheduled CKKS state");
    run(binding, Fault::Delta, "injected Q54 MLP failure");
    run(binding, Fault::BadDelta, "continuation ciphertext differs from its scheduled CKKS state");
    run(binding, Fault::Add, "injected Q54 final add failure");
    run(binding, Fault::BadFinal, "continuation ciphertext differs from its scheduled CKKS state");
    run(q54_binding(q54_generated_plan_digest, epoch, 2, Q54Custody::Kind::Residual), Fault::None,
        "Q54 tail phase or epoch differs");
    run(q54_binding(q54_generated_plan_digest, std::string(32, 'b'), 1, Q54Custody::Kind::Residual), Fault::None,
        "Q54 tail phase or epoch differs");
    auto wrong = binding;
    wrong.plan[0] ^= 1;
    run(wrong, Fault::None, "Q54 custody binding differs");
}

void check_generated_q54_reply_retirement(const CryptoContext<DCRTPoly>& context) {
    using namespace pllm::openfhe;
    const std::string epoch(32, 'a');
    RecordDigest session{};
    session.front() = 1;
    const auto transcript = q54_reply_transcript(context, session, epoch);
    require(transcript.bytes() == (72ULL << 20) + 48, "Q54 reply spool quote differs");
    const auto fresh = q54_reply_transcript(context, session, epoch, true);
    require(fresh.bytes() == transcript.bytes() && fresh.root() != transcript.root(),
            "fresh-tail reply did not preserve geometry and split its transcript");
    auto replay_session = session;
    replay_session.back() ^= 1;
    require(fresh.root() != q54_reply_transcript(context, replay_session, epoch, true).root(),
            "fresh-tail reply accepted a different session");
    const auto sealed_admission = q54_admission_binding();
    auto fresh_admission = q54_admission_binding(true);
    require(fresh_admission.front() == '\x02' && fresh_admission.size() + 12 == sealed_admission.size(),
             "wrong fresh-tail admission selector or tower schedule");
    const auto diagnostic_admission = q54_admission_binding(true, true);
    require(diagnostic_admission.front() == '\x03' && diagnostic_admission.substr(1) == fresh_admission.substr(1),
             "wrong diagnostic admission selector or schedule");
    fresh_admission.append(32, 'c');
    std::istringstream wrong_mode(std::string(1, q54_fresh_epoch.admit) + fresh_admission);
    expect_refusal(context, "generated Q54 fresh tail evaluator binding mismatch",
                   [&] { q54_fresh_epoch.read_admission(wrong_mode, diagnostic_admission); });
    const auto balanced_admission = q54_admission_binding(true, true, true);
    require(balanced_admission.front() == '\x04' && balanced_admission.substr(1) == diagnostic_admission.substr(1),
            "wrong balanced MLP selector or schedule");
    for (const auto& other : {fresh_admission, diagnostic_admission + std::string(32, 'c')}) {
        std::istringstream wrong_balance(std::string(1, q54_fresh_epoch.admit) + other);
        expect_refusal(context, "generated Q54 fresh tail evaluator binding mismatch",
                       [&] { q54_fresh_epoch.read_admission(wrong_balance, balanced_admission); });
    }
    std::istringstream wrong_default(std::string(1, q54_fresh_epoch.admit) + balanced_admission + std::string(32, 'c'));
    expect_refusal(context, "generated Q54 fresh tail evaluator binding mismatch",
                   [&] { q54_fresh_epoch.read_admission(wrong_default, diagnostic_admission); });
    const auto balanced_session = q54_fresh_epoch.confirmation(balanced_admission, epoch);
    const auto diagnostic_session = q54_fresh_epoch.confirmation(diagnostic_admission, epoch);
    require(q54_reply_transcript(context, balanced_session, epoch, true).root() !=
                q54_reply_transcript(context, diagnostic_session, epoch, true).root(),
            "balanced MLP did not bind private replies");
    std::istringstream invalid_plan(std::string(q54_fresh_plan_bytes, '\0'));
    expect_refusal(context, "generated Q54 provider plan pin differs",
                   [&] { read_generated_q54_plan(invalid_plan, context, true, true); });
    std::istringstream stale(std::string(1, q54_fresh_epoch.admit) + sealed_admission);
    expect_refusal(context, "generated Q54 fresh tail evaluator binding mismatch",
                   [&] { q54_fresh_epoch.read_admission(stale, q54_admission_binding(true)); });
    require(q54_epoch.confirmation(fresh_admission, epoch) != q54_fresh_epoch.confirmation(fresh_admission, epoch),
            "fresh-tail epoch lacks domain separation");

    const auto operand_digest = [&](Q54RequestOperand role, uint64_t word) {
        auto skip = synthetic_q54_operand(context, epoch, 20);
        skip->GetElements().front().GetAllElements().front()[0] = NativeInteger(word);
        std::stringstream wire(std::ios::in | std::ios::out | std::ios::binary);
        const auto written = write_q54_request_operand(wire, context, epoch, 0, role, skip);
        skip.reset();
        RecordDigest verified{};
        auto decoded = read_q54_request_operand(wire, context, epoch, 0, role, &verified);
        require_end_of_key_stream(wire);
        require(written == verified, "Q54 request transcript did not bind verified frame");
        return verified;
    };
    const auto skip = Q54RequestOperand::Skip;
    const auto residual = Q54RequestOperand::FreshResidual;
    const auto input = bind_q54_reply_inputs(session, operand_digest(skip, 0));
    require(input != bind_q54_reply_inputs(session, operand_digest(skip, 1)), "changed Q54 ciphertext replayed input digest");
    const auto fresh_input = operand_digest(residual, 0);
    require(fresh_input != operand_digest(skip, 0) && fresh_input != operand_digest(residual, 1),
            "fresh-tail ciphertext replayed the input digest");

    GeneratedQ54ReplyPair replies{synthetic_q54_operand(context, epoch, 10),
                                  synthetic_q54_operand(context, epoch, 2)};
    GeneratedQ54TailRetirement retirement;
    retirement.track_replies(replies);
    ReplySpool spool(transcript);
    retire_q54_reply_pair(spool, context, epoch, 0, input, std::move(replies));
    retirement.require_retired();

    GeneratedQ54ReplyPair swapped{synthetic_q54_operand(context, epoch, 2),
                                   synthetic_q54_operand(context, epoch, 10)};
    retirement.track_replies(swapped);
    expect_refusal(context, "continuation ciphertext differs from its scheduled CKKS state", [&] {
        retire_q54_reply_pair(spool, context, epoch, 1, input, std::move(swapped));
    });
    retirement.require_retired();
    check_private_reply_spool({ciphertext_basis(context, 2), ciphertext_basis(context, 1)});
}

void check_generated_q54_endpoint_boundaries(const CryptoContext<DCRTPoly>& context) {
    using namespace pllm::openfhe;
    const ReplyTranscript transcript("no-key endpoint fixture", std::string(32, 'a'),
                                     {ciphertext_basis(context, 2), ciphertext_basis(context, 1)});
    const ReplyTranscript::Inputs inputs{};
    auto writer = transcript;
    std::ostringstream wire;
    for (uint32_t index = 0; index < ReplyTranscript::count; ++index) {
        writer.write(wire, index, inputs[index / 2], [&](std::ostream& frame, uint32_t frame_index) {
            const std::array<char, 4096> bytes{};
            for (auto left = writer.frame_bytes(frame_index); left;) {
                const auto size = std::min<uint64_t>(left, bytes.size());
                frame.write(bytes.data(), size);
                left -= size;
            }
        });
    }
    writer.write_commit(wire);
    const auto committed = std::move(wire).str();
    for (const auto fault : {"", "replay", "trailing", "close", "nonfinite", "short slots"}) {
        const std::string failure(fault);
        std::istringstream reply(failure == "trailing" ? committed + 'x' : committed);
        unsigned decoded = 0;
        bool closed = false;
        StagedQ54Result result;
        const auto stage = [&] {
            const auto expected = failure == "replay"
                ? ReplyTranscript("fresh no-key endpoint session", std::string(32, 'a'),
                                  {ciphertext_basis(context, 2), ciphertext_basis(context, 1)})
                : transcript;
            result = stage_generated_q54_reply(reply, expected, inputs, [&] {
                require(reply.eof() && !reply.bad(), "Q54 endpoint closed before verified EOF");
                require(failure != "close", "injected Q54 reply close fault");
                closed = true;
            }, [&](std::istream& frame, uint32_t index) {
                require(closed && index == decoded++, "Q54 endpoint decoded before close or out of order");
                frame.ignore(transcript.frame_bytes(index));
                const bool last = index + 1 == ReplyTranscript::count;
                std::vector<double> slots(refresh_slots - (last && failure == "short slots"), index);
                if (last && failure == "nonfinite") {
                    slots.back() = std::numeric_limits<double>::infinity();
                }
                return slots;
            });
        };
        if (failure.empty()) {
            stage();
            require(result.size() == 24576 && result.front() == 0 && result.back() == 5,
                    "wrong Q54 staged endpoint output");
        } else {
            const auto diagnostic = failure == "replay" ? "private reply commit mismatch"
                : failure == "trailing" ? "evaluation key record did not end at the expected length"
                : failure == "close" ? "injected Q54 reply close fault"
                : failure == "nonfinite" ? "nonfinite generated Q54 reply slot" : "wrong generated Q54 reply slot count";
            expect_refusal(context, diagnostic, stage);
            require(result.empty() && decoded == (closed ? ReplyTranscript::count : 0),
                    "Q54 endpoint refusal leaked staged slots");
        }
    }
    int fds[2];
    require(pipe(fds) == 0, "could not open no-key Q54 endpoint pipe");
    OwnedProbeFd input(fds[0]), output(fds[1]);
    GeneratedQ54Output send(output.get());
    send.stream().put('x');
    send.finish();
    require(fcntl(output.get(), F_GETFD) >= 0, "Q54 stream closed borrowed descriptor");
    output.close_checked("could not close no-key Q54 writer");
    PipeInputBuffer buffer(input.get());
    std::istream request(&buffer);
    require(request.get() == 'x', "Q54 endpoint close did not flush");
    require_end_of_key_stream(request);
    input.close_checked("could not close no-key Q54 endpoint pipe");

    require(pipe(fds) == 0, "could not open no-key Q54 abort pipe");
    std::istringstream short_fixture;
    expect_refusal(context, "generated Q54 client fixture pin differs", [&] {
        OwnedProbeFd receive(fds[0]), request_send(fds[1]);
        generated_q54_client(short_fixture, request_send, receive);
    });
    require(fcntl(fds[0], F_GETFD) == -1 && errno == EBADF &&
                fcntl(fds[1], F_GETFD) == -1 && errno == EBADF,
            "generated Q54 fixture refusal left transport descriptors open");

    StagedQ54Result staged(24576, -1.5);
    std::ostringstream result;
    write_generated_q54_slots(result, staged);
    const auto bytes = result.str();
    require(bytes.size() == 196608, "wrong generated Q54 output length");
    for (std::size_t offset = 0; offset < bytes.size(); offset += 8) {
        require(bytes.compare(offset, 8, "\0\0\0\0\0\0\xf8\xbf", 8) == 0, "wrong generated Q54 LE slot");
    }
    std::ostringstream rejected;
    staged.back() = std::numeric_limits<double>::quiet_NaN();
    expect_refusal(context, "invalid staged generated Q54 slots", [&] { write_generated_q54_slots(rejected, staged); });
    staged.pop_back();
    expect_refusal(context, "invalid staged generated Q54 slots", [&] { write_generated_q54_slots(rejected, staged); });
    require(rejected.str().empty(), "Q54 invalid staging wrote a slot");
}

#ifdef __APPLE__
void check_generated_q54_descriptor_boundaries(const CryptoContext<DCRTPoly>& context) {
    int fds[2], other[2];
    require(pipe(fds) == 0, "could not open first Q54 descriptor fixture");
    OwnedProbeFd read_end(fds[0]), write_end(fds[1]);
    require(pipe(other) == 0, "could not open second Q54 descriptor fixture");
    OwnedProbeFd other_read(other[0]), other_write(other[1]);
    const OwnedProbeFd alias(dup(fds[0]));
    require(alias.get() >= 3, "could not duplicate Q54 fixture descriptor");
    require_generated_q54_pipes(std::array{fds[0], other[1]}, std::array{O_RDONLY, O_WRONLY});
    expect_refusal(context, "invalid generated Q54 owned descriptors", [&] {
        require_generated_q54_owned_fds(std::array{fds[0], fds[0]});
    });
    expect_refusal(context, "aliased generated Q54 pipes", [&] {
        require_generated_q54_pipes(std::array{fds[0], alias.get()}, std::array{O_RDONLY, O_RDONLY});
    });
    expect_refusal(context, "aliased generated Q54 pipes", [&] {
        require_generated_q54_pipes(std::array{fds[0], fds[1]}, std::array{O_RDONLY, O_WRONLY});
    });
    expect_refusal(context, "wrong generated Q54 descriptor type or access mode", [&] {
        require_generated_q54_pipes(std::array{other[0]}, std::array{O_WRONLY});
    });
    require(fcntl(other[0], F_SETFL, O_NONBLOCK) == 0, "could not set nonblocking fixture");
    expect_refusal(context, "wrong generated Q54 descriptor type or access mode", [&] {
        require_generated_q54_pipes(std::array{other[0]}, std::array{O_RDONLY});
    });
    expect_refusal(context, "wrong generated Q54 descriptor type or access mode", [&] {
        require_generated_q54_plan_fd(other[0], false);
    });
    // Sparse placeholder: this boundary checks only descriptor shape, not plan contents.
    char name[] = "pllm-q54-plan.XXXXXX";
    const OwnedProbeFd writer(mkstemp(name));
    require(writer.get() >= 0, "could not create Q54 plan descriptor fixture");
    const OwnedProbeFd reader(open(name, O_RDONLY));
    require(unlink(name) == 0 && reader.get() >= 0, "could not open and unlink Q54 plan descriptor fixture");
    for (const bool fresh_tail : {false, true}) {
        const off_t length = fresh_tail ? 3640120 : 107584483;
        require(ftruncate(writer.get(), length) == 0, "could not size Q54 plan descriptor fixture");
        require_generated_q54_plan_fd(reader.get(), fresh_tail);
        expect_refusal(context, "invalid generated Q54 provider plan length or offset", [&] {
            require_generated_q54_plan_fd(reader.get(), !fresh_tail);
        });
        require(lseek(reader.get(), 1, SEEK_SET) == 1, "could not move Q54 plan descriptor offset");
        expect_refusal(context, "invalid generated Q54 provider plan length or offset", [&] {
            require_generated_q54_plan_fd(reader.get(), fresh_tail);
        });
        require(lseek(reader.get(), 0, SEEK_SET) == 0, "could not rewind Q54 plan descriptor fixture");
    }
    other_read.close_checked("could not close Q54 descriptor fixture reader");
    GeneratedQ54Output broken(other_write.get());
    broken.stream().put('x');
    expect_refusal(context, "could not flush generated Q54 output pipe", [&] { broken.finish(); });
    require(fcntl(other_write.get(), F_GETFD) >= 0, "Q54 flush failure closed borrowed FD");
}
#endif

// A preloaded, closed writer makes every malformed/truncated case bounded.
class AdmissionPipe {
public:
    explicit AdmissionPipe(const std::string& bytes) {
        require(bytes.size() <= 512, "oversized Q54 fake pipe");
        int fds[2];
        require(pipe(fds) == 0, "cannot create Q54 fake pipe");
        const auto wrote = write(fds[1], bytes.data(), bytes.size());
        close(fds[1]);
        if (wrote != static_cast<ssize_t>(bytes.size())) {
            close(fds[0]);
            throw std::runtime_error("cannot fill Q54 fake pipe");
        }
        fd = fds[0];
    }
    AdmissionPipe(const AdmissionPipe&) = delete;
    ~AdmissionPipe() { close(fd); }

    void expect_remaining(const std::string& expected) const {
        std::string bytes(expected.size(), '\0');
        char extra;
        require(pllm::openfhe::read_pipe_exact(fd, bytes.data(), bytes.size()) && bytes == expected &&
                    pllm::openfhe::read_pipe_some(fd, &extra, 1) == 0, "Q54 fake pipe boundary differs");
    }

    int fd;
};

void check_generated_q54_epoch(const CryptoContext<DCRTPoly>& context) {
    constexpr char golden[] =
        "\x01"
        "0b079e8b008ff3a3289c922c165916d94560c9c18ce4a927d5e26e9f288aac9e"
        "ca44d0ca9cafeda3534c892b443357d6c311cab241dd7d460958f3e89e56d53c"
        "\x11\x00\x00\x10\x3c\x00\x2a\x00\x02\x00\x4a\x00\x80\x00"
        "\x00\x00\x04\x00\x04\x00\x00\x00\x00\x00\x01\x00\x02\x00\x03\x00"
        "\x01\x00\x01\x00\x05\x00\x04\x00\x04\x00"
        "\x02\x00\x01\x00\x06\x00\x05\x00\x05\x00"
        "\x36\x00\x2d\x00\x2c\x00\x2b\x00\x18\x00\x15\x00\x14\x00\x0a\x00\x02\x00";
    const auto binding = q54_admission_binding();
    require(binding == std::string(golden, sizeof(golden) - 1), "Q54 admission golden bytes differ");
    std::string challenge;
    for (std::size_t i = 0; i < GeneratedEpoch::challenge_bytes; ++i) {
        challenge.push_back(static_cast<char>(i));
    }
    const std::string tag(32, 'a'), other_tag(32, 'b');
    const auto admission = binding + challenge;
    const std::string admit = char(121) + admission;
    const std::string ack = "\x78" "e5f484c887ecc731053bd9e2c54e790022739f88fd4d81811b615033ae377898";
    const std::string payload = "untouched key payload";
    const std::string key_id("\x81\x50\x03\0\0\0\0\0", 8);
    const auto header = key_id + tag;
    require(header.size() == 40, "Q54 first header length differs");
    {
        AdmissionPipe request(admission + tag + header + payload);
        std::ostringstream reply;
        const auto evaluator = q54_epoch.confirm_evaluator(admission, request.fd, reply);
        require(evaluator.tag == tag && reply.str() == admit + ack, "Q54 evaluator golden handshake differs");
        request.expect_remaining(header + payload);
        AdmissionPipe response(reply.str() + "next");
        std::ostringstream echo;
        const auto received = q54_epoch.read_admission(response.fd, binding);
        const auto session = q54_epoch.bind_client(echo, response.fd, received, tag);
        require(echo.str() == admission + tag && session == evaluator.session &&
                    digest_hex(session) == ack.substr(1), "Q54 client golden handshake differs");
        response.expect_remaining("next");
    }
    {
        // Independently pinned Q53 composed-gain reply uses the same codec.
        const auto legacy_admission = composed_gain(3).binding() + challenge;
        const std::string legacy_ack = "\x7a" "bfb5c2676475aaa4323c70e5717d2264405402472e89a3b26d12c6c60da76234";
        AdmissionPipe request(legacy_admission + tag);
        std::ostringstream reply;
        composed_gain_epoch.confirm_evaluator(legacy_admission, request.fd, reply);
        require(reply.str() == char(123) + legacy_admission + legacy_ack, "Q53 ACK bytes changed");
    }
    for (std::size_t i = 0; i < binding.size(); ++i) {
        auto changed = admit;
        changed[1 + i] ^= 0x01;
        AdmissionPipe reply(changed);
        expect_refusal(context, "generated Q54 evaluator binding mismatch",
                       [&] { q54_epoch.read_admission(reply.fd, binding); });
        reply.expect_remaining(i == 0 ? changed.substr(2) : "");
    }
    for (const auto& changed : {char(123) + admission, admit.substr(0, admit.size() - 1)}) {
        AdmissionPipe reply(changed);
        expect_refusal(context, "generated Q54 evaluator binding mismatch",
                       [&] { q54_epoch.read_admission(reply.fd, binding); });
    }
    for (const auto index : {std::size_t{0}, std::size_t{1}, admission.size() - 1}) {
        auto changed = admission;
        changed[index] ^= 1;
        AdmissionPipe request(changed + tag + header + payload);
        std::ostringstream reply;
        expect_refusal(context, "generated Q54 client binding mismatch",
                       [&] { q54_epoch.confirm_evaluator(admission, request.fd, reply); });
        require(reply.str() == admit, "Q54 evaluator acknowledged invalid echo");
        request.expect_remaining(index == 0 ? changed.substr(1) + tag + header + payload : tag + header + payload);
    }
    for (const auto& bad_tag : {std::string(32, 'A'), tag.substr(1)}) {
        AdmissionPipe request(admission + bad_tag);
        std::ostringstream reply;
        expect_refusal(context, "invalid generated Q54 key epoch",
                       [&] { q54_epoch.confirm_evaluator(admission, request.fd, reply); });
        require(reply.str() == admit, "Q54 evaluator acknowledged invalid tag");
    }
    auto bad_ack = ack, bad_challenge = admission;
    bad_ack.back() ^= 1;
    bad_challenge.back() ^= 1;
    const auto refuse_ack = [&](const std::string& frame, const std::string& sent, const std::string& epoch) {
        AdmissionPipe reply(frame);
        std::ostringstream request;
        expect_refusal(context, "generated Q54 evaluator did not confirm the key epoch binding", [&] {
            q54_epoch.bind_client(request, reply.fd, sent, epoch);
            request << header << payload;  // Prospective key writer, reached only after ACK.
        });
        require(request.str() == sent + epoch, "Q54 client wrote keys before the verified ACK");
    };
    refuse_ack(bad_ack, admission, tag);
    refuse_ack(ack.substr(0, ack.size() - 1), admission, tag);
    refuse_ack(char(122) + ack.substr(1), admission, tag);
    refuse_ack(ack, bad_challenge, tag);
    refuse_ack(ack, admission, other_tag);
    {
        AdmissionPipe reply(ack);
        std::ostringstream request;
        expect_refusal(context, "invalid generated Q54 key epoch",
                       [&] { q54_epoch.bind_client(request, reply.fd, admission, std::string(32, 'A')); });
        require(request.str().empty(), "Q54 client echoed an invalid tag");
        reply.expect_remaining(ack);
    }

    // Exercise the actual prebound spool. A changed epoch stops at byte
    // 40; a wrong identity stops at byte 8. Neither reaches coefficients.
    const auto refuse_header = [&](const std::string& bytes, const char* error, const std::string& remaining) {
        AdmissionPipe pipe(admission + tag + bytes);
        pllm::openfhe::PipeInputBuffer buffer(pipe.fd);
        std::istream request(&buffer);
        std::ostringstream response;
        const auto bound = q54_epoch.confirm_evaluator(admission, request, response);
        require(bound.tag == tag && response.str() == admit + ack, "Q54 stream handshake differs before key header");
        expect_refusal(context, error, [&] {
            pllm::openfhe::KeySpool spool(request, context, {217217}, bound.tag);
        });
        pipe.expect_remaining(remaining);
    };
    auto wrong_id = key_id;
    wrong_id[0] ^= 1;
    const auto identity_error = "wrong, duplicate or truncated evaluation key identity";
    refuse_header(wrong_id + tag + payload, identity_error, tag + payload);
    refuse_header(header.substr(0, 39), identity_error, "");
    refuse_header(key_id + other_tag + payload, "evaluation key epoch changed", payload);
}

void check_generated_q54_fixture(GeneratedQ54ClientFixture fixture, const CryptoContext<DCRTPoly>& context) {
    static_assert(!std::is_copy_constructible_v<GeneratedQ54ClientFixture>);
    static_assert(std::is_move_constructible_v<GeneratedQ54ClientFixture>);
    uint32_t next = 0;
    std::array<pllm::openfhe::RecordDigest, 6> written{};
    const auto consume = [&](uint32_t phase, Q54RequestOperand role, const std::vector<double>& slots) {
        require(next == 2 * phase + static_cast<uint32_t>(role) && slots.size() == refresh_slots,
                "wrong verified Q54 fixture order");
        std::ostringstream record(std::ios::binary);
        for (const auto slot : slots) {
            require(std::isfinite(slot), "non-finite verified Q54 fixture value");
            write_f64(record, slot);
        }
        written[next] = generated_digest_bytes(record.str());
        return written[next++];
    };
    const auto inputs = consume_generated_q54_fixture(std::move(fixture), consume);
    require(next == written.size(), "wrong verified Q54 fixture count");
    for (uint32_t phase = 0; phase < inputs.size(); ++phase) {
        require(inputs[phase] == pllm::openfhe::bind_q54_reply_inputs(written[2 * phase], written[2 * phase + 1]),
                "wrong verified Q54 fixture input digest order");
    }
    expect_refusal(context, "generated Q54 client fixture already spent",
                   [&] { consume_generated_q54_fixture(std::move(fixture), consume); });
}

// Standalone parser admission only. No role selector, key ingress or result writer.
constexpr GeneratedEpoch q54_delayed_epoch{121, 120, 1, "pllm-openfhe-generated-q54-delayed-value-epoch-v1:",
                                            "generated Q54 delayed value"};
constexpr char q54_delayed_selector = '\x08';

std::string q54_delayed_parser_admission_prefix() {
    auto bytes = q54_admission_binding(false, true, false, false, true);
    bytes.front() = q54_delayed_selector;
    return bytes;
}

constexpr GeneratedEpoch q54_reordered_epoch{121, 120, 1, "pllm-openfhe-generated-q54-reordered-value-epoch-v1:",
                                              "generated Q54 reordered value"};
constexpr char q54_reordered_selector = '\x09';
constexpr uint64_t q54_delayed_prime = 4398239711233;
constexpr double q54_delayed_a24 = 0x1.0002d99f18ca4p+42, q54_delayed_a23 = 0x1.0002d23e318afp+42;
constexpr uint32_t q54_delayed_peak = 402;
constexpr uint64_t q54_delayed_estimate = 7907067180, q54_delayed_cap = 8ULL << 30;
constexpr uint16_t q54_delayed_rotation_scratch = 308, q54_delayed_product_scratch = 390, q54_delayed_scratch_cap = 416;
static_assert(q54_delayed_estimate < q54_delayed_cap && q54_delayed_rotation_scratch <= q54_delayed_scratch_cap &&
              q54_delayed_product_scratch <= q54_delayed_scratch_cap);

enum class DelayedAction : uint16_t { Product, Rotate, Add, Drop, Rejoin };

struct DelayedEvent {
    DelayedAction action;
    uint16_t ssa, substep, index, towers, level, components, degree;
    double scale;
};

std::vector<DelayedEvent> q54_delayed_trace(const PackedPlan& attention, const CryptoContext<DCRTPoly>& context) {
    check_generated_q54_value_suffix(attention);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto a24 = nominal_scale(context, 30), a23 = nominal_scale(context, 31);
    require(a24 == q54_delayed_a24 && a23 == q54_delayed_a23 &&
                params->GetModReduceFactor(23) == static_cast<double>(q54_delayed_prime),
            "wrong Q54 delayed value context scale or prime");
    const auto product = a24 * a24;
    const auto reduced = product / params->GetModReduceFactor(23);
    std::vector<DelayedEvent> trace;
    for (uint16_t ssa = 126; ssa <= 133; ++ssa) {
        const auto& step = attention.steps[ssa - 3];
        const auto action = step.op == PackedOp::Multiply ? DelayedAction::Product
            : step.op == PackedOp::Rotate ? DelayedAction::Rotate : DelayedAction::Add;
        const uint16_t count = step.op == PackedOp::Rotate ? step.rhs / 4 : 1;
        const auto index = step.op == PackedOp::Rotate ? context->FindAutomorphismIndex(step.rhs / count) : 0;
        require(index == 0 || index == q54_parity_index, "wrong Q54 delayed value automorphism");
        for (uint16_t substep = 0; substep < count; ++substep) {
            trace.push_back({action, ssa, substep, static_cast<uint16_t>(index), 24, 30, 2, 2, product});
        }
    }
    trace.push_back({DelayedAction::Drop, 133, 0, 0, 23, 31, 2, 1, reduced});
    trace.push_back({DelayedAction::Rejoin, 134, 0, 0, 23, 31, 2, 1, a23});
    return trace;
}

void check_q54_delayed_trace(const std::vector<DelayedEvent>& trace) {
    using Action = DelayedAction;
    using Site = std::tuple<Action, uint16_t, uint16_t>;
    constexpr std::array<Site, 13> sites{{
        {Action::Product, 126, 0}, {Action::Rotate, 127, 0}, {Action::Add, 128, 0},
        {Action::Rotate, 129, 0}, {Action::Rotate, 130, 0}, {Action::Add, 131, 0},
        {Action::Rotate, 132, 0}, {Action::Rotate, 132, 1}, {Action::Rotate, 132, 2},
        {Action::Rotate, 132, 3}, {Action::Add, 133, 0}, {Action::Drop, 133, 0}, {Action::Rejoin, 134, 0},
    }};
    require(trace.size() == sites.size(), "wrong Q54 delayed value event count");
    for (std::size_t i = 0; i < sites.size(); ++i) {
        const auto& event = trace[i];
        require(Site{event.action, event.ssa, event.substep} == sites[i],
                "wrong Q54 delayed value event order");
        const bool q23 = i >= sites.size() - 2;
        require(event.index == (event.action == Action::Rotate ? 625 : 0) &&
                    event.towers == (q23 ? 23 : 24) && event.level == (q23 ? 31 : 30) &&
                    event.components == 2 && event.degree == (q23 ? 1 : 2),
                "wrong Q54 delayed value state");
        if (event.action == Action::Drop) {
            require(event.scale == q54_delayed_a24 * q54_delayed_a24 / q54_delayed_prime &&
                        std::abs(event.scale / q54_delayed_a23 - 1) < 1e-12,
                    "wrong Q54 delayed value rescale drift");
        } else {
            require(event.scale == (q23 ? q54_delayed_a23 : q54_delayed_a24 * q54_delayed_a24),
                    "wrong Q54 delayed value scale");
        }
    }
}

void admit_q54_delayed_liveness(const PackedPlan& attention, std::initializer_list<uint16_t> held_inputs = {}) {
    // Conservatively charge raw SSA 133 at Q24 until its last use, even though
    // the post-add drop returns it to Q23. The physical scratch quote is separate.
    auto logical = attention;
    std::vector<uint32_t> towers{q54_block.score_towers(), q54_block.score_towers(), q54_block.value_towers()};
    for (std::size_t i = 0; i < logical.steps.size(); ++i) {
        auto& step = logical.steps[i];
        if (i >= 123 && i <= 130) {
            step.towers = 24;
        }
        towers.push_back(step.towers);
    }
    require(admit_packed_liveness(logical, towers, 3, 2, q54_block, UnaryMode::None, 0, 0, {136}, held_inputs)
                == q54_delayed_peak,
            "wrong Q54 delayed value peak");
}

void check_q54_delayed_basis(const std::string& q, const std::string& p,
                             const std::string& q24, const std::string& q23) {
    require(generated_digest(q + p) == q54_ordered_basis_digest &&
                q24 == q.substr(0, 24 * 16) && q23 == q.substr(0, 23 * 16),
            "wrong Q54 delayed value ordered basis");
}

using DropInteger = __int128;

// Signed integers are chosen before RNS encoding. Include residues on both
// sides of each nearest-division boundary, and multiples of retained primes
// so that reduction of the reference quotient exercises wrap.
auto q54_drop_coefficients(DropInteger d, uint64_t first_prime, uint64_t last_retained_prime) {
    const DropInteger h = d / 2;
    return std::array<DropInteger, 16>{
        1, h, h + 1, d - 1, d, d + 1, -h, -h - 1, -d, -d - 1,
        first_prime * d - 1, first_prime * d + h + 1,
        -DropInteger{last_retained_prime} * d - h, -DropInteger{last_retained_prime} * d - h - 1,
        (first_prime + last_retained_prime) * d - h - 1, -d + h,
    };
}

uint64_t q54_drop_word(DropInteger value, uint64_t modulus) {
    const auto reduced = value % modulus;
    return static_cast<uint64_t>(reduced < 0 ? reduced + modulus : reduced);
}

DropInteger q54_round_drop(DropInteger value, DropInteger d) {
    const auto magnitude = value < 0 ? -value : value;
    const auto quotient = (magnitude + d / 2) / d;
    return value < 0 ? -quotient : quotient;
}

void check_q54_drop_state(const Ciphertext<DCRTPoly>& fixture, const DelayedEvent& event) {
    require(fixture->GetLevel() == event.level && fixture->GetNoiseScaleDeg() == event.degree &&
                fixture->GetScalingFactor() == event.scale && fixture->GetElements().size() == event.components &&
                fixture->GetSlots() == refresh_slots && fixture->GetEncodingType() == CKKS_PACKED_ENCODING,
            "wrong Q54 delayed value public drop metadata");
    const auto basis = ciphertext_basis(fixture->GetCryptoContext(), event.towers);
    for (const auto& component : fixture->GetElements()) {
        require(component.GetRingDimension() == composed_ring && component.GetNumOfElements() == event.towers &&
                    component.GetFormat() == Format::EVALUATION &&
                    q54_basis_words(component.GetParams()->GetParams()) == q54_basis_words(basis->GetParams()),
                "wrong Q54 delayed value public drop basis");
        for (uint16_t tower = 0; tower < event.towers; ++tower) {
            const auto& limb = component.GetElementAtIndex(tower);
            require(limb.GetLength() == composed_ring && limb.GetFormat() == Format::EVALUATION &&
                        *limb.GetParams() == *basis->GetParams()[tower],
                    "wrong Q54 delayed value public drop limb");
        }
    }
}

using DropAddresses = std::vector<std::vector<std::uintptr_t>>;

DropAddresses q54_drop_addresses(const Ciphertext<DCRTPoly>& fixture) {
    DropAddresses addresses;
    for (const auto& component : fixture->GetElements()) {
        auto& row = addresses.emplace_back();
        for (const auto& limb : component.GetAllElements()) {
            row.push_back(reinterpret_cast<std::uintptr_t>(std::addressof(limb.GetValues()[0])));
        }
    }
    return addresses;
}

void check_q54_ssa3_survivors(const DropAddresses& before, const DropAddresses& after) {
    require(before.size() == 2 && after.size() == 2, "wrong Q54 SSA3 address shape");
    std::set<std::uintptr_t> distinct;
    for (std::size_t component = 0; component < before.size(); ++component) {
        const auto& input = before[component];
        const auto& output = after[component];
        require(input.size() == 43 && output.size() == 42, "wrong Q54 SSA3 address shape");
        for (const auto identity : input) {
            require(identity != 0 && distinct.insert(identity).second, "aliased Q54 SSA3 input backing");
        }
        require(std::equal(output.begin(), output.end(), input.begin()), "wrong Q54 SSA3 ordered survivors");
    }
}

void run_q54_public_drop(Ciphertext<DCRTPoly>& fixture, const DelayedEvent& before, const DelayedEvent& after,
                         uint64_t divisor, bool nonzero, bool check_ssa3_backing = false) {
    check_q54_drop_state(fixture, before);
    const auto context = fixture->GetCryptoContext();
    const auto basis = ciphertext_basis(context, before.towers);
    const auto coefficients = q54_drop_coefficients(divisor, basis->GetParams().front()->GetModulus().ConvertToInt(),
                                                    basis->GetParams()[after.towers - 1]->GetModulus().ConvertToInt());
    const auto input = [&](std::size_t component, std::size_t k) {
        return component == 0 ? coefficients[k] : -coefficients[coefficients.size() - 1 - k] + 2 * DropInteger{divisor};
    };
    // Only sixteen coefficients per component carry data, but every
    // coefficient of the full N=131072 ring is checked after the drop.
    constexpr uint32_t spacing = composed_ring / 16;
    if (nonzero) {
        require(OpenFHEParallelControls.GetNumThreads() == 1, "wrong Q54 public drop thread limit");
        for (std::size_t component = 0; component < fixture->GetElements().size(); ++component) {
            for (auto& limb : fixture->GetElements()[component].GetAllElements()) {
                // The existing operand constructor allocated zero vectors.
                // In either format they represent zero, so no inverse NTT is needed.
                limb.OverrideFormat(Format::COEFFICIENT);
                const auto modulus = limb.GetModulus().ConvertToInt();
                for (uint32_t k = 0; k < coefficients.size(); ++k) {
                    limb[(k + 1) * spacing - 1] = NativeInteger(q54_drop_word(input(component, k), modulus));
                }
                limb.SetFormat(Format::EVALUATION);
            }
        }
    }
    // Integer snapshots compare endpoint backing only; a matching address
    // does not establish continuous lifetime or measure transient allocation.
    const auto addresses = check_ssa3_backing ? q54_drop_addresses(fixture) : DropAddresses{};
    context->GetScheme()->ModReduceInternalInPlace(fixture, 1);
    check_q54_drop_state(fixture, after);
    if (check_ssa3_backing) {
        const auto survivors = q54_drop_addresses(fixture);
        check_q54_ssa3_survivors(addresses, survivors);
        auto wrong = survivors;
        wrong[0].back() = addresses[0].back();
        expect_refusal(context, "wrong Q54 SSA3 ordered survivors",
                       [&] { check_q54_ssa3_survivors(addresses, wrong); });
        wrong = survivors;
        std::swap(wrong[0].front(), wrong[1].front());
        expect_refusal(context, "wrong Q54 SSA3 ordered survivors",
                       [&] { check_q54_ssa3_survivors(addresses, wrong); });
        auto aliased = addresses;
        aliased[1].back() = aliased[0].back();
        expect_refusal(context, "aliased Q54 SSA3 input backing",
                       [&] { check_q54_ssa3_survivors(aliased, survivors); });
    }
    if (nonzero) {
        constexpr uint32_t slice_words = 512;
        static_assert(composed_ring % slice_words == 0);
        std::size_t checked_words = 0;
        for (std::size_t component = 0; component < fixture->GetElements().size(); ++component) {
            for (const auto& limb : fixture->GetElements()[component].GetAllElements()) {
                // Keep only one 1 MiB coefficient-basis copy at a time.
                auto actual = limb;
                actual.SetFormat(Format::COEFFICIENT);
                const auto modulus = limb.GetModulus().ConvertToInt();
                for (uint32_t offset = 0; offset < composed_ring; offset += slice_words) {
                    for (uint32_t i = offset; i < offset + slice_words; ++i) {
                        const auto expected = (i + 1) % spacing == 0
                            ? q54_drop_word(q54_round_drop(input(component, (i + 1) / spacing - 1), divisor), modulus) : 0;
                        const auto word = actual[i].ConvertToInt();
                        require(word < modulus && word == expected, "wrong Q54 public drop coefficient");
                        ++checked_words;
                    }
                }
            }
        }
        require(checked_words == std::size_t{after.components} * after.towers * composed_ring,
                "incomplete Q54 public drop coefficient census");
    }
}

void check_q54_delayed_public_drop(const CryptoContext<DCRTPoly>& context, const std::vector<DelayedEvent>& trace,
                                  bool nonzero = false) {
    auto fixture = synthetic_q54_operand(context, std::string(32, 'a'), 24);
    fixture->SetNoiseScaleDeg(2);
    fixture->SetScalingFactor(trace.front().scale);
    run_q54_public_drop(fixture, trace[10], trace[11], q54_delayed_prime, nonzero);
    fixture->SetScalingFactor(q54_delayed_a23);
    check_q54_drop_state(fixture, trace[12]);  // Q23 rejoin.
}

void check_q54_public_centered_drop(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 public centered drop requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    const auto trace = [&] {
        auto provider = open_fixture(plan_path);
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad(), "Q54 public centered drop provider did not consume exact EOF");
        return q54_delayed_trace(plan.attention.at(0), context);
    }();
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    check_q54_delayed_basis(q54_basis_words(params->GetElementParams()->GetParams()),
                            q54_basis_words(params->GetParamsP()->GetParams()),
                            q54_basis_words(params->GetParamsQlHybrid(24)->GetParams()),
                            q54_basis_words(params->GetParamsQlHybrid(23)->GetParams()));
    check_q54_delayed_trace(trace);
    check_q54_delayed_public_drop(context, trace, true);
    check_no_keys(context);
}

void check_q54_ssa3_step(const PackedStep& step) {
    require(step.op == PackedOp::Multiply && step.left == 0 && step.rhs == 1 &&
                step.towers == 42 && step.coefficients.empty(),
            "wrong generated Q54 SSA3 public drop step");
}

void check_q54_ssa3_public_drop(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 SSA3 public drop requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    static_assert(2 * 42 * composed_ring == 11010048);
    check_no_keys(context);
    {
        auto provider = open_fixture(plan_path);
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad(), "Q54 SSA3 public drop provider did not consume exact EOF");
        for (const auto& attention : plan.attention) {
            check_q54_ssa3_step(attention.steps.at(0));
        }
        auto wrong = plan.attention.at(0).steps.at(0);
        wrong.towers = 43;
        expect_refusal(context, "wrong generated Q54 SSA3 public drop step", [&] { check_q54_ssa3_step(wrong); });
        wrong.towers = 42;
        std::swap(wrong.left, wrong.rhs);
        expect_refusal(context, "wrong generated Q54 SSA3 public drop step", [&] { check_q54_ssa3_step(wrong); });
    }
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    const auto p = params->GetParamsP();
    require(q.size() == 54 && p && params->GetCompositeDegree() == 1 &&
                generated_digest(q54_basis_words(q) + q54_basis_words(p->GetParams())) == q54_ordered_basis_digest,
            "wrong Q54 SSA3 ordered context basis");
    constexpr uint16_t before_towers = 43, before_level = 11, after_towers = 42, after_level = 12;
    require(q54_block.score_towers() == before_towers, "wrong Q54 SSA3 scheduled input basis");
    // ckksrns-leveledshe.cpp:203 indexes by active basis size minus one, not level.
    const auto divisor = q[before_towers - 1]->GetModulus().ConvertToInt();
    const auto check_factor = [&](double factor) {
        require(factor == static_cast<double>(divisor), "wrong Q54 SSA3 divisor");
    };
    check_factor(params->GetModReduceFactor(before_towers - 1));
    expect_refusal(context, "wrong Q54 SSA3 divisor",
                   [&] { check_factor(params->GetModReduceFactor(before_level)); });
    const auto input_scale = nominal_scale(context, before_level);
    const auto product_scale = input_scale * input_scale;
    const auto reduced_scale = product_scale / static_cast<double>(divisor);
    require(std::abs(reduced_scale / nominal_scale(context, after_level) - 1) < 1e-12,
            "wrong Q54 SSA3 nominal scale drift");
    const DelayedEvent before{DelayedAction::Product, 3, 0, 0, before_towers, before_level, 2, 2, product_scale};
    const DelayedEvent after{DelayedAction::Drop, 3, 0, 0, after_towers, after_level, 2, 1, reduced_scale};
    auto fixture = synthetic_q54_operand(context, std::string(32, 'a'), before_towers);
    fixture->SetScalingFactor(product_scale);
    expect_refusal(context, "wrong Q54 delayed value public drop metadata",
                   [&] { check_q54_drop_state(fixture, before); });  // Degree one is not the raw product.
    fixture->SetNoiseScaleDeg(2);
    auto wrong_basis = before;
    wrong_basis.towers = after_towers;
    expect_refusal(context, "wrong Q54 delayed value public drop basis",
                   [&] { check_q54_drop_state(fixture, wrong_basis); });
    run_q54_public_drop(fixture, before, after, divisor, true, true);
    check_no_keys(context);
}

constexpr uint32_t q54_ssa15_index = 63489;  // +512, twice for logical +1024.
constexpr uint32_t q54_ssa15_q = 54, q54_ssa15_p = 20, q54_ssa15_digits = 2;
using Q54PublicRotationKeys = std::map<uint32_t, EvalKey<DCRTPoly>>;
using Q54RotationDigits = std::vector<DCRTPoly>;

void check_q54_ssa15_step(const PackedStep& step) {
    require(step.op == PackedOp::Rotate && step.left == 14 && step.rhs == 1024 &&
                step.towers == 42 && step.coefficients.empty(),
            "wrong generated Q54 SSA15 rotation step");
}

void check_q54_ssa15_basis(const DCRTPoly& poly, const CryptoParametersCKKSRNS& params,
                          uint32_t towers, bool extended) {
    const auto& q = params.GetElementParams()->GetParams();
    const auto& p = params.GetParamsP()->GetParams();
    const auto count = towers + (extended ? p.size() : 0);
    const auto& basis = poly.GetParams();
    require(basis && poly.GetFormat() == Format::EVALUATION && poly.GetNumOfElements() == count &&
                basis->GetParams().size() == count && poly.GetRingDimension() == composed_ring &&
                basis->GetCyclotomicOrder() == 2 * composed_ring,
            "wrong Q54 SSA15 polynomial shape");
    for (std::size_t t = 0; t < count; ++t) {
        const auto& expected = t < towers ? q.at(t) : p.at(t - towers);
        const auto& aggregate = basis->GetParams()[t];
        const auto& limb = poly.GetElementAtIndex(t);
        require(aggregate && *aggregate == *expected && limb.GetParams() && *limb.GetParams() == *expected &&
                    limb.GetFormat() == Format::EVALUATION && !limb.IsEmpty() && limb.GetLength() == composed_ring &&
                    limb.GetValues().GetModulus() == expected->GetModulus(),
                "wrong Q54 SSA15 ordered limb basis");
    }
}

// Nonzero evaluation words in disjoint ranges for each operand component,
// key side, digit and limb. No secret key or ciphertext generation.
uint64_t q54_ssa15_public_word(uint32_t stream, uint32_t tower, uint32_t index) {
    return 1 + (uint64_t{stream} * (q54_ssa15_q + q54_ssa15_p) + tower) * composed_ring + index;
}

void fill_q54_ssa15_public_poly(DCRTPoly& poly, uint32_t stream) {
    auto& limbs = poly.GetAllElements();
    for (uint32_t t = 0; t < limbs.size(); ++t) {
        auto& limb = limbs[t];
        require(q54_ssa15_public_word(stream, t, composed_ring - 1) < limb.GetModulus().ConvertToInt(),
                "noncanonical Q54 SSA15 public fixture");
        for (uint32_t i = 0; i < composed_ring; ++i)
            limb[i] = NativeInteger(q54_ssa15_public_word(stream, t, i));
    }
}

EvalKey<DCRTPoly> q54_public_hybrid_key(const CryptoContext<DCRTPoly>& context,
                                       const CryptoParametersCKKSRNS& params, const std::string& tag,
                                       uint32_t stream = 2) {
    auto key = std::make_shared<EvalKeyRelinImpl<DCRTPoly>>(context);
    key->SetKeyTag(tag);
    const auto make = [&](uint32_t first) {
        std::vector<DCRTPoly> polys;
        polys.reserve(q54_ssa15_digits);
        for (uint32_t digit = 0; digit < q54_ssa15_digits; ++digit) {
            polys.emplace_back(params.GetParamsQP(), Format::EVALUATION, true);
            fill_q54_ssa15_public_poly(polys.back(), first + digit);
        }
        return polys;
    };
    key->SetAVector(make(stream));
    key->SetBVector(make(stream + q54_ssa15_digits));
    return key;
}

Q54PublicRotationKeys q54_ssa15_public_keys(const CryptoContext<DCRTPoly>& context,
                                           const CryptoParametersCKKSRNS& params, const std::string& tag) {
    return {{q54_ssa15_index, q54_public_hybrid_key(context, params, tag)}};
}

const EvalKey<DCRTPoly>& check_q54_ssa15_key(const CryptoContext<DCRTPoly>& context,
                                            const CryptoParametersCKKSRNS& params,
                                            const Q54PublicRotationKeys& keys, const std::string& tag, uint32_t index,
                                            uint32_t towers, uint32_t p_offset) {
    require(index == q54_ssa15_index && keys.size() == 1 && keys.count(index) == 1, "wrong Q54 SSA15 index");
    const auto& key = keys.at(index);
    require(key && key->GetCryptoContext().get() == context.get() && key->GetKeyTag() == tag,
            "wrong Q54 SSA15 key context or tag");
    for (const auto* polys : {&key->GetAVector(), &key->GetBVector()}) {
        require(polys->size() == q54_ssa15_digits, "wrong Q54 SSA15 key digit shape");
        for (const auto& poly : *polys) {
            check_q54_ssa15_basis(poly, params, q54_ssa15_q, true);
            // EvalFastKeySwitchCoreExt reads Q at its active index, but
            // P at index + (54 - active Q), in both full-depth key vectors.
            const auto& full = poly.GetParams()->GetParams();
            const auto& p = params.GetParamsP()->GetParams();
            for (uint32_t i = 0; i < p.size(); ++i) {
                const auto mapped = towers + p_offset + i;
                require(mapped < full.size() && *full[mapped] == *p[i], "wrong Q54 SSA15 key P mapping");
            }
        }
    }
    return key;
}

void check_q54_ssa15_digits_retired(const std::weak_ptr<Q54RotationDigits>& digits) {
    require(digits.expired(), "Q54 SSA15 digits still live at rotation boundary");
}

void check_q54_ssa15_digit_owner(const std::shared_ptr<Q54RotationDigits>& digits,
                                 const std::weak_ptr<Q54RotationDigits>& previous) {
    require(digits && digits.use_count() == 1, "wrong Q54 SSA15 digit owner");
    require(digits.owner_before(previous) || previous.owner_before(digits), "Q54 SSA15 reused a previous digit owner");
}

#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
namespace alloc = q54_allocations;
using LimbIds = std::array<uint64_t, q54_ssa15_q + q54_ssa15_p>;

LimbIds q54_limb_ids(const DCRTPoly& poly, bool measured = true, uint64_t after = 0) {
    static_assert(composed_ring * sizeof(NativeInteger) == alloc::mib);
    LimbIds ids{};
    require(poly.GetNumOfElements() <= ids.size(), "Q54 allocation limb witness overflow");
    for (uint32_t i = 0; i < poly.GetNumOfElements(); ++i) {
        const auto& limb = poly.GetElementAtIndex(i);
        require(limb.GetLength() == composed_ring, "Q54 allocation witness limb length");
        ids[i] = alloc::limb_id(std::addressof(limb.GetValues()[0]), measured);
        require(ids[i] > after, "Q54 allocation generation out of order");
    }
    return ids;
}

std::array<LimbIds, 2> q54_endpoint_ids(ConstCiphertext<DCRTPoly>& value, bool measured = true, uint64_t after = 0) {
    require(value->GetElements().size() == 2, "Q54 allocation witness endpoint shape");
    return {q54_limb_ids(value->GetElements()[0], measured, after),
            q54_limb_ids(value->GetElements()[1], measured, after)};
}

template <typename... Parts>
void check_q54_live_limbs(const Parts&... parts) {
    // Exact cover of the active arm's coefficient allocations. Zeros are
    // unused witness slots; duplicate nonzero generations cannot cover a limb.
    std::array<uint64_t, 6 * (q54_ssa15_q + q54_ssa15_p)> ids{};
    std::size_t size = 0;
    const auto append = [&](const LimbIds& part) {
        for (const auto id : part) {
            if (id) {
                require(size < ids.size(), "Q54 allocation live witness overflow");
                ids[size++] = id;
            }
        }
    };
    (append(parts), ...);
    std::sort(ids.begin(), ids.begin() + size);
    require(alloc::covers_live_limbs(ids.data(), size),
            "Q54 allocation live limb witness has missing, aliased or unexpected backing");
}
#endif

struct Q54RotationDigitObserver : Q54SwitchObserver {
    explicit Q54RotationDigitObserver(std::weak_ptr<Q54RotationDigits>& previous) : previous_(previous) {
        check_q54_ssa15_digits_retired(previous_);
    }

    void digits(const std::shared_ptr<Q54RotationDigits>& digits) const {
        check_q54_ssa15_digit_owner(digits, previous_);
        previous_ = digits;
    }

    void retired(const std::vector<DCRTPoly>&) const {
        check_q54_ssa15_digits_retired(previous_);
    }

private:
    std::weak_ptr<Q54RotationDigits>& previous_;
};

#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
class Q54RotationAllocationObserver : public Q54RotationDigitObserver {
public:
    Q54RotationAllocationObserver(const Ciphertext<DCRTPoly>& source, bool carries,
                                  std::weak_ptr<Q54RotationDigits>& previous)
        : Q54RotationDigitObserver(previous), source_(source), carries_(carries),
          source_ids_(q54_endpoint_ids(source, carries)), carry_(carries ? source_ids_ : decltype(carry_){}),
          since_(alloc::event()) {
        check_q54_live_limbs(carry_[0], carry_[1]);
    }

    void digits(const std::shared_ptr<Q54RotationDigits>& digits) {
        Q54RotationDigitObserver::digits(digits);
        digit_ids_ = digit_ids(*digits, since_);
        check_q54_live_limbs(carry_[0], carry_[1], digit_ids_[0], digit_ids_[1]);
        phase(alloc::Phase::extended);
    }

    void extended(const std::vector<DCRTPoly>& digits, const std::vector<DCRTPoly>& ba) {
        require(digit_ids_ == digit_ids(digits), "Q54 allocation digits changed during extension");
        accum_ = {q54_limb_ids(ba[0], true, since_), q54_limb_ids(ba[1], true, since_)};
        check_q54_live_limbs(carry_[0], carry_[1], digit_ids_[0], digit_ids_[1], accum_[0], accum_[1]);
        phase(alloc::Phase::reset);
    }

    void retired(const std::vector<DCRTPoly>& ba) {
        Q54RotationDigitObserver::retired(ba);
        check_q54_live_limbs(carry_[0], carry_[1], accum_[0], accum_[1]);
        phase(alloc::Phase::add);
    }

    void added(const std::vector<DCRTPoly>& ba) {
        check_backing(ba);
        check_q54_live_limbs(carry_[0], carry_[1], accum_[0], accum_[1]);
        since_ = alloc::event();
    }

    void mapped(const std::vector<uint32_t>& map) {
        map_id_ = alloc::allocation_id(map.data(), composed_ring * sizeof(uint32_t), true);
        require(map_id_ > since_, "Q54 allocation map was born before C0 addition");
    }

    void transforming(std::size_t c) {
        phase(c == 0 ? alloc::Phase::transform0 : alloc::Phase::transform1);
    }

    void transformed(const std::vector<DCRTPoly>&, const DCRTPoly& transformed, std::size_t c) {
        transformed_ = q54_limb_ids(transformed, true, since_);
        check_q54_live_limbs(carry_[0], carry_[1], accum_[0], accum_[1], transformed_);
        phase(c == 0 ? alloc::Phase::down0 : alloc::Phase::down1);
    }

    void lowered(const std::vector<DCRTPoly>& ba, const DCRTPoly& transformed, const DCRTPoly& down, std::size_t c) {
        const auto down_ids = q54_limb_ids(down, true, since_);
        require(transformed_ == q54_limb_ids(transformed), "Q54 allocation transform backing changed before down move");
        check_backing(ba);
        check_q54_live_limbs(carry_[0], carry_[1], accum_[0], accum_[1], transformed_, down_ids);
        accum_[c] = down_ids;
    }

    void moved(const std::vector<DCRTPoly>& ba, std::size_t) const {
        check_backing(ba);
        check_q54_live_limbs(carry_[0], carry_[1], accum_[0], accum_[1]);
    }

    void packaging() {
        phase(alloc::Phase::output);
    }

    void output(const Ciphertext<DCRTPoly>& result, const std::vector<uint32_t>& map) const {
        require(accum_ == q54_endpoint_ids(result) && source_ids_ == q54_endpoint_ids(source_, carries_) &&
                    map_id_ == alloc::allocation_id(map.data(), composed_ring * sizeof(uint32_t), true),
                "Q54 allocation backing changed at output move");
    }

private:
    static std::array<LimbIds, 2> digit_ids(const std::vector<DCRTPoly>& digits, uint64_t since = 0) {
        std::array<LimbIds, 2> ids{};  // Unused slot is zero for Q24.
        for (std::size_t i = 0; i < digits.size(); ++i) {
            ids.at(i) = q54_limb_ids(digits[i], true, since);
        }
        return ids;
    }

    void phase(alloc::Phase next) {
        alloc::phase(next);
        since_ = alloc::event();
    }

    void check_backing(const std::vector<DCRTPoly>& ba) const {
        require(accum_[0] == q54_limb_ids(ba[0]) && accum_[1] == q54_limb_ids(ba[1]) &&
                    source_ids_ == q54_endpoint_ids(source_, carries_),
                "Q54 allocation switch backing changed");
    }

    const Ciphertext<DCRTPoly>& source_;
    bool carries_;
    std::array<LimbIds, 2> source_ids_, carry_, digit_ids_{}, accum_{};
    LimbIds transformed_{};
    uint64_t since_, map_id_ = 0;
};
#endif

void check_q54_ssa15_source(const Ciphertext<DCRTPoly>& source, const Ciphertext<DCRTPoly>& original,
                            const Ciphertext<DCRTPoly>& carry, uint32_t substep, uint32_t count) {
    require(substep < count, "wrong Q54 SSA15 physical step");
    require(original && original.use_count() == 1 &&
                (substep == 0 ? !carry : carry && carry != original && carry.use_count() == 1),
            "wrong Q54 SSA15 live carry");
    require(source == (substep == 0 ? original : carry), "wrong Q54 SSA15 physical source");
}

void check_q54_ssa15_words(const CryptoParametersCKKSRNS& params, uint32_t towers,
                          ConstCiphertext<DCRTPoly>& reference, ConstCiphertext<DCRTPoly>& candidate,
                          const char* mismatch = "Q54 SSA15 rotation word mismatch") {
    require_q54_parity_metadata(reference, candidate);
    std::size_t compared = 0;
    for (uint32_t c = 0; c < 2; ++c) {
        const auto& expected = reference->GetElements()[c];
        const auto& actual = candidate->GetElements()[c];
        check_q54_ssa15_basis(expected, params, towers, false);
        check_q54_ssa15_basis(actual, params, towers, false);
        for (uint32_t t = 0; t < towers; ++t) {
            const auto& a = expected.GetElementAtIndex(t);
            const auto& b = actual.GetElementAtIndex(t);
            for (uint32_t i = 0; i < composed_ring; ++i) {
                require(a[i] < a.GetModulus() && a[i] == b[i], mismatch);
                ++compared;
            }
        }
    }
    require(compared == std::size_t{2} * towers * composed_ring, "incomplete Q54 SSA15 output comparison");
}

void check_q54_split_product(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE) || defined(WITH_OPENMP)
    require(false, "the Q54 split product fixture requires the unreduced-noise serial build profile");
#endif
    static_assert(NATIVEINT == 64 && composed_ring == 131072 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    require(std::fegetround() == FE_TONEAREST && OpenFHEParallelControls.GetNumThreads() == 1,
            "wrong Q54 split product floating point or thread profile");
    check_no_keys(context);
    {
        auto provider = open_fixture(plan_path);
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad(), "Q54 split product provider did not consume exact EOF");
        check_generated_plan(plan, context);
        check_q54_bound_parameters(plan, context);
        check_q54_modeled_attention_scales(context);
        const auto check_edge = [](const PackedStep& step, uint16_t left, uint16_t right) {
            require(step.op == PackedOp::Multiply && step.left == left && step.rhs == right && step.coefficients.empty(),
                    "wrong Q54 split product fixture edge");
        };
        for (const auto& norm : plan.normalization) {
            check_edge(norm.steps.at(7 - 1), 6, 6);
            check_edge(norm.steps.at(56 - 1), 44, 46);
            require(Q54DelayedRms::towers(norm, 7) == 54 && Q54DelayedRms::towers(norm, 33) == 53 &&
                        Q54DelayedRms::towers(norm, 44) == 49 && Q54DelayedRms::towers(norm, 46) == 49 &&
                        Q54DelayedRms::towers(norm, 56) == 48,
                    "wrong Q54 split product RMS schedule");
        }
        for (const auto& attention : plan.attention) {
            const auto modeled = remap_q54_delayed_attention(attention, q54_reordered_attention_order(), true);
            check_edge(modeled.plan.steps.at(103 - 3), 101, 102);
            check_edge(modeled.plan.steps.at(126 - 3), 103, 2);
            const auto& weight = modeled.modeled.at(103 - 3);
            const auto& weight_end = modeled.modeled.at(110 - 3);
            const auto& fork = modeled.post_drops.at(110 - 3);
            const auto& value = modeled.modeled.at(126 - 3);
            require(weight.ssa == 103 && weight.left == Q54AttentionState{30, 1} &&
                        weight.right == Q54AttentionState{28, 1} && weight.raw == Q54AttentionState{28, 2} &&
                        weight_end.output == Q54AttentionState{27, 1} && fork.operand == 103 && fork.clone &&
                        value.ssa == 126 && value.left == Q54AttentionState{27, 1} &&
                        value.right == Q54AttentionState{24, 1} && value.raw == Q54AttentionState{24, 2} &&
                        modeled.modeled.at(133 - 3).output == Q54AttentionState{23, 1},
                    "wrong Q54 split product modeled attention schedule");
        }
    }  // Retire the parsed plan before making synthetic operands or key material.

    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const std::string tag(32, 'a');
    const auto key = q54_public_hybrid_key(context, *params, tag);
    // Stock explicit-key EvalMult receives the original operands in their
    // original order. Delayed sites compare the isolated product and its
    // scheduled divisor, without replaying the intervening graph.
    struct ProductSite {
        uint16_t left, right, left_q, right_q;
    };
    for (const auto& [lhs, rhs, left_q, right_q] : std::array<ProductSite, 5>{{
             {6, 6, 54, 54},       // RMS SSA7 same owner; divisor at SSA33.
             {44, 46, 49, 49},    // RMS SSA56 distinct owners.
             {101, 102, 30, 28},  // Attention SSA103 high-left; divisor at SSA110.
             {101, 102, 27, 28},  // Counterfactual high-right; one digit at Q27.
             {103, 2, 27, 24},    // Attention SSA126; divisor at SSA133.
         }}) {
        const auto make = [&](uint16_t ssa, uint16_t towers) {
            auto value = synthetic_q54_operand(context, tag, towers);
            for (uint32_t c = 0; c < 2; ++c)
                fill_q54_ssa15_public_poly(value->GetElements()[c], 6 + 2 * ssa + c);
            return value;
        };
        const auto left = make(lhs, left_q);
        const auto distinct = lhs == rhs ? Ciphertext<DCRTPoly>{} : make(rhs, right_q);
        const auto& right = distinct ? distinct : left;
        const auto left_meta = left->CloneEmpty();
        const auto right_meta = right->CloneEmpty();
        const auto left_addresses = q54_drop_addresses(left);
        const auto right_addresses = q54_drop_addresses(right);
        const auto q = std::min(left_q, right_q);
        const auto expected_scale = params->GetScalingFactorRealBig(54 - q);

        auto reference = context->GetScheme()->EvalMult(left, right, key);
        const bool align_right = left_q < right_q;
        Ciphertext<DCRTPoly> aligned;
        if (left_q != right_q) {
            aligned = align_q54_attention_operand(context, *params, tag, align_right ? right : left,
                                                  std::max(left_q, right_q), q);
            require(aligned != left && aligned != right, "Q54 split product alignment reused an input");
            const auto alias = aligned;
            expect_refusal(context, "wrong Q54 product alignment owner", [&] {
                eval_q54_attention_raw_product(context, align_right ? left : aligned,
                                               align_right ? aligned : right, aligned);
            });
        }
        const std::weak_ptr<CiphertextImpl<DCRTPoly>> alignment_owner = aligned;
        auto split = eval_q54_attention_raw_product(context, aligned && !align_right ? aligned : left,
                                                    align_right ? aligned : right, aligned);
        require(!aligned && alignment_owner.expired(), "Q54 split product retained its alignment clone");
        check_q54_attention_owner(context, *params, tag, split, {q, 2}, 1, 3);
        auto retained = q54_drop_addresses(split);
        retained.resize(2);
        const auto* product = split.get();
        if (lhs == rhs) {
            const auto alias = split;
            expect_refusal(context, "wrong Q54 product raw owner or component count",
                           [&] { split_q54_product_relinearize(split, key); });
        }
        split_q54_product_relinearize(split, key);
        require(split.get() == product && q54_drop_addresses(split) == retained,
                "Q54 split product replaced its retained backing");
        const auto compare = [&](uint32_t towers) {
            check_q54_ssa15_words(*params, towers, reference, split, "Q54 split product word mismatch");
        };
        check_q54_attention_owner(context, *params, tag, reference, {q, 2});
        check_q54_attention_owner(context, *params, tag, split, {q, 2});
        compare(q);
        if (lhs == rhs) {
            auto& word = split->GetElements()[1].GetAllElements().back()[composed_ring - 1];
            const auto saved = word;
            word = saved == 0 ? NativeInteger(1) : NativeInteger(0);
            expect_refusal(context, "Q54 split product word mismatch", [&] { compare(q); });
            word = saved;
        }
        context->GetScheme()->ModReduceInternalInPlace(reference, 1);
        context->GetScheme()->ModReduceInternalInPlace(split, 1);
        const auto dropped = static_cast<uint16_t>(q - 1);
        const auto reduced_scale = expected_scale / params->GetModReduceFactor(dropped);
        check_q54_attention_owner(context, *params, tag, reference, {dropped, 1}, 1, 2, reduced_scale);
        check_q54_attention_owner(context, *params, tag, split, {dropped, 1}, 1, 2, reduced_scale);
        compare(dropped);
        for (auto& component : retained)
            component.pop_back();
        require(q54_drop_addresses(split) == retained, "Q54 split product drop replaced retained backing");

        const auto check_input = [&](const Ciphertext<DCRTPoly>& input, ConstCiphertext<DCRTPoly>& metadata,
                                     const DropAddresses& addresses, uint16_t ssa, uint16_t towers) {
            require_q54_parity_metadata(metadata, input);
            require(input.use_count() == 1 && q54_drop_addresses(input) == addresses,
                    "Q54 split product changed input ownership or backing");
            for (uint32_t c = 0; c < 2; ++c) {
                const auto& poly = input->GetElements()[c];
                check_q54_ssa15_basis(poly, *params, towers, false);
                for (uint32_t t = 0; t < towers; ++t) {
                    const auto& limb = poly.GetElementAtIndex(t);
                    for (uint32_t i = 0; i < composed_ring; ++i)
                        require(limb[i].ConvertToInt() == q54_ssa15_public_word(6 + 2 * ssa + c, t, i),
                                "Q54 split product changed input word");
                }
            }
        };
        check_input(left, left_meta, left_addresses, lhs, left_q);
        if (distinct)
            check_input(right, right_meta, right_addresses, rhs, right_q);
        check_no_keys(context);
    }
}

#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
constexpr std::size_t q54_rotation_map_bytes = composed_ring * sizeof(uint32_t);

constexpr std::size_t q54_rotation_floor(unsigned q, bool stock, unsigned step) {
    const auto qp = q + q54_ssa15_p;
    // b59e1f29 base-leveledshe.cpp:426 and dcrtpoly-impl.h:1040–1054:
    // two extended accumulators, one transform, switched Q, and Q-1
    // answers plus Minus and Times temporaries. Stock also retains its
    // digits, and every repeated step retains exactly one preceding Q pair.
    const auto limbs = (3 + (stock ? (q + 26) / 27 : 0)) * qp + (step ? 4 : 2) * q + 1;
    return limbs * alloc::mib + q54_rotation_map_bytes + alloc::fixed_bytes;
}

static_assert(q54_rotation_floor(42, false, 0) == 287853276 && q54_rotation_floor(42, false, 1) == 375933660 &&
              q54_rotation_floor(43, false, 0) == 293096156 && q54_rotation_floor(43, false, 1) == 383273692 &&
              q54_rotation_floor(42, true, 1) == 505957084 && q54_rotation_floor(43, true, 1) == 515394268);

constexpr auto q54_split_phase_births(unsigned q) {
    constexpr auto p = q54_ssa15_p;
    const auto qp = q + p;
    // keyswitch-hybrid.cpp:342–364 copies Q into partitions, allocates
    // d*QP-Q complement limbs, and copies all d*QP limbs into the digits.
    // GetElementAtIndex returns const TowerType& (dcrtpoly-interface.h:368),
    // so std::move on a complement still selects the copying SetElementAtIndex
    // (dcrtpoly.h:891; poly-impl.h:135 allocates the destination backing).
    // Extension: 2*QP; transforms: 2*QP. Two mod-downs each copy P,
    // build Q, and allocate two expression limbs for each answer limb.
#if defined(HAVE_INT128) && (NATIVEINT == 64) && !defined(WITH_REDUCED_NOISE) && \
    (defined(WITH_OPENMP) || (defined(__clang__) && !defined(WITH_NATIVEOPT)))
    // ApproxSwitchCRTBasis:943–967 uses a small vector of uint128 sums,
    // not a whole coefficient vector per source limb, on the pinned Clang
    // serial installation (WITH_NATIVEOPT=OFF).
    constexpr unsigned switch_limb_per_input = 0;
#else
    // ApproxSwitchCRTBasis:969–981 adds one temporary coefficient vector
    // per input limb: Q across digit assembly and P in each mod-down.
    constexpr unsigned switch_limb_per_input = 1;
#endif
    const auto digits = 2 * ((q + 26) / 27) * qp + switch_limb_per_input * q;
    const auto down = p + 3 * q + switch_limb_per_input * p;
    return std::array<std::size_t, static_cast<std::size_t>(alloc::Phase::count)>{
        digits, 2 * qp, 0, 0, qp, down, qp, down, 0, 0,
    };
}

void check_q54_allocation_steps(unsigned q, unsigned shift, unsigned count, const std::array<alloc::Step, 4>& split,
                                const std::array<alloc::Step, 4>& stock,
                                std::size_t split_peak, std::size_t stock_peak, bool ssa15_controls) {
    const auto phase_births = q54_split_phase_births(q);
    const auto limb_births = std::accumulate(phase_births.begin(), phase_births.end(), std::size_t{0});
    for (unsigned i = 0; i < count; ++i) {
        require(split[i].phase_limb_births == phase_births && split[i].limb_births == limb_births &&
                    stock[i].limb_births == limb_births,
                "Q54 allocation coefficient birth count differs from pinned OpenFHE");
        require(split[i].phase_peaks[static_cast<std::size_t>(alloc::Phase::down0)] >=
                        q54_rotation_floor(q, false, i) &&
                    stock[i].peak >= q54_rotation_floor(q, true, i),
                "Q54 allocation phase peak misses the coefficient and reservation floor");
        require(split[i].peak <= alloc::scratch_cap, "Q54 split rotation exceeds 416 MiB scratch");
    }
    require(split_peak <= alloc::scratch_cap, "Q54 split rotation arm exceeds 416 MiB scratch");
    if (!ssa15_controls) {
        require(alloc::joint_attention_scratch_fits(split_peak),
                "Q54 split rotation and retained RMS audit exceed 416 MiB scratch");
        std::printf("Q54 joint rotation q=%u shift=%u steps=%u scratch=%zu rms_audit_bytes=%zu cap=%zu\n",
                    q, shift, count, split_peak + alloc::persistent_rms_audit_bytes,
                    alloc::persistent_rms_audit_bytes, alloc::scratch_cap);
        std::fflush(stdout);
    }
    if (q54_rotation_floor(q, true, count - 1) > alloc::scratch_cap) {
        require(stock[count - 1].peak > alloc::scratch_cap, "Q54 stock rotation misses known overflow");
    }
    const auto* prefix = ssa15_controls ? "Q54 SSA15" : "Q54 rotation";
    std::printf("%s allocation q=%u", prefix, q);
    if (!ssa15_controls)
        std::printf(" shift=%u steps=%u", shift, count);
    std::printf(" observer_bytes=%zu arena_bytes=%zu evaluator_bytes=%zu fixed_bytes=%zu "
                "split_peak=%zu stock_peak=%zu cap=%zu\n",
                alloc::observer_bytes, alloc::arena_bytes, alloc::evaluator_bytes, alloc::fixed_bytes,
                split_peak, stock_peak, alloc::scratch_cap);
    std::fflush(stdout);
    for (unsigned i = 0; i < count; ++i) {
        std::printf("%s allocation q=%u", prefix, q);
        if (!ssa15_controls)
            std::printf(" shift=%u", shift);
        std::printf(" step=%u split_births=%zu stock_births=%zu "
                    "split_limb_births=%zu stock_limb_births=%zu split_floor=%zu stock_floor=%zu "
                    "split_peak=%zu stock_peak=%zu split_phase_peaks=",
                    i + 1, split[i].births, stock[i].births, split[i].limb_births, stock[i].limb_births,
                    q54_rotation_floor(q, false, i), q54_rotation_floor(q, true, i), split[i].peak, stock[i].peak);
        constexpr const char* names[] = {"digits", "extended", "reset", "add", "transform0",
                                         "down0", "transform1", "down1", "output"};
        static_assert(std::size(names) == static_cast<std::size_t>(alloc::Phase::stock));
        for (std::size_t phase = 0; phase < std::size(names); ++phase) {
            std::printf("%s%s:%zu", phase ? "," : "", names[phase], split[i].phase_peaks[phase]);
        }
        std::printf(" stock_over_cap=%u\n", static_cast<unsigned>(stock[i].peak > alloc::scratch_cap));
        std::fflush(stdout);
    }
}

std::size_t run_q54_rotation_arm(const CryptoContext<DCRTPoly>& context, const Q54PublicRotationKeys& keys,
                                 const Ciphertext<DCRTPoly>& original, uint32_t index, unsigned count,
                                 alloc::Arm arm, std::array<alloc::Step, 4>& steps) {
    const auto& key = keys.at(index);
    const bool split = arm == alloc::Arm::split;
    std::weak_ptr<Q54RotationDigits> digits;
    Ciphertext<DCRTPoly> carry;
    alloc::begin(arm);
    const auto original_ids = q54_endpoint_ids(original, false);
    std::array<LimbIds, 2> carry_ids{};
    for (unsigned i = 0; i < count; ++i) {
        const auto& source = i ? carry : original;
        check_q54_ssa15_source(source, original, carry, i, count);
        alloc::start_step(split ? alloc::Phase::digits : alloc::Phase::stock);
        const auto start = alloc::event();
        auto next = split
            ? split_q54_rotation(source, key, index, Q54RotationAllocationObserver(source, i != 0, digits))
            : context->EvalAutomorphism(source, index, keys);
        const auto next_ids = q54_endpoint_ids(next, true, start);
        require(original_ids == q54_endpoint_ids(original, false) &&
                    (!i || carry_ids == q54_endpoint_ids(carry)) && next.use_count() == 1,
                "Q54 rotation did not preserve original and carry generations");
        check_q54_live_limbs(carry_ids[0], carry_ids[1], next_ids[0], next_ids[1]);
        const std::weak_ptr<CiphertextImpl<DCRTPoly>> predecessor = carry;
        carry = std::move(next);
        require(predecessor.expired() && next_ids == q54_endpoint_ids(carry),
                "Q54 rotation did not retire predecessor or preserve successor");
        carry_ids = next_ids;
        check_q54_live_limbs(carry_ids[0], carry_ids[1]);
        steps[i] = alloc::end_step();
    }
    const auto peak = alloc::seal(arm);
    digits.reset();
    carry.reset();
    alloc::require_retired(arm);
    return peak;
}
#endif

void run_q54_rotation_pair(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& params,
                          const Q54PublicRotationKeys& keys, const std::string& tag, unsigned shift, unsigned count,
                          uint32_t towers, uint32_t degree, double scale, bool ssa15_controls = false) {
    require(count == 1 || count == 2 || count == 4, "wrong Q54 rotation fixture substep count");
    const auto index = context->FindAutomorphismIndex(shift);
    const auto& key = keys.at(index);
    const auto level = q54_ssa15_q - towers;
    const auto original = synthetic_q54_operand(context, tag, towers);
    original->SetNoiseScaleDeg(degree);
    original->SetScalingFactor(scale);
    for (uint32_t c = 0; c < 2; ++c)
        fill_q54_ssa15_public_poly(original->GetElements()[c], c);
    const auto check_state = [&](ConstCiphertext<DCRTPoly>& value) {
        check_packed_ciphertext_state(context, value, towers, degree, scale, true);
        require(value->GetCryptoContext().get() == context.get() && value->GetKeyTag() == tag &&
                    value->GetLevel() == level && value->GetHopLevel() == 0 && value->GetScalingFactorInt() == 1 &&
                    value->GetMetadataMap() && value->GetMetadataMap()->empty(),
                "wrong Q54 SSA15 nominal metadata");
    };
    check_state(original);
    const auto original_addresses = q54_drop_addresses(original);
    std::weak_ptr<Q54RotationDigits> digits;
    Ciphertext<DCRTPoly> candidate, reference;
    const auto run = [&](uint32_t substep, const Ciphertext<DCRTPoly>& source) {
        check_q54_ssa15_source(source, original, candidate, substep, count);
        return split_q54_rotation(source, key, index, Q54RotationDigitObserver(digits));
    };
    if (ssa15_controls) {
        expect_refusal(context, "wrong Q54 SSA15 live carry", [&] { run(1, original); });
        expect_refusal(context, "wrong Q54 SSA15 physical step", [&] { run(count, original); });
    }
    // Compare independent chains outside the allocation arms so the oracle
    // cannot enter that arm's live cover or inflate its measured scratch.
    DropAddresses candidate_addresses, reference_addresses;
    for (unsigned i = 0; i < count; ++i) {
        auto next = run(i, i ? candidate : original);
        auto stock = context->EvalAutomorphism(i ? reference : original, index, keys);
        check_state(original);
        check_state(next);
        check_state(stock);
        check_q54_ssa15_words(params, towers, stock, next);
        require(next.use_count() == 1 && stock.use_count() == 1 && original.use_count() == 1 &&
                    q54_drop_addresses(original) == original_addresses &&
                    (!i || (q54_drop_addresses(candidate) == candidate_addresses &&
                            q54_drop_addresses(reference) == reference_addresses)),
                "Q54 rotation source or carry backing did not survive successor");
        auto next_addresses = q54_drop_addresses(next);
        auto stock_addresses = q54_drop_addresses(stock);
        std::set<std::uintptr_t> distinct;
        const std::array<const DropAddresses*, 5> endpoints{
            &original_addresses, &candidate_addresses, &reference_addresses, &next_addresses, &stock_addresses,
        };
        for (const auto* addresses : endpoints) {
            for (const auto& component : *addresses) {
                for (const auto address : component) {
                    require(address && distinct.insert(address).second, "aliased Q54 rotation endpoint backing");
                }
            }
        }
        for (uint32_t c = 0; c < 2; ++c) {
            for (uint32_t t = 0; t < towers; ++t) {
                const auto& limb = original->GetElements()[c].GetElementAtIndex(t);
                for (uint32_t word = 0; word < composed_ring; ++word) {
                    require(limb[word].ConvertToInt() == q54_ssa15_public_word(c, t, word),
                            "Q54 SSA15 original words changed");
                }
            }
        }
        const std::weak_ptr<CiphertextImpl<DCRTPoly>> candidate_predecessor = candidate;
        const std::weak_ptr<CiphertextImpl<DCRTPoly>> stock_predecessor = reference;
        candidate = std::move(next);
        reference = std::move(stock);
        require(candidate_predecessor.expired() && stock_predecessor.expired(),
                "Q54 rotation predecessor survived successor");
        candidate_addresses = std::move(next_addresses);
        reference_addresses = std::move(stock_addresses);
    }

    if (ssa15_controls) {
        expect_refusal(context, "wrong Q54 SSA15 live carry", [&] { run(0, original); });
        expect_refusal(context, "wrong Q54 SSA15 physical source", [&] { run(1, original); });
        const auto compare = [&] { check_q54_ssa15_words(params, towers, reference, candidate); };
        auto& elements = candidate->GetElements();
        std::swap(elements[0], elements[1]);
        expect_refusal(context, "Q54 SSA15 rotation word mismatch", compare);
        std::swap(elements[0], elements[1]);
        auto& limbs = elements.back().GetAllElements();
        std::swap(limbs.front(), limbs.back());
        expect_refusal(context, "wrong Q54 SSA15 ordered limb basis", compare);
        std::swap(limbs.front(), limbs.back());
        auto& word = limbs.back()[composed_ring - 1];
        const auto saved = word;
        word = NativeInteger(saved == 0 ? 1 : 0);
        expect_refusal(context, "Q54 SSA15 rotation word mismatch", compare);
        word = saved;
        candidate->SetScalingFactor(std::nextafter(scale, std::numeric_limits<double>::infinity()));
        expect_refusal(context, "wrong Q54 parity ciphertext metadata", compare);
        candidate->SetScalingFactor(scale);
        candidate->SetNoiseScaleDeg(degree == 1 ? 2 : 1);
        expect_refusal(context, "wrong Q54 parity ciphertext metadata", compare);
        candidate->SetNoiseScaleDeg(degree);
        compare();
    }
#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
    reference.reset();
    candidate.reset();
    digits.reset();
    std::array<alloc::Step, 4> split_steps{}, stock_steps{};
    const auto split_peak = run_q54_rotation_arm(context, keys, original, index, count, alloc::Arm::split, split_steps);
    const auto stock_peak = run_q54_rotation_arm(context, keys, original, index, count, alloc::Arm::stock, stock_steps);
    check_q54_allocation_steps(towers, shift, count, split_steps, stock_steps, split_peak, stock_peak, ssa15_controls);
#endif
}

void check_q54_ssa15_rotation(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 SSA15 fixture requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && composed_ring == 131072 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    check_no_keys(context);
    {
        auto provider = open_fixture(plan_path);
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad(), "Q54 SSA15 provider did not consume exact EOF");
        check_generated_plan(plan, context);
        check_q54_bound_parameters(plan, context);
        for (const auto& attention : plan.attention) {
            check_q54_ssa15_step(attention.steps.at(12));
            const auto& source = attention.steps.at(11);
            const auto& add = attention.steps.at(13);
            require(source.op == PackedOp::Add && source.left == 12 && source.rhs == 13 && source.towers == 42 &&
                        add.op == PackedOp::Add && add.left == 14 && add.rhs == 15 && add.towers == 42 &&
                        attention.uses.at(14) == 2 && attention.uses.at(15) == 1,
                    "wrong generated Q54 SSA15 surrounding schedule");
        }
        auto wrong = plan.attention.front().steps.at(12);
        wrong.towers = 43;
        expect_refusal(context, "wrong generated Q54 SSA15 rotation step", [&] { check_q54_ssa15_step(wrong); });
    }  // Release the parsed plan before creating any synthetic polynomials.

#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
    std::printf("Q54 SSA15 allocation binding attention_programs=3 ssa=15 left=14 rhs=1024 nominal_q=42 "
                "physical_shift=512 physical_steps=2 index=%u exact_eof=1\n", q54_ssa15_index);
    std::fflush(stdout);
    // The context and its initialized tables predate both arms. Track from
    // here, before creating the local key and source, with no parsed plan live.
    // Any free of older, unregistered backing during an arm is a refusal.
    alloc::enable();
#endif
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    require(params->GetKeySwitchTechnique() == HYBRID && OpenFHEParallelControls.GetNumThreads() == 1 &&
                context->FindAutomorphismIndex(512) == q54_ssa15_index,
            "wrong Q54 SSA15 key-switch technique, thread limit or physical rotation");
    const auto a42 = nominal_scale(context, 12), a43 = nominal_scale(context, 11);
    require(a42 == 0x1.0000c91ed8b0dp+42 && a43 == 0x1.0000c00f6c4f6p+42 &&
                a43 * a43 / q[42]->GetModulus().ConvertToInt() == a42,
            "wrong Q54 SSA15 scale schedule");

    const std::string tag(32, 'a');
    const auto keys = q54_ssa15_public_keys(context, *params, tag);
    const auto check_key = [&](const Q54PublicRotationKeys& map, const std::string& expected_tag) {
        check_q54_ssa15_key(context, *params, map, expected_tag, q54_ssa15_index, 42, 12);
    };
    expect_refusal(context, "wrong Q54 SSA15 key context or tag", [&] { check_key(keys, std::string(32, 'b')); });
    {
        auto other = std::make_shared<CryptoContextImpl<DCRTPoly>>(*context);
        auto wrong_key = std::make_shared<EvalKeyRelinImpl<DCRTPoly>>(other);
        wrong_key->SetKeyTag(tag);
        expect_refusal(context, "wrong Q54 SSA15 key context or tag",
                       [&] { check_key({{q54_ssa15_index, wrong_key}}, tag); });
        auto empty_key = std::make_shared<EvalKeyRelinImpl<DCRTPoly>>(context);
        empty_key->SetKeyTag(tag);
        expect_refusal(context, "wrong Q54 SSA15 key digit shape",
                       [&] { check_key({{q54_ssa15_index, empty_key}}, tag); });
    }
    {
        // Exercise the same owner guards without an extra full decomposition.
        auto stale = std::make_shared<Q54RotationDigits>();
        const std::weak_ptr<Q54RotationDigits> previous = stale;
        expect_refusal(context, "Q54 SSA15 reused a previous digit owner",
                       [&] { check_q54_ssa15_digit_owner(stale, previous); });
        auto alias = stale;
        expect_refusal(context, "wrong Q54 SSA15 digit owner", [&] { check_q54_ssa15_digit_owner(stale, {}); });
        stale.reset();
        expect_refusal(context, "Q54 SSA15 digits still live at rotation boundary",
                       [&] { check_q54_ssa15_digits_retired(previous); });
        alias.reset();
        check_q54_ssa15_digits_retired(previous);
    }
    for (const auto towers : {42u, 43u}) {
        const auto p_offset = q54_ssa15_q - towers;
        expect_refusal(context, "wrong Q54 SSA15 index", [&] {
            check_q54_ssa15_key(context, *params, keys, tag, context->FindAutomorphismIndex(1024), towers, p_offset);
        });
        expect_refusal(context, "wrong Q54 SSA15 key P mapping", [&] {
            check_q54_ssa15_key(context, *params, keys, tag, q54_ssa15_index, towers, p_offset - 1);
        });
        check_q54_ssa15_key(context, *params, keys, tag, q54_ssa15_index, towers, p_offset);
    }
    run_q54_rotation_pair(context, *params, keys, tag, 512, 2, 42, 1, a42, true);
    run_q54_rotation_pair(context, *params, keys, tag, 512, 2, 43, 2, a43 * a43, true);
    check_no_keys(context);
#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
    alloc::disable();
#endif
}

struct Q54RotationFixtureCase {
    uint32_t ssa, shift, count, q, degree;
};

constexpr std::array<Q54RotationFixtureCase, 15> q54_modeled_rotation_cases{{
    {4, 32, 1, 43, 2}, {6, 64, 1, 43, 2}, {11, 256, 1, 43, 2}, {13, 512, 1, 43, 2}, {15, 512, 2, 43, 2},
    {17, 4, 1, 43, 2}, {22, 4, 4, 43, 2}, {55, 4, 1, 36, 1}, {60, 4, 4, 36, 1},
    {76, 4, 1, 32, 1}, {81, 4, 4, 32, 1}, {104, 4, 1, 28, 2}, {109, 4, 4, 28, 2},
    {127, 4, 1, 24, 2}, {132, 4, 4, 24, 2},
}};

template <std::size_t N>
void check_q54_modeled_rotation_coverage(const PackedPlan& plan,
                                         const std::vector<Q54ModeledAttentionRecord>& records,
                                         const std::array<Q54RotationFixtureCase, N>& cases) {
    using Shape = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;  // shift, count, Q, degree
    std::map<uint16_t, Shape> rotations;
    unsigned physical_steps = 0;
    require(records.size() == plan.steps.size(), "wrong Q54 modeled rotation census layout");
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& step = plan.steps[i];
        if (step.op != PackedOp::Rotate) {
            continue;
        }
        const auto& record = records[i];
        const auto count = physical_rotation_count(step.rhs, true);
        require(step.rhs % count == 0 && record.left == record.raw && record.output == record.raw &&
                    step.towers == record.raw.towers, "wrong Q54 modeled rotation census state");
        require(rotations.emplace(record.ssa, Shape{step.rhs / count, count, record.raw.towers, record.raw.degree}).second,
                "duplicate Q54 modeled rotation site");
        physical_steps += count;
    }
    require(rotations.size() == 27 && physical_steps == 43, "wrong Q54 modeled rotation census size");

    std::set<Shape> tested;
    for (const auto& [ssa, shift, count, q, degree] : cases) {
        const Shape shape{shift, count, q, degree};
        const auto rotation = rotations.find(ssa);
        require(rotation != rotations.end() && rotation->second == shape && tested.insert(shape).second,
                "wrong Q54 modeled rotation fixture edge");
    }
    for (const auto& rotation : rotations) {
        require(tested.count(rotation.second), "missing Q54 modeled rotation fixture shape");
    }
    require(tested.size() == 15, "wrong Q54 modeled rotation fixture shape count");
}

void check_q54_attention_key_swaps(const CryptoContext<DCRTPoly>& context, const std::string& tag) {
    AutomorphismKeys registry;
    AttentionRotationWitnesses loaded;
    for (const auto shift : q54_attention_shifts) {
        const auto index = context->FindAutomorphismIndex(shift);
        auto key = std::make_shared<EvalKeyRelinImpl<DCRTPoly>>(context);
        key->SetKeyTag(tag);
        auto& inserted = registry.emplace(index, std::move(key)).first->second;
        loaded[index].record(inserted);
    }
    const auto check = [&](uint32_t index) {
        require_spooled_attention_rotation(registry, loaded, context, tag, index);
    };
    const auto first = context->FindAutomorphismIndex(q54_attention_shifts.front());
    for (const auto shift : q54_attention_shifts) {
        const auto index = context->FindAutomorphismIndex(shift);
        check(index);
        {
            const auto extra_owner = registry.at(index);
            expect_refusal(context, "wrong continuation Attention key identity", [&] { check(index); });
        }
        if (index != first) {
            std::swap(registry.at(first), registry.at(index));
            expect_refusal(context, "wrong continuation Attention key identity", [&] { check(first); });
            expect_refusal(context, "wrong continuation Attention key identity", [&] { check(index); });
            std::swap(registry.at(first), registry.at(index));
        }
        check(index);
    }
}

void check_q54_modeled_rotations(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
    check_q54_modeled_attention_profile(context);
    check_no_keys(context);
    {
        auto provider = open_fixture(plan_path);
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad(), "Q54 modeled rotation provider did not consume exact EOF");
        check_generated_plan(plan, context);
        check_q54_bound_parameters(plan, context);
        for (const auto& attention : plan.attention) {
            const auto modeled = remap_q54_delayed_attention(attention, q54_reordered_attention_order(), true);
            check_q54_modeled_rotation_coverage(modeled.plan, modeled.modeled, q54_modeled_rotation_cases);

            std::array<Q54RotationFixtureCase, q54_modeled_rotation_cases.size() - 1> missing_shape{};
            std::copy_n(q54_modeled_rotation_cases.begin(), missing_shape.size(), missing_shape.begin());
            expect_refusal(context, "missing Q54 modeled rotation fixture shape", [&] {
                check_q54_modeled_rotation_coverage(modeled.plan, modeled.modeled, missing_shape);
            });
            auto duplicate_site = modeled.modeled;
            // SSA8 and SSA6 both use one shift-64 step at degree-two Q43.
            // Duplicating SSA6 preserves counts and the aggregate shape set.
            duplicate_site.at(8 - 3).ssa = duplicate_site.at(6 - 3).ssa;
            expect_refusal(context, "duplicate Q54 modeled rotation site", [&] {
                check_q54_modeled_rotation_coverage(modeled.plan, duplicate_site, q54_modeled_rotation_cases);
            });
        }
    }  // Release the parsed plan before creating synthetic fixture operands.
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const std::string tag(32, 'a');
    check_q54_attention_key_swaps(context, tag);
#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
    alloc::enable();
#endif
    uint32_t stream = 2;
    for (const auto physical : q54_attention_shifts) {
        const auto shift = static_cast<uint32_t>(physical);
        const Q54PublicRotationKeys keys{
            {context->FindAutomorphismIndex(shift), q54_public_hybrid_key(context, *params, tag, stream)},
        };
        stream += 2 * q54_ssa15_digits;
        for (const auto& site : q54_modeled_rotation_cases) {
            if (site.shift == shift) {
                const auto scale = site.degree == 2 ? params->GetScalingFactorRealBig(q54_ssa15_q - site.q)
                                                    : nominal_scale(context, q54_ssa15_q - site.q);
                run_q54_rotation_pair(context, *params, keys, tag, shift, site.count, site.q, site.degree, scale);
            }
        }
        if (shift == 4) {
            // The modeled SSA76 window has already dropped to Q32. Exercise
            // adjacent Q33 as a separate four-step stress case.
            run_q54_rotation_pair(context, *params, keys, tag, shift, 4, 33, 1, nominal_scale(context, 21));
        }
    }
#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
    alloc::disable();
#endif
    check_no_keys(context);
}

#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
enum class Q54AllocationOp { DelayedProduct, ImmediateProduct, AlignedAdd };

struct Q54AllocationSite {
    Q54AllocationOp op;
    uint16_t ssa, left, right;
    uint32_t left_q, right_q;

    auto shape() const {
        return std::make_tuple(op, left_q, right_q, left == right);
    }
};

// Complete ciphertext multiply and unequal-basis add census, in execution
// order. Edges are canonical SSA IDs, not the reordered evaluator's slots.
constexpr auto delayed_product = Q54AllocationOp::DelayedProduct;
constexpr auto immediate_product = Q54AllocationOp::ImmediateProduct;
constexpr auto aligned_add = Q54AllocationOp::AlignedAdd;
constexpr std::array<Q54AllocationSite, 35> q54_allocation_sites{{
    {delayed_product, 3, 0, 1, 43, 43},
    {aligned_add, 25, 16, 24, 42, 41},
    {immediate_product, 27, 25, 25, 41, 41},
    {aligned_add, 29, 26, 28, 40, 39},
    {immediate_product, 30, 25, 27, 41, 40},
    {immediate_product, 32, 27, 27, 40, 40},
    {aligned_add, 46, 29, 31, 39, 38},
    {immediate_product, 34, 27, 30, 40, 39},
    {immediate_product, 36, 30, 30, 39, 39},
    {immediate_product, 38, 30, 32, 39, 39},
    {immediate_product, 40, 32, 32, 39, 39},
    {immediate_product, 42, 32, 34, 39, 38},
    {immediate_product, 44, 34, 34, 38, 38},
    {aligned_add, 48, 47, 35, 38, 37},
    {aligned_add, 52, 51, 43, 37, 36},
    {immediate_product, 65, 63, 63, 36, 36},
    {immediate_product, 68, 64, 67, 36, 35},
    {immediate_product, 69, 54, 54, 36, 36},
    {immediate_product, 74, 68, 68, 34, 34},
    {immediate_product, 75, 73, 74, 34, 33},
    {immediate_product, 86, 84, 84, 32, 32},
    {immediate_product, 89, 85, 88, 32, 31},
    {immediate_product, 90, 87, 87, 31, 31},
    {immediate_product, 93, 89, 92, 30, 30},
    {immediate_product, 94, 75, 75, 32, 32},
    {immediate_product, 102, 93, 93, 29, 29},
    {delayed_product, 103, 101, 102, 30, 28},
    {immediate_product, 114, 112, 112, 27, 27},
    {immediate_product, 117, 113, 116, 27, 26},
    {immediate_product, 118, 115, 115, 26, 26},
    {immediate_product, 121, 117, 120, 25, 25},
    {immediate_product, 122, 119, 119, 25, 25},
    {immediate_product, 125, 121, 124, 24, 24},
    {delayed_product, 126, 103, 2, 27, 24},
    {immediate_product, 138, 137, 125, 22, 23},
}};

enum class Q54AllocationDrop { Retained, Output, Fork };

struct Q54DropAllocationSite {
    uint16_t trigger, operand;
    uint16_t trigger_left, trigger_right;
    uint32_t q;
    Q54AllocationDrop edge;
};

constexpr std::array<Q54DropAllocationSite, 5> q54_drop_allocation_sites{{
    {18, 16, 16, 17, 43, Q54AllocationDrop::Retained},
    {23, 23, 21, 22, 43, Q54AllocationDrop::Retained},
    {110, 110, 108, 109, 28, Q54AllocationDrop::Output},
    {110, 103, 108, 109, 28, Q54AllocationDrop::Fork},
    {133, 133, 131, 132, 24, Q54AllocationDrop::Output},
}};

void check_q54_product_allocation_schedule(const PackedPlan& canonical, const Q54ReorderedAttention& attention) {
    const auto order = q54_reordered_attention_order();
    constexpr auto inputs = 3;
    constexpr auto slots = Q54AttentionOrder{}.size() + inputs;
    require(canonical.steps.size() == order.size() && canonical.uses.size() == slots &&
                attention.plan.steps.size() == order.size() && attention.plan.uses.size() == slots &&
                attention.modeled.size() == order.size() && attention.post_drops.size() == order.size() &&
                attention.towers.size() == slots && attention.pre_drop_extra.size() == order.size(),
            "wrong Q54 allocation schedule size");

    std::array<uint16_t, slots> slot_to_ssa{};
    std::iota(slot_to_ssa.begin(), slot_to_ssa.begin() + inputs, 0);
    std::array<Q54AttentionState, slots> states{{{43, 1}, {43, 1}, {24, 1}}};
    auto uses = canonical.uses;
    for (std::size_t i = 0; i < inputs; ++i) {
        require(attention.towers[i] == states[i].towers && attention.plan.uses[i] == uses[i],
                "wrong Q54 allocation input slot");
    }
    auto next_site = q54_allocation_sites.begin();
    auto next_drop = q54_drop_allocation_sites.begin();
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto slot = i + inputs;
        const auto& step = attention.plan.steps[i];
        const auto& record = attention.modeled[i];
        const auto ssa = record.ssa;
        require(ssa == order[i], "wrong Q54 allocation SSA order");
        slot_to_ssa[slot] = ssa;
        const auto& node = canonical.steps[ssa - inputs];
        const bool binary = is_binary(node.op);
        require(step.op == node.op && step.left < slot && slot_to_ssa[step.left] == node.left &&
                    (binary ? step.rhs < slot && slot_to_ssa[step.rhs] == node.rhs : step.rhs == node.rhs) &&
                    attention.plan.uses[slot] == uses[ssa],
                "wrong Q54 allocation canonical edge");
        const auto left = states[node.left];
        const auto right = binary ? states[node.rhs] : Q54AttentionState{};
        const auto q = binary ? std::min(left.towers, right.towers) : left.towers;
        const bool multiply = node.op == PackedOp::Multiply;
        const bool product = multiply || node.op == PackedOp::MultiplySlots;
        // Delay is bound by SSA; unequal bases describe alignment only.
        const bool delayed = ssa == 3 || ssa == 103 || ssa == 126;
        if (multiply || (node.op == PackedOp::Add && left.towers != right.towers)) {
            const auto op = !multiply ? aligned_add : (delayed ? delayed_product : immediate_product);
            require(next_site != q54_allocation_sites.end() && next_site->ssa == ssa && next_site->op == op &&
                        next_site->left == node.left && next_site->right == node.rhs &&
                        left == Q54AttentionState{next_site->left_q, 1} &&
                        right == Q54AttentionState{next_site->right_q, 1},
                    "wrong Q54 allocation ciphertext site");
            ++next_site;
        }
        const Q54AttentionState raw{q, left.degree + product};
        const auto consume = [&](uint16_t operand) {
            require(uses[operand] > 0, "wrong Q54 allocation operand use");
            --uses[operand];
        };
        consume(node.left);
        if (binary) {
            consume(node.rhs);
        }
        bool drop = product && !delayed;
        PackedPostDrop expected_post;
        states[ssa] = raw;
        while (next_drop != q54_drop_allocation_sites.end() && next_drop->trigger == ssa) {
            const auto& site = *next_drop++;
            require(node.op == PackedOp::Add && node.left == site.trigger_left && node.rhs == site.trigger_right &&
                        states[site.operand] == Q54AttentionState{site.q, 2},
                    "wrong Q54 allocation scheduled drop edge");
            if (site.edge == Q54AllocationDrop::Output) {
                drop = true;
            } else {
                const auto physical = attention.post_drops[i].operand;
                const bool fork = site.edge == Q54AllocationDrop::Fork;
                require(physical >= inputs && physical <= slot && slot_to_ssa[physical] == site.operand &&
                            attention.post_drops[i].clone == fork && uses[site.operand] == 1,
                        "wrong Q54 allocation scheduled drop edge");
                expected_post = {physical, fork};
                states[site.operand] = {site.q - 1, 1};
            }
        }
        const auto& post = attention.post_drops[i];
        require(post.operand == expected_post.operand && post.clone == expected_post.clone,
                "extra Q54 allocation scheduled drop edge");
        const Q54AttentionState output{q - drop, raw.degree - drop};
        require(record.left == left && record.right == right && record.raw == raw && record.output == output &&
                    step.towers == output.towers && attention.towers[slot] == output.towers &&
                    attention.pre_drop_extra[i] == static_cast<unsigned>(drop),
                "wrong Q54 allocation modeled state");
        if (drop) {
            states[ssa] = output;
        }
    }
    require(next_site == q54_allocation_sites.end() && next_drop == q54_drop_allocation_sites.end(),
            "missing Q54 allocation ciphertext site or scheduled drop");
    require(std::all_of(uses.begin(), uses.end(), [](uint32_t count) { return count == 0; }),
            "extra Q54 allocation operand use");
}

void check_q54_allocation_schedule_refusals(const CryptoContext<DCRTPoly>& context, const PackedPlan& canonical,
                                            const Q54ReorderedAttention& modeled) {
    const auto refuse = [&](const char* diagnostic, const auto& mutate) {
        auto wrong = modeled;
        mutate(wrong);
        expect_refusal(context, diagnostic, [&] { check_q54_product_allocation_schedule(canonical, wrong); });
    };
    refuse("wrong Q54 allocation canonical edge", [](auto& wrong) { wrong.plan.steps[3 - 3].rhs = 0; });
    // At SSA48, physical slot 35 is canonical SSA47, not canonical SSA35.
    refuse("wrong Q54 allocation canonical edge", [](auto& wrong) { wrong.plan.steps[48 - 3].rhs = 35; });
    refuse("wrong Q54 allocation SSA order", [](auto& wrong) { wrong.modeled[68 - 3].ssa = 103; });
    refuse("wrong Q54 allocation modeled state", [](auto& wrong) {
        auto& product = wrong.modeled[68 - 3];
        product.output = product.raw;
    });
    refuse("wrong Q54 allocation modeled state", [](auto& wrong) {
        wrong.modeled[110 - 3].output = wrong.modeled[110 - 3].raw;
    });
    refuse("wrong Q54 allocation scheduled drop edge", [](auto& wrong) { wrong.post_drops[18 - 3] = {}; });
    refuse("wrong Q54 allocation scheduled drop edge", [](auto& wrong) { wrong.post_drops[110 - 3].clone = false; });
    refuse("extra Q54 allocation scheduled drop edge", [](auto& wrong) {
        wrong.post_drops[111 - 3] = wrong.post_drops[110 - 3];
    });

    // The independent census must also reject coordinated canonical/remapped
    // edits that preserve tower minima and agree about the affected edges.
    const auto refuse_census = [&](uint16_t ssa, const auto& mutate) {
        auto original = canonical;
        auto wrong = modeled;
        // All of these controls are outside the reordered block.
        mutate(original.steps[ssa - 3]);
        mutate(wrong.plan.steps[ssa - 3]);
        expect_refusal(context, "wrong Q54 allocation ciphertext site",
                       [&] { check_q54_product_allocation_schedule(original, wrong); });
    };
    refuse_census(68, [](auto& step) { step.op = PackedOp::Add; });
    refuse_census(69, [](auto& step) { step.rhs = 63; });
    refuse_census(138, [](auto& step) { std::swap(step.left, step.rhs); });
}

Ciphertext<DCRTPoly> q54_allocation_operand(const CryptoContext<DCRTPoly>& context, const std::string& tag,
                                           uint16_t ssa, uint32_t q) {
    auto value = synthetic_q54_operand(context, tag, q);
    for (uint32_t component = 0; component < 2; ++component) {
        fill_q54_ssa15_public_poly(value->GetElements()[component], 6 + 2 * ssa + component);
    }
    return value;
}

void drop_q54_allocation_owner(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& params,
                               const std::string& tag, Ciphertext<DCRTPoly>& value, uint32_t q) {
    check_q54_attention_owner(context, params, tag, value, {q, 2});
    context->GetScheme()->ModReduceInternalInPlace(value, 1);
    const auto divided = params.GetScalingFactorRealBig(54 - q) / params.GetModReduceFactor(q - 1);
    check_q54_attention_owner(context, params, tag, value, {q - 1, 1}, 1, 2, divided);
    check_q54_attention_owner(context, params, tag, value, {q - 1, 1});
}

void retire_q54_allocation_publication(Ciphertext<DCRTPoly>& value, const char* diagnostic) {
    // The weak witness retains the charged control block even after expiry.
    {
        const std::weak_ptr<CiphertextImpl<DCRTPoly>> publication_owner = value;
        value.reset();
        require(publication_owner.expired(), diagnostic);
    }
    alloc::require_retired(alloc::Arm::split);
}

void check_q54_product_allocation(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& params,
                                  const std::string& tag, const EvalKey<DCRTPoly>& key,
                                  const Q54AllocationSite& site) {
    const auto& [op, ssa, lhs, rhs, left_q, right_q] = site;
    const bool drop_output = op == immediate_product;
    const auto q = std::min(left_q, right_q);
    const auto left = q54_allocation_operand(context, tag, lhs, left_q);
    const auto distinct = lhs == rhs ? Ciphertext<DCRTPoly>{} : q54_allocation_operand(context, tag, rhs, right_q);
    const auto& right = distinct ? distinct : left;
    check_q54_attention_owner(context, params, tag, left, {left_q, 1});
    check_q54_attention_owner(context, params, tag, right, {right_q, 1});
    alloc::begin(alloc::Arm::split);
    const auto left_ids = q54_endpoint_ids(left, false);
    const auto right_ids = q54_endpoint_ids(right, false);
    const bool align_right = left_q < right_q;
    alloc::start_step(alloc::Phase::output);
    Ciphertext<DCRTPoly> aligned;
    if (left_q != right_q) {
        aligned = align_q54_attention_operand(context, params, tag, align_right ? right : left,
                                              std::max(left_q, right_q), q);
        const auto ids = q54_endpoint_ids(aligned);
        check_q54_live_limbs(ids[0], ids[1]);
    }
    const auto alignment = alloc::end_step();
    require(alignment.limb_births >= (left_q != right_q ? 2 * std::max(left_q, right_q) : 0),
            "Q54 product allocation misses alignment backing");

    alloc::start_step(alloc::Phase::output);
    const auto start = alloc::event();
    auto raw = eval_q54_attention_raw_product(context, aligned && !align_right ? aligned : left,
                                               align_right ? aligned : right, aligned);
    check_q54_attention_owner(context, params, tag, raw, {q, 2}, 1, 3);
    const auto* owner = raw.get();
    auto c0 = q54_limb_ids(raw->GetElements()[0], true, start);
    auto c1 = q54_limb_ids(raw->GetElements()[1], true, start);
    const auto c2 = q54_limb_ids(raw->GetElements()[2], true, start);
    check_q54_live_limbs(c0, c1, c2);
    const auto convolution = alloc::end_step();

    // Run the evaluator's entire switch in one measured window, including
    // digit precompute, Ext, retirement, both downs and in-place accumulation.
    alloc::start_step(alloc::Phase::digits);
    split_q54_product_relinearize(raw, key);
    check_q54_attention_owner(context, params, tag, raw, {q, 2});
    require(raw.get() == owner && q54_endpoint_ids(raw) == std::array<LimbIds, 2>{c0, c1},
            "Q54 product switch replaced the retained backing");
    check_q54_live_limbs(c0, c1);
    const auto switching = alloc::end_step();
    const auto phases = q54_split_phase_births(q);
    const auto min_switch_births = phases[static_cast<std::size_t>(alloc::Phase::digits)] +
                                   phases[static_cast<std::size_t>(alloc::Phase::extended)] +
                                   phases[static_cast<std::size_t>(alloc::Phase::down0)] +
                                   phases[static_cast<std::size_t>(alloc::Phase::down1)];
    const auto partitions = (q + 26) / 27;
    const auto ext_limbs = 3 * q + (partitions + 2) * (q + q54_ssa15_p);

    // Live evaluator drops the result before retiring operands or publishing.
    alloc::Step drop;
    if (drop_output) {
        alloc::start_step(alloc::Phase::output);
        drop_q54_allocation_owner(context, params, tag, raw, q);
        c0[q - 1] = c1[q - 1] = 0;
        require(raw.get() == owner && q54_endpoint_ids(raw) == std::array<LimbIds, 2>{c0, c1},
                "Q54 product drop replaced the retained backing");
        check_q54_live_limbs(c0, c1);
        drop = alloc::end_step();
        require(drop.limb_births >= 2 * (q - 1), "Q54 product allocation misses the output drop temporary");
    }

    alloc::start_step(alloc::Phase::output);
    auto published = std::move(raw);
    check_q54_attention_owner(context, params, tag, published, {q - drop_output, 2u - drop_output});
    require(published.get() == owner && q54_endpoint_ids(published) == std::array<LimbIds, 2>{c0, c1} &&
                q54_endpoint_ids(left, false) == left_ids && q54_endpoint_ids(right, false) == right_ids,
            "Q54 product allocation changed retained backing");
    check_q54_live_limbs(c0, c1);
    const auto publication = alloc::end_step();
    const auto peak = alloc::seal(alloc::Arm::split);
    retire_q54_allocation_publication(published, "Q54 product publication survived retirement");
    require(switching.limb_births >= min_switch_births &&
                switching.peak >= alloc::fixed_bytes + ext_limbs * alloc::mib,
            "Q54 product allocation misses HYBRID extension or down coverage");
    require(peak == std::max({alignment.peak, convolution.peak, switching.peak, drop.peak, publication.peak}),
            "Q54 product allocation peak escaped measured windows");
    require(alloc::joint_attention_scratch_fits(peak), "Q54 product and retained RMS audit exceed 416 MiB scratch");
    std::printf("Q54 product allocation ssa=%u left=%u right=%u left_q=%u right_q=%u drop_output=%u "
                 "alignment=%zu raw=%zu switch=%zu drop=%zu publication=%zu "
                 "switch_limb_births=%zu drop_limb_births=%zu observer_bytes=%zu arena_bytes=%zu evaluator_bytes=%zu "
                 "rms_audit_bytes=%zu joint_peak=%zu cap=%zu\n",
                 ssa, lhs, rhs, left_q, right_q, static_cast<unsigned>(drop_output),
                 alignment.peak, convolution.peak, switching.peak, drop.peak, publication.peak,
                 switching.limb_births, drop.limb_births, alloc::observer_bytes, alloc::arena_bytes, alloc::evaluator_bytes,
                 alloc::persistent_rms_audit_bytes, peak + alloc::persistent_rms_audit_bytes, alloc::scratch_cap);
    std::fflush(stdout);
}

void check_q54_drop_allocation(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& params,
                               const std::string& tag, const Q54DropAllocationSite& site) {
    const auto trigger = site.trigger, operand = site.operand;
    const auto q = site.q;
    const bool fork = site.edge == Q54AllocationDrop::Fork;
    auto value = q54_allocation_operand(context, tag, operand, q);
    value->SetNoiseScaleDeg(2);
    value->SetScalingFactor(params.GetScalingFactorRealBig(54 - q));
    check_q54_attention_owner(context, params, tag, value, {q, 2});
    alloc::begin(alloc::Arm::split);
    std::weak_ptr<CiphertextImpl<DCRTPoly>> original = value;
    const auto original_ids = q54_endpoint_ids(value, false);
    alloc::start_step(alloc::Phase::output);
    auto clone_owner = fork ? value->Clone() : Ciphertext<DCRTPoly>{};
    auto& next = fork ? clone_owner : value;
    const auto* predecessor = next.get();
    auto retained = q54_endpoint_ids(next, fork);
    if (fork) {
        require(q54_endpoint_ids(value, false) == original_ids, "Q54 fork changed original backing");
        check_q54_live_limbs(retained[0], retained[1]);
    }
    const auto clone = alloc::end_step();

    alloc::start_step(alloc::Phase::output);
    drop_q54_allocation_owner(context, params, tag, next, q);
    retained[0][q - 1] = retained[1][q - 1] = 0;
    if (fork) {
        check_q54_attention_owner(context, params, tag, value, {q, 2});
        require(q54_endpoint_ids(value, false) == original_ids, "Q54 fork mutated the predecessor");
        value = std::move(clone_owner);
    }
    require(value.get() == predecessor && q54_endpoint_ids(value, fork) == retained && original.expired() == fork,
            "Q54 drop allocation changed backing or retained the fork predecessor");
    if (fork) {
        check_q54_live_limbs(retained[0], retained[1]);
    } else {
        check_q54_live_limbs();
    }
    const auto drop = alloc::end_step();
    const auto peak = alloc::seal(alloc::Arm::split);
    original.reset();
    retire_q54_allocation_publication(value, "Q54 scheduled drop publication survived retirement");
    // Each component rewrites Q-1 retained limbs using a fresh coefficient
    // temporary, after moving the last limb out of the polynomial.
    require(peak == std::max(clone.peak, drop.peak) && clone.limb_births == (fork ? 2 * q : 0) &&
                drop.limb_births >= 2 * (q - 1),
            "Q54 allocation misses the scheduled clone or drop temporary");
    require(alloc::joint_attention_scratch_fits(peak), "Q54 drop and retained RMS audit exceed 416 MiB scratch");
    std::printf("Q54 scheduled drop allocation trigger=%u operand=%u q=%u fork=%u output=%u clone_peak=%zu drop_peak=%zu "
                "rms_audit_bytes=%zu joint_peak=%zu cap=%zu\n",
                 trigger, operand, q, static_cast<unsigned>(fork),
                 static_cast<unsigned>(site.edge == Q54AllocationDrop::Output),
                 clone.peak, drop.peak, alloc::persistent_rms_audit_bytes,
                 peak + alloc::persistent_rms_audit_bytes, alloc::scratch_cap);
    std::fflush(stdout);
}

void check_q54_aligned_add_allocation(const CryptoContext<DCRTPoly>& context, const CryptoParametersCKKSRNS& params,
                                      const std::string& tag, const Q54AllocationSite& site) {
    // All five generated aligned adds have the higher basis on the left.
    require(site.left_q > site.right_q, "wrong Q54 allocation aligned add direction");
    const auto left = q54_allocation_operand(context, tag, site.left, site.left_q);
    const auto right = q54_allocation_operand(context, tag, site.right, site.right_q);
    check_q54_attention_owner(context, params, tag, left, {site.left_q, 1});
    check_q54_attention_owner(context, params, tag, right, {site.right_q, 1});
    const auto q = site.right_q;
    alloc::begin(alloc::Arm::split);
    const auto left_ids = q54_endpoint_ids(left, false);
    const auto right_ids = q54_endpoint_ids(right, false);
    alloc::start_step(alloc::Phase::output);
    auto aligned = align_q54_attention_operand(context, params, tag, left, site.left_q, q);
    const auto aligned_ids = q54_endpoint_ids(aligned);
    const auto* alignment_owner = aligned.get();
    check_q54_live_limbs(aligned_ids[0], aligned_ids[1]);
    const auto alignment = alloc::end_step();

    alloc::start_step(alloc::Phase::output);
    context->EvalAddInPlace(aligned, right);
    auto published = std::move(aligned);
    check_q54_attention_owner(context, params, tag, published, {q, 1});
    require(published.get() == alignment_owner && q54_endpoint_ids(published) == aligned_ids &&
                q54_endpoint_ids(left, false) == left_ids && q54_endpoint_ids(right, false) == right_ids,
            "Q54 aligned add changed retained backing");
    check_q54_live_limbs(aligned_ids[0], aligned_ids[1]);
    const auto add = alloc::end_step();
    const auto peak = alloc::seal(alloc::Arm::split);
    retire_q54_allocation_publication(published, "Q54 aligned add publication survived retirement");
    require(peak == std::max(alignment.peak, add.peak) && alignment.limb_births >= 2 * site.left_q,
            "Q54 aligned add allocation misses alignment or add coverage");
    require(alloc::joint_attention_scratch_fits(peak), "Q54 aligned add and retained RMS audit exceed 416 MiB scratch");
    std::printf("Q54 aligned add allocation ssa=%u left=%u right=%u left_q=%u right_q=%u "
                "alignment=%zu add=%zu alignment_limb_births=%zu add_limb_births=%zu "
                "rms_audit_bytes=%zu joint_peak=%zu cap=%zu\n",
                 site.ssa, site.left, site.right, site.left_q, site.right_q,
                 alignment.peak, add.peak, alignment.limb_births, add.limb_births, alloc::persistent_rms_audit_bytes,
                 peak + alloc::persistent_rms_audit_bytes, alloc::scratch_cap);
    std::fflush(stdout);
}

void check_q54_modeled_product_allocations(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
    check_q54_modeled_attention_profile(context);
    check_no_keys(context);
    {
        auto provider = open_fixture(plan_path);
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad(), "Q54 product allocation provider did not consume exact EOF");
        check_generated_plan(plan, context);
        check_q54_bound_parameters(plan, context);
        for (const auto& attention : plan.attention) {
            const auto modeled = remap_q54_delayed_attention(attention, q54_reordered_attention_order(), true);
            check_q54_product_allocation_schedule(attention, modeled);
            check_q54_allocation_schedule_refusals(context, attention, modeled);
        }
    }  // Retire parsed plans before enabling allocation tracking.
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const std::string tag(32, 'a');
    alloc::enable();
    // Public deterministic polynomials; no generated secret, stock result, or registry.
    auto key = q54_public_hybrid_key(context, *params, tag);
    for (const auto& site : q54_allocation_sites) {
        if (site.op == delayed_product) {
            check_q54_product_allocation(context, *params, tag, key, site);
        }
    }
    for (const auto& site : q54_drop_allocation_sites) {
        check_q54_drop_allocation(context, *params, tag, site);
    }
    // Exact census above covers every site. Measure the first occurrence of
    // each remaining allocation shape, retaining operand order and aliasing.
    for (auto site = q54_allocation_sites.begin(); site != q54_allocation_sites.end(); ++site) {
        if (site->op == delayed_product ||
            std::any_of(q54_allocation_sites.begin(), site, [&](const auto& earlier) {
                return earlier.shape() == site->shape();
            })) {
            continue;
        }
        if (site->op == immediate_product) {
            check_q54_product_allocation(context, *params, tag, key, *site);
        } else {
            check_q54_aligned_add_allocation(context, *params, tag, *site);
        }
    }
    key.reset();
    alloc::disable();
    check_no_keys(context);
}
#endif

namespace odd_root = pllm::openfhe::odd_root_bound;

odd_root::Arena& q54_centered_arena() {
    static odd_root::Arena arena;
    return arena;
}

bool q54_centered_fit(odd_root::Bounds bounds) {
    return bounds.verdict() == odd_root::Verdict::Fit &&
           bounds.upper <= static_cast<uint64_t>(odd_root::cutoff);
}

template <class Check>
bool q54_check_centered_pair(const Check& check) {
    const auto scan = [&](unsigned component) {
        try {
            return check(component);
        } catch (...) {
            return false;
        }
    };
    const bool c0 = scan(0);
    const bool c1 = scan(1);
    return c0 && c1;
}

void check_q54_odd_root_bound(const CryptoContext<DCRTPoly>& context) {
    namespace bound = pllm::openfhe::odd_root_bound;
    namespace arithmetic = bound::detail;
    using bound::Layout;
    using bound::Limb;
    using bound::Verdict;
    static_assert(NATIVEINT == 64 && composed_ring == bound::max_degree);
    auto& arena = q54_centered_arena();
    constexpr Limb toy{8, 97, 8, Layout::BitReversedOddEvaluation};
    // Evaluation of +X at exponents 1,9,5,13,3,11,7,15, independently pinned.
    constexpr std::array<uint64_t, 8> x{8, 89, 79, 18, 27, 70, 12, 85};
    constexpr std::array<bound::Bounds, 4> toy_bounds{{
        {725450970865ULL, 725450970940ULL}, {26841685923400ULL, 26841685923475ULL},
        {725450970867ULL, 725450970942ULL}, {26841685923402ULL, 26841685923477ULL},
    }};
    for (const bool negative : {false, true}) {
        auto words = x;
        if (negative) {
            for (auto& word : words)
                word = toy.modulus - word;
        }
        std::array<int64_t, 8> real, imag{};
        std::copy(words.begin(), words.end(), real.begin());
        arithmetic::inverse_odd_ntt(real.data(), toy);
        const std::array<int64_t, 8> monomial{0, negative ? 96 : 1, 0, 0, 0, 0, 0, 0};
        require(real == monomial, "wrong odd-root inverse word order");
        for (const uint64_t h : {1, 37}) {
            for (std::size_t i = 0; i < toy.degree; ++i)
                real[i] = arithmetic::center_scale(monomial[i], toy.modulus, h);
            imag.fill(0);
            const auto error = arithmetic::positive_odd_transform(real.data(), imag.data(), toy.degree);
            for (std::size_t j = 0; j < toy.degree; ++j) {
                require((real[j] > 0) == ((j < 2 || j >= 6) != negative) &&
                            (imag[j] > 0) == ((j < 4) != negative),
                        "wrong odd-root transform sign or order");
            }
            const auto result = arena.check_centered(toy, toy, h, [&](std::size_t i) { return words[i]; });
            const auto expected = toy_bounds[2 * negative + (h == 37)];
            require(error == 37 && result.lower * toy.modulus <= h * bound::scale &&
                        h * bound::scale <= result.upper * toy.modulus &&
                        result.lower == expected.lower && result.upper == expected.upper &&
                        result.verdict() == Verdict::Fit && arena.cleared(),
                    "wrong Q54 toy enclosure or arena cleanup");
        }
    }
    // A permutation can still be canonical. Detect it by the known answer,
    // while validating the declared order as metadata at the checker boundary.
    std::array<int64_t, 8> permuted;
    std::copy(x.begin(), x.end(), permuted.begin());
    std::swap(permuted[1], permuted[2]);
    arithmetic::inverse_odd_ntt(permuted.data(), toy);
    require(permuted != std::array<int64_t, 8>{0, 1, 0, 0, 0, 0, 0, 0},
            "odd-root word permutation matched the known answer");

    const auto read = [&](std::size_t i) { return x[i]; };
    for (const auto wrong : {Limb{4, 97, 8, toy.layout}, Limb{8, 113, 8, toy.layout},
                             Limb{8, 97, 27, toy.layout}, Limb{8, 97, 8, Layout::Other}}) {
        expect_refusal(context, "wrong odd-root limb shape, modulus, root or layout", [&] {
            arena.check_centered(wrong, toy, 1, read);
        });
    }
    expect_refusal(context, "wrong odd-root limb shape, modulus, root or layout", [&] {
        const Limb nonprimitive{8, 97, 1, toy.layout};
        arena.check_centered(nonprimitive, nonprimitive, 1, read);
    });
    expect_refusal(context, "odd-root multiplier must be positive", [&] {
        arena.check_centered(toy, toy, 0, read);
    });
    expect_refusal(context, "noncanonical odd-root residue", [&] {
        arena.check_centered(toy, toy, 1, [&](std::size_t i) { return i == 7 ? toy.modulus : x[i]; });
    });
    require(arena.cleared(), "noncanonical odd-root residue left arena data");
    expect_refusal(context, "odd-root arena already in use", [&] {
        arena.check_centered(toy, toy, 1, [&](std::size_t i) {
            if (i == 7)
                arena.check_centered(toy, toy, 1, read);
            return x[i];
        });
    });
    require(arena.cleared(), "reentrant odd-root refusal left arena data");

    for (const bound::Bounds refusal : {bound::Bounds{bound::cutoff, bound::cutoff + 1},
                                        bound::Bounds{bound::cutoff + 1, bound::cutoff + 1}}) {
        for (const auto rejected : {0u, 1u, 2u}) {
            unsigned visits = 0;
            const bool fit = q54_check_centered_pair([&](unsigned component) {
                require(component == visits++, "wrong centered pair scan order");
                return q54_centered_fit(component == rejected ? refusal : bound::Bounds{0, bound::cutoff});
            });
            require(visits == 2 && fit == (rejected == 2), "wrong centered pair verdict control");
        }
    }
    for (const auto invalid : {0u, 1u}) {
        unsigned visits = 0;
        const bool fit = q54_check_centered_pair([&](unsigned component) {
            ++visits;
            return q54_centered_fit(arena.check_centered(toy, toy, 1, [&](std::size_t i) {
                return component == invalid && i == 7 ? toy.modulus : x[i];
            }));
        });
        require(!fit && visits == 2 && arena.cleared(), "wrong centered pair noncanonical control");
    }

    using arithmetic::UWide;
    constexpr auto cap = bound::cutoff;
    constexpr int64_t error = 656573;
    const auto at = [&](int64_t coordinate, uint64_t radius) {
        return arithmetic::enclose(arithmetic::square_norm(coordinate, 0), radius).verdict();
    };
    require(at(cap, 0) == Verdict::Fit && at(cap + 1, 0) == Verdict::DefiniteRejection &&
                at(cap - error, error) == Verdict::Fit && at(cap - error + 1, error) == Verdict::AmbiguousRefusal &&
                at(-cap, error) == Verdict::AmbiguousRefusal && at(cap + error, error) == Verdict::AmbiguousRefusal &&
                at(cap + error + 1, error) == Verdict::DefiniteRejection &&
                arithmetic::enclose(UWide{cap} * cap + 1, 0).upper == cap + 1,
            "wrong Q54 odd-root cutoff interval");
    const auto edge = arithmetic::coordinate_limit;
    const auto square = arithmetic::square_norm(-edge, edge);
    const auto outward = arithmetic::enclose(square, 0);
    require(UWide{outward.lower} * outward.lower <= square && square < UWide{outward.upper} * outward.upper,
            "wrong Q54 odd-root extreme coordinate interval");
    expect_refusal(context, "odd-root coordinate exceeds bound", [&] {
        arithmetic::multiply({arithmetic::twiddle_scale, 0}, {edge + 1, 0});
    });
    require(arithmetic::center_scale(48, toy.modulus, 1) == 48 * bound::scale / 97 &&
                arithmetic::center_scale(49, toy.modulus, 1) == -1 - 48 * bound::scale / 97 &&
                arithmetic::center_scale(96, toy.modulus, 1) == -1 - bound::scale / 97 &&
                arithmetic::center_scale(48, toy.modulus, 37) == 30 * bound::scale / 97,
            "wrong Q54 directed centered floor");

    constexpr Limb pinned{composed_ring, 4398128037889, 30665003, Layout::BitReversedOddEvaluation};
    constexpr uint64_t h = 4398126361939, magnitude = pinned.modulus / 2;
    constexpr bound::Bounds dense_bounds{18014092480022018ULL, 18014092481335165ULL};
    constexpr bound::Bounds concentrated_bounds{2935890503350928880ULL, 2935890503352242027ULL};
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    const auto p = params->GetParamsP();
    require(q.size() == 54 && p && generated_digest(q54_basis_words(q) + q54_basis_words(p->GetParams())) ==
                                      q54_ordered_basis_digest,
            "wrong Q54 odd-root ordered context basis");
    // Public one-limb stand-in for c1: normal OpenFHE coefficient-to-evaluation
    // conversion feeds the borrowed word accessor. No evaluator or key.
    NativePoly limb(q.at(28), Format::COEFFICIENT, true);
    const auto check = [&](uint64_t multiplier) {
        limb.SetFormat(Format::EVALUATION);
        const Limb observed{limb.GetLength(), limb.GetModulus().ConvertToInt(),
                            limb.GetParams()->GetRootOfUnity().ConvertToInt(),
                            limb.GetFormat() == Format::EVALUATION ? toy.layout : Layout::Other};
        const auto result = arena.check_centered(observed, pinned, multiplier,
            [&](std::size_t i) { return limb[i].ConvertToInt(); });
        require(arena.cleared(), "Q54 odd-root full-degree arena not wiped");
        return result;
    };
    const auto h_inverse = arithmetic::power_mod(h, pinned.modulus - 2, pinned.modulus);
    require(arithmetic::mul_mod(h, h_inverse, pinned.modulus) == 1, "wrong Q54 fixture alignment inverse");
    for (const uint64_t multiplier : {uint64_t{1}, h}) {
        limb.SetFormat(Format::COEFFICIENT);
        const auto base = arithmetic::mul_mod(magnitude, multiplier == 1 ? 1 : h_inverse, pinned.modulus);
        for (std::size_t i = 0; i < pinned.degree; ++i) {
            // Rudin–Shapiro sign: parity of the number of adjacent 11 pairs.
            bool negative = false;
            for (auto pairs = i & (i >> 1); pairs; pairs &= pairs - 1)
                negative = !negative;
            limb[i] = NativeInteger(negative ? pinned.modulus - base : base);
        }
        const auto result = check(multiplier);
        require(result.verdict() == Verdict::Fit && result.lower == dense_bounds.lower &&
                    result.upper == dense_bounds.upper, "wrong dense Q54 odd-root fixture bounds");
    }
    limb.SetFormat(Format::COEFFICIENT);
    for (std::size_t i = 0; i < pinned.degree; ++i)
        limb[i] = NativeInteger(magnitude);
    const auto result = check(1);
    require(result.verdict() == Verdict::DefiniteRejection && result.lower == concentrated_bounds.lower &&
                result.upper == concentrated_bounds.upper, "wrong concentrated Q54 odd-root fixture bounds");
    check_no_keys(context);
}

struct Q54RmsAlignment {
    uint16_t ssa;
    PackedOp op;
    uint16_t left, right, source, target;
    uint64_t prime, root, scalar;
};

// Delayed RMS schedule, in execution order. The parsed Norm wire pins the
// operation and operand IDs; its eager tower annotations are not used here.
constexpr std::array<Q54RmsAlignment, 8> q54_rms_alignments{{
    {39, PackedOp::Add,      36, 38, 51, 50, 4398053588993, 94922730, 4398054375459},
    {40, PackedOp::Multiply, 35, 37, 52, 51, 4398065909761,  7096396, 4398060142606},
    {44, PackedOp::Multiply, 37, 40, 51, 50, 4398053588993, 94922730, 4398054375459},
    {52, PackedOp::Multiply, 42, 44, 50, 49, 4398058045441, 17174341, 4398055161925},
    {60, PackedOp::Add,      39, 41, 50, 49, 4398058045441, 17174341, 4398055161925},
    {62, PackedOp::Add,      61, 45, 49, 48, 4398021869569, 22785833, 4398052278411},
    {66, PackedOp::Add,      65, 53, 48, 47, 4398086619137, 40936552, 4398082687462},
    {71, PackedOp::Multiply,  6, 70, 54, 47, 4398086619137, 40936552, 4398112834714},
}};

void check_q54_rms_alignment_edge(const CryptoContext<DCRTPoly>& context, const Q54RmsAlignment& edge,
                                  bool poison_trimmed, std::optional<Q54RmsAlignmentSide> split_side = std::nullopt) {
    namespace bound = pllm::openfhe::odd_root_bound;
    namespace arithmetic = bound::detail;
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto& q = params->GetElementParams()->GetParams();
    const auto m = edge.target;
    const auto n = edge.source;
    const auto d = edge.prime;
    const auto q0 = q.front()->GetModulus().ConvertToInt();
    require(q0 == 1152921504606584833ULL && q0 > d && n > m &&
                q[m]->GetModulus().ConvertToInt() == d &&
                q[m]->GetRootOfUnity().ConvertToInt() == edge.root &&
                params->GetModReduceFactor(m) == static_cast<double>(d),
            "wrong Q54 RMS alignment divisor basis");

    const bool multiply = edge.op == PackedOp::Multiply;
    const bool align_right = split_side == Q54RmsAlignmentSide::Right;
    const std::string tag(32, 'a');
    const auto high = synthetic_q54_operand(context, tag, n);
    const auto low = synthetic_q54_operand(context, tag, m);
    const auto& left = align_right ? low : high;
    const auto& right = align_right ? high : low;
    const auto source_scale = nominal_scale(context, 54 - n);
    const auto target_scale = nominal_scale(context, 54 - m);
    const auto state = [&](const Ciphertext<DCRTPoly>& value, uint16_t towers,
                           uint16_t components, uint16_t degree, double scale) {
        require(value->GetCryptoContext() == context && value->GetKeyTag() == tag,
                "wrong Q54 RMS alignment context or tag");
        check_q54_drop_state(value, {DelayedAction::Drop, edge.ssa, 0, 0, towers,
                                    static_cast<uint16_t>(54 - towers), components, degree, scale});
        if (split_side) {
            require(value->GetHopLevel() == 0 && value->GetScalingFactorInt() == 1 &&
                        value->GetMetadataMap() && value->GetMetadataMap()->empty(),
                    "wrong Q54 RMS alignment auxiliary metadata");
        }
    };
    state(high, n, 2, 1, source_scale);
    state(low, m, 2, 1, target_scale);
    const auto operand = params->GetScalingFactorRealBig(53 - m) / source_scale / source_scale;
    const volatile double product = operand * source_scale;
    require(product > 0x1p41 && product < 0x1p43 &&
                static_cast<uint64_t>(product + 0.5) == edge.scalar &&
                static_cast<uint64_t>(std::fma(operand, source_scale, 0.5)) == edge.scalar,
            "wrong Q54 RMS alignment scalar lift");
    ConstCiphertext<DCRTPoly> factor_input = high;
    const auto factors = LeveledSHECKKSRNS{}.GetElementForEvalMult(factor_input, operand);
    require(factors.size() == n, "wrong Q54 RMS alignment scalar shape");
    for (uint16_t tower = 0; tower < n; ++tower) {
        require(factors[tower].ConvertToInt() == edge.scalar % q[tower]->GetModulus().ConvertToInt(),
                "wrong Q54 RMS alignment stock factor");
    }

    // Choose scaled coefficient integers first, so both components hit the
    // half cells, negative wraps and a retained-prime quotient wrap exactly.
    const auto boundary = q54_drop_coefficients(d, q0, q[m - 1]->GetModulus().ConvertToInt());
    constexpr auto spacing = composed_ring / 16;
    const auto scaled_word = [&](std::size_t component, std::size_t i) -> DropInteger {
        if ((i + 1) % spacing != 0)
            return 0;
        const auto k = (i + 1) / spacing - 1;
        return component == 0 ? boundary[k] : 2 * DropInteger{d} - boundary[boundary.size() - 1 - k];
    };
    const auto poison = [&](std::size_t component, uint16_t tower) {
        // A nonzero constant at every discarded-above-divisor limb, distinct
        // by component and tower. Stock must trim these without dividing.
        return poison_trimmed && tower > m ? uint64_t{1} + tower + 54 * component : uint64_t{0};
    };
    const auto sample = [&](std::size_t component, uint16_t tower) {
        NativePoly limb(q[tower], Format::COEFFICIENT, true);
        const auto prime = limb.GetModulus().ConvertToInt();
        const auto inverse = arithmetic::power_mod(edge.scalar % prime, prime - 2, prime);
        require(arithmetic::mul_mod(edge.scalar % prime, inverse, prime) == 1,
                "wrong Q54 RMS fixture scalar inverse");
        for (std::size_t i = spacing - 1; i < composed_ring; i += spacing) {
            limb[i] = NativeInteger(arithmetic::mul_mod(q54_drop_word(scaled_word(component, i), prime), inverse,
                                                       prime));
        }
        limb.SetFormat(Format::EVALUATION);
        return limb;
    };
    const std::array first{sample(0, 0), sample(1, 0)};
    const std::array tail{sample(0, m), sample(1, m)};
    std::array<NativePoly, 2> last;
    if (split_side) {
        last = {sample(0, m - 1), sample(1, m - 1)};
    }
    const auto low_word = [&](std::size_t component) -> uint64_t {
        if (multiply)
            return component == 0;
        return split_side ? component + 1 : 0;
    };
    for (std::size_t component = 0; component < 2; ++component) {
        auto& limbs = high->GetElements()[component].GetAllElements();
        limbs[0] = first[component];
        limbs[m] = tail[component];
        if (split_side) {
            limbs[m - 1] = last[component];
        }
        for (uint16_t tower = m + 1; tower < n; ++tower) {
            for (std::size_t i = 0; i < composed_ring; ++i)
                limbs[tower][i] = NativeInteger(poison(component, tower));
        }
    }
    // A product uses the ring identity (1, 0); refined adds use nonzero
    // constants in both components so both inputs contribute.
    for (std::size_t component = 0; component < 2; ++component) {
        if (const auto word = low_word(component)) {
            for (auto& limb : low->GetElements()[component].GetAllElements()) {
                for (std::size_t i = 0; i < composed_ring; ++i)
                    limb[i] = NativeInteger(word);
            }
        }
    }
    const auto left_addresses = q54_drop_addresses(left);
    const auto right_addresses = q54_drop_addresses(right);
    std::set<std::uintptr_t> backings;
    for (const auto* addresses : {&left_addresses, &right_addresses}) {
        for (const auto& component : *addresses) {
            for (const auto address : component)
                require(address != 0 && backings.insert(address).second, "aliased Q54 RMS alignment limb");
        }
    }
    // Borrow tower m before the stock call, multiply its evaluation words
    // and invert with the same primitive used by Arena. This public fixture
    // retains both resulting coefficient lanes for the independent replay.
    const bound::Limb layout{composed_ring, d, edge.root, bound::Layout::BitReversedOddEvaluation};
    std::array<std::vector<int64_t>, 2> borrowed;
    const auto h = factors[m].ConvertToInt();
    for (std::size_t component = 0; component < borrowed.size(); ++component) {
        const auto& raw = high->GetElements()[component].GetElementAtIndex(m);
        auto& words = borrowed[component];
        words.resize(composed_ring);
        for (std::size_t i = 0; i < composed_ring; ++i) {
            const auto word = raw[i].ConvertToInt();
            require(word < d, "noncanonical Q54 RMS alignment borrowed word");
            words[i] = arithmetic::mul_mod(word, h, d);
        }
        arithmetic::inverse_odd_ntt(words.data(), layout);
    }
    if (align_right) {
        // Try cloning the left owner at SSA45 instead of the higher right owner.
        expect_refusal(context, "wrong Q54 modeled attention alignment direction", [&] {
            align_q54_attention_operand(context, *params, tag, left, left->GetElements()[0].GetNumOfElements(),
                                        right->GetElements()[0].GetNumOfElements());
        });
        // Exercise the same pre-drop guard as the explicit helper, at Q51.
        auto premature = high->Clone();
        context->EvalMultInPlace(premature, operand);
        context->GetScheme()->LevelReduceInternalInPlace(premature, n - m - 1);
        const auto lifted = params->GetScalingFactorRealBig(54 - n);
        check_q54_attention_owner(context, *params, tag, premature, {m + 1u, 2}, 1, 2, lifted);
        premature->SetScalingFactor(target_scale);
        expect_refusal(context, "continuation ciphertext differs from its scheduled CKKS state", [&] {
            check_q54_attention_owner(context, *params, tag, premature, {m + 1u, 2}, 1, 2, lifted);
        });
    }
    auto result = multiply ? context->EvalMultNoRelin(left, right) : context->EvalAdd(left, right);
    const auto check_output = [&](const Ciphertext<DCRTPoly>& value) {
        state(value, m, multiply ? 3 : 2, multiply ? 2 : 1, multiply ? target_scale * target_scale : target_scale);
    };
    check_output(result);
    if (split_side) {
        auto aligned = align_q54_attention_operand(context, *params, tag, high, n, m);
        const std::weak_ptr<CiphertextImpl<DCRTPoly>> clone = aligned;
        Ciphertext<DCRTPoly> split;
        if (multiply) {
            split = eval_q54_attention_raw_product(context, align_right ? left : aligned,
                                                    align_right ? aligned : right, aligned);
            require(!aligned && clone.expired(), "Q54 RMS alignment clone survived raw product before relin");
        } else if (align_right) {
            split = context->EvalAdd(left, aligned);
            aligned.reset();
            require(clone.expired(), "Q54 RMS right alignment clone survived add");
        } else {
            const auto* owner = aligned.get();
            const auto addresses = q54_drop_addresses(aligned);
            context->EvalAddInPlace(aligned, right);
            split = std::move(aligned);
            require(split.get() == owner && q54_drop_addresses(split) == addresses,
                    "Q54 RMS left alignment add replaced its clone");
        }
        check_output(split);
        const auto& expected = result->GetElements();
        const auto& actual = split->GetElements();
        for (std::size_t component = 0; component < expected.size(); ++component) {
            for (uint16_t tower = 0; tower < m; ++tower) {
                require(expected[component].GetElementAtIndex(tower).GetValues() ==
                            actual[component].GetElementAtIndex(tower).GetValues(),
                        "Q54 RMS stock and explicit alignment limb mismatch");
            }
        }
    }
    state(high, n, 2, 1, source_scale);
    state(low, m, 2, 1, target_scale);
    require(q54_drop_addresses(left) == left_addresses && q54_drop_addresses(right) == right_addresses,
            "Q54 RMS alignment replaced an input backing");

    // Independently recover the centered predivision tail from
    // h*X0 - d*Y0 (mod q0), using stock's returned coefficient minus the addend.
    const auto center = [](uint64_t word, uint64_t prime) -> DropInteger {
        return word > prime / 2 ? DropInteger{word} - prime : DropInteger{word};
    };
    for (std::size_t component = 0; component < 2; ++component) {
        const auto& source = high->GetElements()[component];
        const auto& target = low->GetElements()[component];
        for (uint16_t tower = 0; tower < n; ++tower) {
            const auto& limb = source.GetElementAtIndex(tower);
            for (std::size_t i = 0; i < composed_ring; ++i) {
                const auto expected = tower == 0 ? first[component][i].ConvertToInt()
                    : tower == m ? tail[component][i].ConvertToInt()
                    : split_side && tower == m - 1 ? last[component][i].ConvertToInt() : poison(component, tower);
                require(limb[i].ConvertToInt() == expected, "Q54 RMS alignment changed source coefficients");
                if (tower < m)
                    require(target.GetElementAtIndex(tower)[i].ConvertToInt() == low_word(component),
                             "Q54 RMS alignment changed target coefficients");
            }
        }
        auto x0 = first[component];
        auto y0 = result->GetElements()[component].GetElementAtIndex(0);
        x0.SetFormat(Format::COEFFICIENT);
        y0.SetFormat(Format::COEFFICIENT);
        for (std::size_t i = 0; i < composed_ring; ++i) {
            const auto scaled = scaled_word(component, i);
            const auto quotient = q54_round_drop(scaled, d);
            const auto addend = !multiply && i == 0 ? low_word(component) : 0;
            const auto y = y0[i].ConvertToInt();
            const auto recovered = center(q54_drop_word(DropInteger{edge.scalar} * x0[i].ConvertToInt() -
                                                         DropInteger{d} * (DropInteger{y} - addend), q0), q0);
            require(y == q54_drop_word(quotient + addend, q0) && recovered == scaled - d * quotient &&
                        recovered == center(borrowed[component][i], d),
                    "wrong Q54 RMS alignment recovered coefficient");
        }
        if (split_side) {
            // The fixture's quotient also crosses the last retained modulus.
            auto retained = result->GetElements()[component].GetElementAtIndex(m - 1);
            const auto prime = retained.GetModulus().ConvertToInt();
            retained.SetFormat(Format::COEFFICIENT);
            for (std::size_t i = 0; i < composed_ring; ++i) {
                const auto addend = !multiply && i == 0 ? low_word(component) : 0;
                const auto quotient = q54_round_drop(scaled_word(component, i), d);
                require(retained[i].ConvertToInt() == q54_drop_word(quotient + addend, prime),
                        "wrong Q54 RMS alignment retained-prime quotient");
            }
        }
    }
    if (multiply) {
        for (const auto& limb : result->GetElements()[2].GetAllElements()) {
            for (std::size_t i = 0; i < composed_ring; ++i)
                require(limb[i].ConvertToInt() == 0, "wrong Q54 RMS unkeyed convolution tail");
        }
    }
    check_no_keys(context);
}

void check_q54_rms_alignment_profile() {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 RMS alignment fixture requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    require(std::fegetround() == FE_TONEAREST && OpenFHEParallelControls.GetNumThreads() == 1,
            "wrong Q54 RMS alignment floating point or thread profile");
}

void check_q54_rms_alignment(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
    check_q54_rms_alignment_profile();
    auto provider = open_fixture(plan_path);
    {
        const auto plan = read_generated_q54_plan(provider, context);
        require(provider.eof() && !provider.bad(), "Q54 RMS alignment provider did not consume exact EOF");
        check_q54_bound_parameters(plan, context);
        require(plan.normalization.size() == 3, "wrong Q54 RMS alignment phase count");
        for (const auto& norm : plan.normalization) {
            require(norm.steps.size() == 72, "wrong Q54 RMS alignment Norm wire length");
            for (const auto& edge : q54_rms_alignments) {
                const auto& step = norm.steps.at(edge.ssa - 1);
                require(step.op == edge.op && step.left == edge.left && step.rhs == edge.right,
                        "wrong Q54 RMS alignment Norm wire edge");
            }
        }
    }
    for (const auto& edge : q54_rms_alignments)
        check_q54_rms_alignment_edge(context, edge, true);
    // Same exact full coefficient oracle with and without six poisoned limbs.
    check_q54_rms_alignment_edge(context, q54_rms_alignments.back(), false);
}

#include "q54_parser_rounding_operand.inc"

// Public constant polynomials exercise the same in-place ModReduce and
// pre/post observer as the evaluator, without creating keys or a client.
void check_q54_rms_rounding(const char* plan_path, const CryptoContext<DCRTPoly>& context) {
    require(OpenFHEParallelControls.GetNumThreads() == 1, "wrong Q54 RMS rounding thread profile");
    auto provider = open_fixture(plan_path);
    const auto plan = read_generated_q54_plan(provider, context, false, false, true);
    require(provider.eof() && !provider.bad(), "Q54 RMS rounding provider did not consume exact EOF");
    check_q54_bound_parameters(plan, context);
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const std::string tag(32, 'a');
    const auto begin = [&](Q54RmsAudit& audit, unsigned phase) {
        audit.begin_phase(phase, plan.normalization.at(phase).steps.at(71).coefficients,
                          plan.qkv.at(phase).diagonals);
    };
    {
        Q54RmsAudit corrupt(context, tag);
        begin(corrupt, 0);
        auto value = q54_rounding_operand(context, tag, 54, 53, 0);
        corrupt.observe(0, 33, Q54RmsDropEdge::Output, 33, true, *value);
        context->GetScheme()->ModReduceInternalInPlace(value, 1);
        auto& word = value->GetElements()[1].GetAllElements()[0][0];
        word = word == NativeInteger(0) ? NativeInteger(1) : NativeInteger(0);
        expect_refusal(context, "wrong Q54 RMS rounding retained component quotient", [&] {
            corrupt.observe(0, 33, Q54RmsDropEdge::Output, 33, false, *value);
        });
        expect_refusal(context, "incomplete Q54 RMS rounding phase", [&] { corrupt.finish_phase(); });
    }
    Q54RmsAudit audit(context, tag);
    unsigned serial = 0;
    for (unsigned phase = 0; phase < two_decode_phases; ++phase) {
        begin(audit, phase);
        const Q54DelayedRms schedule{phase, audit};
        const auto& norm = plan.normalization.at(phase);
        for (const auto& site : check_q54_delayed_rms_plan(norm, *params, audit.profile())) {
            auto value = q54_rounding_operand(context, tag, site.source, site.target, serial++);
            schedule.drop(context, *params, value, site, value->GetScalingFactor(), tag);
        }
        audit.finish_phase();
    }
    require(serial == 102, "wrong Q54 RMS rounding event count");
    audit.finish();
}

#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
#include "q54_parser_rms_allocations.inc"
#include "q54_parser_registry_allocations.inc"
#include "q54_parser_tail_allocations.inc"
#endif

std::string q54_delayed_admission(const PackedPlan& attention, const CryptoContext<DCRTPoly>& context,
                                  uint16_t phase, const pllm::openfhe::RecordDigest& inputs) {
    require(phase < two_decode_phases, "wrong Q54 delayed value phase");
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto q = q54_basis_words(params->GetElementParams()->GetParams());
    const auto p = q54_basis_words(params->GetParamsP()->GetParams());
    check_q54_delayed_basis(q, p, q54_basis_words(params->GetParamsQlHybrid(24)->GetParams()),
                            q54_basis_words(params->GetParamsQlHybrid(23)->GetParams()));
    const auto trace = q54_delayed_trace(attention, context);
    check_q54_delayed_trace(trace);
    admit_q54_delayed_liveness(attention);
    auto bytes = q54_delayed_parser_admission_prefix();
    // The common binding carries exact full plan/fixture pins and the 4/1/1
    // operand schedule. Bind the selected phase's actual fourfold pair too.
    append_u16_le(bytes, phase);
    bytes += digest_hex(inputs);
    bytes += q54_ordered_basis_digest;
    append_q54_le_word(bytes, q54_delayed_prime);
    append_q54_le_word(bytes, q54_delayed_estimate);
    append_q54_le_word(bytes, q54_delayed_cap);
    for (uint16_t word : {q54_delayed_rotation_scratch, q54_delayed_product_scratch, q54_delayed_scratch_cap,
                          uint16_t{q54_delayed_peak}, uint16_t{continuation_attention_live_tower_cap}}) {
        append_u16_le(bytes, word);
    }
    for (const auto& event : trace) {
        for (uint16_t word : {static_cast<uint16_t>(event.action), event.ssa, event.substep, event.index,
                              event.towers, event.level, event.components, event.degree}) {
            append_u16_le(bytes, word);
        }
        std::ostringstream scale(std::ios::binary);
        write_f64(scale, event.scale);
        bytes += scale.str();
    }
    return bytes;
}

std::string q54_reordered_admission(const PackedPlan& attention, const CryptoContext<DCRTPoly>& context,
                                    uint16_t phase, uint16_t head, const pllm::openfhe::RecordDigest& inputs,
                                    const Q54AttentionOrder& order) {
    require(order == q54_reordered_attention_order(), "wrong Q54 reordered attention execution order");
    require(head < 2, "wrong Q54 reordered attention head");
    // Reuse the pinned basis, state trace and prior scratch assumptions.
    // This extension quotes logical allocations only.
    auto bytes = q54_delayed_admission(attention, context, phase, inputs);
    bytes.front() = q54_reordered_selector;
    const auto remapped = remap_q54_delayed_attention(attention, order);
    const auto sibling = head == 0 ? q54_block.score_towers() : q54_block.residual_towers();
    const auto peak = admit_q54_reordered_attention(remapped, head, {1, 2}, sibling);
    require(peak == (head == 0 ? 412U : 389U), "wrong Q54 reordered attention tower peak");
    for (uint16_t word : {head, uint16_t{1}, uint16_t{2}, static_cast<uint16_t>(sibling),
                          static_cast<uint16_t>(peak)}) {
        append_u16_le(bytes, word);
    }
    for (const auto ssa : order) {
        append_u16_le(bytes, ssa);
    }
    return bytes;
}

void check_q54_reordered_parser(const char* plan_path, const char* fixture_path,
                                const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 reordered value fixture requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    auto provider = open_fixture(plan_path);
    const auto plan = read_generated_q54_plan(provider, context);
    auto client = open_fixture(fixture_path);
    auto fixture = read_generated_q54_client_fixture(client);
    require(provider.eof() && !provider.bad() && client.eof() && !client.bad(),
            "Q54 reordered value fixtures did not consume exact EOF");
    const auto inputs = consume_generated_q54_fixture(std::move(fixture),
        [](uint32_t, Q54RequestOperand, const std::vector<double>& slots) {
            std::ostringstream record(std::ios::binary);
            for (const auto slot : slots) {
                write_f64(record, slot);
            }
            return generated_digest_bytes(record.str());
        }, true);
    auto wrong_provider = open_fixture(fixture_path);
    expect_refusal(context, "generated Q54 provider plan pin differs", [&] {
        read_generated_q54_plan(wrong_provider, context);
    });
    const auto order = q54_reordered_attention_order();
    Q54AttentionOrder original{};
    std::iota(original.begin(), original.end(), 3);
    auto partial = original;
    std::rotate(partial.begin() + 31, partial.begin() + 43, partial.begin() + 44);
    const std::string challenge(32, 'c'), epoch(32, 'a');
    for (uint16_t phase = 0; phase < two_decode_phases; ++phase) {
        const auto& attention = plan.attention.at(phase);
        const auto remapped = remap_q54_delayed_attention(attention, order);
        check_q54_modeled_attention_profile(context);
        const auto schedule = Q54ModeledAttentionSchedule::admit(attention, plan.attention_profile);
        const auto& modeled = schedule.program();
        for (std::size_t i = 0; i < order.size(); ++i) {
            require(modeled.modeled.at(i).ssa == order[i], "wrong Q54 evaluator logical SSA order");
        }
        const auto& rotation = modeled.modeled.at(15 - 3);
        require(rotation.rotation_count == 2 && rotation.rotation_shift == 512,
                "wrong Q54 evaluator SSA15 key calls");
        expect_refusal(context, "wrong refined Q54 attention shape", [&] {
            Q54ModeledAttentionSchedule::admit(attention, Q54AttentionProfile::RefinedPre64);
        });
        for (const auto& [ssa, raw, output] : std::array<std::tuple<uint16_t, uint32_t, uint32_t>, 6>{{
                 {3, 43, 43}, {23, 43, 43}, {103, 28, 28}, {110, 28, 27}, {126, 24, 24}, {133, 24, 23},
             }}) {
            const auto& record = modeled.modeled.at(ssa - 3);
            require(record.ssa == ssa && record.raw == Q54AttentionState{raw, 2} &&
                        record.output == Q54AttentionState{output, raw == output ? 2u : 1u},
                    "wrong Q54 modeled attention parser state");
        }
        require(admit_q54_reordered_attention(modeled, 0, {1, 2}, q54_block.score_towers()) == 412 &&
                    admit_q54_reordered_attention(modeled, 1, {1, 2}, q54_block.residual_towers()) == 389,
                "wrong Q54 modeled attention parser peak");
        auto missing_fork = modeled;
        missing_fork.post_drops.at(110 - 3).clone = false;
        expect_refusal(context, "wrong Q54 modeled attention admission drop schedule", [&] {
            admit_q54_reordered_attention(missing_fork, 0, {1, 2}, q54_block.score_towers());
        });
        auto extra_use = modeled;
        ++extra_use.plan.uses.at(103);
        expect_refusal(context, "wrong packed attention post-drop owner", [&] {
            admit_q54_reordered_attention(extra_use, 0, {1, 2}, q54_block.score_towers());
        });
        auto wrong_rotation = attention;
        wrong_rotation.steps.at(55 - 3).rhs = 16;
        expect_refusal(context, "wrong Q54 modeled attention physical rotation", [&] {
            Q54ModeledAttentionSchedule::admit(wrong_rotation, plan.attention_profile);
        });
        auto wrong_weight = attention;
        wrong_weight.steps.at(105 - 3).rhs = 103;
        expect_refusal(context, "wrong Q54 modeled weight graph", [&] {
            Q54ModeledAttentionSchedule::admit(wrong_weight, plan.attention_profile);
        });
        auto wrong_alignment = attention;
        wrong_alignment.steps.at(29 - 3).left = 24;
        expect_refusal(context, "wrong Q54 modeled attention alignment", [&] {
            Q54ModeledAttentionSchedule::admit(wrong_alignment, plan.attention_profile);
        });
        require(remapped.plan.steps.at(31).left == 29 && remapped.plan.steps.at(31).rhs == 31 &&
                    remapped.plan.steps.at(32).left == 34 && remapped.plan.steps.at(32).rhs == 33,
                "wrong Q54 reordered attention operand order");
        for (const auto& refused : {original, partial}) {
            expect_refusal(context, "wrong Q54 modeled attention execution order", [&] {
                remap_q54_delayed_attention(attention, refused, true);
            });
            const auto wrong = remap_q54_delayed_attention(attention, refused);
            expect_refusal(context, "packed plan live RNS tower limit exceeded", [&] {
                admit_q54_reordered_attention(wrong, 0, {1, 2}, q54_block.score_towers());
            });
            expect_refusal(context, "wrong Q54 reordered attention execution order", [&] {
                q54_reordered_admission(attention, context, phase, 1, inputs[phase], refused);
            });
        }
        auto duplicate = order;
        duplicate[32] = duplicate[31];
        expect_refusal(context, "wrong Q54 reordered attention permutation", [&] {
            remap_q54_delayed_attention(attention, duplicate);
        });
        auto dependency = order;
        std::swap(dependency[31], dependency[32]);
        expect_refusal(context, "wrong Q54 reordered attention dependency", [&] {
            remap_q54_delayed_attention(attention, dependency);
        });
        auto layout = attention;
        ++layout.steps.front().towers;
        expect_refusal(context, "wrong Q54 reordered attention tower layout", [&] {
            remap_q54_delayed_attention(layout, order);
        });
        for (const auto held : std::array<std::initializer_list<uint16_t>, 3>{{{1}, {1, 1}, {1, 2, 2}}}) {
            expect_refusal(context, "wrong Q54 reordered attention coowners", [&] {
                admit_q54_reordered_attention(remapped, 0, held, q54_block.score_towers());
            });
        }
        expect_refusal(context, "wrong Q54 reordered attention coowners", [&] {
            admit_q54_reordered_attention(remapped, 1, {1, 2}, q54_block.score_towers());
        });
        for (uint16_t head = 0; head < 2; ++head) {
            const auto binding = q54_reordered_admission(attention, context, phase, head, inputs[phase], order);
            const auto challenged = binding + challenge;
            const auto offer = std::string(1, q54_reordered_epoch.admit) + challenged;
            std::istringstream admission(offer);
            require(q54_reordered_epoch.read_admission(admission, binding) == challenged &&
                        admission.peek() == std::char_traits<char>::eof(), "wrong Q54 reordered value admission");
            std::istringstream echo(challenged + epoch);
            std::ostringstream ack;
            const auto confirmed = q54_reordered_epoch.confirm_evaluator(challenged, echo, ack);
            require(confirmed.tag == epoch && echo.peek() == std::char_traits<char>::eof() &&
                        confirmed.session != q54_delayed_epoch.confirmation(challenged, epoch) &&
                        ack.str() == offer + q54_reordered_epoch.bound + digest_hex(confirmed.session),
                    "wrong Q54 reordered value epoch confirmation");
            const auto reject_echo = [&](const std::string& stale) {
                std::istringstream input(stale + challenge + epoch);
                std::ostringstream rejected;
                expect_refusal(context, "generated Q54 reordered value client binding mismatch", [&] {
                    q54_reordered_epoch.confirm_evaluator(challenged, input, rejected);
                });
                require(rejected.str() == offer, "Q54 reordered value refused echo received confirmation");
            };
            reject_echo(q54_delayed_admission(attention, context, phase, inputs[phase]));
            reject_echo(q54_reordered_admission(attention, context, phase, 1 - head, inputs[phase], order));
            const uint16_t other = (phase + 1) % two_decode_phases;
            reject_echo(q54_reordered_admission(plan.attention.at(other), context, other, head, inputs[other], order));
            const auto peak_word = binding.size() - 2 * (order.size() + 1);
            const auto last_state_byte = peak_word - 9;
            for (const auto offset : {std::size_t{1}, std::size_t{65}, last_state_byte, peak_word, binding.size() - 1}) {
                auto stale = binding;
                stale.at(offset) ^= 1;
                reject_echo(stale);
            }
            std::istringstream old_ack(std::string(1, q54_reordered_epoch.bound) +
                                       digest_hex(q54_delayed_epoch.confirmation(challenged, epoch)));
            std::ostringstream request;
            expect_refusal(context, "generated Q54 reordered value evaluator did not confirm the key epoch binding", [&] {
                q54_reordered_epoch.bind_client(request, old_ack, challenged, epoch);
            });
            require(request.str() == challenged + epoch, "Q54 reordered value wrote beyond the unconfirmed echo");
        }
    }
    check_no_keys(context);
}

void check_q54_delayed_parser(const char* plan_path, const char* fixture_path,
                              const CryptoContext<DCRTPoly>& context) {
#if defined(WITH_REDUCED_NOISE)
    require(false, "the Q54 delayed value fixture requires the unreduced-noise build profile");
#endif
    static_assert(NATIVEINT == 64 && std::numeric_limits<double>::is_iec559 &&
                  std::numeric_limits<double>::digits == 53);
    auto provider = open_fixture(plan_path);
    const auto plan = read_generated_q54_plan(provider, context);
    auto client = open_fixture(fixture_path);
    auto fixture = read_generated_q54_client_fixture(client);
    require(provider.eof() && !provider.bad() && client.eof() && !client.bad(),
            "Q54 delayed value fixtures did not consume exact EOF");
    const auto inputs = consume_generated_q54_fixture(std::move(fixture),
        [](uint32_t, Q54RequestOperand, const std::vector<double>& slots) {
            std::ostringstream record(std::ios::binary);
            for (double slot : slots) {
                require(std::isfinite(slot), "nonfinite Q54 delayed value input");
                write_f64(record, slot);
            }
            return generated_digest_bytes(record.str());
        }, true);
    const auto& attention = plan.attention.at(0);
    const auto trace = q54_delayed_trace(attention, context);
    check_q54_delayed_trace(trace);
    const auto reject_trace = [&](auto change, const char* diagnostic) {
        auto wrong = trace;
        change(wrong);
        expect_refusal(context, diagnostic, [&] { check_q54_delayed_trace(wrong); });
    };
    reject_trace([](auto& t) { std::swap(t[10], t[11]); }, "wrong Q54 delayed value event order");
    reject_trace([](auto& t) { t.erase(t.begin() + 11); }, "wrong Q54 delayed value event count");
    reject_trace([](auto& t) { t.push_back(t[11]); }, "wrong Q54 delayed value event count");
    reject_trace([](auto& t) { std::swap(t[6], t[7]); }, "wrong Q54 delayed value event order");
    for (auto field : {&DelayedEvent::towers, &DelayedEvent::level, &DelayedEvent::components,
                       &DelayedEvent::degree, &DelayedEvent::index}) {
        reject_trace([&](auto& t) { ++(t[10].*field); }, "wrong Q54 delayed value state");
    }
    reject_trace([](auto& t) { t[4].scale = q54_delayed_a24; }, "wrong Q54 delayed value scale");
    reject_trace([](auto& t) { t[11].scale *= 1 + 1e-10; }, "wrong Q54 delayed value rescale drift");
    auto wrong_schedule = attention;
    --wrong_schedule.steps[129].rhs;
    expect_refusal(context, "wrong generated Q54 value suffix", [&] { q54_delayed_trace(wrong_schedule, context); });
    const auto params = std::static_pointer_cast<CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    const auto q = q54_basis_words(params->GetElementParams()->GetParams());
    const auto p = q54_basis_words(params->GetParamsP()->GetParams());
    auto q24 = q.substr(0, 24 * 16);
    std::rotate(q24.begin(), q24.begin() + 16, q24.begin() + 32);
    expect_refusal(context, "wrong Q54 delayed value ordered basis", [&] {
        check_q54_delayed_basis(q, p, q24, q.substr(0, 23 * 16));
    });
    expect_refusal(context, "wrong Q54 delayed value phase", [&] {
        q54_delayed_admission(attention, context, two_decode_phases, inputs[0]);
    });

    const std::string challenge(32, 'c'), epoch(32, 'a');
    const auto common = q54_admission_binding(false, true, false, false, true);
    for (uint16_t phase = 0; phase < two_decode_phases; ++phase) {
        const auto binding = q54_delayed_admission(plan.attention.at(phase), context, phase, inputs[phase]);
        expect_refusal(context, "packed plan live RNS tower limit exceeded", [&] {
            admit_q54_delayed_liveness(plan.attention.at(phase), {1, 2});
        });
        const auto challenged = binding + challenge;
        std::istringstream received(std::string(1, q54_delayed_epoch.admit) + challenged);
        require(q54_delayed_epoch.read_admission(received, binding) == challenged &&
                    received.peek() == std::char_traits<char>::eof(),
                "wrong Q54 delayed value admission frame");
        const auto session = q54_delayed_epoch.confirmation(challenged, epoch);
        require(session != q54_fourfold_epoch.confirmation(challenged, epoch) &&
                    session != q54_early_value_epoch.confirmation(challenged, epoch),
                "wrong Q54 delayed value epoch domain");
        std::istringstream echo(challenged + epoch);
        std::ostringstream ack;
        const auto confirmed = q54_delayed_epoch.confirm_evaluator(challenged, echo, ack);
        const auto offer = std::string(1, q54_delayed_epoch.admit) + challenged;
        require(confirmed.tag == epoch && confirmed.session == session && echo.peek() == std::char_traits<char>::eof() &&
                    ack.str() == offer + q54_delayed_epoch.bound + digest_hex(session),
                "wrong Q54 delayed value epoch confirmation");
        const auto reject_echo = [&](const std::string& wrong) {
            std::istringstream stale(wrong + challenge + epoch);
            std::ostringstream refused;
            expect_refusal(context, "generated Q54 delayed value client binding mismatch", [&] {
                q54_delayed_epoch.confirm_evaluator(challenged, stale, refused);
            });
            require(refused.str() == offer, "Q54 delayed value refused echo received confirmation");
        };
        reject_echo(common);
        reject_echo(q54_admission_binding(false, true, false, false, true, true));
        const uint16_t other = (phase + 1) % two_decode_phases;
        reject_echo(q54_delayed_admission(plan.attention.at(other), context, other, inputs[other]));
        // Provider pin, fixture pin, common schedule, phase input, basis,
        // budget and state: changing any region invalidates the exact echo.
        for (const auto offset : {std::size_t{1}, std::size_t{65}, std::size_t{129}, common.size() + 2,
                                   common.size() + 66, common.size() + 138, binding.size() - 1}) {
            auto wrong = binding;
            wrong.at(offset) ^= 1;
            reject_echo(wrong);
        }
        std::istringstream old_ack(std::string(1, q54_delayed_epoch.bound) +
                                   digest_hex(q54_fourfold_epoch.confirmation(challenged, epoch)));
        std::ostringstream request;
        expect_refusal(context, "generated Q54 delayed value evaluator did not confirm the key epoch binding", [&] {
            q54_delayed_epoch.bind_client(request, old_ack, challenged, epoch);
        });
        require(request.str() == challenged + epoch, "Q54 delayed value wrote beyond the unconfirmed echo");
    }
    check_q54_delayed_public_drop(context, trace);
    check_no_keys(context);
}

void check_refusals(const char* plan_path, const char* client_path, const CryptoContext<DCRTPoly>& context) {
    constexpr auto plan_pin = "generated Q54 provider plan pin differs";
    constexpr auto client_pin = "generated Q54 client fixture pin differs";
    {
        auto wire = open_fixture(client_path);
        expect_refusal(context, plan_pin, [&] { read_generated_q54_plan(wire, context); });
    }
    {
        auto wire = open_fixture(plan_path);
        expect_refusal(context, client_pin, [&] { read_generated_q54_client_fixture(wire); });
    }

    auto file = open_fixture(plan_path);
    auto bytes = read_generated_payload(file, q54_generated_plan_bytes, digest_hex(q54_generated_plan_digest).c_str(),
                                        plan_pin);
    auto reject_plan = [&] {
        std::istringstream wire(bytes, std::ios::binary);
        expect_refusal(context, plan_pin, [&] { read_generated_q54_plan(wire, context); });
    };
    bytes.at(0) ^= 1;
    reject_plan();  // Same length, wrong digest.
    bytes.at(0) ^= 1;
    const auto last = bytes.back();
    bytes.pop_back();
    reject_plan();
    bytes.push_back(last);
    bytes.push_back('\0');
    reject_plan();
    {
        // Exercise exact inner EOF independently of the outer byte pin.
        std::istringstream wire(bytes, std::ios::binary);
        expect_refusal(context, "evaluation key record did not end at the expected length",
                       [&] { decode_generated_q54_plan(wire, context); });
    }
    bytes.pop_back();
    // Direct decoder negatives use the same private seam as the pinned reader.
    // Keep the public pin fixed; these cases isolate the structural guards.
    constexpr std::size_t first = 85, second = 68158957, third = 85986175, append = first + 6;
    auto reject_header = [&](const char* diagnostic) {
        std::istringstream wire(bytes.substr(0, first + 28), std::ios::binary);
        expect_refusal(context, diagnostic, [&] { decode_generated_q54_plan(wire, context); });
    };
    std::rotate(bytes.begin() + first, bytes.begin() + second, bytes.begin() + third);
    reject_plan();
    reject_header("wrong generated Q54 phase or append");
    std::rotate(bytes.begin() + first, bytes.begin() + first + (third - second), bytes.begin() + third);
    bytes.at(append) ^= 1;
    reject_plan();
    reject_header("wrong generated Q54 phase or append");
    auto fixture = open_fixture(client_path);
    auto client = read_generated_payload(fixture, q54_generated_fixture_bytes, q54_generated_fixture_digest, client_pin);
    auto reject_fixture = [&] {
        std::istringstream wire(client, std::ios::binary);
        expect_refusal(context, client_pin, [&] { read_generated_q54_client_fixture(wire); });
    };
    client.at(0) ^= 1;
    reject_fixture();
    client.at(0) ^= 1;
    const auto client_last = client.back();
    client.pop_back();
    reject_fixture();
    client.push_back(client_last);
    client.push_back('\0');
    reject_fixture();
}

#include "q54_parser_delayed_reply.inc"
#include "q54_parser_refined.inc"
#include "q54_parser_k4_sealed.inc"
#include "q54_parser_k4_rounding.inc"
#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
#include "q54_parser_k4_rms_allocations.inc"
#endif

void check_trained_q54_k4_parser(const char* provider_path, const char* fixture_path, const char* launch_path,
                                const CryptoContext<DCRTPoly>& context) {
    auto launch_file = open_fixture(launch_path);
    const auto launch = read_q54_trained_launch(launch_file);
    {
        auto provider = open_fixture(provider_path);
        const auto plan = read_trained_q54_k4_plan(provider, context, launch);
        require(plan.attention_profile == Q54AttentionProfile::RefinedPre64 &&
                    plan.normalization.size() == two_decode_phases, "wrong trained K4 parsed profile");
        const std::string epoch(32, 'a');
        Q54RmsAudit audit(context, epoch, Q54RmsProfile::TrainedK4);
        begin_q54_modeled_prefix(context, epoch, Q54RoleProfile::TrainedK4Pre64, audit, plan, 0);
    }
    {
        auto fixture = open_fixture(fixture_path);
        require(read_trained_q54_client_fixture(fixture, launch).trained(), "wrong trained K4 fixture profile");
    }

    auto wrong = launch;
    wrong.provider.front() ^= 1;
    expect_refusal(context, "trained sealed K4 Q54 provider plan digest differs", [&] {
        auto provider = open_fixture(provider_path);
        read_trained_q54_k4_plan(provider, context, wrong);
    });
    wrong = launch;
    wrong.operand.front() ^= 1;
    expect_refusal(context, "wrong sealed K4 Q54 operand binding", [&] {
        auto provider = open_fixture(provider_path);
        decode_generated_q54_k4_plan(provider, context, &wrong);
    });
    expect_refusal(context, "wrong sealed K4 Q54 manifest", [&] {
        auto provider = open_fixture(provider_path);
        decode_generated_q54_k4_plan(provider, context);
    });
    wrong = launch;
    wrong.fixture.front() ^= 1;
    expect_refusal(context, "trained Q54 client fixture digest differs", [&] {
        auto fixture = open_fixture(fixture_path);
        read_trained_q54_client_fixture(fixture, wrong);
    });
    {
        auto file = open_fixture(launch_path);
        std::string wire(std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{});
        const auto short_wire = wire.substr(1);
        expect_refusal(context, "invalid trained Q54 launch record", [&] {
            std::istringstream shortened(short_wire);
            read_q54_trained_launch(shortened);
        });
        expect_refusal(context, "evaluation key record did not end at the expected length", [&] {
            std::istringstream trailing(wire + '\0');
            read_q54_trained_launch(trailing);
        });
        wire.replace(0, sizeof(q54_generated_operand_binding) - 1,
                     q54_generated_operand_binding, sizeof(q54_generated_operand_binding) - 1);
        expect_refusal(context, "trained Q54 launch cannot use generated inputs", [&] {
            std::istringstream generated(wire);
            read_q54_trained_launch(generated);
        });
    }
    constexpr auto role = Q54RoleProfile::TrainedK4Pre64;
    const auto bind = [&](const Q54TrainedLaunch& identity) {
        return q54_admission_binding(false, true, false, false, true, false, role, &identity);
    };
    const auto expected = bind(launch);
    for (auto word : {&Q54TrainedLaunch::operand, &Q54TrainedLaunch::provider,
                      &Q54TrainedLaunch::fixture, &Q54TrainedLaunch::nonce}) {
        wrong = launch;
        (wrong.*word).front() ^= 1;
        std::istringstream reply(std::string(1, q54_trained_k4_epoch.admit) + bind(wrong) +
                                 std::string(q54_trained_k4_epoch.challenge_bytes, 'a'));
        expect_refusal(context, q54_trained_k4_epoch.error(" evaluator binding mismatch"), [&] {
            q54_trained_k4_epoch.read_admission(reply, expected);
        });
    }
    check_no_keys(context);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view selector = argc > 1 ? argv[1] : "";
    const bool parser = argc == 4 && selector == "check_q54_generated_parser";
    const bool delayed = argc == 4 && selector == "check_generated_q54_delayed_value_parser";
    const bool reordered = argc == 4 && selector == "check_generated_q54_reordered_value_parser";
    const bool refined = argc == 3 && selector == "check_generated_q54_refined_parser";
    const bool refined_k4 = argc == 3 && selector == "check_generated_q54_refined_k4_parser";
    const bool k4_sealed = argc == 3 && selector == "check_generated_q54_k4_sealed_parser";
    const bool trained_k4 = argc == 5 && selector == "check_trained_q54_k4_sealed_parser";
    const bool k4_rounding = argc == 3 && selector == "check_generated_q54_k4_rms_rounding";
    const bool refined_k1_alignment = argc == 3 && selector == "check_generated_q54_refined_k1_rms_alignment";
    const bool refined_k4_alignment = argc == 3 && selector == "check_generated_q54_refined_k4_rms_alignment";
    const bool drop = argc == 3 && selector == "check_generated_q54_public_centered_drop";
    const bool ssa3_drop = argc == 3 && selector == "check_generated_q54_ssa3_public_drop";
    const bool ssa15_rotation = argc == 3 && selector == "check_generated_q54_ssa15_rotation";
    const bool modeled_rotations = argc == 3 && selector == "check_generated_q54_modeled_rotations";
    const bool split_product = argc == 3 && selector == "check_generated_q54_split_product";
#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
    const bool ssa15_allocations = argc == 3 && selector == "check_generated_q54_ssa15_allocations";
    const bool modeled_allocations = argc == 3 && selector == "check_generated_q54_modeled_rotation_allocations";
    const bool product_allocations = argc == 3 && selector == "check_generated_q54_modeled_product_allocations";
    const bool rms_allocations = argc == 3 && selector == "check_generated_q54_rms_allocations";
    const bool k4_rms_allocations = argc == 3 && selector == "check_generated_q54_k4_rms_allocations";
    const bool raw_prefix_allocations = argc == 2 && selector == "check_generated_q54_raw_prefix_allocations";
    const bool registry_allocations = argc == 2 && selector == "check_generated_q54_registry_allocations";
    const bool tail_allocations = argc == 3 && selector == "check_generated_q54_tail_allocations";
    if (!ssa15_allocations && !modeled_allocations && !product_allocations && !rms_allocations &&
            !k4_rms_allocations && !raw_prefix_allocations && !registry_allocations && !tail_allocations) {
        std::cerr << "usage: q54-parser-allocations check_generated_q54_ssa15_allocations PROVIDER_PLAN\n"
                     "       q54-parser-allocations check_generated_q54_modeled_rotation_allocations PROVIDER_PLAN\n"
                     "       q54-parser-allocations check_generated_q54_modeled_product_allocations PROVIDER_PLAN\n"
                     "       q54-parser-allocations check_generated_q54_rms_allocations PROVIDER_PLAN\n"
                     "       q54-parser-allocations check_generated_q54_k4_rms_allocations K4_SEALED_PROVIDER_PLAN\n"
                     "       q54-parser-allocations check_generated_q54_raw_prefix_allocations\n"
                     "       q54-parser-allocations check_generated_q54_registry_allocations\n"
                     "       q54-parser-allocations check_generated_q54_tail_allocations PROVIDER_PLAN\n";
        return 2;
    }
#else
    constexpr bool ssa15_allocations = false;
    constexpr bool modeled_allocations = false;
    constexpr bool product_allocations = false;
    constexpr bool rms_allocations = false;
    constexpr bool k4_rms_allocations = false;
    constexpr bool raw_prefix_allocations = false;
    constexpr bool registry_allocations = false;
    constexpr bool tail_allocations = false;
#endif
    const bool odd_root = argc == 2 && selector == "check_generated_q54_odd_root_bound";
    const bool value_masks = argc == 2 && selector == "check_generated_q54_value_masks";
    const bool rms_alignment = argc == 3 && selector == "check_generated_q54_rms_alignment";
    const bool rms_rounding = argc == 3 && selector == "check_generated_q54_rms_rounding";
    const bool prefix = argc == 2 && selector == "check_generated_q54_prefix_boundaries";
    const bool tail = argc == 2 && selector == "check_generated_q54_tail_boundaries";
    const bool reply = argc == 2 && selector == "check_generated_q54_reply_retirement";
    if (!parser && !delayed && !reordered && !refined && !refined_k4 && !k4_sealed && !trained_k4 && !k4_rounding &&
            !refined_k1_alignment &&
            !refined_k4_alignment && !drop && !ssa3_drop && !ssa15_rotation && !ssa15_allocations &&
            !modeled_rotations && !modeled_allocations && !product_allocations && !split_product && !odd_root && !value_masks &&
            !rms_alignment && !rms_rounding && !rms_allocations && !k4_rms_allocations &&
            !raw_prefix_allocations && !registry_allocations &&
            !tail_allocations &&
            !prefix && !tail && !reply) {
        std::cerr << "usage: q54-parser check_q54_generated_parser PROVIDER_PLAN CLIENT_FIXTURE\n"
                     "       q54-parser check_generated_q54_delayed_value_parser PROVIDER_PLAN CLIENT_FIXTURE\n"
                     "       q54-parser check_generated_q54_reordered_value_parser PROVIDER_PLAN CLIENT_FIXTURE\n"
                     "       q54-parser check_generated_q54_refined_parser REFINED_PLAN\n"
                     "       q54-parser check_generated_q54_refined_k4_parser REFINED_K4_PLAN\n"
                     "       q54-parser check_generated_q54_k4_sealed_parser K4_SEALED_PROVIDER_PLAN\n"
                     "       q54-parser check_trained_q54_k4_sealed_parser PROVIDER_PLAN CLIENT_FIXTURE LAUNCH\n"
                     "       q54-parser check_generated_q54_k4_rms_rounding K4_SEALED_PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_refined_k1_rms_alignment REFINED_PLAN\n"
                     "       q54-parser check_generated_q54_refined_k4_rms_alignment REFINED_K4_PLAN\n"
                     "       q54-parser check_generated_q54_public_centered_drop PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_ssa3_public_drop PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_ssa15_rotation PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_modeled_rotations PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_split_product PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_odd_root_bound\n"
                     "       q54-parser check_generated_q54_value_masks\n"
                     "       q54-parser check_generated_q54_rms_alignment PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_rms_rounding PROVIDER_PLAN\n"
                     "       q54-parser check_generated_q54_prefix_boundaries\n"
                     "       q54-parser check_generated_q54_tail_boundaries\n"
                     "       q54-parser check_generated_q54_reply_retirement\n";
        return 2;
    }
    try {
        require_no_evaluation_keys();
        if (parser) {
            check_wrong_context(argv[2]);
        }
        {
            const auto context = refresh_context(continuation_extra_tower_profile, composed_ring, refresh_slots,
                                                 HEStd_128_classic, 54);
            context->Enable(LEVELEDSHE);
            check_no_keys(context);
            if (parser) {
                {
                    auto provider = open_fixture(argv[2]);
                    auto plan = read_generated_q54_plan(provider, context);
                    require(provider.eof() && !provider.bad(), "Q54 provider did not consume exact EOF");
                    check_generated_plan(plan, context);
                    check_q54_bound_parameters(plan, context);
                    check_q54_public_acquisition(plan, context);
                    check_q54_rotation_parity_boundaries(plan, context);
                    check_q54_fourfold_boundaries(plan, context);
                    check_q54_early_value_boundaries(plan, context);
                    auto client = open_fixture(argv[3]);
                    auto verified = read_generated_q54_client_fixture(client);
                    require(client.eof() && !client.bad(), "Q54 client did not consume exact EOF");
                    check_generated_q54_fixture(std::move(verified), context);
                }
                check_refusals(argv[2], argv[3], context);
                check_generated_q54_epoch(context);
            } else if (delayed) {
                check_q54_delayed_parser(argv[2], argv[3], context);
            } else if (reordered) {
                check_q54_reordered_parser(argv[2], argv[3], context);
            } else if (refined || refined_k4) {
                check_q54_refined_parser(argv[2], context, refined_k4);
            } else if (k4_sealed) {
                check_q54_k4_sealed_parser(argv[2], context);
            } else if (trained_k4) {
                check_trained_q54_k4_parser(argv[2], argv[3], argv[4], context);
            } else if (k4_rounding) {
                check_q54_k4_rms_rounding(argv[2], context);
            } else if (refined_k1_alignment || refined_k4_alignment) {
                check_q54_refined_rms_alignment(argv[2], context, refined_k4_alignment ? q54_refined_k4 : q54_refined_k1);
            } else if (drop) {
                check_q54_public_centered_drop(argv[2], context);
            } else if (ssa3_drop) {
                check_q54_ssa3_public_drop(argv[2], context);
            } else if (ssa15_rotation || ssa15_allocations) {
                check_q54_ssa15_rotation(argv[2], context);
            } else if (modeled_rotations || modeled_allocations) {
                check_q54_modeled_rotations(argv[2], context);
            } else if (split_product) {
                check_q54_split_product(argv[2], context);
#ifdef PLLM_OPENFHE_Q54_ALLOCATIONS
            } else if (product_allocations) {
                check_q54_modeled_product_allocations(argv[2], context);
            } else if (rms_allocations) {
                check_q54_rms_allocations(argv[2], context);
            } else if (k4_rms_allocations) {
                check_q54_k4_rms_allocations(argv[2], context);
            } else if (raw_prefix_allocations) {
                check_q54_raw_prefix_allocations(context);
            } else if (registry_allocations) {
                check_generated_q54_registry_allocations(context);
            } else if (tail_allocations) {
                check_q54_tail_allocations(argv[2], context);
#endif
            } else if (odd_root) {
                check_q54_odd_root_bound(context);
            } else if (value_masks) {
                check_generated_q54_value_masks(context);
            } else if (rms_alignment) {
                check_q54_rms_alignment(argv[2], context);
            } else if (rms_rounding) {
                check_q54_rms_rounding(argv[2], context);
            } else if (prefix) {
                check_generated_q54_prefix_boundaries(context);
            } else if (tail) {
                check_generated_q54_tail_boundaries(context);
            } else {
                check_generated_q54_reply_retirement(context);
                check_q54_private_delayed_reply(context);
                check_generated_q54_endpoint_boundaries(context);
#ifdef __APPLE__
                check_generated_q54_descriptor_boundaries(context);
#endif
            }
            check_no_keys(context);
        }
        CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();
        require_no_evaluation_keys();
        std::cout << "PASS " << selector << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
