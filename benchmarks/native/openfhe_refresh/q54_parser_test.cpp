// Standalone translation unit: reuse the private readers without exporting
// the probe ABI or adding a selector to any production target.
#ifndef PLLM_OPENFHE_Q54_REPLY_TEST
#error "Build the parser fixture and eval_key_ingress.cpp with -DPLLM_OPENFHE_Q54_REPLY_TEST"
#endif

#define PLLM_OPENFHE_Q54_PARSER_TEST
#include "provider_probe.cpp"

#include <string_view>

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

    const auto skip_digest = [&](uint64_t word) {
        auto skip = synthetic_q54_operand(context, epoch, 20);
        skip->GetElements().front().GetAllElements().front()[0] = NativeInteger(word);
        std::stringstream wire(std::ios::in | std::ios::out | std::ios::binary);
        const auto written = write_q54_request_operand(wire, context, epoch, 0, Q54RequestOperand::Skip, skip);
        skip.reset();
        RecordDigest verified{};
        auto decoded = read_q54_request_operand(wire, context, epoch, 0, Q54RequestOperand::Skip, &verified);
        require_end_of_key_stream(wire);
        require(written == verified, "Q54 request transcript did not bind verified frame");
        return verified;
    };
    const auto input = bind_q54_reply_inputs(session, skip_digest(0));
    require(input != bind_q54_reply_inputs(session, skip_digest(1)), "changed Q54 ciphertext replayed input digest");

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
    auto client = read_generated_q54_client_fixture(fixture);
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

}  // namespace

int main(int argc, char** argv) {
    const std::string_view selector = argc > 1 ? argv[1] : "";
    const bool parser = argc == 4 && selector == "check_q54_generated_parser";
    const bool prefix = argc == 2 && selector == "check_generated_q54_prefix_boundaries";
    const bool tail = argc == 2 && selector == "check_generated_q54_tail_boundaries";
    const bool reply = argc == 2 && selector == "check_generated_q54_reply_retirement";
    if (!parser && !prefix && !tail && !reply) {
        std::cerr << "usage: q54-parser check_q54_generated_parser PROVIDER_PLAN CLIENT_FIXTURE\n"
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
                    auto client = open_fixture(argv[3]);
                    require(read_generated_q54_client_fixture(client).size() == 196608 &&
                                client.eof() && !client.bad(), "Q54 client did not consume exact EOF");
                }
                check_refusals(argv[2], argv[3], context);
            } else if (prefix) {
                check_generated_q54_prefix_boundaries(context);
            } else if (tail) {
                check_generated_q54_tail_boundaries(context);
            } else {
                check_generated_q54_reply_retirement(context);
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
