// Standalone translation unit: reuse the private readers without exporting
// the probe ABI or adding a selector to any production target.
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
    auto bytes = read_generated_payload(file, q54_generated_plan_bytes, q54_generated_plan_digest, plan_pin);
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
    constexpr std::string_view selector = "check_q54_generated_parser";
    if (argc != 4 || std::string_view(argv[1]) != selector) {
        std::cerr << "usage: q54-parser " << selector << " PROVIDER_PLAN CLIENT_FIXTURE\n";
        return 2;
    }
    try {
        require_no_evaluation_keys();
        check_wrong_context(argv[2]);
        {
            const auto context = refresh_context(continuation_extra_tower_profile, composed_ring, refresh_slots,
                                                 HEStd_128_classic, 54);
            context->Enable(LEVELEDSHE);
            check_no_keys(context);
            {
                auto provider = open_fixture(argv[2]);
                auto plan = read_generated_q54_plan(provider, context);
                require(provider.eof() && !provider.bad(), "Q54 provider did not consume exact EOF");
                check_generated_plan(plan, context);
                auto client = open_fixture(argv[3]);
                require(read_generated_q54_client_fixture(client).size() == 196608 &&
                            client.eof() && !client.bad(), "Q54 client did not consume exact EOF");
            }
            check_no_keys(context);
            check_refusals(argv[2], argv[3], context);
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
