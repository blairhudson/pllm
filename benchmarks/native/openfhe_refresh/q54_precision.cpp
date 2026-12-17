// Local generated-data experiment only. Reuse the probe's packed evaluator
// without exposing another provider profile or loading a trained plan.
#define PLLM_OPENFHE_Q54_PARSER_TEST
#include "provider_probe.cpp"

namespace {
void measure(std::istream& input, const std::string& arm) {
    const bool compact = arm == "compact48";
    const bool wide = compact || arm == "composed48";
    const bool composed = arm != "direct42";
    const auto basis = compact ? RotationBasis::Compact :
                       composed ? RotationBasis::Composed : RotationBasis::Standard;
    const RefreshProfile profile = wide ? RefreshProfile{FLEXIBLEAUTO, 60, 48, 3, 69}
                                        : continuation_extra_tower_profile;
    auto context = refresh_context(profile, composed_ring, refresh_slots, HEStd_128_classic, q54_source_towers);
    check_continuation_scales(context, profile.scale_modulus);
    context->Enable(PKE);
    context->Enable(KEYSWITCH);
    context->Enable(LEVELEDSHE);
    context->Enable(ADVANCEDSHE);
    std::vector<int32_t> rotations{32, 256};
    if (!compact)
        rotations.push_back(2048);
    if (!composed)
        rotations.insert(rotations.end(), {64, 512});
    std::vector<uint32_t> indices;
    for (auto rotation : rotations)
        indices.push_back(context->FindAutomorphismIndex(rotation));
    const auto diagonals = read_block_diagonals(input, q54_block.heads * PackedBlock::width, context, indices);
    const auto keys = context->KeyGen();
    require(keys.good(), "precision key generation failed");
    context->EvalMultKeyGen(keys.secretKey);
    context->EvalRotateKeyGen(keys.secretKey, rotations);
    const auto encrypt = [&](uint32_t towers) {
        std::vector<double> slots(refresh_slots);
        for (auto& value : slots) {
            value = read_f64(input, "short generated projection input");
            require(std::abs(value) <= 1, "generated projection input out of range");
        }
        auto pt = context->MakeCKKSPackedPlaintext(slots, 1, q54_source_towers - towers);
        return context->Encrypt(keys.publicKey, pt);
    };
    std::vector<Ciphertext<DCRTPoly>> outputs;
    for (uint32_t rows : {PackedBlock::max_rows, 1u, 1u}) {
        const auto plan = read_packed_plan(input, context, indices, refresh_slots, 1, {0, 0, false, true, true},
                                           UnaryMode::Continuation, q54_skip_towers, post_mlp_norm_towers,
                                           0, 114, {121, 0, basis});
        std::vector<Ciphertext<DCRTPoly>> tiles(q54_block.tiles());
        for (uint32_t head = 0; head < q54_block.heads; ++head) {
            // Match the product-scale handoff without evaluating upstream attention.
            auto raw = context->EvalMult(encrypt(22), 1.0);
            project_q54_raw_head(context, keys.secretKey->GetKeyTag(), std::move(raw), diagonals, rows, head, tiles);
        }
        auto residual = add_attention_residual(context, q54_block, std::move(tiles.front()), encrypt(q54_skip_towers));
        auto rms = evaluate_packed_plan(context, plan, {residual}, true);
        check_continuation_state(context, rms, post_mlp_norm_towers, true);
        outputs.push_back(std::move(residual));
        outputs.push_back(std::move(rms));
    }
    require(input.peek() == EOF && !input.bad(), "unexpected generated projection suffix");
    Context::ClearEvalMultKeys(keys.secretKey->GetKeyTag());
    Context::ClearEvalAutomorphismKeys(keys.secretKey->GetKeyTag());
    require_no_evaluation_keys();

    // Only public synthetic slots go to the local Python oracle.
    for (const auto& ct : outputs) {
        Plaintext decoded;
        require(context->Decrypt(keys.secretKey, ct, &decoded).isValid, "precision decryption failed");
        const auto& values = decoded->GetRealPackedValue();
        require(values.size() == refresh_slots, "wrong precision slot count");
        for (double value : values)
            write_f64(std::cout, value);
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 3, "expected a precision arm and generated fixture");
        const std::string arm(argv[1]);
        require(arm == "direct42" || arm == "composed42" || arm == "composed48" || arm == "compact48",
                "unknown precision arm");
        std::ifstream input(argv[2], std::ios::binary);
        measure(input, arm);
        std::cout << "\nPASS " << arm << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
