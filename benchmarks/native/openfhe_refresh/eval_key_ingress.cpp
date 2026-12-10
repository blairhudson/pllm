#include "eval_key_ingress.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace pllm::openfhe {
namespace {

using lbcrypto::DCRTPoly;
using lbcrypto::NativePoly;
using lbcrypto::NativeVector;
using Params = DCRTPoly::Params;
using Block = std::array<unsigned char, 4096>;

struct Shape {
    std::shared_ptr<Params> basis;
    uint32_t digits;
};

Shape key_shape(const lbcrypto::CryptoContext<DCRTPoly>& context) {
    auto params = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    if (!params || params->GetKeySwitchTechnique() != lbcrypto::HYBRID) {
        throw std::invalid_argument("evaluation key requires a local HYBRID CKKS context");
    }
    return {params->GetParamsQP(), params->GetNumPartQ()};
}

}  // namespace

std::vector<DCRTPoly> read_polynomials(
    std::istream& record, const std::shared_ptr<Params>& basis, std::size_t count) {
    const auto degree = basis->GetRingDimension();
    Block block;
    std::vector<DCRTPoly> result;
    result.reserve(count);
    for (std::size_t digit = 0; digit < count; ++digit) {
        DCRTPoly poly(basis, Format::EVALUATION, false);
        const auto& towers = basis->GetParams();
        for (uint32_t tower = 0; tower < towers.size(); ++tower) {
            const auto& params = towers[tower];
            auto modulus = params->GetModulus();
            const auto bound = modulus.ConvertToInt();
            NativeVector values(degree, modulus);
            for (uint32_t start = 0; start < degree;) {
                const auto count = std::min<std::size_t>(degree - start, block.size() / 8);
                if (!record.read(reinterpret_cast<char*>(block.data()), count * 8)) {
                    throw std::invalid_argument("short evaluation key record");
                }
                for (std::size_t i = 0; i < count; ++i) {
                    uint64_t word = 0;
                    for (unsigned byte = 0; byte < 8; ++byte) {
                        word |= uint64_t{block[i * 8 + byte]} << (byte * 8);
                    }
                    if (word >= bound) {
                        throw std::invalid_argument("noncanonical evaluation key coefficient");
                    }
                    values[start + i] = word;
                }
                start += count;
            }
            NativePoly limb(params, Format::EVALUATION);
            limb.SetValues(std::move(values), Format::EVALUATION);
            poly.SetElementAtIndex(tower, std::move(limb));
        }
        result.push_back(std::move(poly));
    }
    return result;
}

void write_polynomials(std::ostream& record, const std::vector<DCRTPoly>& polynomials,
                       const std::shared_ptr<Params>& basis, std::size_t count) {
    if (polynomials.size() != count) {
        throw std::invalid_argument("evaluation key digit count differs");
    }
    const auto degree = basis->GetRingDimension();
    Block block;
    for (const auto& poly : polynomials) {
        if (poly.GetFormat() != Format::EVALUATION || *poly.GetParams() != *basis) {
            throw std::invalid_argument("evaluation key basis or format differs");
        }
        for (const auto& limb : poly.GetAllElements()) {
            for (uint32_t start = 0; start < degree;) {
                const auto count = std::min<std::size_t>(degree - start, block.size() / 8);
                for (std::size_t i = 0; i < count; ++i) {
                    auto word = limb[start + i].ConvertToInt();
                    for (unsigned byte = 0; byte < 8; ++byte) {
                        block[i * 8 + byte] = static_cast<unsigned char>(word >> (byte * 8));
                    }
                }
                if (!record.write(reinterpret_cast<const char*>(block.data()), count * 8)) {
                    throw std::runtime_error("evaluation key write failed");
                }
                start += count;
            }
        }
    }
}

lbcrypto::EvalKey<DCRTPoly> read_eval_key_record(
    std::istream& record, const lbcrypto::CryptoContext<DCRTPoly>& context, const std::string& expected_tag) {
    const auto shape = key_shape(context);
    auto a = read_polynomials(record, shape.basis, shape.digits);
    auto b = read_polynomials(record, shape.basis, shape.digits);
    auto result = std::make_shared<lbcrypto::EvalKeyRelinImpl<DCRTPoly>>(context);
    result->SetKeyTag(expected_tag);
    result->SetAVector(std::move(a));
    result->SetBVector(std::move(b));
    return result;
}

void require_end_of_key_stream(std::istream& stream) {
    if (stream.peek() != std::char_traits<char>::eof() || !stream.eof() || stream.bad()) {
        throw std::invalid_argument("evaluation key record did not end at the expected length");
    }
}

lbcrypto::EvalKey<DCRTPoly> read_eval_key(
    std::istream& record, const lbcrypto::CryptoContext<DCRTPoly>& context, const std::string& expected_tag) {
    auto key = read_eval_key_record(record, context, expected_tag);
    require_end_of_key_stream(record);
    return key;
}

void write_eval_key(std::ostream& record, const lbcrypto::EvalKey<DCRTPoly>& key) {
    const auto shape = key_shape(key->GetCryptoContext());
    write_polynomials(record, key->GetAVector(), shape.basis, shape.digits);
    write_polynomials(record, key->GetBVector(), shape.basis, shape.digits);
}

}  // namespace pllm::openfhe
