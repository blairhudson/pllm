#pragma once

#include <istream>
#include <ostream>

#include "openfhe.h"

namespace pllm::openfhe {

// A single, already-authenticated key record. The local context determines the
// basis, digit count, and degree. The caller supplies the expected local key tag
// and binds the record's key role/index and context outside this coefficient codec.
lbcrypto::EvalKey<lbcrypto::DCRTPoly> read_eval_key(
    std::istream& record, const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context,
    const std::string& expected_tag);

// Consume one context-sized record from a stream of consecutive keys.
lbcrypto::EvalKey<lbcrypto::DCRTPoly> read_eval_key_record(
    std::istream& stream, const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context,
    const std::string& expected_tag);

void require_end_of_key_stream(std::istream& stream);

void write_eval_key(std::ostream& record, const lbcrypto::EvalKey<lbcrypto::DCRTPoly>& key);

// Fixed-size evaluation-form RNS records, with geometry owned by the caller.
std::vector<lbcrypto::DCRTPoly> read_polynomials(
    std::istream& record, const std::shared_ptr<lbcrypto::DCRTPoly::Params>& basis,
    std::size_t count);
void write_polynomials(std::ostream& record, const std::vector<lbcrypto::DCRTPoly>& polynomials,
                       const std::shared_ptr<lbcrypto::DCRTPoly::Params>& basis,
                       std::size_t count);

}  // namespace pllm::openfhe
