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

}  // namespace pllm::openfhe
