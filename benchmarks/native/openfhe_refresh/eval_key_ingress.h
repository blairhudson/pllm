#pragma once

#include <array>
#include <cstdio>
#include <functional>
#include <istream>
#include <map>
#include <memory>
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

using RecordDigest = std::array<unsigned char, 32>;

// Local inherited-pipe format. Zero identifies relin; other ids are automorphism
// indices. The digest binds the byte record to its identity and run geometry;
// the inherited pipe, not the digest, authenticates the client.
class KeySpool {
public:
    using Context = lbcrypto::CryptoContext<lbcrypto::DCRTPoly>;
    using Key = lbcrypto::EvalKey<lbcrypto::DCRTPoly>;
    using Digest = RecordDigest;

    static void write(std::ostream& out, const Key& key, uint32_t id, const std::string& epoch);
    KeySpool(std::istream& in, Context context, const std::vector<uint32_t>& indices,
             std::string expected_epoch = {});
    Key load(uint32_t id);
    void close();
    const std::string& epoch() const { return epoch_; }
    uint64_t written_bytes() const { return written_; }
    uint64_t read_bytes() const { return read_; }
    uint64_t reload_bytes() const { return reload_; }

private:
    struct Record {
        uint64_t offset;
        Digest digest;
        bool loaded = false;
    };
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    Context context_;
    std::map<uint32_t, Record> records_;
    std::string epoch_;
    uint64_t record_bytes_;
    uint64_t written_ = 0;
    uint64_t read_ = 0;
    uint64_t reload_ = 0;
};

// Fixed-size evaluation-form RNS records, with geometry owned by the caller.
std::vector<lbcrypto::DCRTPoly> read_polynomials(
    std::istream& record, const std::shared_ptr<lbcrypto::DCRTPoly::Params>& basis,
    std::size_t count);
void write_polynomials(std::ostream& record, const std::vector<lbcrypto::DCRTPoly>& polynomials,
                       const std::shared_ptr<lbcrypto::DCRTPoly::Params>& basis,
                       std::size_t count);

// Bind an exact scale word and two canonical RNS polynomials to the locally
// selected phase, epoch, and basis while the caller decodes the frame.
RecordDigest read_bound_ciphertext_frame(
    std::istream& wire, uint32_t phase, const std::string& epoch,
    const lbcrypto::DCRTPoly::Params& basis, const std::function<void(std::istream&)>& decode);
RecordDigest write_bound_ciphertext_frame(
    std::ostream& wire, uint32_t phase, const std::string& epoch,
    const lbcrypto::DCRTPoly::Params& basis, const std::function<void(std::ostream&)>& encode);

}  // namespace pllm::openfhe
