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
void require_residual_replay(const RecordDigest& input, const RecordDigest& replay);

// Generated post-MLP replies only. Frame order is (RMS, residual) per
// phase. The root binds the fresh admission and each input/output record.
class ReplyTranscript {
public:
    static constexpr uint32_t phases = 3;
    static constexpr uint32_t count = 2 * phases;
    using Basis = std::shared_ptr<lbcrypto::DCRTPoly::Params>;
    ReplyTranscript(std::string request, std::string epoch, std::array<Basis, 2> bases);
    uint64_t frame_bytes(uint32_t index) const;
    uint64_t bytes() const;
    void write(std::ostream& wire, uint32_t index, const RecordDigest& input,
               const std::function<void(std::ostream&)>& encode);
    void read(std::istream& wire, uint32_t index, const RecordDigest& input,
              const std::function<void(std::istream&)>& consume);
    void write_commit(std::ostream& wire) const;
    void read_commit(std::istream& wire) const;
    const RecordDigest& root() const { return root_; }

private:
    void advance(uint32_t index, const RecordDigest& input, const RecordDigest& output);
    std::string epoch_;
    std::array<Basis, 2> bases_;
    RecordDigest root_;
    uint32_t next_ = 0;
};

// Validate the complete transcript and clean EOF before exposing any frame to
// the decoder. The caller's stream must distinguish read errors from EOF.
void receive_private_reply(std::istream& wire, ReplyTranscript transcript,
                           const std::array<RecordDigest, ReplyTranscript::phases>& inputs,
                           const std::function<void(std::istream&, std::size_t)>& decode);

class ReplySpool {
public:
    explicit ReplySpool(ReplyTranscript transcript);
    void append(uint32_t index, const RecordDigest& input, const std::function<void(std::ostream&)>& encode);
    // Check exact request EOF and retire keys before writing any reply.
    void finish(std::istream& request, std::ostream& wire, const std::function<void()>& retire_keys);
    uint64_t written_bytes() const { return written_; }

private:
    friend void check_reply_spool(const std::array<ReplyTranscript::Basis, 2>& bases);
    void replay(std::ostream* wire);
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    ReplyTranscript initial_;
    ReplyTranscript appended_;
    std::array<RecordDigest, ReplyTranscript::count> inputs_;
    uint32_t count_ = 0;
    uint64_t written_ = 0;
};

void check_reply_spool(const std::array<ReplyTranscript::Basis, 2>& bases);

}  // namespace pllm::openfhe
