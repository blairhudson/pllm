#pragma once

#include <array>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <istream>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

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

// 4/1/1 private-reply framing. Each phase binds one authenticated input
// digest to its fixed-size outputs in phase-major order.
class ReplyTranscript {
public:
    static constexpr uint32_t phases = 3;
    static constexpr uint32_t count = 2 * phases;
    static constexpr uint32_t residual_count = 3 * phases;
    using Basis = std::shared_ptr<lbcrypto::DCRTPoly::Params>;
    using Codec = std::function<void(std::istream&, uint32_t)>;
    using Encoder = std::function<void(std::ostream&, uint32_t)>;
    using Inputs = std::array<RecordDigest, phases>;

    ReplyTranscript(std::string request, std::string epoch, std::array<Basis, 2> bases);
    // Generated residual route: Q20 projection residual, Q10 RMS, Q2 MLP.
    static ReplyTranscript with_residual(std::string request, std::string epoch, std::array<Basis, 3> bases);
    uint32_t records_per_phase() const { return records_per_phase_; }
    uint32_t frame_count() const { return phases * records_per_phase(); }
    uint64_t frame_bytes(uint32_t index) const;
    uint64_t bytes() const;
    void write(std::ostream& wire, uint32_t index, const RecordDigest& input, const Encoder& encode);
    void read(std::istream& wire, uint32_t index, const RecordDigest& input, const Codec& consume);
    void write_commit(std::ostream& wire) const;
    void read_commit(std::istream& wire) const;
    const RecordDigest& root() const { return root_; }

private:
    ReplyTranscript(std::string request, std::string epoch, std::array<Basis, 3> bases, uint32_t records_per_phase);
    void check_record(uint32_t index, const RecordDigest& input) const;
    void advance(uint32_t index, const RecordDigest& input, const RecordDigest& output);
    std::string epoch_;
    std::array<Basis, 3> bases_;
    uint32_t records_per_phase_;
    RecordDigest root_;
    RecordDigest phase_input_{};
    uint32_t next_ = 0;
};

RecordDigest bind_q54_reply_inputs(const RecordDigest& source, const RecordDigest& skip);
// accept runs after commit and EOF, before any decode. An in-process caller
// may check provider status here; split roles can only stage privately here
// and must check both role exits and terminal status before publication.
void receive_private_reply(std::istream& wire, ReplyTranscript transcript, const ReplyTranscript::Inputs& inputs,
                           const std::function<void()>& accept, const ReplyTranscript::Codec& decode);

class ReplySpool {
public:
    explicit ReplySpool(ReplyTranscript transcript);
    uint64_t written_bytes() const { return written_; }
    // The residual route encodes the existing Q20 owner synchronously before
    // it moves into the tail. Its pair must follow with the same input digest.
    void append_residual(uint32_t phase, const RecordDigest& input, const ReplyTranscript::Encoder& encode);
    // The pair encoder receives local slots 0 (RMS) and 1 (MLP) on both
    // routes. Transcript framing and decoding still use absolute indices.
    void append_pair(uint32_t phase, const RecordDigest& input, const ReplyTranscript::Encoder& encode);
    // The callback must close remaining custody and retire keys. Replayed
    // transport bytes are provisional until terminal commit and clean EOF.
    void finish(std::istream& request, std::ostream& wire, const std::function<void()>& retire);

private:
#ifdef PLLM_OPENFHE_Q54_REPLY_TEST
    friend void check_private_reply_spool(const std::array<ReplyTranscript::Basis, 2>& bases);
#endif
    void append(uint32_t first, uint32_t count, const RecordDigest& input, const ReplyTranscript::Encoder& encode);
    void replay(std::ostream* wire);
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    ReplyTranscript initial_;
    ReplyTranscript appended_;
    ReplyTranscript::Inputs inputs_{};
    uint32_t phases_ = 0;
    bool residual_pending_ = false;
    uint64_t written_ = 0;
};

#ifdef PLLM_OPENFHE_Q54_REPLY_TEST
void check_private_reply_spool(const std::array<ReplyTranscript::Basis, 2>& bases);
#endif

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

// Evaluator-local, unwired Q54 custody. Coordinates describe the producing
// phase and the prefix at which the object is needed again. The admitted
// evaluator supplies both bindings; neither comes from the scratch file.
struct Q54CustodyBinding {
    RecordDigest plan;
    std::string epoch;
    uint32_t phase;
    uint32_t active_rows;
    uint32_t group;
    uint32_t source_prefix;
    uint32_t target_prefix;
};

class Q54CiphertextCustody {
public:
    using Context = KeySpool::Context;
    using Ciphertext = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
    enum class Kind { Residual, Kv, RawKv };

    // Scratch is relative to the evaluator's already pinned private directory.
    // A slot cannot be copied, moved, or reused, even after a failed attempt.
    Q54CiphertextCustody(Context context, Q54CustodyBinding binding, Kind kind);
    Q54CiphertextCustody(const Q54CiphertextCustody&) = delete;
    Q54CiphertextCustody& operator=(const Q54CiphertextCustody&) = delete;

    // Seal before moving the sole R20 owner into RMS, or before retiring the
    // sole K43/V24 or raw K44/2 and V25/2 owners. All originals must have expired
    // before loading. The caller still owns evaluation-stage ordering.
    void seal_residual(const Ciphertext& residual);
    void seal_kv(const Ciphertext& key, const Ciphertext& value);
    void seal_raw_kv(const Ciphertext& key, const Ciphertext& value);
    Ciphertext take_residual(const Q54CustodyBinding& expected);
    std::array<Ciphertext, 2> take_kv(const Q54CustodyBinding& expected);
    std::array<Ciphertext, 2> take_raw_kv(const Q54CustodyBinding& expected);
    void abort() noexcept;

private:
#ifdef PLLM_OPENFHE_Q54_CUSTODY_TEST
    friend void check_q54_ciphertext_custody(const Context&, const std::string&);
    std::function<void(int)> after_verify_;
    std::function<void(int)> before_close_;
    std::function<void(size_t, const Ciphertext&)> on_decode_;
#endif
    void seal(Kind kind, const Ciphertext& first, const Ciphertext* second);
    std::array<Ciphertext, 2> take(Kind kind, const Q54CustodyBinding& expected);

    Context context_;
    Q54CustodyBinding binding_;
    Kind kind_;
    bool used_ = false;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file_{nullptr, &std::fclose};
    std::array<RecordDigest, 2> expected_digests_{};
    std::array<std::weak_ptr<lbcrypto::CiphertextImpl<lbcrypto::DCRTPoly>>, 2> originals_;
};

#ifdef PLLM_OPENFHE_Q54_CUSTODY_TEST
// Generated check for the standalone test executable only.
void check_q54_ciphertext_custody(const Q54CiphertextCustody::Context& context, const std::string& epoch);
#endif

}  // namespace pllm::openfhe
