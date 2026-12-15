#include "eval_key_ingress.h"
#include "utils/prng/blake2.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

#ifdef PLLM_OPENFHE_Q54_REPLY_TEST
#include "pipe_admission.h"

#include <sstream>
#endif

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

namespace {

void check(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

using Word = std::array<unsigned char, 8>;

Word little_endian(uint64_t value) {
    Word word;
    for (size_t i = 0; i < word.size(); ++i) {
        word[i] = static_cast<unsigned char>(value >> (8 * i));
    }
    return word;
}

uint64_t record_size(const Shape& shape) {
    return uint64_t{16} * shape.digits * shape.basis->GetRingDimension() * shape.basis->GetParams().size();
}

using ScratchFile = std::unique_ptr<std::FILE, decltype(&std::fclose)>;

struct ScratchErrors {
    const char* create;
    const char* unlink;
    const char* secure;
    const char* open;
};

ScratchFile open_unlinked_scratch(std::string path, ScratchErrors errors = {
    "cannot create private OpenFHE scratch", "cannot unlink private OpenFHE scratch",
    "cannot secure private OpenFHE scratch", "cannot open private OpenFHE scratch"}) {
#ifdef __linux__
    const auto fd = mkostemp(path.data(), O_CLOEXEC);
#else
    // The isolated evaluator does not spawn or exec.
    const auto fd = mkstemp(path.data());
#endif
    check(fd >= 0, errors.create);
    if (unlink(path.c_str()) != 0) {
        ::close(fd);
        throw std::runtime_error(errors.unlink);
    }
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) == -1
#ifdef __APPLE__
        || fcntl(fd, F_NOCACHE, 1) == -1
#endif
    ) {
        ::close(fd);
        throw std::runtime_error(errors.secure);
    }
    ScratchFile file(fdopen(fd, "w+b"), &std::fclose);
    if (!file) {
        ::close(fd);
        throw std::runtime_error(errors.open);
    }
    return file;
}

void require_epoch(const std::string& epoch, const char* message) {
    check(epoch.size() == 32 && epoch.find_first_not_of("0123456789abcdef") == std::string::npos, message);
}

class RecordHash {
public:
    template <size_t N>
    explicit RecordHash(const char (&domain)[N]) {
        check(blake2b_init(&state_, RecordDigest{}.size()) == 0, "record digest init failed");
        update(domain, N);
    }

    RecordHash(uint32_t id, const std::string& epoch, const Shape& shape)
        : RecordHash("pllm/openfhe/local-key-spool/v1") {
        require_epoch(epoch, "invalid evaluation key epoch");
        update(epoch.data(), epoch.size());
        for (auto value : {uint64_t{id}, uint64_t{shape.digits}, uint64_t{shape.basis->GetRingDimension()},
                           record_size(shape)}) {
            word(value);
        }
        bind_basis(*shape.basis);
    }

    RecordHash(uint32_t phase, const std::string& epoch, const Params& basis, uint64_t size)
        : RecordHash("pllm/openfhe/local-post-mlp-residual/v1") {
        require_epoch(epoch, "invalid ciphertext frame epoch");
        update(epoch.data(), epoch.size());
        for (auto value : {uint64_t{phase}, uint64_t{basis.GetRingDimension()}, size}) {
            word(value);
        }
        bind_basis(basis);
    }

    void update(const void* bytes, size_t size) {
        check(blake2b_update(&state_, bytes, size) == 0, "record digest update failed");
    }

    RecordDigest finish() {
        RecordDigest digest;
        check(blake2b_final(&state_, digest.data(), digest.size()) == 0, "record digest final failed");
        return digest;
    }

    void bind_basis(const Params& basis) {
        for (const auto& limb : basis.GetParams()) {
            word(limb->GetModulus().ConvertToInt());
            word(limb->GetRootOfUnity().ConvertToInt());
        }
    }

    void word(uint64_t value) {
        const auto bytes = little_endian(value);
        update(bytes.data(), bytes.size());
    }

private:
    blake2b_state state_{};
};

class HashWriteBuffer : public std::streambuf {
public:
    HashWriteBuffer(std::ostream& out, RecordHash& hash, uint64_t cap = std::numeric_limits<uint64_t>::max())
        : out_(&out), hash_(hash), cap_(cap) {}
    HashWriteBuffer(std::FILE* file, RecordHash& hash, uint64_t cap)
        : file_(file), hash_(hash), cap_(cap) {}
    uint64_t written() const { return written_; }
    bool exceeded() const { return exceeded_; }

private:
    int_type overflow(int_type value) override {
        if (traits_type::eq_int_type(value, traits_type::eof())) {
            return traits_type::not_eof(value);
        }
        const auto byte = traits_type::to_char_type(value);
        return xsputn(&byte, 1) == 1 ? value : traits_type::eof();
    }

    std::streamsize xsputn(const char* bytes, std::streamsize count) override {
        if (count <= 0 || exceeded_) {
            return 0;
        }
        if (static_cast<uint64_t>(count) > cap_ - written_) {
            exceeded_ = true;
            return 0;
        }
        if (file_ ? std::fwrite(bytes, 1, count, file_) != static_cast<size_t>(count)
                  : !out_->write(bytes, count)) {
            return 0;
        }
        hash_.update(bytes, count);
        written_ += count;
        return count;
    }
    std::ostream* out_ = nullptr;
    std::FILE* file_ = nullptr;
    RecordHash& hash_;
    uint64_t cap_;
    uint64_t written_ = 0;
    bool exceeded_ = false;
};

class HashFileReadBuffer : public std::streambuf {
public:
    HashFileReadBuffer(std::FILE* file, RecordHash& hash, uint64_t size)
        : file_(file), hash_(hash), remaining_(size) {}
    uint64_t remaining() const { return remaining_; }

private:
    int_type uflow() override {
        char byte;
        return xsgetn(&byte, 1) == 1 ? traits_type::to_int_type(byte) : traits_type::eof();
    }

    std::streamsize xsgetn(char* bytes, std::streamsize count) override {
        if (count <= 0 || remaining_ == 0) {
            return 0;
        }
        const auto got = std::fread(bytes, 1, std::min<uint64_t>(count, remaining_), file_);
        hash_.update(bytes, got);
        remaining_ -= got;
        return got;
    }
    std::FILE* file_;
    RecordHash& hash_;
    uint64_t remaining_;
};

class FrameReadBuffer : public std::streambuf {
public:
    FrameReadBuffer(std::istream& wire, RecordHash& hash, uint64_t size)
        : wire_(wire), hash_(hash), remaining_(size) {}
    uint64_t remaining() const { return remaining_; }

private:
    // The scale codec uses istream::get(); the polynomial codec uses read().
    int_type uflow() override {
        char byte;
        return xsgetn(&byte, 1) == 1 ? traits_type::to_int_type(byte) : traits_type::eof();
    }

    std::streamsize xsgetn(char* bytes, std::streamsize count) override {
        const auto wanted = std::min<uint64_t>(count, remaining_);
        if (wanted == 0) {
            return 0;
        }
        wire_.read(bytes, wanted);
        const auto got = wire_.gcount();
        hash_.update(bytes, got);
        remaining_ -= got;
        return got;
    }
    std::istream& wire_;
    RecordHash& hash_;
    uint64_t remaining_;
};

class ReplyFileBuffer : public std::streambuf {
public:
    explicit ReplyFileBuffer(std::FILE* file) : file_(file) {}

private:
    std::streamsize xsputn(const char* bytes, std::streamsize count) override {
        return std::fwrite(bytes, 1, count, file_);
    }
    std::streamsize xsgetn(char* bytes, std::streamsize count) override {
        return std::fread(bytes, 1, count, file_);
    }
    std::FILE* file_;
};

class StagedReplyBuffer : public std::streambuf {
public:
    explicit StagedReplyBuffer(std::string& frame) {
        setg(frame.data(), frame.data(), frame.data() + frame.size());
    }
};

void copy_reply(std::istream& in, std::ostream* out, uint64_t remaining) {
    Block block;
    auto* bytes = reinterpret_cast<char*>(block.data());
    while (remaining) {
        const auto count = std::min<uint64_t>(remaining, block.size());
        check(static_cast<bool>(in.read(bytes, count)), "short private reply frame");
        check(!out || static_cast<bool>(out->write(bytes, count)), "private reply pipe write failed");
        remaining -= count;
    }
}

constexpr char reply_commit_marker[] = "PLLMCKKSREPLY1";
constexpr char residual_reply_commit_marker[] = "PLLMCKKSREPLY2";
static_assert(sizeof(reply_commit_marker) == sizeof(residual_reply_commit_marker));

uint64_t ciphertext_frame_bytes(const Params& basis) {
    return 8 + uint64_t{16} * basis.GetRingDimension() * basis.GetParams().size();
}

RecordDigest write_ciphertext_frame(
    std::ostream& wire, uint32_t phase, const std::string& epoch, const Params& basis,
    const std::function<void(std::ostream&)>& encode, bool bounded) {
    const auto size = ciphertext_frame_bytes(basis);
    RecordHash hash(phase, epoch, basis, size);
    HashWriteBuffer buffer(wire, hash, bounded ? size : std::numeric_limits<uint64_t>::max());
    std::ostream frame(&buffer);
    encode(frame);
    check(frame.good() && wire.good() && !buffer.exceeded() && buffer.written() == size,
          "ciphertext frame length differs");
    return hash.finish();
}

}  // namespace

RecordDigest read_bound_ciphertext_frame(
    std::istream& wire, uint32_t phase, const std::string& epoch, const Params& basis,
    const std::function<void(std::istream&)>& decode) {
    const auto size = ciphertext_frame_bytes(basis);
    RecordHash hash(phase, epoch, basis, size);
    FrameReadBuffer buffer(wire, hash, size);
    std::istream frame(&buffer);
    decode(frame);
    check(frame.good() && wire.good() && buffer.remaining() == 0, "ciphertext frame length differs");
    return hash.finish();
}

RecordDigest write_bound_ciphertext_frame(
    std::ostream& wire, uint32_t phase, const std::string& epoch, const Params& basis,
    const std::function<void(std::ostream&)>& encode) {
    return write_ciphertext_frame(wire, phase, epoch, basis, encode, false);
}

RecordDigest bind_q54_reply_inputs(const RecordDigest& source, const RecordDigest& skip) {
    RecordHash hash("pllm/openfhe/q54-private-reply/input/v1");
    hash.update(source.data(), source.size());
    hash.update(skip.data(), skip.size());
    return hash.finish();
}

ReplyTranscript::ReplyTranscript(std::string request, std::string epoch, std::array<Basis, 2> bases)
    : ReplyTranscript(std::move(request), std::move(epoch), {std::move(bases[0]), std::move(bases[1]), {}}, 2) {}

ReplyTranscript ReplyTranscript::with_residual(std::string request, std::string epoch, std::array<Basis, 3> bases) {
    constexpr std::array<uint32_t, 3> towers{20, 10, 2};
    for (size_t kind = 0; kind < towers.size(); ++kind) {
        check(bases[kind] && bases[kind]->GetParams().size() == towers[kind] &&
                  bases[kind]->GetRingDimension() != 0 &&
                  bases[kind]->GetRingDimension() == bases[0]->GetRingDimension(),
              "wrong private residual reply bases");
        for (size_t limb = 0; limb < towers[kind]; ++limb) {
            const auto& prefix = bases[0]->GetParams()[limb];
            const auto& member = bases[kind]->GetParams()[limb];
            check(prefix && member && prefix->GetModulus() == member->GetModulus() &&
                      prefix->GetRootOfUnity() == member->GetRootOfUnity(),
                  "wrong private residual reply bases");
        }
    }
    return ReplyTranscript(std::move(request), std::move(epoch), std::move(bases), towers.size());
}

ReplyTranscript::ReplyTranscript(std::string request, std::string epoch, std::array<Basis, 3> bases,
                                 uint32_t records_per_phase)
    : epoch_(std::move(epoch)), bases_(std::move(bases)), records_per_phase_(records_per_phase) {
    require_epoch(epoch_, "invalid private reply epoch");
    auto hash = records_per_phase_ == 2
        ? RecordHash("pllm/openfhe/private-reply/request/v1")
        : RecordHash("pllm/openfhe/private-residual-reply/request/v1");
    hash.update(request.data(), request.size());
    hash.update(epoch_.data(), epoch_.size());
    root_ = hash.finish();
}

uint64_t ReplyTranscript::frame_bytes(uint32_t index) const {
    return ciphertext_frame_bytes(*bases_[index % records_per_phase_]);
}

uint64_t ReplyTranscript::bytes() const {
    uint64_t bytes = 0;
    for (uint32_t kind = 0; kind < records_per_phase_; ++kind) {
        bytes += frame_bytes(kind);
    }
    return phases * bytes;
}

void ReplyTranscript::check_record(uint32_t index, const RecordDigest& input) const {
    check(index == next_ && index < frame_count(), "wrong private reply frame order");
    if (records_per_phase_ == 3 && index % records_per_phase_ != 0) {
        check(input == phase_input_, "private residual reply input differs within phase");
    }
}

void ReplyTranscript::advance(uint32_t index, const RecordDigest& input, const RecordDigest& output) {
    auto hash = records_per_phase_ == 2
        ? RecordHash("pllm/openfhe/private-reply/record/v1")
        : RecordHash("pllm/openfhe/private-residual-reply/record/v1");
    hash.update(root_.data(), root_.size());
    for (const auto value : {uint64_t{index / records_per_phase_}, uint64_t{index % records_per_phase_},
                            frame_bytes(index)}) {
        hash.word(value);
    }
    hash.update(input.data(), input.size());
    hash.update(output.data(), output.size());
    root_ = hash.finish();
    phase_input_ = input;
    ++next_;
}

void ReplyTranscript::write(std::ostream& wire, uint32_t index, const RecordDigest& input, const Encoder& encode) {
    check_record(index, input);
    const auto output = write_ciphertext_frame(wire, index, epoch_, *bases_[index % records_per_phase_],
        [&](std::ostream& frame) { encode(frame, index); }, records_per_phase_ == 3);
    advance(index, input, output);
}

void ReplyTranscript::read(std::istream& wire, uint32_t index, const RecordDigest& input, const Codec& consume) {
    check_record(index, input);
    const auto output = read_bound_ciphertext_frame(wire, index, epoch_, *bases_[index % records_per_phase_],
        [&](std::istream& frame) { consume(frame, index); });
    advance(index, input, output);
}

void ReplyTranscript::write_commit(std::ostream& wire) const {
    const auto word = little_endian(frame_count());
    const auto& marker = records_per_phase_ == 2 ? reply_commit_marker : residual_reply_commit_marker;
    check(next_ == frame_count() && static_cast<bool>(wire.write(marker, sizeof(marker))
              .write(reinterpret_cast<const char*>(word.data()), word.size())
              .write(reinterpret_cast<const char*>(root_.data()), root_.size()).flush()),
          "could not commit private reply");
}

void ReplyTranscript::read_commit(std::istream& wire) const {
    std::array<char, sizeof(reply_commit_marker)> marker;
    Word count_word;
    RecordDigest root;
    const auto& expected = records_per_phase_ == 2 ? reply_commit_marker : residual_reply_commit_marker;
    check(next_ == frame_count() && static_cast<bool>(wire.read(marker.data(), marker.size())
              .read(reinterpret_cast<char*>(count_word.data()), count_word.size())
              .read(reinterpret_cast<char*>(root.data()), root.size())) &&
              std::equal(marker.begin(), marker.end(), expected) &&
              count_word == little_endian(frame_count()) && root == root_,
          "private reply commit mismatch");
    require_end_of_key_stream(wire);
}

void receive_private_reply(std::istream& wire, ReplyTranscript transcript, const ReplyTranscript::Inputs& inputs,
                           const std::function<void()>& accept, const ReplyTranscript::Codec& decode) {
    std::array<std::string, ReplyTranscript::residual_count> frames;
    for (uint32_t index = 0; index < transcript.frame_count(); ++index) {
        auto& raw = frames[index];
        raw.resize(transcript.frame_bytes(index));
        transcript.read(wire, index, inputs[index / transcript.records_per_phase()], [&](std::istream& frame, uint32_t) {
            check(static_cast<bool>(frame.read(raw.data(), raw.size())), "short mixed reply");
        });
    }
    transcript.read_commit(wire);
    accept();
    for (uint32_t index = 0; index < transcript.frame_count(); ++index) {
        StagedReplyBuffer buffer(frames[index]);
        std::istream frame(&buffer);
        decode(frame, index);
        if (transcript.records_per_phase() == 3) {
            check(!frame.fail(), "private residual reply decoder exceeded its frame");
        }
        require_end_of_key_stream(frame);
    }
}

ReplySpool::ReplySpool(ReplyTranscript transcript)
    : file_(open_unlinked_scratch("./pllm-openfhe-replies.XXXXXX")),
      initial_(transcript), appended_(std::move(transcript)) {
    check(std::setvbuf(file_.get(), nullptr, _IONBF, 0) == 0, "cannot disable private reply scratch buffering");
}

void ReplySpool::append_residual(uint32_t phase, const RecordDigest& input, const ReplyTranscript::Encoder& encode) {
    try {
        check(appended_.records_per_phase() == 3 && !residual_pending_ &&
                  phase == phases_ && phase < ReplyTranscript::phases,
              "wrong private reply spool append position");
        append(3 * phase, 1, input, encode);
        residual_pending_ = true;
    } catch (...) {
        file_.reset();
        throw;
    }
}

void ReplySpool::append_pair(uint32_t phase, const RecordDigest& input, const ReplyTranscript::Encoder& encode) {
    try {
        const auto width = appended_.records_per_phase();
        check(phase == phases_ && phase < ReplyTranscript::phases && residual_pending_ == (width == 3),
              "wrong private reply spool append position");
        const auto first = width * phase + (width - 2);
        append(first, 2, input, [&](std::ostream& frame, uint32_t index) {
            encode(frame, index - first);
        });
        inputs_[phase] = input;
        ++phases_;
        residual_pending_ = false;
    } catch (...) {
        file_.reset();
        throw;
    }
}

void ReplySpool::append(uint32_t first, uint32_t count, const RecordDigest& input,
                        const ReplyTranscript::Encoder& encode) {
    check(file_ && ftello(file_.get()) == static_cast<off_t>(written_), "wrong private reply spool append position");
    ReplyFileBuffer buffer(file_.get());
    std::ostream record(&buffer);
    auto pending = appended_;
    uint64_t bytes = 0;
    for (uint32_t index = first; index < first + count; ++index) {
        pending.write(record, index, input, encode);
        bytes += pending.frame_bytes(index);
    }
    check(std::fflush(file_.get()) == 0 && ftello(file_.get()) == static_cast<off_t>(written_ + bytes),
          "private reply spool append failed");
#ifdef __linux__
    const int fd = fileno(file_.get());
    check(fdatasync(fd) == 0 && posix_fadvise(fd, written_, bytes, POSIX_FADV_DONTNEED) == 0,
          "private reply spool cache release failed");
#endif
    appended_ = std::move(pending);
    written_ += bytes;
}

void ReplySpool::replay(std::ostream* wire) {
    check(fseeko(file_.get(), 0, SEEK_SET) == 0, "cannot seek private reply spool");
    ReplyFileBuffer buffer(file_.get());
    std::istream record(&buffer);
    auto verified = initial_;
    uint64_t offset = 0;
    for (uint32_t index = 0; index < verified.frame_count(); ++index) {
        const auto size = verified.frame_bytes(index);
        verified.read(record, index, inputs_[index / verified.records_per_phase()],
                      [&](std::istream& frame, uint32_t) { copy_reply(frame, wire, size); });
        offset += size;
        check(ftello(file_.get()) == static_cast<off_t>(offset), "private reply spool offset mismatch");
    }
    check(offset == written_ && std::fgetc(file_.get()) == EOF && std::feof(file_.get()) &&
              !std::ferror(file_.get()) && verified.root() == appended_.root(),
          "private reply spool verification failed");
#ifdef __linux__
    check(posix_fadvise(fileno(file_.get()), 0, written_, POSIX_FADV_DONTNEED) == 0,
          "private reply spool cache release failed");
#endif
}

void ReplySpool::finish(std::istream& request, std::ostream& wire, const std::function<void()>& retire) {
    try {
        check(request.good(), "private reply request stream failed before EOF");
        require_end_of_key_stream(request);
        check(file_ && phases_ == ReplyTranscript::phases && !residual_pending_ && written_ == appended_.bytes(),
              "incomplete private reply spool");
        retire();
        replay(nullptr);
        replay(&wire);
        check(static_cast<bool>(wire.flush()), "private reply pipe flush failed");
        check(std::fclose(file_.release()) == 0, "private reply spool close failed");
        appended_.write_commit(wire);
    } catch (...) {
        file_.reset();
        throw;
    }
}

#ifdef PLLM_OPENFHE_Q54_REPLY_TEST
void check_private_reply_spool(const std::array<ReplyTranscript::Basis, 2>& bases) {
    const auto refuses = [](const auto& run, const char* expected) {
        try {
            run();
        } catch (const std::exception& error) {
            check(std::string(error.what()) == expected, "wrong private reply refusal");
            return;
        }
        throw std::logic_error("private reply fault was accepted");
    };
    const std::string epoch(32, 'a');
    const ReplyTranscript initial("generated plan/session", epoch, bases);
    ReplyTranscript::Inputs inputs;
    for (uint32_t phase = 0; phase < inputs.size(); ++phase) {
        RecordDigest source{}, skip{};
        source[0] = 2 * phase + 1;
        skip[0] = 2 * phase + 2;
        inputs[phase] = bind_q54_reply_inputs(source, skip);
        check(inputs[phase] != bind_q54_reply_inputs(skip, source), "Q54 input digest lost role order");
    }
    const auto encode_frame = [](const ReplyTranscript& transcript, std::ostream& frame, uint32_t index) {
        Block block;
        block.fill(static_cast<unsigned char>('a' + index));
        for (uint64_t left = transcript.frame_bytes(index); left;) {
            const auto count = std::min<uint64_t>(left, block.size());
            frame.write(reinterpret_cast<const char*>(block.data()), count);
            left -= count;
        }
    };
    const auto encode = [&](std::ostream& frame, uint32_t index) { encode_frame(initial, frame, index); };
    const auto fill = [&](ReplySpool& spool) {
        for (uint32_t phase = 0; phase < inputs.size(); ++phase) {
            spool.append_pair(phase, inputs[phase], [&](std::ostream& frame, uint32_t slot) {
                check(slot < 2, "private reply pair slot out of range");
                encode(frame, 2 * phase + slot);
            });
        }
    };
    const auto retire = [] {};
    auto committed = [&] {
        ReplySpool spool(initial);
        const auto fd = fileno(spool.file_.get());
        struct stat status{};
        const auto flags = fcntl(fd, F_GETFD);
        check(flags >= 0 && (flags & FD_CLOEXEC) && fstat(fd, &status) == 0 &&
                  status.st_nlink == 0 && (status.st_mode & 0777) == 0600,
              "private reply spool has unsafe ownership");
        fill(spool);
        std::istringstream request;
        std::ostringstream reply;
        spool.finish(request, reply, retire);
        check(!spool.file_, "committed spool remained open");
        return reply.str();
    }();
    const auto verify = [&](std::istream& reply, const ReplyTranscript& transcript,
                            const ReplyTranscript::Inputs& request_inputs, const char* diagnostic,
                            bool refuse_accept = false) {
        uint32_t decoded = 0;
        bool accepted = false;
        const auto receive = [&] {
            receive_private_reply(reply, transcript, request_inputs,
                [&] {
                    check(reply.eof() && !reply.bad(), "private reply acceptance preceded clean EOF");
                    accepted = true;
                    check(!refuse_accept, "injected private reply status refusal");
                },
                [&](std::istream& frame, uint32_t index) {
                    check(accepted && decoded++ == index, "private reply decoder preceded acceptance or frame order");
                    check(frame.get() == 'a' + static_cast<int>(index), "private reply decoder received wrong frame");
                    copy_reply(frame, nullptr, transcript.frame_bytes(index) - 1);
                });
        };
        if (diagnostic) {
            refuses(receive, diagnostic);
            check(decoded == 0 && accepted == refuse_accept, "unverified private reply reached acceptance or decode");
        } else {
            receive();
            check(decoded == transcript.frame_count(), "committed private reply did not reach decoder");
        }
    };
    {
        std::istringstream reply(committed);
        verify(reply, initial, inputs, nullptr);
    }
    {
        std::istringstream reply(committed);
        verify(reply, initial, inputs, "injected private reply status refusal", true);
    }
    {
        auto changed = committed;
        changed[8] ^= 1;
        std::istringstream reply(std::move(changed));
        verify(reply, initial, inputs, "private reply commit mismatch");
    }
    {
        const auto pair = initial.frame_bytes(0) + initial.frame_bytes(1);
        auto swapped = committed;
        std::swap_ranges(swapped.begin(), swapped.begin() + pair, swapped.begin() + pair);
        std::istringstream reply(std::move(swapped));
        verify(reply, initial, inputs, "private reply commit mismatch");
    }
    {
        auto wrong = inputs;
        wrong[2][0] ^= 1;
        std::istringstream reply(committed);
        verify(reply, initial, wrong, "private reply commit mismatch");
    }
    for (const auto& wrong : {ReplyTranscript("other plan/session", epoch, bases),
                              ReplyTranscript("generated plan/session", std::string(32, 'b'), bases)}) {
        std::istringstream reply(committed);
        verify(reply, wrong, inputs, "private reply commit mismatch");
    }
    {
        std::istringstream short_reply(committed.substr(0, 17));
        verify(short_reply, initial, inputs, "short mixed reply");
        std::istringstream trailing(committed + 'x');
        verify(trailing, initial, inputs, "evaluation key record did not end at the expected length");
    }
    {
        class FinalReadFault : public std::stringbuf {
        public:
            explicit FinalReadFault(const std::string& bytes) : std::stringbuf(bytes, std::ios::in) {}

        private:
            int_type underflow() override { return broken_.sgetc(); }
            PipeInputBuffer broken_{-1};
        } fault(committed);
        std::istream reply(&fault);
        verify(reply, initial, inputs, "evaluation key record did not end at the expected length");
        check(reply.bad(), "private reply read error was interpreted as clean EOF");
    }
    {
        ReplySpool spool(initial);
        refuses([&] { spool.append_pair(1, inputs[1], encode); }, "wrong private reply spool append position");
        check(!spool.file_ && spool.phases_ == 0, "out-of-order reply left a live spool");
    }
    {
        ReplySpool spool(initial);
        refuses([&] {
            spool.append_pair(0, inputs[0], [&](std::ostream& frame, uint32_t index) {
                if (index == 0) {
                    encode(frame, index);
                }
            });
        }, "ciphertext frame length differs");
        check(!spool.file_ && spool.phases_ == 0 && spool.written_ == 0, "torn reply pair survived");
    }
    {
        ReplySpool spool(initial);
        spool.file_.reset(std::freopen("/dev/null", "rb", spool.file_.release()));
        check(static_cast<bool>(spool.file_), "could not set private reply write fault");
        refuses([&] { spool.append_pair(0, inputs[0], encode); }, "ciphertext frame length differs");
        check(!spool.file_ && spool.phases_ == 0 && spool.written_ == 0, "failed write left a live reply spool");
    }
    enum class Fault { EarlyEof, Trailing, ReadError, Corrupt, Retire, Close };
    for (const auto fault : {Fault::EarlyEof, Fault::Trailing, Fault::ReadError, Fault::Corrupt, Fault::Retire,
                             Fault::Close}) {
        ReplySpool spool(initial);
        if (fault == Fault::EarlyEof) {
            spool.append_pair(0, inputs[0], encode);
        } else {
            fill(spool);
        }
        if (fault == Fault::Corrupt) {
            const char changed = 'z';
            check(pwrite(fileno(spool.file_.get()), &changed, 1, 8) == 1, "could not mutate private reply spool");
        }
        class CloseFault : public std::stringbuf {
        public:
            explicit CloseFault(int fd) : fd_(fd) {}
        private:
            int sync() override { return ::close(fd_); }
            int fd_;
        } close_fault(fileno(spool.file_.get()));
        std::ostream late_reply(&close_fault);
        std::ostringstream reply;
        std::istringstream request(fault == Fault::Trailing ? "x" : "");
        PipeInputBuffer broken(-1);
        std::istream read_error(&broken);
        const auto finish = [&] {
            spool.finish(fault == Fault::ReadError ? read_error : request,
                         fault == Fault::Close ? late_reply : reply, [&] {
                check(fault != Fault::Retire, "injected private reply retirement failure");
            });
        };
        const char* diagnostics[] = {"incomplete private reply spool",
            "evaluation key record did not end at the expected length",
            "evaluation key record did not end at the expected length", "private reply spool verification failed",
            "injected private reply retirement failure", "private reply spool close failed"};
        refuses(finish, diagnostics[static_cast<unsigned>(fault)]);
        check(!spool.file_ && reply.str().empty(), "private reply survived refusal");
        if (fault == Fault::Close) {
            std::istringstream provisional(close_fault.str());
            verify(provisional, initial, inputs, "private reply commit mismatch");
        }
    }

    // Use small real prefixes so these framing faults need no keys or large
    // ciphertext allocations.
    const auto q20 = std::make_shared<Params>(16, 20, 20);
    const auto prefix = [&](uint32_t towers) {
        return std::make_shared<Params>(q20->GetCyclotomicOrder(), q20->GetParamPartition(0, towers - 1));
    };
    const auto q10 = prefix(10);
    const auto q2 = prefix(2);
    const auto triple = ReplyTranscript::with_residual("generated plan/session", epoch, {q20, q10, q2});
    const ReplyTranscript pair("generated plan/session", epoch, {q10, q2});
    check(triple.root() != pair.root() && triple.frame_count() == ReplyTranscript::residual_count &&
              triple.bytes() == pair.bytes() + ReplyTranscript::phases * triple.frame_bytes(0),
          "private residual reply route or shape differs");
    refuses([&] { ReplyTranscript::with_residual("generated plan/session", epoch, {q20, q2, q10}); },
            "wrong private residual reply bases");
    {
        auto limbs = q10->GetParams();
        std::swap(limbs[0], limbs[1]);
        const auto wrong_q10 = std::make_shared<Params>(q10->GetCyclotomicOrder(), std::move(limbs));
        refuses([&] { ReplyTranscript::with_residual("generated plan/session", epoch, {q20, wrong_q10, q2}); },
                "wrong private residual reply bases");
    }
    const auto encode_triple = [&](std::ostream& frame, uint32_t index) { encode_frame(triple, frame, index); };
    const auto fill_triple = [&](ReplySpool& spool) {
        for (uint32_t phase = 0; phase < inputs.size(); ++phase) {
            const auto before = spool.written_bytes();
            spool.append_residual(phase, inputs[phase], encode_triple);
            check(spool.written_bytes() == before + triple.frame_bytes(0), "private residual did not retire alone");
            spool.append_pair(phase, inputs[phase], [&](std::ostream& frame, uint32_t slot) {
                check(slot < 2, "private residual reply pair slot out of range");
                encode_triple(frame, 3 * phase + 1 + slot);
            });
        }
    };
    const auto committed_triple = [&] {
        ReplySpool spool(triple);
        fill_triple(spool);
        std::istringstream request;
        std::ostringstream wire;
        spool.finish(request, wire, retire);
        check(!spool.file_ && spool.written_bytes() == triple.bytes(), "private residual reply spool did not close");
        return wire.str();
    }();
    {
        std::istringstream reply(committed_triple);
        verify(reply, triple, inputs, nullptr);
        std::istringstream wrong_route(committed_triple);
        verify(wrong_route, pair, inputs, "private reply commit mismatch");
    }
    {
        uint32_t decoded = 0;
        std::istringstream reply(committed_triple);
        refuses([&] {
            receive_private_reply(reply, triple, inputs, retire, [&](std::istream& frame, uint32_t index) {
                ++decoded;
                copy_reply(frame, nullptr, triple.frame_bytes(index));
                frame.get();
            });
        }, "private residual reply decoder exceeded its frame");
        check(decoded == 1, "private residual reply decoded past a faulty frame");
    }
    {
        auto writer = pair;
        std::ostringstream wire;
        for (uint32_t index = 0; index < writer.frame_count(); ++index) {
            writer.write(wire, index, inputs[index / 2],
                         [&](std::ostream& frame, uint32_t kind) { encode_frame(pair, frame, kind); });
        }
        writer.write_commit(wire);
        std::istringstream wrong_route(wire.str());
        verify(wrong_route, triple, inputs, "short mixed reply");
    }
    {
        auto swapped = committed_triple;
        const auto phase_bytes = triple.bytes() / ReplyTranscript::phases;
        std::swap_ranges(swapped.begin(), swapped.begin() + triple.frame_bytes(0), swapped.begin() + phase_bytes);
        std::istringstream reply(std::move(swapped));
        verify(reply, triple, inputs, "private reply commit mismatch");
        auto wrong = inputs;
        wrong[1][0] ^= 1;
        std::istringstream wrong_input(committed_triple);
        verify(wrong_input, triple, wrong, "private reply commit mismatch");
        std::istringstream no_commit(committed_triple.substr(0, triple.bytes()));
        verify(no_commit, triple, inputs, "private reply commit mismatch");
        std::istringstream trailing(committed_triple + 'x');
        verify(trailing, triple, inputs, "evaluation key record did not end at the expected length");
        std::istringstream refused(committed_triple);
        verify(refused, triple, inputs, "injected private reply status refusal", true);
    }
    {
        ReplySpool spool(pair);
        refuses([&] { spool.append_residual(0, inputs[0], encode_triple); },
                "wrong private reply spool append position");
        check(!spool.file_, "legacy spool survived residual append");
    }
    const std::pair<const char*, const char*> triple_faults[] = {
        {"skip", "wrong private reply spool append position"},
        {"order", "wrong private reply spool append position"},
        {"duplicate", "wrong private reply spool append position"},
        {"input", "private residual reply input differs within phase"},
        {"short-pair", "ciphertext frame length differs"},
        {"oversize", "ciphertext frame length differs"},
        {"incomplete", "incomplete private reply spool"},
        {"corrupt", "private reply spool verification failed"},
    };
    for (const auto& [fault, expected] : triple_faults) {
        const std::string kind(fault);
        ReplySpool spool(triple);
        std::istringstream request;
        std::ostringstream reply;
        const auto inaccessible = [](std::ostream&, uint32_t) {
            throw std::logic_error("private reply fault reached encoder");
        };
        refuses([&] {
            if (kind == "skip") {
                spool.append_pair(0, inputs[0], inaccessible);
            } else if (kind == "order") {
                spool.append_residual(1, inputs[1], inaccessible);
            } else if (kind == "oversize") {
                spool.append_residual(0, inputs[0], [&](std::ostream& frame, uint32_t index) {
                    encode_triple(frame, index);
                    frame.put('x');
                    check(!frame && ftello(spool.file_.get()) == static_cast<off_t>(triple.frame_bytes(index)),
                          "private residual reply wrote beyond its frame");
                    frame.clear(); // A cleared stream cannot conceal an overrun attempt.
                });
            } else if (kind == "corrupt") {
                fill_triple(spool);
                const char changed = 'z';
                check(pwrite(fileno(spool.file_.get()), &changed, 1, 8) == 1, "could not mutate residual reply spool");
                spool.finish(request, reply, retire);
            } else {
                spool.append_residual(0, inputs[0], encode_triple);
                if (kind == "duplicate") {
                    spool.append_residual(0, inputs[0], inaccessible);
                } else if (kind == "input") {
                    spool.append_pair(0, inputs[1], inaccessible);
                } else if (kind == "short-pair") {
                    spool.append_pair(0, inputs[0], [&](std::ostream& frame, uint32_t slot) {
                        if (slot == 0) {
                            encode_triple(frame, 1);
                        }
                    });
                } else {
                    spool.finish(request, reply, retire);
                }
            }
        }, expected);
        check(!spool.file_ && reply.str().empty(), "private residual reply survived refusal");
    }
}
#endif

void KeySpool::write(std::ostream& out, const Key& key, uint32_t id, const std::string& epoch) {
    check(key && key->GetKeyTag() == epoch, "evaluation key does not belong to the active epoch");
    RecordHash hash(id, epoch, key_shape(key->GetCryptoContext()));
    const auto identity = little_endian(id);
    out.write(reinterpret_cast<const char*>(identity.data()), identity.size());
    out.write(epoch.data(), epoch.size());
    HashWriteBuffer buffer(out, hash);
    std::ostream record(&buffer);
    write_eval_key(record, key);
    const auto digest = hash.finish();
    check(static_cast<bool>(out.write(reinterpret_cast<const char*>(digest.data()), digest.size())),
          "evaluation key digest write failed");
}

KeySpool::KeySpool(std::istream& in, Context context, const std::vector<uint32_t>& indices,
                   std::string expected_epoch)
    : context_(std::move(context)), epoch_(std::move(expected_epoch)), record_bytes_(record_size(key_shape(context_))) {
    check(epoch_.empty() || epoch_.size() == 32, "invalid expected evaluation key epoch");
    const auto shape = key_shape(context_);
    auto order = indices;
    order.push_back(0);
    check(order.size() <= 9, "too many spool evaluation keys");
    const auto* temp = std::getenv("TMPDIR");
    file_ = open_unlinked_scratch(std::string(temp ? temp : "/tmp") + "/pllm-openfhe-keys.XXXXXX", {
        "cannot create private evaluation key spool", "cannot unlink private evaluation key spool",
        "cannot secure evaluation key spool", "cannot open evaluation key spool"});
    Block block;
    for (const auto id : order) {
        const auto identity = little_endian(id);
        Word received;
        std::string epoch(32, '\0');
        check(!records_.count(id) &&
                  static_cast<bool>(in.read(reinterpret_cast<char*>(received.data()), received.size())) &&
                  received == identity && static_cast<bool>(in.read(epoch.data(), epoch.size())),
              "wrong, duplicate or truncated evaluation key identity");
        // Older callers learn the epoch from record one; a prebound epoch
        // must match even that record, before hashing or reading any payload.
        if (epoch_.empty()) {
            epoch_ = epoch;
        }
        check(epoch == epoch_, "evaluation key epoch changed");
        RecordHash hash(id, epoch_, shape);
        const auto offset = written_;
        for (uint64_t remaining = record_bytes_; remaining;) {
            const auto count = std::min<uint64_t>(remaining, block.size());
            check(static_cast<bool>(in.read(reinterpret_cast<char*>(block.data()), count)),
                  "short evaluation key spool input");
            hash.update(block.data(), count);
            check(std::fwrite(block.data(), 1, count, file_.get()) == count, "evaluation key spool write failed");
            remaining -= count;
            written_ += count;
        }
        const auto digest = hash.finish();
        Digest claimed;
        check(static_cast<bool>(in.read(reinterpret_cast<char*>(claimed.data()), claimed.size())) && claimed == digest,
              "evaluation key ingress digest mismatch");
        records_.emplace(id, Record{offset, digest});
        check(std::fflush(file_.get()) == 0, "evaluation key spool flush failed");
#ifdef __linux__
        const auto fd = fileno(file_.get());
        check(fdatasync(fd) == 0 && posix_fadvise(fd, offset, record_bytes_, POSIX_FADV_DONTNEED) == 0,
              "evaluation key spool cache release failed");
#endif
    }
}

KeySpool::Key KeySpool::load(uint32_t id) {
    auto& record = records_.at(id);
    check(file_ && fseeko(file_.get(), static_cast<off_t>(record.offset), SEEK_SET) == 0,
          "evaluation key spool seek failed");
    RecordHash hash(id, epoch_, key_shape(context_));
    HashFileReadBuffer buffer(file_.get(), hash, record_bytes_);
    std::istream input(&buffer);
    auto key = read_eval_key_record(input, context_, epoch_);
    check(buffer.remaining() == 0 && hash.finish() == record.digest, "evaluation key reload digest mismatch");
#ifdef __linux__
    check(posix_fadvise(fileno(file_.get()), record.offset, record_bytes_, POSIX_FADV_DONTNEED) == 0,
          "evaluation key reload cache release failed");
#endif
    read_ += record_bytes_;
    if (record.loaded) {
        reload_ += record_bytes_;
    }
    record.loaded = true;
    return key;
}

void KeySpool::close() {
    if (file_) {
        check(std::fclose(file_.release()) == 0, "evaluation key spool close failed");
    }
}

namespace {

// A scratch record has no in-file header or trusted digest. Offsets and
// lengths are assigned by the evaluator before accepting any payload.
struct ScratchRecord {
    uint64_t offset;
    uint64_t length;

    void check_range(std::FILE* file, uint64_t cap) const {
        check(cap <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()) &&
                  offset <= cap && length <= cap - offset &&
                  ftello(file) == static_cast<off_t>(offset) && !std::ferror(file),
              "invalid private scratch record range or position");
    }

    template <class Encode>
    RecordDigest append(std::FILE* file, uint64_t cap, RecordHash hash, Encode encode) const {
        check_range(file, cap);
        HashWriteBuffer buffer(file, hash, length);
        std::ostream bytes(&buffer);
        encode(bytes);
        check(bytes.good() && buffer.written() == length && std::fflush(file) == 0 && !std::ferror(file) &&
                  ftello(file) == static_cast<off_t>(offset + length),
              "private scratch record write or length failed");
#ifdef __linux__
        const auto fd = fileno(file);
        check(fdatasync(fd) == 0 && posix_fadvise(fd, offset, length, POSIX_FADV_DONTNEED) == 0,
              "private scratch cache release failed");
#endif
        return hash.finish();
    }

    template <class Read>
    void replay(std::FILE* file, uint64_t cap, RecordHash hash, const RecordDigest& expected, Read read) const {
        check_range(file, cap);
        HashFileReadBuffer buffer(file, hash, length);
        std::istream bytes(&buffer);
        read(bytes);
        check(bytes.good() && buffer.remaining() == 0 && !std::ferror(file) &&
                  ftello(file) == static_cast<off_t>(offset + length),
              "private scratch record read or length failed");
        check(hash.finish() == expected, "private scratch record digest mismatch");
    }
};

void require_scratch_end(std::FILE* file, uint64_t cap) {
    check(ftello(file) == static_cast<off_t>(cap) && !std::ferror(file) &&
              std::fgetc(file) == EOF && std::feof(file) && !std::ferror(file),
          "private scratch did not end cleanly at the expected offset");
}

using Custody = Q54CiphertextCustody;
constexpr uint32_t q54_ring = 131072;
constexpr uint32_t q54_slots = 4096;

enum class CustodyRole : uint64_t { Residual = 1, Key = 2, Value = 3 };

void check_coordinates(const Q54CustodyBinding& binding, Custody::Kind kind) {
    require_epoch(binding.epoch, "invalid Q54 custody epoch");
    const bool pair = kind == Custody::Kind::Kv || kind == Custody::Kind::RawKv;
    check((pair || kind == Custody::Kind::Residual) && binding.phase < (pair ? 2U : 3U) &&
              binding.group == 0 && binding.active_rows == (binding.phase == 0 ? 4U : 1U) &&
              binding.source_prefix == 4 + binding.phase &&
              binding.target_prefix == binding.source_prefix + (pair ? 1U : 0U),
          "invalid Q54 custody coordinates");
}

uint64_t scale_word(double scale) {
    static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
    uint64_t word;
    std::memcpy(&word, &scale, sizeof(word));
    return word;
}

struct CustodyRecord {
    Custody::Kind kind;
    CustodyRole role;
    std::shared_ptr<Params> basis;
    uint32_t level;
    uint32_t degree;
    double scale;
    ScratchRecord scratch;

    RecordHash hash(const Q54CustodyBinding& binding) const {
        const bool raw_kv = kind == Custody::Kind::RawKv;
        auto hash = raw_kv
            ? RecordHash("pllm/openfhe/q54-local-raw-kv-custody/v2")
            : RecordHash("pllm/openfhe/q54-local-ciphertext-custody/v1");
        hash.update(binding.plan.data(), binding.plan.size());
        hash.update(binding.epoch.data(), binding.epoch.size());
        for (auto word : {static_cast<uint64_t>(role), uint64_t{binding.phase}, uint64_t{binding.active_rows},
                          uint64_t{binding.group}, uint64_t{binding.source_prefix}, uint64_t{binding.target_prefix},
                          uint64_t{basis->GetRingDimension()}, uint64_t{basis->GetParams().size()},
                          uint64_t{level}, uint64_t{q54_slots}, scale_word(scale), scratch.offset, scratch.length}) {
            hash.word(word);
        }
        if (raw_kv) {
            hash.word(degree);
        }
        hash.bind_basis(*basis);
        return hash;
    }

    void check_ciphertext(const Custody::Context& context, const std::string& epoch,
                          const Custody::Ciphertext& ciphertext) const {
        check(ciphertext && ciphertext.use_count() == 1, "Q54 custody requires a sole ciphertext owner");
        check(ciphertext->GetCryptoContext() == context && ciphertext->GetKeyTag() == epoch &&
                  ciphertext->GetEncodingType() == lbcrypto::CKKS_PACKED_ENCODING &&
                  ciphertext->GetSlots() == q54_slots && ciphertext->GetLevel() == level &&
                  ciphertext->GetNoiseScaleDeg() == degree &&
                  scale_word(ciphertext->GetScalingFactor()) == scale_word(scale) &&
                  ciphertext->GetElements().size() == 2,
              "Q54 custody ciphertext state or tag differs");
        const auto& limbs = basis->GetParams();
        for (const auto& poly : ciphertext->GetElements()) {
            check(poly.GetFormat() == Format::EVALUATION && poly.GetParams() && *poly.GetParams() == *basis &&
                      poly.GetAllElements().size() == limbs.size(),
                  "Q54 custody ciphertext basis differs");
            for (size_t i = 0; i < limbs.size(); ++i) {
                const auto& limb = poly.GetElementAtIndex(i);
                check(limb.GetFormat() == Format::EVALUATION && limb.GetParams() && *limb.GetParams() == *limbs[i] &&
                          limb.GetValues().GetLength() == q54_ring,
                      "Q54 custody ciphertext limb differs");
            }
        }
    }

    Custody::Ciphertext decode(std::istream& in, const Custody::Context& context, const std::string& epoch) const {
        Word received{};
        check(static_cast<bool>(in.read(reinterpret_cast<char*>(received.data()), received.size())) &&
                  received == little_endian(scale_word(scale)),
              "Q54 custody scale word differs");
        auto value = std::make_shared<lbcrypto::CiphertextImpl<DCRTPoly>>(context, epoch, lbcrypto::CKKS_PACKED_ENCODING);
        value->SetElements(read_polynomials(in, basis, 2));
        value->SetSlots(q54_slots);
        value->SetLevel(level);
        value->SetNoiseScaleDeg(degree);
        value->SetScalingFactor(scale);
        return value;
    }
};

std::vector<CustodyRecord> custody_layout(const Custody::Context& context, Custody::Kind kind) {
    check(static_cast<bool>(context), "missing Q54 custody context");
    const auto crypto = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    check(static_cast<bool>(crypto), "Q54 custody requires CKKS parameters");
    const auto& q = crypto->GetElementParams();
    check(q && q->GetRingDimension() == q54_ring && q->GetParams().size() == 54,
          "Q54 custody context geometry differs");
    std::vector<CustodyRecord> layout;
    uint64_t offset = 0;
    const auto add = [&](CustodyRole role, uint32_t towers, uint32_t degree = 1) {
        const auto level = 54 - towers;
        const auto scale = degree == 2 ? crypto->GetScalingFactorRealBig(level) : crypto->GetScalingFactorReal(level);
        check(std::isfinite(scale) && scale > 0, "invalid Q54 custody nominal scale");
        const auto length = 8 + uint64_t{16} * q54_ring * towers;
        auto basis = std::make_shared<Params>(q->GetCyclotomicOrder(), q->GetParamPartition(0, towers - 1));
        layout.push_back({kind, role, std::move(basis), level, degree, scale, {offset, length}});
        offset += length;
    };
    if (kind == Custody::Kind::Residual) {
        add(CustodyRole::Residual, 20);
    } else if (kind == Custody::Kind::RawKv) {
        add(CustodyRole::Key, 44, 2);
        add(CustodyRole::Value, 25, 2);
    } else {
        add(CustodyRole::Key, 43);
        add(CustodyRole::Value, 24);
    }
    return layout;
}

}  // namespace

Q54CiphertextCustody::Q54CiphertextCustody(Context context, Q54CustodyBinding binding, Kind kind)
    : context_(std::move(context)), binding_(std::move(binding)), kind_(kind) {
    check_coordinates(binding_, kind_);
}

void Q54CiphertextCustody::seal_residual(const Ciphertext& residual) {
    seal(Kind::Residual, residual, nullptr);
}

void Q54CiphertextCustody::seal_kv(const Ciphertext& key, const Ciphertext& value) {
    seal(Kind::Kv, key, &value);
}

void Q54CiphertextCustody::seal_raw_kv(const Ciphertext& key, const Ciphertext& value) {
    seal(Kind::RawKv, key, &value);
}

void Q54CiphertextCustody::seal(Kind kind, const Ciphertext& first, const Ciphertext* second) {
    const bool already_used = used_;
    abort();
    check(!already_used && kind == kind_, "wrong or spent Q54 custody seal");
    const auto layout = custody_layout(context_, kind_);
    const auto cap = layout.back().scratch.offset + layout.back().scratch.length;
    const std::array<const Ciphertext*, 2> members{&first, second};
    for (size_t i = 0; i < layout.size(); ++i) {
        layout[i].check_ciphertext(context_, binding_.epoch, *members[i]);
    }

    auto file = open_unlinked_scratch("./pllm-openfhe-custody.XXXXXX");
    // Rewind for decode must read the file again, including bytes that would
    // otherwise remain in a stdio read-ahead buffer from verification.
    check(std::setvbuf(file.get(), nullptr, _IONBF, 0) == 0, "cannot disable Q54 scratch buffering");
    std::array<RecordDigest, 2> digests{};
    for (size_t i = 0; i < layout.size(); ++i) {
        const auto& record = layout[i];
        digests[i] = record.scratch.append(file.get(), cap, record.hash(binding_), [&](std::ostream& out) {
            const auto scale = little_endian(scale_word((*members[i])->GetScalingFactor()));
            out.write(reinterpret_cast<const char*>(scale.data()), scale.size());
            write_polynomials(out, (*members[i])->GetElements(), record.basis, 2);
        });
    }
    for (size_t i = 0; i < layout.size(); ++i) {
        originals_[i] = *members[i];
    }
    expected_digests_ = digests;
    file_ = std::move(file);
}

Q54CiphertextCustody::Ciphertext Q54CiphertextCustody::take_residual(const Q54CustodyBinding& expected) {
    auto pending = take(Kind::Residual, expected);
    return std::move(pending[0]);
}

std::array<Q54CiphertextCustody::Ciphertext, 2> Q54CiphertextCustody::take_kv(const Q54CustodyBinding& expected) {
    return take(Kind::Kv, expected);
}

std::array<Q54CiphertextCustody::Ciphertext, 2> Q54CiphertextCustody::take_raw_kv(const Q54CustodyBinding& expected) {
    return take(Kind::RawKv, expected);
}

std::array<Q54CiphertextCustody::Ciphertext, 2> Q54CiphertextCustody::take(
    Kind kind, const Q54CustodyBinding& expected) {
    // Burn the slot before any lifetime, binding, or file verification.
    used_ = true;
    auto file = std::move(file_);
    const auto digests = expected_digests_;
    const bool originals_retired = originals_[0].expired() && originals_[1].expired();
    abort();
    check(file && kind == kind_, "wrong, empty or spent Q54 custody load");
    check(originals_retired, "Q54 custody original is still live");
    check_coordinates(expected, kind_);
    check(expected.plan == binding_.plan && expected.epoch == binding_.epoch && expected.phase == binding_.phase &&
              expected.active_rows == binding_.active_rows && expected.group == binding_.group &&
              expected.source_prefix == binding_.source_prefix && expected.target_prefix == binding_.target_prefix,
          "Q54 custody binding differs");
    const auto layout = custody_layout(context_, kind_);
    const auto cap = layout.back().scratch.offset + layout.back().scratch.length;
    const auto rewind = [&] {
        check(fseeko(file.get(), 0, SEEK_SET) == 0 && !std::ferror(file.get()), "cannot rewind Q54 scratch");
    };

    rewind();
    for (size_t i = 0; i < layout.size(); ++i) {
        const auto& record = layout[i];
        record.scratch.replay(file.get(), cap, record.hash(expected), digests[i], [&](std::istream& in) {
            Block block;
            for (auto remaining = record.scratch.length; remaining != 0;) {
                const auto count = std::min<uint64_t>(block.size(), remaining);
                const bool complete = static_cast<bool>(in.read(reinterpret_cast<char*>(block.data()), count));
                check(!std::ferror(file.get()), "Q54 scratch read I/O failed");
                check(complete, "short Q54 scratch record");
                remaining -= count;
            }
        });
    }
    require_scratch_end(file.get(), cap);

#ifdef PLLM_OPENFHE_Q54_CUSTODY_TEST
    if (after_verify_) {
        after_verify_(fileno(file.get()));
    }
#endif
    rewind();
    std::array<Ciphertext, 2> pending;
    for (size_t i = 0; i < layout.size(); ++i) {
        const auto& record = layout[i];
        record.scratch.replay(file.get(), cap, record.hash(expected), digests[i], [&](std::istream& in) {
            pending[i] = record.decode(in, context_, expected.epoch);
#ifdef PLLM_OPENFHE_Q54_CUSTODY_TEST
            if (on_decode_) {
                on_decode_(i, pending[i]);
            }
#endif
        });
    }
    require_scratch_end(file.get(), cap);
#ifdef PLLM_OPENFHE_Q54_CUSTODY_TEST
    if (before_close_) {
        before_close_(fileno(file.get()));
    }
#endif
    check(std::fclose(file.release()) == 0, "Q54 custody close failed");
    return pending;
}

void Q54CiphertextCustody::abort() noexcept {
    used_ = true;
    file_.reset();
    originals_ = {};
    expected_digests_ = {};
}

#ifdef PLLM_OPENFHE_Q54_CUSTODY_TEST
void check_q54_ciphertext_custody(const Custody::Context& context, const std::string& epoch) {
    const auto refuses = [](const auto& run, const char* message) {
        try {
            run();
        } catch (const std::exception& error) {
            if (std::strcmp(error.what(), message) != 0) {
                throw std::runtime_error(std::string("expected Q54 refusal '") + message + "', got '" + error.what() + "'");
            }
            return;
        }
        throw std::logic_error(std::string("Q54 custody fault was accepted; expected: ") + message);
    };
    const auto check_closed = [](int fd) {
        check(fcntl(fd, F_GETFD) == -1 && errno == EBADF, "Q54 scratch survived retirement");
    };
    const Q54CustodyBinding residual{{1}, epoch, 0, 4, 0, 4, 4};
    auto kv = residual;
    ++kv.target_prefix;
    const auto residual_layout = custody_layout(context, Custody::Kind::Residual);
    const auto kv_layout = custody_layout(context, Custody::Kind::Kv);
    // Distinct dense words in both components and every limb, with nonzero upper
    // 32 bits even in the smallest Q limb. Independent of the record codec.
    const auto coefficient = [](uint64_t marker, size_t component, size_t tower, uint32_t index) {
        return (marker << 32) + (component << 25) + (tower << 17) + index;
    };
    const auto make = [&](const CustodyRecord& record, uint64_t marker, std::shared_ptr<Params> basis = {}) {
        auto value = std::make_shared<lbcrypto::CiphertextImpl<DCRTPoly>>(context, epoch, lbcrypto::CKKS_PACKED_ENCODING);
        if (!basis) {
            basis = record.basis;
        }
        std::vector<DCRTPoly> polys;
        for (size_t component = 0; component < 2; ++component) {
            DCRTPoly poly(basis, Format::EVALUATION, false);
            for (size_t tower = 0; tower < basis->GetParams().size(); ++tower) {
                const auto& params = basis->GetParams()[tower];
                check(coefficient(marker, component, tower, q54_ring - 1) < params->GetModulus().ConvertToInt(),
                      "Q54 fixture coefficient exceeds modulus");
                NativeVector words(q54_ring, params->GetModulus());
                for (uint32_t index = 0; index < q54_ring; ++index) {
                    words[index] = coefficient(marker, component, tower, index);
                }
                NativePoly limb(params, Format::EVALUATION);
                limb.SetValues(std::move(words), Format::EVALUATION);
                poly.SetElementAtIndex(tower, std::move(limb));
            }
            polys.push_back(std::move(poly));
        }
        value->SetElements(std::move(polys));
        value->SetSlots(q54_slots);
        value->SetLevel(record.level);
        value->SetNoiseScaleDeg(record.degree);
        value->SetScalingFactor(record.scale);
        return value;
    };
    const auto check_parity = [&](const CustodyRecord& record, const Custody::Ciphertext& value, uint64_t marker) {
        record.check_ciphertext(context, epoch, value);
        for (size_t component = 0; component < 2; ++component) {
            const auto& limbs = value->GetElements()[component].GetAllElements();
            for (size_t tower = 0; tower < limbs.size(); ++tower) {
                for (uint32_t index = 0; index < q54_ring; ++index) {
                    check(limbs[tower][index].ConvertToInt() == coefficient(marker, component, tower, index),
                          "Q54 custody changed a coefficient");
                }
            }
        }
    };
    const auto check_wire = [&](int fd, const CustodyRecord& record, size_t towers, uint64_t marker) {
        for (size_t component = 0; component < 2; ++component) {
            for (size_t tower = 0; tower < towers; ++tower) {
                const uint32_t index = q54_ring - 1;
                const auto offset = record.scratch.offset + 8 + 8 * ((component * towers + tower) * q54_ring + index);
                unsigned char bytes[8];
                check(pread(fd, bytes, sizeof(bytes), offset) == sizeof(bytes), "cannot read Q54 wire sample");
                auto expected = coefficient(marker, component, tower, index);
                for (auto byte : bytes) {
                    check(byte == expected % 256, "Q54 custody wire order or endianness differs");
                    expected /= 256;
                }
            }
        }
    };
    const auto flip_byte = [](int fd, off_t offset) {
        unsigned char byte;
        check(pread(fd, &byte, 1, offset) == 1, "cannot read Q54 mutation byte");
        byte ^= 1;
        check(pwrite(fd, &byte, 1, offset) == 1, "cannot mutate Q54 fixture");
    };
    const auto replace_fd = [](int fd, int mode) {
        const auto replacement = open("/dev/null", mode | O_CLOEXEC);
        check(replacement >= 0, "cannot open Q54 I/O fault sink");
        const auto replaced = dup2(replacement, fd);
        ::close(replacement);
        check(replaced == fd, "cannot replace Q54 scratch descriptor");
    };
    const auto spent = [&](Custody& slot) {
        refuses([&] { slot.take_residual(residual); }, "wrong, empty or spent Q54 custody load");
    };
    const auto seal_residual = [&](Custody& slot) {
        slot.seal_residual(make(residual_layout[0], 7));
        const auto fd = fileno(slot.file_.get());
        const auto flags = fcntl(fd, F_GETFD);
        struct stat info;
        check(flags >= 0 && (flags & FD_CLOEXEC) != 0 && fstat(fd, &info) == 0 && info.st_nlink == 0,
              "Q54 scratch is not unlinked and close-on-exec");
        return fd;
    };
    {
        auto file = open_unlinked_scratch("./pllm-openfhe-custody-check.XXXXXX");
        const auto encode = [](std::ostream& out) { out.write("xx", 2); };
        const RecordHash hash("pllm/openfhe/private-scratch-check/v1");
        refuses([&] { ScratchRecord{0, 2}.append(file.get(), 1, hash, encode); },
                "invalid private scratch record range or position");
        refuses([&] { ScratchRecord{1, 1}.append(file.get(), 2, hash, encode); },
                "invalid private scratch record range or position");
        refuses([&] { ScratchRecord{0, 1}.append(file.get(), 1, hash, encode); },
                "private scratch record write or length failed");
        require_scratch_end(file.get(), 0);
        replace_fd(fileno(file.get()), O_WRONLY);
        check(fseeko(file.get(), 0, SEEK_SET) == 0, "cannot inject Q54 EOF read fault");
        refuses([&] { require_scratch_end(file.get(), 0); },
                "private scratch did not end cleanly at the expected offset");
        check(std::ferror(file.get()) && !std::feof(file.get()), "Q54 fixture did not produce a read error");
    }
    for (bool buffered : {false, true}) {
        char buffer[BUFSIZ];
        auto file = open_unlinked_scratch("./pllm-openfhe-custody-check.XXXXXX");
        check(std::setvbuf(file.get(), buffered ? buffer : nullptr, buffered ? _IOFBF : _IONBF,
                           buffered ? sizeof(buffer) : 0) == 0, "cannot configure Q54 I/O fault buffer");
        const int fd = fileno(file.get());
        const RecordHash hash("pllm/openfhe/private-scratch-check/v1");
        refuses([&] {
            ScratchRecord{0, 2}.append(file.get(), 2, hash, [&](std::ostream& out) {
                if (!buffered) {
                    replace_fd(fd, O_RDONLY);
                }
                out.write("xx", 2);
                check(bool(out) == buffered, "Q54 fixture did not separate fwrite from fflush");
                if (buffered) {
                    replace_fd(fd, O_RDONLY);
                }
            });
        }, "private scratch record write or length failed");
        check(std::ferror(file.get()), "Q54 fixture did not produce a stdio write error");
        file.reset();
        check_closed(fd);
    }
    {
        Custody slot(context, residual, Custody::Kind::Residual);
        const auto fd = seal_residual(slot);
        check_wire(fd, residual_layout[0], 20, 7);
        check_parity(residual_layout[0], slot.take_residual(residual), 7);
        check_closed(fd);
        spent(slot);
        refuses([&] { slot.seal_residual({}); }, "wrong or spent Q54 custody seal");
    }
    {
        Custody slot(context, residual, Custody::Kind::Residual);
        spent(slot);
        refuses([&] { slot.seal_residual({}); }, "wrong or spent Q54 custody seal");
    }
    {
        Custody slot(context, residual, Custody::Kind::Residual);
        const auto fd = seal_residual(slot);
        slot.abort();
        check_closed(fd);
        spent(slot);
    }
    {
        Custody slot(context, residual, Custody::Kind::Residual);
        auto original = make(residual_layout[0], 7);
        slot.seal_residual(original);
        const auto fd = fileno(slot.file_.get());
        refuses([&] { slot.take_residual(residual); }, "Q54 custody original is still live");
        check_closed(fd);
        original.reset();
        spent(slot);
    }
    {
        Custody slot(context, residual, Custody::Kind::Residual);
        auto original = make(residual_layout[0], 7);
        auto alias = original;
        refuses([&] { slot.seal_residual(original); }, "Q54 custody requires a sole ciphertext owner");
        spent(slot);
    }
    for (const auto* fault : {"tag", "scale", "basis", "poly-format", "limb-format", "limb-basis"}) {
        Custody slot(context, residual, Custody::Kind::Residual);
        auto limbs = residual_layout[0].basis->GetParams();
        std::swap(limbs[0], limbs[1]);
        auto wrong_basis = std::make_shared<Params>(2 * q54_ring, std::move(limbs));
        const std::string field(fault);
        auto original = make(residual_layout[0], 7, field == "basis" ? wrong_basis : nullptr);
        const char* message = "Q54 custody ciphertext state or tag differs";
        if (field == "tag") {
            original->SetKeyTag(std::string(32, epoch[0] == 'a' ? 'b' : 'a'));
        } else if (field == "scale") {
            original->SetScalingFactor(std::nextafter(residual_layout[0].scale, 0.0));
        } else if (field == "basis" || field == "poly-format") {
            if (field == "poly-format") {
                original->GetElements().back().OverrideFormat(Format::COEFFICIENT);
            }
            message = "Q54 custody ciphertext basis differs";
        } else {
            auto& limbs = original->GetElements().back().GetAllElements();
            if (field == "limb-format") {
                limbs.back().OverrideFormat(Format::COEFFICIENT);
            } else {
                limbs.back() = limbs.front();
            }
            message = "Q54 custody ciphertext limb differs";
        }
        refuses([&] { slot.seal_residual(original); }, message);
        spent(slot);
    }
    for (const auto* fault : {"plan", "epoch", "later-phase", "rows", "source", "target", "group"}) {
        Custody slot(context, residual, Custody::Kind::Residual);
        const auto fd = seal_residual(slot);
        const std::string field(fault);
        auto wrong = residual;
        const char* message = "Q54 custody binding differs";
        if (field == "plan") {
            ++wrong.plan[0];
        } else if (field == "epoch") {
            wrong.epoch[0] = epoch[0] == 'a' ? 'b' : 'a';
        } else if (field == "later-phase") {
            ++wrong.phase;
            wrong.active_rows = 1;
            ++wrong.source_prefix;
            ++wrong.target_prefix;
        } else {
            message = "invalid Q54 custody coordinates";
            if (field == "rows") {
                --wrong.active_rows;
            } else if (field == "source") {
                ++wrong.source_prefix;
            } else if (field == "target") {
                ++wrong.target_prefix;
            } else {
                ++wrong.group;
            }
        }
        refuses([&] { slot.take_residual(wrong); }, message);
        check_closed(fd);
        spent(slot);
    }
    for (const auto* fault : {"corrupt", "short", "trailing", "io", "role"}) {
        Custody slot(context, residual, Custody::Kind::Residual);
        const auto fd = seal_residual(slot);
        const auto bytes = residual_layout[0].scratch.length;
        const std::string field(fault);
        if (field == "role") {
            refuses([&] { slot.take_kv(kv); }, "wrong, empty or spent Q54 custody load");
        } else {
            const char* message = "private scratch record digest mismatch";
            if (field == "corrupt") {
                flip_byte(fd, 8);
            } else if (field == "short" || field == "trailing") {
                check(ftruncate(fd, field == "short" ? bytes - 1 : bytes + 1) == 0, "cannot resize Q54 fixture");
                message = field == "short" ? "short Q54 scratch record" :
                                             "private scratch did not end cleanly at the expected offset";
            } else {
                replace_fd(fd, O_WRONLY);
                message = "Q54 scratch read I/O failed";
            }
            refuses([&] { slot.take_residual(residual); }, message);
        }
        check_closed(fd);
        spent(slot);
    }
    for (bool close_fault : {false, true}) {
        Custody slot(context, residual, Custody::Kind::Residual);
        const auto fd = seal_residual(slot);
        std::weak_ptr<lbcrypto::CiphertextImpl<DCRTPoly>> quarantined;
        bool decoded = false;
        slot.on_decode_ = [&](size_t i, const Custody::Ciphertext& value) {
            check(i == 0 && !decoded && value.use_count() == 1, "Q54 residual was not held in quarantine");
            quarantined = value;
            decoded = true;
        };
        if (close_fault) {
            slot.before_close_ = [&](int current) {
                check(current == fd && !quarantined.expired() && ::close(fd) == 0,
                      "cannot inject Q54 close fault after decode");
            };
        } else {
            slot.after_verify_ = [&](int current) {
                check(current == fd && !decoded, "Q54 mutation did not occur between passes");
                flip_byte(fd, 8);
            };
        }
        Custody::Ciphertext output;
        refuses([&] { output = slot.take_residual(residual); },
                close_fault ? "Q54 custody close failed" : "private scratch record digest mismatch");
        check(decoded && quarantined.expired() && !output, "Q54 residual fault did not destroy quarantine");
        check_closed(fd);
        spent(slot);
    }
    {
        Custody slot(context, kv, Custody::Kind::Kv);
        refuses([&] { slot.seal_kv(make(kv_layout[1], 13), make(kv_layout[0], 11)); },
                "Q54 custody ciphertext state or tag differs");
        refuses([&] { slot.take_kv(kv); }, "wrong, empty or spent Q54 custody load");
    }
    for (bool key_survives : {false, true}) {
        Custody slot(context, kv, Custody::Kind::Kv);
        auto key = make(kv_layout[0], 11);
        auto value = make(kv_layout[1], 13);
        slot.seal_kv(key, value);
        const auto fd = fileno(slot.file_.get());
        (key_survives ? value : key).reset();
        refuses([&] { slot.take_kv(kv); }, "Q54 custody original is still live");
        check_closed(fd);
        (key_survives ? key : value).reset();
        refuses([&] { slot.take_kv(kv); }, "wrong, empty or spent Q54 custody load");
    }
    using Kind = Custody::Kind;
    const auto check_pair_codec = [&](Kind kind, const auto& layout, auto seal, auto take,
                                      uint32_t key_towers, uint32_t value_towers, const std::string& fault) {
        Custody slot(context, kv, kind);
        (slot.*seal)(make(layout[0], 11), make(layout[1], 13));
        const auto fd = fileno(slot.file_.get());
        const auto& value = layout[1];
        const auto cap = value.scratch.offset + value.scratch.length;
        std::array<Custody::Ciphertext, 2> outputs;
        if (fault != "none") {
            check(fseeko(slot.file_.get(), value.scratch.offset, SEEK_SET) == 0, "cannot seek Q54 value fixture");
            // Both records pass digest preflight. V then fails its codec
            // after K has been decoded into quarantine.
            auto fixture = make(value, 13);
            if (fault == "noncanonical") {
                auto& last = fixture->GetElements().back().GetAllElements().back();
                last[q54_ring - 1] = last.GetParams()->GetModulus();
            }
            slot.expected_digests_[1] = value.scratch.append(slot.file_.get(), cap, value.hash(kv), [&](std::ostream& out) {
                const auto scale = fault == "scale" ? Word{} : little_endian(scale_word(value.scale));
                out.write(reinterpret_cast<const char*>(scale.data()), scale.size());
                write_polynomials(out, fixture->GetElements(), value.basis, 2);
            });
            fixture.reset();
            size_t decoded = 0;
            std::weak_ptr<lbcrypto::CiphertextImpl<DCRTPoly>> key;
            slot.on_decode_ = [&](size_t i, const Custody::Ciphertext& member) {
                check(i == 0 && decoded == 0 && member.use_count() == 1, "Q54 key was not held in quarantine");
                key = member;
                ++decoded;
            };
            refuses([&] { outputs = (slot.*take)(kv); },
                    fault == "scale" ? "Q54 custody scale word differs" : "noncanonical evaluation key coefficient");
            check(decoded == 1 && key.expired() && !outputs[0] && !outputs[1],
                  "failed Q54 value did not destroy key quarantine with zero release");
        } else {
            struct stat info;
            check(fstat(fd, &info) == 0 && info.st_size == static_cast<off_t>(cap),
                  "Q54 pair scratch length differs");
            check_wire(fd, layout[0], key_towers, 11);
            check_wire(fd, layout[1], value_towers, 13);
            outputs = (slot.*take)(kv);
            check_parity(layout[0], outputs[0], 11);
            check_parity(layout[1], outputs[1], 13);
        }
        check_closed(fd);
        refuses([&] { (slot.*take)(kv); }, "wrong, empty or spent Q54 custody load");
    };

    const auto raw = custody_layout(context, Kind::RawKv);
    const auto crypto = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(context->GetCryptoParameters());
    check(raw.size() == 2 &&
              raw[0].role == CustodyRole::Key && raw[1].role == CustodyRole::Value &&
              raw[0].basis->GetParams().size() == 44 && raw[0].level == 10 && raw[0].degree == 2 &&
              scale_word(raw[0].scale) == scale_word(crypto->GetScalingFactorRealBig(10)) &&
              raw[1].basis->GetParams().size() == 25 && raw[1].level == 29 && raw[1].degree == 2 &&
              scale_word(raw[1].scale) == scale_word(crypto->GetScalingFactorRealBig(29)) &&
              raw[0].scratch.offset == 0 && raw[0].scratch.length == 92'274'696 &&
              raw[1].scratch.offset == 92'274'696 && raw[1].scratch.length == 52'428'808,
          "wrong Q54 raw KV layout");
    for (const auto& member : raw) {
        // Hold all metadata and bytes fixed while changing the custody domain.
        auto legacy = member;
        legacy.kind = Kind::Kv;
        auto raw_hash = member.hash(kv);
        auto legacy_hash = legacy.hash(kv);
        const auto bytes = little_endian(scale_word(member.scale));
        raw_hash.update(bytes.data(), bytes.size());
        legacy_hash.update(bytes.data(), bytes.size());
        check(raw_hash.finish() != legacy_hash.finish(), "Q54 raw KV member reused a legacy digest");
    }
    for (const std::string fault : {"none", "scale", "noncanonical"}) {
        check_pair_codec(Kind::Kv, kv_layout, &Custody::seal_kv, &Custody::take_kv, 43, 24, fault);
        check_pair_codec(Kind::RawKv, raw, &Custody::seal_raw_kv, &Custody::take_raw_kv, 44, 25, fault);
    }
    {
        Custody slot(context, kv, Kind::RawKv);
        slot.seal_raw_kv(make(raw[0], 17), make(raw[1], 19));
        const auto fd = fileno(slot.file_.get());
        std::array<std::weak_ptr<lbcrypto::CiphertextImpl<DCRTPoly>>, 2> quarantined;
        size_t decoded = 0;
        slot.after_verify_ = [&](int current) {
            check(current == fd && decoded == 0, "Q54 raw pair mutation did not occur between passes");
            flip_byte(fd, raw[1].scratch.offset + raw[1].scratch.length - 8);
        };
        slot.on_decode_ = [&](size_t i, const Custody::Ciphertext& member) {
            check(i < quarantined.size() && i == decoded && member.use_count() == 1,
                  "Q54 raw pair was not held in quarantine");
            quarantined[i] = member;
            ++decoded;
        };
        std::array<Custody::Ciphertext, 2> outputs;
        refuses([&] { outputs = slot.take_raw_kv(kv); }, "private scratch record digest mismatch");
        check(decoded == 2 && quarantined[0].expired() && quarantined[1].expired() && !outputs[0] && !outputs[1],
              "failed Q54 raw pair did not destroy quarantine with zero release");
        check_closed(fd);
        refuses([&] { slot.take_raw_kv(kv); }, "wrong, empty or spent Q54 custody load");
    }
    for (const auto kind : {Kind::RawKv, Kind::Kv}) {
        Custody slot(context, kv, kind);
        if (kind == Kind::RawKv) {
            slot.seal_raw_kv(make(raw[0], 17), make(raw[1], 19));
            const auto fd = fileno(slot.file_.get());
            refuses([&] { slot.take_kv(kv); }, "wrong, empty or spent Q54 custody load");
            check_closed(fd);
        } else {
            refuses([&] { slot.seal_raw_kv({}, {}); }, "wrong or spent Q54 custody seal");
            refuses([&] { slot.take_kv(kv); }, "wrong, empty or spent Q54 custody load");
        }
        refuses([&] { slot.take_raw_kv(kv); }, "wrong, empty or spent Q54 custody load");
    }
    {
        auto key = make(raw[0], 17);
        auto value = make(raw[1], 19);
        Custody old_value(context, kv, Kind::RawKv);
        refuses([&] { old_value.seal_raw_kv(key, make(kv_layout[1], 19)); },
                "Q54 custody ciphertext state or tag differs");
        refuses([&] { old_value.seal_raw_kv(key, value); }, "wrong or spent Q54 custody seal");
        Custody swapped(context, kv, Kind::RawKv);
        refuses([&] { swapped.seal_raw_kv(value, key); }, "Q54 custody ciphertext state or tag differs");
        const std::array<Custody::Ciphertext*, 2> originals{&key, &value};
        for (size_t member = 0; member < originals.size(); ++member) {
            const auto& original = *originals[member];
            {
                auto alias = original;
                Custody slot(context, kv, Kind::RawKv);
                refuses([&] { slot.seal_raw_kv(key, value); }, "Q54 custody requires a sole ciphertext owner");
                alias.reset();
                refuses([&] { slot.seal_raw_kv(key, value); }, "wrong or spent Q54 custody seal");
            }
            for (const bool wrong_degree : {true, false}) {
                Custody slot(context, kv, Kind::RawKv);
                if (wrong_degree) {
                    original->SetNoiseScaleDeg(3 - raw[member].degree);
                } else {
                    original->SetScalingFactor(std::nextafter(raw[member].scale, 0.0));
                }
                refuses([&] { slot.seal_raw_kv(key, value); }, "Q54 custody ciphertext state or tag differs");
                original->SetNoiseScaleDeg(raw[member].degree);
                original->SetScalingFactor(raw[member].scale);
                refuses([&] { slot.seal_raw_kv(key, value); }, "wrong or spent Q54 custody seal");
            }
        }
    }
    for (const bool key_survives : {false, true}) {
        Custody slot(context, kv, Kind::RawKv);
        auto key = make(raw[0], 17);
        auto value = make(raw[1], 19);
        slot.seal_raw_kv(key, value);
        const auto fd = fileno(slot.file_.get());
        (key_survives ? value : key).reset();
        refuses([&] { slot.take_raw_kv(kv); }, "Q54 custody original is still live");
        check_closed(fd);
        (key_survives ? key : value).reset();
        refuses([&] { slot.take_raw_kv(kv); }, "wrong, empty or spent Q54 custody load");
    }
}
#endif

}  // namespace pllm::openfhe
