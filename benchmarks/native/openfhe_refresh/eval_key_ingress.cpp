#include "eval_key_ingress.h"
#include "pipe_admission.h"
#include "utils/prng/blake2.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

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

class RecordHash {
public:
    explicit RecordHash(const char* domain) {
        check(blake2b_init(&state_, RecordDigest{}.size()) == 0, "record digest init failed");
        update(domain, std::char_traits<char>::length(domain) + 1);
    }

    RecordHash(uint32_t id, const std::string& epoch, const Shape& shape) {
        check(epoch.size() == 32 && epoch.find_first_not_of("0123456789abcdef") == std::string::npos,
              "invalid evaluation key epoch");
        check(blake2b_init(&state_, KeySpool::Digest{}.size()) == 0, "evaluation key digest init failed");
        constexpr char domain[] = "pllm/openfhe/local-key-spool/v1";
        update(domain, sizeof(domain));
        update(epoch.data(), epoch.size());
        for (auto value : {uint64_t{id}, uint64_t{shape.digits}, uint64_t{shape.basis->GetRingDimension()},
                           record_size(shape)}) {
            word(value);
        }
        bind_basis(*shape.basis);
    }

    RecordHash(uint32_t phase, const std::string& epoch, const Params& basis, uint64_t size) {
        check(epoch.size() == 32 && epoch.find_first_not_of("0123456789abcdef") == std::string::npos,
              "invalid ciphertext frame epoch");
        check(blake2b_init(&state_, RecordDigest{}.size()) == 0, "ciphertext digest init failed");
        constexpr char domain[] = "pllm/openfhe/local-post-mlp-residual/v1";
        update(domain, sizeof(domain));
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

private:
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
    blake2b_state state_{};
};

class KeyWriteBuffer : public std::streambuf {
public:
    KeyWriteBuffer(std::ostream& out, RecordHash& hash) : out_(out), hash_(hash) {}
    uint64_t written() const { return written_; }

private:
    int_type overflow(int_type value) override {
        if (traits_type::eq_int_type(value, traits_type::eof())) {
            return traits_type::not_eof(value);
        }
        const auto byte = traits_type::to_char_type(value);
        return xsputn(&byte, 1) == 1 ? value : traits_type::eof();
    }

    std::streamsize xsputn(const char* bytes, std::streamsize count) override {
        if (!out_.write(bytes, count)) {
            return 0;
        }
        hash_.update(bytes, count);
        written_ += count;
        return count;
    }
    std::ostream& out_;
    RecordHash& hash_;
    uint64_t written_ = 0;
};

class KeyReadBuffer : public std::streambuf {
public:
    KeyReadBuffer(std::FILE* file, RecordHash& hash, uint64_t size) : file_(file), hash_(hash), remaining_(size) {}
    uint64_t remaining() const { return remaining_; }

private:
    std::streamsize xsgetn(char* bytes, std::streamsize count) override {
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
    std::array<char, 4096> block;
    while (remaining) {
        const auto count = std::min<uint64_t>(remaining, block.size());
        check(static_cast<bool>(in.read(block.data(), count)), "short private reply frame");
        check(!out || static_cast<bool>(out->write(block.data(), count)), "private reply pipe write failed");
        remaining -= count;
    }
}

constexpr char reply_commit_marker[] = "PLLMCKKSREPLY1";

}  // namespace

RecordDigest read_bound_ciphertext_frame(
    std::istream& wire, uint32_t phase, const std::string& epoch, const Params& basis,
    const std::function<void(std::istream&)>& decode) {
    const auto size = 8 + uint64_t{16} * basis.GetRingDimension() * basis.GetParams().size();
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
    const auto size = 8 + uint64_t{16} * basis.GetRingDimension() * basis.GetParams().size();
    RecordHash hash(phase, epoch, basis, size);
    KeyWriteBuffer buffer(wire, hash);
    std::ostream frame(&buffer);
    encode(frame);
    check(frame.good() && wire.good() && buffer.written() == size, "ciphertext frame length differs");
    return hash.finish();
}

void require_residual_replay(const RecordDigest& input, const RecordDigest& replay) {
    check(input == replay, "post-MLP replay ciphertext differs from its phase RMS input");
}

void KeySpool::write(std::ostream& out, const Key& key, uint32_t id, const std::string& epoch) {
    check(key && key->GetKeyTag() == epoch, "evaluation key does not belong to the active epoch");
    RecordHash hash(id, epoch, key_shape(key->GetCryptoContext()));
    const auto identity = little_endian(id);
    out.write(reinterpret_cast<const char*>(identity.data()), identity.size());
    out.write(epoch.data(), epoch.size());
    KeyWriteBuffer buffer(out, hash);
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
    std::string path = std::string(temp ? temp : "/tmp") + "/pllm-openfhe-keys.XXXXXX";
    const auto fd = mkstemp(path.data());
    check(fd >= 0, "cannot create private evaluation key spool");
    if (unlink(path.c_str()) != 0) {
        ::close(fd);
        throw std::runtime_error("cannot unlink private evaluation key spool");
    }
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) == -1
#ifdef __APPLE__
        || fcntl(fd, F_NOCACHE, 1) == -1
#endif
    ) {
        ::close(fd);
        throw std::runtime_error("cannot secure evaluation key spool");
    }
    file_.reset(fdopen(fd, "w+b"));
    if (!file_) {
        ::close(fd);
        throw std::runtime_error("cannot open evaluation key spool");
    }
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
    KeyReadBuffer buffer(file_.get(), hash, record_bytes_);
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

ReplyTranscript::ReplyTranscript(std::string request, std::string epoch, std::array<Basis, 2> bases)
    : epoch_(std::move(epoch)), bases_(std::move(bases)) {
    RecordHash hash("pllm/openfhe/private-reply/request/v1");
    hash.update(request.data(), request.size());
    hash.update(epoch_.data(), epoch_.size());
    root_ = hash.finish();
}

uint64_t ReplyTranscript::frame_bytes(uint32_t index) const {
    const auto& basis = *bases_[index % bases_.size()];
    return 8 + uint64_t{16} * basis.GetRingDimension() * basis.GetParams().size();
}

uint64_t ReplyTranscript::bytes() const {
    return phases * (frame_bytes(0) + frame_bytes(1));
}

void ReplyTranscript::advance(uint32_t index, const RecordDigest& input, const RecordDigest& output) {
    RecordHash hash("pllm/openfhe/private-reply/record/v1");
    hash.update(root_.data(), root_.size());
    for (const auto value : {uint64_t{index / 2}, uint64_t{index % 2}, frame_bytes(index)}) {
        const auto word = little_endian(value);
        hash.update(word.data(), word.size());
    }
    hash.update(input.data(), input.size());
    hash.update(output.data(), output.size());
    root_ = hash.finish();
    ++next_;
}

void ReplyTranscript::write(std::ostream& wire, uint32_t index, const RecordDigest& input,
                            const std::function<void(std::ostream&)>& encode) {
    check(index == next_ && index < count, "wrong private reply frame order");
    const auto output = write_bound_ciphertext_frame(wire, index, epoch_, *bases_[index % 2], encode);
    advance(index, input, output);
}

void ReplyTranscript::read(std::istream& wire, uint32_t index, const RecordDigest& input,
                           const std::function<void(std::istream&)>& consume) {
    check(index == next_ && index < count, "wrong private reply frame order");
    const auto output = read_bound_ciphertext_frame(wire, index, epoch_, *bases_[index % 2], consume);
    advance(index, input, output);
}

void ReplyTranscript::write_commit(std::ostream& wire) const {
    const auto word = little_endian(count);
    check(next_ == count && static_cast<bool>(wire.write(reply_commit_marker, sizeof(reply_commit_marker))
              .write(reinterpret_cast<const char*>(word.data()), word.size())
              .write(reinterpret_cast<const char*>(root_.data()), root_.size()).flush()),
          "could not commit private reply");
}

void ReplyTranscript::read_commit(std::istream& wire) const {
    std::array<char, sizeof(reply_commit_marker)> marker;
    Word count_word;
    RecordDigest root;
    check(next_ == count && static_cast<bool>(wire.read(marker.data(), marker.size())
              .read(reinterpret_cast<char*>(count_word.data()), count_word.size())
              .read(reinterpret_cast<char*>(root.data()), root.size())) &&
              std::equal(marker.begin(), marker.end(), reply_commit_marker) &&
              count_word == little_endian(count) && root == root_,
          "private reply commit mismatch");
    require_end_of_key_stream(wire);
}

void receive_private_reply(std::istream& wire, ReplyTranscript transcript,
                           const std::array<RecordDigest, ReplyTranscript::phases>& inputs,
                           const std::function<void(std::istream&, std::size_t)>& decode) {
    std::array<std::string, ReplyTranscript::count> frames;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        auto& raw = frames[i];
        raw.resize(transcript.frame_bytes(i));
        transcript.read(wire, i, inputs[i / 2], [&](std::istream& frame) {
            check(static_cast<bool>(frame.read(raw.data(), raw.size())), "short mixed reply");
        });
    }
    transcript.read_commit(wire);  // A valid commit alone cannot authorize decoding.
    for (std::size_t i = 0; i < frames.size(); ++i) {
        StagedReplyBuffer buffer(frames[i]);
        std::istream frame(&buffer);
        decode(frame, i);
        require_end_of_key_stream(frame);
    }
}

ReplySpool::ReplySpool(ReplyTranscript transcript) : initial_(transcript), appended_(std::move(transcript)) {
    // Generated evaluator already selected and pinned its scratch directory.
    char path[] = "./pllm-openfhe-replies.XXXXXX";
#ifdef __linux__
    const int fd = mkostemp(path, O_CLOEXEC);
#else
    // The isolated evaluator never spawns or execs another process.
    const int fd = mkstemp(path);
#endif
    check(fd >= 0, "cannot create private reply spool");
    if (unlink(path) != 0 || fcntl(fd, F_SETFD, FD_CLOEXEC) == -1
#ifdef __APPLE__
        || fcntl(fd, F_NOCACHE, 1) == -1
#endif
    ) {
        ::close(fd);
        throw std::runtime_error("cannot secure private reply spool");
    }
    file_.reset(fdopen(fd, "w+b"));
    if (!file_) {
        ::close(fd);
        throw std::runtime_error("cannot open private reply spool");
    }
}

void ReplySpool::append(uint32_t index, const RecordDigest& input, const std::function<void(std::ostream&)>& encode) {
    check(file_ && index == count_ && index < ReplyTranscript::count &&
              ftello(file_.get()) == static_cast<off_t>(written_),
          "wrong private reply spool append position");
    ReplyFileBuffer buffer(file_.get());
    std::ostream record(&buffer);
    appended_.write(record, index, input, encode);
    const auto bytes = appended_.frame_bytes(index);
    check(std::fflush(file_.get()) == 0 && ftello(file_.get()) == static_cast<off_t>(written_ + bytes),
          "private reply spool append failed");
#ifdef __linux__
    const int fd = fileno(file_.get());
    check(fdatasync(fd) == 0 && posix_fadvise(fd, written_, bytes, POSIX_FADV_DONTNEED) == 0,
          "private reply spool cache release failed");
#endif
    inputs_[index] = input;
    ++count_;
    written_ += bytes;
}

void ReplySpool::replay(std::ostream* wire) {
    check(fseeko(file_.get(), 0, SEEK_SET) == 0, "cannot seek private reply spool");
    ReplyFileBuffer buffer(file_.get());
    std::istream record(&buffer);
    auto verified = initial_;
    uint64_t offset = 0;
    for (uint32_t index = 0; index < count_; ++index) {
        const auto size = verified.frame_bytes(index);
        verified.read(record, index, inputs_[index], [&](std::istream& frame) { copy_reply(frame, wire, size); });
        offset += size;
        check(ftello(file_.get()) == static_cast<off_t>(offset), "private reply spool offset mismatch");
    }
    check(offset == written_ && std::fgetc(file_.get()) == EOF && std::feof(file_.get()) &&
              !std::ferror(file_.get()) && verified.root() == appended_.root(),
          "private reply spool verification failed");
}

void ReplySpool::finish(std::istream& request, std::ostream& wire, const std::function<void()>& retire_keys) {
    require_end_of_key_stream(request);
    check(file_ && count_ == ReplyTranscript::count && written_ == appended_.bytes(),
          "incomplete private reply spool");
    retire_keys();
    replay(nullptr);
    replay(&wire);
    check(static_cast<bool>(wire.flush()), "private reply pipe flush failed");
    check(std::fclose(file_.release()) == 0, "private reply spool close failed");
    appended_.write_commit(wire);
}

void check_reply_spool(const std::array<ReplyTranscript::Basis, 2>& bases) {
    const auto refuses = [](const auto& run, const char* expected) {
        try {
            run();
        } catch (const std::runtime_error& error) {
            check(std::string(error.what()) == expected, "wrong private reply runtime refusal");
            return;
        } catch (const std::invalid_argument& error) {
            check(std::string(error.what()) == expected, "wrong private reply input refusal");
            return;
        }
        throw std::logic_error("private reply fault was accepted");
    };
    const ReplyTranscript initial("offline request", std::string(32, 'a'), bases);
    const auto input = [](uint32_t phase) {
        RecordDigest digest{};
        digest.front() = phase;
        return digest;
    };
    const auto append = [&](ReplySpool& spool, uint32_t index) {
        const std::string bytes(initial.frame_bytes(index), static_cast<char>('a' + index));
        spool.append(index, input(index / 2), [&](std::ostream& out) { out.write(bytes.data(), bytes.size()); });
    };
    const auto fill = [&](ReplySpool& spool) {
        for (uint32_t i = 0; i < ReplyTranscript::count; ++i) {
            append(spool, i);
        }
    };
    const auto retire = [] {};

    std::ostringstream valid;
    {
        ReplySpool spool(initial);
        const int fd = fileno(spool.file_.get());
        const int flags = fcntl(fd, F_GETFD);
        struct stat status{};
        check(flags >= 0 && (flags & FD_CLOEXEC) && fstat(fd, &status) == 0 &&
                  status.st_nlink == 0 && (status.st_mode & 0777) == 0600,
              "private reply spool has unsafe ownership");
        refuses([&] { append(spool, 2); }, "wrong private reply spool append position");
        fill(spool);
        std::istringstream trailing("trailing request");
        refuses([&] { spool.finish(trailing, valid, retire); },
                "evaluation key record did not end at the expected length");
        check(valid.str().empty(), "private reply emitted before request EOF");
        std::istringstream request;
        refuses([&] { spool.finish(request, valid, [] { throw std::runtime_error("key retirement failed"); }); },
                "key retirement failed");
        check(valid.str().empty(), "private reply emitted before key retirement");
        // A fresh test stream supplies EOF again; the production owner exits
        // on the first failure and never retries a spool.
        std::istringstream finished;
        spool.finish(finished, valid, retire);
        check(!spool.file_, "committed spool remained open");
    }
    const auto verify = [&](const std::string& bytes, const ReplyTranscript& transcript, bool wrong_input = false) {
        std::istringstream wire(bytes);
        auto received = transcript;
        for (uint32_t i = 0; i < ReplyTranscript::count; ++i) {
            received.read(wire, i, input(i / 2 + (wrong_input ? 1 : 0)),
                          [&](std::istream& frame) { copy_reply(frame, nullptr, received.frame_bytes(i)); });
        }
        received.read_commit(wire);
    };
    const auto bytes = valid.str();
    const auto payload = bytes.substr(0, initial.bytes());
    const auto commit = bytes.substr(initial.bytes());
    using TestFile = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
    class FinalReadFault : public std::streambuf {
    public:
        FinalReadFault(TestFile& file, PipeInputBuffer& pipe, off_t expected)
            : file_(file), pipe_(pipe), expected_(expected) {}

        bool triggered = false;

    private:
        std::streamsize xsgetn(char* bytes, std::streamsize count) override {
            return pipe_.sgetn(bytes, count);
        }

        int_type underflow() override {
            // Let every frame and the full commit arrive before causing a real
            // read(2) error on the final EOF probe.
            check(lseek(fileno(file_.get()), 0, SEEK_CUR) == expected_, "final read fault fired early");
            check(std::fclose(file_.release()) == 0, "could not set final read fault");
            triggered = true;
            return pipe_.sgetc();
        }

        TestFile& file_;
        PipeInputBuffer& pipe_;
        off_t expected_;
    };
    enum class ReplyEnd { Clean, Trailing, ReadError };
    for (const auto end : {ReplyEnd::Clean, ReplyEnd::Trailing, ReplyEnd::ReadError}) {
        TestFile file(std::tmpfile(), &std::fclose);
        check(file && std::fwrite(bytes.data(), 1, bytes.size(), file.get()) == bytes.size() &&
                  (end != ReplyEnd::Trailing || std::fputc('x', file.get()) == 'x') &&
                  fseeko(file.get(), 0, SEEK_SET) == 0, "could not stage committed test reply");
        PipeInputBuffer pipe(fileno(file.get()));
        FinalReadFault fault(file, pipe, bytes.size());
        std::istream wire(end == ReplyEnd::ReadError ? static_cast<std::streambuf*>(&fault) : &pipe);
        unsigned decode_calls = 0;
        std::ostringstream output;
        const auto receive = [&] {
            receive_private_reply(wire, initial, {input(0), input(1), input(2)},
                [&](std::istream& frame, std::size_t i) {
                    ++decode_calls;
                    copy_reply(frame, &output, initial.frame_bytes(i));
                });
        };
        if (end == ReplyEnd::Clean) {
            receive();
            check(wire.eof() && !wire.bad() && decode_calls == ReplyTranscript::count && output.str() == payload,
                  "clean committed reply did not reach the decoder exactly once per frame");
        } else {
            refuses(receive, "evaluation key record did not end at the expected length");
            check(end == ReplyEnd::ReadError ? fault.triggered && wire.bad() : wire.good(),
                  "private reply final read reported the wrong stream state");
            check(decode_calls == 0 && output.str().empty(), "unverified private reply reached the decoder");
        }
    }
    const auto residual = [&](const std::string& raw, uint32_t phase) {
        std::istringstream request(raw);
        return read_bound_ciphertext_frame(request, phase, std::string(32, 'a'), *bases[0],
            [&](std::istream& frame) { copy_reply(frame, nullptr, initial.frame_bytes(0)); });
    };
    const auto original = payload.substr(0, initial.frame_bytes(0));
    auto substituted = original;
    substituted.back() ^= 1;
    require_residual_replay(residual(original, 0), residual(original, 0));
    refuses([&] { require_residual_replay(residual(original, 0), residual(substituted, 0)); },
            "post-MLP replay ciphertext differs from its phase RMS input");
    refuses([&] { require_residual_replay(residual(original, 0), residual(original, 1)); },
            "post-MLP replay ciphertext differs from its phase RMS input");
    refuses([&] { residual(original.substr(0, original.size() - 1), 0); }, "short private reply frame");
    verify(bytes, initial);
    refuses([&] { verify(bytes.substr(0, 17), initial); }, "short private reply frame");
    refuses([&] { verify(payload, initial); }, "private reply commit mismatch");
    refuses([&] { verify(payload + commit + commit, initial); },
            "evaluation key record did not end at the expected length");
    refuses([&] { verify(commit + payload, initial); }, "private reply commit mismatch");
    refuses([&] { verify(bytes, initial, true); }, "private reply commit mismatch");
    const auto pair = initial.frame_bytes(0) + initial.frame_bytes(1);
    refuses([&] { verify(bytes.substr(pair, pair) + bytes.substr(0, pair) + bytes.substr(2 * pair), initial); },
            "private reply commit mismatch");
    refuses([&] { verify(bytes, ReplyTranscript("other request", std::string(32, 'b'), bases)); },
            "private reply commit mismatch");

    for (const bool truncate : {false, true}) {
        ReplySpool spool(initial);
        fill(spool);
        const int fd = fileno(spool.file_.get());
        const char changed = 'z';
        check(truncate ? ftruncate(fd, initial.bytes() - 1) == 0 : pwrite(fd, &changed, 1, 0) == 1,
              "could not set spool verification fault");
        std::istringstream request;
        std::ostringstream wire;
        refuses([&] { spool.finish(request, wire, retire); },
                truncate ? "short private reply frame" : "private reply spool verification failed");
        check(wire.str().empty(), "damaged private spool published bytes");
    }
    {
        ReplySpool spool(initial);
        // Replace the backing with a read-only descriptor to exercise the
        // failed-write path without filling a real disk.
        spool.file_.reset(freopen("/dev/null", "rb", spool.file_.release()));
        check(static_cast<bool>(spool.file_), "could not set spool write fault");
        refuses([&] { append(spool, 0); }, "ciphertext frame length differs");
        check(spool.written_bytes() == 0, "failed private spool write advanced");
    }
    {
        ReplySpool spool(initial);
        fill(spool);
        class CloseFault : public std::stringbuf {
        public:
            explicit CloseFault(int fd) : fd_(fd) {}
        private:
            int sync() override { return ::close(fd_); }
            int fd_;
        } fault(fileno(spool.file_.get()));
        std::ostream wire(&fault);
        std::istringstream request;
        refuses([&] { spool.finish(request, wire, retire); }, "private reply spool close failed");
        check(fault.str() == payload, "private reply committed after close failure");
    }
    {
        ReplySpool spool(initial);
        fill(spool);
        class DisconnectedReply : public std::streambuf {
            std::streamsize xsputn(const char*, std::streamsize) override { return 0; }
        } fault;
        std::ostream wire(&fault);
        std::istringstream request;
        refuses([&] { spool.finish(request, wire, retire); }, "private reply pipe write failed");
    }
    {
        ReplySpool spool(initial);
        append(spool, 0);
        std::istringstream request;
        std::ostringstream wire;
        refuses([&] { spool.finish(request, wire, retire); }, "incomplete private reply spool");
        check(wire.str().empty(), "incomplete private reply published bytes");
    }
    {
        ReplySpool spool(initial);
        fill(spool);
        class BrokenRequest : public std::streambuf {
            int_type underflow() override { throw std::ios_base::failure("request pipe read failed"); }
        } fault;
        std::istream request(&fault);
        std::ostringstream wire;
        refuses([&] { spool.finish(request, wire, retire); },
                "evaluation key record did not end at the expected length");
        check(wire.str().empty(), "disconnected request published private reply");
    }
}

}  // namespace pllm::openfhe
