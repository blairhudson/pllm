#include "eval_key_ingress.h"
#include "utils/prng/blake2.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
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

}  // namespace pllm::openfhe
