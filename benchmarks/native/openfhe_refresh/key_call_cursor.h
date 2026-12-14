#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

namespace pllm::openfhe {

// Built locally from admitted operators. No schedule lengths or IDs come from the key stream.
struct KeyCall {
    uint16_t phase, op, record, substep;
    uint32_t id;

    bool operator==(const KeyCall& other) const {
        return phase == other.phase && op == other.op && record == other.record &&
               substep == other.substep && id == other.id;
    }
};

class KeyCallCursor {
public:
    static constexpr std::size_t capacity = 3;
    // Two phases: 114 RMS and 26 SiLU records, at most four rotations per record,
    // three single-tile projections (7 baby + 15 giant each), one gated product.
    static constexpr std::size_t max_calls = 2 * ((114 + 26) * 4 + 3 * (7 + 15) + 1);

    void append(KeyCall call) {
        if (started_ || closed_ || calls_.size() >= max_calls) {
            closed_ = true;
            throw std::runtime_error("invalid key schedule admission");
        }
        calls_.push_back(call);
    }

    // On any failure the caller unwinds ContinuationKeys, clearing partial registries
    // and closing its unlinked spool. A failed cursor cannot resume or publish.
    template<class Replace>
    void consume(KeyCall actual, Replace replace) {
        if (closed_ || next_ == calls_.size() || !(calls_[next_] == actual)) {
            closed_ = true;
            throw std::runtime_error("unexpected physical key call");
        }
        started_ = true;
        if (!installed_.count(actual.id)) {
            closed_ = true;
            auto desired = installed_;
            if (desired.size() == capacity) {
                auto victim = desired.begin();
                auto farthest = next_;
                for (auto it = desired.begin(); it != desired.end(); ++it) {
                    std::size_t use = next_ + 1;
                    while (use < calls_.size() && calls_[use].id != *it) {
                        ++use;
                    }
                    if (use > farthest) {
                        victim = it;
                        farthest = use;
                    }
                }
                desired.erase(victim);
            }
            desired.insert(actual.id);
            replace(desired);  // retire_except and verify expired owners before loading
            installed_.swap(desired);
            closed_ = false;
        }
        ++next_;
    }

    std::size_t consumed() const { return next_; }

    void finish() {
        const bool complete = !closed_ && started_ && next_ == calls_.size();
        closed_ = true;
        if (!complete) {
            throw std::runtime_error("unfinished physical key calls");
        }
    }

private:
    std::vector<KeyCall> calls_;
    std::set<uint32_t> installed_;
    std::size_t next_ = 0;
    bool started_ = false, closed_ = false;
};
}  // namespace pllm::openfhe
