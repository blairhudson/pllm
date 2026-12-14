#if !defined(PLLM_OPENFHE_Q54_ALLOCATIONS) || !defined(PLLM_OPENFHE_Q54_REPLY_TEST) || !defined(__APPLE__)
#error "Link this TU only into the opt-in Darwin Q54 parser allocation fixture"
#endif

#include "q54_parser_allocations.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <malloc/malloc.h>
#include <new>
#include <pthread.h>
#include <unistd.h>

namespace {

using namespace q54_allocations;
constexpr std::size_t slots = 16384;
constexpr std::size_t no_arm = static_cast<std::size_t>(Arm::rms) + 1;

struct Entry {
    const void* base = nullptr;
    std::uint64_t birth = 0;
    std::size_t bytes = 0;
    std::size_t arm = no_arm;
    std::size_t requested = 0;
};

struct Ledger {
    bool open = false;
    std::size_t bytes = 0;
    std::size_t limbs = 0;
    std::size_t peak = 0;
    std::size_t limb_bytes = 0;
};

Entry registry[slots];
LimbLifetime rms_journal[slots];
std::size_t rms_count = 0;
static_assert(sizeof(registry) <= arena_bytes);
static_assert(sizeof(rms_journal) <= arena_bytes - sizeof(registry));
Ledger ledgers[no_arm];
std::atomic<bool> enabled{false};
static_assert(decltype(enabled)::is_always_lock_free);
thread_local bool owner = false;
thread_local bool in_operator = false;
std::size_t entries = 0;
std::size_t active = no_arm;
std::uint64_t sequence = 0;
bool step_open = false;
Phase current_phase = Phase::count;
Step step;

[[noreturn]] void fail(const char* detail) noexcept {
    constexpr char message[] = "Q54 parser allocation ledger: ";
    (void)::write(STDERR_FILENO, message, sizeof(message) - 1);
    (void)::write(STDERR_FILENO, detail, std::strlen(detail));
    (void)::write(STDERR_FILENO, "\n", 1);
    std::_Exit(1);
}

void check(bool condition, const char* detail = "invalid measurement state") noexcept {
    if (!condition)
        fail(detail);
}

struct OperatorGuard {
    OperatorGuard() noexcept {
        check(!in_operator, "recursive C++ allocation or deallocation");
        in_operator = true;
    }
    ~OperatorGuard() { in_operator = false; }
};

std::size_t arm_index(Arm arm) {
    return static_cast<std::size_t>(arm);
}

std::size_t bucket(const void* base) {
    // Malloc's large blocks are page-aligned. Mix high bits before masking.
    auto bits = reinterpret_cast<std::uintptr_t>(base);
    bits ^= bits >> 17;
    bits *= UINT64_C(0x9e3779b97f4a7c15);
    return (bits >> 50) & (slots - 1);
}

std::size_t find(const void* base) {
    auto i = bucket(base);
    while (registry[i].base && registry[i].base != base)
        i = (i + 1) & (slots - 1);
    return i;
}

Entry remove(std::size_t i) {
    const auto freed = registry[i];
    registry[i] = {};
    --entries;
    // Reinsert the following cluster so lookups never stop at a deleted slot.
    for (auto next = (i + 1) & (slots - 1); registry[next].base; next = (next + 1) & (slots - 1)) {
        const auto displaced = registry[next];
        registry[next] = {};
        registry[find(displaced.base)] = displaced;
    }
    return freed;
}

std::uint64_t tick() {
    check(sequence != std::numeric_limits<std::uint64_t>::max(), "event counter overflow");
    return ++sequence;
}

void observe_peak() {
    auto& ledger = ledgers[active];
    const bool rms = active == arm_index(Arm::rms);
    const auto fixed = rms ? rms_fixed_bytes : fixed_bytes;
    check(ledger.bytes <= std::numeric_limits<std::size_t>::max() - fixed, "charged peak overflow");
    const auto charged = ledger.bytes + fixed;
    if (charged > ledger.peak)
        ledger.peak = charged;
    if (step_open) {
        auto& phase_peak = step.phase_peaks[static_cast<std::size_t>(current_phase)];
        if (charged > phase_peak)
            phase_peak = charged;
        if (charged > step.peak)
            step.peak = charged;
        if (rms) {
            // Entry and births cover the maximum: a free removes non-limb
            // bytes or subtracts the same limb bytes from both counters.
            check(ledger.limb_bytes <= ledger.bytes, "invalid RMS non-limb accounting");
            const auto nonlimb_bytes = ledger.bytes - ledger.limb_bytes;
            step.rms_nonlimb_peak_bytes = std::max(step.rms_nonlimb_peak_bytes, nonlimb_bytes);
        }
    }
}

void record_birth(const void* base, std::size_t requested) {
    check(entries < slots / 2, "allocation registry overflow");
    auto& entry = registry[find(base)];
    check(!entry.base, "alias or duplicate allocation base");
    const auto bytes = malloc_size(base);
    check(bytes >= requested && bytes != 0, "malloc_size misses requested allocation");
    const bool limb = requested == mib;
    if (limb && active == arm_index(Arm::rms))
        check(bytes == mib, "RMS limb malloc_size must equal 1 MiB");
    entry = {base, tick(), bytes, active, requested};
    ++entries;
    if (active == no_arm)
        return;
    auto& ledger = ledgers[active];
    check(bytes <= std::numeric_limits<std::size_t>::max() - ledger.bytes, "live byte counter overflow");
    ledger.bytes += bytes;
    ledger.limbs += limb;
    if (limb) {
        ledger.limb_bytes += bytes;  // Subtotal of the checked byte sum.
        if (active == arm_index(Arm::rms)) {
            check(rms_count < slots, "RMS limb journal overflow");
            rms_journal[rms_count++] = {entry.birth, 0};
        }
    }
    if (step_open) {
        check(step.births != std::numeric_limits<std::size_t>::max(), "allocation counter overflow");
        ++step.births;
        step.limb_births += limb;
        step.phase_limb_births[static_cast<std::size_t>(current_phase)] += limb;
    }
    observe_peak();
}

void record_free(const void* base) {
    const auto i = find(base);
    if (!registry[i].base) {
        // Before enable() (e.g. library initialization) is outside the
        // experiment. An unrecognized free during a trial cannot be credited
        // as a baseline free.
        for (const auto& ledger : ledgers)
            check(!ledger.open, "unrecognized free during trial");
        return;
    }
    const auto freed = remove(i);
    const auto death = tick();
    if (freed.arm != no_arm) {
        auto& ledger = ledgers[freed.arm];
        const bool limb = freed.requested == mib;
        check(ledger.open && ledger.bytes >= freed.bytes && ledger.limbs >= limb, "invalid free accounting");
        ledger.bytes -= freed.bytes;
        ledger.limbs -= limb;
        if (limb) {
            check(ledger.limb_bytes >= freed.bytes, "invalid limb free accounting");
            ledger.limb_bytes -= freed.bytes;
            if (freed.arm == arm_index(Arm::rms)) {
                auto* end = rms_journal + rms_count;
                auto* lifetime = std::lower_bound(rms_journal, end, freed.birth,
                    [](const auto& row, auto birth) { return row.birth < birth; });
                check(lifetime != end && lifetime->birth == freed.birth && lifetime->death == 0,
                      "missing or stale RMS limb generation at free");
                lifetime->death = death;
            }
        }
    }
}

void* allocate(std::size_t size, std::size_t alignment = 0) noexcept {
    const OperatorGuard guard;
    const bool tracking = enabled.load(std::memory_order_acquire);
    check(!tracking || owner, "operator new on a foreign thread");
    void* p = nullptr;
    const auto requested = size == 0 ? 1 : size;
    if (alignment) {
        if (::posix_memalign(&p, alignment, requested) != 0)
            p = nullptr;
    } else {
        p = std::malloc(requested);
    }
    if (tracking) {
        check(p != nullptr, "malloc or posix_memalign failed");
        record_birth(p, requested);
    }
    return p;
}

void* allocate_or_throw(std::size_t size, std::size_t alignment = 0) {
    while (true) {
        if (auto* p = allocate(size, alignment))
            return p;
        const auto handler = std::get_new_handler();
        if (!handler)
            throw std::bad_alloc();
        handler();
    }
}

void* allocate_nothrow(std::size_t size, std::size_t alignment = 0) noexcept {
    try {
        return allocate_or_throw(size, alignment);
    } catch (...) {
        return nullptr;
    }
}

void release(void* p) noexcept {
    const OperatorGuard guard;
    const bool tracking = enabled.load(std::memory_order_acquire);
    check(!tracking || owner, "operator delete on a foreign thread");
    if (tracking && p)
        record_free(p);
    std::free(p);
}

}  // namespace

// Darwin libc++ also exports these typed variants. The descriptor is an
// unversioned enum in Apple's ABI, including when this TU is compiled with
// typed allocation rewriting disabled. It is intentionally not sent to malloc.
namespace std {
enum class __type_descriptor_t : unsigned long long;
}

// Spell the same overload set for scalar and array forms. Placement
// new(ptr) is not an allocation and is deliberately not replaced.
#define Q54_REPLACE_NEW_DELETE(ARRAY)                                                                                  \
    void* operator new ARRAY(std::size_t n) { return allocate_or_throw(n); }                                           \
    void* operator new ARRAY(std::size_t n, std::align_val_t a) {                                                       \
        return allocate_or_throw(n, static_cast<std::size_t>(a));                                                       \
    }                                                                                                                  \
    void* operator new ARRAY(std::size_t n, const std::nothrow_t&) noexcept { return allocate_nothrow(n); }              \
    void* operator new ARRAY(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {                         \
        return allocate_nothrow(n, static_cast<std::size_t>(a));                                                         \
    }                                                                                                                  \
    void* operator new ARRAY(std::size_t n, std::__type_descriptor_t) { return allocate_or_throw(n); }                 \
    void* operator new ARRAY(std::size_t n, std::__type_descriptor_t, const std::nothrow_t&) noexcept {                  \
        return allocate_nothrow(n);                                                                                     \
    }                                                                                                                  \
    void* operator new ARRAY(std::size_t n, std::__type_descriptor_t, std::align_val_t a) {                             \
        return allocate_or_throw(n, static_cast<std::size_t>(a));                                                       \
    }                                                                                                                  \
    void* operator new ARRAY(std::size_t n, std::__type_descriptor_t, std::align_val_t a,                               \
                             const std::nothrow_t&) noexcept {                                                          \
        return allocate_nothrow(n, static_cast<std::size_t>(a));                                                         \
    }                                                                                                                  \
    void operator delete ARRAY(void* p) noexcept { release(p); }                                                       \
    void operator delete ARRAY(void* p, std::size_t) noexcept { release(p); }                                          \
    void operator delete ARRAY(void* p, std::align_val_t) noexcept { release(p); }                                     \
    void operator delete ARRAY(void* p, const std::nothrow_t&) noexcept { release(p); }                                 \
    void operator delete ARRAY(void* p, std::size_t, std::align_val_t) noexcept { release(p); }                        \
    void operator delete ARRAY(void* p, std::align_val_t, const std::nothrow_t&) noexcept { release(p); }                \
    void operator delete ARRAY(void* p, std::__type_descriptor_t) noexcept { release(p); }                             \
    void operator delete ARRAY(void* p, std::__type_descriptor_t, std::size_t) noexcept { release(p); }                 \
    void operator delete ARRAY(void* p, std::__type_descriptor_t, std::align_val_t) noexcept { release(p); }           \
    void operator delete ARRAY(void* p, std::__type_descriptor_t, const std::nothrow_t&) noexcept { release(p); }       \
    void operator delete ARRAY(void* p, std::__type_descriptor_t, std::size_t, std::align_val_t) noexcept { release(p); } \
    void operator delete ARRAY(void* p, std::__type_descriptor_t, std::align_val_t, const std::nothrow_t&) noexcept {    \
        release(p);                                                                                                    \
    }

Q54_REPLACE_NEW_DELETE()
Q54_REPLACE_NEW_DELETE([])
#undef Q54_REPLACE_NEW_DELETE

namespace q54_allocations {

void enable() {
    check(!enabled.load() && !owner && sequence == 0);
    check(pthread_is_threaded_np() == 0, "process is threaded");
    owner = true;
    enabled.store(true, std::memory_order_release);

    // An exact-base witness exercises this executable's replacement path,
    // including array, sized, aligned and nothrow entry points.
    auto* baseline = ::operator new(mib);
    begin(Arm::probe);
    start_step(Phase::stock);
    const auto baseline_id = limb_id(baseline, false);
    auto* first = ::operator new(mib);
    const auto first_id = limb_id(first, true);
    auto* second = ::operator new[](mib, std::align_val_t{64}, std::nothrow);
    const auto second_id = limb_id(second, true);
    check(baseline_id < first_id && first_id < second_id && live_limbs() == 2 &&
          reinterpret_cast<std::uintptr_t>(second) % 64 == 0);
    const std::uint64_t valid[] = {first_id, second_id};
    const std::uint64_t duplicate[] = {first_id, first_id};
    const std::uint64_t foreign[] = {baseline_id, second_id};
    check(covers_live_limbs(valid, 2) && !covers_live_limbs(duplicate, 2) && !covers_live_limbs(foreign, 2),
          "live witness accepted an alias or baseline generation");
    ::operator delete(baseline);
    check(live_limbs() == 2);  // A baseline free cannot reduce trial charge.
    ::operator delete(first, mib);
    ::operator delete[](second, std::align_val_t{64}, std::nothrow);
    const auto checked = end_step();
    check(!covers_live_limbs(valid, 2) && checked.births == 2 && checked.limb_births == 2 &&
          checked.peak >= fixed_bytes + 2 * mib, "retired witness or allocation peak differs");

    // Exercise every deallocation signature with tracked backing. Each
    // scalar/array and Darwin descriptor allocation form must also be seen.
    start_step(Phase::stock);
    constexpr auto aligned = std::align_val_t{64};
    constexpr auto typed = std::__type_descriptor_t{};
#define Q54_PROBE_PAIR(ARRAY, NEW_ARGS, DELETE_ARGS)                                                                    \
    do {                                                                                                               \
        const auto before = event();                                                                                   \
        auto* p = ::operator new ARRAY NEW_ARGS;                                                                        \
        check(limb_id(p, true) > before && live_limbs() == 1, "allocation overload witness failed");                     \
        ::operator delete ARRAY DELETE_ARGS;                                                                            \
        check(live_limbs() == 0, "deallocation overload witness failed");                                               \
    } while (false)
#define Q54_PROBE_FORMS(ARRAY)                                                                                          \
    Q54_PROBE_PAIR(ARRAY, (mib), (p));                                                                                  \
    Q54_PROBE_PAIR(ARRAY, (mib), (p, mib));                                                                             \
    Q54_PROBE_PAIR(ARRAY, (mib, aligned), (p, aligned));                                                                \
    Q54_PROBE_PAIR(ARRAY, (mib, aligned), (p, mib, aligned));                                                           \
    Q54_PROBE_PAIR(ARRAY, (mib, std::nothrow), (p, std::nothrow));                                                        \
    Q54_PROBE_PAIR(ARRAY, (mib, aligned, std::nothrow), (p, aligned, std::nothrow));                                      \
    Q54_PROBE_PAIR(ARRAY, (mib, typed), (p, typed));                                                                    \
    Q54_PROBE_PAIR(ARRAY, (mib, typed), (p, typed, mib));                                                               \
    Q54_PROBE_PAIR(ARRAY, (mib, typed, aligned), (p, typed, aligned));                                                   \
    Q54_PROBE_PAIR(ARRAY, (mib, typed, aligned), (p, typed, mib, aligned));                                              \
    Q54_PROBE_PAIR(ARRAY, (mib, typed, std::nothrow), (p, typed, std::nothrow));                                          \
    Q54_PROBE_PAIR(ARRAY, (mib, typed, aligned, std::nothrow), (p, typed, aligned, std::nothrow))
    Q54_PROBE_FORMS();
    Q54_PROBE_FORMS([]);
#undef Q54_PROBE_FORMS
#undef Q54_PROBE_PAIR
    const auto overloads = end_step();
    check(overloads.births == 24 && overloads.limb_births == 24, "operator overload coverage differs");
    seal(Arm::probe);
    require_retired(Arm::probe);
}

void disable() {
    check(owner && enabled.load() && active == no_arm);
    for (const auto& ledger : ledgers)
        check(!ledger.open);
    enabled.store(false, std::memory_order_release);
    owner = false;
}

void begin(Arm arm) {
    const auto i = arm_index(arm);
    check(owner && active == no_arm && !ledgers[i].open);
    if (arm == Arm::rms)
        check(rms_count == 0, "RMS limb journal already used");
    ledgers[i] = {true, 0, 0, arm == Arm::rms ? rms_fixed_bytes : fixed_bytes, 0};
    active = i;
}

void start_step(Phase initial) {
    check(owner && active != no_arm && !step_open && initial < Phase::count);
    check(pthread_is_threaded_np() == 0, "process is threaded at step entry");
    tick();
    step = {};
    step_open = true;
    current_phase = initial;
    observe_peak();
}

void phase(Phase next) {
    check(owner && step_open && current_phase < next && next < Phase::count);
    tick();
    current_phase = next;
    observe_peak();
}

Step end_step() {
    check(owner && step_open);
    check(pthread_is_threaded_np() == 0, "process is threaded at step exit");
    tick();
    step_open = false;
    return step;
}

std::size_t seal(Arm arm) {
    check(owner && active == arm_index(arm) && !step_open);
    const auto peak = ledgers[active].peak;
    active = no_arm;  // Outstanding ownership remains tracked through free.
    return peak;
}

void require_retired(Arm arm) {
    auto& ledger = ledgers[arm_index(arm)];
    check(owner && active != arm_index(arm) && ledger.open);
    check(ledger.bytes == 0 && ledger.limbs == 0 && ledger.limb_bytes == 0,
          "unexplained allocations survived owner retirement");
    ledger = {};
}

std::uint64_t event() {
    check(owner);
    return sequence;
}

std::uint64_t allocation_id(const void* base, std::size_t requested, bool measured) {
    check(owner && base);
    const auto& entry = registry[find(base)];
    check(entry.base && entry.requested == requested &&
              (measured ? active != no_arm && entry.arm == active : entry.arm != active),
          "missing allocation base, request size or trial generation");
    return entry.birth;
}

std::size_t live_limbs() {
    check(owner && active != no_arm);
    return ledgers[active].limbs;
}

std::size_t live_limb_bytes() {
    check(owner && active != no_arm);
    return ledgers[active].limb_bytes;
}

LimbJournal rms_lifetimes() {
    check(owner && ledgers[arm_index(Arm::rms)].open);
    return {rms_journal, rms_journal + rms_count};
}

std::uint64_t rms_mark() {
    check(owner && active == arm_index(Arm::rms) && !step_open);
    return tick();
}

bool covers_live_limbs(const std::uint64_t* sorted_ids, std::size_t count) {
    if (count != live_limbs())
        return false;
    for (const auto& entry : registry) {
        if (entry.base && entry.arm == active && entry.requested == mib &&
            !std::binary_search(sorted_ids, sorted_ids + count, entry.birth)) {
            return false;
        }
    }
    return true;
}

}  // namespace q54_allocations
