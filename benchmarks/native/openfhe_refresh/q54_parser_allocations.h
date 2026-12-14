#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace q54_allocations {

inline constexpr std::size_t mib = 1u << 20;
inline constexpr std::size_t observer_bytes = 2 * mib + 16 * 1024;
inline constexpr std::size_t arena_bytes = mib;
inline constexpr std::size_t evaluator_bytes = 139 * (4 + 16);
inline constexpr std::size_t fixed_bytes = observer_bytes + arena_bytes + evaluator_bytes;
inline constexpr std::size_t scratch_cap = 416 * mib;
inline constexpr std::size_t persistent_rms_audit_bytes = observer_bytes;

constexpr bool joint_attention_scratch_fits(std::size_t attention_bytes) {
    return attention_bytes <= scratch_cap - persistent_rms_audit_bytes;
}

static_assert(persistent_rms_audit_bytes == 2113536);
static_assert(joint_attention_scratch_fits(scratch_cap - persistent_rms_audit_bytes));
static_assert(!joint_attention_scratch_fits(scratch_cap - persistent_rms_audit_bytes + 1));

enum class Arm { split, stock, probe, rms };
enum class Phase { digits, extended, reset, add, transform0, down0, transform1, down1, output, stock, count };

struct Step {
    std::size_t peak = 0;
    std::size_t births = 0;
    std::size_t limb_births = 0;
    std::array<std::size_t, static_cast<std::size_t>(Phase::count)> phase_peaks{};
    std::array<std::size_t, static_cast<std::size_t>(Phase::count)> phase_limb_births{};
    // RMS only: maximum live non-limb allocation bytes, including resident
    // metadata, before fixed charges. Zero for other arms.
    std::size_t rms_nonlimb_peak_bytes = 0;
};

struct LimbLifetime {
    std::uint64_t birth = 0;
    std::uint64_t death = 0;  // Zero while live.
};

struct LimbJournal {
    const LimbLifetime* begin;
    const LimbLifetime* end;
};

inline constexpr std::size_t rms_fixed_bytes = observer_bytes + arena_bytes + 73 * (4 + 16);

void enable();
void disable();
void begin(Arm arm);
void start_step(Phase phase);
void phase(Phase phase);
Step end_step();
std::size_t seal(Arm arm);
void require_retired(Arm arm);

// An allocation identity is an event number, not an address. Coefficient
// witness pointers must be exact bases of tracked 1 MiB allocations.
std::uint64_t event();
std::uint64_t allocation_id(const void* base, std::size_t requested, bool measured);
inline std::uint64_t limb_id(const void* base, bool measured) {
    return allocation_id(base, mib, measured);
}
std::size_t live_limbs();
std::size_t live_limb_bytes();
bool covers_live_limbs(const std::uint64_t* sorted_ids, std::size_t count);
// RMS-only journal of exact 1 MiB requests, including freed generations.
LimbJournal rms_lifetimes();
std::uint64_t rms_mark();

}  // namespace q54_allocations
