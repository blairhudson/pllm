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

enum class Arm { split, stock, probe };
enum class Phase { digits, extended, reset, add, transform0, down0, transform1, down1, output, stock, count };

struct Step {
    std::size_t peak = 0;
    std::size_t births = 0;
    std::size_t limb_births = 0;
    std::array<std::size_t, static_cast<std::size_t>(Phase::count)> phase_peaks{};
    std::array<std::size_t, static_cast<std::size_t>(Phase::count)> phase_limb_births{};
};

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
bool covers_live_limbs(const std::uint64_t* sorted_ids, std::size_t count);

}  // namespace q54_allocations
