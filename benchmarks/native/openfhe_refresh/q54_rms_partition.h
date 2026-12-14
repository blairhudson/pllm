#pragma once

#include "q54_parser_allocations.h"

#include <algorithm>
#include <limits>
#include <optional>

namespace q54_rms_partition {

using q54_allocations::LimbJournal;
using q54_allocations::LimbLifetime;
using q54_allocations::Step;
using q54_allocations::mib;
using Event = std::uint64_t;
using Endpoint = std::array<std::array<Event, 74>, 2>;

inline constexpr std::size_t arithmetic_cap = q54_allocations::scratch_cap;
inline constexpr std::size_t shared_cap = 296 * mib;
static_assert(arithmetic_cap == 416 * mib);

struct Window {
    // Observer marks (not allocation events). Use a mark after import and
    // before the first isolated call; finish may be end_step()'s event.
    Event import_finished;
    Event start;
    Event finish;
};

struct Bounds {
    std::size_t observed_aggregate_scratch_bytes;
    std::size_t arithmetic_limb_peak_bytes;
    std::size_t hybrid_limb_peak_bytes;
    // Separate worst cases: assign all non-limb bytes to either side.
    // These two bounds are not simultaneous and must not be added.
    std::size_t arithmetic_upper_bytes;
    std::size_t hybrid_upper_bytes;

    bool fits() const noexcept {
        return arithmetic_upper_bytes <= arithmetic_cap && hybrid_upper_bytes <= shared_cap;
    }
};

namespace detail {

struct Rows {
    const LimbLifetime* begin;
    const LimbLifetime* end;

    bool contains(const LimbLifetime* row) const noexcept {
        return begin <= row && row < end;
    }
};

inline const LimbLifetime* find(const LimbJournal& journal, Event birth) noexcept {
    const auto* row = std::lower_bound(journal.begin, journal.end, birth,
                                      [](const LimbLifetime& limb, Event id) { return limb.birth < id; });
    return row != journal.end && row->birth == birth ? row : nullptr;
}

inline bool live(const LimbLifetime& limb, Event event) noexcept {
    return limb.birth <= event && (!limb.death || event < limb.death);
}

// All row pointers must come from one valid observer journal. Neither the journal
// nor its events encode allocation provenance; the caller must isolate the stock
// call and prove the resident cover with actual operands and the admitted key.
inline std::optional<Rows> inspect(const LimbJournal& journal, const Window& window, const Step& step,
                                   std::size_t births, std::size_t entry_limbs,
                                   std::size_t entry_limbs_retired) noexcept {
    if (!journal.begin || !journal.end || journal.end < journal.begin || !window.import_finished ||
        window.import_finished > window.start || window.start >= window.finish ||
        step.limb_births != births || step.births < births)
        return std::nullopt;
    Event previous = 0;
    for (auto* row = journal.begin; row != journal.end; ++row) {
        if (row->birth <= previous || (row->death && row->death <= row->birth) ||
            row->birth == window.start || row->birth == window.finish || row->birth == window.import_finished ||
            row->death == window.start || row->death == window.finish || row->death == window.import_finished)
            return std::nullopt;
        previous = row->birth;
    }
    const auto by_birth = [](const LimbLifetime& limb, Event id) { return limb.birth < id; };
    const Rows scratch{std::lower_bound(journal.begin, journal.end, window.start, by_birth),
                       std::lower_bound(journal.begin, journal.end, window.finish, by_birth)};
    if (static_cast<std::size_t>(scratch.end - scratch.begin) != births)
        return std::nullopt;
    std::size_t resident = 0, retired = 0;
    for (auto* row = journal.begin; row != scratch.end; ++row) {
        if (live(*row, window.start)) {
            if (resident == entry_limbs)
                return std::nullopt;
            ++resident;
            retired += !live(*row, window.finish);
        }
        if (window.start < row->death && row->death < window.finish) {
            if (find(journal, row->death))
                return std::nullopt;
            for (auto* prior = journal.begin; prior != row; ++prior) {
                if (prior->death == row->death)
                    return std::nullopt;
            }
        }
    }
    if (resident != entry_limbs || retired != entry_limbs_retired)
        return std::nullopt;
    return scratch;
}

// Every caller checks the exact number of births before taking contiguous rows.
struct Cursor {
    const LimbLifetime* next;
    const Event finish;
    bool valid = true;

    Rows take(std::size_t count, Event after) noexcept {
        const Rows rows{next, next + count};
        valid &= after < rows.begin->birth;
        next = rows.end;
        return rows;
    }

    Event retire(const Rows& rows, Event after) noexcept {
        Event latest = after;
        for (auto* row = rows.begin; row != rows.end; ++row) {
            valid &= after < row->death && row->death < finish;
            latest = std::max(latest, row->death);
        }
        return latest;
    }

    void survives(const Rows& rows) noexcept {
        for (auto* row = rows.begin; row != rows.end; ++row)
            valid &= live(*row, finish);
    }
};

inline bool convolution_endpoint(const Rows& scratch, const Endpoint& endpoint, std::size_t q) noexcept {
    for (std::size_t component = 0; component < endpoint.size(); ++component) {
        for (std::size_t tower = 0; tower < endpoint[component].size(); ++tower) {
            const Event id = tower < q ? scratch.begin[component * q + tower].birth : 0;
            if (endpoint[component][tower] != id)
                return false;
        }
    }
    return true;
}

struct Peaks {
    std::size_t arithmetic = 0;
    std::size_t hybrid = 0;
    std::size_t total = 0;

    // Limited by the verified row counts and pinned entry inventory.
    void observe(std::size_t a, std::size_t h) noexcept {
        arithmetic = std::max(arithmetic, a);
        hybrid = std::max(hybrid, h);
        total = std::max(total, a + h);
    }
};

inline bool add(std::size_t a, std::size_t b, std::size_t& result) noexcept {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        return false;
    result = a + b;
    return true;
}

inline std::optional<Bounds> make_bounds(const Step& step, const Peaks& peaks,
                                         std::size_t residents, std::size_t minimum_scratch,
                                         std::size_t persistent = 0) noexcept {
    // Limb counts are bounded by the pinned inventory and exact birth counts.
    const auto resident_bytes = residents * mib;
    const auto a_bytes = peaks.arithmetic * mib;
    const auto h_bytes = peaks.hybrid * mib;
    const auto metadata = step.rms_nonlimb_peak_bytes;
    const auto fixed = q54_allocations::rms_fixed_bytes;
    const auto coefficient_peak = resident_bytes + peaks.total * mib + fixed;
    const auto minimum_charge = resident_bytes + minimum_scratch * mib + fixed;
    if (step.peak < coefficient_peak || step.peak < minimum_charge || step.peak - coefficient_peak > metadata ||
        step.peak - minimum_charge < metadata)
        return std::nullopt;
    Bounds bounds{step.peak - resident_bytes, a_bytes, h_bytes, 0, 0};
    if (!add(bounds.observed_aggregate_scratch_bytes, persistent, bounds.observed_aggregate_scratch_bytes) ||
        !add(a_bytes + fixed + persistent, metadata, bounds.arithmetic_upper_bytes) ||
        !add(h_bytes, metadata, bounds.hybrid_upper_bytes))
        return std::nullopt;
    return bounds;
}

}  // namespace detail

// Requires the pinned serial, unreduced-noise OpenFHE path with no alignment.
// Capture actual output IDs and exact live covers before/after the stock call;
// all imports must have finished before start and stay excluded through finish.
// A malformed or ambiguous trace returns nullopt. A valid trace with bounds
// exceeding the immutable reservations returns bounds with fits() == false.
// Integration controls can reuse the real journal: duplicate/swap endpoint IDs,
// move import_finished into the window, or perturb Step::limb_births. For a
// cap control, raise both the observed peak and the metadata maximum by the
// same amount, representing an extra constant metadata charge.
inline std::optional<Bounds> replay_evalmult(const LimbJournal& journal, const Window& window,
                                             const Step& step, const Endpoint& output, std::size_t q) noexcept {
    constexpr std::size_t p = 20;
    constexpr std::size_t key_limbs = 4 * (54 + p);
    if (q != 54 && q != 49)
        return std::nullopt;
    const auto resident = key_limbs + (q == 54 ? 108 : 1172);
    const auto extended_size = q + p;
    const auto births = 3 * q + 4 * extended_size + 2 * extended_size + 2 * (p + q + 2 * q);
    const auto scratch = detail::inspect(journal, window, step, births, resident, 0);
    if (!scratch || !detail::convolution_endpoint(*scratch, output, q))
        return std::nullopt;

    detail::Cursor cursor{scratch->begin, window.finish};
    cursor.survives(cursor.take(2 * q, window.start));
    const auto third = cursor.take(q, window.start);
    const auto* digit_begin = cursor.next;
    Event ready = window.start;
    std::array<detail::Rows, 2> digits{};
    for (std::size_t digit = 0; digit < digits.size(); ++digit) {
        // The accessor returns const&, so moving complement towers copies them.
        const std::size_t part = digit == 0 ? 27 : q - 27;
        const auto partition = cursor.take(part, ready);
        const auto complement = cursor.take(extended_size - part, ready);
        digits[digit] = cursor.take(extended_size, ready);
        ready = cursor.retire(complement, (cursor.next - 1)->birth);
        ready = cursor.retire(partition, ready);
    }
    const detail::Rows digit_work{digit_begin, cursor.next};
    const auto extended0 = cursor.take(extended_size, ready);
    const auto extended1 = cursor.take(extended_size, ready);
    std::array<detail::Rows, 2> basis_work{};
    std::array<const LimbLifetime*, 2> fills{};
    for (std::size_t down = 0; down < basis_work.size(); ++down) {
        const auto part_p = cursor.take(p, ready);
        const auto basis = cursor.take(q, ready);
        basis_work[down] = {part_p.begin, basis.end};
        ready = cursor.retire(part_p, (cursor.next - 1)->birth);
        fills[down] = cursor.next;
        for (std::size_t tower = 0; tower < q; ++tower) {
            const auto minus = cursor.take(1, ready);
            const auto times = cursor.take(1, ready);
            ready = cursor.retire(minus, times.begin->birth);
        }
        ready = cursor.retire(basis, ready);
        ready = cursor.retire(down == 0 ? extended0 : extended1, ready);
    }
    // KeySwitchCore's digit argument survives both downs; cv.resize(2)
    // retires the third component before the local down outputs unwind.
    const auto digit0_end = cursor.retire(digits[0], ready);
    const auto digit1_end = cursor.retire(digits[1], ready);
    const auto third_end = cursor.retire(third, std::max(digit0_end, digit1_end));
    for (const auto* fill : fills) {
        for (std::size_t tower = 0; tower < q; ++tower)
            cursor.retire({fill + 2 * tower + 1, fill + 2 * tower + 2}, third_end);
    }
    if (!cursor.valid || cursor.next != scratch->end)
        return std::nullopt;

    // All new rows are disjointly classified by birth range. Residents
    // never die in this window. At deaths both scratch counts can only fall.
    detail::Peaks peaks;
    for (auto* event = scratch->begin; event != scratch->end; ++event) {
        std::size_t a = 0, h = 0;
        for (auto* row = scratch->begin; row <= event; ++row) {
            if (detail::live(*row, event->birth)) {
                const bool hybrid = digit_work.contains(row) || basis_work[0].contains(row) ||
                                    basis_work[1].contains(row);
                a += !hybrid;
                h += hybrid;
            }
        }
        peaks.observe(a, h);
    }
    return detail::make_bounds(step, peaks, resident, 0);
}

// The caller proves the before/after covers and disjoint resident inventory.
inline std::optional<Bounds> replay_serial_drop(const LimbJournal& journal, const Window& window,
                                                const Step& step, const Endpoint& before, const Endpoint& after,
                                                std::size_t q, std::size_t resident,
                                                std::size_t persistent = 0) noexcept {
    if (q < 2 || q > 54 || resident > 1268 + shared_cap / mib ||
        persistent > q54_allocations::persistent_rms_audit_bytes)
        return std::nullopt;
    const auto scratch = detail::inspect(journal, window, step, 2 * (q - 1), resident + 2 * q, 2);
    if (!scratch)
        return std::nullopt;

    Event previous_id = 0;
    Event ready = window.start;
    detail::Cursor cursor{scratch->begin, window.finish};
    for (std::size_t component = 0; component < before.size(); ++component) {
        for (std::size_t tower = 0; tower < q; ++tower) {
            const auto id = before[component][tower];
            const auto* original = detail::find(journal, id);
            if (id <= previous_id || !original || !detail::live(*original, window.start))
                return std::nullopt;
            previous_id = id;
            if (tower < q - 1) {
                if (after[component][tower] != id || !detail::live(*original, window.finish))
                    return std::nullopt;
                continue;
            }
            for (std::size_t i = q - 1; i < before[component].size(); ++i) {
                if (after[component][i] || (i >= q && before[component][i]))
                    return std::nullopt;
            }
            // Each expression temporary must die before the next is born;
            // the moved lastPoly dies after all 48, before the next component.
            for (std::size_t i = 0; i < q - 1; ++i) {
                const auto temp = cursor.take(1, ready);
                ready = cursor.retire(temp, temp.begin->birth);
            }
            ready = cursor.retire({original, original + 1}, ready);
        }
    }
    if (!cursor.valid || cursor.next != scratch->end)
        return std::nullopt;
    detail::Peaks peaks;
    peaks.observe(2 * q + 1, 0);  // First temporary, both original tails still live.
    return detail::make_bounds(step, peaks, resident, 2 * (q - 1), persistent);
}

inline std::optional<Bounds> replay_drop(const LimbJournal& journal, const Window& window,
                                         const Step& step, const Endpoint& before, const Endpoint& after) noexcept {
    return replay_serial_drop(journal, window, step, before, after, 49, 1172 + 4 * (54 + 20));
}

// EvalRotate -> EvalAutomorphismCore with fresh digits. The original
// operand is never overwritten; an unpublished input is charged throughout
// the switch, including when both components of its successor are live.
inline std::optional<Bounds> replay_evalrotate(const LimbJournal& journal, const Window& window,
                                               const Step& step, const Endpoint& output,
                                               std::size_t q, std::size_t live_limbs,
                                               bool scratch_input) noexcept {
    constexpr std::size_t p = 20;
    constexpr std::size_t key_limbs = 4 * (54 + p);
    if ((q != 54 && q != 46 && q != 45 && q != 44 && q != 25) ||
        window.import_finished >= window.start || live_limbs > 1268 ||
        (scratch_input ? q != 44 && q != 25 : live_limbs < 2 * q))
        return std::nullopt;
    const auto resident = key_limbs + live_limbs;
    const auto entering = scratch_input ? 2 * q : 0;
    const auto extended = q + p;
    const auto digit_count = (q + 26) / 27;
    const auto births = 2 * digit_count * extended + 4 * extended + 2 * (p + 3 * q);
    const auto scratch = detail::inspect(journal, window, step, births, resident + entering, 0);
    if (!scratch)
        return std::nullopt;

    detail::Cursor cursor{scratch->begin, window.finish};
    Event ready = window.start;
    std::array<detail::Rows, 2> digits{};
    for (std::size_t digit = 0; digit < digit_count; ++digit) {
        const auto part = std::min<std::size_t>(27, q - 27 * digit);
        const auto partition = cursor.take(part, ready);
        const auto complement = cursor.take(extended - part, ready);
        digits[digit] = cursor.take(extended, ready);
        ready = cursor.retire(complement, (cursor.next - 1)->birth);
        ready = cursor.retire(partition, ready);
    }
    const detail::Rows digit_work{scratch->begin, cursor.next};
    const std::array<detail::Rows, 2> extended_pair{
        cursor.take(extended, ready), cursor.take(extended, ready)};
    std::array<detail::Rows, 2> basis_work{};
    for (std::size_t component = 0; component < output.size(); ++component) {
        const auto transform = cursor.take(extended, ready);
        const auto part_p = cursor.take(p, ready);
        const auto basis = cursor.take(q, ready);
        basis_work[component] = {part_p.begin, basis.end};
        ready = cursor.retire(part_p, (cursor.next - 1)->birth);
        for (std::size_t tower = 0; tower < q; ++tower) {
            const auto minus = cursor.take(1, ready);
            const auto times = cursor.take(1, ready);
            ready = cursor.retire(minus, times.begin->birth);
            if (output[component][tower] != times.begin->birth)
                return std::nullopt;
            cursor.survives(times);
        }
        for (std::size_t tower = q; tower < output[component].size(); ++tower) {
            if (output[component][tower])
                return std::nullopt;
        }
        ready = cursor.retire(basis, ready);
        ready = cursor.retire(extended_pair[component], ready);
        ready = cursor.retire(transform, ready);
    }
    for (std::size_t digit = 0; digit < digit_count; ++digit)
        cursor.retire(digits[digit], ready);
    if (!cursor.valid || cursor.next != scratch->end)
        return std::nullopt;

    detail::Peaks peaks;
    for (auto* event = scratch->begin; event != scratch->end; ++event) {
        std::size_t a = entering, h = 0;
        for (auto* row = scratch->begin; row <= event; ++row) {
            if (detail::live(*row, event->birth)) {
                const bool hybrid = digit_work.contains(row) || basis_work[0].contains(row) ||
                                    basis_work[1].contains(row);
                a += !hybrid;
                h += hybrid;
            }
        }
        peaks.observe(a, h);
    }
    return detail::make_bounds(step, peaks, resident, entering,
                               q == 54 ? 0 : q54_allocations::persistent_rms_audit_bytes);
}

}  // namespace q54_rms_partition
