#pragma once

#include <array>
#include <cstdint>

namespace pllm::openfhe::q54_projection {

inline constexpr uint32_t slots = 4096, rows_per_lane = 4, features = 64, stride = 32, half = slots / 2;
inline constexpr uint32_t width = slots / rows_per_lane, babies = 8, tiles = 2;
inline constexpr uint32_t gamma_towers = 46, dense_towers = 45, projected_towers = 44, value_mask_towers = 25;
inline constexpr std::array<int32_t, 2> dense_rotations{4, 32};
inline constexpr std::array<int32_t, 4> repack_rotations{-32, 1, 4, 2048};

enum class Lane { Query0, Query1, Key, Value };

struct Route {
    uint32_t tile;
    uint32_t lane_offset;
    uint32_t towers;
    double gain;
    bool query;
};

inline constexpr std::array<Route, 4> routes{{
    {0, 0, projected_towers, 1.0 / 16, true},
    {0, rows_per_lane, projected_towers, 1.0 / 16, true},
    {1, 0, projected_towers, 1.0 / 8, false},
    {1, rows_per_lane, value_mask_towers, 1.0, false},
}};

struct Move {
    uint32_t offset;
    uint32_t source;
    bool active;
};

constexpr Move move(Route route, uint32_t destination, uint32_t rows, uint32_t prefix) {
    const auto row = destination % rows_per_lane;
    const auto token = (destination / rows_per_lane + row) % (stride / rows_per_lane);
    const auto append = prefix - rows;
    const bool active = route.query ? row < rows && token <= append + row : token >= append && token < prefix;
    if (!active) {
        return {};
    }
    const auto source_row = route.query ? row : token - append;
    return {stride + source_row - destination, route.lane_offset + source_row, true};
}

}  // namespace pllm::openfhe::q54_projection
