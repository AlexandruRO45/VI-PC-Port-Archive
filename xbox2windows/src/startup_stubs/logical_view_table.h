#pragma once
#include <cstdint>
#include <cstring>

namespace x2w_startup {
// The translated draw reads a bounded part of a title-owned table and creates its
// own physical views. The logical GPU handle is never submitted to the driver.
struct ViewTable {
    std::uint64_t address = 0;
    std::uint64_t bytes = 0;

    std::uint64_t record(std::uint64_t offset, std::uint64_t size) const
    {
        return address && offset <= bytes && size <= bytes - offset ? address + offset : 0;
    }
};

struct SampledTableNeighbor {
    std::uint32_t words[3]{};
    bool present = false;
};

template <typename Readable>
inline SampledTableNeighbor sampled_table_neighbor(const ViewTable& table, std::uint64_t offset,
                                                    unsigned increment, bool next, Readable readable)
{
    SampledTableNeighbor result;
    if (!increment || (!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;
    const auto neighbor_offset = next ? offset + increment : offset - increment;
    const auto address = table.record(neighbor_offset, sizeof(result.words));
    if (address && readable(reinterpret_cast<const void*>(address), sizeof(result.words))) {
        std::memcpy(result.words, reinterpret_cast<const void*>(address), sizeof(result.words));
        result.present = true;
    }
    return result;
}

inline ViewTable resolve_view_table(std::uint64_t gpu, std::uint64_t cpu, unsigned count,
                                    unsigned stride, std::uint64_t handle)
{
    const std::uint64_t bytes = std::uint64_t{count} * stride;
    if (!gpu || !cpu || !stride || cpu > UINT64_MAX - bytes || handle < gpu) return {};
    const auto offset = handle - gpu;
    if (offset >= bytes || offset % stride) return {};
    return {cpu + offset, bytes - offset};
}
}  // namespace x2w_startup
