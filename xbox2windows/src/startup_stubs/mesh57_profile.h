#pragma once
#include "mesh_pixel_heap.h"
#include <d3d12.h>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

namespace x2w_startup
{
// Normalized extended descriptors keep, in the cleared allocation word at +0x160, a layout
// version in bits 32..39 (2 with a pixel stage, 3 without) and which optional slots held a relocated value: bits 0..3 for
// +0x198/+0x1b8/+0x1d8/+0x2f8, bits 4..7 for +0x188/+0x1a8/+0x1c8/+0x2e8. Without it a pointer
// equal to its base and an absent one both normalize to zero. The earlier normalization left the
// word zero; tools/startup/mesh57_profile.py refuses archives written with it.
constexpr std::uint64_t mesh57_extended_normalization = std::uint64_t{2} << 32;
constexpr std::uint64_t mesh57_extended_mesh_only_normalization = std::uint64_t{3} << 32;
inline std::vector<unsigned char> normalize_mesh57_descriptor(std::vector<unsigned char> desc)
{
    if (desc.size() < 15 * sizeof(std::uint64_t))
        return {};
    for (const auto index : {0, 1, 3, 5, 13})
        std::memset(desc.data() + index * sizeof(std::uint64_t), 0, sizeof(std::uint64_t));

    // Extended fixed descriptors carry two shader-record blocks. Keep the distances
    // between their internal pointers, while removing the process relocation. The
    // allocation addresses at +0x160/+0x2c0 vary independently (equal or not) and are
    // dropped; +0x160 then holds the presence word above. The 32-bit values at +0x188/+0x1a8/+0x1c8/+0x2e8 (0x10 before a record
    // pointer) move together around a second base; keep only their spacing. Measured on
    // 199 captured pipelines from two runs: every moving field is one of these.
    if (desc.size() != 0x300)
        return desc;
    const auto word = [&](std::size_t offset) {
        std::uint32_t value;
        std::memcpy(&value, desc.data() + offset, sizeof(value));
        return value;
    };
    const auto address = [&](std::size_t offset) {
        std::uint64_t value;
        std::memcpy(&value, desc.data() + offset, sizeof(value));
        return value;
    };
    const auto is_pointer = [](std::uint64_t value) {
        return value >= 0x10000 && value < 0x800000000000ull;
    };
    // With a pixel stage (+0x30 nonzero) the records sit at fixed distances from the section pointer
    // at +0x38. Without one, +0x38 is zero and the same distances hold from +0x78: measured on 85
    // mesh-only pipelines captured in more than one run (1450 archives).
    const bool pixel = address(0x30) != 0;
    const auto section = address(pixel ? 0x38 : 0x78);
    if (address(0x48) || address(0x50) || (!pixel && address(0x38)) || !address(0x70) ||
        word(0x11c) != 0x04010000 || word(0x27c) != 0x04010000 || !is_pointer(section))
        return desc;
    const auto near_section = [&](std::uint64_t value) {
        return is_pointer(value) && (value >= section ? value - section : section - value) <= INT32_MAX;
    };

    // +0x38 is the section itself or zero, and is cleared below.
    constexpr std::size_t section_pointers[]{
        0x78, 0x120, 0x128, 0x168, 0x178, 0x280, 0x288, 0x2c8, 0x2d8
    };
    // Present in most captured records; a slot that holds no pointer keeps its value.
    constexpr std::size_t optional_pointers[]{0x198, 0x1b8, 0x1d8, 0x2f8};
    constexpr std::size_t second_base[]{0x188, 0x1a8, 0x1c8, 0x2e8};
    for (const auto offset : section_pointers)
        if (!near_section(address(offset)))
            return desc;
    const auto relocate = [&](std::size_t offset, std::uint64_t base) {
        const auto relative = address(offset) - base;
        std::memcpy(desc.data() + offset, &relative, sizeof(relative));
    };
    std::uint64_t present = pixel ? mesh57_extended_normalization : mesh57_extended_mesh_only_normalization;
    for (std::size_t i = 0; i < std::size(optional_pointers); ++i)
        if (near_section(address(optional_pointers[i]))) {
            relocate(optional_pointers[i], section);
            present |= std::uint64_t{1} << i;
        }
    std::uint64_t gpu_base = 0;
    for (std::size_t i = 0; i < std::size(second_base); ++i) {
        const auto value = address(second_base[i]);
        if (value < 0x10000 || value >> 32)
            continue;
        if (!gpu_base)
            gpu_base = value;
        relocate(second_base[i], gpu_base);
        present |= std::uint64_t{0x10} << i;
    }
    for (const auto offset : section_pointers)
        relocate(offset, section);
    for (const auto offset : {0x110, 0x270}) {
        const auto relative = word(offset) - static_cast<std::uint32_t>(section);
        std::memcpy(desc.data() + offset, &relative, sizeof(relative));
    }
    std::memcpy(desc.data() + 0x160, &present, sizeof(present));
    std::memset(desc.data() + 0x2c0, 0, sizeof(std::uint64_t));
    std::memset(desc.data() + 0x38, 0, sizeof(std::uint64_t));
    return desc;
}
// A reviewed fixed-state/entry record. The header is followed by the exact normalized fixed
// descriptor, the two register blocks, creation root blob, guest MS and guest PS, in this order.
// Descriptor normalization removes the relocations recognized in each fixed layout.
struct Mesh57Profile {
    char magic[8];
    UINT lengths[6];
    UINT threads, vertices, primitives, topology, group_stride, wave_size;
    D3D12_BLEND_DESC blend;
    D3D12_RASTERIZER_DESC rasterizer;
    D3D12_DEPTH_STENCIL_DESC depth;
    D3D12_RT_FORMAT_ARRAY targets;
    DXGI_FORMAT depth_format;
    DXGI_SAMPLE_DESC samples;
    UINT sample_mask;
};
static_assert(sizeof(Mesh57Profile) == 532, "update the offline mesh57 profile reader when the ABI changes");
// Version 2 stores this immediately after Mesh57Profile, before the six byte spans.
struct Mesh57PixelEntry {
    UINT enable, address, wave_size;
};
// Version 3 adds one reviewed MS entry mapping after the version 2 pixel entry.
struct Mesh57ConstantEntry {
    UINT sgpr, root_parameter, count;
};
// Version 4 adds a count followed by this many MS table/root-address SGPR mappings.
// Version 5 then stores the physical resource-heap SGPR; selector and view class come from the MS.
struct Mesh57ViewEntry {
    UINT sgpr, root_parameter, root_address;
};
struct Mesh57BufferRead {
    UINT root_parameter, offset, minimum_bytes;
    bool root_address;
};
} // namespace x2w_startup
