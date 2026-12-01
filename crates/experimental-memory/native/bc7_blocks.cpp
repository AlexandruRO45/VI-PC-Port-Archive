#include "bc7_blocks.h"

#include <algorithm>
#include <array>

namespace {
constexpr size_t entry_size = 116;
constexpr unsigned endpoint_bits[8][4] = {
    {4,4,4,0}, {6,6,6,0}, {5,5,5,0}, {7,7,7,0},
    {5,5,5,6}, {7,7,7,8}, {7,7,7,7}, {5,5,5,5}
};
constexpr unsigned index_bits[8][2] = {
    {3,0}, {3,0}, {2,0}, {2,0}, {3,2}, {2,2}, {4,0}, {2,0}
};
// Public BC7 anchor tables, as used by Foxhound's reference decoder.
constexpr unsigned anchors2[] = {
    15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,2,8,2,2,8,8,15,2,8,
    2,2,8,8,2,2,15,15,6,8,2,8,15,15,2,8,2,2,2,15,15,6,6,2,6,8,15,15,2,
    2,15,15,15,15,15,2,2,15
};
constexpr unsigned anchors3a[] = {
    3,3,15,15,8,3,15,15,8,8,6,6,6,5,3,3,3,3,8,15,3,3,6,10,5,8,8,6,8,5,
    15,15,8,15,3,5,6,10,8,15,15,3,15,5,15,15,15,15,3,15,5,5,5,8,5,10,5,
    10,8,13,15,12,3,3
};
constexpr unsigned anchors3b[] = {
    15,8,8,3,15,15,3,8,15,15,15,15,15,15,15,8,15,8,15,3,15,8,15,8,3,15,6,
    10,15,15,10,8,15,3,15,10,10,8,9,10,6,15,8,15,3,6,6,8,15,3,15,15,15,
    15,15,15,15,15,15,15,3,15,15,8
};

static_assert(std::size(anchors2) == 64 && std::size(anchors3a) == 64 && std::size(anchors3b) == 64);

struct Block {
    unsigned subsets = 0;
    std::array<std::array<uint16_t, 8>, 3> endpoints{};
    std::array<std::array<uint16_t, 16>, 2> indices{};
    std::array<unsigned, 2> widths{};
};

uint16_t read16(const uint8_t *bytes) noexcept
{
    return static_cast<uint16_t>(bytes[0] | (static_cast<unsigned>(bytes[1]) << 8));
}

Block dictionary_block(const uint8_t *entry) noexcept
{
    Block block;
    block.subsets = (read16(entry) >> 6) & 3u;
    entry += 2;
    for (auto& row : block.endpoints) {
        for (auto& value : row) {
            value = read16(entry);
            entry += 2;
        }
    }
    block.widths = {entry[0], entry[1]};
    entry += 4;
    for (unsigned index = 0; index < 31; ++index) {
        block.indices[index / 16][index % 16] = read16(entry);
        entry += 2;
    }
    return block;
}

unsigned zigzag(unsigned value) noexcept
{
    return (value >> 1) ^ (0u - (value & 1u));
}

unsigned spread(unsigned value) noexcept
{
    value &= 15u;
    value = (value | (value << 2)) & 51u;
    return (value | (value << 1)) & 85u;
}

unsigned compact(unsigned value) noexcept
{
    value &= 85u;
    value = (value | (value >> 1)) & 51u;
    return (value | (value >> 2)) & 15u;
}

unsigned left_aligned(unsigned value, unsigned bits) noexcept
{
    return bits > 0 && bits <= 16 ? value << (16 - bits) : 0;
}

struct BitWriter {
    std::array<uint64_t, 2> words{};
    unsigned position = 0;

    void put(unsigned value, unsigned width) noexcept
    {
        if (width == 0 || position >= 128) {
            return;
        }
        const auto bits = static_cast<uint64_t>(value & ((1u << width) - 1));
        const auto word = position / 64;
        const auto offset = position % 64;
        words[word] |= bits << offset;
        if (word == 0 && width > 64 - offset) {
            words[1] |= bits >> (64 - offset);
        }
        position += width;
    }

    void store(uint8_t *output) const noexcept
    {
        for (unsigned i = 0; i < 16; ++i) {
            output[i] = static_cast<uint8_t>(words[i / 8] >> ((i % 8) * 8));
        }
    }
};

void pack(const Block& block, unsigned control, const std::array<unsigned, 4>& precision,
          unsigned rotation, bool pbits, uint8_t *output) noexcept
{
    const unsigned mode = control & 7u;
    const unsigned part = (control >> 8) & 63u;
    BitWriter writer;
    writer.put(1u << mode, mode + 1);
    if (mode == 4 || mode == 5) {
        writer.put(rotation, 2);
        if (mode == 4) {
            writer.put(control >> 5, 1);
        }
    } else if (mode != 6) {
        writer.put(part, mode == 0 ? 4 : 6);
    }

    std::array<unsigned, 4> channels{0, 1, 2, 3};
    if (rotation) {
        std::swap(channels[3], channels[rotation - 1]);
    }
    for (auto channel : channels) {
        const auto bits = precision[channel];
        if (bits) {
            const unsigned drop = channel == 0 && pbits;
            for (unsigned row = 0; row < block.subsets; ++row) {
                for (unsigned end = 0; end < 2; ++end) {
                    writer.put(block.endpoints[row][2 * channel + end] >> (16 - bits + drop),
                        bits - drop);
                }
            }
        }
    }
    if (pbits) {
        for (unsigned row = 0; row < block.subsets; ++row) {
            for (unsigned end = 0; end < (mode == 1 ? 1u : 2u); ++end) {
                writer.put(block.endpoints[row][end] >> (16 - precision[0]), 1);
            }
        }
    }
    const auto write_indices = [&](unsigned set) {
        for (unsigned i = 0; i < 16; ++i) {
            const bool anchor = i == 0 ||
                (block.subsets == 2 && i == anchors2[part]) ||
                (block.subsets == 3 && (i == anchors3a[part] || i == anchors3b[part]));
            writer.put(block.indices[set][i], block.widths[set] - anchor);
        }
    };
    if (mode == 4) {
        write_indices(1);
        write_indices(0);
    } else {
        write_indices(0);
        if (mode == 5) {
            write_indices(1);
        }
    }
    writer.store(output);
}
}

extern "C" int32_t fox_bc7_blocks(const uint8_t *records, size_t record_size,
    const uint8_t *controls, size_t control_size, const uint8_t *dictionary,
    size_t dictionary_size, uint8_t *output, size_t output_size)
{
    if (!records || !controls || !dictionary || !output || !record_size ||
        record_size % 32 || output_size != record_size / 2 ||
        control_size != 512 * 2 || dictionary_size != 255 * entry_size) {
        return 1;
    }
    std::array<Block, 256> history{};
    const auto reference = [&](size_t block, unsigned distance) -> Block {
        if (!distance) {
            return {};
        }
        if (distance <= block) {
            return history[(block - distance) % history.size()];
        }
        return dictionary_block(dictionary + (distance - block - 1) * entry_size);
    };

    for (size_t i = 0; i < record_size / 32; ++i) {
        const auto *s = records + i * 32;
        const auto control = read16(controls + 2 * (((s[31] & 15u) << 5) | (s[30] & 31u)));
        const unsigned mode = control & 7u;
        const unsigned subsets = (control >> 6) & 3u;
        constexpr unsigned mode_subsets[8] = {3, 2, 3, 2, 1, 1, 1, 2};
        if (subsets != mode_subsets[mode]) {
            return 1;
        }
        const auto index_distance = spread(s[2]) | (spread(s[3]) << 1);
        const auto endpoint_delta = zigzag(spread(s[0]) | (spread(s[1]) << 1));
        const auto endpoint_ref = reference(i, (index_distance + endpoint_delta) & 255u);
        const auto index_ref = reference(i, index_distance);
        const unsigned rotation = mode == 4 || mode == 5 ? (control >> 3) & 3u : 0;
        const bool pbits = mode != 2 && mode != 4 && mode != 5;
        std::array<unsigned, 4> precision{};
        std::copy_n(endpoint_bits[mode], 4, precision.begin());
        if (rotation) {
            std::swap(precision[3], precision[rotation - 1]);
        } else if (pbits) {
            ++precision[0];
        }

        Block current;
        current.subsets = subsets;
        const auto common = std::min(subsets, endpoint_ref.subsets);
        const unsigned offsets[3][8] = {
            {4,5,6,7,8,9,10,11}, {12,13,14,15,16,17,18,19},
            {20,21,10,11,18,19,0,0}
        };
        for (unsigned row = 0; row < subsets; ++row) {
            for (unsigned col = 0; col < 8; ++col) {
                const auto bits = precision[col / 2];
                if (bits) {
                    const auto shift = 16 - bits;
                    const auto base = endpoint_ref.endpoints[row < common ? row : 0][col];
                    const auto residual = zigzag(s[offsets[row][col]]);
                    current.endpoints[row][col] =
                        static_cast<uint16_t>((base & (65535u << shift)) + (residual << shift));
                }
            }
        }
        constexpr unsigned index_offsets[2][4] = {{22,24,26,28}, {12,14,16,20}};
        for (unsigned set = 0; set < 2; ++set) {
            const auto width = index_bits[mode][set];
            current.widths[set] = width;
            if (!width) {
                continue;
            }
            for (unsigned index = 0; index < 16; ++index) {
                const auto group = index / 4;
                const auto byte = s[index_offsets[set][group] + (index / 2) % 2];
                const auto odd = (index % 2 == 0) == (group < 3);
                const auto residual = zigzag(compact(byte >> odd));
                const auto old = left_aligned(index_ref.indices[set][index], index_ref.widths[set]);
                const auto sum = static_cast<uint16_t>(old + left_aligned(residual, width));
                const unsigned sign_extension = (sum & 32768u) ? 65535u << width : 0u;
                current.indices[set][index] =
                    static_cast<uint16_t>((sum >> (16 - width)) | sign_extension);
            }
        }
        history[i % history.size()] = current;
        pack(current, control, precision, rotation, pbits, output + 16 * i);
    }
    return 0;
}
