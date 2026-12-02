// Slot 86 typed buffer sources (buffer_load_format_x) read from a guest V# that is not a view token.
// The desktop view is R32_UINT with 4-byte elements, so the V# must not reorder or drop channels and
// must name a format whose X channel is the stored dword.
#pragma once

#include <cstdint>

namespace x2w_startup {

// Word 3 bits 11:0: DST_SEL_X..W = X, Y, Z, W (4, 5, 6, 7).
inline bool mesh86_typed_identity_map(std::uint32_t word3)
{
    return (word3 & 0xfffu) == 0xfacu;
}

// Word 3 bits 18:12: BUF_FMT_32_UINT (20), BUF_FMT_32_SINT (21) or BUF_FMT_32_FLOAT (22).
inline bool mesh86_typed_dword_format(std::uint32_t word3)
{
    const std::uint32_t format = (word3 >> 12) & 0x7fu;
    return format >= 20u && format <= 22u;
}

// Element i at base + i * stride: word 1 bit 31 (SWIZZLE_ENABLE) and word 3 bit 23 (ADD_TID_ENABLE) clear.
// Either bit changes which bytes a lane reads, and a linear desktop view would not.
inline bool mesh86_typed_linear(std::uint32_t word1, std::uint32_t word3)
{
    return !(word1 & 0x80000000u) && !(word3 & 0x00800000u);
}

} // namespace x2w_startup
