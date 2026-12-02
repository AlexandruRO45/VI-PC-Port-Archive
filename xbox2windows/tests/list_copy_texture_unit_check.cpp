// Portable C++17 unit, boundary, and header-mutation tests for
// the x2w_list_copy_texture argument checks in
// src/startup_stubs/list_copy_texture.h (Refs #1149).
//
// decode_subresource() splits a subresource index by the
// desktop's math (index = mip + slice * mips + plane * mips *
// array_size) and refuses an index outside mips * array_size *
// planes or a zero count. checked_mul() / checked_add() report
// overflow instead of wrapping. footprint_end() gives the bytes
// a footprint reaches for a w x h x d copy (the last row is not
// padded; slices are as tall as the footprint, not the copy)
// with every multiply and add checked. check() refuses a copy
// the desktop runtime would reject with a named Verdict, and
// name() spells each Verdict.
//
// The check is pure in-memory: sides and boxes are local values,
// no temp files are used, and no lambdas capture constants (the
// format values are namespace-scope constexpr). It compiles and
// runs with any C++17 compiler.
//
// Usage: list_copy_texture_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently.
#include "startup_stubs/list_copy_texture.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using namespace x2w_list_copy_texture;

int g_failures = 0;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_u64(const char* name, std::uint64_t got, std::uint64_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got 0x%llx, expected 0x%llx\n", name, what,
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(expected));
        ++g_failures;
    }
}

void expect_end(const char* name, End got, End expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got End %d, expected End %d\n", name, what,
                     static_cast<int>(got), static_cast<int>(expected));
        ++g_failures;
    }
}

void expect_verdict(const char* name, Verdict got, Verdict want, const char* what)
{
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: %s: got %s, want %s\n", name, what, x2w_list_copy_texture::name(got), x2w_list_copy_texture::name(want));
        ++g_failures;
    }
}

void expect_name(const char* name, const char* got, const char* expected, const char* what)
{
    if (std::strcmp(got, expected) != 0) {
        std::fprintf(stderr, "FAIL: %s: %s: got \"%s\", expected \"%s\"\n", name, what, got,
                     expected);
        ++g_failures;
    }
}

constexpr std::uint32_t rgba8 = 28;  // DXGI_FORMAT_R8G8B8A8_UNORM
constexpr std::uint32_t bc1 = 71;    // DXGI_FORMAT_BC1_UNORM
constexpr std::uint32_t bgra8 = 87;  // DXGI_FORMAT_B8G8R8A8_UNORM
constexpr std::uint64_t u64_max = ~std::uint64_t{0};

Side texture(std::uint32_t w, std::uint32_t h, std::uint32_t block = 1)
{
    return {Kind::subresource, w, h, 1, 0, 0, 0, 0, 1, block, block, block > 1 ? bc1 : rgba8,
            0, 1, 1, 1};
}

Side footprint(std::uint32_t w, std::uint32_t h, std::uint64_t offset, std::uint32_t pitch,
               std::uint32_t bpb, std::uint64_t bytes, std::uint32_t block = 1)
{
    return {Kind::placed_footprint, w, h, 1, offset, pitch, bpb, bytes, 1, block, block,
            block > 1 ? bc1 : rgba8, 0, 1, 1, 1};
}

// --------------------------------------------------------- decode_subresource

bool decode_zero_counts()
{
    const char* name = "decode_zero_counts";
    Subresource parts{};
    // Any zero count refuses even index 0: there is no subresource to name.
    expect_true(name, !decode_subresource(0, 0, 1, 1, parts), "zero mips to refuse index 0");
    expect_true(name, !decode_subresource(0, 3, 0, 1, parts),
                "zero array_size to refuse index 0");
    expect_true(name, !decode_subresource(0, 3, 2, 0, parts), "zero planes to refuse index 0");
    expect_true(name, !decode_subresource(5, 0, 0, 0, parts),
                "all counts zero to refuse index 5");
    return true;
}

bool decode_index_at_total()
{
    const char* name = "decode_index_at_total";
    Subresource parts{};
    // 3 mips x 2 slices x 2 planes is 12 subresources, indices 0..11.
    expect_true(name, decode_subresource(11, 3, 2, 2, parts),
                "index 11 to be the last index of 3 x 2 x 2");
    expect_true(name, parts.mip == 2 && parts.slice == 1 && parts.plane == 1,
                "index 11 to split as mip 2, slice 1, plane 1");
    expect_true(name, !decode_subresource(12, 3, 2, 2, parts),
                "index 12 (== per_plane * planes) to be refused");
    expect_true(name, !decode_subresource(13, 3, 2, 2, parts),
                "index 13 to be refused");
    expect_true(name, !decode_subresource(0xffffffffu, 3, 2, 2, parts),
                "a huge index to be refused");
    // A single plane of 4 mips x 3 slices is also 12 subresources.
    expect_true(name, decode_subresource(11, 4, 3, 1, parts),
                "index 11 to be the last index of 4 x 3 x 1");
    expect_true(name, !decode_subresource(12, 4, 3, 1, parts),
                "index 12 to be refused for 4 x 3 x 1");
    return true;
}

bool decode_decomposition()
{
    const char* name = "decode_decomposition";
    Subresource parts{};
    // index = mip + slice * mips + plane * mips * array_size.
    expect_true(name, decode_subresource(7, 3, 2, 2, parts) && parts.mip == 1 &&
                        parts.slice == 0 && parts.plane == 1,
                "index 7 to split as mip 1, slice 0, plane 1");
    expect_true(name, decode_subresource(5, 3, 2, 1, parts) && parts.mip == 2 &&
                        parts.slice == 1 && parts.plane == 0,
                "index 5 to split as mip 2, slice 1, plane 0");
    expect_true(name, decode_subresource(0, 3, 2, 2, parts) && parts.mip == 0 &&
                        parts.slice == 0 && parts.plane == 0,
                "index 0 to split as mip 0, slice 0, plane 0");
    expect_true(name, decode_subresource(6, 3, 2, 2, parts) && parts.mip == 0 &&
                        parts.slice == 0 && parts.plane == 1,
                "index 6 to split as mip 0, slice 0, plane 1");
    expect_true(name, decode_subresource(11, 3, 2, 2, parts) && parts.mip == 2 &&
                        parts.slice == 1 && parts.plane == 1,
                "index 11 to split as mip 2, slice 1, plane 1");
    return true;
}

// ------------------------------------------------------- checked_mul / checked_add

bool checked_mul_boundary()
{
    const char* name = "checked_mul_boundary";
    std::uint64_t out = 0;
    // Exact UINT64_MAX is representable, one more is not.
    expect_true(name, checked_mul(u64_max, 1, out) && out == u64_max,
                "UINT64_MAX * 1 to be exact");
    expect_true(name, checked_mul(1, u64_max, out) && out == u64_max,
                "1 * UINT64_MAX to be exact");
    expect_true(name, checked_mul(0, u64_max, out) && out == 0, "0 * UINT64_MAX to be 0");
    expect_true(name, checked_mul(2, u64_max / 2, out) && out == u64_max - 1,
                "2 * (UINT64_MAX / 2) to be UINT64_MAX - 1");
    expect_true(name, !checked_mul(2, u64_max / 2 + 1, out),
                "2 * (UINT64_MAX / 2 + 1) to overflow");
    expect_true(name, !checked_mul(u64_max, u64_max, out), "UINT64_MAX * UINT64_MAX to overflow");
    expect_true(name, !checked_mul(u64_max, 2, out), "UINT64_MAX * 2 to overflow");
    expect_true(name, checked_mul(0xffffffffu, 0xffffffffu, out) &&
                        out == 0xfffffffe00000001ull,
                "(2^32 - 1) * (2^32 - 1) to be 0xfffffffe00000001");
    return true;
}

bool checked_add_boundary()
{
    const char* name = "checked_add_boundary";
    std::uint64_t out = 0;
    expect_true(name, checked_add(u64_max, 0, out) && out == u64_max,
                "UINT64_MAX + 0 to be exact");
    expect_true(name, checked_add(0, u64_max, out) && out == u64_max,
                "0 + UINT64_MAX to be exact");
    expect_true(name, checked_add(u64_max - 1, 1, out) && out == u64_max,
                "(UINT64_MAX - 1) + 1 to be exact");
    expect_true(name, !checked_add(u64_max, 1, out), "UINT64_MAX + 1 to overflow");
    expect_true(name, !checked_add(1, u64_max, out), "1 + UINT64_MAX to overflow");
    expect_true(name, checked_add(u64_max / 2, u64_max / 2, out) && out == u64_max - 1,
                "(UINT64_MAX / 2) + (UINT64_MAX / 2) to be UINT64_MAX - 1");
    expect_true(name, !checked_add(u64_max / 2 + 1, u64_max / 2 + 1, out),
                "(UINT64_MAX / 2 + 1) + (UINT64_MAX / 2 + 1) to overflow");
    return true;
}

// --------------------------------------------------------------- footprint_end

bool footprint_end_zero_dims()
{
    const char* name = "footprint_end_zero_dims";
    const Side s = footprint(16, 16, 512, 256, 4, 1 << 20);
    std::uint64_t end = u64_max;
    // Any zero dimension reaches nothing: the end is the offset itself.
    expect_end(name, footprint_end(s, 0, 16, 1, 0, 0, 0, end), End::ok,
               "w == 0 to be ok");
    expect_u64(name, end, 512, "w == 0 to end at the offset");
    end = u64_max;
    expect_end(name, footprint_end(s, 16, 0, 1, 0, 0, 0, end), End::ok,
               "h == 0 to be ok");
    expect_u64(name, end, 512, "h == 0 to end at the offset");
    end = u64_max;
    expect_end(name, footprint_end(s, 16, 16, 0, 0, 0, 0, end), End::ok,
               "d == 0 to be ok");
    expect_u64(name, end, 512, "d == 0 to end at the offset");
    end = u64_max;
    expect_end(name, footprint_end(s, 0, 0, 0, 0, 0, 0, end), End::ok,
               "all dimensions zero to be ok");
    expect_u64(name, end, 512, "all dimensions zero to end at the offset");
    return true;
}

bool footprint_end_last_row_unpadded()
{
    const char* name = "footprint_end_last_row_unpadded";
    const Side s = footprint(16, 16, 512, 256, 4, 1 << 20);
    std::uint64_t end = 0;
    // 16 rows of 256 bytes, the last row 64 bytes: 15 * 256 + 64 = 3904
    // bytes from offset 512, so the end is 4416.
    expect_end(name, footprint_end(s, 16, 16, 1, 0, 0, 0, end), End::ok,
               "a 16x16 copy to be ok");
    expect_u64(name, end, 4416, "a 16x16 copy on a 256 pitch to end at 4416");
    // Two slices of the same 16-row footprint: 4096 more bytes.
    expect_end(name, footprint_end(s, 16, 16, 2, 0, 0, 0, end), End::ok,
               "a 16x16x2 copy to be ok");
    expect_u64(name, end, 8512, "a 16x16x2 copy to end at 8512");
    // A single texel at the last row: 15 * 256 + 4 = 3844 from offset 512.
    expect_end(name, footprint_end(s, 1, 1, 1, 0, 15, 0, end), End::ok,
               "a 1x1 copy at row 15 to be ok");
    expect_u64(name, end, 512 + 3844, "a 1x1 copy at row 15 to end at 4356");
    return true;
}

bool footprint_end_block_compressed()
{
    const char* name = "footprint_end_block_compressed";
    const Side s = footprint(64, 64, 0, 256, 8, 1 << 20, 4);
    std::uint64_t end = 0;
    // 6x6 texels round up to 2x2 blocks of 8 bytes: the last row is
    // 16 bytes on the second pitch row, so the end is 256 + 16 = 272.
    expect_end(name, footprint_end(s, 6, 6, 1, 0, 0, 0, end), End::ok,
               "a 6x6 block-compressed copy to be ok");
    expect_u64(name, end, 272, "a 6x6 block-compressed copy to end at 272");
    // A 2x2 or 1x1 mip spans one 4x4 block: one 8-byte row.
    expect_end(name, footprint_end(s, 2, 2, 1, 0, 0, 0, end), End::ok,
               "a 2x2 block-compressed copy to be ok");
    expect_u64(name, end, 8, "a 2x2 block-compressed copy to end at 8");
    expect_end(name, footprint_end(s, 1, 1, 1, 0, 0, 0, end), End::ok,
               "a 1x1 block-compressed copy to be ok");
    expect_u64(name, end, 8, "a 1x1 block-compressed copy to end at 8");
    // Starting one block in moves the row start by 8 bytes: 8 + 8 = 16.
    expect_end(name, footprint_end(s, 4, 4, 1, 4, 0, 0, end), End::ok,
               "a 4x4 copy at ox 4 to be ok");
    expect_u64(name, end, 16, "a 4x4 copy at ox 4 to end at 16");
    return true;
}

bool footprint_end_slice_pitch()
{
    const char* name = "footprint_end_slice_pitch";
    const Side s = footprint(64, 64, 0, 256, 4, 1 << 20);
    std::uint64_t end = 0;
    // A slice is as tall as the footprint (64 rows), not as the copy
    // (1 row): one 4-byte row plus one 64-row slice is 16388 bytes.
    expect_end(name, footprint_end(s, 1, 1, 2, 0, 0, 0, end), End::ok,
               "a 1x1x2 copy to be ok");
    expect_u64(name, end, 16388, "a 1x1x2 copy to end at 16388");
    expect_end(name, footprint_end(s, 1, 1, 1, 0, 0, 1, end), End::ok,
               "a 1x1 copy at slice 1 to be ok");
    expect_u64(name, end, 16388, "a 1x1 copy at slice 1 to end at 16388");
    expect_end(name, footprint_end(s, 1, 1, 1, 0, 0, 0, end), End::ok,
               "a 1x1 copy at slice 0 to be ok");
    expect_u64(name, end, 4, "a 1x1 copy at slice 0 to end at 4");
    return true;
}

bool footprint_end_over_pitch()
{
    const char* name = "footprint_end_over_pitch";
    std::uint64_t end = u64_max;
    // A 128-texel row of 4 bytes is 512 bytes, past a 256 pitch.
    const Side wide = footprint(128, 4, 0, 256, 4, 1 << 20);
    expect_end(name, footprint_end(wide, 128, 4, 1, 0, 0, 0, end), End::over_pitch,
               "a row wider than the pitch to be over_pitch");
    expect_u64(name, end, u64_max, "over_pitch to leave the end untouched");
    // The origin counts too: a 16-texel row starting at x 60 is
    // 240 + 64 = 304 bytes, past a 256 pitch.
    const Side s = footprint(128, 128, 0, 256, 4, 1 << 20);
    end = u64_max;
    expect_end(name, footprint_end(s, 16, 1, 1, 60, 0, 0, end), End::over_pitch,
               "a row starting at x 60 to be over_pitch");
    // A row ending exactly at the pitch is fine: 192 + 64 = 256.
    expect_end(name, footprint_end(s, 16, 1, 1, 48, 0, 0, end), End::ok,
               "a row ending exactly at the pitch to be ok");
    expect_u64(name, end, 256, "a row ending exactly at the pitch to end at 256");
    return true;
}

bool footprint_end_overflow()
{
    const char* name = "footprint_end_overflow";
    std::uint64_t end = 0;
    // The slice stride overflows: a 0xffffffff-row footprint times
    // 0xfffffffe slices does not fit in 64 bits.
    Side wide = footprint(64, 0xffffffffu, 0, 256, 4, u64_max);
    wide.depth = 0xffffffffu;
    expect_end(name, footprint_end(wide, 1, 1, 1, 0, 0, 0xfffffffeu, end), End::overflow,
               "a slice stride past UINT64_MAX to overflow");
    // The offset plus the size wraps: offset UINT64_MAX - 511 plus
    // 516 bytes for a 1x3 copy.
    const Side high = footprint(1, 3, u64_max - 511, 256, 4, u64_max);
    expect_end(name, footprint_end(high, 1, 3, 1, 0, 0, 0, end), End::overflow,
               "an offset plus size past UINT64_MAX to overflow");
    // The pitch times the last row overflows: a 0xffffffff pitch
    // times a last row near 2^33.
    const Side tall = footprint(64, 64, 0, 0xffffffffu, 4, u64_max);
    expect_end(name, footprint_end(tall, 1, 0xffffffffu, 1, 0, 0xffffffffu, 0, end),
               End::overflow, "a pitch times last row past UINT64_MAX to overflow");
    return true;
}

// ------------------------------------------------------------------ name()

bool name_all_verdicts()
{
    const char* name = "name_all_verdicts";
    struct VerdictName {
        Verdict verdict;
        const char* text;
    };
    static constexpr VerdictName kNames[] = {
        {Verdict::ok, "ok"},
        {Verdict::buffer_to_buffer, "buffer_to_buffer"},
        {Verdict::bad_box, "bad_box"},
        {Verdict::source_overflow, "source_overflow"},
        {Verdict::dest_overflow, "dest_overflow"},
        {Verdict::bad_pitch, "bad_pitch"},
        {Verdict::bad_offset, "bad_offset"},
        {Verdict::footprint_overflow, "footprint_overflow"},
        {Verdict::sample_mismatch, "sample_mismatch"},
        {Verdict::bad_alignment, "bad_alignment"},
        {Verdict::bad_subresource, "bad_subresource"},
        {Verdict::format_mismatch, "format_mismatch"},
        {Verdict::partial_multisample, "partial_multisample"},
        {Verdict::partial_depth_stencil, "partial_depth_stencil"},
    };
    for (const VerdictName& entry : kNames) {
        expect_name(name, x2w_list_copy_texture::name(entry.verdict), entry.text, "each Verdict to spell its name");
    }
    return true;
}

// ------------------------------------------------------------------- check()

bool check_ok()
{
    const char* name = "check_ok";
    expect_verdict(name, check(texture(64, 64), 0, 0, 0, texture(64, 64), nullptr),
                   Verdict::ok, "a whole texture copy to be ok");
    const Box corner{0, 0, 0, 32, 32, 1};
    expect_verdict(name, check(texture(64, 64), 32, 32, 0, texture(64, 64), &corner),
                   Verdict::ok, "a corner box to be ok");
    expect_verdict(name,
                   check(footprint(16, 16, 0, 256, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::ok, "a 256-pitch footprint copy to be ok");
    // A 2x2 or 1x1 block-compressed mip spans one 4x4 block.
    expect_verdict(name,
                   check(texture(2, 2, 4), 0, 0, 0, footprint(4, 4, 512, 256, 8, 1032, 4),
                         nullptr),
                   Verdict::ok, "a bc 2x2 mip upload to be ok");
    expect_verdict(name,
                   check(texture(1, 1, 4), 0, 0, 0, footprint(4, 4, 1024, 256, 8, 1032, 4),
                         nullptr),
                   Verdict::ok, "a bc 1x1 mip upload to be ok");
    expect_verdict(name,
                   check(texture(6, 6, 4), 0, 0, 0, footprint(8, 8, 0, 256, 8, 272, 4),
                         nullptr),
                   Verdict::ok, "a bc 6x6 mip upload to be ok");
    // The footprint end is exactly the buffer size: 512 + 3904 = 4416.
    expect_verdict(name,
                   check(footprint(16, 16, 512, 256, 4, 512 + 3904), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::ok, "a footprint ending exactly at its size to be ok");
    // A 1x1 copy at y 63 of a 64x64 footprint ends at byte 16132.
    expect_verdict(name,
                   check(footprint(64, 64, 0, 256, 4, 16132), 0, 63, 0, texture(1, 1), nullptr),
                   Verdict::ok, "a 1x1 copy at y 63 ending exactly at its size to be ok");
    return true;
}

bool check_buffer_to_buffer()
{
    const char* name = "check_buffer_to_buffer";
    expect_verdict(name,
                   check(footprint(16, 16, 0, 64, 4, 4096), 0, 0, 0,
                         footprint(16, 16, 0, 64, 4, 4096), nullptr),
                   Verdict::buffer_to_buffer, "two footprints to be buffer_to_buffer");
    // buffer_to_buffer wins before any pitch or offset check.
    expect_verdict(name,
                   check(footprint(16, 16, 256, 0, 4, 4096), 0, 0, 0,
                         footprint(16, 16, 0, 64, 4, 4096), nullptr),
                   Verdict::buffer_to_buffer,
                   "two footprints with a zero pitch to still be buffer_to_buffer");
    return true;
}

bool check_bad_subresource()
{
    const char* name = "check_bad_subresource";
    Side arr = texture(64, 64);
    arr.mips = 4;
    arr.array_size = 3;
    arr.subresource = 11;
    expect_verdict(name, check(arr, 0, 0, 0, texture(64, 64), nullptr), Verdict::ok,
                   "the last array subresource (11 of 4 x 3) to be ok");
    arr.subresource = 12;
    expect_verdict(name, check(arr, 0, 0, 0, texture(64, 64), nullptr),
                   Verdict::bad_subresource, "a destination index past the slices to refuse");
    expect_verdict(name, check(texture(64, 64), 0, 0, 0, arr, nullptr),
                   Verdict::bad_subresource, "a source index past the slices to refuse");
    arr.subresource = 0xffffffffu;
    expect_verdict(name, check(arr, 0, 0, 0, texture(64, 64), nullptr),
                   Verdict::bad_subresource, "a huge destination index to refuse");
    // A bad subresource wins before a sample mismatch.
    Side ms = texture(64, 64);
    ms.samples = 4;
    expect_verdict(name, check(arr, 0, 0, 0, ms, nullptr), Verdict::bad_subresource,
                   "a bad destination index to win over a sample mismatch");
    // A zero plane count is a bad subresource too.
    Side no_planes = texture(64, 64);
    no_planes.planes = 0;
    expect_verdict(name, check(no_planes, 0, 0, 0, texture(64, 64), nullptr),
                   Verdict::bad_subresource, "a zero plane count to refuse");
    return true;
}

bool check_sample_mismatch()
{
    const char* name = "check_sample_mismatch";
    Side ms = texture(64, 64);
    ms.samples = 4;
    expect_verdict(name, check(texture(64, 64), 0, 0, 0, ms, nullptr),
                   Verdict::sample_mismatch, "a multisampled source to mismatch");
    Side ms2 = ms;
    ms2.samples = 2;
    expect_verdict(name, check(ms2, 0, 0, 0, ms, nullptr), Verdict::sample_mismatch,
                   "2x against 4x to mismatch");
    expect_verdict(name,
                   check(footprint(64, 64, 0, 256, 4, 1 << 20), 0, 0, 0, ms, nullptr),
                   Verdict::sample_mismatch, "4x to a buffer to mismatch");
    // A sample mismatch wins before a format mismatch.
    Side ms_bc = texture(64, 64, 4);
    ms_bc.samples = 4;
    expect_verdict(name, check(texture(64, 64), 0, 0, 0, ms_bc, nullptr),
                   Verdict::sample_mismatch,
                   "a sample mismatch to win over a format mismatch");
    return true;
}

bool check_format_mismatch()
{
    const char* name = "check_format_mismatch";
    Side bgra = texture(64, 64);
    bgra.format = bgra8;
    expect_verdict(name, check(bgra, 0, 0, 0, texture(64, 64), nullptr),
                   Verdict::format_mismatch, "texture formats that differ to mismatch");
    Side fp_bc = footprint(64, 64, 0, 256, 4, 1 << 20);
    fp_bc.format = bc1;
    expect_verdict(name, check(fp_bc, 0, 0, 0, texture(64, 64), nullptr),
                   Verdict::format_mismatch, "a footprint format that differs to mismatch");
    // A format mismatch wins before a bad box.
    const Box empty{8, 0, 0, 8, 8, 1};
    expect_verdict(name, check(bgra, 0, 0, 0, texture(64, 64), &empty),
                   Verdict::format_mismatch,
                   "a format mismatch to win over a bad box");
    return true;
}

bool check_bad_box()
{
    const char* name = "check_bad_box";
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{8, 0, 0, 8, 8, 1}),
                   Verdict::bad_box, "an empty box (left == right) to be bad_box");
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{8, 0, 0, 4, 8, 1}),
                   Verdict::bad_box, "an inverted box (left > right) to be bad_box");
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{0, 8, 0, 8, 8, 1}),
                   Verdict::bad_box, "an empty box (top == bottom) to be bad_box");
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{0, 0, 1, 8, 8, 1}),
                   Verdict::bad_box, "an empty box (front == back) to be bad_box");
    // A zero-size source has an empty whole box with a null box.
    expect_verdict(name, check(texture(0, 0), 0, 0, 0, texture(0, 0), nullptr),
                   Verdict::bad_box, "a zero-size texture with a null box to be bad_box");
    // A bad box wins before a source overflow.
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{8, 0, 0, 8, 65, 1}),
                   Verdict::bad_box, "an empty box to win over a source overflow");
    return true;
}

bool check_source_overflow()
{
    const char* name = "check_source_overflow";
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{0, 0, 0, 65, 8, 1}),
                   Verdict::source_overflow, "a box past the source width to overflow");
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{0, 0, 0, 8, 65, 1}),
                   Verdict::source_overflow, "a box past the source height to overflow");
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 0, texture(64, 64),
                         &(const Box&)Box{0, 0, 0, 8, 8, 2}),
                   Verdict::source_overflow, "a box past the source depth to overflow");
    // A block-compressed source measures in rounded extents: an
    // 8-wide box leaves a 4x4 source.
    expect_verdict(name,
                   check(texture(2, 2, 4), 0, 0, 0, texture(4, 4, 4),
                         &(const Box&)Box{0, 0, 0, 8, 4, 1}),
                   Verdict::source_overflow, "an 8-wide box on a 4x4 source to overflow");
    return true;
}

bool check_bad_alignment_start()
{
    const char* name = "check_bad_alignment_start";
    // A 6-texel start is not on a 4x4 block.
    expect_verdict(name, check(texture(64, 64, 4), 6, 0, 0, texture(64, 64, 4), nullptr),
                   Verdict::bad_alignment, "a block-compressed x start of 6 to misalign");
    expect_verdict(name, check(texture(64, 64, 4), 0, 6, 0, texture(64, 64, 4), nullptr),
                   Verdict::bad_alignment, "a block-compressed y start of 6 to misalign");
    expect_verdict(name,
                   check(texture(64, 64, 4), 0, 0, 0, texture(64, 64, 4),
                         &(const Box&)Box{2, 0, 0, 8, 8, 1}),
                   Verdict::bad_alignment, "a box left of 2 to misalign");
    expect_verdict(name,
                   check(texture(64, 64, 4), 0, 0, 0, texture(64, 64, 4),
                         &(const Box&)Box{0, 2, 0, 8, 8, 1}),
                   Verdict::bad_alignment, "a box top of 2 to misalign");
    // Whole-block starts are fine.
    expect_verdict(name,
                   check(texture(64, 64, 4), 0, 0, 0, texture(64, 64, 4),
                         &(const Box&)Box{4, 8, 0, 12, 16, 1}),
                   Verdict::ok, "a whole-block inner box to be ok");
    return true;
}

bool check_bad_alignment_box_end()
{
    const char* name = "check_bad_alignment_box_end";
    // The box must end on a block, even at the edge of a smaller mip.
    expect_verdict(name,
                   check(texture(2, 2, 4), 0, 0, 0, footprint(4, 4, 512, 256, 8, 1032, 4),
                         &(const Box&)Box{0, 0, 0, 2, 2, 1}),
                   Verdict::bad_alignment, "a 2x2 box on a 2x2 mip to misalign at the end");
    expect_verdict(name,
                   check(texture(6, 6, 4), 0, 0, 0, texture(6, 6, 4),
                         &(const Box&)Box{0, 0, 0, 6, 6, 1}),
                   Verdict::bad_alignment, "a 6x6 box on a 6x6 mip to misalign at the end");
    expect_verdict(name,
                   check(texture(6, 6, 4), 0, 0, 0, texture(6, 6, 4),
                         &(const Box&)Box{0, 0, 0, 6, 8, 1}),
                   Verdict::bad_alignment, "a 6x8 box on a 6x6 mip to misalign on the right");
    expect_verdict(name,
                   check(texture(6, 6, 4), 0, 0, 0, texture(6, 6, 4),
                         &(const Box&)Box{0, 0, 0, 8, 6, 1}),
                   Verdict::bad_alignment, "an 8x6 box on a 6x6 mip to misalign on the bottom");
    // The same mips with a null box copy the rounded 4x4 / 8x8
    // extent, which ends on a block.
    expect_verdict(name, check(texture(2, 2, 4), 0, 0, 0, texture(2, 2, 4), nullptr),
                   Verdict::ok, "a 2x2 mip with a null box to be ok");
    expect_verdict(name,
                   check(texture(6, 6, 4), 0, 0, 0, texture(6, 6, 4),
                         &(const Box&)Box{0, 0, 0, 8, 8, 1}),
                   Verdict::ok, "an 8x8 box on a 6x6 mip to be ok");
    return true;
}

bool check_partial_multisample()
{
    const char* name = "check_partial_multisample";
    Side ms = texture(64, 64);
    ms.samples = 4;
    expect_verdict(name, check(ms, 0, 0, 0, ms, nullptr), Verdict::ok,
                   "a whole 4x subresource with a null box to be ok");
    // D3D12 requires a null source box even if an explicit box would
    // cover the whole subresource.
    const Box full{0, 0, 0, 64, 64, 1};
    expect_verdict(name, check(ms, 0, 0, 0, ms, &full), Verdict::partial_multisample,
                   "a 4x copy with an explicit full box to be partial");
    expect_verdict(name, check(ms, 8, 0, 0, ms, nullptr), Verdict::partial_multisample,
                   "a 4x copy at a non-zero x origin to be partial");
    expect_verdict(name, check(ms, 0, 0, 1, ms, nullptr), Verdict::partial_multisample,
                   "a 4x copy at a non-zero z origin to be partial");
    expect_verdict(name,
                   check(ms, 0, 0, 0, ms, &(const Box&)Box{0, 0, 0, 32, 32, 1}),
                   Verdict::partial_multisample, "a 4x partial box to be partial");
    expect_verdict(name,
                   check(ms, 8, 0, 0, ms, &(const Box&)Box{0, 0, 0, 56, 64, 1}),
                   Verdict::partial_multisample, "a 4x offset box to be partial");
    return true;
}

bool check_partial_depth_stencil()
{
    const char* name = "check_partial_depth_stencil";
    Side depth = texture(64, 64);
    depth.depth_stencil = true;
    expect_verdict(name, check(depth, 0, 0, 0, depth, nullptr), Verdict::ok,
                   "a whole depth subresource with a null box to be ok");
    const Box full{0, 0, 0, 64, 64, 1};
    expect_verdict(name, check(depth, 0, 0, 0, depth, &full),
                   Verdict::partial_depth_stencil,
                   "a depth copy with an explicit full box to be partial");
    expect_verdict(name, check(depth, 8, 0, 0, depth, nullptr),
                   Verdict::partial_depth_stencil,
                   "a depth copy at a non-zero x origin to be partial");
    expect_verdict(name,
                   check(depth, 0, 0, 0, depth, &(const Box&)Box{0, 0, 0, 32, 32, 1}),
                   Verdict::partial_depth_stencil, "a depth partial box to be partial");
    // A multisampled depth side reports the multisample verdict.
    Side ms_depth = depth;
    ms_depth.samples = 4;
    expect_verdict(name, check(ms_depth, 0, 0, 0, ms_depth, &full),
                   Verdict::partial_multisample,
                   "a multisampled depth copy to report partial_multisample");
    return true;
}

bool check_dest_overflow()
{
    const char* name = "check_dest_overflow";
    expect_verdict(name,
                   check(texture(64, 64), 40, 0, 0, texture(64, 64),
                         &(const Box&)Box{0, 0, 0, 32, 32, 1}),
                   Verdict::dest_overflow, "a destination origin past the width to overflow");
    expect_verdict(name,
                   check(texture(64, 64), 0, 40, 0, texture(64, 64),
                         &(const Box&)Box{0, 0, 0, 32, 32, 1}),
                   Verdict::dest_overflow, "a destination origin past the height to overflow");
    expect_verdict(name,
                   check(texture(64, 64), 0, 0, 1, texture(64, 64),
                         &(const Box&)Box{0, 0, 0, 8, 8, 1}),
                   Verdict::dest_overflow, "a destination origin past the depth to overflow");
    // A second block of a 2x2 mip, and an 8x8 footprint on a 1x1 mip.
    expect_verdict(name,
                   check(texture(2, 2, 4), 4, 0, 0, footprint(4, 4, 512, 256, 8, 1032, 4),
                         nullptr),
                   Verdict::dest_overflow, "a second block of a 2x2 mip to overflow");
    expect_verdict(name,
                   check(texture(1, 1, 4), 0, 0, 0, footprint(8, 8, 0, 256, 8, 272, 4), nullptr),
                   Verdict::dest_overflow, "an 8x8 footprint on a 1x1 mip to overflow");
    // A destination overflow wins before a bad pitch.
    expect_verdict(name,
                   check(footprint(16, 16, 0, 64, 4, 1 << 20), 8, 0, 0, texture(16, 16),
                         &(const Box&)Box{0, 0, 0, 16, 16, 1}),
                   Verdict::dest_overflow,
                   "a destination overflow to win over a bad pitch");
    return true;
}

bool check_bad_pitch()
{
    const char* name = "check_bad_pitch";
    expect_verdict(name,
                   check(footprint(16, 16, 0, 64, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::bad_pitch, "a 64-byte pitch to be bad_pitch");
    expect_verdict(name,
                   check(footprint(16, 16, 0, 0, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::bad_pitch, "a zero pitch to be bad_pitch");
    expect_verdict(name,
                   check(footprint(16, 16, 0, 255, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::bad_pitch, "a 255-byte pitch to be bad_pitch");
    expect_verdict(name,
                   check(footprint(16, 16, 0, 384, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::bad_pitch, "a 384-byte pitch to be bad_pitch");
    // 512 is a multiple of 256 and is fine.
    expect_verdict(name,
                   check(footprint(16, 16, 0, 512, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::ok, "a 512-byte pitch to be ok");
    // Row wider than the pitch: a 128-texel row is 512 bytes.
    expect_verdict(name,
                   check(footprint(128, 4, 0, 256, 4, 1 << 20), 0, 0, 0, texture(128, 4),
                         nullptr),
                   Verdict::bad_pitch, "a row wider than the pitch to be bad_pitch");
    // The source box origin counts: a 16-texel row starting at x 60
    // is 240 + 64 = 304 bytes, past a 256 pitch.
    expect_verdict(name,
                   check(texture(16, 16), 0, 0, 0, footprint(128, 128, 0, 256, 4, 1 << 20),
                         &(const Box&)Box{60, 0, 0, 76, 16, 1}),
                   Verdict::bad_pitch, "a source row past the pitch to be bad_pitch");
    return true;
}

bool check_bad_offset()
{
    const char* name = "check_bad_offset";
    expect_verdict(name,
                   check(footprint(16, 16, 256, 256, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::bad_offset, "an offset of 256 to be bad_offset");
    expect_verdict(name,
                   check(footprint(16, 16, 1, 256, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::bad_offset, "an offset of 1 to be bad_offset");
    // 512 and 1536 are multiples of 512 and are fine.
    expect_verdict(name,
                   check(footprint(16, 16, 512, 256, 4, 512 + 3904), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::ok, "an offset of 512 to be ok");
    expect_verdict(name,
                   check(footprint(16, 16, 1536, 256, 4, 1536 + 3904), 0, 0, 0,
                         texture(16, 16), nullptr),
                   Verdict::ok, "an offset of 1536 to be ok");
    // A bad pitch wins before a bad offset.
    expect_verdict(name,
                   check(footprint(16, 16, 256, 64, 4, 1 << 20), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::bad_pitch, "a bad pitch to win over a bad offset");
    return true;
}

bool check_footprint_overflow()
{
    const char* name = "check_footprint_overflow";
    // One byte short of the 4416-byte end.
    expect_verdict(name,
                   check(footprint(16, 16, 512, 256, 4, 512 + 3903), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::footprint_overflow, "a buffer one byte short to overflow");
    // The exact fit is ok.
    expect_verdict(name,
                   check(footprint(16, 16, 512, 256, 4, 512 + 3904), 0, 0, 0, texture(16, 16),
                         nullptr),
                   Verdict::ok, "a buffer ending exactly at its size to be ok");
    // The destination origin counts: a 1x1 copy at y 63 ends at 16132.
    expect_verdict(name,
                   check(footprint(64, 64, 0, 256, 4, 256), 0, 63, 0, texture(1, 1), nullptr),
                   Verdict::footprint_overflow, "a destination origin past the buffer to overflow");
    expect_verdict(name,
                   check(footprint(64, 64, 0, 256, 4, 16132), 0, 63, 0, texture(1, 1), nullptr),
                   Verdict::ok, "a destination origin ending exactly at its size to be ok");
    // The source box origin counts too.
    expect_verdict(name,
                   check(texture(1, 1), 0, 0, 0, footprint(64, 64, 0, 256, 4, 256),
                         &(const Box&)Box{0, 63, 0, 1, 64, 1}),
                   Verdict::footprint_overflow, "a source box origin past the buffer to overflow");
    // 3D: a slice is as tall as the footprint (64 rows), not the copy.
    Side volume = footprint(64, 64, 0, 256, 4, 256 * 64);
    volume.depth = 4;
    expect_verdict(name, check(volume, 0, 0, 1, texture(1, 1), nullptr),
                   Verdict::footprint_overflow, "a slice stride past the buffer to overflow");
    // The slice stride itself overflows 64 bits.
    Side wide = footprint(64, 0xffffffffu, 0, 256, 4, u64_max);
    wide.depth = 0xffffffffu;
    Side big = texture(64, 0xffffffffu);
    big.depth = 0xffffffffu;
    expect_verdict(name,
                   check(wide, 0, 0, 0xfffffffeu, big, &(const Box&)Box{0, 0, 0, 1, 1, 1}),
                   Verdict::footprint_overflow, "a slice stride overflow to overflow");
    // The offset plus the size wraps past UINT64_MAX.
    expect_verdict(name,
                   check(footprint(1, 3, u64_max - 511, 256, 4, u64_max), 0, 0, 0,
                         texture(1, 3), nullptr),
                   Verdict::footprint_overflow, "an offset plus size wrap to overflow");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"decode_zero_counts", decode_zero_counts},
    {"decode_index_at_total", decode_index_at_total},
    {"decode_decomposition", decode_decomposition},
    {"checked_mul_boundary", checked_mul_boundary},
    {"checked_add_boundary", checked_add_boundary},
    {"footprint_end_zero_dims", footprint_end_zero_dims},
    {"footprint_end_last_row_unpadded", footprint_end_last_row_unpadded},
    {"footprint_end_block_compressed", footprint_end_block_compressed},
    {"footprint_end_slice_pitch", footprint_end_slice_pitch},
    {"footprint_end_over_pitch", footprint_end_over_pitch},
    {"footprint_end_overflow", footprint_end_overflow},
    {"name_all_verdicts", name_all_verdicts},
    {"check_ok", check_ok},
    {"check_buffer_to_buffer", check_buffer_to_buffer},
    {"check_bad_subresource", check_bad_subresource},
    {"check_sample_mismatch", check_sample_mismatch},
    {"check_format_mismatch", check_format_mismatch},
    {"check_bad_box", check_bad_box},
    {"check_source_overflow", check_source_overflow},
    {"check_bad_alignment_start", check_bad_alignment_start},
    {"check_bad_alignment_box_end", check_bad_alignment_box_end},
    {"check_partial_multisample", check_partial_multisample},
    {"check_partial_depth_stencil", check_partial_depth_stencil},
    {"check_dest_overflow", check_dest_overflow},
    {"check_bad_pitch", check_bad_pitch},
    {"check_bad_offset", check_bad_offset},
    {"check_footprint_overflow", check_footprint_overflow},
};

}  // namespace

int main(int argc, char** argv)
{
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: list_copy_texture_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: list_copy_texture_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: list_copy_texture_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: list_copy_texture_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
