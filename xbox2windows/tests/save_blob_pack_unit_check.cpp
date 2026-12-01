// Portable C++17 unit, overflow-boundary, layout, and header-mutation
// tests for x2w_save_pack (src/startup_stubs/save_blob_pack.h, Refs #1149).
//
// The header packs XGameSave blob reads into a caller buffer: one 24-byte
// Blob record per piece (payload pointer at offset 16), then each name, a
// NUL and the payload, with the records pointing into that same buffer.
// It needs no device, no runtime and no disk store: every case below is
// pure size_t arithmetic and memcpy over synthetic pieces, so it compiles
// and runs with any C++17 compiler.
//
// Usage: save_blob_pack_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero,
// so a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/save_blob_pack.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Blob = x2w_save_pack::Blob;
using BlobInfo = x2w_save_pack::BlobInfo;
using Piece = x2w_save_pack::Piece;
using PieceSize = x2w_save_pack::PieceSize;

static_assert(sizeof(Blob) == 24, "Blob must stay 24 bytes");
static_assert(offsetof(Blob, data) == 16, "Blob::data must stay at offset 16");
static_assert(sizeof(BlobInfo) == 16, "BlobInfo must stay 16 bytes");
static_assert(offsetof(BlobInfo, size) == 8, "BlobInfo::size must stay at offset 8");
static_assert(sizeof(PieceSize) == 16, "PieceSize must stay 16 bytes");

int g_failures = 0;
constexpr std::size_t kSentinel = 0xDEADBEEF;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_size(const char* name, std::size_t got, std::size_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %zu, expected %zu\n", name, what, got, expected);
        ++g_failures;
    }
}

// ------------------------------------------------------------------ layout

bool layout_blob()
{
    const char* name = "layout_blob";
    expect_size(name, sizeof(Blob), 24, "sizeof(Blob) to be 24");
    expect_size(name, offsetof(Blob, data), 16, "offsetof(Blob, data) to be 16");
    expect_size(name, offsetof(Blob, info), 0, "offsetof(Blob, info) to be 0");
    expect_size(name, alignof(Blob), 8, "alignof(Blob) to be 8");
    expect_size(name, sizeof(BlobInfo), 16, "sizeof(BlobInfo) to be 16");
    return true;
}

bool layout_blob_info()
{
    const char* name = "layout_blob_info";
    expect_size(name, sizeof(BlobInfo), 16, "sizeof(BlobInfo) to be 16");
    expect_size(name, offsetof(BlobInfo, name), 0, "offsetof(BlobInfo, name) to be 0");
    expect_size(name, offsetof(BlobInfo, size), 8, "offsetof(BlobInfo, size) to be 8");
    expect_size(name, alignof(BlobInfo), 8, "alignof(BlobInfo) to be 8");
    expect_size(name, sizeof(PieceSize), 16, "sizeof(PieceSize) to be 16");
    expect_size(name, offsetof(PieceSize, name_bytes), 0, "offsetof(PieceSize, name_bytes) to be 0");
    expect_size(name, offsetof(PieceSize, data_bytes), 8, "offsetof(PieceSize, data_bytes) to be 8");
    return true;
}

// ------------------------------------------------------- bytes_needed sizes

void check_sizes_ok(const char* name, const PieceSize* sizes, std::size_t count, std::size_t expected)
{
    std::size_t out = kSentinel;
    if (!x2w_save_pack::bytes_needed(sizes, count, out)) {
        std::fprintf(stderr, "FAIL: %s: expected acceptance, got refusal\n", name);
        ++g_failures;
        return;
    }
    expect_size(name, out, expected, "bytes_needed result");
}

void check_sizes_refused(const char* name, const PieceSize* sizes, std::size_t count)
{
    std::size_t out = kSentinel;
    if (x2w_save_pack::bytes_needed(sizes, count, out)) {
        std::fprintf(stderr, "FAIL: %s: expected refusal, got %zu\n", name, out);
        ++g_failures;
        return;
    }
    expect_size(name, out, kSentinel, "refusal to leave out unchanged");
}

bool sizes_empty_null()
{
    check_sizes_ok("sizes_empty_null", nullptr, 0, 0);
    return true;
}

bool sizes_empty_pointer()
{
    const PieceSize dummy{0, 0};
    check_sizes_ok("sizes_empty_pointer", &dummy, 0, 0);
    return true;
}

bool sizes_exact_formula()
{
    // 3 * 24 + (3 + 1 + 5) + (0 + 1 + 0) + (2 + 1 + 7) = 72 + 9 + 1 + 10 = 92.
    const PieceSize sizes[3] = {{3, 5}, {0, 0}, {2, 7}};
    check_sizes_ok("sizes_exact_formula", sizes, 3, 92);
    return true;
}

bool sizes_count_overflow()
{
    const PieceSize dummy{0, 0};
    check_sizes_refused("sizes_count_overflow", &dummy, SIZE_MAX / sizeof(Blob) + 1);
    return true;
}

bool sizes_null_nonzero()
{
    check_sizes_refused("sizes_null_nonzero", nullptr, 1);
    return true;
}

bool sizes_data_u32_max_accepted()
{
    // 24 + (4 + 1 + UINT32_MAX) = 4294967324, which fits in a 64-bit size_t.
    const PieceSize size{4, UINT32_MAX};
    check_sizes_ok("sizes_data_u32_max_accepted", &size, 1,
                   sizeof(Blob) + 4 + 1 + std::size_t{UINT32_MAX});
    return true;
}

bool sizes_data_u32_plus_one_refused()
{
    const PieceSize size{4, std::size_t{UINT32_MAX} + 1};
    check_sizes_refused("sizes_data_u32_plus_one_refused", &size, 1);
    return true;
}

bool sizes_name_boundary_rejected()
{
    // name_bytes == SIZE_MAX - data_bytes leaves no room for the NUL.
    const PieceSize size{SIZE_MAX - 10, 10};
    check_sizes_refused("sizes_name_boundary_rejected", &size, 1);
    return true;
}

bool sizes_name_boundary_exact_fit()
{
    // name_bytes == SIZE_MAX - data_bytes - 1 - 24: the single piece's
    // extra is exactly SIZE_MAX - 24, so the total is exactly SIZE_MAX.
    const PieceSize size{SIZE_MAX - sizeof(Blob) - 1, 0};
    check_sizes_ok("sizes_name_boundary_exact_fit", &size, 1, SIZE_MAX);
    return true;
}

bool sizes_extra_overflow_by_one()
{
    // One past the exact fit: extra is SIZE_MAX - 23, one over the room.
    const PieceSize size{SIZE_MAX - sizeof(Blob), 0};
    check_sizes_refused("sizes_extra_overflow_by_one", &size, 1);
    return true;
}

bool sizes_data_size_max_refused()
{
    const PieceSize size{8, SIZE_MAX};
    check_sizes_refused("sizes_data_size_max_refused", &size, 1);
    return true;
}

bool sizes_multi_piece_cumulative_overflow()
{
    // Each half fits on its own; together they overflow the running total.
    const PieceSize sizes[2] = {{SIZE_MAX / 2, 0}, {SIZE_MAX / 2, 0}};
    check_sizes_refused("sizes_multi_piece_cumulative_overflow", sizes, 2);
    return true;
}

// ------------------------------------------------------ bytes_needed vector

void check_vector_ok(const char* name, const std::vector<Piece>& pieces, std::size_t expected)
{
    std::size_t out = kSentinel;
    if (!x2w_save_pack::bytes_needed(pieces, out)) {
        std::fprintf(stderr, "FAIL: %s: expected acceptance, got refusal\n", name);
        ++g_failures;
        return;
    }
    expect_size(name, out, expected, "bytes_needed result");
}

bool sizes_vector_empty()
{
    check_vector_ok("sizes_vector_empty", {}, 0);
    return true;
}

bool sizes_vector_exact_formula()
{
    // 3 * 24 + (2 + 1 + 3) + (0 + 1 + 0) + (1 + 1 + 1) = 72 + 6 + 1 + 3 = 82.
    const std::vector<Piece> pieces = {{"ab", {1, 2, 3}}, {"", {}}, {"c", {0xff}}};
    check_vector_ok("sizes_vector_exact_formula", pieces, 82);
    return true;
}

bool sizes_vector_matches_piece_sizes()
{
    // 2 * 24 + (5 + 1 + 2) + (0 + 1 + 1) = 48 + 8 + 2 = 58, both overloads.
    const std::vector<Piece> pieces = {{"hello", {1, 2}}, {"", {3}}};
    const PieceSize sizes[2] = {{5, 2}, {0, 1}};
    check_vector_ok("sizes_vector_matches_piece_sizes", pieces, 58);
    check_sizes_ok("sizes_vector_matches_piece_sizes", sizes, 2, 58);
    return true;
}

// -------------------------------------------------------------------- write

void verify_write(const char* name, const std::vector<Piece>& pieces)
{
    std::size_t expected = pieces.size() * sizeof(Blob);
    for (const Piece& piece : pieces) expected += piece.name.size() + 1 + piece.bytes.size();

    std::size_t needed = kSentinel;
    if (!x2w_save_pack::bytes_needed(pieces, needed)) {
        std::fprintf(stderr, "FAIL: %s: bytes_needed refused valid pieces\n", name);
        ++g_failures;
        return;
    }
    expect_size(name, needed, expected, "bytes_needed to match the exact byte formula");

    constexpr std::size_t guard = 32;  // multiple of alignof(Blob)
    constexpr unsigned char guard_byte = 0xA5;
    std::vector<unsigned char> raw(guard + needed + guard, guard_byte);
    unsigned char* dest = raw.data() + guard;
    x2w_save_pack::write(pieces, dest);

    for (std::size_t i = 0; i < guard; ++i) {
        if (raw[i] != guard_byte) {
            std::fprintf(stderr, "FAIL: %s: wrote before destination buffer\n", name);
            ++g_failures;
            return;
        }
        if (raw[guard + needed + i] != guard_byte) {
            std::fprintf(stderr, "FAIL: %s: wrote past bytes_needed\n", name);
            ++g_failures;
            return;
        }
    }

    const auto* records = reinterpret_cast<const Blob*>(dest);
    const unsigned char* cursor = dest + pieces.size() * sizeof(Blob);
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const Piece& piece = pieces[i];
        const auto* got_name = reinterpret_cast<const unsigned char*>(records[i].info.name);
        if (got_name != cursor) {
            std::fprintf(stderr, "FAIL: %s: name pointer offset mismatch at piece %zu\n", name, i);
            ++g_failures;
            return;
        }
        if (piece.name.size() != 0 &&
            std::memcmp(got_name, piece.name.data(), piece.name.size()) != 0) {
            std::fprintf(stderr, "FAIL: %s: name bytes mismatch at piece %zu\n", name, i);
            ++g_failures;
            return;
        }
        if (got_name[piece.name.size()] != 0) {
            std::fprintf(stderr, "FAIL: %s: name not NUL-terminated at piece %zu\n", name, i);
            ++g_failures;
            return;
        }
        cursor += piece.name.size() + 1;
        expect_size(name, records[i].info.size, piece.bytes.size(), "info.size to match the payload");
        if (records[i].data != cursor) {
            std::fprintf(stderr, "FAIL: %s: payload pointer offset mismatch at piece %zu\n", name, i);
            ++g_failures;
            return;
        }
        if (!piece.bytes.empty() &&
            std::memcmp(records[i].data, piece.bytes.data(), piece.bytes.size()) != 0) {
            std::fprintf(stderr, "FAIL: %s: payload bytes mismatch at piece %zu\n", name, i);
            ++g_failures;
            return;
        }
        cursor += piece.bytes.size();
    }
    expect_size(name, static_cast<std::size_t>(cursor - dest), needed,
                "end cursor to equal bytes_needed");
}

bool write_empty()
{
    const char* name = "write_empty";
    std::vector<unsigned char> raw(16, 0xA5);
    x2w_save_pack::write({}, raw.data());
    for (std::size_t i = 0; i < raw.size(); ++i)
        expect_true(name, raw[i] == 0xA5, "an empty write to leave the buffer untouched");
    x2w_save_pack::write({}, nullptr);
    check_vector_ok(name, {}, 0);
    return true;
}

bool write_single_empty_name_zero_payload()
{
    verify_write("write_single_empty_name_zero_payload", {{"", {}}});
    return true;
}

bool write_single_binary_payload()
{
    verify_write("write_single_binary_payload", {{"slot0", {0x00, 0x01, 0x00, 0xFE, 0xFF}}});
    return true;
}

bool write_multi_piece()
{
    verify_write("write_multi_piece", {
        {"profile", {'o', 'k'}},
        {"empty_data", {}},
        {"", {0x42}},
    });
    return true;
}

bool write_name_embedded_nul()
{
    verify_write("write_name_embedded_nul", {
        {std::string("a\0b", 3), {0x00, 0xff}},
        {"x", {}},
    });
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"layout_blob", layout_blob},
    {"layout_blob_info", layout_blob_info},
    {"sizes_empty_null", sizes_empty_null},
    {"sizes_empty_pointer", sizes_empty_pointer},
    {"sizes_exact_formula", sizes_exact_formula},
    {"sizes_count_overflow", sizes_count_overflow},
    {"sizes_null_nonzero", sizes_null_nonzero},
    {"sizes_data_u32_max_accepted", sizes_data_u32_max_accepted},
    {"sizes_data_u32_plus_one_refused", sizes_data_u32_plus_one_refused},
    {"sizes_name_boundary_rejected", sizes_name_boundary_rejected},
    {"sizes_name_boundary_exact_fit", sizes_name_boundary_exact_fit},
    {"sizes_extra_overflow_by_one", sizes_extra_overflow_by_one},
    {"sizes_data_size_max_refused", sizes_data_size_max_refused},
    {"sizes_multi_piece_cumulative_overflow", sizes_multi_piece_cumulative_overflow},
    {"sizes_vector_empty", sizes_vector_empty},
    {"sizes_vector_exact_formula", sizes_vector_exact_formula},
    {"sizes_vector_matches_piece_sizes", sizes_vector_matches_piece_sizes},
    {"write_empty", write_empty},
    {"write_single_empty_name_zero_payload", write_single_empty_name_zero_payload},
    {"write_single_binary_payload", write_single_binary_payload},
    {"write_multi_piece", write_multi_piece},
    {"write_name_embedded_nul", write_name_embedded_nul},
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
        std::fprintf(stderr, "FAIL: usage: save_blob_pack_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: save_blob_pack_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: save_blob_pack_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: save_blob_pack_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
