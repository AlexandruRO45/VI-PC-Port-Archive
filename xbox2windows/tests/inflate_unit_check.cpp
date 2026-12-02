// Portable C++17 unit, boundary, and header-mutation tests for
// x2w_inflate in src/startup_stubs/inflate.h (Refs #1149).
//
// The header is a small zlib (RFC 1950) / deflate (RFC 1951)
// decoder: a bit reader (bits), canonical Huffman construction
// (construct) and decoding (decode), a match copier (copy_match),
// stored / fixed / dynamic block decoders, Adler-32, and the
// zlib framing in inflate_zlib_ex / inflate_zlib. The check is
// pure in-memory: streams are byte arrays below (several were
// produced with CPython's zlib and cross-checked against it in
// development, and the hand-built dynamic block in dynamic_rle
// uses all three code-length repeat symbols 16, 17 and 18), and
// no temp files are used. It compiles and runs with any C++17
// compiler.
//
// Usage: inflate_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently.
#include "startup_stubs/inflate.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using x2w_inflate::Huffman;
using x2w_inflate::InflateStatus;
using x2w_inflate::Stream;
using x2w_inflate::adler32;
using x2w_inflate::bits;
using x2w_inflate::construct;
using x2w_inflate::copy_match;
using x2w_inflate::decode;
using x2w_inflate::inflate_raw;
using x2w_inflate::inflate_zlib;
using x2w_inflate::inflate_zlib_ex;
using x2w_inflate::make_fixed_tables;
using x2w_inflate::stored;

int g_failures = 0;

// Lambda-visible constants are static constexpr, never captured
// (MSVC /W4-safe): the cases below use plain functions, not lambdas.
static constexpr std::uint32_t kAdler123456789 = 0x091E01DEu;
static constexpr std::uint32_t kAdlerEmpty = 1u;
static constexpr std::uint32_t kAdlerA = 0x00620062u;
static constexpr std::uint32_t kAdlerPattern5552 = 0xB799CADFu;
static constexpr std::uint32_t kAdlerPattern5553 = 0x8358CBB0u;
static constexpr std::uint32_t kAdlerPattern11104 = 0xA1E296CCu;
static constexpr std::uint32_t kAdlerPattern6000 = 0x12A2AB8Eu;
static constexpr std::uint32_t kAdlerA5552 = 0x47333829u;
static constexpr std::uint32_t kAdlerA5553 = 0x7FBD388Au;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_u32(const char* name, std::uint32_t got, std::uint32_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got 0x%08x, expected 0x%08x\n", name, what, got, expected);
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

void expect_bytes(const char* name, const unsigned char* got, const unsigned char* expected,
                  std::size_t size, const char* what)
{
    if (std::memcmp(got, expected, size) != 0) {
        std::size_t first = 0;
        while (first < size && got[first] == expected[first]) ++first;
        std::fprintf(stderr,
                     "FAIL: %s: %s: first mismatch at byte %zu of %zu (got 0x%02x, expected 0x%02x)\n",
                     name, what, first, size, got[first], expected[first]);
        ++g_failures;
    }
}

void expect_status(const char* name, InflateStatus got, InflateStatus expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got status %d, expected %d\n", name, what,
                     static_cast<int>(got), static_cast<int>(expected));
        ++g_failures;
    }
}

// The first deflate byte of a zlib stream: BFINAL is bit 0, BTYPE
// is bits 1..2, so (byte >> 1) & 3 is the block type.
void expect_block_type(const char* name, const std::uint8_t* stream, std::uint32_t type, const char* what)
{
    expect_u32(name, (static_cast<std::uint32_t>(stream[2]) >> 1) & 3, type, what);
}

bool raw_decode(const unsigned char* in, std::size_t in_size, unsigned char* out, std::size_t capacity,
                std::size_t& produced, Stream& stream_out)
{
    Stream s{in, in_size, 0, out, capacity};
    const bool ok = inflate_raw(s);
    produced = s.out_pos;
    stream_out = s;
    return ok;
}

bool raw_decode(const unsigned char* in, std::size_t in_size, unsigned char* out, std::size_t capacity,
                std::size_t& produced)
{
    Stream s;
    return raw_decode(in, in_size, out, capacity, produced, s);
}

bool zlib_decode(const std::uint8_t* in, std::size_t in_size, std::uint8_t* out, std::size_t capacity,
                 std::size_t& produced, InflateStatus& status)
{
    status = inflate_zlib_ex(in, in_size, out, capacity, produced);
    return status == InflateStatus::ok;
}

// ------------------------------------------------------------------ streams

// zlib, stored block: "Hello, stored!" (14 bytes).
static const std::uint8_t kStoredZlib[] = {
    0x78, 0x01, 0x01, 0x0e, 0x00, 0xf1, 0xff, 0x48, 0x65, 0x6c, 0x6c, 0x6f, 0x2c,
    0x20, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x64, 0x21, 0x25, 0x9d, 0x04, 0xf3,
};
static const unsigned char kStoredExpected[] = {'H', 'e', 'l', 'l', 'o', ',', ' ',
                                                's', 't', 'o', 'r', 'e', 'd', '!'};
// zlib, stored block, zero length, out may be nullptr.
static const std::uint8_t kStoredZeroZlib[] = {0x78, 0x01, 0x01, 0x00, 0x00, 0xff, 0xff,
                                               0x00, 0x00, 0x00, 0x01};
// zlib, fixed block, literals only: "abcdefghij" (10 bytes).
static const std::uint8_t kFixedLitZlib[] = {
    0x78, 0x01, 0x4b, 0x4c, 0x4a, 0x4e, 0x49, 0x4d, 0x4b, 0xcf, 0xc8, 0xcc, 0x02, 0x00, 0x15, 0x86, 0x03, 0xf8,
};
static const unsigned char kFixedLitExpected[] = {'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j'};
// zlib, fixed block, "ABCD" * 5 (20 bytes) via a match at distance 4.
static const std::uint8_t kFixedMatchZlib[] = {
    0x78, 0x9c, 0x73, 0x74, 0x72, 0x76, 0x71, 0x44, 0xc3, 0x00, 0x36, 0x88, 0x05, 0x33,
};
static const unsigned char kFixedMatchExpected[] = {
    'A', 'B', 'C', 'D', 'A', 'B', 'C', 'D', 'A', 'B', 'C', 'D', 'A', 'B', 'C', 'D', 'A', 'B', 'C', 'D',
};
// Bare deflate, one final fixed block: 'A', then a length-20 match
// at distance 1 -> 21 'A's. The 32 trailing zero bytes are past
// the end of block and are ignored; they let the fast loop in
// codes() run (it needs 8 input bytes and 258 output bytes).
static const unsigned char kDist1Raw[] = {
    0x73, 0xc4, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
};
// Bare deflate, one final fixed block: "abcdefgh", then a
// length-16 match at distance 8 -> "abcdefgh" * 3 (24 bytes).
static const unsigned char kDist8Raw[] = {0x4b, 0x4c, 0x4a, 0x4e, 0x49, 0x4d, 0x4b,
                                          0xcf, 0x40, 0xa7, 0x01};
// Bare deflate, one final fixed block: "abc", then a length-9
// match at distance 3 -> "abc" * 4 (12 bytes).
static const unsigned char kDist3Raw[] = {0x4b, 0x4c, 0x4a, 0x86, 0x23, 0x00};
// Bare deflate, one final fixed block: "ABCD", then a length-3
// match at distance 5, one byte before the output: rejected with
// only the four literals decoded.
static const unsigned char kDist5Raw[] = {0x73, 0x74, 0x72, 0x76, 0x01, 0x12, 0x00};
// Hand-built dynamic block (raw deflate, 17 bytes) decoding to
// "ABABA". Literal/length code lengths are 65..69: 3, 256: 2,
// 257: 3; distance codes 0 and 1 are 1 bit each. The code-length
// sequence uses all three repeat symbols: 18 repeats zero 65
// times, 16 repeats the previous length 3 four times, 17 repeats
// zero 5 times, and 18 repeats zero 138 and 43 times. Data: 'A',
// 'B', length 3 at distance 2, end of block.
static const unsigned char kDynamicRleRaw[] = {
    0x0d, 0xc1, 0x37, 0x01, 0x00, 0x00, 0x00, 0xc3, 0x20, 0x6d, 0x5d, 0x97, 0x7f, 0x41, 0x29, 0xc8, 0x0f,
};
static const std::uint8_t kDynamicRleZlib[] = {
    0x78, 0x01, 0x0d, 0xc1, 0x37, 0x01, 0x00, 0x00, 0x00, 0xc3, 0x20, 0x6d, 0x5d, 0x97, 0x7f, 0x41,
    0x29, 0xc8, 0x0f, 0x03, 0xda, 0x01, 0x48,
};
static const unsigned char kDynamicRleExpected[] = {'A', 'B', 'A', 'B', 'A'};
// zlib, dynamic block: "the quick brown fox jumps over the lazy
// dog" repeated 200 times joined by spaces (8799 bytes). The
// expected output is built in the case from the same phrase, so
// the stream is the only large literal in the file.
static const std::uint8_t kDynamicWordsZlib[] = {
    0x78, 0xda, 0xed, 0xca, 0xd9, 0x11, 0x82, 0x40, 0x10, 0x40, 0xc1, 0x54, 0x26, 0x35, 0x41, 0x0e,
    0x51, 0x19, 0xc0, 0x5d, 0x3c, 0xa2, 0xd7, 0x32, 0x0d, 0xfa, 0xf3, 0xd5, 0xeb, 0x32, 0x76, 0xb1,
    0xd6, 0x4b, 0x7b, 0x8d, 0x66, 0xcb, 0xe7, 0x1c, 0x7d, 0xbe, 0x62, 0xaa, 0xf7, 0xe5, 0x11, 0xb9,
    0x77, 0x5b, 0x94, 0xdf, 0xbe, 0x9d, 0x3e, 0xef, 0x38, 0xe7, 0xf0, 0x0f, 0x96, 0x65, 0x59, 0x96,
    0x65, 0x59, 0x96, 0x65, 0x59, 0x96, 0x65, 0x59, 0x96, 0x65, 0x59, 0x96, 0x65, 0x59, 0x96, 0x65,
    0x59, 0x96, 0x65, 0x59, 0xf6, 0x50, 0xf6, 0x0b, 0x9a, 0xbc, 0x94, 0x1d,
};
static constexpr std::size_t kDynamicWordsSize = 8799;
// Hand-built dynamic blocks that must be refused (raw deflate).
// sym 16 as the first code-length symbol (index 0 has no previous
// length to repeat).
static const unsigned char kDynErrSym16Raw[] = {0x05, 0x00, 0x12, 0x00};
// Code-length repeats fill 200 entries, then a repeat of 138
// would run past nlen + ndist (200 + 138 > 258).
static const unsigned char kDynErrRepeatRaw[] = {0x05, 0x00, 0x90, 0xe0, 0xff, 0xec, 0x1f};
// Every literal/length code length is zero, so there is no code
// for the end-of-block symbol 256.
static const unsigned char kDynErrNoEobRaw[] = {0x05, 0x00, 0x90, 0xe0, 0x7f, 0x1b};
// Bare deflate, two fixed blocks: BFINAL=0 "AB" (with its end of
// block), then BFINAL=1 "CD" -> "ABCD".
static const unsigned char kMultiBlockRaw[] = {0x72, 0x74, 0x02, 0xcc, 0xd9, 0x05, 0x00};
static const std::uint8_t kMultiBlockZlib[] = {0x78, 0x01, 0x72, 0x74, 0x02, 0xcc, 0xd9, 0x05, 0x00,
                                               0x02, 0x98, 0x01, 0x0b};
// zlib with a sync flush between blocks: "hello " then
// "world hello world" (23 bytes).
static const std::uint8_t kSyncFlushZlib[] = {
    0x78, 0x9c, 0xca, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff,
    0x2b, 0xcf, 0x2f, 0xca, 0x49, 0x51, 0xc8, 0x40, 0xb0, 0x01, 0x69, 0xe7, 0x08, 0xd9,
};
static const unsigned char kSyncFlushExpected[] = {'h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd',
                                                   ' ', 'h', 'e', 'l', 'l', 'o', ' ', 'w', 'o', 'r', 'l', 'd'};
// Invalid zlib headers (from the status probe's controls).
static const std::uint8_t kBadCmf[] = {0x79, 0x9c, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
static const std::uint8_t kBadFcheck[] = {0x78, 0x9d, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
static const std::uint8_t kFdictSet[] = {0x78, 0xbb, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01};
static const std::uint8_t kTooShort[] = {0x78, 0x9c, 0x03, 0x00, 0x00};
// Invalid dynamic header: HLIT=31, so nlen=288 > 286.
static const std::uint8_t kBadDynHuffman[] = {0x78, 0x9c, 0xfd, 0x00, 0x00, 0x00, 0x00, 0x01};
// Reserved block type 3: BFINAL=1, BTYPE=11.
static const std::uint8_t kReservedZlib[] = {0x78, 0x9c, 0x07, 0x00, 0x00, 0x00, 0x00, 0x01};
static const unsigned char kReservedRaw[] = {0x07, 0x00, 0x00, 0x00, 0x00, 0x01};

// Wrap a raw deflate stream as zlib (header 0x78 0x01, Adler-32
// of the empty output) so inflate_zlib_ex can classify a deflate
// refusal as corrupt_stream.
void zlib_wrap_empty(std::vector<std::uint8_t>& out, const unsigned char* raw, std::size_t raw_size)
{
    out.clear();
    out.push_back(0x78);
    out.push_back(0x01);
    for (std::size_t i = 0; i < raw_size; ++i) out.push_back(raw[i]);
    out.push_back(0x00);
    out.push_back(0x00);
    out.push_back(0x00);
    out.push_back(0x01);
}

// Most corrupt streams produce nothing, but a stream whose
// deflate data decoded fine and only its Adler-32 trailer is
// short reports the decoded size in out_size before the trailer
// check: pass that size in produced for those cases.
void expect_zlib_corrupt(const char* name, const std::uint8_t* in, std::size_t in_size, const char* what,
                         std::size_t produced = 0)
{
    std::vector<std::uint8_t> out(64, 0xDD);
    std::size_t got = 999;
    InflateStatus status = InflateStatus::ok;
    expect_true(name, !zlib_decode(in, in_size, out.data(), out.size(), got, status),
                "a corrupt stream to be rejected");
    expect_status(name, status, InflateStatus::corrupt_stream, what);
    expect_size(name, got, produced, "a corrupt stream to report its produced size");
}

// ---------------------------------------------------------------------- bits

bool bits()
{
    const char* name = "bits";
    // 0x12, 0x34 LSB-first: low 4 bits of 0x12 are 2, the next 8
    // bits straddle the byte boundary (0x41), the last 4 are 3.
    static const unsigned char in[] = {0x12, 0x34};
    Stream s{in, sizeof(in), 0, nullptr, 0};
    expect_u32(name, bits(s, 4), 2, "bits(4) of 0x12 to be 2");
    expect_u32(name, bits(s, 8), 0x41, "bits(8) across the byte boundary to be 0x41");
    expect_u32(name, bits(s, 4), 3, "the last bits(4) to be 3");
    expect_true(name, !s.failed, "a full read to leave failed clear");
    expect_size(name, s.in_pos, 2, "a full read to consume both input bytes");
    // Single-bit reads, LSB first: 0xB2 is 10110010, so the first
    // bit is 0 and the next three bits (1, 0, 0) read as 1.
    static const unsigned char one[] = {0xB2, 0x01};
    Stream t{one, sizeof(one), 0, nullptr, 0};
    expect_u32(name, bits(t, 1), 0, "bits(1) of 0xB2 to be 0");
    expect_u32(name, bits(t, 3), 1, "bits(3) of 0xB2 after one bit to be 1");
    // EOF: asking for 9 bits from one 0xFF byte sets failed and
    // returns 0; asking for 8 bits from an empty stream does too.
    static const unsigned char short_in[] = {0xFF};
    Stream u{short_in, sizeof(short_in), 0, nullptr, 0};
    expect_u32(name, bits(u, 9), 0, "bits(9) past one byte to return 0");
    expect_true(name, u.failed, "bits(9) past one byte to set failed");
    static const unsigned char empty_in[] = {0x00};
    Stream v{empty_in, 0, 0, nullptr, 0};
    expect_u32(name, bits(v, 8), 0, "bits(8) from an empty stream to return 0");
    expect_true(name, v.failed, "bits(8) from an empty stream to set failed");
    return true;
}

// ------------------------------------------------------------------ construct

bool construct()
{
    const char* name = "construct";
    // Lengths {1, 2, 2}: symbol 0 has code 0, symbols 1 and 2
    // have codes 10 and 11. The bit stream 0, 1, 0, 1, 1, 0
    // (byte 0x1A) decodes as 0, 1, 2, 0.
    static const std::uint8_t lengths[] = {1, 2, 2};
    Huffman h{};
    expect_true(name, construct(h, lengths, 3), "lengths {1, 2, 2} to construct");
    expect_u32(name, h.count[1], 1, "count[1] to be 1");
    expect_u32(name, h.count[2], 2, "count[2] to be 2");
    expect_u32(name, h.symbol[0], 0, "symbol[0] to be 0");
    expect_u32(name, h.symbol[1], 1, "symbol[1] to be 1");
    expect_u32(name, h.symbol[2], 2, "symbol[2] to be 2");
    static const unsigned char in[] = {0x1A, 0x00};
    Stream s{in, sizeof(in), 0, nullptr, 0};
    expect_true(name, decode(s, h) == 0, "decode to return 0 first");
    expect_true(name, decode(s, h) == 1, "decode to return 1 second");
    expect_true(name, decode(s, h) == 2, "decode to return 2 third");
    expect_true(name, decode(s, h) == 0, "decode to return 0 fourth");
    expect_true(name, !s.failed, "decoding four symbols to leave failed clear");
    // A single 1-bit code is incomplete but not over-subscribed:
    // construct accepts it.
    static const std::uint8_t single[] = {1, 0, 0};
    Huffman h_single{};
    expect_true(name, construct(h_single, single, 3), "a single 1-bit code to construct");
    // All-zero lengths are incomplete too, and also accepted.
    static const std::uint8_t zero[] = {0, 0, 0};
    Huffman h_zero{};
    expect_true(name, construct(h_zero, zero, 3), "all-zero lengths to construct");
    // Over-subscribed sets are rejected: three 1-bit codes, and
    // five 2-bit codes (Kraft sum 5/4).
    static const std::uint8_t over1[] = {1, 1, 1};
    Huffman h_over{};
    expect_true(name, !construct(h_over, over1, 3), "lengths {1, 1, 1} to be rejected");
    static const std::uint8_t over2[] = {2, 2, 2, 2, 2};
    Huffman h_over2{};
    expect_true(name, !construct(h_over2, over2, 5), "five 2-bit codes to be rejected");
    return true;
}

// ---------------------------------------------------------------- copy_match

bool copy_match()
{
    const char* name = "copy_match";
    // distance == 1: memset branch, 20 copies of 'A'.
    {
        unsigned char out[32];
        std::memset(out, 0xAA, sizeof(out));
        out[0] = 'A';
        copy_match(out + 1, 1, 20);
        for (std::size_t i = 0; i <= 20; ++i)
            expect_true(name, out[i] == 'A', "distance 1 to fill with 'A'");
        expect_true(name, out[21] == 0xAA, "distance 1 to stop after 20 bytes");
    }
    // distance >= 8 and length >= 8: chunked copy, including the
    // exact length-8 tail copy.
    {
        unsigned char out[32];
        std::memset(out, 0xAA, sizeof(out));
        std::memcpy(out, "abcdefgh", 8);
        copy_match(out + 8, 8, 16);
        static const unsigned char expected[] = {'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
                                                 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
                                                 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'};
        expect_bytes(name, out, expected, 24, "distance 8 length 16 to repeat twice");
        expect_true(name, out[24] == 0xAA, "distance 8 to stop after 16 bytes");
        std::memset(out, 0xAA, sizeof(out));
        std::memcpy(out, "abcdefgh", 8);
        copy_match(out + 8, 8, 8);
        expect_bytes(name, out, expected, 16, "distance 8 length 8 to copy one chunk");
    }
    // 2 <= distance < 8: overlapping periodic copy, one byte at a
    // time, including distance 7.
    {
        unsigned char out[32];
        std::memset(out, 0xAA, sizeof(out));
        std::memcpy(out, "abc", 3);
        copy_match(out + 3, 3, 9);
        static const unsigned char expected[] = {'a', 'b', 'c', 'a', 'b', 'c',
                                                 'a', 'b', 'c', 'a', 'b', 'c'};
        expect_bytes(name, out, expected, 12, "distance 3 length 9 to repeat 'abc'");
        expect_true(name, out[12] == 0xAA, "distance 3 to stop after 9 bytes");
        std::memset(out, 0xAA, sizeof(out));
        std::memcpy(out, "abcdefg", 7);
        copy_match(out + 7, 7, 10);
        static const unsigned char expected7[] = {'a', 'b', 'c', 'd', 'e', 'f', 'g',
                                                  'a', 'b', 'c', 'd', 'e', 'f', 'g', 'a', 'b', 'c'};
        expect_bytes(name, out, expected7, 17, "distance 7 length 10 to repeat 'abcdefg'");
    }
    // The same three shapes through codes(): the fast loop runs
    // on the distance-1 stream (32 trailing bytes, 4096 capacity)
    // and on the distance-8 stream (11 input bytes, 4096 capacity).
    {
        unsigned char out[4096];
        std::memset(out, 0xAA, sizeof(out));
        std::size_t produced = 999;
        expect_true(name, raw_decode(kDist1Raw, sizeof(kDist1Raw), out, 4096, produced),
                    "distance 1 through codes() with room to spare to decode");
        expect_size(name, produced, 21, "distance 1 through codes() to produce 21 bytes");
        for (std::size_t i = 0; i < 21; ++i)
            expect_true(name, out[i] == 'A', "distance 1 through codes() to fill with 'A'");
        std::memset(out, 0xAA, sizeof(out));
        produced = 999;
        expect_true(name, raw_decode(kDist8Raw, sizeof(kDist8Raw), out, 4096, produced),
                    "distance 8 through codes() with room to spare to decode");
        expect_size(name, produced, 24, "distance 8 through codes() to produce 24 bytes");
        static const unsigned char expected[] = {'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
                                                 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h',
                                                 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'};
        expect_bytes(name, out, expected, 24, "distance 8 through codes() to repeat twice");
        std::memset(out, 0xAA, sizeof(out));
        produced = 999;
        expect_true(name, raw_decode(kDist3Raw, sizeof(kDist3Raw), out, sizeof(out), produced),
                    "distance 3 through codes() to decode");
        expect_size(name, produced, 12, "distance 3 through codes() to produce 12 bytes");
        static const unsigned char expected3[] = {'a', 'b', 'c', 'a', 'b', 'c',
                                                  'a', 'b', 'c', 'a', 'b', 'c'};
        expect_bytes(name, out, expected3, 12, "distance 3 through codes() to repeat 'abc'");
    }
    // distance > out_pos: the match at distance 5 after "ABCD"
    // is refused before it copies anything.
    {
        unsigned char out[64];
        std::memset(out, 0xAA, sizeof(out));
        std::size_t produced = 999;
        Stream stream{};
        expect_true(name, !raw_decode(kDist5Raw, sizeof(kDist5Raw), out, sizeof(out), produced, stream),
                    "distance 5 after four literals to be refused");
        expect_size(name, produced, 4, "distance 5 to decode only the four literals");
        static const unsigned char expected[] = {'A', 'B', 'C', 'D'};
        expect_bytes(name, out, expected, 4, "distance 5 to keep the four literals");
        expect_true(name, out[4] == 0xAA, "distance 5 to copy nothing past the literals");
    }
    return true;
}

// -------------------------------------------------------------------- stored

bool stored()
{
    const char* name = "stored";
    // Zero length with out == nullptr: stored() must not touch
    // the output at all.
    {
        static const unsigned char in[] = {0x00, 0x00, 0xff, 0xff};
        Stream s{in, sizeof(in), 0, nullptr, 0};
        expect_true(name, stored(s), "a zero-length stored block with out == nullptr to decode");
        expect_size(name, s.out_pos, 0, "a zero-length stored block to produce nothing");
        expect_size(name, s.in_pos, 4, "a zero-length stored block to consume its length fields");
        expect_true(name, !s.overflow, "a zero-length stored block to leave overflow clear");
    }
    // Zero length through the zlib wrapper, also with out == nullptr.
    {
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::corrupt_stream;
        expect_true(name,
                    zlib_decode(kStoredZeroZlib, sizeof(kStoredZeroZlib), nullptr, 0, produced, status),
                    "a zero-length stored zlib stream with out == nullptr to decode");
        expect_status(name, status, InflateStatus::ok, "a zero-length stored zlib stream to be ok");
        expect_size(name, produced, 0, "a zero-length stored zlib stream to produce nothing");
    }
    // Valid payload, direct.
    {
        static const unsigned char in[] = {0x05, 0x00, 0xfa, 0xff, 'h', 'e', 'l', 'l', 'o'};
        unsigned char out[8];
        std::memset(out, 0xAA, sizeof(out));
        Stream s{in, sizeof(in), 0, out, 5};
        expect_true(name, stored(s), "a valid stored block to decode");
        static const unsigned char expected[] = {'h', 'e', 'l', 'l', 'o'};
        expect_bytes(name, out, expected, 5, "a valid stored block to copy its payload");
        expect_size(name, s.out_pos, 5, "a valid stored block to produce 5 bytes");
        expect_size(name, s.in_pos, 9, "a valid stored block to consume its length fields and payload");
        expect_true(name, out[5] == 0xAA, "a valid stored block to stop after 5 bytes");
    }
    // Valid payload through the zlib wrapper, block type 0.
    {
        expect_block_type(name, kStoredZlib, 0, "the stored stream to be block type 0");
        std::vector<std::uint8_t> out(sizeof(kStoredExpected), 0);
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::corrupt_stream;
        expect_true(name,
                    zlib_decode(kStoredZlib, sizeof(kStoredZlib), out.data(), out.size(), produced, status),
                    "the stored zlib stream to decode");
        expect_status(name, status, InflateStatus::ok, "the stored zlib stream to be ok");
        expect_size(name, produced, sizeof(kStoredExpected), "the stored zlib stream to produce 14 bytes");
        expect_bytes(name, out.data(), kStoredExpected, sizeof(kStoredExpected),
                     "the stored zlib stream to decode 'Hello, stored!'");
    }
    // Bad LEN ^ NLEN: 5 ^ 0x0000 is not 0xFFFF.
    {
        static const unsigned char in[] = {0x05, 0x00, 0x00, 0x00, 'h', 'e', 'l', 'l', 'o'};
        unsigned char out[8];
        std::memset(out, 0xAA, sizeof(out));
        Stream s{in, sizeof(in), 0, out, sizeof(out)};
        expect_true(name, !stored(s), "a stored block with LEN ^ NLEN != 0xFFFF to be refused");
        expect_size(name, s.out_pos, 0, "a stored block with a bad NLEN to produce nothing");
        expect_true(name, out[0] == 0xAA, "a stored block with a bad NLEN to copy nothing");
    }
    // Truncated input: fewer than 4 length bytes, and a length
    // field that promises more payload than the input holds.
    {
        static const unsigned char short_in[] = {0x05, 0x00};
        unsigned char out[8];
        Stream s{short_in, sizeof(short_in), 0, out, sizeof(out)};
        expect_true(name, !stored(s), "a stored block with only 2 length bytes to be refused");
        static const unsigned char cut_in[] = {0x0a, 0x00, 0xf5, 0xff, 'a', 'b', 'c'};
        Stream t{cut_in, sizeof(cut_in), 0, out, sizeof(out)};
        expect_true(name, !stored(t), "a stored block promising 10 bytes with 3 present to be refused");
        expect_size(name, t.out_pos, 0, "a truncated stored block to produce nothing");
    }
    // Insufficient output: the payload is present but does not
    // fit, so overflow is set.
    {
        static const unsigned char in[] = {0x05, 0x00, 0xfa, 0xff, 'h', 'e', 'l', 'l', 'o'};
        unsigned char out[3];
        std::memset(out, 0xAA, sizeof(out));
        Stream s{in, sizeof(in), 0, out, sizeof(out)};
        expect_true(name, !stored(s), "a stored block that does not fit to be refused");
        expect_true(name, s.overflow, "a stored block that does not fit to set overflow");
        expect_size(name, s.out_pos, 0, "a stored block that does not fit to produce nothing");
    }
    // Reserved block type 3: inflate_raw refuses it, and the
    // zlib wrapper classifies it as corrupt_stream.
    {
        unsigned char out[64];
        std::size_t produced = 999;
        expect_true(name, !raw_decode(kReservedRaw, sizeof(kReservedRaw), out, sizeof(out), produced),
                    "block type 3 to be refused by inflate_raw");
        expect_zlib_corrupt(name, kReservedZlib, sizeof(kReservedZlib),
                            "block type 3 to be corrupt_stream");
    }
    return true;
}

// --------------------------------------------------------------------- fixed

bool fixed()
{
    const char* name = "fixed";
    expect_block_type(name, kFixedLitZlib, 1, "the fixed literal stream to be block type 1");
    // Literals only, slow path only (exact capacity 10, so the
    // fast loop's 258-byte margin never holds) and fast path
    // (4096 capacity, so the fast loop runs): same output.
    for (std::size_t capacity = 10; capacity <= 4096; capacity = capacity == 10 ? 4096 : 4097) {
        std::vector<std::uint8_t> out(capacity, 0);
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::corrupt_stream;
        expect_true(name,
                    zlib_decode(kFixedLitZlib, sizeof(kFixedLitZlib), out.data(), capacity, produced, status),
                    "the fixed literal stream to decode");
        expect_status(name, status, InflateStatus::ok, "the fixed literal stream to be ok");
        expect_size(name, produced, sizeof(kFixedLitExpected),
                    "the fixed literal stream to produce 10 bytes");
        expect_bytes(name, out.data(), kFixedLitExpected, sizeof(kFixedLitExpected),
                     "the fixed literal stream to decode 'abcdefghij'");
    }
    // A match at distance 4, slow and fast, same output.
    for (std::size_t capacity = 20; capacity <= 4096; capacity = capacity == 20 ? 4096 : 4097) {
        std::vector<std::uint8_t> out(capacity, 0);
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::corrupt_stream;
        expect_true(name,
                    zlib_decode(kFixedMatchZlib, sizeof(kFixedMatchZlib), out.data(), capacity, produced, status),
                    "the fixed match stream to decode");
        expect_status(name, status, InflateStatus::ok, "the fixed match stream to be ok");
        expect_size(name, produced, sizeof(kFixedMatchExpected),
                    "the fixed match stream to produce 20 bytes");
        expect_bytes(name, out.data(), kFixedMatchExpected, sizeof(kFixedMatchExpected),
                     "the fixed match stream to decode 'ABCD' * 5");
    }
    // The fixed tables themselves: 144 eight-bit, 112 nine-bit,
    // 24 seven-bit and 8 eight-bit literal codes; 30 five-bit
    // distance codes. Decoding the first symbol of the fixed
    // literal stream gives 'a'.
    {
        const auto tables = make_fixed_tables();
        expect_u32(name, tables.lencode.count[7], 24, "fixed literal count[7] to be 24");
        expect_u32(name, tables.lencode.count[8], 152, "fixed literal count[8] to be 152");
        expect_u32(name, tables.lencode.count[9], 112, "fixed literal count[9] to be 112");
        expect_u32(name, tables.distcode.count[5], 30, "fixed distance count[5] to be 30");
        static const unsigned char raw[] = {0x4b, 0x4c, 0x4a, 0x4e, 0x49, 0x4d, 0x4b,
                                            0xcf, 0xc8, 0xcc, 0x02, 0x00};
        Stream s{raw, sizeof(raw), 0, nullptr, 0};
        expect_u32(name, bits(s, 1), 1, "the fixed block to be final");
        expect_u32(name, bits(s, 2), 1, "the fixed block to be block type 1");
        expect_true(name, decode(s, tables.lencode) == 'a',
                    "decode on the fixed tables to return 'a' first");
        expect_true(name, decode(s, tables.lencode) == 'b',
                    "decode on the fixed tables to return 'b' second");
    }
    return true;
}

// ------------------------------------------------------------------- dynamic

bool dynamic()
{
    const char* name = "dynamic";
    expect_block_type(name, kDynamicWordsZlib, 2, "the dynamic stream to be block type 2");
    // The expected output is the phrase repeated 200 times,
    // joined by single spaces (8799 bytes).
    static const char phrase[] = "the quick brown fox jumps over the lazy dog";
    std::vector<unsigned char> expected;
    expected.reserve(kDynamicWordsSize);
    for (int i = 0; i < 200; ++i) {
        if (i != 0) expected.push_back(' ');
        for (std::size_t j = 0; phrase[j] != '\0'; ++j) expected.push_back(static_cast<unsigned char>(phrase[j]));
    }
    expect_size(name, expected.size(), kDynamicWordsSize, "the dynamic expected output to be 8799 bytes");
    std::vector<std::uint8_t> out(kDynamicWordsSize, 0);
    std::size_t produced = 999;
    InflateStatus status = InflateStatus::corrupt_stream;
    expect_true(name,
                zlib_decode(kDynamicWordsZlib, sizeof(kDynamicWordsZlib), out.data(), out.size(), produced,
                            status),
                "the dynamic stream to decode");
    expect_status(name, status, InflateStatus::ok, "the dynamic stream to be ok");
    expect_size(name, produced, kDynamicWordsSize, "the dynamic stream to produce 8799 bytes");
    expect_bytes(name, out.data(), expected.data(), expected.size(),
                 "the dynamic stream to decode the repeated phrase");
    return true;
}

// --------------------------------------------------------------- dynamic_rle

bool dynamic_rle()
{
    const char* name = "dynamic_rle";
    expect_block_type(name, kDynamicRleZlib, 2, "the dynamic RLE stream to be block type 2");
    // Slow path only (exact capacity 5) and fast path (4096
    // capacity): the same "ABABA" either way.
    for (std::size_t capacity = 5; capacity <= 4096; capacity = capacity == 5 ? 4096 : 4097) {
        std::vector<unsigned char> out(capacity, 0);
        std::size_t produced = 999;
        expect_true(name, raw_decode(kDynamicRleRaw, sizeof(kDynamicRleRaw), out.data(), capacity, produced),
                    "the dynamic RLE raw stream to decode");
        expect_size(name, produced, sizeof(kDynamicRleExpected),
                    "the dynamic RLE raw stream to produce 5 bytes");
        expect_bytes(name, out.data(), kDynamicRleExpected, sizeof(kDynamicRleExpected),
                     "the dynamic RLE raw stream to decode 'ABABA'");
        std::vector<std::uint8_t> zout(capacity, 0);
        produced = 999;
        InflateStatus status = InflateStatus::corrupt_stream;
        expect_true(name,
                    zlib_decode(kDynamicRleZlib, sizeof(kDynamicRleZlib), zout.data(), capacity, produced,
                                status),
                    "the dynamic RLE zlib stream to decode");
        expect_status(name, status, InflateStatus::ok, "the dynamic RLE zlib stream to be ok");
        expect_size(name, produced, sizeof(kDynamicRleExpected),
                    "the dynamic RLE zlib stream to produce 5 bytes");
        expect_bytes(name, zout.data(), kDynamicRleExpected, sizeof(kDynamicRleExpected),
                     "the dynamic RLE zlib stream to decode 'ABABA'");
    }
    return true;
}

// ------------------------------------------------------------ dynamic_errors

bool dynamic_errors()
{
    const char* name = "dynamic_errors";
    // Each hand-built block is refused by inflate_raw with no
    // output, and as corrupt_stream through the zlib wrapper.
    const unsigned char* raws[] = {kDynErrSym16Raw, kDynErrRepeatRaw, kDynErrNoEobRaw};
    const std::size_t raw_sizes[] = {sizeof(kDynErrSym16Raw), sizeof(kDynErrRepeatRaw),
                                     sizeof(kDynErrNoEobRaw)};
    const char* whats[] = {"symbol 16 at index 0", "a repeat past nlen + ndist",
                           "a missing end-of-block code"};
    for (std::size_t i = 0; i < 3; ++i) {
        unsigned char out[64];
        std::memset(out, 0xAA, sizeof(out));
        std::size_t produced = 999;
        expect_true(name, !raw_decode(raws[i], raw_sizes[i], out, sizeof(out), produced),
                    "a dynamic block to be refused");
        expect_size(name, produced, 0, "a refused dynamic block to produce nothing");
        expect_true(name, out[0] == 0xAA, "a refused dynamic block to write nothing");
        std::vector<std::uint8_t> wrapped;
        zlib_wrap_empty(wrapped, raws[i], raw_sizes[i]);
        expect_zlib_corrupt(name, wrapped.data(), wrapped.size(), whats[i]);
    }
    return true;
}

// ---------------------------------------------------------------- multi_block

bool multi_block()
{
    const char* name = "multi_block";
    // Two fixed blocks, BFINAL=0 then BFINAL=1, raw and zlib.
    {
        unsigned char out[64];
        std::size_t produced = 999;
        expect_true(name, raw_decode(kMultiBlockRaw, sizeof(kMultiBlockRaw), out, sizeof(out), produced),
                    "two fixed blocks to decode");
        expect_size(name, produced, 4, "two fixed blocks to produce 4 bytes");
        static const unsigned char expected[] = {'A', 'B', 'C', 'D'};
        expect_bytes(name, out, expected, 4, "two fixed blocks to decode 'ABCD'");
        std::vector<std::uint8_t> zout(64, 0);
        produced = 999;
        InflateStatus status = InflateStatus::corrupt_stream;
        expect_true(name,
                    zlib_decode(kMultiBlockZlib, sizeof(kMultiBlockZlib), zout.data(), zout.size(), produced,
                                status),
                    "two fixed blocks as zlib to decode");
        expect_status(name, status, InflateStatus::ok, "two fixed blocks as zlib to be ok");
        expect_size(name, produced, 4, "two fixed blocks as zlib to produce 4 bytes");
        expect_bytes(name, zout.data(), expected, 4, "two fixed blocks as zlib to decode 'ABCD'");
    }
    // A sync flush ends the first part with an empty stored
    // block; the second part copies from the first across it.
    {
        std::vector<std::uint8_t> out(sizeof(kSyncFlushExpected), 0);
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::corrupt_stream;
        expect_true(name,
                    zlib_decode(kSyncFlushZlib, sizeof(kSyncFlushZlib), out.data(), out.size(), produced,
                                status),
                    "a sync-flushed stream to decode");
        expect_status(name, status, InflateStatus::ok, "a sync-flushed stream to be ok");
        expect_size(name, produced, sizeof(kSyncFlushExpected),
                    "a sync-flushed stream to produce 23 bytes");
        expect_bytes(name, out.data(), kSyncFlushExpected, sizeof(kSyncFlushExpected),
                     "a sync-flushed stream to decode 'hello world hello world'");
    }
    return true;
}

// ------------------------------------------------------------------- adler32

bool adler32()
{
    const char* name = "adler32";
    static const unsigned char digits[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    expect_u32(name, adler32(digits, sizeof(digits)), kAdler123456789,
               "adler32(\"123456789\") to be 0x091E01DE");
    expect_u32(name, adler32(nullptr, 0), kAdlerEmpty, "adler32 of empty input to be 1");
    expect_u32(name, adler32(digits, 0), kAdlerEmpty, "adler32 of zero bytes to be 1");
    static const unsigned char one[] = {'a'};
    expect_u32(name, adler32(one, 1), kAdlerA, "adler32(\"a\") to be 0x00620062");
    // The 5552-byte chunk boundary: a and b are reduced modulo
    // 65521 after each chunk, so the values at 5552, 5553 and
    // 11104 (two chunks) pin the chunking and the modulus.
    std::vector<unsigned char> pattern(11104, 0);
    for (std::size_t i = 0; i < pattern.size(); ++i)
        pattern[i] = static_cast<unsigned char>((i * 7 + 1) % 256);
    expect_u32(name, adler32(pattern.data(), 5552), kAdlerPattern5552,
               "adler32 of 5552 patterned bytes to be 0xB799CADF");
    expect_u32(name, adler32(pattern.data(), 5553), kAdlerPattern5553,
               "adler32 of 5553 patterned bytes to be 0x8358CBB0");
    expect_u32(name, adler32(pattern.data(), 11104), kAdlerPattern11104,
               "adler32 of 11104 patterned bytes to be 0xA1E296CC");
    expect_u32(name, adler32(pattern.data(), 6000), kAdlerPattern6000,
               "adler32 of 6000 patterned bytes to be 0x12A2AB8E");
    std::vector<unsigned char> as(5553, 'a');
    expect_u32(name, adler32(as.data(), 5552), kAdlerA5552, "adler32 of 5552 'a's to be 0x47333829");
    expect_u32(name, adler32(as.data(), 5553), kAdlerA5553, "adler32 of 5553 'a's to be 0x7FBD388A");
    return true;
}

// ------------------------------------------------------------- corrupt_stream

bool corrupt_stream()
{
    const char* name = "corrupt_stream";
    // Null input, and an input shorter than the 6-byte minimum
    // (2-byte header + at least an empty deflate block + trailer).
    {
        std::vector<std::uint8_t> out(16, 0);
        std::size_t produced = 999;
        expect_status(name, inflate_zlib_ex(nullptr, 10, out.data(), out.size(), produced),
                      InflateStatus::corrupt_stream, "a null input to be corrupt_stream");
        expect_size(name, produced, 0, "a null input to produce nothing");
        expect_zlib_corrupt(name, kTooShort, sizeof(kTooShort), "a 5-byte input to be corrupt_stream");
        expect_zlib_corrupt(name, kFixedLitZlib, 0, "an empty input to be corrupt_stream");
    }
    // A null output with a positive capacity is corrupt too.
    {
        std::size_t produced = 999;
        expect_status(name,
                      inflate_zlib_ex(kFixedLitZlib, sizeof(kFixedLitZlib), nullptr, 16, produced),
                      InflateStatus::corrupt_stream, "a null output with capacity to be corrupt_stream");
        expect_size(name, produced, 0, "a null output with capacity to produce nothing");
    }
    // CM != 8, FCHECK % 31 != 0, and the FDICT flag (0x20).
    expect_zlib_corrupt(name, kBadCmf, sizeof(kBadCmf), "CM != 8 to be corrupt_stream");
    expect_zlib_corrupt(name, kBadFcheck, sizeof(kBadFcheck), "FCHECK % 31 != 0 to be corrupt_stream");
    expect_zlib_corrupt(name, kFdictSet, sizeof(kFdictSet), "the FDICT flag to be corrupt_stream");
    // A dynamic header with nlen > 286.
    expect_zlib_corrupt(name, kBadDynHuffman, sizeof(kBadDynHuffman),
                        "HLIT=31 (nlen 288) to be corrupt_stream");
    // Missing or short Adler-32 trailer: the fixed literal
    // stream with its last byte cut, with its deflate data cut,
    // and the zero-length stored stream with only 3 trailer
    // bytes left.
    expect_zlib_corrupt(name, kFixedLitZlib, sizeof(kFixedLitZlib) - 1,
                        "a missing Adler trailer byte to be corrupt_stream",
                        sizeof(kFixedLitExpected));
    expect_zlib_corrupt(name, kFixedLitZlib, sizeof(kFixedLitZlib) - 6,
                        "a truncated deflate stream to be corrupt_stream");
    expect_zlib_corrupt(name, kStoredZeroZlib, sizeof(kStoredZeroZlib) - 1,
                        "a short Adler trailer to be corrupt_stream");
    // A truncated stored block through the wrapper.
    expect_zlib_corrupt(name, kStoredZlib, sizeof(kStoredZlib) - 5,
                        "a truncated stored block to be corrupt_stream");
    return true;
}

// -------------------------------------------------------- insufficient_output

bool insufficient_output()
{
    const char* name = "insufficient_output";
    // One byte short, in each block kind, is insufficient_output
    // (not corrupt_stream and not bad_checksum).
    const std::uint8_t* streams[] = {kStoredZlib, kFixedLitZlib, kFixedMatchZlib, kDynamicWordsZlib};
    const std::size_t stream_sizes[] = {sizeof(kStoredZlib), sizeof(kFixedLitZlib), sizeof(kFixedMatchZlib),
                                        sizeof(kDynamicWordsZlib)};
    const std::size_t capacities[] = {sizeof(kStoredExpected) - 1, sizeof(kFixedLitExpected) - 1,
                                      sizeof(kFixedMatchExpected) - 1, kDynamicWordsSize - 1};
    const char* whats[] = {"a stored stream one byte short", "a fixed literal stream one byte short",
                           "a fixed match stream one byte short", "a dynamic stream one byte short"};
    for (std::size_t i = 0; i < 4; ++i) {
        std::vector<std::uint8_t> out(capacities[i] + 1, 0xCC);
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::ok;
        expect_true(name, !zlib_decode(streams[i], stream_sizes[i], out.data(), capacities[i], produced,
                                       status),
                    "a stream one byte short to be rejected");
        expect_status(name, status, InflateStatus::insufficient_output, whats[i]);
        expect_size(name, produced, 0, "an insufficient-output stream to report no produced size");
        expect_true(name, out[capacities[i]] == 0xCC, "an insufficient-output stream to write past nothing");
    }
    // The same for the wrapper: it returns false with produced 0.
    {
        std::vector<std::uint8_t> out(sizeof(kFixedMatchExpected), 0xCC);
        std::size_t produced = 999;
        expect_true(name,
                    !inflate_zlib(kFixedMatchZlib, sizeof(kFixedMatchZlib), out.data(),
                                  sizeof(kFixedMatchExpected) - 1, &produced),
                    "the wrapper on a short stream to return false");
        expect_size(name, produced, 0, "the wrapper on a short stream to produce nothing");
    }
    // Through inflate_raw the overflow flag is set.
    {
        unsigned char out[9];
        std::size_t produced = 999;
        Stream stream{};
        expect_true(name,
                    !raw_decode(kFixedLitZlib + 2, sizeof(kFixedLitZlib) - 6, out, sizeof(out), produced,
                                stream),
                    "a fixed literal raw stream one byte short to be refused");
        expect_true(name, stream.overflow, "a fixed literal raw stream one byte short to set overflow");
    }
    return true;
}

// --------------------------------------------------------------- bad_checksum

bool bad_checksum()
{
    const char* name = "bad_checksum";
    // The fixed match stream with its last Adler-32 byte flipped:
    // inflate_zlib_ex reports bad_checksum but still sets
    // out_size to the 20 decoded bytes, and the bytes are right.
    {
        std::vector<std::uint8_t> stream(kFixedMatchZlib, kFixedMatchZlib + sizeof(kFixedMatchZlib));
        stream.back() ^= 0x01;
        std::vector<std::uint8_t> out(sizeof(kFixedMatchExpected), 0);
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::ok;
        expect_true(name, !zlib_decode(stream.data(), stream.size(), out.data(), out.size(), produced,
                                       status),
                    "a stream with a bad Adler-32 to be rejected");
        expect_status(name, status, InflateStatus::bad_checksum, "a flipped Adler byte to be bad_checksum");
        expect_size(name, produced, sizeof(kFixedMatchExpected),
                    "bad_checksum to still set out_size to the decoded size");
        expect_bytes(name, out.data(), kFixedMatchExpected, sizeof(kFixedMatchExpected),
                     "bad_checksum to still decode the right bytes");
        // The wrapper reports the same status through its return
        // value, sets produced to 20, and accepts produced == nullptr.
        std::size_t wrapper_produced = 999;
        expect_true(name,
                    !inflate_zlib(stream.data(), stream.size(), out.data(), out.size(), &wrapper_produced),
                    "the wrapper on a bad checksum to return false");
        expect_size(name, wrapper_produced, sizeof(kFixedMatchExpected),
                    "the wrapper on a bad checksum to still set produced");
        expect_true(name,
                    !inflate_zlib(stream.data(), stream.size(), out.data(), out.size(), nullptr),
                    "the wrapper on a bad checksum with produced == nullptr to return false");
    }
    // The stored stream with a bad Adler-32, same treatment.
    {
        std::vector<std::uint8_t> stream(kStoredZlib, kStoredZlib + sizeof(kStoredZlib));
        stream.back() ^= 0x01;
        std::vector<std::uint8_t> out(sizeof(kStoredExpected), 0);
        std::size_t produced = 999;
        InflateStatus status = InflateStatus::ok;
        expect_true(name, !zlib_decode(stream.data(), stream.size(), out.data(), out.size(), produced,
                                       status),
                    "a stored stream with a bad Adler-32 to be rejected");
        expect_status(name, status, InflateStatus::bad_checksum,
                      "a stored stream with a flipped Adler byte to be bad_checksum");
        expect_size(name, produced, sizeof(kStoredExpected),
                    "bad_checksum on a stored stream to still set out_size");
    }
    return true;
}

// --------------------------------------------------------------- zlib_wrapper

bool zlib_wrapper()
{
    const char* name = "zlib_wrapper";
    // inflate_zlib agrees with inflate_zlib_ex on ok, and
    // accepts produced == nullptr.
    {
        std::vector<std::uint8_t> out(sizeof(kFixedLitExpected), 0);
        std::size_t produced = 999;
        expect_true(name,
                    inflate_zlib(kFixedLitZlib, sizeof(kFixedLitZlib), out.data(), out.size(), &produced),
                    "the wrapper on a valid stream to return true");
        expect_size(name, produced, sizeof(kFixedLitExpected),
                    "the wrapper on a valid stream to set produced");
        expect_bytes(name, out.data(), kFixedLitExpected, sizeof(kFixedLitExpected),
                     "the wrapper on a valid stream to decode 'abcdefghij'");
        expect_true(name,
                    inflate_zlib(kFixedLitZlib, sizeof(kFixedLitZlib), out.data(), out.size(), nullptr),
                    "the wrapper with produced == nullptr to return true");
    }
    // On a corrupt stream the wrapper returns false and sets
    // produced to 0.
    {
        std::vector<std::uint8_t> out(16, 0);
        std::size_t produced = 999;
        expect_true(name,
                    !inflate_zlib(kBadFcheck, sizeof(kBadFcheck), out.data(), out.size(), &produced),
                    "the wrapper on a corrupt stream to return false");
        expect_size(name, produced, 0, "the wrapper on a corrupt stream to set produced to 0");
        expect_true(name,
                    !inflate_zlib(kBadFcheck, sizeof(kBadFcheck), out.data(), out.size(), nullptr),
                    "the wrapper on a corrupt stream with produced == nullptr to return false");
    }
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"bits", bits},
    {"construct", construct},
    {"copy_match", copy_match},
    {"stored", stored},
    {"fixed", fixed},
    {"dynamic", dynamic},
    {"dynamic_rle", dynamic_rle},
    {"dynamic_errors", dynamic_errors},
    {"multi_block", multi_block},
    {"adler32", adler32},
    {"corrupt_stream", corrupt_stream},
    {"insufficient_output", insufficient_output},
    {"bad_checksum", bad_checksum},
    {"zlib_wrapper", zlib_wrapper},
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
        std::fprintf(stderr, "FAIL: usage: inflate_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: inflate_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: inflate_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: inflate_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
