// Unit and mutation tests for x2w::decode_local_data and
// x2w::expand_gfx1013_compute (src/gfx1013_compute_ir.cpp, Refs #1149).
//
// The check calls both functions directly: decode_local_data on
// synthetic DS instruction/operand words, and expand_gfx1013_compute
// on synthetic HLSL text with #pragma x2w_lds / #pragma x2w_vop2
// lines. No GPU, no device, no dxc.exe and no Windows header is
// needed: the check is portable C++17 and links only
// src/gfx1013_compute_ir.cpp.
//
// Usage: gfx1013_compute_ir_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently. A refusal case pins the exact std::runtime_error
// substring decode_local_data or expand_gfx1013_compute throws.
//
// DS word layout (see decode_local_data): the instruction word is
// 0xd8000000 | (op << 18) | offset, and the operand word packs the
// address VGPR in bits 0-7, data0 in bits 8-15, data1 in bits 16-23
// and the destination SGPR in bits 24-31. Opcode 0xff is a valid
// read_b128, not a refusal: the unsupported-opcode refusal below
// uses 0x3e instead.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

#include "gfx1013_compute_ir.h"

namespace {

int g_failures = 0;

void fail(const char* name, const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", name, message.c_str());
    ++g_failures;
}

std::uint32_t ds(unsigned op, unsigned offset) {
    return 0xd8000000u | (static_cast<std::uint32_t>(op) << 18) |
           static_cast<std::uint32_t>(offset);
}

std::uint32_t ops(unsigned addr, unsigned data0, unsigned data1, unsigned dst) {
    return (static_cast<std::uint32_t>(dst) << 24) |
           (static_cast<std::uint32_t>(data1) << 16) |
           (static_cast<std::uint32_t>(data0) << 8) | static_cast<std::uint32_t>(addr);
}

// ---------------------------------------------------------------------------
// decode_local_data expectations.
// ---------------------------------------------------------------------------

struct Expected {
    const char* atomic_ir = nullptr;
    const char* atomic_hlsl = nullptr;
    bool subtract = false;
    bool compare_exchange = false;
    bool read = false;
    unsigned count = 1;
    unsigned pair_words = 0;
    bool stride64 = false;
    bool return_old = false;
    unsigned store_bits = 0;
    unsigned read_bits = 0;
    bool read_signed = false;
    bool read_d16 = false;
    unsigned read_destination_shift = 0;
};

Expected with_atomic(const char* ir, const char* hlsl, bool subtract, bool return_old) {
    Expected expected;
    expected.atomic_ir = ir;
    expected.atomic_hlsl = hlsl;
    expected.subtract = subtract;
    expected.return_old = return_old;
    return expected;
}

Expected with_cmp_xchg() {
    Expected expected;
    expected.compare_exchange = true;
    expected.return_old = true;
    return expected;
}

Expected with_read(unsigned count, unsigned bits, bool is_signed, bool d16, unsigned shift) {
    Expected expected;
    expected.read = true;
    expected.count = count;
    expected.read_bits = bits;
    expected.read_signed = is_signed;
    expected.read_d16 = d16;
    expected.read_destination_shift = shift;
    return expected;
}

Expected with_store(unsigned bits, unsigned count) {
    Expected expected;
    expected.store_bits = bits;
    expected.count = count;
    return expected;
}

Expected with_pair(unsigned pair_words, bool read, bool stride64) {
    Expected expected;
    expected.pair_words = pair_words;
    expected.read = read;
    expected.stride64 = stride64;
    expected.count = 2 * pair_words;
    return expected;
}

void check_field(const char* name, const char* field, unsigned actual, unsigned wanted) {
    if (actual != wanted)
        fail(name, std::string(field) + " is " + std::to_string(actual) + ", expected " +
                       std::to_string(wanted));
}

void check_flag(const char* name, const char* field, bool actual, bool wanted) {
    if (actual != wanted)
        fail(name, std::string(field) + " is " + (actual ? "true" : "false") + ", expected " +
                       (wanted ? "true" : "false"));
}

void check_text(const char* name, const char* field, const char* actual, const char* wanted) {
    const bool equal = (actual == nullptr && wanted == nullptr) ||
                       (actual != nullptr && wanted != nullptr && std::strcmp(actual, wanted) == 0);
    if (!equal)
        fail(name, std::string(field) + " is " + (actual == nullptr ? "<null>" : actual) +
                       ", expected " + (wanted == nullptr ? "<null>" : wanted));
}

void expect_decode(const char* name, unsigned op, unsigned offset, std::uint32_t operands,
                   const Expected& expected) {
    x2w::LocalDataAccess access;
    try {
        access = x2w::decode_local_data(ds(op, offset), operands);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    check_field(name, "offset", access.offset, offset);
    check_field(name, "address", access.address, operands & 255u);
    check_field(name, "data0", access.data0, (operands >> 8) & 255u);
    check_field(name, "data1", access.data1, (operands >> 16) & 255u);
    check_field(name, "destination", access.destination, operands >> 24);
    check_field(name, "count", access.count, expected.count);
    check_field(name, "pair_words", access.pair_words, expected.pair_words);
    check_flag(name, "read", access.read, expected.read);
    check_flag(name, "stride64", access.stride64, expected.stride64);
    check_flag(name, "return_old", access.return_old, expected.return_old);
    check_text(name, "atomic_ir", access.atomic_ir, expected.atomic_ir);
    check_text(name, "atomic_hlsl", access.atomic_hlsl, expected.atomic_hlsl);
    check_flag(name, "subtract", access.subtract, expected.subtract);
    check_flag(name, "compare_exchange", access.compare_exchange, expected.compare_exchange);
    check_field(name, "store_bits", access.store_bits, expected.store_bits);
    check_field(name, "read_bits", access.read_bits, expected.read_bits);
    check_flag(name, "read_signed", access.read_signed, expected.read_signed);
    check_flag(name, "read_d16", access.read_d16, expected.read_d16);
    check_field(name, "read_destination_shift", access.read_destination_shift,
                expected.read_destination_shift);
}

void expect_pair(const char* name, unsigned op, unsigned offset, std::uint32_t operands,
                 const Expected& expected, std::initializer_list<unsigned> offsets,
                 std::initializer_list<unsigned> registers) {
    const int before = g_failures;
    expect_decode(name, op, offset, operands, expected);
    if (g_failures != before) return;
    if (offsets.size() != expected.count || registers.size() != expected.count) {
        fail(name, "pair expectation has the wrong length");
        return;
    }
    x2w::LocalDataAccess access;
    try {
        access = x2w::decode_local_data(ds(op, offset), operands);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    std::size_t i = 0;
    for (unsigned wanted : offsets) {
        check_field(name, "byte_offset", access.byte_offset(static_cast<unsigned>(i)), wanted);
        ++i;
    }
    i = 0;
    for (unsigned wanted : registers) {
        check_field(name, "data_register", access.data_register(static_cast<unsigned>(i)), wanted);
        ++i;
    }
}

void expect_decode_refusal(const char* name, std::uint32_t instruction, std::uint32_t operands,
                           const char* expected) {
    try {
        const x2w::LocalDataAccess access = x2w::decode_local_data(instruction, operands);
        fail(name, std::string("expected refusal containing \"") + expected +
                       "\", but the decode succeeded with count " +
                       std::to_string(access.count));
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(expected) == std::string::npos)
            fail(name, std::string("refusal \"") + error.what() + "\" does not contain \"" +
                           expected + "\"");
    }
}

// ---------------------------------------------------------------------------
// expand_gfx1013_compute expectations.
// ---------------------------------------------------------------------------

void expect_expand_exact(const char* name, const std::string& input, const std::string& expected) {
    std::string actual;
    try {
        actual = x2w::expand_gfx1013_compute(input);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    if (actual != expected)
        fail(name, "expansion mismatch:\n" + actual + "expected:\n" + expected);
}

void expect_expand_contains(const char* name, const std::string& input, const char* needle) {
    std::string actual;
    try {
        actual = x2w::expand_gfx1013_compute(input);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    if (actual.find(needle) == std::string::npos)
        fail(name, std::string("expansion does not contain \"") + needle + "\":\n" + actual);
}

void expect_expand_not_contains(const char* name, const std::string& input, const char* needle) {
    std::string actual;
    try {
        actual = x2w::expand_gfx1013_compute(input);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    if (actual.find(needle) != std::string::npos)
        fail(name, std::string("expansion unexpectedly contains \"") + needle + "\":\n" + actual);
}

void expect_expand_refusal(const char* name, const std::string& input, const char* expected) {
    try {
        const std::string actual = x2w::expand_gfx1013_compute(input);
        fail(name, std::string("expected refusal containing \"") + expected +
                       "\", but the expansion succeeded:\n" + actual);
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(expected) == std::string::npos)
            fail(name, std::string("refusal \"") + error.what() + "\" does not contain \"" +
                           expected + "\"");
    }
}

// VOP2 word: (opcode << 25) | (dst << 17) | (src1 << 9) | src0.
std::uint32_t vop2(unsigned opcode, unsigned dst, unsigned src1, unsigned src0) {
    return (static_cast<std::uint32_t>(opcode) << 25) |
           (static_cast<std::uint32_t>(dst) << 17) | (static_cast<std::uint32_t>(src1) << 9) |
           static_cast<std::uint32_t>(src0);
}

std::string hex8(std::uint32_t word) {
    char buffer[9];
    std::snprintf(buffer, sizeof(buffer), "%08x", word);
    return buffer;
}

std::string hex8_upper(std::uint32_t word) {
    char buffer[9];
    std::snprintf(buffer, sizeof(buffer), "%08X", word);
    return buffer;
}

// ---------------------------------------------------------------------------
// Cases: decode_local_data, valid RMW atomics.
// ---------------------------------------------------------------------------

void run_valid_atomic_add() {
    expect_decode("valid_atomic_add", 0x00, 0x10, ops(5, 10, 0, 0),
                  with_atomic("add", "Add", false, false));
}

void run_valid_atomic_add_return_old() {
    expect_decode("valid_atomic_add_return_old", 0x20, 0x10, ops(5, 10, 0, 12),
                  with_atomic("add", "Add", false, true));
}

void run_valid_atomic_sub() {
    expect_decode("valid_atomic_sub", 0x01, 0x10, ops(5, 10, 0, 0),
                  with_atomic("add", "Add", true, false));
}

void run_valid_atomic_sub_return_old() {
    expect_decode("valid_atomic_sub_return_old", 0x21, 0x10, ops(5, 10, 0, 12),
                  with_atomic("add", "Add", true, true));
}

void run_valid_atomic_umin() {
    expect_decode("valid_atomic_umin", 0x07, 0x10, ops(5, 10, 0, 0),
                  with_atomic("umin", "Min", false, false));
}

void run_valid_atomic_umin_return_old() {
    expect_decode("valid_atomic_umin_return_old", 0x27, 0x10, ops(5, 10, 0, 12),
                  with_atomic("umin", "Min", false, true));
}

void run_valid_atomic_umax() {
    expect_decode("valid_atomic_umax", 0x08, 0x10, ops(5, 10, 0, 0),
                  with_atomic("umax", "Max", false, false));
}

void run_valid_atomic_umax_return_old() {
    expect_decode("valid_atomic_umax_return_old", 0x28, 0x10, ops(5, 10, 0, 12),
                  with_atomic("umax", "Max", false, true));
}

void run_valid_atomic_and() {
    expect_decode("valid_atomic_and", 0x09, 0x10, ops(5, 10, 0, 0),
                  with_atomic("and", "And", false, false));
}

void run_valid_atomic_and_return_old() {
    expect_decode("valid_atomic_and_return_old", 0x29, 0x10, ops(5, 10, 0, 12),
                  with_atomic("and", "And", false, true));
}

void run_valid_atomic_or() {
    expect_decode("valid_atomic_or", 0x0a, 0x10, ops(5, 10, 0, 0),
                  with_atomic("or", "Or", false, false));
}

void run_valid_atomic_or_return_old() {
    expect_decode("valid_atomic_or_return_old", 0x2a, 0x10, ops(5, 10, 0, 12),
                  with_atomic("or", "Or", false, true));
}

void run_valid_atomic_xor() {
    expect_decode("valid_atomic_xor", 0x0b, 0x10, ops(5, 10, 0, 0),
                  with_atomic("xor", "Xor", false, false));
}

void run_valid_atomic_xor_return_old() {
    expect_decode("valid_atomic_xor_return_old", 0x2b, 0x10, ops(5, 10, 0, 12),
                  with_atomic("xor", "Xor", false, true));
}

void run_valid_atomic_xchg() {
    // 0x2d is >= 0x20, so xchg always returns the old value.
    expect_decode("valid_atomic_xchg", 0x2d, 0x10, ops(5, 10, 0, 12),
                  with_atomic("xchg", "Exchange", false, true));
}

void run_valid_atomic_cmp_xchg() {
    // data1 is the new value, dst receives the old value.
    expect_decode("valid_atomic_cmp_xchg", 0x30, 0x10, ops(5, 10, 11, 12), with_cmp_xchg());
}

// ---------------------------------------------------------------------------
// Cases: decode_local_data, valid reads and writes.
// ---------------------------------------------------------------------------

void run_valid_read_b32() {
    expect_decode("valid_read_b32", 0x36, 0x10, ops(5, 0, 0, 10), with_read(1, 0, false, false, 0));
}

void run_valid_read_i8() {
    expect_decode("valid_read_i8", 0x39, 0x10, ops(5, 0, 0, 10), with_read(1, 8, true, false, 0));
}

void run_valid_read_u8() {
    expect_decode("valid_read_u8", 0x3a, 0x10, ops(5, 0, 0, 10), with_read(1, 8, false, false, 0));
}

void run_valid_read_i16() {
    expect_decode("valid_read_i16", 0x3b, 0x10, ops(5, 0, 0, 10), with_read(1, 16, true, false, 0));
}

void run_valid_read_u16() {
    expect_decode("valid_read_u16", 0x3c, 0x10, ops(5, 0, 0, 10), with_read(1, 16, false, false, 0));
}

void run_valid_read_u16_d16() {
    expect_decode("valid_read_u16_d16", 0xa6, 0x10, ops(5, 0, 0, 10),
                  with_read(1, 16, false, true, 0));
}

void run_valid_read_u16_d16_hi() {
    expect_decode("valid_read_u16_d16_hi", 0xa7, 0x10, ops(5, 0, 0, 10),
                  with_read(1, 16, false, true, 16));
}

void run_valid_read_b64() {
    expect_decode("valid_read_b64", 0x76, 0x10, ops(5, 0, 0, 10), with_read(2, 0, false, false, 0));
}

void run_valid_read_b96() {
    expect_decode("valid_read_b96", 0xfe, 0x10, ops(5, 0, 0, 10), with_read(3, 0, false, false, 0));
}

void run_valid_read_b128() {
    expect_decode("valid_read_b128", 0xff, 0x10, ops(5, 0, 0, 10), with_read(4, 0, false, false, 0));
}

void run_valid_write_b32() {
    expect_decode("valid_write_b32", 0x0d, 0x10, ops(5, 10, 0, 0), with_store(0, 1));
}

void run_valid_write_b8() {
    expect_decode("valid_write_b8", 0x1e, 0x10, ops(5, 10, 0, 0), with_store(8, 1));
}

void run_valid_write_b16() {
    expect_decode("valid_write_b16", 0x1f, 0x10, ops(5, 10, 0, 0), with_store(16, 1));
}

void run_valid_write_b64() {
    expect_decode("valid_write_b64", 0x4d, 0x10, ops(5, 10, 0, 0), with_store(0, 2));
}

void run_valid_write_b96() {
    expect_decode("valid_write_b96", 0xde, 0x10, ops(5, 10, 0, 0), with_store(0, 3));
}

void run_valid_write_b128() {
    expect_decode("valid_write_b128", 0xdf, 0x10, ops(5, 10, 0, 0), with_store(0, 4));
}

// ---------------------------------------------------------------------------
// Cases: decode_local_data, read2/write2 pairs. The offset word packs
// one byte per pair element: the low byte for element 0 (and element 1
// when pair_words is 2), the high byte for the next pair element.
// ---------------------------------------------------------------------------

void run_valid_write2_pair1() {
    // Offset 0x0302: element bytes 2 and 3, so byte offsets 8 and 12.
    expect_pair("valid_write2_pair1", 0x0e, 0x0302, ops(5, 10, 11, 0),
                with_pair(1, false, false), {8, 12}, {10, 11});
}

void run_valid_write2_pair1_stride64() {
    // Stride64 multiplies each element byte by 64: 512 and 768.
    expect_pair("valid_write2_pair1_stride64", 0x0f, 0x0302, ops(5, 10, 11, 0),
                with_pair(1, false, true), {512, 768}, {10, 11});
}

void run_valid_read2_pair1() {
    expect_pair("valid_read2_pair1", 0x37, 0x0302, ops(5, 0, 0, 10),
                with_pair(1, true, false), {8, 12}, {0, 0});
}

void run_valid_read2_pair1_stride64() {
    expect_pair("valid_read2_pair1_stride64", 0x38, 0x0302, ops(5, 0, 0, 10),
                with_pair(1, true, true), {512, 768}, {0, 0});
}

void run_valid_write2_pair2() {
    // Offset 0x0201: element bytes 1 and 2, each covering two words.
    expect_pair("valid_write2_pair2", 0x4e, 0x0201, ops(5, 10, 20, 0),
                with_pair(2, false, false), {8, 12, 16, 20}, {10, 11, 20, 21});
}

void run_valid_write2_pair2_stride64() {
    expect_pair("valid_write2_pair2_stride64", 0x4f, 0x0201, ops(5, 10, 20, 0),
                with_pair(2, false, true), {512, 516, 1024, 1028}, {10, 11, 20, 21});
}

void run_valid_read2_pair2() {
    expect_pair("valid_read2_pair2", 0x77, 0x0201, ops(5, 0, 0, 10),
                with_pair(2, true, false), {8, 12, 16, 20}, {0, 1, 0, 1});
}

void run_valid_read2_pair2_stride64() {
    expect_pair("valid_read2_pair2_stride64", 0x78, 0x0201, ops(5, 0, 0, 10),
                with_pair(2, true, true), {512, 516, 1024, 1028}, {0, 1, 0, 1});
}

// ---------------------------------------------------------------------------
// Cases: decode_local_data refusals.
// ---------------------------------------------------------------------------

void run_refuse_gds_bit_set() {
    // Bit 17 is inside the (instruction & 0xfc030000u) mask.
    expect_decode_refusal("refuse_gds_bit_set", 0xd8020000u | (0x36u << 18) | 0x10u,
                          ops(5, 0, 0, 10), "expected a local DS instruction with GDS clear");
}

void run_refuse_bad_mask() {
    // 0xd4... clears a bit of the 0xd8... top pattern.
    expect_decode_refusal("refuse_bad_mask", 0xd4000000u | (0x36u << 18) | 0x10u,
                          ops(5, 0, 0, 10), "expected a local DS instruction with GDS clear");
}

void run_refuse_unsupported_opcode_3e() {
    expect_decode_refusal("refuse_unsupported_opcode_3e", ds(0x3e, 0x10), ops(5, 0, 0, 10),
                          "unsupported local DS opcode 62");
}

void run_refuse_read_b64_dst_overflow() {
    // dst 255 + count 2 > 256.
    expect_decode_refusal("refuse_read_b64_dst_overflow", ds(0x76, 0x10), ops(5, 0, 0, 255),
                          "invalid local DS register tuple");
}

void run_refuse_read_nonzero_data0() {
    expect_decode_refusal("refuse_read_nonzero_data0", ds(0x36, 0x10), ops(5, 1, 0, 10),
                          "invalid local DS register tuple");
}

void run_refuse_read_nonzero_data1() {
    expect_decode_refusal("refuse_read_nonzero_data1", ds(0x36, 0x10), ops(5, 0, 1, 10),
                          "invalid local DS register tuple");
}

void run_refuse_write_unexpected_dst() {
    // write_b32 does not return the old value, so dst must be zero.
    expect_decode_refusal("refuse_write_unexpected_dst", ds(0x0d, 0x10), ops(5, 10, 0, 5),
                          "invalid local DS register tuple");
}

void run_refuse_atomic_unexpected_dst() {
    // add without return_old (op 0x00) likewise requires dst zero.
    expect_decode_refusal("refuse_atomic_unexpected_dst", ds(0x00, 0x10), ops(5, 10, 0, 5),
                          "invalid local DS register tuple");
}

void run_refuse_write_unexpected_data1() {
    // write_b32 is neither compare-exchange nor a pair, so data1 must be zero.
    expect_decode_refusal("refuse_write_unexpected_data1", ds(0x0d, 0x10), ops(5, 10, 7, 0),
                          "invalid local DS register tuple");
}

void run_refuse_write_b64_data0_overflow() {
    // data0 255 + first_width 2 > 256.
    expect_decode_refusal("refuse_write_b64_data0_overflow", ds(0x4d, 0x10), ops(5, 255, 0, 0),
                          "invalid local DS register tuple");
}

void run_refuse_write2_pair2_data1_overflow() {
    // data1 255 + pair_words 2 > 256.
    expect_decode_refusal("refuse_write2_pair2_data1_overflow", ds(0x4e, 0x10), ops(5, 10, 255, 0),
                          "invalid local DS register tuple");
}

// ---------------------------------------------------------------------------
// Cases: expand_gfx1013_compute, valid programs.
// ---------------------------------------------------------------------------

std::string lds_line(std::uint32_t instruction, std::uint32_t operands, bool upper = false) {
    const std::string text =
        upper ? hex8_upper(instruction) + " " + hex8_upper(operands) : hex8(instruction) + " " + hex8(operands);
    return "#pragma x2w_lds " + text;
}

void run_expand_lds_lowercase() {
    expect_expand_exact("expand_lds_lowercase", lds_line(ds(0x36, 0x10), ops(5, 0, 0, 10)),
                        "if (exec & 1u) { uint ds_addr = v5; v10 = lds[(ds_addr + 16u) >> 2]; }");
}

void run_expand_lds_uppercase() {
    expect_expand_exact("expand_lds_uppercase", lds_line(ds(0x36, 0x10), ops(5, 0, 0, 10), true),
                        "if (exec & 1u) { uint ds_addr = v5; v10 = lds[(ds_addr + 16u) >> 2]; }");
}

void run_expand_lds_crlf_no_trailing_newline() {
    // The pragma's \r is stripped before parsing, the passthrough
    // line keeps its \r\n, and the last line gains no newline.
    expect_expand_exact("expand_lds_crlf_no_trailing_newline",
                        lds_line(ds(0x36, 0x10), ops(5, 0, 0, 10)) + "\r\nplain\r\nlast",
                        "if (exec & 1u) { uint ds_addr = v5; v10 = lds[(ds_addr + 16u) >> 2]; }\n"
                        "plain\r\nlast");
}

void run_expand_store_b16_odd_guard() {
    expect_expand_contains("expand_store_b16_odd_guard",
                           lds_line(ds(0x1f, 0), ops(5, 10, 0, 0)),
                           "if ((ds_addr & 1u) == 0u) { ");
    expect_expand_contains("expand_store_b16_odd_guard",
                           lds_line(ds(0x1f, 0), ops(5, 10, 0, 0)), "(v10 & 65535u) << shift");
}

void run_expand_store_b8_no_guard() {
    expect_expand_not_contains("expand_store_b8_no_guard",
                               lds_line(ds(0x1e, 0), ops(5, 10, 0, 0)),
                               "if ((ds_addr & 1u) == 0u) { ");
    expect_expand_contains("expand_store_b8_no_guard", lds_line(ds(0x1e, 0), ops(5, 10, 0, 0)),
                           "(v10 & 255u) << shift");
}

void run_expand_read_u16_odd_guard() {
    expect_expand_contains("expand_read_u16_odd_guard",
                           lds_line(ds(0x3c, 0), ops(5, 0, 0, 10)),
                           "if ((ds_addr & 1u) == 0u) { ");
    expect_expand_contains("expand_read_u16_odd_guard", lds_line(ds(0x3c, 0), ops(5, 0, 0, 10)),
                           "field &= 65535u; ");
    expect_expand_contains("expand_read_u16_odd_guard", lds_line(ds(0x3c, 0), ops(5, 0, 0, 10)),
                           "v10 = field; ");
}

void run_expand_read_i8_sign_extend() {
    expect_expand_contains("expand_read_i8_sign_extend",
                           lds_line(ds(0x39, 0), ops(5, 0, 0, 10)),
                           "field = asuint(asint(field << 24u) >> 24u); ");
}

void run_expand_read_u16_d16() {
    // The low half is replaced, the high half of dst is preserved.
    expect_expand_contains("expand_read_u16_d16", lds_line(ds(0xa6, 0), ops(5, 0, 0, 10)),
                           "v10 = (v10 & 4294901760u) | (field << 0u); ");
}

void run_expand_read_u16_d16_hi() {
    expect_expand_contains("expand_read_u16_d16_hi", lds_line(ds(0xa7, 0), ops(5, 0, 0, 10)),
                           "v10 = (v10 & 65535u) | (field << 16u); ");
}

void run_expand_vop2_8digit() {
    expect_expand_exact("expand_vop2_8digit",
                        "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 256 + 2)),
                        "if (exec & 1u) v5 = asuint(asfloat(v2) + asfloat(v7));");
}

void run_expand_vop2_literal() {
    // src0=255 with a 32-bit literal: the 17-char form.
    expect_expand_exact("expand_vop2_literal",
                        "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 255)) + " 3f800000",
                        "if (exec & 1u) v5 = asuint(asfloat(1065353216u) + asfloat(v7));");
}

void run_expand_vop2_literal_uppercase() {
    expect_expand_exact("expand_vop2_literal_uppercase",
                        "#pragma x2w_vop2 " + hex8_upper(vop2(3, 5, 7, 255)) + " 3F800000",
                        "if (exec & 1u) v5 = asuint(asfloat(1065353216u) + asfloat(v7));");
}

void run_expand_vop2_inline_constants() {
    // Inline constants 128..192 map to src0 - 128.
    expect_expand_exact("expand_vop2_inline_constants",
                        "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 128)) + "\n#pragma x2w_vop2 " +
                            hex8(vop2(3, 5, 7, 192)),
                        "if (exec & 1u) v5 = asuint(asfloat(0u) + asfloat(v7));\n"
                        "if (exec & 1u) v5 = asuint(asfloat(64u) + asfloat(v7));");
}

void run_expand_vop2_inline_negative() {
    // Inline constants 193..208 map to 192u - src0, which wraps to
    // the two's-complement bit pattern: -1 and -16 as uint.
    expect_expand_exact("expand_vop2_inline_negative",
                        "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 193)) + "\n#pragma x2w_vop2 " +
                            hex8(vop2(3, 5, 7, 208)),
                        "if (exec & 1u) v5 = asuint(asfloat(4294967295u) + asfloat(v7));\n"
                        "if (exec & 1u) v5 = asuint(asfloat(4294967280u) + asfloat(v7));");
}

void run_expand_vop2_opcodes() {
    // All 7 VOP2 opcodes, each with a=v2, b=v7, dst=v5.
    std::string input;
    const unsigned opcodes[] = {3, 4, 5, 8, 11, 26, 37};
    for (std::size_t i = 0; i < 7; ++i) {
        if (i != 0) input += "\n";
        input += "#pragma x2w_vop2 " + hex8(vop2(opcodes[i], 5, 7, 256 + 2));
    }
    expect_expand_exact("expand_vop2_opcodes", input,
                        "if (exec & 1u) v5 = asuint(asfloat(v2) + asfloat(v7));\n"
                        "if (exec & 1u) v5 = asuint(asfloat(v2) - asfloat(v7));\n"
                        "if (exec & 1u) v5 = asuint(asfloat(v7) - asfloat(v2));\n"
                        "if (exec & 1u) v5 = asuint(asfloat(v2) * asfloat(v7));\n"
                        "if (exec & 1u) v5 = (v2 & 0xffffffu) * (v7 & 0xffffffu);\n"
                        "if (exec & 1u) v5 = v7 << (v2 & 31u);\n"
                        "if (exec & 1u) v5 = v2 + v7;");
}

void run_expand_vop2_leading_space() {
    // Leading spaces and tabs are trimmed before the pragma match.
    expect_expand_exact("expand_vop2_leading_space",
                        "  #pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 256 + 2)),
                        "if (exec & 1u) v5 = asuint(asfloat(v2) + asfloat(v7));");
}

void run_expand_atomic_add_return_old() {
    expect_expand_exact("expand_atomic_add_return_old",
                        lds_line(ds(0x20, 0x10), ops(5, 10, 0, 12)),
                        "if (exec & 1u) { uint ds_addr = v5; InterlockedAdd(lds[(ds_addr + 16u) "
                        ">> 2], v10, v12); }");
}

void run_expand_cmp_xchg() {
    expect_expand_exact("expand_cmp_xchg", lds_line(ds(0x30, 0x10), ops(5, 10, 11, 12)),
                        "if (exec & 1u) { uint ds_addr = v5; InterlockedCompareExchange(lds[(ds_addr "
                        "+ 16u) >> 2], v10, v11, v12); }");
}

void run_expand_write2_pair1() {
    expect_expand_exact("expand_write2_pair1", lds_line(ds(0x0e, 0x0302), ops(5, 10, 11, 0)),
                        "if (exec & 1u) { uint ds_addr = v5; lds[(ds_addr + 8u) >> 2] = v10; "
                        "lds[(ds_addr + 12u) >> 2] = v11; }");
}

void run_expand_passthrough() {
    expect_expand_exact("expand_passthrough", "plain line\nsecond line", "plain line\nsecond line");
}

// ---------------------------------------------------------------------------
// Cases: expand_gfx1013_compute refusals.
// ---------------------------------------------------------------------------

void run_refuse_unknown_pragma() {
    expect_expand_refusal("refuse_unknown_pragma", "#pragma x2w_foo 12345678",
                          "unknown native compute pragma");
}

void run_refuse_lds_bad_length() {
    expect_expand_refusal("refuse_lds_bad_length", "#pragma x2w_lds d8d80010",
                          "invalid native compute instruction length");
}

void run_refuse_vop2_bad_length() {
    expect_expand_refusal("refuse_vop2_bad_length", "#pragma x2w_vop2 060a0f021",
                          "invalid native compute instruction length");
}

void run_refuse_vop2_bad_separator() {
    // 17 characters, but the separator at position 8 is not a space.
    expect_expand_refusal("refuse_vop2_bad_separator", "#pragma x2w_vop2 060a0f02x3f800000",
                          "invalid native compute instruction length");
}

void run_refuse_invalid_compute_word_vop2() {
    expect_expand_refusal("refuse_invalid_compute_word_vop2", "#pragma x2w_vop2 zzzzzzzz",
                          "invalid compute word");
}

void run_refuse_invalid_compute_word_lds() {
    expect_expand_refusal("refuse_invalid_compute_word_lds",
                          "#pragma x2w_lds zzzzzzzz 0a000005", "invalid compute word");
}

void run_refuse_vop2_literal_missing() {
    // src0=255 without a literal.
    expect_expand_refusal("refuse_vop2_literal_missing",
                          "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 255)),
                          "invalid VOP2 word or literal length");
}

void run_refuse_vop2_literal_unexpected() {
    // A literal with src0 != 255.
    expect_expand_refusal("refuse_vop2_literal_unexpected",
                          "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 256 + 2)) + " 3f800000",
                          "invalid VOP2 word or literal length");
}

void run_refuse_vop2_word31() {
    // Bit 31 set.
    expect_expand_refusal("refuse_vop2_word31",
                          "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 256 + 2) | 0x80000000u),
                          "invalid VOP2 word or literal length");
}

void run_refuse_vop2_source_zero() {
    // src0=0 is neither a VGPR, an inline constant nor a literal.
    expect_expand_refusal("refuse_vop2_source_zero",
                          "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 0)),
                          "unsupported VOP2 source");
}

void run_refuse_vop2_source_209() {
    // src0=209 is past the inline-constant range 128..208.
    expect_expand_refusal("refuse_vop2_source_209",
                          "#pragma x2w_vop2 " + hex8(vop2(3, 5, 7, 209)),
                          "unsupported VOP2 source");
}

void run_refuse_vop2_unsupported_opcode() {
    // Opcode 0 is not one of the 7 lowered VOP2 opcodes.
    expect_expand_refusal("refuse_vop2_unsupported_opcode",
                          "#pragma x2w_vop2 " + hex8(vop2(0, 5, 7, 256 + 2)),
                          "unsupported VOP2 opcode");
}

struct Case {
    const char* name;
    void (*run)();
};

const Case kCases[] = {
    {"valid_atomic_add", run_valid_atomic_add},
    {"valid_atomic_add_return_old", run_valid_atomic_add_return_old},
    {"valid_atomic_sub", run_valid_atomic_sub},
    {"valid_atomic_sub_return_old", run_valid_atomic_sub_return_old},
    {"valid_atomic_umin", run_valid_atomic_umin},
    {"valid_atomic_umin_return_old", run_valid_atomic_umin_return_old},
    {"valid_atomic_umax", run_valid_atomic_umax},
    {"valid_atomic_umax_return_old", run_valid_atomic_umax_return_old},
    {"valid_atomic_and", run_valid_atomic_and},
    {"valid_atomic_and_return_old", run_valid_atomic_and_return_old},
    {"valid_atomic_or", run_valid_atomic_or},
    {"valid_atomic_or_return_old", run_valid_atomic_or_return_old},
    {"valid_atomic_xor", run_valid_atomic_xor},
    {"valid_atomic_xor_return_old", run_valid_atomic_xor_return_old},
    {"valid_atomic_xchg", run_valid_atomic_xchg},
    {"valid_atomic_cmp_xchg", run_valid_atomic_cmp_xchg},
    {"valid_read_b32", run_valid_read_b32},
    {"valid_read_i8", run_valid_read_i8},
    {"valid_read_u8", run_valid_read_u8},
    {"valid_read_i16", run_valid_read_i16},
    {"valid_read_u16", run_valid_read_u16},
    {"valid_read_u16_d16", run_valid_read_u16_d16},
    {"valid_read_u16_d16_hi", run_valid_read_u16_d16_hi},
    {"valid_read_b64", run_valid_read_b64},
    {"valid_read_b96", run_valid_read_b96},
    {"valid_read_b128", run_valid_read_b128},
    {"valid_write_b32", run_valid_write_b32},
    {"valid_write_b8", run_valid_write_b8},
    {"valid_write_b16", run_valid_write_b16},
    {"valid_write_b64", run_valid_write_b64},
    {"valid_write_b96", run_valid_write_b96},
    {"valid_write_b128", run_valid_write_b128},
    {"valid_write2_pair1", run_valid_write2_pair1},
    {"valid_write2_pair1_stride64", run_valid_write2_pair1_stride64},
    {"valid_read2_pair1", run_valid_read2_pair1},
    {"valid_read2_pair1_stride64", run_valid_read2_pair1_stride64},
    {"valid_write2_pair2", run_valid_write2_pair2},
    {"valid_write2_pair2_stride64", run_valid_write2_pair2_stride64},
    {"valid_read2_pair2", run_valid_read2_pair2},
    {"valid_read2_pair2_stride64", run_valid_read2_pair2_stride64},
    {"refuse_gds_bit_set", run_refuse_gds_bit_set},
    {"refuse_bad_mask", run_refuse_bad_mask},
    {"refuse_unsupported_opcode_3e", run_refuse_unsupported_opcode_3e},
    {"refuse_read_b64_dst_overflow", run_refuse_read_b64_dst_overflow},
    {"refuse_read_nonzero_data0", run_refuse_read_nonzero_data0},
    {"refuse_read_nonzero_data1", run_refuse_read_nonzero_data1},
    {"refuse_write_unexpected_dst", run_refuse_write_unexpected_dst},
    {"refuse_atomic_unexpected_dst", run_refuse_atomic_unexpected_dst},
    {"refuse_write_unexpected_data1", run_refuse_write_unexpected_data1},
    {"refuse_write_b64_data0_overflow", run_refuse_write_b64_data0_overflow},
    {"refuse_write2_pair2_data1_overflow", run_refuse_write2_pair2_data1_overflow},
    {"expand_lds_lowercase", run_expand_lds_lowercase},
    {"expand_lds_uppercase", run_expand_lds_uppercase},
    {"expand_lds_crlf_no_trailing_newline", run_expand_lds_crlf_no_trailing_newline},
    {"expand_store_b16_odd_guard", run_expand_store_b16_odd_guard},
    {"expand_store_b8_no_guard", run_expand_store_b8_no_guard},
    {"expand_read_u16_odd_guard", run_expand_read_u16_odd_guard},
    {"expand_read_i8_sign_extend", run_expand_read_i8_sign_extend},
    {"expand_read_u16_d16", run_expand_read_u16_d16},
    {"expand_read_u16_d16_hi", run_expand_read_u16_d16_hi},
    {"expand_vop2_8digit", run_expand_vop2_8digit},
    {"expand_vop2_literal", run_expand_vop2_literal},
    {"expand_vop2_literal_uppercase", run_expand_vop2_literal_uppercase},
    {"expand_vop2_inline_constants", run_expand_vop2_inline_constants},
    {"expand_vop2_inline_negative", run_expand_vop2_inline_negative},
    {"expand_vop2_opcodes", run_expand_vop2_opcodes},
    {"expand_vop2_leading_space", run_expand_vop2_leading_space},
    {"expand_atomic_add_return_old", run_expand_atomic_add_return_old},
    {"expand_cmp_xchg", run_expand_cmp_xchg},
    {"expand_write2_pair1", run_expand_write2_pair1},
    {"expand_passthrough", run_expand_passthrough},
    {"refuse_unknown_pragma", run_refuse_unknown_pragma},
    {"refuse_lds_bad_length", run_refuse_lds_bad_length},
    {"refuse_vop2_bad_length", run_refuse_vop2_bad_length},
    {"refuse_vop2_bad_separator", run_refuse_vop2_bad_separator},
    {"refuse_invalid_compute_word_vop2", run_refuse_invalid_compute_word_vop2},
    {"refuse_invalid_compute_word_lds", run_refuse_invalid_compute_word_lds},
    {"refuse_vop2_literal_missing", run_refuse_vop2_literal_missing},
    {"refuse_vop2_literal_unexpected", run_refuse_vop2_literal_unexpected},
    {"refuse_vop2_word31", run_refuse_vop2_word31},
    {"refuse_vop2_source_zero", run_refuse_vop2_source_zero},
    {"refuse_vop2_source_209", run_refuse_vop2_source_209},
    {"refuse_vop2_unsupported_opcode", run_refuse_vop2_unsupported_opcode},
};

}  // namespace

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: gfx1013_compute_ir_check [<case>]\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        try {
            c.run();
        } catch (const std::exception& error) {
            fail(c.name, std::string("unexpected exception: ") + error.what());
        } catch (...) {
            fail(c.name, "unexpected non-standard exception");
        }
        ++ran;
        if (g_failures == before) std::printf("PASS: gfx1013_compute_ir %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: gfx1013_compute_ir: %d failure(s) in %d case(s)\n", g_failures,
                     ran);
        return 1;
    }
    std::printf("PASS: gfx1013_compute_ir: %d/%d cases passed\n", ran, ran);
    return 0;
}
