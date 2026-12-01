// Unit and mutation tests for x2w::translate_gfx1013_vertex_id and
// x2w::translate_gfx1013_buffered_vertex (src/gfx1013_vertex_id.cpp,
// Refs #1149).
//
// The check calls both functions directly on synthetic gfx1013 vertex
// programs built word by word below. No GPU, no device, no dxc.exe
// and no Windows header is needed: the check is portable C++17 and
// links only src/gfx1013_vertex_id.cpp.
//
// Usage: gfx1013_vertex_id_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently. A refusal case pins the exact std::runtime_error
// text, "<reason> at vertex byte <addr>", that the translator throws.
//
// Word layouts (see src/gfx1013_vertex_id.cpp):
//   v_mov_b32 / v_cvt_f32_i32: 0x7e000200 / 0x7e000a00 | dst << 17 | src0
//   v_lshlrev_b32 (26) / v_and_b32 (27): opcode << 25 | dst << 17 |
//     src1 << 9 | src0, where src0 is a selector and src1 a VGPR.
//   v_rsqrt_f32: 0x7e005c00 | dst << 17 | src0 (buffered only).
//   VOP2: opcode << 25 | dst << 17 | src1 << 9 | src0 (buffered only).
//   VOP3 d54b FMA: 0xd54b0000 | dst, then an args word
//     a | b << 9 | c << 18 | neg bits 29/30/31.
//   VOP3 d503 add: 0xd5030000 | dst, then an args word
//     a | b << 9 | neg bits 29/30 (buffered only).
//   s_mov_b32 / s_mov_b64: 0xbe800300 / 0xbe800400 | dst << 16 | src.
//   s_or_b32 vertex high: 0x9380ff00 | dst << 16 | src, then 0x80000.
//   s_load_dwordx4 (0xf4080000, root/vb descriptor), s_load_dwordx4
//     from a buffer (0xf4280000), s_load_dwordx16 (0xf4300000):
//     opcode | dest << 6 | base / 2, then 0xfa000000 | offset.
//   vertex load: 0xe0342000 (2 dwords) / 0xe03c2000 (3 dwords) | imm,
//     then 0x80000000 | res << 16 | dest << 8 | addr VGPR.
//   export pos: 0xf80008cf, export param0: 0xf8000200 | mask, export
//     param1 (buffered only): 0xf8000210 | mask, each then a sources
//     word packing one VGPR (or 128 for a disabled lane) per byte.
//   s_endpgm: 0xbf810000. Prefetch is 0xbfa00000, priority is
//     0xbf8f0000, clause is 0xbfa10000 and waitcnt is 0xbf8c0000.
//
// Entry state (see the VertexProgram constructor): v0 is "vid",
// s0 is the vertex-buffer table, s1 is its tagged high word, s2 is
// the value "ud1", s8 is root table 0 and s9 is root table 1.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>

#include "gfx1013_vertex_id.h"

namespace {

int g_failures = 0;

void fail(const char* name, const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", name, message.c_str());
    ++g_failures;
}

// ---------------------------------------------------------------------------
// Program builder and word encoders.
// ---------------------------------------------------------------------------

struct Prog {
    std::string bytes;
    void w(std::uint32_t word) {
        for (unsigned i = 0; i < 4; ++i)
            bytes.push_back(static_cast<char>((word >> (8 * i)) & 255u));
    }
};

std::uint32_t vmov(unsigned dst, unsigned src0) {
    return 0x7e000200u | (static_cast<std::uint32_t>(dst) << 17) |
           static_cast<std::uint32_t>(src0);
}

std::uint32_t vcvt(unsigned dst, unsigned src0) {
    return 0x7e000a00u | (static_cast<std::uint32_t>(dst) << 17) |
           static_cast<std::uint32_t>(src0);
}

std::uint32_t vop2(unsigned opcode, unsigned dst, unsigned src1, unsigned src0) {
    return (static_cast<std::uint32_t>(opcode) << 25) |
           (static_cast<std::uint32_t>(dst) << 17) |
           (static_cast<std::uint32_t>(src1) << 9) | static_cast<std::uint32_t>(src0);
}

std::uint32_t smov(unsigned dst, unsigned src) {
    return 0xbe800300u | (static_cast<std::uint32_t>(dst) << 16) |
           static_cast<std::uint32_t>(src);
}

std::uint32_t smov64(unsigned dst, unsigned src) {
    return 0xbe800400u | (static_cast<std::uint32_t>(dst) << 16) |
           static_cast<std::uint32_t>(src);
}

std::uint32_t sload(unsigned opcode, unsigned base, unsigned dest) {
    return opcode | (static_cast<std::uint32_t>(dest) << 6) |
           static_cast<std::uint32_t>(base / 2);
}

std::uint32_t load_vertex_args(unsigned res, unsigned dest, unsigned addr) {
    return 0x80000000u | (static_cast<std::uint32_t>(res) << 16) |
           (static_cast<std::uint32_t>(dest) << 8) | static_cast<std::uint32_t>(addr);
}

std::uint32_t sources(unsigned a, unsigned b, unsigned c, unsigned d) {
    return static_cast<std::uint32_t>(a) | (static_cast<std::uint32_t>(b) << 8) |
           (static_cast<std::uint32_t>(c) << 16) | (static_cast<std::uint32_t>(d) << 24);
}

void export_pos(Prog& prog) {
    prog.w(0xf80008cfu);
    prog.w(sources(1, 2, 3, 4));
}

void export_param0(Prog& prog, unsigned mask) {
    prog.w(0xf8000200u | mask);
    prog.w(sources(1, 2, 3, 4));
}

void export_param1(Prog& prog, unsigned mask) {
    prog.w(0xf8000210u | mask);
    prog.w(sources(1, 2, 3, 4));
}

void endpgm(Prog& prog) { prog.w(0xbf810000u); }

// v4 is set to 0u here, then pos and param0 are exported and the
// program ends. Cases that care about v4 use custom exports.
void finish(Prog& prog) {
    prog.w(vmov(4, 128));
    export_pos(prog);
    export_param0(prog, 15);
    endpgm(prog);
}

void minimal_unbuffered(Prog& prog) {
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
}

// s1 becomes the vertex high word and s12:15 the vertex-buffer
// descriptor (table -1, offsets 0, 4, 8, 12).
void prologue_vb(Prog& prog) {
    prog.w(0x9380ff00u | (1u << 16) | 1u);
    prog.w(0x80000u);
    prog.w(sload(0xf4080000u, 0, 12));
    prog.w(0xfa000000u);
}

// prologue_vb plus the root table 0 descriptor in s20:23.
void prologue_table0(Prog& prog) {
    prologue_vb(prog);
    prog.w(smov(10, 9));   // keep table 1 in s10 before s9 is zeroed
    prog.w(smov(9, 128));  // s9 becomes the zero high word
    prog.w(sload(0xf4080000u, 8, 20));
    prog.w(0xfa000000u);
}

// prologue_table0 plus the root table 1 descriptor, offset 32, in
// s24:27.
void prologue_tables(Prog& prog) {
    prologue_table0(prog);
    prog.w(smov(8, 10));  // s8 becomes table 1 again
    prog.w(sload(0xf4080000u, 8, 24));
    prog.w(0xfa000000u | 32u);
}

// ---------------------------------------------------------------------------
// Expectations.
// ---------------------------------------------------------------------------

void check_contains(const char* name, const std::string& actual,
                    std::initializer_list<const char*> needles) {
    for (const char* needle : needles) {
        if (actual.find(needle) == std::string::npos)
            fail(name, std::string("output does not contain \"") + needle + "\":\n" + actual);
    }
}

void check_not_contains(const char* name, const std::string& actual,
                        std::initializer_list<const char*> needles) {
    for (const char* needle : needles) {
        if (actual.find(needle) != std::string::npos)
            fail(name, std::string("output unexpectedly contains \"") + needle + "\":\n" + actual);
    }
}

void expect_unbuffered(const char* name, const Prog& prog,
                       std::initializer_list<const char*> needles,
                       std::initializer_list<const char*> absent = {}) {
    std::string actual;
    try {
        actual = x2w::translate_gfx1013_vertex_id(prog.bytes);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    check_contains(name, actual, needles);
    check_not_contains(name, actual, absent);
}

void expect_buffered(const char* name, const Prog& prog,
                     std::initializer_list<const char*> needles,
                     std::initializer_list<const char*> binding_needles,
                     std::initializer_list<const char*> absent = {}) {
    x2w::BufferedVertex actual;
    try {
        actual = x2w::translate_gfx1013_buffered_vertex(prog.bytes);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    check_contains(name, actual.hlsl, needles);
    check_contains(name, actual.bindings, binding_needles);
    check_not_contains(name, actual.hlsl, absent);
}

void expect_refusal(const char* name, const Prog& prog, bool buffered, const char* expected) {
    try {
        if (buffered) {
            const x2w::BufferedVertex actual = x2w::translate_gfx1013_buffered_vertex(prog.bytes);
            fail(name, std::string("expected refusal \"") + expected +
                           "\", but the translation succeeded:\n" + actual.hlsl);
        } else {
            const std::string actual = x2w::translate_gfx1013_vertex_id(prog.bytes);
            fail(name, std::string("expected refusal \"") + expected +
                           "\", but the translation succeeded:\n" + actual);
        }
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != expected)
            fail(name, std::string("refusal \"") + error.what() + "\" is not \"" + expected +
                           "\"");
    }
}

// ---------------------------------------------------------------------------
// Cases: valid unbuffered programs.
// ---------------------------------------------------------------------------

void run_valid_unbuffered_minimal() {
    Prog prog;
    minimal_unbuffered(prog);
    expect_unbuffered("valid_unbuffered_minimal", prog,
                      {"uint ud0; uint ud1; uint ud2; ", "uint r0 = vid;",
                       "o.pos = float4(asfloat(r0), asfloat(r1), asfloat(r2), asfloat(r3));",
                       "if (!ud0) return vertex(vid);"},
                      {"uint ud3;"});
}

void run_valid_inline_ints() {
    Prog prog;
    prog.w(vmov(1, 128));
    prog.w(vmov(2, 192));
    prog.w(vmov(3, 255));
    prog.w(0x3f800000u);  // literal for src0 255
    prog.w(vmov(4, 240));
    export_pos(prog);
    export_param0(prog, 15);
    endpgm(prog);
    expect_unbuffered("valid_inline_ints", prog,
                      {"uint r0 = 0u;", "uint r1 = 64u;", "uint r2 = 1065353216u;",
                       "uint r3 = 1056964608u;"});
}

void run_valid_negative_ints() {
    // Inline constants 193..208 map to 192u - selector, which wraps
    // to the two's-complement bit pattern: -1, -16 and -8 as uint.
    Prog prog;
    prog.w(vmov(1, 193));
    prog.w(vmov(2, 208));
    prog.w(vmov(3, 200));
    prog.w(vmov(4, 128));
    export_pos(prog);
    export_param0(prog, 15);
    endpgm(prog);
    expect_unbuffered("valid_negative_ints", prog,
                      {"uint r0 = 4294967295u;", "uint r1 = 4294967280u;",
                       "uint r2 = 4294967288u;"});
}

void run_valid_float_constants() {
    // Float constants 240..247: 0.5, -0.5, 1.0, -1.0, 2.0, -2.0,
    // 4.0 and -4.0 as raw binary32 words.
    Prog prog;
    for (unsigned i = 0; i < 8; ++i) prog.w(vmov(1 + i, 240 + i));
    export_pos(prog);
    export_param0(prog, 15);
    endpgm(prog);
    expect_unbuffered("valid_float_constants", prog,
                      {"uint r0 = 1056964608u;", "uint r1 = 3204448256u;",
                       "uint r2 = 1065353216u;", "uint r3 = 3212836864u;",
                       "uint r4 = 1073741824u;", "uint r5 = 3221225472u;",
                       "uint r6 = 1082130432u;", "uint r7 = 3229614080u;"});
}

void run_valid_v_mov_cvt() {
    Prog prog;
    prog.w(vmov(1, 256));                 // v1 = vid
    prog.w(vcvt(2, 257));                 // v2 = float(int(v1))
    prog.w(vmov(3, 128));
    finish(prog);
    expect_unbuffered("valid_v_mov_cvt", prog, {"uint r0 = vid;", "asuint(float(asint(r0)))"});
}

void run_valid_v_lshl_and() {
    Prog prog;
    prog.w(vmov(1, 128));  // 0u
    prog.w(vmov(2, 129));  // 1u
    prog.w(vop2(26, 3, 2, 257));  // v3 = v2 << (v1 & 31)
    prog.w(vop2(27, 4, 2, 257));  // v4 = v1 & v2
    export_pos(prog);
    export_param0(prog, 15);
    endpgm(prog);
    expect_unbuffered("valid_v_lshl_and", prog, {"r1 << (r0 & 31u)", "r0 & r1"});
}

void run_valid_fma_unbuffered() {
    Prog prog;
    prog.w(0xd54b0000u | 1u);
    prog.w(128u | (129u << 9) | (130u << 18));  // no neg bits, no modifiers
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_unbuffered("valid_fma_unbuffered", prog,
                      {"asuint(mad(asfloat(0u), asfloat(1u), asfloat(2u)))"});
}

void run_valid_export_disabled_lanes() {
    // param0 mask 5: lanes 0 and 2 take VGPRs, lanes 1 and 3 take
    // the disabled register 128 and become 0.0.
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    prog.w(vmov(4, 128));
    export_pos(prog);
    prog.w(0xf8000200u | 5u);
    prog.w(sources(1, 128, 3, 128));
    endpgm(prog);
    expect_unbuffered("valid_export_disabled_lanes", prog,
                      {"o.param0 = float4(asfloat(r0), 0.0, asfloat(r2), 0.0);"});
}

void run_valid_prefetch_priority() {
    Prog prog;
    prog.w(0xbfa00000u);  // prefetch, skipped
    prog.w(0xbf8f0001u);  // priority, skipped
    minimal_unbuffered(prog);
    expect_unbuffered("valid_prefetch_priority", prog, {"uint r0 = vid;"});
}

void run_valid_param1_absent() {
    Prog prog;
    minimal_unbuffered(prog);
    expect_unbuffered("valid_param1_absent", prog, {"float4 param0 : PARAM0;"},
                      {"PARAM1", "param1"});
}

void run_valid_export_param0_mask1() {
    // Only lane 0 of param0 is enabled; the other lanes are 0.0.
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    prog.w(vmov(4, 128));
    export_pos(prog);
    prog.w(0xf8000200u | 1u);
    prog.w(sources(1, 128, 128, 128));
    endpgm(prog);
    expect_unbuffered("valid_export_param0_mask1", prog,
                      {"o.param0 = float4(asfloat(r0), 0.0, 0.0, 0.0);"});
}

// ---------------------------------------------------------------------------
// Cases: valid buffered programs.
// ---------------------------------------------------------------------------

void run_valid_buffered_ud3_cbuffer() {
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe0342000u | 8u);  // 2-dword vertex load, imm 8
    prog.w(load_vertex_args(3, 2, 0));  // res s12, dest v2, addr v0
    prog.w(vmov(1, 256));
    finish(prog);
    expect_buffered("valid_buffered_ud3_cbuffer", prog,
                    {"uint ud0; uint ud1; uint ud2; uint ud3; ", "vid * ud3 + 8u",
                     "uint r0 = vid * ud3 + 8u;", "uint r1 = b0.Load(r0+0u);",
                     "uint r2 = b0.Load(r0+4u);"},
                    {"srv 0 buf vb 0\n"});
}

void run_valid_s_mov_b32_ud1() {
    // s2 is the value "ud1"; copying it to s10 makes selector 10
    // read ud1, and selector 11 (the zero high word) reads 0u.
    Prog prog;
    prog.w(smov(10, 2));
    prog.w(smov(11, 128));
    prog.w(vmov(1, 10));
    prog.w(vmov(2, 11));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_s_mov_b32_ud1", prog, {"uint r0 = ud1;", "uint r1 = 0u;"}, {});
}

void run_valid_s_mov_b64_pair() {
    // Two s_mov_b64 copies rebuild the four-word table 0 descriptor
    // at s30:33, which a buffer load can then use.
    Prog prog;
    prologue_table0(prog);
    prog.w(smov64(30, 20));
    prog.w(smov64(32, 22));
    prog.w(sload(0xf4280000u, 30, 40));
    prog.w(0xfa000000u);
    prog.w(vmov(1, 40));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_s_mov_b64_pair", prog, {"uint r0 = b0.Load(0u);"},
                    {"srv 0 buf table 0 0\n"});
}

void run_valid_s_or_vertex_high() {
    // The s_or_b32 with the 0x80000 literal turns the tagged high
    // word in s1 into the plain high word the vb load requires.
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe0342000u | 8u);
    prog.w(load_vertex_args(3, 2, 0));
    prog.w(vmov(1, 256));
    finish(prog);
    expect_buffered("valid_s_or_vertex_high", prog, {"vid * ud3 + 8u"},
                    {"srv 0 buf vb 0\n"});
}

void run_valid_s_load_table0() {
    Prog prog;
    prologue_table0(prog);
    prog.w(sload(0xf4280000u, 20, 30));
    prog.w(0xfa000000u | 16u);
    prog.w(vmov(1, 30));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_s_load_table0", prog,
                    {"uint r0 = b0.Load(16u);", "uint r1 = b0.Load(20u);",
                     "uint r2 = b0.Load(24u);", "uint r3 = b0.Load(28u);"},
                    {"srv 0 buf table 0 0\n"});
}

void run_valid_s_load_table1_offset32() {
    Prog prog;
    prologue_tables(prog);
    prog.w(sload(0xf4280000u, 24, 30));
    prog.w(0xfa000000u);
    prog.w(vmov(1, 30));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_s_load_table1_offset32", prog, {"uint r0 = b0.Load(0u);"},
                    {"srv 0 buf table 1 32\n"});
}

void run_valid_s_load_dwordx16() {
    Prog prog;
    prologue_table0(prog);
    prog.w(sload(0xf4300000u, 20, 40));
    prog.w(0xfa000000u);
    prog.w(vmov(1, 55));  // the last of the 16 loaded scalars
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_s_load_dwordx16", prog,
                    {"uint r0 = b0.Load(0u);", "uint r15 = b0.Load(60u);",
                     "uint r16 = r15;"},
                    {"srv 0 buf table 0 0\n"});
}

void run_valid_vertex_tbuffer_2dword() {
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe0342000u | 8u);
    prog.w(load_vertex_args(3, 2, 0));
    prog.w(vmov(1, 256));
    finish(prog);
    expect_buffered("valid_vertex_tbuffer_2dword", prog,
                    {"uint r0 = vid * ud3 + 8u;", "uint r1 = b0.Load(r0+0u);",
                     "uint r2 = b0.Load(r0+4u);"},
                    {"srv 0 buf vb 0\n"});
}

void run_valid_vertex_buffer_3dword() {
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe03c2000u | 12u);  // 3-dword vertex load, imm 12
    prog.w(load_vertex_args(3, 2, 0));
    prog.w(vmov(1, 256));
    finish(prog);
    expect_buffered("valid_vertex_buffer_3dword", prog,
                    {"uint r0 = vid * ud3 + 12u;", "uint r1 = b0.Load(r0+0u);",
                     "uint r2 = b0.Load(r0+4u);", "uint r3 = b0.Load(r0+8u);"},
                    {"srv 0 buf vb 0\n"});
}

void run_valid_v_rsqrt() {
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(0x7e005c00u | (2u << 17) | 257u);  // v2 = rsqrt(v1)
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_v_rsqrt", prog, {"asuint(rsqrt(asfloat(r0)))"}, {});
}

void run_valid_d503_add_neg() {
    // d503 add with both negation bits set; bits 18..26 stay clear.
    Prog prog;
    prog.w(0xd5030000u | 1u);
    prog.w(128u | (129u << 9) | (1u << 29) | (1u << 30));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_d503_add_neg", prog,
                    {"asuint(-asfloat(0u) + -asfloat(1u))"}, {});
}

void run_valid_vop2_all() {
    // VOP2 opcodes 3, 4, 5, 8, 37 and 43 on a = v1 (0u) and
    // b = v2 (1u). Opcode 43 (mad) reads the destination's old
    // value, so v8 is defined first.
    Prog prog;
    prog.w(vmov(1, 128));
    prog.w(vmov(2, 129));
    prog.w(vop2(3, 3, 2, 257));
    prog.w(vop2(4, 4, 2, 257));
    prog.w(vop2(5, 5, 2, 257));
    prog.w(vop2(8, 6, 2, 257));
    prog.w(vop2(37, 7, 2, 257));
    prog.w(vmov(8, 130));
    prog.w(vop2(43, 8, 2, 257));
    export_pos(prog);
    export_param0(prog, 15);
    endpgm(prog);
    expect_buffered("valid_vop2_all", prog,
                    {"asuint(asfloat(r0) + asfloat(r1))", "asuint(asfloat(r0) - asfloat(r1))",
                     "asuint(asfloat(r1) - asfloat(r0))", "asuint(asfloat(r0) * asfloat(r1))",
                     "r0 + r1", "mad(asfloat(r0),asfloat(r1),asfloat(r7))"},
                    {});
}

void run_valid_param1_present() {
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe0342000u | 8u);
    prog.w(load_vertex_args(3, 2, 0));
    prog.w(vmov(1, 256));
    prog.w(vmov(4, 128));
    export_pos(prog);
    export_param0(prog, 15);
    export_param1(prog, 15);
    endpgm(prog);
    expect_buffered("valid_param1_present", prog,
                    {"float4 param1 : PARAM1; ", "o.param1 = float4(asfloat(r3), asfloat(r1),",
                     "o.param1 = a.param1 + c.param1 - b.param1;"},
                    {"srv 0 buf vb 0\n"});
}

void run_valid_buffered_fma_neg() {
    // Buffered FMA allows the negation bits 29..31; only bits 27
    // and 28 are forbidden there.
    Prog prog;
    prog.w(0xd54b0000u | 1u);
    prog.w(128u | (129u << 9) | (130u << 18) | (1u << 29) | (1u << 30) | (1u << 31));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_buffered_fma_neg", prog,
                    {"asuint(mad(-asfloat(0u), -asfloat(1u), -asfloat(2u)))"}, {});
}

void run_valid_clause_waitcnt() {
    Prog prog;
    prog.w(0xbfa10000u);  // clause, skipped in buffered mode
    prog.w(0xbf8c0000u);  // waitcnt, skipped in buffered mode
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    finish(prog);
    expect_buffered("valid_clause_waitcnt", prog, {"uint r0 = vid;"}, {});
}

// ---------------------------------------------------------------------------
// Cases: refusals. Each pins the exact "<reason> at vertex byte
// <addr>" text, where <addr> is the byte offset of the failing
// instruction (the start of its first word).
// ---------------------------------------------------------------------------

void run_refuse_truncated_instruction() {
    // v_mov with src0 255 reads a literal word that is not there.
    Prog prog;
    prog.w(vmov(1, 255));
    expect_refusal("refuse_truncated_instruction", prog, false,
                   "truncated instruction at vertex byte 0");
}

void run_refuse_undefined_vgpr() {
    Prog prog;
    prog.w(vmov(1, 261));  // v5 was never defined
    expect_refusal("refuse_undefined_vgpr", prog, false, "undefined VGPR at vertex byte 0");
}

void run_refuse_unresolved_scalar_input() {
    // Buffered selector 3 names a scalar that was never defined.
    Prog prog;
    prog.w(vmov(1, 3));
    expect_refusal("refuse_unresolved_scalar_input", prog, true,
                   "unresolved scalar input at vertex byte 0");
}

void run_refuse_unsupported_input_selector_248() {
    Prog prog;
    prog.w(vmov(1, 248));
    expect_refusal("refuse_unsupported_input_selector_248", prog, false,
                   "unsupported input selector at vertex byte 0");
}

void run_refuse_unsupported_input_selector_254() {
    Prog prog;
    prog.w(vmov(1, 254));
    expect_refusal("refuse_unsupported_input_selector_254", prog, false,
                   "unsupported input selector at vertex byte 0");
}

void run_refuse_invalid_buffer_descriptor_range() {
    // A vertex load with resource index 31 names scalar base 124,
    // past the 102-scalar table.
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe0342000u | 8u);
    prog.w(load_vertex_args(31, 2, 0));
    expect_refusal("refuse_invalid_buffer_descriptor_range", prog, true,
                   "invalid buffer descriptor range at vertex byte 16");
}

void run_refuse_unexpected_buffer_descriptor() {
    // Resource index 5 names the table 0 descriptor at s20, which
    // is not a vertex-buffer descriptor.
    Prog prog;
    prologue_table0(prog);
    prog.w(0xe0342000u | 8u);
    prog.w(load_vertex_args(5, 2, 0));
    expect_refusal("refuse_unexpected_buffer_descriptor", prog, true,
                   "unexpected buffer descriptor at vertex byte 32");
}

void run_refuse_overwritten_buffer_descriptor() {
    // Overwriting s21 (the second word of the table 0 descriptor)
    // with the ud1 value breaks the descriptor.
    Prog prog;
    prologue_table0(prog);
    prog.w(smov(21, 2));
    prog.w(sload(0xf4280000u, 20, 30));
    prog.w(0xfa000000u);
    expect_refusal("refuse_overwritten_buffer_descriptor", prog, true,
                   "overwritten buffer descriptor at vertex byte 36");
}

void run_refuse_unsupported_scalar_load_offset() {
    // The offset word's low two bits must be zero.
    Prog prog;
    prog.w(sload(0xf4080000u, 0, 12));
    prog.w(0xfa000001u);
    expect_refusal("refuse_unsupported_scalar_load_offset", prog, true,
                   "unsupported scalar load offset at vertex byte 0");
}

void run_refuse_scalar_load_register_range() {
    // dest 100 + count 4 is past the 102-scalar table.
    Prog prog;
    prog.w(sload(0xf4080000u, 0, 100));
    prog.w(0xfa000000u);
    expect_refusal("refuse_scalar_load_register_range", prog, true,
                   "scalar load register range at vertex byte 0");
}

void run_refuse_expected_vertex_stream_zero() {
    // The vertex-stream load requires offset zero.
    Prog prog;
    prologue_vb(prog);  // this load uses offset 0; reload with 32
    prog.w(sload(0xf4080000u, 0, 12));
    prog.w(0xfa000000u | 32u);
    expect_refusal("refuse_expected_vertex_stream_zero", prog, true,
                   "expected vertex stream zero at vertex byte 16");
}

void run_refuse_unresolved_root_table() {
    // The root-table load requires offset % 32 == 0.
    Prog prog;
    prog.w(smov(9, 128));
    prog.w(sload(0xf4080000u, 8, 20));
    prog.w(0xfa000000u | 16u);
    expect_refusal("refuse_unresolved_root_table", prog, true,
                   "unresolved root table at vertex byte 4");
}

void run_refuse_unsupported_vertex_load_operands() {
    // The args word must have bit 31 set and bits 21..30 clear.
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe0342000u | 8u);
    prog.w(0x40000000u | (3u << 16) | (2u << 8) | 0u);
    expect_refusal("refuse_unsupported_vertex_load_operands", prog, true,
                   "unsupported vertex load operands at vertex byte 16");
}

void run_refuse_vertex_load_destination_range() {
    // dest 255 + count 2 is past the 256 VGPRs.
    Prog prog;
    prologue_vb(prog);
    prog.w(0xe0342000u | 8u);
    prog.w(load_vertex_args(3, 255, 0));
    expect_refusal("refuse_vertex_load_destination_range", prog, true,
                   "vertex load destination range at vertex byte 16");
}

void run_refuse_invalid_scalar_destination() {
    Prog prog;
    prog.w(smov(102, 2));
    expect_refusal("refuse_invalid_scalar_destination", prog, true,
                   "invalid scalar destination at vertex byte 0");
}

void run_refuse_unsupported_scalar_pair() {
    // s50:51 were never defined, so the pair copy is unsupported.
    Prog prog;
    prog.w(smov64(30, 50));
    expect_refusal("refuse_unsupported_scalar_pair", prog, true,
                   "unsupported scalar pair at vertex byte 0");
}

void run_refuse_unsupported_scalar_move() {
    // s50 was never defined, so the scalar move is unsupported.
    Prog prog;
    prog.w(smov(10, 50));
    expect_refusal("refuse_unsupported_scalar_move", prog, true,
                   "unsupported scalar move at vertex byte 0");
}

void run_refuse_unsupported_vertex_address_high_word() {
    // The word after s_or_b32 must be exactly 0x80000.
    Prog prog;
    prog.w(0x9380ff00u | (1u << 16) | 1u);
    prog.w(0x0u);
    expect_refusal("refuse_unsupported_vertex_address_high_word", prog, true,
                   "unsupported vertex address high word at vertex byte 0");
}

void run_refuse_unsupported_add_modifiers() {
    // d503 args bit 18 is a reserved modifier bit.
    Prog prog;
    prog.w(0xd5030000u | 1u);
    prog.w(128u | (129u << 9) | (1u << 18));
    expect_refusal("refuse_unsupported_add_modifiers", prog, true,
                   "unsupported add modifiers at vertex byte 0");
}

void run_refuse_unsupported_fma_modifiers_buffered() {
    // Buffered FMA forbids args bit 27.
    Prog prog;
    prog.w(0xd54b0000u | 1u);
    prog.w(128u | (129u << 9) | (130u << 18) | (1u << 27));
    expect_refusal("refuse_unsupported_fma_modifiers_buffered", prog, true,
                   "unsupported FMA modifiers at vertex byte 0");
}

void run_refuse_unsupported_fma_modifiers_unbuffered() {
    // Unbuffered FMA forbids the negation bits too (bit 29 here),
    // which the buffered mask allows.
    Prog prog;
    prog.w(0xd54b0000u | 1u);
    prog.w(128u | (129u << 9) | (130u << 18) | (1u << 29));
    expect_refusal("refuse_unsupported_fma_modifiers_unbuffered", prog, false,
                   "unsupported FMA modifiers at vertex byte 0");
}

void run_refuse_duplicate_vertex_export() {
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    prog.w(vmov(4, 128));
    export_pos(prog);
    export_pos(prog);
    expect_refusal("refuse_duplicate_vertex_export", prog, false,
                   "duplicate vertex export at vertex byte 24");
}

void run_refuse_unexpected_disabled_export_operand() {
    // param0 mask 5 disables lane 1, but its source is v1, not 128.
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    prog.w(vmov(4, 128));
    export_pos(prog);
    prog.w(0xf8000200u | 5u);
    prog.w(sources(1, 1, 3, 128));
    expect_refusal("refuse_unexpected_disabled_export_operand", prog, false,
                   "unexpected disabled export operand at vertex byte 24");
}

void run_refuse_incomplete_exports() {
    // pos is exported but param0 is missing at s_endpgm.
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    prog.w(vmov(4, 128));
    export_pos(prog);
    endpgm(prog);
    expect_refusal("refuse_incomplete_exports", prog, false,
                   "incomplete exports or trailing instructions at vertex byte 24");
}

void run_refuse_trailing_instructions() {
    // A word after s_endpgm makes the endpgm itself refuse.
    Prog prog;
    minimal_unbuffered(prog);
    prog.w(vmov(1, 256));
    expect_refusal("refuse_trailing_instructions", prog, false,
                   "incomplete exports or trailing instructions at vertex byte 32");
}

void run_refuse_unsupported_vertex_instruction() {
    // A VOP2 word is not lowered in the unbuffered program.
    Prog prog;
    prog.w(vop2(3, 3, 2, 257));
    expect_refusal("refuse_unsupported_vertex_instruction", prog, false,
                   "unsupported vertex instruction at vertex byte 0");
}

void run_refuse_missing_endpgm() {
    // No s_endpgm: the failure address is the last instruction's.
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    prog.w(vmov(4, 128));
    export_pos(prog);
    export_param0(prog, 15);
    expect_refusal("refuse_missing_endpgm", prog, false, "missing endpgm at vertex byte 24");
}

void run_refuse_param1_unbuffered() {
    // A param1 export is not lowered in the unbuffered program.
    Prog prog;
    prog.w(vmov(1, 256));
    prog.w(vmov(2, 128));
    prog.w(vmov(3, 128));
    prog.w(vmov(4, 128));
    export_pos(prog);
    export_param0(prog, 15);
    export_param1(prog, 15);
    expect_refusal("refuse_param1_unbuffered", prog, false,
                   "unsupported vertex instruction at vertex byte 32");
}

struct Case {
    const char* name;
    void (*run)();
};

const Case kCases[] = {
    {"valid_unbuffered_minimal", run_valid_unbuffered_minimal},
    {"valid_inline_ints", run_valid_inline_ints},
    {"valid_negative_ints", run_valid_negative_ints},
    {"valid_float_constants", run_valid_float_constants},
    {"valid_v_mov_cvt", run_valid_v_mov_cvt},
    {"valid_v_lshl_and", run_valid_v_lshl_and},
    {"valid_fma_unbuffered", run_valid_fma_unbuffered},
    {"valid_export_disabled_lanes", run_valid_export_disabled_lanes},
    {"valid_prefetch_priority", run_valid_prefetch_priority},
    {"valid_param1_absent", run_valid_param1_absent},
    {"valid_export_param0_mask1", run_valid_export_param0_mask1},
    {"valid_buffered_ud3_cbuffer", run_valid_buffered_ud3_cbuffer},
    {"valid_s_mov_b32_ud1", run_valid_s_mov_b32_ud1},
    {"valid_s_mov_b64_pair", run_valid_s_mov_b64_pair},
    {"valid_s_or_vertex_high", run_valid_s_or_vertex_high},
    {"valid_s_load_table0", run_valid_s_load_table0},
    {"valid_s_load_table1_offset32", run_valid_s_load_table1_offset32},
    {"valid_s_load_dwordx16", run_valid_s_load_dwordx16},
    {"valid_vertex_tbuffer_2dword", run_valid_vertex_tbuffer_2dword},
    {"valid_vertex_buffer_3dword", run_valid_vertex_buffer_3dword},
    {"valid_v_rsqrt", run_valid_v_rsqrt},
    {"valid_d503_add_neg", run_valid_d503_add_neg},
    {"valid_vop2_all", run_valid_vop2_all},
    {"valid_param1_present", run_valid_param1_present},
    {"valid_buffered_fma_neg", run_valid_buffered_fma_neg},
    {"valid_clause_waitcnt", run_valid_clause_waitcnt},
    {"refuse_truncated_instruction", run_refuse_truncated_instruction},
    {"refuse_undefined_vgpr", run_refuse_undefined_vgpr},
    {"refuse_unresolved_scalar_input", run_refuse_unresolved_scalar_input},
    {"refuse_unsupported_input_selector_248", run_refuse_unsupported_input_selector_248},
    {"refuse_unsupported_input_selector_254", run_refuse_unsupported_input_selector_254},
    {"refuse_invalid_buffer_descriptor_range", run_refuse_invalid_buffer_descriptor_range},
    {"refuse_unexpected_buffer_descriptor", run_refuse_unexpected_buffer_descriptor},
    {"refuse_overwritten_buffer_descriptor", run_refuse_overwritten_buffer_descriptor},
    {"refuse_unsupported_scalar_load_offset", run_refuse_unsupported_scalar_load_offset},
    {"refuse_scalar_load_register_range", run_refuse_scalar_load_register_range},
    {"refuse_expected_vertex_stream_zero", run_refuse_expected_vertex_stream_zero},
    {"refuse_unresolved_root_table", run_refuse_unresolved_root_table},
    {"refuse_unsupported_vertex_load_operands", run_refuse_unsupported_vertex_load_operands},
    {"refuse_vertex_load_destination_range", run_refuse_vertex_load_destination_range},
    {"refuse_invalid_scalar_destination", run_refuse_invalid_scalar_destination},
    {"refuse_unsupported_scalar_pair", run_refuse_unsupported_scalar_pair},
    {"refuse_unsupported_scalar_move", run_refuse_unsupported_scalar_move},
    {"refuse_unsupported_vertex_address_high_word",
     run_refuse_unsupported_vertex_address_high_word},
    {"refuse_unsupported_add_modifiers", run_refuse_unsupported_add_modifiers},
    {"refuse_unsupported_fma_modifiers_buffered", run_refuse_unsupported_fma_modifiers_buffered},
    {"refuse_unsupported_fma_modifiers_unbuffered",
     run_refuse_unsupported_fma_modifiers_unbuffered},
    {"refuse_duplicate_vertex_export", run_refuse_duplicate_vertex_export},
    {"refuse_unexpected_disabled_export_operand",
     run_refuse_unexpected_disabled_export_operand},
    {"refuse_incomplete_exports", run_refuse_incomplete_exports},
    {"refuse_trailing_instructions", run_refuse_trailing_instructions},
    {"refuse_unsupported_vertex_instruction", run_refuse_unsupported_vertex_instruction},
    {"refuse_missing_endpgm", run_refuse_missing_endpgm},
    {"refuse_param1_unbuffered", run_refuse_param1_unbuffered},
};

}  // namespace

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: gfx1013_vertex_id_check [<case>]\n");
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
        if (g_failures == before) std::printf("PASS: gfx1013_vertex_id %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: gfx1013_vertex_id: %d failure(s) in %d case(s)\n", g_failures,
                     ran);
        return 1;
    }
    std::printf("PASS: gfx1013_vertex_id: %d/%d cases passed\n", ran, ran);
    return 0;
}
