// Unit and mutation tests for x2w::gfx1013::instruction
// (src/gfx1013_isa.cpp, Refs #1149).
//
// The check calls instruction(code, pc) directly on synthetic words.
// No GPU, no device, no dxc.exe and no Windows header is needed: the
// check is portable C++17 and links only src/gfx1013_isa.cpp.
//
// Usage: gfx1013_isa_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently. A refusal case checks the reason code and diagnostic,
// including the byte offset.
//
// Word layout (see instruction() in src/gfx1013_isa.cpp):
// - VOP1/VOP2/VOPC have bit 31 clear; VOP1 is major 63 with the
//   opcode in bits 9-16, VOPC is major 62 with the opcode in bits
//   17-24, and VOP2 takes its opcode from the major field itself.
//   The source is the low 9 bits.
// - SOP1/SOPC/SOPP have (a >> 23) == 0x17d/0x17e/0x17f; SOPK has
//   (a >> 28) == 11 and its opcode in the low 5 bits of (a >> 23);
//   anything else with (a >> 30) == 2 is SOP2, with the opcode in
//   the low 7 bits of (a >> 23).
// - Every other form has bit 31 set and (a >> 30) == 3, with the
//   6-bit format in (a >> 26): 0x32 vintrp, 0x33 vop3p, 0x35 vop3,
//   0x36 ds, 0x37 flat/scratch/global, 0x38 mubuf, 0x3a mtbuf,
//   0x3c mimg, 0x3d smem, 0x3e exp. Those forms are at least two
//   words (8 bytes) unless vintrp, which is one word (4 bytes).
// - MTBUF takes opcode bit 3 from (word(1) >> 18) & 8, MIMG takes
//   opcode bit 7 from (a & 1) << 7 and its NSA word count from
//   (a >> 1) & 3, and FLAT takes its segment from (a >> 14) & 3,
//   where segment 3 is reserved.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include "gfx1013_isa.h"

namespace {

using x2w::gfx1013::Form;
using x2w::gfx1013::instruction;

int g_failures = 0;

void fail(const char* name, const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", name, message.c_str());
    ++g_failures;
}

const char* form_name(Form form) {
    switch (form) {
    case Form::sopp: return "sopp";
    case Form::sop1: return "sop1";
    case Form::sop2: return "sop2";
    case Form::sopc: return "sopc";
    case Form::sopk: return "sopk";
    case Form::vop1: return "vop1";
    case Form::vop2: return "vop2";
    case Form::vopc: return "vopc";
    case Form::vop3: return "vop3";
    case Form::vop3p: return "vop3p";
    case Form::vintrp: return "vintrp";
    case Form::smem: return "smem";
    case Form::mubuf: return "mubuf";
    case Form::mtbuf: return "mtbuf";
    case Form::mimg: return "mimg";
    case Form::ds: return "ds";
    case Form::flat: return "flat";
    case Form::global: return "global";
    case Form::scratch: return "scratch";
    case Form::exp: return "exp";
    }
    return "?";
}

constexpr std::uint32_t vop1_word(unsigned op, unsigned src) {
    return (63u << 25) | (static_cast<std::uint32_t>(op) << 9) |
           static_cast<std::uint32_t>(src);
}

constexpr std::uint32_t vop2_word(unsigned op, unsigned src) {
    return (static_cast<std::uint32_t>(op) << 25) | static_cast<std::uint32_t>(src);
}

constexpr std::uint32_t vopc_word(unsigned op, unsigned src) {
    return (62u << 25) | (static_cast<std::uint32_t>(op) << 17) |
           static_cast<std::uint32_t>(src);
}

constexpr std::uint32_t sop1_word(unsigned op, unsigned src) {
    return (0x17du << 23) | (static_cast<std::uint32_t>(op) << 8) |
           static_cast<std::uint32_t>(src);
}

constexpr std::uint32_t sop2_word(unsigned op, unsigned src0, unsigned src1) {
    return ((0x100u | static_cast<std::uint32_t>(op)) << 23) |
           (static_cast<std::uint32_t>(src1) << 8) | static_cast<std::uint32_t>(src0);
}

constexpr std::uint32_t sopc_word(unsigned op, unsigned src0, unsigned src1) {
    return (0x17eu << 23) | (static_cast<std::uint32_t>(op) << 16) |
           (static_cast<std::uint32_t>(src1) << 8) | static_cast<std::uint32_t>(src0);
}

constexpr std::uint32_t sopp_word(unsigned op) {
    return (0x17fu << 23) | (static_cast<std::uint32_t>(op) << 16);
}

constexpr std::uint32_t sopk_word(unsigned op, unsigned imm) {
    return ((0x160u | static_cast<std::uint32_t>(op)) << 23) |
           static_cast<std::uint32_t>(imm);
}

constexpr std::uint32_t vintrp_word(unsigned op) {
    return (0x32u << 26) | (static_cast<std::uint32_t>(op) << 16);
}

constexpr std::uint32_t vop3p_word(unsigned op) {
    return (0x33u << 26) | (static_cast<std::uint32_t>(op) << 16);
}

constexpr std::uint32_t vop3_word(unsigned op) {
    return (0x35u << 26) | (static_cast<std::uint32_t>(op) << 16);
}

constexpr std::uint32_t ds_word(unsigned op) {
    return (0x36u << 26) | (static_cast<std::uint32_t>(op) << 18);
}

constexpr std::uint32_t flat_word(unsigned segment, unsigned op) {
    return (0x37u << 26) | (static_cast<std::uint32_t>(op) << 18) |
           (static_cast<std::uint32_t>(segment) << 14);
}

constexpr std::uint32_t mubuf_word(unsigned op) {
    return (0x38u << 26) | (static_cast<std::uint32_t>(op) << 18);
}

constexpr std::uint32_t mtbuf_word(unsigned low3) {
    return (0x3au << 26) | (static_cast<std::uint32_t>(low3) << 16);
}

constexpr std::uint32_t mimg_word(unsigned op, unsigned bit0, unsigned nsa) {
    return (0x3cu << 26) | (static_cast<std::uint32_t>(op) << 18) |
           (static_cast<std::uint32_t>(nsa) << 1) | static_cast<std::uint32_t>(bit0);
}

constexpr std::uint32_t smem_word(unsigned op) {
    return (0x3du << 26) | (static_cast<std::uint32_t>(op) << 18);
}

constexpr std::uint32_t exp_word() { return 0x3eu << 26; }

constexpr std::uint32_t unknown_word(unsigned top) {
    return static_cast<std::uint32_t>(top) << 26;
}

// The literal word appended after an extended instruction, and the
// padding word after a two-word form whose second word the decoder
// does not read for its fields.
constexpr std::uint32_t kLiteral = 0x12345678u;

struct Case {
    const char* name;
    std::vector<std::uint32_t> words;
    unsigned pc;
    unsigned byte_len;  // 0 means words.size() * 4.
    Form form;
    unsigned opcode;
    unsigned size;
    const char* name_str;
    const char* refusal;  // nullptr for a valid decode.
    const char* refusal_code = "invalid_isa";
};

const Case kCases[] = {
    // All 20 forms, with exact opcode, size and name.
    {"valid_vop1_mov", {vop1_word(1, 0)}, 0, 0, Form::vop1, 1, 4, "v_mov_b32", nullptr},
    {"valid_vop2_add", {vop2_word(3, 0)}, 0, 0, Form::vop2, 3, 4, "v_add_f32", nullptr},
    {"valid_vopc_cmp", {vopc_word(0, 0)}, 0, 0, Form::vopc, 0, 4, "v_cmp_f_f32", nullptr},
    {"valid_sop1_mov", {sop1_word(3, 0)}, 0, 0, Form::sop1, 3, 4, "s_mov_b32", nullptr},
    {"valid_sop2_add", {sop2_word(0, 0, 0)}, 0, 0, Form::sop2, 0, 4, "s_add_u32", nullptr},
    {"valid_sopc_cmp", {sopc_word(0, 0, 0)}, 0, 0, Form::sopc, 0, 4, "s_cmp_eq_i32", nullptr},
    {"valid_sopp_endpgm", {sopp_word(1)}, 0, 0, Form::sopp, 1, 4, "s_endpgm", nullptr},
    {"valid_sopk_movk", {sopk_word(0, 0x1234)}, 0, 0, Form::sopk, 0, 4, "s_movk_i32", nullptr},
    {"valid_vintrp_p1", {vintrp_word(0)}, 0, 0, Form::vintrp, 0, 4, "v_interp_p1_f32", nullptr},
    {"valid_vop3p_pk_add", {vop3p_word(15), 0}, 0, 0, Form::vop3p, 15, 8, "v_pk_add_f16", nullptr},
    {"valid_vop3_native", {vop3_word(0x202), 0}, 0, 0, Form::vop3, 0x202, 8, "v_interp_mov_f32", nullptr},
    {"valid_vop3_fallback_vopc", {vop3_word(1), 0}, 0, 0, Form::vop3, 1, 8, "v_cmp_lt_f32", nullptr},
    {"valid_vop3_fallback_vop2", {vop3_word(0x103), 0}, 0, 0, Form::vop3, 0x103, 8, "v_add_f32", nullptr},
    {"valid_vop3_fallback_vop1", {vop3_word(0x181), 0}, 0, 0, Form::vop3, 0x181, 8, "v_mov_b32", nullptr},
    {"valid_ds_add", {ds_word(0), 0}, 0, 0, Form::ds, 0, 8, "ds_add_u32", nullptr},
    {"valid_flat_load", {flat_word(0, 12), 0}, 0, 0, Form::flat, 12, 8, "flat_load_dword", nullptr},
    {"valid_scratch_load", {flat_word(1, 12), 0}, 0, 0, Form::scratch, 12, 8, "scratch_load_dword", nullptr},
    {"valid_global_load", {flat_word(2, 12), 0}, 0, 0, Form::global, 12, 8, "global_load_dword", nullptr},
    {"valid_mubuf_load", {mubuf_word(12), 0}, 0, 0, Form::mubuf, 12, 8, "buffer_load_dword", nullptr},
    {"valid_mtbuf_load", {mtbuf_word(0), 0}, 0, 0, Form::mtbuf, 0, 8, "tbuffer_load_format_x", nullptr},
    {"valid_mtbuf_bit3", {mtbuf_word(0), 0x00200000u}, 0, 0, Form::mtbuf, 8, 8, "tbuffer_load_format_d16_x", nullptr},
    {"valid_mimg_load", {mimg_word(0, 0, 0), 0}, 0, 0, Form::mimg, 0, 8, "image_load", nullptr},
    {"valid_mimg_bit7", {mimg_word(0, 1, 0), 0}, 0, 0, Form::mimg, 128, 8, "image_msaa_load", nullptr},
    {"valid_mimg_nsa1", {mimg_word(0, 0, 1), 0, 0}, 0, 0, Form::mimg, 0, 12, "image_load", nullptr},
    {"valid_mimg_nsa2", {mimg_word(0, 0, 2), 0, 0, 0}, 0, 0, Form::mimg, 0, 16, "image_load", nullptr},
    {"valid_mimg_nsa3", {mimg_word(0, 0, 3), 0, 0, 0, 0}, 0, 0, Form::mimg, 0, 20, "image_load", nullptr},
    {"valid_smem_load", {smem_word(0), 0}, 0, 0, Form::smem, 0, 8, "s_load_dword", nullptr},
    {"valid_exp", {exp_word(), 0}, 0, 0, Form::exp, 0, 8, "exp", nullptr},
    // Word-count extensions: VOP1/VOP2/VOPC on 233, 234, 249, 250, 255.
    {"valid_vop1_ext_233", {vop1_word(1, 233), kLiteral}, 0, 0, Form::vop1, 1, 8, "v_mov_b32", nullptr},
    {"valid_vop1_ext_234", {vop1_word(1, 234), kLiteral}, 0, 0, Form::vop1, 1, 8, "v_mov_b32", nullptr},
    {"valid_vop1_ext_249", {vop1_word(1, 249), kLiteral}, 0, 0, Form::vop1, 1, 8, "v_mov_b32", nullptr},
    {"valid_vop1_ext_250", {vop1_word(1, 250), kLiteral}, 0, 0, Form::vop1, 1, 8, "v_mov_b32", nullptr},
    {"valid_vop1_ext_255", {vop1_word(1, 255), kLiteral}, 0, 0, Form::vop1, 1, 8, "v_mov_b32", nullptr},
    {"valid_vop2_ext_233", {vop2_word(3, 233), kLiteral}, 0, 0, Form::vop2, 3, 8, "v_add_f32", nullptr},
    {"valid_vop2_ext_234", {vop2_word(3, 234), kLiteral}, 0, 0, Form::vop2, 3, 8, "v_add_f32", nullptr},
    {"valid_vop2_ext_249", {vop2_word(3, 249), kLiteral}, 0, 0, Form::vop2, 3, 8, "v_add_f32", nullptr},
    {"valid_vop2_ext_250", {vop2_word(3, 250), kLiteral}, 0, 0, Form::vop2, 3, 8, "v_add_f32", nullptr},
    {"valid_vop2_ext_255", {vop2_word(3, 255), kLiteral}, 0, 0, Form::vop2, 3, 8, "v_add_f32", nullptr},
    {"valid_vopc_ext_233", {vopc_word(0, 233), kLiteral}, 0, 0, Form::vopc, 0, 8, "v_cmp_f_f32", nullptr},
    {"valid_vopc_ext_234", {vopc_word(0, 234), kLiteral}, 0, 0, Form::vopc, 0, 8, "v_cmp_f_f32", nullptr},
    {"valid_vopc_ext_249", {vopc_word(0, 249), kLiteral}, 0, 0, Form::vopc, 0, 8, "v_cmp_f_f32", nullptr},
    {"valid_vopc_ext_250", {vopc_word(0, 250), kLiteral}, 0, 0, Form::vopc, 0, 8, "v_cmp_f_f32", nullptr},
    {"valid_vopc_ext_255", {vopc_word(0, 255), kLiteral}, 0, 0, Form::vopc, 0, 8, "v_cmp_f_f32", nullptr},
    // VOP2 madmk/madak/fmamk/fmaak extend even with src != 255.
    {"valid_vop2_madmk", {vop2_word(32, 0), 0x3f800000u}, 0, 0, Form::vop2, 32, 8, "v_madmk_f32", nullptr},
    {"valid_vop2_madak", {vop2_word(33, 0), 0x3f800000u}, 0, 0, Form::vop2, 33, 8, "v_madak_f32", nullptr},
    {"valid_vop2_fmamk", {vop2_word(44, 0), 0x3f800000u}, 0, 0, Form::vop2, 44, 8, "v_fmamk_f32", nullptr},
    {"valid_vop2_fmaak", {vop2_word(45, 0), 0x3f800000u}, 0, 0, Form::vop2, 45, 8, "v_fmaak_f32", nullptr},
    // SOP extensions: 255 in src, in src1, and s_setreg_imm32_b32.
    {"valid_sop1_src255", {sop1_word(3, 255), kLiteral}, 0, 0, Form::sop1, 3, 8, "s_mov_b32", nullptr},
    {"valid_sop2_src0_255", {sop2_word(0, 255, 0), kLiteral}, 0, 0, Form::sop2, 0, 8, "s_add_u32", nullptr},
    {"valid_sop2_src1_255", {sop2_word(0, 0, 255), kLiteral}, 0, 0, Form::sop2, 0, 8, "s_add_u32", nullptr},
    {"valid_sopc_src0_255", {sopc_word(0, 255, 0), kLiteral}, 0, 0, Form::sopc, 0, 8, "s_cmp_eq_i32", nullptr},
    {"valid_sopc_src1_255", {sopc_word(0, 0, 255), kLiteral}, 0, 0, Form::sopc, 0, 8, "s_cmp_eq_i32", nullptr},
    {"valid_sopk_setreg_imm32", {sopk_word(21, 0x1234), 0xdeadbeefu}, 0, 0, Form::sopk, 21, 8, "s_setreg_imm32_b32", nullptr},
    // VOP3/VOP3P literal 255 in src0, src1 and src2.
    {"valid_vop3_literal_src0", {vop3_word(0x202), 255u, kLiteral}, 0, 0, Form::vop3, 0x202, 12, "v_interp_mov_f32", nullptr},
    {"valid_vop3_literal_src1", {vop3_word(0x202), 255u << 9, kLiteral}, 0, 0, Form::vop3, 0x202, 12, "v_interp_mov_f32", nullptr},
    {"valid_vop3_literal_src2", {vop3_word(0x202), 255u << 18, kLiteral}, 0, 0, Form::vop3, 0x202, 12, "v_interp_mov_f32", nullptr},
    {"valid_vop3p_literal_src0", {vop3p_word(15), 255u, kLiteral}, 0, 0, Form::vop3p, 15, 12, "v_pk_add_f16", nullptr},
    {"valid_vop3p_literal_src1", {vop3p_word(15), 255u << 9, kLiteral}, 0, 0, Form::vop3p, 15, 12, "v_pk_add_f16", nullptr},
    {"valid_vop3p_literal_src2", {vop3p_word(15), 255u << 18, kLiteral}, 0, 0, Form::vop3p, 15, 12, "v_pk_add_f16", nullptr},
    // Non-zero pc: the decode slices the code at pc.
    {"valid_pc_offset_vop1", {sopp_word(1), vop1_word(1, 0)}, 4, 0, Form::vop1, 1, 4, "v_mov_b32", nullptr},
    {"valid_pc_offset_mimg_nsa2", {sopp_word(1), mimg_word(0, 0, 2), 0, 0, 0}, 4, 0, Form::mimg, 0, 16, "image_load", nullptr},
    {"valid_pc_offset_vop3_literal", {sopp_word(1), vop3_word(0x202), 255u, kLiteral}, 4, 0, Form::vop3, 0x202, 12, "v_interp_mov_f32", nullptr},
    // Refusals: exact messages, including the pc in the message.
    {"refuse_pc_misaligned_1", {vop1_word(1, 0)}, 1, 0, Form::vop1, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 1"},
    {"refuse_pc_misaligned_2", {vop1_word(1, 0)}, 2, 0, Form::vop1, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 2"},
    {"refuse_pc_misaligned_6", {vop1_word(1, 0), vop1_word(1, 0)}, 6, 0, Form::vop1, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 6"},
    {"refuse_empty_code", {}, 0, 0, Form::vop1, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_short_code", {vop1_word(1, 0)}, 0, 3, Form::vop1, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_truncated_vop3", {vop3_word(0x202)}, 0, 0, Form::vop3, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_truncated_vop2_src255", {vop2_word(3, 255)}, 0, 0, Form::vop2, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_truncated_vop1_src255", {vop1_word(1, 255)}, 0, 0, Form::vop1, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_truncated_sop1_src255", {sop1_word(3, 255)}, 0, 0, Form::sop1, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_truncated_mimg_nsa1", {mimg_word(0, 0, 1), 0}, 0, 0, Form::mimg, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_truncated_mtbuf", {mtbuf_word(0)}, 0, 0, Form::mtbuf, 0, 0, "", "truncated or misaligned gfx1013 instruction at byte 0"},
    {"refuse_flat_reserved_segment", {flat_word(3, 12), 0}, 0, 0, Form::flat, 0, 0, "", "reserved FLAT segment at byte 0"},
    {"refuse_flat_reserved_segment_pc8", {sopp_word(1), sopp_word(1), flat_word(3, 12), 0}, 8, 0, Form::flat, 0, 0, "", "reserved FLAT segment at byte 8"},
    {"refuse_unknown_format_39", {unknown_word(0x39), 0}, 0, 0, Form::vop1, 0, 0, "", "unknown gfx1013 instruction format at byte 0"},
    {"refuse_unknown_format_3b", {unknown_word(0x3b), 0}, 0, 0, Form::vop1, 0, 0, "", "unknown gfx1013 instruction format at byte 0"},
    {"refuse_unknown_format_3f", {unknown_word(0x3f), 0}, 0, 0, Form::vop1, 0, 0, "", "unknown gfx1013 instruction format at byte 0"},
    {"refuse_unknown_format_30_pc4", {sopp_word(1), unknown_word(0x30), 0}, 4, 0, Form::vop1, 0, 0, "", "unknown gfx1013 instruction format at byte 4"},
    {"refuse_unknown_vop3", {vop3_word(0x200), 0}, 0, 0, Form::vop3, 0x200, 8, "",
     "unknown gfx1013 opcode 512 at byte 0", "unknown_isa_opcode"},
    {"refuse_unknown_vopc_sdwa", {vopc_word(0x40, 249), 0}, 0, 0, Form::vopc, 0x40, 8, "",
     "unknown gfx1013 opcode 64 at byte 0", "unknown_isa_opcode"},
};

std::string pack_code(const Case& c) {
    std::string code;
    for (const std::uint32_t word : c.words) {
        for (unsigned byte = 0; byte < 4; ++byte)
            code.push_back(static_cast<char>((word >> (8 * byte)) & 0xffu));
    }
    if (c.byte_len != 0 && c.byte_len < code.size())
        code.resize(c.byte_len);
    return code;
}

void run_case(const Case& c) {
    const std::string code = pack_code(c);
    try {
        const auto got = instruction(std::string_view(code), c.pc);
        if (c.refusal != nullptr) {
            fail(c.name, "expected refusal \"" + std::string(c.refusal) + "\", got " +
                         std::string(form_name(got.form)) + " op " +
                         std::to_string(got.opcode));
            return;
        }
        if (got.form != c.form)
            fail(c.name, std::string("form is ") + form_name(got.form) + ", expected " +
                         form_name(c.form));
        if (got.opcode != c.opcode)
            fail(c.name, "opcode is " + std::to_string(got.opcode) + ", expected " +
                         std::to_string(c.opcode));
        if (got.size != c.size)
            fail(c.name, "size is " + std::to_string(got.size) + ", expected " +
                         std::to_string(c.size));
        if (got.name != std::string_view(c.name_str))
            fail(c.name, "name is \"" + std::string(got.name) + "\", expected \"" +
                         std::string(c.name_str) + "\"");
    } catch (const x2w::UnsupportedComputeShader& error) {
        if (c.refusal == nullptr) {
            fail(c.name, std::string("unexpected refusal: ") + error.what());
        } else if (std::string(error.what()).find(c.refusal) == std::string::npos) {
            fail(c.name, std::string("refusal is \"") + error.what() + "\", expected \"" +
                         c.refusal + "\"");
        } else if (!error.code || std::string_view(error.code) != c.refusal_code) {
            fail(c.name, std::string("expected refusal code ") + c.refusal_code);
        }
    } catch (const std::exception& error) {
        fail(c.name, std::string("unexpected exception: ") + error.what());
    }
    if (std::string_view(c.refusal_code) == "unknown_isa_opcode") {
        try {
            const auto probe = x2w::gfx1013::probe_instruction(code, c.pc);
            if (!probe.name.empty() || probe.form != c.form || probe.opcode != c.opcode || probe.size != c.size)
                fail(c.name, "expected a structurally decoded instruction with an empty mnemonic");
        } catch (const std::exception& error) {
            fail(c.name, std::string("unexpected probe exception: ") + error.what());
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: gfx1013_isa_check [<case>]\n");
        return 2;
    }
    unsigned total = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0)
            continue;
        ++total;
        run_case(c);
    }
    if (wanted != nullptr && total == 0) {
        std::fprintf(stderr, "FAIL: unknown case: %s\n", wanted);
        return 1;
    }
    if (g_failures != 0)
        return 1;
    if (wanted == nullptr)
        std::printf("PASS: gfx1013_isa: %u/%u cases passed\n", total, total);
    return 0;
}
