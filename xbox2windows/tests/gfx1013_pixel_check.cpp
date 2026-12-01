// Unit and mutation tests for x2w::translate_gfx1013_constant_pixel
// and x2w::direct_gfx1013_constant_pixel (src/gfx1013_pixel.cpp,
// Refs #1149).
//
// The check calls both entry points directly on synthetic programs
// built with the helpers below. No GPU, no device, no dxc.exe and
// no Windows header is needed: the check is portable C++17 and
// links only src/gfx1013_pixel.cpp.
//
// Usage: gfx1013_pixel_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead
// of passing silently. A valid case pins the exact HLSL string
// ("float4 main() : SV_Target0 { return asfloat(uint4(...)); }")
// and the exact DXIL 1.0 module (target triple "dxil-ms-dx",
// dx.op.storeOutput.f32, float bitcast (i32 ... to float),
// !dx.shaderModel = !{!"ps", i32 6, i32 0}); a refusal case pins
// the exact std::runtime_error substring, "<reason> at <pc>".
//
// Word layout (see decode_color() in src/gfx1013_pixel.cpp):
// - v_mov_b32 is 0x7e000200 | dst << 17 | src, where src is the
//   9-bit operand in bits 0..8 and dst is the VGPR in bits 17..24.
//   src 128..192 is the inline integer src - 128 (0..64),
//   src 193..208 is the negative inline integer 192 - src
//   (-1..-16, as a uint32_t), src 240..247 is an inline float
//   from the table below (0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0,
//   -4.0), src 255 reads the trailing 32-bit literal dword, and
//   src 256..511 copies VGPR src - 256. Every other src is
//   unresolved.
// - MRT0 export is 0xf800180f with a second word holding the
//   VGPR for each channel in bytes 0..3 (channel 0 in the low
//   byte); s_endpgm is 0xbf810000 and must be the final word.
//
// Note on the empty program: the decoder only reads a word when
// at least one byte remains, so an empty program never reaches
// the truncated-program throw and instead throws "missing final
// MRT0 export or s_endpgm" (with no byte offset).

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gfx1013_pixel.h"

namespace {

int g_failures = 0;

void fail(const char* name, const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", name, message.c_str());
    ++g_failures;
}

using Words = std::vector<std::uint32_t>;

constexpr std::uint32_t mov(std::uint32_t d, std::uint32_t s) {
    return 0x7e000200u | (d << 17) | s;
}

Words export_words(std::uint32_t c0, std::uint32_t c1, std::uint32_t c2,
                   std::uint32_t c3) {
    return {0xf800180fu, c0 | (c1 << 8) | (c2 << 16) | (c3 << 24), 0xbf810000u};
}

void append(Words& out, const Words& in) { out.insert(out.end(), in.begin(), in.end()); }

// Four v_mov_b32 into v0..v3 from the same source, then the MRT0
// export of v0..v3 and s_endpgm. A 255 source reads one literal
// dword per destination.
Words uniform(std::uint32_t src, std::uint32_t literal = 0) {
    Words w;
    for (std::uint32_t d = 0; d < 4; ++d) {
        w.push_back(mov(d, src));
        if (src == 255)
            w.push_back(literal);
    }
    append(w, export_words(0, 1, 2, 3));
    return w;
}

constexpr std::uint32_t kFloats[]{0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u,
                                  0x40000000u, 0xc0000000u, 0x40800000u, 0xc0800000u};

std::string hlsl_for(const std::array<std::uint32_t, 4>& values) {
    std::string out = "float4 main() : SV_Target0 { return asfloat(uint4(";
    for (const std::uint32_t value : values)
        out += std::to_string(value) + "u,";
    out.back() = ')';
    return out + "); }";
}

std::string dxil_for(const std::array<std::uint32_t, 4>& values) {
    std::string out = "target triple = \"dxil-ms-dx\"\ndefine void @main() {\n";
    for (unsigned c = 0; c < values.size(); ++c)
        out += "  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 " +
               std::to_string(c) + ", float bitcast (i32 " +
               std::to_string(values[c]) + " to float))\n";
    out += R"X2W(  ret void
}
declare void @dx.op.storeOutput.f32(i32,i32,i32,i8,float) nounwind
!llvm.ident = !{!0}
!dx.version = !{!1}
!dx.valver = !{!1}
!dx.shaderModel = !{!2}
!dx.viewIdState = !{!3}
!dx.entryPoints = !{!4}
!0 = !{!"x2w"}
!1 = !{i32 1, i32 0}
!2 = !{!"ps", i32 6, i32 0}
!3 = !{[2 x i32] [i32 0, i32 4]}
!4 = !{void ()* @main, !"main", !5, null, null}
!5 = !{null, !6, null}
!6 = !{!7}
!7 = !{i32 0, !"SV_Target", i8 9, i8 16, !8, i8 0, i32 1, i8 4, i32 0, i8 0, !9}
!8 = !{i32 0}
!9 = !{i32 3, i32 15}
)X2W";
    return out;
}

// The base program, pinned literally as well as through the
// computed helpers: v0 = 0, v1 = 1, v2 = 2.0, v3 = 1.0 (literal).
const char* kBaseHlsl =
    "float4 main() : SV_Target0 { return asfloat(uint4(0u,1u,1073741824u,1065353216u)); }";
const char* kBaseDxil = R"X2W(target triple = "dxil-ms-dx"
define void @main() {
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 0, float bitcast (i32 0 to float))
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 1, float bitcast (i32 1 to float))
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 2, float bitcast (i32 1073741824 to float))
  call void @dx.op.storeOutput.f32(i32 5, i32 0, i32 0, i8 3, float bitcast (i32 1065353216 to float))
  ret void
}
declare void @dx.op.storeOutput.f32(i32,i32,i32,i8,float) nounwind
!llvm.ident = !{!0}
!dx.version = !{!1}
!dx.valver = !{!1}
!dx.shaderModel = !{!2}
!dx.viewIdState = !{!3}
!dx.entryPoints = !{!4}
!0 = !{!"x2w"}
!1 = !{i32 1, i32 0}
!2 = !{!"ps", i32 6, i32 0}
!3 = !{[2 x i32] [i32 0, i32 4]}
!4 = !{void ()* @main, !"main", !5, null, null}
!5 = !{null, !6, null}
!6 = !{!7}
!7 = !{i32 0, !"SV_Target", i8 9, i8 16, !8, i8 0, i32 1, i8 4, i32 0, i8 0, !9}
!8 = !{i32 0}
!9 = !{i32 3, i32 15}
)X2W";

struct Case {
    std::string name;
    Words words;
    unsigned byte_len;  // 0 means words.size() * 4; smaller truncates,
                        // larger zero-pads to that length.
    std::array<std::uint32_t, 4> values;  // valid cases only.
    const char* hlsl;     // nullptr for a computed valid case.
    const char* dxil;     // nullptr for a computed valid case.
    const char* refusal;  // nullptr for a valid case.
};

std::string case_name(const char* prefix, std::uint32_t number) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%s%u", prefix, number);
    return buffer;
}

std::string literal_name(std::uint32_t literal) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "valid_literal_%08x", literal);
    return buffer;
}

std::vector<Case> cases() {
    std::vector<Case> all;
    // Valid paths: every inline integer 128..192 (value src - 128),
    // every negative inline integer 193..208 (value 192 - src as a
    // uint32_t, i.e. -1..-16), and every inline float 240..247.
    for (std::uint32_t src = 128; src <= 192; ++src) {
        const std::uint32_t value = src - 128;
        all.push_back({case_name("valid_inline_int_", src), uniform(src), 0,
                       {value, value, value, value}, nullptr, nullptr, nullptr});
    }
    for (std::uint32_t src = 193; src <= 208; ++src) {
        const std::uint32_t value = 192u - src;
        all.push_back({case_name("valid_inline_neg_", src), uniform(src), 0,
                       {value, value, value, value}, nullptr, nullptr, nullptr});
    }
    for (std::uint32_t src = 240; src <= 247; ++src) {
        const std::uint32_t value = kFloats[src - 240];
        all.push_back({case_name("valid_inline_float_", src), uniform(src), 0,
                       {value, value, value, value}, nullptr, nullptr, nullptr});
    }
    // 32-bit literals (src == 255), including the edge encodings:
    // 0, 1, +inf, -inf, quiet NaN, signalling NaN, -0.0, the
    // smallest denormal, a mid-range bit pattern and all-ones.
    for (const std::uint32_t literal :
         {0x00000000u, 0x00000001u, 0x12345678u, 0x3f800000u, 0xbf800000u,
          0x7f800000u, 0xff800000u, 0x7fc00000u, 0x7f800001u, 0x80000000u,
          0xdeadbeefu, 0xffffffffu}) {
        all.push_back({literal_name(literal), uniform(255, literal), 0,
                       {literal, literal, literal, literal}, nullptr, nullptr,
                       nullptr});
    }
    {
        // Base program, pinned literally: v0 = 0 (inline int),
        // v1 = 1 (inline int), v2 = 2.0 (inline float 244),
        // v3 = 1.0 (literal 0x3f800000).
        Words w{mov(0, 128), mov(1, 129), mov(2, 244), mov(3, 255), 0x3f800000u};
        append(w, export_words(0, 1, 2, 3));
        all.push_back({"valid_base_distinct", w, 0, {0, 1, 1073741824u, 1065353216u},
                       kBaseHlsl, kBaseDxil, nullptr});
    }
    {
        // VGPR copy (src >= 256), chained: v1 copies v0, v2 copies
        // v1, v3 copies v0; all channels are 0.
        Words w{mov(0, 128), mov(1, 256), mov(2, 257), mov(3, 256)};
        append(w, export_words(0, 1, 2, 3));
        all.push_back({"valid_vgpr_copy_chain", w, 0, {0, 0, 0, 0}, nullptr, nullptr,
                       nullptr});
    }
    {
        // VGPR overwrite: v0 is written twice (0, then 2) and v1
        // copies the new v0; v3 copies v2 (1).
        Words w{mov(0, 128), mov(0, 130), mov(1, 256), mov(2, 129), mov(3, 258)};
        append(w, export_words(0, 1, 2, 3));
        all.push_back({"valid_vgpr_overwrite", w, 0, {2, 2, 1, 1}, nullptr, nullptr,
                       nullptr});
    }
    {
        // Export selecting the same VGPR for every channel.
        Words w{mov(0, 128), mov(1, 129), mov(2, 130), mov(3, 131)};
        append(w, export_words(2, 2, 2, 2));
        all.push_back({"valid_export_repeated", w, 0, {2, 2, 2, 2}, nullptr, nullptr,
                       nullptr});
    }
    {
        // Export selecting the VGPRs in reverse order.
        Words w{mov(0, 128), mov(1, 129), mov(2, 130), mov(3, 131)};
        append(w, export_words(3, 2, 1, 0));
        all.push_back({"valid_export_swizzle", w, 0, {3, 2, 1, 0}, nullptr, nullptr,
                       nullptr});
    }
    {
        // High VGPR destinations (v200..v203) and export bytes.
        Words w{mov(200, 128), mov(201, 129), mov(202, 244), mov(203, 255),
                0x3f800000u};
        append(w, export_words(200, 201, 202, 203));
        all.push_back({"valid_export_high_vgpr", w, 0, {0, 1, 1073741824u, 1065353216u},
                       nullptr, nullptr, nullptr});
    }
    {
        // Mixed sources in one program: inline int, negative
        // inline int (-8), inline float (-2.0) and a literal (42).
        Words w{mov(0, 130), mov(1, 200), mov(2, 245), mov(3, 255), 42u};
        append(w, export_words(0, 1, 2, 3));
        all.push_back({"valid_mixed_sources", w, 0, {2, 4294967288u, 3221225472u, 42},
                       nullptr, nullptr, nullptr});
    }
    // Refusals: exact "<reason> at <pc>", except the final
    // missing-export refusal, which carries no byte offset.
    all.push_back({"refuse_truncated_single_byte", {0x00000000u}, 1, {}, nullptr,
                   nullptr, "truncated pixel program at 0"});
    all.push_back({"refuse_truncated_tail_1byte", {mov(0, 128)}, 5, {}, nullptr,
                   nullptr, "truncated pixel program at 4"});
    all.push_back({"refuse_truncated_tail_2byte", {mov(0, 128)}, 6, {}, nullptr,
                   nullptr, "truncated pixel program at 4"});
    all.push_back({"refuse_truncated_tail_3byte", {mov(0, 128)}, 7, {}, nullptr,
                   nullptr, "truncated pixel program at 4"});
    all.push_back({"refuse_truncated_missing_literal", {mov(0, 255)}, 0, {}, nullptr,
                   nullptr, "truncated pixel program at 4"});
    all.push_back({"refuse_truncated_missing_export_sources",
                   {mov(0, 128), 0xf800180fu}, 0, {}, nullptr, nullptr,
                   "truncated pixel program at 8"});
    all.push_back({"refuse_unsupported_bad_opcode", {0xdeadbeefu}, 0, {}, nullptr,
                   nullptr, "unsupported pixel instruction at 0"});
    all.push_back({"refuse_unsupported_endpgm_before_export", {0xbf810000u}, 0, {},
                   nullptr, nullptr, "unsupported pixel instruction at 0"});
    all.push_back({"refuse_unsupported_bad_opcode_after_mov",
                   {mov(0, 128), 0x00000000u}, 0, {}, nullptr, nullptr,
                   "unsupported pixel instruction at 4"});
    {
        Words w{mov(0, 128)};
        append(w, export_words(0, 0, 0, 0));
        w.push_back(0xdeadbeefu);
        all.push_back({"refuse_expected_final_bad_opcode_after_export", w, 0, {},
                       nullptr, nullptr, "expected final s_endpgm at 12"});
    }
    {
        Words w{mov(0, 128)};
        append(w, export_words(0, 0, 0, 0));
        w.push_back(mov(1, 129));
        all.push_back({"refuse_expected_final_mov_after_export", w, 0, {}, nullptr,
                       nullptr, "expected final s_endpgm at 12"});
    }
    {
        Words w{mov(0, 128)};
        append(w, export_words(0, 0, 0, 0));
        w.push_back(mov(1, 129));
        all.push_back({"refuse_expected_final_trailing_after_endpgm", w, 0, {},
                       nullptr, nullptr, "expected final s_endpgm at 12"});
    }
    // Unresolved v_mov sources: every gap in the operand map
    // (0..105, 106..127, 209..239, 248..254), one representative
    // per gap end, plus a non-zero offset and a copy of an
    // uninitialized VGPR.
    for (const std::uint32_t src : {0u, 105u, 106u, 127u, 209u, 239u, 248u, 254u}) {
        all.push_back({case_name("refuse_unresolved_src_", src), {mov(0, src)}, 0, {},
                       nullptr, nullptr, "unresolved v_mov source at 0"});
    }
    all.push_back({"refuse_unresolved_src_at_4", {mov(0, 128), mov(1, 0)}, 0, {},
                   nullptr, nullptr, "unresolved v_mov source at 4"});
    all.push_back({"refuse_unresolved_uninitialized_vgpr",
                   {mov(0, 128), mov(1, 261)}, 0, {}, nullptr, nullptr,
                   "unresolved v_mov source at 4"});
    all.push_back({"refuse_uninitialized_export_v0",
                   {0xf800180fu, 0x03020100u, 0xbf810000u}, 0, {}, nullptr, nullptr,
                   "uninitialized export VGPR at 0"});
    all.push_back({"refuse_uninitialized_export_v1",
                   {mov(0, 128), 0xf800180fu, 0x03020100u, 0xbf810000u}, 0, {},
                   nullptr, nullptr, "uninitialized export VGPR at 4"});
    all.push_back({"refuse_uninitialized_export_v3",
                   {mov(0, 128), mov(1, 129), mov(2, 130), 0xf800180fu, 0x03020100u,
                    0xbf810000u},
                   0, {}, nullptr, nullptr, "uninitialized export VGPR at 12"});
    all.push_back({"refuse_missing_empty", {}, 0, {}, nullptr, nullptr,
                   "missing final MRT0 export or s_endpgm"});
    all.push_back({"refuse_missing_mov_only", {mov(0, 128)}, 0, {}, nullptr, nullptr,
                   "missing final MRT0 export or s_endpgm"});
    {
        Words w{mov(0, 128), mov(1, 129), mov(2, 130), mov(3, 131), 0xf800180fu,
                0x03020100u};
        all.push_back({"refuse_missing_export_only", w, 0, {}, nullptr, nullptr,
                       "missing final MRT0 export or s_endpgm"});
    }
    return all;
}

std::string pack_code(const Case& c) {
    std::string code;
    for (const std::uint32_t word : c.words) {
        for (unsigned byte = 0; byte < 4; ++byte)
            code.push_back(static_cast<char>((word >> (8 * byte)) & 0xffu));
    }
    if (c.byte_len != 0 && c.byte_len < code.size())
        code.resize(c.byte_len);
    while (c.byte_len != 0 && code.size() < c.byte_len)
        code.push_back('\0');
    return code;
}

void expect_refusal(const char* name, const std::string& code, const char* refusal,
                    bool direct) {
    try {
        if (direct)
            (void)x2w::direct_gfx1013_constant_pixel(std::string_view(code));
        else
            (void)x2w::translate_gfx1013_constant_pixel(std::string_view(code));
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(refusal) == std::string::npos)
            fail(name, std::string(direct ? "direct refusal is \"" : "refusal is \"") +
                         error.what() + "\", expected \"" + refusal + "\"");
        return;
    }
    fail(name, std::string(direct ? "direct entry point accepted a program that must "
                                   "refuse \"" :
                                   "expected refusal \"") +
                   refusal + "\"");
}

void run_case(const Case& c) {
    const std::string code = pack_code(c);
    if (c.refusal != nullptr) {
        expect_refusal(c.name.c_str(), code, c.refusal, false);
        expect_refusal(c.name.c_str(), code, c.refusal, true);
        return;
    }
    const std::string expected_hlsl =
        c.hlsl != nullptr ? std::string(c.hlsl) : hlsl_for(c.values);
    const std::string expected_dxil =
        c.dxil != nullptr ? std::string(c.dxil) : dxil_for(c.values);
    try {
        const std::string got = x2w::translate_gfx1013_constant_pixel(std::string_view(code));
        if (got != expected_hlsl)
            fail(c.name.c_str(), "hlsl is \"" + got + "\", expected \"" + expected_hlsl +
                                     "\"");
    } catch (const std::runtime_error& error) {
        fail(c.name.c_str(), std::string("unexpected refusal: ") + error.what());
    }
    try {
        const std::string got = x2w::direct_gfx1013_constant_pixel(std::string_view(code));
        if (got != expected_dxil)
            fail(c.name.c_str(), "dxil differs:\n--- got ---\n" + got +
                                     "--- expected ---\n" + expected_dxil);
    } catch (const std::runtime_error& error) {
        fail(c.name.c_str(), std::string("unexpected direct refusal: ") + error.what());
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
        std::fprintf(stderr, "usage: gfx1013_pixel_check [<case>]\n");
        return 2;
    }
    const auto all = cases();
    unsigned total = 0;
    for (const Case& c : all) {
        if (wanted != nullptr && c.name != wanted)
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
        std::printf("PASS: gfx1013_pixel: %u/%u cases passed\n", total, total);
    return 0;
}
