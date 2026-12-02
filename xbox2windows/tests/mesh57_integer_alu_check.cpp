// Synthetic gfx1013 words for the mesh integer ops the native mesh path now
// accepts. The mesh translator calls the existing ALU: a wrapping sub, the
// unsigned clamp select, (a & b) | c, or a sub plus a borrow bit. These checks
// decode the words and evaluate that result, including 0 - 1 == 0xFFFFFFFF.
#include "gfx1013_isa.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace {

enum class Kind { sub, subrev, sub_clamp, subrev_clamp, and_or, sub_co, subrev_co };

struct Lowered {
    std::uint32_t bits = 0;
    bool borrow = false;
};

int g_failures = 0;

void fail(const char* label, const std::string& detail)
{
    std::cerr << label << ": " << detail << '\n';
    ++g_failures;
}

constexpr std::uint32_t vop2(std::uint32_t op, std::uint32_t dst, std::uint32_t src0, std::uint32_t vsrc1)
{
    return (op << 25) | (dst << 17) | (vsrc1 << 9) | (src0 & 511u);
}

constexpr std::uint32_t vop3_word0(std::uint32_t op, std::uint32_t dst, bool clamp, std::uint32_t sdst = 0)
{
    return 0xd4000000u | (op << 16) | (clamp ? 0x8000u : 0u) | ((sdst & 127u) << 8) | (dst & 255u);
}

constexpr std::uint32_t vop3_word1(std::uint32_t src0, std::uint32_t src1, std::uint32_t src2 = 0)
{
    return (src0 & 511u) | ((src1 & 511u) << 9) | ((src2 & 511u) << 18);
}

constexpr std::uint32_t sdwa_ext(std::uint32_t src0, std::uint32_t dst_sel, std::uint32_t src0_sel, std::uint32_t src1_sel)
{
    return (src0 & 255u) | (dst_sel << 8) | (src0_sel << 16) | (src1_sel << 24);
}

constexpr std::uint32_t dpp_ext(std::uint32_t src0, std::uint32_t ctrl)
{
    return (src0 & 255u) | (ctrl << 8) | (1u << 18) | (0xfu << 24) | (0xfu << 28);
}

std::optional<std::uint32_t> source_bits(unsigned r, const std::uint32_t vgpr[8])
{
    if (r >= 256 && r < 264)
        return vgpr[r - 256];
    if (r >= 128 && r <= 192)
        return r - 128u;
    if (r >= 193 && r <= 208)
        return static_cast<std::uint32_t>(192u - r);
    return std::nullopt;
}

Lowered lower(Kind kind, std::uint32_t a, std::uint32_t b, std::uint32_t c)
{
    const bool rev = kind == Kind::subrev || kind == Kind::subrev_clamp || kind == Kind::subrev_co;
    const std::uint32_t left = rev ? b : a;
    const std::uint32_t right = rev ? a : b;
    const std::uint32_t difference = left - right;
    const bool borrow = left < right;
    if (kind == Kind::sub_clamp || kind == Kind::subrev_clamp)
        return {borrow ? 0u : difference, false};
    if (kind == Kind::and_or)
        return {(a & b) | c, false};
    if (kind == Kind::sub_co || kind == Kind::subrev_co)
        return {difference, borrow};
    return {difference, false};
}

bool decode_name(const char* label, const std::uint32_t* words, unsigned count, const char* expect)
{
    std::string code(count * 4u, '\0');
    std::memcpy(code.data(), words, code.size());
    const auto inst = x2w::gfx1013::instruction(code, 0);
    if (inst.name != expect || inst.size != count * 4u) {
        std::ostringstream out;
        out << "decoded '" << std::string(inst.name) << "' size " << inst.size
            << ", expected " << expect << " size " << (count * 4u);
        fail(label, out.str());
        return false;
    }
    return true;
}

bool run_case(const char* label, const char* expect, Kind kind, const std::uint32_t* words, unsigned count,
              const std::uint32_t vgpr[8])
{
    if (!decode_name(label, words, count, expect))
        return false;
    const std::uint32_t w0 = words[0];
    unsigned src[3] = {0, 0, 0};
    unsigned arity = 2;
    bool clamp = false;
    if ((w0 >> 31) == 0) {
        const unsigned src0 = w0 & 511u;
        const unsigned vsrc1 = (w0 >> 9) & 255u;
        if (src0 == 249) {
            if (count != 2) {
                fail(label, "SDWA word count");
                return false;
            }
            const std::uint32_t ext = words[1];
            const unsigned dst_sel = (ext >> 8) & 7u;
            const unsigned src0_sel = (ext >> 16) & 7u;
            const unsigned src1_sel = (ext >> 24) & 7u;
            if (dst_sel != 6 || src0_sel != 6 || src1_sel != 6 || (ext & 0x0800f800u) != 0) {
                fail(label, "SDWA select is not a full dword");
                return false;
            }
            src[0] = (ext & 255u) + 256u;
            src[1] = vsrc1 + 256u;
        } else if (src0 == 250) {
            if (count != 2) {
                fail(label, "DPP word count");
                return false;
            }
            src[0] = (words[1] & 255u) + 256u;
            src[1] = vsrc1 + 256u;
        } else {
            if (count != 1) {
                fail(label, "VOP2 word count");
                return false;
            }
            src[0] = src0;
            src[1] = vsrc1 + 256u;
        }
    } else if ((w0 & 0xfc000000u) == 0xd4000000u) {
        if (count != 2) {
            fail(label, "VOP3 word count");
            return false;
        }
        clamp = (w0 & 0x8000u) != 0;
        src[0] = words[1] & 511u;
        src[1] = (words[1] >> 9) & 511u;
        src[2] = (words[1] >> 18) & 511u;
        if (kind == Kind::and_or)
            arity = 3;
    } else {
        fail(label, "encoding");
        return false;
    }
    const bool wants_clamp = kind == Kind::sub_clamp || kind == Kind::subrev_clamp;
    if (clamp != wants_clamp) {
        fail(label, clamp ? "unexpected clamp" : "missing clamp");
        return false;
    }
    std::uint32_t value[3] = {};
    for (unsigned i = 0; i < arity; ++i) {
        const auto bits = source_bits(src[i], vgpr);
        if (!bits) {
            fail(label, "source is not an inline constant or a test VGPR");
            return false;
        }
        value[i] = *bits;
    }
    const Lowered result = lower(kind, value[0], value[1], value[2]);
    const bool rev = kind == Kind::subrev || kind == Kind::subrev_clamp || kind == Kind::subrev_co;
    const std::uint32_t left = rev ? value[1] : value[0];
    const std::uint32_t right = rev ? value[0] : value[1];
    if (kind == Kind::and_or) {
        if (result.bits != 0xffffffffu) {
            fail(label, "and-or result is not 0xFFFFFFFF");
            return false;
        }
    } else if (left != 0 || right != 1) {
        fail(label, "operands are not 0 - 1");
        return false;
    } else if (wants_clamp) {
        if (result.bits != 0u) {
            fail(label, "clamped 0 - 1 is not 0");
            return false;
        }
    } else if (result.bits != 0xffffffffu) {
        fail(label, "0 - 1 is not 0xFFFFFFFF");
        return false;
    }
    if ((kind == Kind::sub_co || kind == Kind::subrev_co) && !result.borrow) {
        fail(label, "0 - 1 did not borrow");
        return false;
    }
    const Lowered plain = lower(Kind::sub, 5u, 3u, 0u);
    const Lowered wrapped = lower(Kind::sub, 0u, 1u, 0u);
    const Lowered saturated = lower(Kind::sub_clamp, 0u, 1u, 0u);
    if (plain.bits != 2u || wrapped.bits != 0xffffffffu || saturated.bits != 0u) {
        fail(label, "formula self-check");
        return false;
    }
    return true;
}

bool sub_nc_vop2()
{
    const std::uint32_t words[] = {vop2(0x26u, 1u, 128u, 2u)};
    const std::uint32_t vgpr[8] = {0, 0, 1u};
    return run_case("v_sub_nc_u32 VOP2", "v_sub_nc_u32", Kind::sub, words, 1, vgpr);
}

bool sub_nc_vop3()
{
    const std::uint32_t words[] = {vop3_word0(0x126u, 1u, false), vop3_word1(128u, 129u)};
    const std::uint32_t vgpr[8] = {};
    return run_case("v_sub_nc_u32 VOP3", "v_sub_nc_u32", Kind::sub, words, 2, vgpr);
}

bool sub_nc_vop3_clamp()
{
    const std::uint32_t words[] = {vop3_word0(0x126u, 1u, true), vop3_word1(128u, 129u)};
    const std::uint32_t vgpr[8] = {};
    return run_case("v_sub_nc_u32 VOP3 clamp", "v_sub_nc_u32", Kind::sub_clamp, words, 2, vgpr);
}

bool sub_nc_sdwa()
{
    const std::uint32_t words[] = {vop2(0x26u, 1u, 249u, 3u), sdwa_ext(2u, 6u, 6u, 6u)};
    const std::uint32_t vgpr[8] = {0, 0, 0u, 1u};
    return run_case("v_sub_nc_u32 SDWA", "v_sub_nc_u32", Kind::sub, words, 2, vgpr);
}

bool sub_nc_dpp()
{
    const std::uint32_t words[] = {vop2(0x26u, 1u, 250u, 3u), dpp_ext(2u, 0xe4u)};
    const std::uint32_t vgpr[8] = {0, 0, 0u, 1u};
    return run_case("v_sub_nc_u32 DPP", "v_sub_nc_u32", Kind::sub, words, 2, vgpr);
}

bool subrev_nc_vop2()
{
    const std::uint32_t words[] = {vop2(0x27u, 1u, 129u, 2u)};
    const std::uint32_t vgpr[8] = {0, 0, 0u};
    return run_case("v_subrev_nc_u32 VOP2", "v_subrev_nc_u32", Kind::subrev, words, 1, vgpr);
}

bool subrev_nc_vop3()
{
    const std::uint32_t words[] = {vop3_word0(0x127u, 1u, false), vop3_word1(129u, 128u)};
    const std::uint32_t vgpr[8] = {};
    return run_case("v_subrev_nc_u32 VOP3", "v_subrev_nc_u32", Kind::subrev, words, 2, vgpr);
}

bool subrev_nc_vop3_clamp()
{
    const std::uint32_t words[] = {vop3_word0(0x127u, 1u, true), vop3_word1(129u, 128u)};
    const std::uint32_t vgpr[8] = {};
    return run_case("v_subrev_nc_u32 VOP3 clamp", "v_subrev_nc_u32", Kind::subrev_clamp, words, 2, vgpr);
}

bool subrev_nc_sdwa()
{
    const std::uint32_t words[] = {vop2(0x27u, 1u, 249u, 3u), sdwa_ext(2u, 6u, 6u, 6u)};
    const std::uint32_t vgpr[8] = {0, 0, 1u, 0u};
    return run_case("v_subrev_nc_u32 SDWA", "v_subrev_nc_u32", Kind::subrev, words, 2, vgpr);
}

bool subrev_nc_dpp()
{
    const std::uint32_t words[] = {vop2(0x27u, 1u, 250u, 3u), dpp_ext(2u, 0xe4u)};
    const std::uint32_t vgpr[8] = {0, 0, 1u, 0u};
    return run_case("v_subrev_nc_u32 DPP", "v_subrev_nc_u32", Kind::subrev, words, 2, vgpr);
}

bool and_or_vop3()
{
    const std::uint32_t words[] = {vop3_word0(0x371u, 1u, false), vop3_word1(128u, 129u, 193u)};
    const std::uint32_t vgpr[8] = {};
    return run_case("v_and_or_b32 VOP3", "v_and_or_b32", Kind::and_or, words, 2, vgpr);
}

bool sub_co_vop3()
{
    const std::uint32_t words[] = {vop3_word0(0x310u, 1u, false, 106u), vop3_word1(128u, 129u)};
    const std::uint32_t vgpr[8] = {};
    return run_case("v_sub_co_u32 VOP3", "v_sub_co_u32", Kind::sub_co, words, 2, vgpr);
}

bool subrev_co_vop3()
{
    const std::uint32_t words[] = {vop3_word0(0x319u, 1u, false, 106u), vop3_word1(129u, 128u)};
    const std::uint32_t vgpr[8] = {};
    return run_case("v_subrev_co_u32 VOP3", "v_subrev_co_u32", Kind::subrev_co, words, 2, vgpr);
}

bool mesh_whitelist(const char* root)
{
    if (!root) {
        fail("mesh whitelist", "missing repository root");
        return false;
    }
    const std::string path = std::string(root) + "/src/gfx1013_direct_mesh.inl";
    std::ifstream in(path);
    std::ostringstream text;
    text << in.rdbuf();
    if (!in) {
        fail("mesh whitelist", "could not read " + path);
        return false;
    }
    const std::string source = text.str();
    const char* names[] = {
        "v_sub_nc_u32", "v_subrev_nc_u32", "v_sub_co_u32", "v_subrev_co_u32", "v_and_or_b32",
    };
    for (const char* name : names) {
        const std::string needle = std::string("i.name==\"") + name + "\"";
        if (source.find(needle) == std::string::npos) {
            fail("mesh whitelist", std::string(name) + " is not accepted");
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    const char* root = argc > 1 ? argv[1] : nullptr;
    sub_nc_vop2();
    sub_nc_vop3();
    sub_nc_vop3_clamp();
    sub_nc_sdwa();
    sub_nc_dpp();
    subrev_nc_vop2();
    subrev_nc_vop3();
    subrev_nc_vop3_clamp();
    subrev_nc_sdwa();
    subrev_nc_dpp();
    and_or_vop3();
    sub_co_vop3();
    subrev_co_vop3();
    mesh_whitelist(root);
    if (g_failures) {
        std::cerr << g_failures << " mesh integer ALU check(s) failed\n";
        return 1;
    }
    return 0;
}
