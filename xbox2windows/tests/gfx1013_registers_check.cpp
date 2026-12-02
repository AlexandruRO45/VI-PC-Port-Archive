// Unit tests for the named GFX10 register codes and operand encodings in
// src/gfx1013_registers.h. The values are pinned at compile time; the
// cases below check the predicates at their boundaries. Header-only,
// portable C++17, no device.
//
// Usage: gfx1013_registers_check [<case>]
//   (no case runs every case; --case <case> is accepted too)

#include <cstdio>
#include <cstring>

#include "gfx1013_registers.h"

namespace reg = x2w::gfx1013::reg;
namespace operand = x2w::gfx1013::operand;

// GFX10 ISA values. A change here changes every translator that uses them.
static_assert(reg::last_general_sgpr == 105, "s105 is the last general SGPR");
static_assert(reg::vcc_lo == 106 && reg::vcc_hi == 107, "VCC is s106:s107");
static_assert(reg::m0 == 124, "M0 is code 124");
static_assert(reg::null == 125, "NULL is code 125");
static_assert(reg::exec_lo == 126 && reg::exec_hi == 127, "EXEC is s126:s127");
static_assert(reg::sgpr_count == 128, "scalar register codes are 0..127");
static_assert(reg::scc_slot == reg::sgpr_count, "the SCC slot follows the SGPR codes");
static_assert(operand::zero == 128 && operand::int_pos_last == 192, "inline 0..64 are 128..192");
static_assert(operand::int_neg_first == 193 && operand::int_neg_last == 208, "inline -1..-16 are 193..208");
static_assert(operand::float_first == 240 && operand::float_last == 248, "inline floats are 240..248");
static_assert(operand::vccz == 251 && operand::execz == 252 && operand::scc == 253, "VCCZ, EXECZ, SCC");
static_assert(operand::literal == 255, "a trailing literal is operand 255");
static_assert(operand::vgpr_base == 256, "VGPR operands start at 256");
// The register codes are also operand codes; operand 128 is a constant, not a register.
static_assert(reg::exec_hi < operand::zero, "register codes precede the inline constants");

namespace {

int g_failures = 0;

void expect(bool ok, const char* what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: gfx1013_registers: %s\n", what);
        ++g_failures;
    }
}

void general_sgpr()
{
    expect(reg::is_general_sgpr(0), "s0 is general");
    expect(reg::is_general_sgpr(105), "s105 is general");
    expect(!reg::is_general_sgpr(reg::vcc_lo), "VCC_LO is not general");
    expect(!reg::is_general_sgpr(reg::m0), "M0 is not general");
    expect(!reg::is_general_sgpr(reg::exec_hi), "EXEC_HI is not general");
}

void inline_int()
{
    expect(!operand::is_inline_int(reg::exec_hi), "EXEC_HI is not an inline integer");
    expect(operand::is_inline_int(operand::zero), "128 is inline 0");
    expect(operand::is_inline_int(operand::int_pos_last), "192 is inline 64");
    expect(operand::is_inline_int(operand::int_neg_first), "193 is inline -1");
    expect(operand::is_inline_int(operand::int_neg_last), "208 is inline -16");
    expect(!operand::is_inline_int(209), "209 is reserved");
    expect(!operand::is_inline_int(operand::float_first), "240 is a float constant");
}

void vgpr()
{
    expect(!operand::is_vgpr(operand::literal), "255 is the literal");
    expect(operand::is_vgpr(operand::vgpr_base), "256 is v0");
    expect(operand::is_vgpr(511), "511 is v255");
    expect(!operand::is_vgpr(512), "512 is past the VGPR operands");
}

struct Case {
    const char* name;
    void (*run)();
};

const Case kCases[] = {
    {"general_sgpr", general_sgpr},
    {"inline_int", inline_int},
    {"vgpr", vgpr},
};

} // namespace

int main(int argc, char** argv)
{
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: gfx1013_registers_check [--case] <case>\n");
        return 1;
    }
    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: gfx1013_registers %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    return g_failures == 0 ? 0 : 1;
}
