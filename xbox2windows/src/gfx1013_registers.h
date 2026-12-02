#pragma once
// Named GFX10 (RDNA2) scalar register codes and ISA operand encodings.
//
// Three different number spaces use the same small integers, so keep them apart:
//   * reg:     a scalar register code 0..127 (SDST/SBASE/SADDR fields and the index
//              into a 128-entry SGPR state array). 106/107 are VCC, 124 is M0,
//              126/127 are EXEC; 0..105 are the general SGPRs.
//   * operand: an ISA source operand 0..511 (SSRC/SRC0 fields). 0..127 are the same
//              register codes, 128..255 are inline constants and special values
//              (128 is the constant 0, not a register), 256..511 are VGPRs.
//   * slot:    a translator-internal index. Some frontends keep SCC in slot 128 of
//              their scalar state, which collides with operand 128 (constant 0);
//              reg::scc_slot names that slot so it is never read as an operand.
// The values are plain constexpr unsigned so a substitution keeps the generated
// code byte-identical.

namespace x2w::gfx1013 {

namespace reg {
inline constexpr unsigned last_general_sgpr = 105;
inline constexpr unsigned vcc_lo = 106;
inline constexpr unsigned vcc_hi = 107;
inline constexpr unsigned m0 = 124;
inline constexpr unsigned null = 125;
inline constexpr unsigned exec_lo = 126;
inline constexpr unsigned exec_hi = 127;
inline constexpr unsigned sgpr_count = 128;
inline constexpr unsigned scc_slot = 128;

constexpr bool is_general_sgpr(unsigned code) { return code <= last_general_sgpr; }
} // namespace reg

namespace operand {
inline constexpr unsigned zero = 128;
inline constexpr unsigned int_pos_last = 192;
inline constexpr unsigned int_neg_first = 193;
inline constexpr unsigned int_neg_last = 208;
inline constexpr unsigned float_first = 240;
inline constexpr unsigned float_last = 248;
inline constexpr unsigned vccz = 251;
inline constexpr unsigned execz = 252;
inline constexpr unsigned scc = 253;
inline constexpr unsigned literal = 255;
inline constexpr unsigned vgpr_base = 256;

constexpr bool is_inline_int(unsigned code) { return code >= zero && code <= int_neg_last; }
constexpr bool is_vgpr(unsigned code) { return code >= vgpr_base && code < 2 * vgpr_base; }
} // namespace operand

} // namespace x2w::gfx1013
