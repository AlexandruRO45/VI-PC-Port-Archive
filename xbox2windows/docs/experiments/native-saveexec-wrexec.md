# Remaining SOP1 `*_saveexec_*` and `*_wrexec_*` instructions in direct Compute DXIL

Issue #3296 (Refs #2935) lowers the remaining 12 SOP1 EXEC-mask instructions in
the direct Compute DXIL path (`src/gfx1013_direct_compute.inl`), updates
`uses_scc_after()` so `SCC` liveness treats all scalar mask and SAVEEXEC/WREXEC
definitions consistently, and updates `transfer()` in
`src/gfx1013_compute_native.cpp` so all wave32 `*_saveexec_b32` and
`*_wrexec_b32` instructions clear symbolic provenance on both the destination
register and `EXEC_LO`.

## Lowered Instructions

- **Wave32 (`SOP1`, 32-bit):**
  - `s_xor_saveexec_b32` (`0x3e`): `D = EXEC_LO; EXEC_LO = S0 ^ EXEC_LO`
  - `s_andn2_saveexec_b32` (`0x3f`): `D = EXEC_LO; EXEC_LO = S0 & ~EXEC_LO`
  - `s_orn2_saveexec_b32` (`0x40`): `D = EXEC_LO; EXEC_LO = S0 | ~EXEC_LO`
  - `s_nand_saveexec_b32` (`0x41`): `D = EXEC_LO; EXEC_LO = ~(S0 & EXEC_LO)`
  - `s_nor_saveexec_b32` (`0x42`): `D = EXEC_LO; EXEC_LO = ~(S0 | EXEC_LO)`
  - `s_xnor_saveexec_b32` (`0x43`): `D = EXEC_LO; EXEC_LO = ~(S0 ^ EXEC_LO)`
  - `s_andn1_saveexec_b32` (`0x44`): `D = EXEC_LO; EXEC_LO = ~S0 & EXEC_LO`
  - `s_orn1_saveexec_b32` (`0x45`): `D = EXEC_LO; EXEC_LO = ~S0 | EXEC_LO`
  - `s_andn1_wrexec_b32` (`0x46`): `EXEC_LO = ~S0 & EXEC_LO; D = EXEC_LO`
- **Wave64 (`SOP1`, 64-bit):**
  - `s_andn1_saveexec_b64` (`0x37`): `D = EXEC; EXEC = ~S0 & EXEC`
  - `s_orn1_saveexec_b64` (`0x38`): `D = EXEC; EXEC = ~S0 | EXEC`
  - `s_andn1_wrexec_b64` (`0x39`): `EXEC = ~S0 & EXEC; D = EXEC`

All 12 instructions update `SCC` from `(new_exec != 0)` across all participating
bits (`EXEC_LO` in wave32; both `EXEC_LO` and `EXEC_HI` in wave64).

## Destination & Mode Rules

- Newly lowered wave32 ops require `dst <= 107` (`SGPR` / `VCC`), refusing
  `M0`/`EXEC_LO` destinations with `unsupported wave32 SAVEEXEC destination`, and
  are restricted to wave32 compute shaders.
- `s_andn1_wrexec_b64` matches `s_andn2_wrexec_b64` rules (`compute && wave64`,
  even SGPR pair `<= 104` or `vcc` (`106`) for both `dst` and `src`); `exec`
  (`126`) as a destination, `m0` (`124`), odd SGPRs, and inline/literal
  sources (`> 107`) are still refused with `unsupported wave64 scalar operation`.
  `s_andn2_wrexec_b64` is additionally lowered in the narrow wave64 model
  (`compute && narrow_wave64`); `s_andn1_wrexec_b64` still needs `wave64`.

## Verification

- [native_saveexec_wrexec_check.py](../../tests/native_saveexec_wrexec_check.py)
  covers all 12 instructions across non-zero (`SCC = 1`), zero-result
  (`SCC = 0`), high-word-only (`SCC = 1` from `EXEC_HI`), `dst == src` aliasing,
  `vcc_lo`/`exec_lo`/inline/literal sources, partial-wave dispatches, and 8
  negative operand/mode refusal cases.
- CMake/CTest targets (`tests/cmake/native_saveexec_wrexec.cmake`):
  `native_saveexec_wrexec_ir`, `native_saveexec_wrexec_controls`, and
  `native_saveexec_wrexec_hardware`.

`tests/native_wrexec64_vcc_check.py controls|hardware`
(`ctest --preset dev --no-tests=error -R '^native_wrexec64_vcc_' -V`) covers
`s_andn2_wrexec_b64` and `s_andn1_wrexec_b64` with a `vcc` destination, a `vcc`
source, and in place (`vcc, vcc`): 12 wave64 dispatches with non-zero, zero,
and high-word-only results, checking the destination pair, the new `EXEC`
pair, `SCC`, and the lane-masking effect on the active-lane store. Its
controls compile the `vcc` destination, `vcc` source, and in-place forms and
check the DXIL uses `and`/`xor` on `i32` with `SCC` from `icmp ne i32`,
verify 9 invalid operand/mode refusals (`exec` destination, `m0`/odd/inline
`0`/literal sources, and the wave32 model), and check 5 reference mutants
differ. `transfer()` in `src/gfx1013_compute_native.cpp` already clears the
destination pair and both `EXEC` words for every `*_wrexec_b64` instruction,
so a `vcc` destination resets `VCC` symbolic state and `EXEC` symbols are
forgotten cleanly with no `transfer()` change; `a`/`ah` and `bl`/`bh` are all
read before any destination word is written, so in-place `vcc, vcc` keeps its
original inputs. The obsolete `vcc`-source refusals in
`tests/native_saveexec_wrexec_check.py` (`s_andn1_wrexec_b64 s24, vcc`) and
`tests/native_wrexec64_check.py` (`s_andn2_wrexec_b64 s24, vcc`) were replaced
with `m0`-source refusals (`m0` primed with `s_mov_b32 m0, 0` so the guard,
not `require_numeric`, refuses it).
