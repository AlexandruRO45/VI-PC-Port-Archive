# Direct DXIL `s_quadmask_b32` and `s_quadmask_b64`

Lowers `s_quadmask_b32` (SOP1 `0x2c`) and `s_quadmask_b64` (SOP1 `0x2d`) in the
native direct-DXIL compute path (`src/gfx1013_direct_compute.inl`), packing one
bit per non-zero 4-bit quad (`bits[7:0]` for `b32`, `bits[15:0]` with zeroed
high dword for `b64`) and setting `SCC = (D != 0)`.

`s_quadmask_b64` accepts `VCC` (`s106`) as the destination alongside aligned
SGPR pairs, and `VCC` (`s106`) or `EXEC` (`s126`) as the 64-bit `S0` source
alongside aligned SGPR pairs. The source pair is read before the destination
pair is written, so in-place `s_quadmask_b64 vcc, vcc` is safe. `EXEC`
(`s126`) as destination, `M0` (`s124`) and odd SGPRs are still refused.

## Scope

- Covers 8 32-bit cases for `s_quadmask_b32` and 4 64-bit cases (including
  hi-only non-zero and in-place destination aliasing) for `s_quadmask_b64`.
- `tests/native_s_quadmask_vcc_exec_check.py` covers 12 further `s_quadmask_b64`
  cases in wave64 (plus the mixed-EXEC and in-place-VCC cases in wave32):
  `EXEC` sources (zero, low-only, high-only, mixed, all-ones), `VCC` sources
  (zero, low-only, high-only, mixed), `VCC` as destination from `EXEC` and
  in-place from `VCC`, each with `SCC = (out_lo != 0)` primed opposite so the
  quadmask must write SCC itself.
- Refuses odd destination or odd source SGPR pairs on `s_quadmask_b64`.
- Negative controls: requiring all 4 quad bits set and ignoring the high dword
  of `s_quadmask_b64` each differ from the reference.
- Does not establish full-game execution.

## Reproduction

```powershell
.\tools\dev.ps1
cmake --preset dev
cmake --build --preset dev --target compile_dxil native_store_replay
ctest --preset dev --no-tests=error -R '^native_s_quadmask_' -V
ctest --preset dev --no-tests=error -R '^native_s_quadmask_vcc_exec_' -V
```
