# Direct DXIL `v_min3_f16`, `v_max3_f16` and `v_med3_f16`

Lowers the VOP3 opcodes `v_min3_f16` (`0x351`), `v_max3_f16` (`0x354`) and
`v_med3_f16` (`0x357`) in the native direct-DXIL path
(`src/gfx1013_direct_compute.inl`) for Compute and Pixel shaders. The
operations use 32-bit integer IEEE-754 binary16 ordering, without float
conversion.

## Scope

- Two-operand min/max follows `minNum`/`maxNum`: a single NaN returns the
  other operand, two NaNs return the canonical `0x7e00`, and `-0.0h` orders
  below `+0.0h`. `v_min3_f16` and `v_max3_f16` apply it twice.
- `v_med3_f16` returns the median when no source is NaN. When any source is
  NaN it returns `min(min(a, b), c)`, as in the Python reference model.
- Sources: VGPRs, SGPRs, the 32-bit literal, inline integers (`128..208`) and
  the inline binary16 float constants (`240..248`). VOP3 `abs`/`neg` per source,
  `clamp` (NaN and negative results to `+0.0h`, results above `1.0h` to `1.0h`),
  `op_sel[2:0]` high-half reads of VGPR sources, and `op_sel[3]` writes to
  `D[31:16]`. The other destination half is preserved.
- Refuses non-VOP3, SDWA, DPP and permuted forms, `omod`, high-half `op_sel`
  on a non-VGPR source, other special scalar sources (such as `vcc_lo`), a
  binary16 denormal mode other than "preserve" (for example `s_denorm_mode 3`,
  which flushes binary16 denormals), and a
  MODE write reached through a conditional branch
  (`unsupported binary16 min3/max3/med3 denormal mode`).
- `native_minmax_med3_f16_ir` evaluates the emitted IR on CPU against the
  Python reference model for 29 cases and checks 7 refusal diagnostics.
  `_controls` compiles the same cases to DXIL and checks that the refusals
  produce no output. `_compute_hardware` replays the cases on a hardware
  adapter, including a partial EXEC mask. `_pixel_warp` and `_pixel_hardware`
  draw the cases that use a full EXEC mask.
- WARP covers the Pixel path only. No WARP variant of the Compute test is
  registered.
- Does not establish full startup of the application.

## Reproduction

```powershell
.\tools\dev.ps1
cmake --preset dev
cmake --build --preset dev --target native_compute_ir_dump compile_dxil native_store_replay offscreen_check
ctest --preset dev --no-tests=error -R '^native_minmax_med3_f16_' -V
```

The `_hardware` tests return 77 (capability skip) when no hardware adapter is
available.
