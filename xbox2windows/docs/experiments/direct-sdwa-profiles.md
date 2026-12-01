# Direct-compute SDWA profiles for lowered binary16, frexp and conversion ops

Refs #3224, #2935. The `unimplemented direct SDWA operand profile` diagnostic
(`src/gfx1013_compute_native.cpp`) was ranked #8 in the #3224 census at 24,469
dispatches. This change admits the SDWA forms of 21 VOP1/VOP2 opcodes across
34 new SDWA test profiles (46 profiles in total, with the twelve from the
[earlier SDWA note](native-sdwa-lowered-vop1-vop2.md)), for operations whose
base operations already have direct-compute lowering. Graphics translation
still refuses all of these SDWA forms.

| Class | Profiles |
|---|---|
| Binary16 unary | `v_floor_f16`, `v_ceil_f16`, `v_trunc_f16`, `v_rndne_f16`, `v_fract_f16`, `v_frexp_mant_f16`, `v_frexp_exp_i16_f16` |
| Binary16 conversion | `v_cvt_f16_u16`, `v_cvt_f16_i16`, `v_cvt_u16_f16`, `v_cvt_i16_f16`, `v_cvt_norm_i16_f16`, `v_cvt_norm_u16_f16` |
| Binary16 binary | `v_max_f16`, `v_min_f16`, `v_ldexp_f16` |
| Binary32 | `v_frexp_mant_f32`, `v_frexp_exp_i32_f32`, `v_cvt_flr_i32_f32`, `v_cvt_rpi_i32_f32`, `v_cvt_off_f32_i4` |

## Per-operand float versus integer rules

SDWA validation is per operand, mirroring
`tools/disasm_rdna2.py` (`_vop1_sdwa_spec`, `_vop2_sdwa_spec`):

- A float source allows abs/neg and forbids sext; an integer source allows
  sext and forbids abs/neg. `v_ldexp_f16` is the mixed case: src0 is float16,
  src1 is int16, dst is float16.
- A 16-bit destination only takes WORD_0/WORD_1 placement with PAD or
  PRESERVE; DWORD, byte and UNUSED_SEXT destinations are refused.
- Integer destinations refuse omod (scale) and clamp; float destinations
  keep the per-op clamp rules the lowering already enforces.
- A 16-bit source only takes a WORD_0/WORD_1/DWORD pick; byte picks and
  literal 255 are refused.
- Every admitted handler applies `sdwa_half` source selection and
  `place_subword` destination placement; no modifier or subword selection is
  silently ignored.

The SDWA forms of `v_sin_f16`/`v_cos_f16` are covered by the separate
`native_sin_cos_f16` suite. Still refused in SDWA: `v_fmac_f32`/`v_fmac_f16`
and the rest of `VOP2_SDWA_UNSUPPORTED_OPS`,
64-bit `_f64`/`_b64` forms, and VOP3-only ops (`v_fma_f16`, `v_min3_f16`,
`v_med3_f16`, `v_cvt_pknorm_*`).

## Binary16 MODE gating

`v_max_f16`, `v_min_f16`, `v_floor_f16`, `v_ceil_f16`, `v_trunc_f16`,
`v_rndne_f16`, `v_frexp_mant_f16` and `v_frexp_exp_i16_f16` were missing from
the binary16 MODE scan in `src/gfx1013_direct_compute.inl`, so a program
using one of them together with an `s_round_mode`/`s_denorm_mode` write was
refused as an unsupported control instruction instead of having the MODE
write consumed under the keep-denorm contract. They are now listed there,
matching `v_fract_f16`, `v_ldexp_f16` and the conversion ops. A MODE write
that moves the binary16 rounding or denormal bits is still refused.

## Checks

The [SDWA profiles fixture](../../tests/native_sdwa_profiles_check.py) gains
a second and third program (12, 28 and 6 slots, each under the 32-slot
hardware layout) with an independent Python/ISA reference model, plus 15
refusal controls: disallowed VOP2 SDWA ops, float/int modifier violations,
omod/clamp on integer destinations, invalid 16-bit destination selection and
unused mode, a byte source pick, and literal 255. The new
profiles also pin the `v_frexp_*_f32` SDWA source pick (a WORD_1 pick reads
only the high half, so the picked value is a subnormal) and destination
placement (a WORD destination keeps only the result's low half, with the
other half preserved), `v_max_f16`/`v_min_f16` with a non-canonical NaN
payload and with signed zeros, and `v_ldexp_f16` with an inline float
constant as the int16 src1 (the f32 pattern's half, matching the plain
path). The
[scalar-source fixture](../../tests/native_sdwa_f16_scalar_check.py) gains
admitted SDWA `v_max_f16`/`v_min_f16` cases with SGPR sources and a MODE-write
refusal. Two obsolete refusals now carry the more specific diagnostic
(`tests/native_fract_f16_check.py`, `tests/native_cvt_norm_f16_check.py`:
the SDWA form is refused for its DWORD destination select, now that the op
itself is admitted); both programs are still refused.

From a configured Windows `dev` build:

```powershell
cmake --preset dev
cmake --build --preset dev --target compile_dxil native_compute_ir_dump native_pixel_ir_dump native_store_replay
ctest --preset dev --no-tests=error -R '^native_sdwa_profiles_(ir|dxil|hardware)$' -V -j 1
```

## Windows verification

Verified on commit `9541306f` with adapter NVIDIA GeForce RTX 4050 Laptop GPU
(`10de:28e1`), driver `32.0.15.9186` (`XBOX2WINDOWS_ADAPTER=NVIDIA`):

- `native_sdwa_profiles_(ir|dxil|hardware)`: 3/3 passed (`dev` 4.18s,
  `release` 2.55s).
- SDWA/f16 regressions (`native_cvt_norm_f16_*`, `native_f16_alu_*`,
  `native_fract_f16_*`, `native_frexp_f16_*`, `native_sdwa_f16_*`,
  `native_sdwa_vcc_hi_hardware`): 20/20 passed (`dev` 28.47s, `release`
  11.45s).

The follow-up edits from @Leyukaka's review of `9541306f` (new frexp f32
SDWA cases, max/min NaN and signed-zero cases, the ldexp inline-constant
case, and the stale-comment removal) await a fresh Windows rerun on the new
commit.
