# Pixel compare masks composed with VCC

A gfx1013 pixel program can save its entry coverage, enter whole-quad mode, and
later combine a named two-SGPR compare with VCC. The mask tracker is that
whole-quad tail only. A vertex class-mask half overwrite still refuses as an
unproven CNDMASK source. `s_and_b64`, `s_or_b64` and
`s_andn2_b64` (`S0 & ~S1`) each produce a new pair. `s_mov_b64` keeps that
pair's lane bit. A later `s_mov_b32` of either half refuses with
`compare mask half overwritten`. Any other scalar write over that pair,
including a literal or numeric `s_mov_b64`, `s_movk_i32`, scalar arithmetic,
a scalar load, or a copy whose source is no longer a 64-bit mask, drops the
tracked bit. A later select then refuses with `unproven graphics CNDMASK source`.
`s_cselect_b64` into the same pair keeps the new full mask instead. A later SCC read is lowered only when both
operands were uniform, so the bit is the same on every lane. A varying combine
refuses with `SCC read without an established wave-wide nonzero result`.

The fixture is source words in `tests/native_pixel_compare_mask_check.py`.
The named mask is `y > 1` while the quad is still whole. VCC is `x > 2` after
exact coverage returns, so a helper lane keeps a mask bit and contributes
nothing to VCC. A diagonal draw leaves pixel `(4, 0)` covered and `(4, 1)` a
helper. The vertical quad read of the mask is 1 at `(4, 0)`. Pixels the
triangle does not cover stay at the clear value, -1.

The fixed-mesh check is separate. It links the reviewed mesh with this kind of
tail, then creates a color pipeline from the captured root and attachment
state. Its readback is the slot 57 target, not the 8x2 fixture above.

```powershell
ctest --preset dev --no-tests=error -R "native_pixel_compare_mask|native_fixed_mesh57_compare_vcc" -V
```

WARP and hardware are separate tests. A hardware result of 77 is a capability
skip. The container and IR tests do not draw.
