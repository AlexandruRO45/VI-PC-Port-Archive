# Sub-DWORD global loads in the direct C++ compute path

The direct compute frontend (`src/gfx1013_compute_native.cpp`, `src/gfx1013_direct_compute.inl`) now lowers
`global_load_ubyte`, `global_load_sbyte`, `global_load_ushort` and `global_load_sshort` in the `saddr` form,
the form the DWORD loads already use ([root-pointer global loads](native-direct-global-load.md)).
Refs #3224, #2935.

ADDR = SADDR + zext(VADDR) + sext(OFFSET[11:0]). SADDR must be the unadvanced root address of a root SRV or
a root UAV. `glc`, `slc` and `dlc` are accepted (compiled, not measured). The immediate offset may be any
signed 12-bit byte value for these widths; the DWORD loads and stores still refuse an unaligned immediate.

The byte or halfword is extracted from the aligned DWORD at ADDR & ~3: `(word >> ((ADDR & 3) * 8)) & 0xff`
for a byte, `(word >> ((ADDR & 3) * 8)) & 0xffff` for a halfword. Signed forms sign-extend bit 7 or bit 15.
A halfword at ADDR & 3 == 3 straddles two DWORDs, combining byte 3 of the first with byte 0 of the next;
that second DWORD is loaded only on a cross-DWORD lane; a lane whose wrap guard fails still loads it, but the
result is discarded by the guard select, so the load needs no extra guard of its own. The binding
span covers the aligned DWORD(s) touched: `((max(offset, 0) + width + 3) & ~3)` bytes.

The 32-bit wrap guard covers the last byte, `offset + width - 1`: a negative offset reads 0 when VADDR is
below -offset, a positive last byte reads 0 when VADDR is above 2^32 - 1 - (offset + width - 1). For a
byte at VADDR 0xffffffff with offset 0, the halfword wraps and reads 0; at offset -1 the same VADDR covers
[0xfffffffe, 0xffffffff] and is in range. A wrapped address that would land in the view, such as VADDR
0xfffffff4 with offset 16, reads 0 with the guard and a non-zero byte without it.

Still refused, with the existing substring: `_d16` loads, byte and short stores, and atomics
(`direct global memory supports only DWORD loads and stores with a scalar address pair`); the `lds` form,
FLAT and scratch segments, a VGPR address pair, saddr 127, a non-root base, a replaced high half, and an
unbound numeric SGPR stay refused as before. Addresses outside the bound view read 0, as for the DWORD loads.

## Mixed SRV + UAV loads in one module

A sub-DWORD load from a root SRV is declared `nounwind readonly` and a load from a root UAV `nounwind`,
and this program reads both in the same shader. `DxilModule::invoke()` (`src/dxil_module.h`) used to throw
`inconsistent DXIL declaration` on the second load. It now merges the two declarations into one `nounwind`
declaration in either order, because the two forms differ only in the trailing ` readonly` attribute and
dxc accepts a single shared declaration for `ByteAddressBuffer` and `RWByteAddressBuffer` loads; dropping
`readonly` at the module level preserves UAV store-load ordering. Any other attribute or signature
mismatch still throws. `tests/dxil_module_invoke_check.py` covers both orders, the unchanged
readonly-only/plain-only declarations, the mismatch controls, and an 8-mutant audit of the widening
logic; the sub-DWORD check also compiles a UAV-then-SRV program alongside the SRV-then-UAV dispatch.

## Fixture

`tests/native_global_subdword_load_check.py`

```powershell
ctest --preset dev --no-tests=error -R '^native_global_subdword_load_encodings$' -V
ctest --preset dev --no-tests=error -R '^native_global_subdword_load_hardware$' -V
```

`encodings` only disassembles the source-built words. `hardware` needs `compile_dxil`, `native_store_replay`
and shader model 6.6 with wave32. A missing wave32 adapter is a skip (77), not a pass.

The dispatch (two groups of 32 lanes) checks 29 cases per lane: the four opcodes, all four intra-DWORD byte
alignments, cross-DWORD halfwords, boundary bytes (0x00, 0x7f, 0x80, 0xff) and halfwords (0x0000, 0x7fff,
0x8000, 0xffff) from a per-lane pattern in a root UAV, signed and unsigned odd negative and positive
offsets, a root SRV and a root UAV, `glc slc dlc`, both 32-bit wrap guards, and a `vdst == vaddr` alias
program. The module check counts 50 raw buffer loads (29 sub-DWORD loads, 19 cross-DWORD second loads,
plus 2 scalar size loads), 52 upper-bound wrap guards (24 from the sub-DWORD loads plus 28 from the
nonzero-offset output `global_store_dword`s at offsets 4..112; the slot-0 store has offset 0 and emits
no guard) and 4 lower-bound wrap guards, and pins the ushort wrap bound
at -18 (2^32 - 1 - 17, the last byte of offset 16 + width 2 - 1). A ubyte at offset 2047 sizes a
view to 2048 bytes and a ushort at the same offset to 2052 bytes (compile-only extent checks); a ubyte
at offset 1 sizes a view to 4 bytes and a ushort at offset 3 to 8 bytes.

Linux verification covers the encodings mode only; the hardware readback is pending Windows verification.
