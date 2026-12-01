# Unit and mutation tests for gfx1013_compute_ir

`x2w::decode_local_data` and `x2w::expand_gfx1013_compute` in
[`src/gfx1013_compute_ir.cpp`](../../src/gfx1013_compute_ir.cpp)
are the register-based compute frontend: the decoder turns a DS
instruction word (`0xd8000000 | (op << 18) | offset`) and its
operand word (address VGPR, data0, data1, destination SGPR) into a
`LocalDataAccess`, and the expander rewrites `#pragma x2w_lds` /
`#pragma x2w_vop2` lines in HLSL text into lowered HLSL. The source
itself is unchanged by this change; only tests are added.

[`tests/gfx1013_compute_ir_check.cpp`](../../tests/gfx1013_compute_ir_check.cpp)
calls both functions directly, with no GPU, no device, no dxc.exe
and no Windows header: the check is portable C++17 and links only
`src/gfx1013_compute_ir.cpp`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, and a refusal case
pins the exact `std::runtime_error` substring. There are 83 cases.

## Cases

### decode_local_data, valid RMW atomics

Each case checks `atomic_ir`, `atomic_hlsl`, `subtract`,
`return_old` and the register tuple, with address `v5`, data `v10`
and offset `0x10`:

- `valid_atomic_add`, `valid_atomic_add_return_old`: op `0x00` /
  `0x20`, `add` / `Add`, no subtract; the `0x20` form returns the
  old value into `s12`, the `0x00` form requires `dst` zero.
- `valid_atomic_sub`, `valid_atomic_sub_return_old`: op `0x01` /
  `0x21`, same pair with `subtract` true.
- `valid_atomic_umin`, `valid_atomic_umin_return_old`: op `0x07` /
  `0x27`, `umin` / `Min`.
- `valid_atomic_umax`, `valid_atomic_umax_return_old`: op `0x08` /
  `0x28`, `umax` / `Max`.
- `valid_atomic_and`, `valid_atomic_and_return_old`: op `0x09` /
  `0x29`, `and` / `And`.
- `valid_atomic_or`, `valid_atomic_or_return_old`: op `0x0a` /
  `0x2a`, `or` / `Or`.
- `valid_atomic_xor`, `valid_atomic_xor_return_old`: op `0x0b` /
  `0x2b`, `xor` / `Xor`.
- `valid_atomic_xchg`: op `0x2d` (`>= 0x20`, so it always returns
  the old value), `xchg` / `Exchange`, destination `s12`.
- `valid_atomic_cmp_xchg`: op `0x30`, `compare_exchange` true,
  `return_old` true; data1 (`v11`) is the new value, `s12`
  receives the old value.

### decode_local_data, valid reads and writes

- `valid_read_b32`: op `0x36`, read, count 1.
- `valid_read_i8`, `valid_read_u8`: op `0x39` / `0x3a`, 8 bits,
  signed / unsigned.
- `valid_read_i16`, `valid_read_u16`: op `0x3b` / `0x3c`, 16 bits,
  signed / unsigned.
- `valid_read_u16_d16`, `valid_read_u16_d16_hi`: op `0xa6` /
  `0xa7`, 16 bits, `read_d16` true, destination shift 0 / 16.
- `valid_read_b64`, `valid_read_b96`, `valid_read_b128`: op `0x76`
  / `0xfe` / `0xff`, read, count 2 / 3 / 4. Opcode `0xff` is a
  valid `read_b128`, not a refusal.
- `valid_write_b32`: op `0x0d`, count 1.
- `valid_write_b8`, `valid_write_b16`: op `0x1e` / `0x1f`,
  `store_bits` 8 / 16.
- `valid_write_b64`, `valid_write_b96`, `valid_write_b128`: op
  `0x4d` / `0xde` / `0xdf`, count 2 / 3 / 4.

### decode_local_data, read2/write2 pairs

The offset word packs one byte per pair element: the low byte for
element 0 (and element 1 when `pair_words` is 2), the high byte
for the next pair element. Each case pins the exact `byte_offset`
and `data_register` of every element:

- `valid_write2_pair1`, `valid_write2_pair1_stride64`: op `0x0e` /
  `0x0f`, pair 1, count 2, write; offset `0x0302` gives byte
  offsets 8 and 12, or 512 and 768 with `stride64`; data registers
  `v10` and `v11`.
- `valid_read2_pair1`, `valid_read2_pair1_stride64`: op `0x37` /
  `0x38`, pair 1, count 2, read, destination `v10`; same offsets.
- `valid_write2_pair2`, `valid_write2_pair2_stride64`: op `0x4e` /
  `0x4f`, pair 2, count 4, write; offset `0x0201` gives byte
  offsets 8, 12, 16 and 20, or 512, 516, 1024 and 1028 with
  `stride64`; data registers `v10`, `v11`, `v20` and `v21`.
- `valid_read2_pair2`, `valid_read2_pair2_stride64`: op `0x77` /
  `0x78`, pair 2, count 4, read, destination `v10`; same offsets,
  data registers `v0`, `v1`, `v0` and `v1` (both data registers are
  zero on a read).

### decode_local_data refusals

Each pins its exact error substring:

- `refuse_gds_bit_set`: bit 17 set inside the
  `(instruction & 0xfc030000u)` mask throws
  `expected a local DS instruction with GDS clear`.
- `refuse_bad_mask`: `0xd4...` clears a bit of the `0xd8...` top
  pattern, same substring.
- `refuse_unsupported_opcode_3e`: op `0x3e` throws
  `unsupported local DS opcode 62`.
- `refuse_read_b64_dst_overflow`: `read_b64` into `v255`
  (`255 + 2 > 256`) throws `invalid local DS register tuple`.
- `refuse_read_nonzero_data0`, `refuse_read_nonzero_data1`: a
  read with nonzero `data0` / `data1`, same substring.
- `refuse_write_unexpected_dst`: `write_b32` with `dst` 5 (it does
  not return the old value), same substring.
- `refuse_atomic_unexpected_dst`: `add` without return-old (op
  `0x00`) with `dst` 5, same substring.
- `refuse_write_unexpected_data1`: `write_b32` with `data1` 7 (it
  is neither compare-exchange nor a pair), same substring.
- `refuse_write_b64_data0_overflow`: `data0` 255 with
  `first_width` 2 (`255 + 2 > 256`), same substring.
- `refuse_write2_pair2_data1_overflow`: `data1` 255 with
  `pair_words` 2 (`255 + 2 > 256`), same substring.

### expand_gfx1013_compute, valid programs

- `expand_lds_lowercase`, `expand_lds_uppercase`: a `read_b32`
  pragma in lowercase and uppercase hex both expand to
  `if (exec & 1u) { uint ds_addr = v5; v10 = lds[(ds_addr + 16u) >> 2]; }`.
- `expand_lds_crlf_no_trailing_newline`: the pragma's `\r` is
  stripped before parsing, the passthrough line keeps its `\r\n`,
  and the last line gains no trailing newline.
- `expand_store_b16_odd_guard`: a `write_b16` expansion contains
  `if ((ds_addr & 1u) == 0u) { ` and `(v10 & 65535u) << shift`.
- `expand_store_b8_no_guard`: a `write_b8` expansion contains
  `(v10 & 255u) << shift` and no odd-address guard.
- `expand_read_u16_odd_guard`: a `read_u16` expansion contains the
  odd-address guard, `field &= 65535u; ` and `v10 = field; `.
- `expand_read_i8_sign_extend`: a `read_i8` expansion contains
  `field = asuint(asint(field << 24u) >> 24u); `.
- `expand_read_u16_d16`: a `read_u16_d16` expansion contains
  `v10 = (v10 & 4294901760u) | (field << 0u); `, preserving the
  high half of the destination.
- `expand_read_u16_d16_hi`: a `read_u16_d16_hi` expansion contains
  `v10 = (v10 & 65535u) | (field << 16u); `, preserving the low
  half.
- `expand_vop2_8digit`: the 8-hex-digit form expands to
  `if (exec & 1u) v5 = asuint(asfloat(v2) + asfloat(v7));`.
- `expand_vop2_literal`, `expand_vop2_literal_uppercase`: the
  17-character form with `src0=255` and literal `0x3f800000`
  expands to `asuint(asfloat(1065353216u) + asfloat(v7))`, in
  lowercase and uppercase hex.
- `expand_vop2_inline_constants`: inline constants 128 and 192
  expand to `0u` and `64u` (`src0 - 128`).
- `expand_vop2_inline_negative`: inline constants 193 and 208
  expand to `4294967295u` and `4294967280u` (`192u - src0`, the
  two's-complement bit patterns of -1 and -16).
- `expand_vop2_opcodes`: all 7 VOP2 opcodes (3, 4, 5, 8, 11, 26,
  37) with `a=v2`, `b=v7`, `dst=v5`: float add, float subtract,
  float reverse subtract, float multiply, 24-bit multiply,
  left shift (`v7 << (v2 & 31u)`) and integer add.
- `expand_vop2_leading_space`: leading spaces before the pragma
  are trimmed and the line still expands.
- `expand_atomic_add_return_old`: an `add` with return-old expands
  to `InterlockedAdd(lds[(ds_addr + 16u) >> 2], v10, v12); `.
- `expand_cmp_xchg`: a compare-exchange expands to
  `InterlockedCompareExchange(lds[(ds_addr + 16u) >> 2], v10, v11, v12); `.
- `expand_write2_pair1`: a `write2` pair expands to the two stores
  at byte offsets 8 and 12.
- `expand_passthrough`: text without a pragma passes through
  unchanged, including the missing trailing newline.

### expand_gfx1013_compute refusals

Each pins its exact error substring:

- `refuse_unknown_pragma`: `#pragma x2w_foo ...` throws
  `unknown native compute pragma`.
- `refuse_lds_bad_length`: an 8-character `#pragma x2w_lds`
  argument throws `invalid native compute instruction length`.
- `refuse_vop2_bad_length`, `refuse_vop2_bad_separator`: a
  9-character and a 17-character `#pragma x2w_vop2` argument
  whose character 8 is not a space throw the same substring.
- `refuse_invalid_compute_word_vop2`,
  `refuse_invalid_compute_word_lds`: a `zzzzzzzz` word throws
  `invalid compute word`.
- `refuse_vop2_literal_missing`: `src0=255` without a literal
  throws `invalid VOP2 word or literal length`.
- `refuse_vop2_literal_unexpected`: a literal with `src0 != 255`
  throws the same substring.
- `refuse_vop2_word31`: a VOP2 word with bit 31 set throws the
  same substring.
- `refuse_vop2_source_zero`, `refuse_vop2_source_209`: `src0` 0 and
  209 throw `unsupported VOP2 source`.
- `refuse_vop2_unsupported_opcode`: opcode 0 throws
  `unsupported VOP2 opcode`.

## Mutation controls

[`tests/cmake/gfx1013_compute_ir.cmake`](../../tests/cmake/gfx1013_compute_ir.cmake)
registers the check (C++17, no Windows library) with one CTest
entry per case plus `gfx1013_compute_ir_all`, and five
`WILL_FAIL TRUE` configure-time copy mutations of
`src/gfx1013_compute_ir.cpp`, mirroring
`era_gpu_alias_open_base_control`:

- `gfx1013_compute_ir_gds_mask_mut`: the GDS/mask check becomes
  `if (false)`, so `refuse_gds_bit_set` fails on acceptance.
- `gfx1013_compute_ir_unsupported_opcode_mut`: the unsupported
  opcode throw becomes `break`, so
  `refuse_unsupported_opcode_3e` fails on acceptance.
- `gfx1013_compute_ir_register_tuple_mut`: the read destination
  bound becomes `> 257`, so `refuse_read_b64_dst_overflow` fails
  on acceptance.
- `gfx1013_compute_ir_vop2_opcode_mut`: the unsupported-VOP2-opcode
  throw becomes `expr = "0u"`, so
  `refuse_vop2_unsupported_opcode` fails on acceptance.
- `gfx1013_compute_ir_inline_negative_mut`: `192u - src0` becomes
  `src0 - 192u`, so `expand_vop2_inline_negative` fails on the
  wrong literals.

## Linux audit

[`tests/gfx1013_compute_ir_meta_check.py`](../../tests/gfx1013_compute_ir_meta_check.py)
(no-arg, listed in
[`tests/checks/python-linux/gfx1013_compute_ir.txt`](../../tests/checks/python-linux/gfx1013_compute_ir.txt))
audits the contract, the C++ check, the CMake fragment, this note
and the Linux list entry; runs a Python transliteration of the
decoder and the expander over all 83 cases; compiles and runs the
real C++ check with `g++ -std=c++17`; compiles each of the five
CMake mutation copies the same way and runs its control case,
which must fail; and runs a model mutation audit over 8 mutations
(the 5 CMake controls plus literal-length, VOP2-source and
unknown-pragma guards the fragment does not mutate).

Run the Linux checks with:

```bash
/tmp/pe-env/bin/python -B tests/gfx1013_compute_ir_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```powershell
ctest --preset dev --no-tests=error -R '^gfx1013_compute_ir' -V
```
