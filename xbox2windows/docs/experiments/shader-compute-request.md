# Portable tests for shader_compute_request.cpp

`x2w::fnv1a_64`, the graphics, compute and mesh request keys, the
pixel-input and RTV-variant text formats, and the file-backed
graphics, compute and container request readers in
[`src/shader_compute_request.cpp`](../../src/shader_compute_request.cpp)
were untested directly in `tests/`. They are the request-key and
request-file layer behind the startup shader cache: a capture is a set
of small files named `req_<key>.<ext>`, and the key in the name is
checked against the contents before any bytes are used. The source
itself is unchanged by this change; only tests are added.

[`tests/shader_compute_request_check.cpp`](../../tests/shader_compute_request_check.cpp)
tests it with standard C++17 only (`<cstdint>`, `<filesystem>`,
`<fstream>`, and the like; no device, no graphics API), so it compiles
and runs with any C++17 compiler, including `g++` on Linux and MSVC
on Windows. Every mismatch prints `FAIL: <case>: ...` to stderr and
exits non-zero, and a case that throws unexpectedly is reported as a
failure of that case instead of aborting the run. Each temporary
directory is unique to its instance (process id, steady-clock tick
and a per-process counter, claimed atomically with
`create_directory`, retrying on collision), so parallel CTest runs
never share or delete each other's fixtures; setup never removes
anything, and the directory is removed by its own destructor only,
even on error. The key values
are pinned exactly, computed independently in Python from the FNV-1a
definition in the source:

- `fnv_and_keys`: `fnv1a_64` of `""`, `"a"` and `"hello"`; the graphics
  key (`"x2w-startup-shader-29"`, raw parts, no length prefix) for
  `("A", "B", "ROOT")`, with `.ia`, and with the
  `"x2w-startup-shader-28"` override; the compute key
  (`"x2w-startup-shader-29cs"`, six length-prefixed parts) and its
  `"x2w-startup-shader-28cs"` override; the mesh key
  (`"x2w-startup-mesh-57-4"`). The graphics key is deliberately
  ambiguous across a part boundary (`"ab"+"c"` equals `"a"+"bc"`)
  while the compute key separates the same split, and changing any
  part or the revision changes the key.
- `pixel_input_format_parse`: `format_pixel_input_description` /
  `parse_pixel_input_description` round-trip (`psin1 <16 hex>
  ena=0x.... addr=0x....`, trailing newline, `addr`/`ena` in either
  order, zero and full masks), the 13-byte binary `entry`
  (`"psin1"` plus the ena and addr words, little-endian), and all
  exact errors: `"invalid pixel input description"`,
  `"pixel input description names another pipeline"`,
  `"pixel input enable mask missing from the stream description"`,
  `"pixel input address mask missing from the stream description"`,
  and `"contradictory pixel input enable/address masks"`.
- `rtv_variant`: `format_rtv_variant_text` /
  `parse_rtv_variant_text` with 1..8 formats, the `0xffffffff`
  boundary, the maximum base key, an FNV-1a key match, and the exact
  errors `"invalid RTV variant request"` (>256 bytes, first token
  >20 digits, later token >10 digits, 0 or 9 formats, non-digit
  token, wrong prefix, key mismatch) and `"invalid RTV variant
  values"` (a format of 4294967296).
- `read_pixel_input`: `read_pixel_input_description` with no sidecar
  (empty), with `.psin` (canonical text), with a 12-byte `.ps57in`
  (`PSI1` plus 8 bytes, returned as-is), with both sidecars
  (`"conflicting stream and slot-57 pixel entry records"`), with a
  bad or short slot-57 record (`"invalid slot-57 pixel entry
  record"`), with an oversized `.psin` (128-byte limit), and with a
  bad marker (`"expected req_<16 hex digits>.a"`,
  `"invalid graphics request key"`).
- `read_graphics`: `read_graphics_request` for a base request, with
  `.ia`, with `.psin`, with `.ps57in`, with the revision-28 fallback,
  and the exact errors `"graphics request key mismatch or missing
  root"` (wrong key, empty root, missing `.a` is `"missing or
  oversized .a"`), `"stale pixel input description: graphics request
  key mismatch"` (a `.psin` for the stem key but parts for another
  key), `"expected req_<16 hex digits>.a"` and `"invalid graphics
  request key"`.
- `read_graphics_rtv`: an RTV variant resolving its base `.a`
  (variant key, base parts, `rtv_request` text and `rtv_formats`),
  a missing base (`"RTV variant source: missing or oversized .a"`),
  a base whose parts do not match
  (`"RTV variant source: graphics request key mismatch or missing
  root"`), a missing or invalid `.rtv` text (`"invalid RTV variant
  request"`), `"expected req_<16 hex digits>.rtv"` and `"invalid RTV
  variant request key"`.
- `read_compute`: `read_compute_request` for a valid request (wave32
  set), a wave64 request, the revision-28cs fallback, and the exact
  errors `"compute request key mismatch"`, `"inconsistent compute
  request"` (wrong `.desc` extent, short `.desc`), `"missing or
  oversized .data"` / `"missing or oversized .desc"`, `"expected
  req_<16 hex digits>.c67"`, `"invalid request key"`, and
  `"compute state block A is not 28 bytes"` (a 27-byte `.sa`).
- `validate_compute_shape`: `validate_compute_request_shape` directly
  (valid, 27- and 29-byte state block A, code size not a multiple of
  4, empty code/data/root, mismatched `.desc` extents, short `.desc`,
  oversized state block A, oversized code).
- `compute_wave32`: `compute_request_wave32` directly (ill-sized
  state blocks are wave32, byte 18 `0x10`/`0x30`/`0x1f` are wave32,
  `0x00`/`0x20`/`0x0f` are wave64, and `0x10` in byte 17 is wave64).
- `read_container`: `read_shader_container_bytes` and
  `read_compute_container` for a raw non-`req_` file (empty root),
  a valid `req_<key>.cdx` plus `.root` under the
  `"native-container-1"` key, and the exact errors `"missing or
  oversized shader container"` (under 32 bytes, missing file),
  `"invalid container request filename"`,
  `"invalid container request key"`, `"container request key
  mismatch"` (wrong key, empty root), and `"missing or oversized
  .root"`.

One error string in the source is not reachable through the public
entry points and so is pinned indirectly, not fabricated: the `read`
helper's `"truncated compute request"` can only fire if a `.desc`
extent read runs past the end of the block, but both extent checks
test `desc.size() != 96` first and short-circuit, so a short `.desc`
is refused as `"inconsistent compute request"` instead. The suite
pins that observable behaviour.

## Mutation controls

[`tests/cmake/shader_compute_request.cmake`](../../tests/cmake/shader_compute_request.cmake)
registers one CTest test per case plus `shader_compute_request_all`,
and five `WILL_FAIL TRUE` controls, mirroring
`era_physical_owns_last_page_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`shader_compute_request.cpp` with one guard changed (the fragment
fails configure if the anchor is gone), and runs the case that guard
must catch. The mutated file here is the `.cpp` itself, so each
control executable links the mutated copy directly:

| Control | Changed guard | Control case |
| --- | --- | --- |
| `shader_compute_request_graphics_revision_mut` | graphics default revision `"x2w-startup-shader-29"` becomes `"x2w-startup-shader-28"`: the default key equals the revision-28 key | `fnv_and_keys` |
| `shader_compute_request_pixel_contradictory_mut` | the contradiction check `ena & ~addr` becomes `ena & ~ena`: a contradictory pair is accepted | `pixel_input_format_parse` |
| `shader_compute_request_compute_extent_code_offset_mut` | the `.desc` code-size read moves from offset 48 to offset 64: a valid request with different code/data sizes is refused | `read_compute` |
| `shader_compute_request_wave32_bit_mut` | the wave32 bit moves from `0x10` to `0x20` in state block A byte 18: a wave32 block reads as wave64 | `compute_wave32` |
| `shader_compute_request_rtv_format_boundary_mut` | the RTV format ceiling `0xffffffff` becomes `0xfffffffe`: the pinned `0xffffffff` format is refused | `rtv_variant` |

## Checks

[`tests/shader_compute_request_meta_check.py`](../../tests/shader_compute_request_meta_check.py)
audits the contract on Linux and then executes it natively with
`g++ -std=c++17 -Wall -Wextra -Werror`: it compiles and runs the real
C++ test (all 10 cases, each also run singly) and compiles and runs
every CMake-anchored source mutation against its pinned control case,
expecting each mutant to fail loudly. The C++ and meta-check mutation
sets are 1:1: every mutation is compiled against a real C++ copy, with
no model-only mutation. All 5 mutations are killed natively on Linux.

One flag is downgraded, and only that one: the unmodified source
triggers `-Wmissing-field-initializers` on g++ 13 at the
`GraphicsRequest` aggregate initialiser in `read_graphics_request`
(the `rtv_request` and `rtv_formats` members have no explicit
initialiser there), so the native compile adds
`-Wno-error=missing-field-initializers`. Every other warning stays an
error, and the source itself is unchanged.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/shader_compute_request_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^shader_compute_request' -V
```
