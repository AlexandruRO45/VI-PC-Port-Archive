# Unit and mutation tests for bcpack_recover_constants

[`tools/bcpack_recover_constants.py`](../../tools/bcpack_recover_constants.py)
reproduces BCPack format constants with chosen synthetic lane streams:
it parses the BC6H wire descriptors from the pinned public DirectXTex
`BC6HBC7.cpp`, queries the development oracle (BCPack.dll plus the
source-built bridge) for BC1/BC2/BC6H lane streams, and writes the
recovered tables as a C++ header. The source itself is unchanged by
this change; only tests are added. The script has no
parse_bytes/parse_ints/extract_array helpers and no probability-step
recovery; the suite covers the script as it actually stands.

[`tests/bcpack_recover_constants_check.py`](../../tests/bcpack_recover_constants_check.py)
loads the script in isolation: its top level parses four required
arguments, loads two DLLs with ctypes, and runs `wire_descriptors()`
against the pinned reference, so importing it directly would exit or
raise before any test ran. The check instead parses the real source
with `ast`, executes only the import statements, the `N`/`PER`/`LINE`/
`BC6_BITS` assignments and the function definitions, and injects fakes
for the rest (`args`, `DESC`, `enc`/`dec`/`encoder`). The unbundled
`BC6HBC7.cpp` is not needed: the SHA-256 refusal is tested against a
synthetic reference with the real hashlib, synthetic descriptor
fragments cover every parser path, and the positive parser cases stub
only the digest (in the isolated namespace) past the gate that the
refusal case already pins. No DLL bytes, oracle binary, or fake hash
is written into `src/` or `tools/`. The full oracle pipeline still
needs the installed oracle and the real reference, and stays manual;
see [bcpack-standalone.md](bcpack-standalone.md).

## Cases

- `constants`: exact `N`, `PER`, `LINE` and all fifteen `BC6_BITS` rows.
- `interleave_split`: exact `interleave`/`split` values, the 4-bit lane
  mask, and the exhaustive 16-by-16 round trip.
- `colour`: exact endpoints and `LINE`-mapped indices for a crafted
  block, plus the all-zero and all-`0xff` boundaries.
- `unpack6`: exact endpoints and signed indices for modes 2 and 11
  against a synthetic descriptor, mode 14 leaving endpoints 2 and 3
  at zero, the mode 0 all-`0x8000` boundary, and mode 15 raising
  `IndexError`.
- `wire_sha_refusal`: a synthetic reference raises the exact
  `ValueError` naming the pinned revision
  `a8e5dbf42909aeeb9fcf9c2ae399ae3c06737379`.
- `wire_markers_refusal`: a reference without the `ms_aDesc` marker
  raises `IndexError`.
- `wire_parse`: fourteen synthetic modes parse to fifteen descriptor
  lists (82 pairs for modes 1-10, 65 for modes 11-14), and the mode
  13/14 RW/GW/BW high bits come out sorted ascending.
- `wire_parse_refusals`: 81 pairs, a mode 2 block first, thirteen
  modes only, and no mode blocks each raise `AssertionError`.
- `initializer`: nested, flat, empty, three-level and negative/255
  values render exactly.
- `write_tables`: the header comments, structs, all six table headers,
  the first rank and dictionary rows, the BC6 wire field encoding
  (`M` 0, `D` 1, `RW` 2, `GX` 6, `BZ` 13), 256 rank rows, LF newlines
  and the trailing `};`.
- `query`: exact lane symbols for formats 1, 2 and 6 (including
  `mode - 1` at symbol 30), the canned oracle blocks, a zero-length
  encode refusal, and a negative oracle result refusal.
- `query_sentinel`: oracle output overwriting the `0xa5` guard bytes
  raises `AssertionError`.
- `cli`: the real script run as a subprocess: `--help` exits 0 and
  names the four required arguments, no arguments and a partial set
  exit 2 naming what is missing, an unknown argument exits 2, and a
  missing oracle DLL exits 1 with `FileNotFoundError` or `OSError`.
- `main_pipeline`: `main()` against fake oracle functions recovers 256
  ranks and 255 entries per format, writes all six tables, and writes
  the BC2/BC6 storage goldens.
- `main_no_goldens`: `main()` without `--storage-goldens` still writes
  the tables and reports BC6H.

## Mutations

Each mutation is one anchored edit to a real copy of
`tools/bcpack_recover_constants.py`, loaded the same way as the
unmutated script, and run against its control case. A `--mutate` run
exits non-zero when the control catches the fault (killed), which is
what the `WILL_FAIL TRUE` CTest controls expect.

- `sha_gate_inverted`: `!=` becomes `==` in the SHA-256 check, so a
  mismatching reference is accepted; `wire_sha_refusal` kills it.
- `interleave_swapped`: the `a`/`b` lanes swap in `interleave`;
  `interleave_split` kills it.
- `line_order_changed`: `LINE` becomes `[0, 1, 3, 2]`;
  `colour` kills it.
- `unpack6_bias_dropped`: the index bias is dropped in `unpack6`;
  `unpack6` kills it.
- `wire_sort_dropped`: the mode 13/14 high-bit sort becomes a plain
  list; `wire_parse` kills it.
- `bc6_wire_field_scaled`: the wire field becomes `2 + 2 * endpoint`;
  `write_tables` kills it.
- `query_sentinel_dropped`: the guard-byte assertion becomes
  `assert True`; `query_sentinel` kills it.

[`tests/bcpack_recover_constants_meta_check.py`](../../tests/bcpack_recover_constants_meta_check.py)
audits the contract (every case and mutation name, every anchor
occurring exactly once, the fragment, this note, and the CI list),
runs every case individually and all together, and runs the exact
1:1 set of seven CMake mutations through `--mutate`, expecting each
to exit non-zero.

## Reproduce

From the repository root on Linux:

```console
$ /tmp/pe-env/bin/python -B tests/bcpack_recover_constants_check.py
bcpack_recover_constants: 413 cases, 7/7 mutations killed PASS
$ /tmp/pe-env/bin/python -B tests/bcpack_recover_constants_meta_check.py
PASS: bcpack_recover_constants: 15 cases, 7/7 mutations killed (subprocess --mutate)
$ /tmp/pe-env/bin/python -B tests/form_coverage_check.py
$ /tmp/pe-env/bin/python -B tests/docs_links_check.py
$ /tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution awaits Windows verification:

```console
ctest --preset dev --no-tests=error -R '^bcpack_recover_constants' -V
```
