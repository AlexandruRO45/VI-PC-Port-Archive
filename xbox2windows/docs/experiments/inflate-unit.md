# Unit, boundary, and mutation tests for x2w_inflate

`x2w_inflate` in
[`src/startup_stubs/inflate.h`](../../src/startup_stubs/inflate.h)
is the small zlib (RFC 1950) / deflate (RFC 1951) decoder used by
the DirectStorage stand-in: a bit reader (`bits`), canonical
Huffman construction (`construct`) and decoding (`decode`), a
match copier (`copy_match`), stored / fixed / dynamic block
decoders, Adler-32, and the zlib framing in `inflate_zlib_ex` /
`inflate_zlib`. The source itself is unchanged by this change;
only tests are added. The existing
`tests/startup_inflate_check.py`, `tests/startup_inflate_probe.cpp`
and `tests/startup_inflate_status.cpp` coverage is untouched, and
the new check uses the disjoint `inflate_unit` prefix so test
names do not collide with `startup_inflate`.

[`tests/inflate_unit_check.cpp`](../../tests/inflate_unit_check.cpp)
includes only `startup_stubs/inflate.h` and exercises the header
directly. No GPU, no device and no title data is needed: the
check is portable C++17 and header-only against `src`, pure
in-memory, with no temp files. Several streams were produced
with CPython's zlib and cross-checked against it in development;
the hand-built dynamic block in `dynamic_rle` was built bit by
bit (see below). Every mismatch prints `FAIL: <case>: ...` to
stderr and exits non-zero, so a valid case pins the exact
decoded bytes, status, or refusal.
[`tests/inflate_unit_meta_check.py`](../../tests/inflate_unit_meta_check.py)
audits the contract, parses the hand-built dynamic RLE block,
cross-checks the embedded streams against CPython's zlib,
compiles and runs the real C++ check with `g++ -std=c++17` on
Linux (or `cl` where `g++` is absent; it fails naming both
compilers when neither is present), and compiles each of the
seven CMake mutation copies the same way.

## bits

`bits()` reads fields least significant bit first from the
bit buffer, pulling whole bytes as needed, and sets `failed`
when the input runs out.

- `bits`: from bytes `0x12, 0x34`, `bits(4)` is 2, the next
  `bits(8)` straddles the byte boundary and is `0x41`, and the
  last `bits(4)` is 3, with `failed` clear and both input bytes
  consumed. From `0xB2`, `bits(1)` is 0 and the next `bits(3)`
  is 1. Asking for 9 bits from one `0xFF` byte returns 0 and
  sets `failed`; asking for 8 bits from an empty stream does
  the same.

## construct

`construct()` builds canonical decoding tables from code
lengths, returning false for an over-subscribed set.

- `construct`: lengths `{1, 2, 2}` construct with
  `count[1] == 1`, `count[2] == 2` and symbols in order, and
  the bit stream `0x1A` decodes as symbols 0, 1, 2, 0. A
  single 1-bit code and all-zero lengths are incomplete but
  not over-subscribed, so both construct. Lengths `{1, 1, 1}`
  and five 2-bit codes are over-subscribed (Kraft sums above
  1) and are rejected.

## copy_match

`copy_match()` writes `length` bytes from `distance` back, and
`codes()` refuses a match that starts before the output.

- `copy_match`: distance 1 fills 20 bytes with `'A'` via
  `memset` and stops; distance 8 with length 16 repeats
  `"abcdefgh"` twice via the chunked copy, and length 8
  copies exactly one chunk; distances 3 and 7 repeat
  `"abc"` and `"abcdefg"` one byte at a time. The same three
  shapes decode through `codes()` (the distance-1 stream
  carries 32 trailing bytes and a 4096-byte capacity, so the
  fast loop runs; the distance-8 stream has 11 input bytes,
  so its fast loop runs too). A length-3 match at distance 5
  after `"ABCD"` is refused with only the four literals
  decoded and nothing copied past them.

## stored

`stored()` reads a type-0 block: it clears the bit buffer,
checks `LEN ^ NLEN == 0xFFFF` and that the payload fits the
input and the output, then copies it.

- `stored`: a zero-length block decodes with `out == nullptr`
  (directly, and through the zlib wrapper), a valid block
  copies `"hello"` and consumes its 4 length bytes plus 5
  payload bytes, and the `"Hello, stored!"` zlib stream
  (block type 0) decodes to its 14 bytes. A block with
  `LEN ^ NLEN != 0xFFFF` is refused and copies nothing; a
  block with only 2 length bytes, and one promising 10 bytes
  with 3 present, are refused; a block whose payload does not
  fit the output is refused with `overflow` set. Reserved
  block type 3 is refused by `inflate_raw` and classified as
  `corrupt_stream` by the zlib wrapper.

## fixed

`fixed_block()` decodes with the fixed Huffman tables from
`make_fixed_tables()`.

- `fixed`: the `"abcdefghij"` literal stream (block type 1)
  decodes to its 10 bytes at exact capacity 10, where the
  fast loop's 258-byte margin never holds (slow path only),
  and at capacity 4096, where the fast loop runs. The
  `"ABCD" * 5` match stream decodes to its 20 bytes at
  capacities 20 and 4096 likewise. The fixed tables have
  `count[7] == 24`, `count[8] == 152`, `count[9] == 112` for
  literals and `count[5] == 30` for distances, and decoding
  the literal stream on them (after its 3 header bits)
  returns `'a'` then `'b'`.

## dynamic

`dynamic_block()` reads `HLIT` / `HDIST` / `HCLEN`, the
code-length codes, the literal/length and distance code
lengths, and then the block data.

- `dynamic`: a zlib dynamic stream (block type 2) decodes to
  8799 bytes, the phrase `"the quick brown fox jumps over
  the lazy dog"` repeated 200 times joined by single spaces
  (the expected output is built from the phrase in the case,
  so the stream is the only large literal in the file).
- `dynamic_rle`: a hand-built dynamic block decoding to
  `"ABABA"`, at exact capacity 5 (slow path only) and at
  capacity 4096 (fast path), raw and as zlib. Its literal /
  length code lengths are 65..69: 3, 256: 2, 257: 3, and its
  distance codes 0 and 1 are 1 bit each. Its code-length
  sequence uses all three repeat symbols: 18 repeats zero 65
  times, 16 repeats the previous length 3 four times, 17
  repeats zero 5 times, and 18 repeats zero 138 and 43
  times. The meta check parses the block and pins those
  lengths and symbols. Data: `'A'`, `'B'`, length 3 at
  distance 2, end of block.
- `dynamic_errors`: three hand-built blocks are refused by
  `inflate_raw` with no output, and as `corrupt_stream`
  through the zlib wrapper: symbol 16 as the first
  code-length symbol (index 0 has no previous length to
  repeat), code-length repeats that fill 200 entries and then
  repeat 138 more (200 + 138 > nlen + ndist), and a block
  whose literal/length code lengths are all zero, so there is
  no code for the end-of-block symbol 256.

## multi_block

`inflate_raw()` loops over blocks until one has `BFINAL` set.

- `multi_block`: two fixed blocks, `BFINAL=0` `"AB"` (with
  its end of block) then `BFINAL=1` `"CD"`, decode to
  `"ABCD"`, raw and as zlib. A zlib stream with a sync flush
  between blocks decodes to `"hello world hello world"`
  (23 bytes): the flush ends the first part with an empty
  stored block, and the second part copies from the first
  across it.

## adler32

`adler32()` reduces `a` and `b` modulo 65521 after each
chunk of at most 5552 bytes.

- `adler32`: `"123456789"` is `0x091E01DE`, empty input (and
  `nullptr` with size 0) is 1, and `"a"` is `0x00620062`.
  Patterned bytes `(i * 7 + 1) % 256` pin the chunking and
  the modulus at 5552 bytes (`0xB799CADF`), 5553 bytes
  (`0x8358CBB0`), 11104 bytes (`0xA1E296CC`, two chunks) and
  6000 bytes (`0x12A2AB8E`); `'a'` repeated pins it at 5552
  (`0x47333829`) and 5553 (`0x7FBD388A`) bytes.

## corrupt_stream

`inflate_zlib_ex()` classifies header, deflate and trailer
failures as `corrupt_stream`, with `out_size` 0 except where
the deflate data decoded fine and only the trailer is short.

- `corrupt_stream`: a null input, a 5-byte input, an empty
  input, and a null output with a positive capacity are all
  `corrupt_stream`. So are `CM != 8` (`0x79`), `FCHECK % 31
  != 0` (`0x78 0x9d`), the FDICT flag (`0x78 0xbb`), and a
  dynamic header with `HLIT=31` (nlen 288 > 286). The fixed
  literal stream with its last Adler-32 byte cut reports
  `corrupt_stream` with `out_size` 10 (its deflate data
  decoded fine); with its deflate data cut, and the
  zero-length stored stream with only 3 trailer bytes left,
  it reports `corrupt_stream` with `out_size` 0; a truncated
  stored block is `corrupt_stream` too.

## insufficient_output

`inflate_zlib_ex()` returns `insufficient_output` when the
decoder sets `overflow`, and `inflate_zlib()` returns false
with `produced == 0` in that case.

- `insufficient_output`: a stored, a fixed literal, a fixed
  match, and the dynamic stream, each one byte short of
  their expected size, are all `insufficient_output`, report
  no produced size, and write nothing past the capacity.
  Through `inflate_raw` the fixed literal stream one byte
  short sets the `overflow` flag.

## bad_checksum

`inflate_zlib_ex()` sets `out_size` to the decoded size
before checking the Adler-32 trailer, so a bad checksum
still reports how much was decoded.

- `bad_checksum`: the fixed match stream with its last
  Adler-32 byte flipped is `bad_checksum` with `out_size`
  20 and the right 20 bytes; the wrapper returns false, sets
  `produced` to 20, and returns false with `produced ==
  nullptr` too. The stored stream with a flipped Adler byte
  is `bad_checksum` with `out_size` 14.
- `zlib_wrapper`: on a valid stream `inflate_zlib()` returns
  true, sets `produced` to the decoded size, and returns true
  with `produced == nullptr`; on a corrupt stream it returns
  false and sets `produced` to 0, with `produced == nullptr`
  too.

## Mutation controls

[`tests/cmake/inflate_unit.cmake`](../../tests/cmake/inflate_unit.cmake)
registers one CTest test per case plus `inflate_unit_all`,
and seven `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same check against a configure-time copy
of `src/startup_stubs/inflate.h` with one guard dropped (the
fragment fails configure if the anchor is gone), and runs the
case that guard must catch. The edits keep the header
compiling, so a control fails because the result is wrong,
not because the build fails.

- `inflate_unit_fdict_flag_mut`: the FDICT flag is no longer
  rejected; `corrupt_stream` then sees the `0x78 0xbb`
  stream decode as ok instead of `corrupt_stream`.
- `inflate_unit_fcheck_mod_mut`: the FCHECK test changes
  from `% 31 != 0` to `% 31 != 1`; `corrupt_stream` then
  sees the `0x78 0x9d` stream (whose header is 1 mod 31)
  decode as ok instead of `corrupt_stream`.
- `inflate_unit_stored_nlen_mut`: the stored block's
  `LEN ^ NLEN` check is dropped; `stored` then sees a block
  with a bad NLEN copy its payload instead of being refused.
  The replacement still references `check`, so the mutant
  still compiles under `-Werror=unused-variable`.
- `inflate_unit_oversubscribed_huffman_mut`:
  over-subscribed Huffman sets are no longer rejected;
  `construct` then sees lengths `{1, 1, 1}` construct
  instead of being rejected. The replacement keeps `left`
  referenced via `(void)left`, so the mutant still compiles.
- `inflate_unit_dynamic_eob_required_mut`: a dynamic block
  with no code for the end-of-block symbol is accepted
  instead of refused; `dynamic_errors` then sees the
  missing-EOB block accepted. A plain drop of the check is
  unobservable (`codes()` can never emit symbol 256 without
  a code for it, so it fails at EOF either way), so the
  mutant returns true on a missing EOB to make the guard
  observable.
- `inflate_unit_reserved_block_type_mut`: reserved block
  type 3 is accepted instead of refused; `stored` then sees
  `inflate_raw` return true on type 3 instead of false.
- `inflate_unit_adler_modulo_mut`: Adler-32 reduces `a`
  modulo 65519 instead of 65521; `adler32` then sees the
  5552-, 5553- and 11104-byte values change. The small
  vectors never reach the modulus, so only the long cases
  catch this mutant.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/inflate_unit_meta_check.py
PASS: inflate_unit: 14 cases, 7/7 mutations killed (g++)
```

Scratch CMake + CTest (standalone configure of the fragment,
via symlinked `src`/`tests` under `out/inflate-scratch`; the
full configure needs DXC, unavailable on Linux):

```text
ctest --test-dir out/inflate-scratch/build --no-tests=error -R '^inflate_unit'
100% tests passed, 0 tests failed out of 22
```

That is 14 per-case tests, `inflate_unit_all`, and the
7 `WILL_FAIL TRUE` mutation controls. `form_coverage_check.py`
passes, `docs_links_check.py` passes (208 files, 802 links),
`bidi_controls_check.py` passes (2827 files), and
`git diff --check` is clean. The full `python-linux` suite
(`tools/run_checks_parallel.py`, from the CI workflow) passes:

```text
all 299 checks passed
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^inflate_unit' -V
```
