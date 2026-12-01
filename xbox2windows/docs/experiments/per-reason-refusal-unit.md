# Unit, boundary, ranking, delta-report, and mutation tests for PerReasonRefusalCensus

`x2w_startup::PerReasonRefusalCensus` in
[`src/startup_stubs/per_reason_refusal_census.h`](../../src/startup_stubs/per_reason_refusal_census.h)
is a lock-protected, bounded per-`(key, reason)` refusal census.
`note()` sanitizes the label and reason, counts distinct
`(key, reason)` pairs up to `max_entries == 128` with detail
reporting for the first `detail_entries == 8`, keeps per-key totals
up to `max_keys == 1024` (key 0 counted apart as unkeyed), and
`report()` emits a summary, per-pair lines, the `top_keys == 32`
key totals (calls descending, smaller key winning ties), a
key-overflow line, and a no-pipeline-key line, with periodic
(`only_if_changed`) deltas that a forced report must not clear. The
source itself is unchanged by this change; only tests are added. The
existing `tests/startup_per_reason_refusal_census_check.cpp`
coverage is untouched, and the new check uses the disjoint
`per_reason_refusal_unit` prefix so test names do not collide.

[`tests/per_reason_refusal_unit_check.cpp`](../../tests/per_reason_refusal_unit_check.cpp)
includes only `startup_stubs/per_reason_refusal_census.h` and
exercises the header directly. No GPU, no device and no title data
is needed: the check is portable C++17 and header-only against
`src`, pure in-memory, with no temp files. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, and a valid case
pins the exact report lines or the exact counters.
[`tests/per_reason_refusal_unit_meta_check.py`](../../tests/per_reason_refusal_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17` on Linux (or `cl` where `g++` is absent; it fails
naming both compilers when neither is present), and compiles each
of the seven CMake mutation copies the same way.

## Constructor and label sanitization

`max_label_bytes == 32` keeps the first 31 label chars plus the
NUL; a null or empty label falls back to `"per-reason"`, and
CR/LF in a label become spaces.

- `ctor_default_label`: the default label is `per-reason` in the
  summary after one note.
- `ctor_null_label`: a null label falls back to `per-reason`.
- `ctor_empty_label`: an empty label falls back to `per-reason`.
- `ctor_long_label_truncated`: a 42-char label
  (`abcdefghijklmnopqrstuvwxyz0123456789ABCDEF`) is truncated to
  its first 31 chars (`abcdefghijklmnopqrstuvwxyz01234`), and the
  tail `56789ABCDEF` is absent from the report.
- `ctor_label_newlines`: the label `"slot\r67\nx"` is reported as
  `"slot 67 x"`.

## Reason sanitization

`max_reason_bytes == 64` keeps the first 63 reason chars plus the
NUL; a null or empty reason falls back to `"unknown"`, and CR/LF
in a reason become spaces.

- `reason_null_empty_merge`: `note(1, nullptr)` is detailed, then
  `note(1, "")` merges into it (not detailed), for total 2,
  one entry, and `reason=unknown calls=2`.
- `reason_newlines_sanitized`: `"line1\nline2\rline3"` is reported
  as `"line1 line2 line3"`, and `"a\rb"` as `"a b"`.
- `reason_long_truncated`: a 70-char reason of `r` is truncated to
  63 `r`s, while a 63-char reason of `s` is kept whole.

## Distinct pairs, duplicates, and frames

A duplicate `(key, reason)` increments `calls` and returns false;
it never moves `first_frame`. A frame below 0 is omitted from the
pair line, while frame 0 is emitted.

- `distinct_pairs_first_frame`: `(0x1001, missing_root, 10)`,
  `(0x1001, srv_unavailable, 20)`, and `(0x2002, missing_root, 30)`
  are three detailed pairs with `distinct_keys == 2`, each pair
  line carrying its own `first_seen_frame`.
- `duplicate_preserves_first_frame`: three notes of
  `(0x1001, missing_root)` with frames 10, 99, and 42 give
  `calls=3` with `first_seen_frame=10`.
- `frame_negative_omitted_zero_emitted`: the default frame -1 and
  an explicit frame -1 omit `first_seen_frame`, while frame 0
  emits `first_seen_frame=0`.

## Detail budget

`detail_entries == 8`: `note()` returns true only on the first
insertion of one of the first eight distinct pairs.

- `detail_budget_boundary`: the first seven distinct pairs are
  detailed, a duplicate consumes no budget, the eighth distinct
  pair is detailed, and the ninth and tenth are not, while
  `entry_count()` still grows to 10 and `total()` is 11.

## Entry and key saturation

`max_entries == 128` caps the pair table; calls past it advance
`total_` and `overflow_calls_`. Per-key totals keep updating past
the pair cap up to `max_keys == 1024`, and calls for keys past
that cap advance `unstored_key_calls_`.

- `max_entries_saturation`: filling 128 pairs gives
  `entry_count == 128`, `distinct_keys == 128`, and
  `overflow_calls == 0`; two further distinct pairs give
  `overflow_calls == 2` and `total == 130`; a duplicate of a
  stored pair is not overflow (`overflow_calls` stays 2,
  `total == 131`); the summary pins
  `total 131; distinct keys 128, distinct pairs 128 (overflow calls 2)`.
- `keys_past_pair_cap`: 208 distinct keys noted once, then the
  last 40 noted 10 more times each, give `total == 608`,
  `entry_count == 128`, `overflow_calls == 480`, a forced report
  of 162 lines (summary, 128 pairs, 32 key totals, one overflow
  line), the smallest boosted key (`0x10a8`) ranked first with
  `calls=11`, an overflow line of `keys 176 calls 256
  unstored-calls 0`, and no pair line for that boosted key.
- `max_keys_saturation_unstored`: noting keys 1..1024 then the
  dropped key `0xffffffffffffffff` five times gives
  `total == 1029`, `overflow_calls == 901`, an overflow line of
  `keys 992 calls 992 unstored-calls 5`, and the dropped key's hex
  never appears in any report line.

## Key zero

Key 0 is counted apart in `unkeyed_calls_` and never ranked, but
its pairs are still stored in `entries_` up to the 128 cap.

- `key_zero_ranked_excluded`: `note(0, "graphics/no_pipeline_key")`
  and `note(0x22, "graphics/no_translation")` give a
  `no-pipeline-key: calls 1` line, a ranked key-total for `0x22`,
  a pair line for key 0, and no key-total line for key 0.
- `key_zero_entry_cap`: 130 distinct reasons for key 0 give
  `entry_count == 128`, `distinct_keys == 1`,
  `overflow_calls == 2`, a forced report of 130 lines (summary,
  128 key-0 pairs, and the no-pipeline-key line), a
  `no-pipeline-key: calls 130` line, and no key-total or
  key-overflow line.

## report() and periodic deltas

`report(emit, only_if_changed)` returns false with no lines when a
periodic report finds nothing changed. A forced report
(`only_if_changed == false`) returns true even when unchanged, and
leaves `reported_` and the per-entry and per-key reported counters
intact, so the next periodic report still sees the delta.

- `report_empty_and_forced`: an empty periodic report returns
  false with no lines; an empty forced report returns true with
  only the zero summary, and a periodic report still returns false
  afterwards.
- `report_forced_leaves_delta`: after a first periodic report, a
  duplicate note and a forced report (4 lines, including the
  forced zero overflow line) are followed by a periodic report
  that still returns true with 3 lines (summary, the pair with
  `calls=2`, and its key-total with `calls=2`) and no overflow
  line; the next periodic report returns false.
- `report_periodic_delta_only_changed`: after a first periodic
  report of 5 lines, duplicating the second pair gives a 3-line
  delta (summary, that pair with `calls=2`, and its key-total,
  now ranked first with `calls=2`); a new third pair then gives a
  3-line delta for that pair alone.
- `report_unkeyed_delta`: a key-0 note gives a 3-line periodic
  delta (summary, pair, `no-pipeline-key: calls 1`); unchanged it
  returns false; a second key-0 note gives a 3-line delta with
  `calls 2`; a forced report still names `calls 2`.

## Ranking and key overflow

Key totals rank by `calls` descending, with the smaller key
winning a tie, and only the first `top_keys == 32` are printed.
A forced report emits the key-overflow line even when the rest is
zero; a first periodic report omits it when nothing overflows, and
emits it when the rest changes.

- `report_top_keys_sort_tie_break`: keys `0x20`/`0x50` with 5
  calls, `0x10`/`0x30` with 3, and `0x40` with 1 rank in exactly
  that order.
- `report_top_keys_cutoff_32`: 40 one-call keys plus keys 100 and
  101 with 5 calls each give 32 ranked totals (100, 101, then
  keys 1..30), keys 31..40 unranked, and an overflow line of
  `keys 10 calls 10 unstored-calls 0` for a total of 50.
- `report_key_overflow_omission_emission`: with two keys a forced
  report emits `key-overflow: keys 0 calls 0 unstored-calls 0`
  while a first periodic report omits the overflow line (5 lines);
  with forty keys a first periodic report emits
  `key-overflow: keys 8 calls 8 unstored-calls 0`.
- `report_key_overflow_delta_change`: 32 keys with 10 calls each
  plus 8 keys with 1 call give a first periodic report of 74
  lines with overflow `keys 8 calls 8`; one more note on key 40
  (still outside the top set) gives a 3-line delta (summary, the
  changed pair with `calls=2`, and overflow `keys 8 calls 9`)
  with no key-total line for key 40.

## Multi-threaded stress

- `multithreaded_note_report`: 8 threads noting disjoint keys 100
  times each give `total == 800`, 8 pairs, 8 distinct keys, and
  `overflow_calls == 0`, with a forced report of 18 lines; 8
  concurrent forced reports each emit the same 18 lines and the
  same total-800 summary. A second phase interleaves notes and
  forced reports across 4 threads (100 notes each) and still gives
  `total == 400`, 4 pairs, 4 distinct keys, and
  `overflow_calls == 0`. All constants used inside the thread
  lambdas are `static constexpr`, as MSVC requires.

## Mutation controls

[`tests/cmake/per_reason_refusal_unit.cmake`](../../tests/cmake/per_reason_refusal_unit.cmake)
registers one CTest test per case plus `per_reason_refusal_unit_all`,
and seven `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`src/startup_stubs/per_reason_refusal_census.h` with one guard
dropped (the fragment fails configure if the anchor is gone), and
runs the case that guard must catch. The edits keep the header
compiling, so a control fails because the result is wrong, not
because the build fails.

- `per_reason_refusal_unit_reason_overwrite_mut`: a note matches on
  key alone; `distinct_pairs_first_frame` then merges the second
  reason on the same key instead of detailing a new pair.
- `per_reason_refusal_unit_detail_budget_mut`: the detail budget
  admits the ninth distinct pair; `detail_budget_boundary` then
  sees it detailed.
- `per_reason_refusal_unit_key_tie_order_mut`: equal key totals
  rank the larger key first; `report_top_keys_sort_tie_break`
  then sees the tie order reversed.
- `per_reason_refusal_unit_key_zero_ranked_mut`: key 0 enters the
  ranked key totals; `key_zero_ranked_excluded` then sees a
  key-total line for key 0.
- `per_reason_refusal_unit_forced_report_delta_mut`: a forced
  report clears the periodic delta state;
  `report_forced_leaves_delta` then sees the next periodic report
  return false with no lines.
- `per_reason_refusal_unit_sanitize_newline_mut`: CR/LF are
  preserved instead of becoming spaces;
  `reason_newlines_sanitized` then sees the newlines survive.
- `per_reason_refusal_unit_overflow_account_mut`: calls past the
  pair cap no longer count as overflow;
  `max_entries_saturation` then sees `overflow_calls() == 0`
  instead of 2.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/per_reason_refusal_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^per_reason_refusal_unit' -V
```
