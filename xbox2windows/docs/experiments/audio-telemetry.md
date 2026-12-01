# Unit and mutation tests for x2w_audio

`x2w_audio` in
[`src/startup_stubs/audio_telemetry.h`](../../src/startup_stubs/audio_telemetry.h)
is the bounded-counter half of the optional Opus decode path:
saturating 64-bit counter increments, a snapshot of the eleven
Opus counters, a saturating running total, and the total of the
eight refusal fields. The source itself is unchanged by this
change; only tests are added. The existing
`tests/startup_xapu_opus_count_check.cpp` coverage of the Opus
count path is untouched.

[`tests/audio_telemetry_check.cpp`](../../tests/audio_telemetry_check.cpp)
includes only `startup_stubs/audio_telemetry.h` and exercises a
fresh counter or snapshot per case. No device, no Opus library
and no Windows header is needed: the check is portable C++17
and header-only against `src`. Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, and a valid
case pins the exact counter value, snapshot field, or total.
[`tests/audio_telemetry_meta_check.py`](../../tests/audio_telemetry_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17 -pthread` on Linux, and compiles each of the
six CMake mutation copies the same way.

## saturating_add

`saturating_add(counter, amount)` loads the counter, computes
`amount > UINT64_MAX - seen ? UINT64_MAX : seen + amount`, and
stores the result with a compare-exchange loop, so a counter
that would overflow instead stops at `UINT64_MAX`. An amount
of 0 leaves the counter unchanged (`next == seen` returns
early), and the default amount is 1.

- `saturating_add_zero_amount_zero`: adding 0 to 0 stays 0.
- `saturating_add_zero_amount_max`: adding 0 to `UINT64_MAX`
  stays `UINT64_MAX`.
- `saturating_add_default_one`: the default amount adds 1
  twice from 0, and leaves a full counter at `UINT64_MAX`.
- `saturating_add_exact_fit`: `(UINT64_MAX - 10) + 10` is
  `UINT64_MAX`.
- `saturating_add_overflow_by_one`: `(UINT64_MAX - 10) + 11`
  clamps to `UINT64_MAX` instead of wrapping to 0.
- `saturating_add_max_to_nonzero`: adding `UINT64_MAX` to 5
  and to 1 both clamp to `UINT64_MAX`.
- `saturating_add_concurrent_exact`: 8 threads x 1000
  default increments sum to exactly 8000.
- `saturating_add_concurrent_saturation`: 8 threads x 1000
  increments from `UINT64_MAX - 100`, and 8 threads x 10
  increments of 100 from `UINT64_MAX - 50`, both end at
  exactly `UINT64_MAX` and never wrap.

## OpusCounters and snapshot

`OpusCounters` holds eleven atomics, all zero-initialized:
`type3_commands`, `packets_decoded`, `decoded_completions`,
and the eight `refused_*` fields. `snapshot()` loads each
field once, in struct order, into a plain
`OpusCounterSnapshot`; the header notes the fields are exact
on their own but the snapshot is not a single coherent read
while another thread enqueues.

- `snapshot_zero_init`: a fresh `OpusCounters` snapshots to
  0 in all eleven fields, and a default `OpusCounterSnapshot`
  is 0 in its fields too.
- `snapshot_distinct_primes`: eleven distinct prime values
  (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31) stored across
  all eleven fields read back in the same field, so a swap
  between any two fields fails.

## saturating_total

`saturating_total(total, value)` updates `total` in place to
`value > UINT64_MAX - total ? UINT64_MAX : total + value`
and returns the new total, so the return value and the
mutated variable always agree.

- `saturating_total_basic`: 0 + 5 returns 5 and leaves
  `total` at 5, then + 7 returns 12 and leaves `total` at
  12, and adding 0 leaves it at 12.
- `saturating_total_exact_fit`: `(UINT64_MAX - 10) + 10`
  returns and stores `UINT64_MAX`.
- `saturating_total_overflow_by_one`: `(UINT64_MAX - 10) + 11`
  returns and stores `UINT64_MAX` instead of wrapping.

## refused_total

`refused_total(s)` folds `saturating_total` over the eight
`refused_*` fields only, in order, so the three non-refusal
fields never contribute and a cross-field sum clamps at
`UINT64_MAX` instead of wrapping.

- `refused_total_ignores_non_refused`: `type3_commands` 100,
  `packets_decoded` 200 and `decoded_completions` 300 total
  0, and total 4 once `refused_header` is 4.
- `refused_total_single_header`: only `refused_header` set
  (7) totals 7.
- `refused_total_single_short_command`: only
  `refused_short_command` set (11) totals 11.
- `refused_total_single_unknown_handle`: only
  `refused_unknown_handle` set (13) totals 13.
- `refused_total_single_queue_full`: only
  `refused_queue_full` set (17) totals 17.
- `refused_total_single_invalid_argument`: only
  `refused_invalid_argument` set (19) totals 19.
- `refused_total_single_opus_error`: only
  `refused_opus_error` set (23) totals 23.
- `refused_total_single_capacity`: only `refused_capacity`
  set (29) totals 29.
- `refused_total_single_out_of_memory`: only
  `refused_out_of_memory` set (31) totals 31.
- `refused_total_sum_all_refused`: all eight refusal fields
  set to 7, 11, 13, 17, 19, 23, 29 and 31 sum to 150.
- `refused_total_cross_field_overflow`: `refused_header`
  `UINT64_MAX - 10` plus `refused_short_command` 11 clamps
  to `UINT64_MAX`, and `refused_header` `UINT64_MAX` plus
  `refused_out_of_memory` 1 stays `UINT64_MAX`.

## Mutation controls

[`tests/cmake/audio_telemetry.cmake`](../../tests/cmake/audio_telemetry.cmake)
registers one CTest test per case plus `audio_telemetry_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same check against a configure-time copy of
`src/startup_stubs/audio_telemetry.h` with one guard dropped
(the fragment fails configure if the anchor is gone), and runs
the case that guard must catch. The edits keep the header
compiling, so a control fails because the counter value is
wrong, not because the build fails.

- `audio_telemetry_add_overflow_mut`: `saturating_add` no
  longer clamps on overflow; `saturating_add_overflow_by_one`
  then expects `UINT64_MAX` and gets 0.
- `audio_telemetry_add_default_mut`: the default increment
  is 2 instead of 1; `saturating_add_default_one` then
  expects 1 and gets 2.
- `audio_telemetry_snapshot_swap_mut`: `snapshot` swaps
  `packets_decoded` and `decoded_completions`;
  `snapshot_distinct_primes` then expects 3 and 5 and gets
  5 and 3.
- `audio_telemetry_total_overflow_mut`: `saturating_total`
  no longer clamps on overflow;
  `saturating_total_overflow_by_one` then expects
  `UINT64_MAX` and gets 0.
- `audio_telemetry_refused_includes_type3_mut`:
  `refused_total` counts `type3_commands` instead of
  `refused_header`; `refused_total_ignores_non_refused`
  then expects 0 with only non-refusal fields set and gets
  100.
- `audio_telemetry_refused_capacity_mut`: `refused_total`
  drops `refused_capacity`;
  `refused_total_single_capacity` then expects 29 and gets 0.

## Verification

Linux (this host, `g++ -std=c++17 -pthread`):

```text
/tmp/pe-env/bin/python -B tests/audio_telemetry_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^audio_telemetry' -V
```
