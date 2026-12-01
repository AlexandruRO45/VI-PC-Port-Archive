# Portable tests for FrozenComputeRequests

`x2w::FrozenComputeRequests` in
[`src/frozen_compute_requests.h`](../../src/frozen_compute_requests.h)
is the slot-67 pre-dispatch cache: `put()` stores a copy of a
`ComputeRequest` until `take()` hands it to dispatch, evicting
oldest first when the entry count or the byte budget runs out, and
`stats()` reports hits, misses, evictions, bytes and entries. The
source itself is unchanged by this change; only tests are added. The
existing `tests/native_frozen_request_check.cpp` coverage is
untouched.

[`tests/frozen_compute_requests_check.cpp`](../../tests/frozen_compute_requests_check.cpp)
tests it with standard C++17 only (`<list>`, `<mutex>`,
`<unordered_map>`, `<thread>`; no device, no graphics API), linking
only that check plus `src/shader_compute_request.cpp` (for
`compute_request_wave32`), so it compiles and runs with any C++17
compiler, including `g++` on Linux and MSVC on Windows. Every
mismatch prints `FAIL: <case>: ...` to stderr and exits non-zero,
and a case that throws unexpectedly is reported as a failure of that
case instead of aborting the run.

Capacity, not size, is the budget: `size()` sums the six
`std::string` capacities of a request. The check never assumes a
capacity: `charged()` puts one request into a fresh oversized pool
and reads `stats().bytes`, so the exact-fit and
over-by-one cases hold on any standard library, where a short string
still reserves its small-string capacity. The multi-eviction case
never searches for an exact charge: MSVC STL grows capacity in
16-byte quanta, so some exact targets are unreachable, and it instead
measures a large request whose charge exceeds twice the small charge.
On the Linux `g++` run the
base fixture (4-byte code, `"data"`, `"root"`, a 96-byte description,
a 28-byte state block A, an empty `sb`) charges 184 bytes.

- `enabled_defaults`: the defaults (`32 MiB`, 4096 entries) are
  enabled, `(0, 4096)`, `(32 MiB, 0)` and `(0, 0)` are disabled,
  `(1, 1)` is enabled, and a fresh pool reports all-zero stats.
- `exact_byte_fit`: a pool whose `max_bytes` equals the measured
  charge stores the request with `bytes` equal to the budget.
- `byte_over_by_one_refused`: a pool whose `max_bytes` is one less
  than the charge refuses the put (`entries` 0, `evicted` 0) and the
  following `take()` counts one miss.
- `oversized_no_evict`: a pool holding one request at its exact
  budget refuses a 1000-byte-code request, keeps the stored request,
  and reports no eviction.
- `fifo_entry_eviction`: a 2-entry pool holding keys 1 and 2 evicts
  1 then 2 as keys 3 and 4 arrive; the final stats are hits 2,
  misses 2, evicted 2, bytes 0, entries 0.
- `byte_eviction_single`: a pool budgeted at twice the charge holds
  keys 1 and 2, then evicts only key 1 for key 3.
- `byte_eviction_multi`: a pool budgeted at the large charge plus
  one small charge holds keys 1, 2 and 3, then evicts keys 1 and 2
  for the large key 99, keeping 3 and 99.
- `duplicate_before_eviction_entries`: a duplicate key in a full
  2-entry pool returns before eviction (no eviction, the stored
  request keeps its original code) and the other entry survives.
- `duplicate_before_eviction_bytes`: the same, in a pool full to its
  byte budget.
- `duplicate_after_take_reinsert`: a key taken out can be put again
  with new contents, and the second take returns the new request.
- `caller_mutation_isolation`: mutating the caller's request after
  `put()` (code, state block A, data) leaves the stored copy
  unchanged.
- `stats_accounting`: a scripted sequence (duplicate put, a miss, a
  hit, an eviction, a second miss, two hits) ends at hits 3, misses
  2, evicted 1, bytes 0, entries 0, with the intermediate stats
  pinned along the way.
- `take_restores_headroom`: taking one request out of a pool full to
  its byte budget lets the next put fit without evicting the other
  entry.
- `wave32_set`: state block A byte 18 `0x10` stores wave32 even when
  the caller passed `wave32` false.
- `wave32_clear`: byte 18 `0x00` stores wave64 even when the caller
  passed `wave32` true.
- `wave32_bit_variants`: byte 18 `0x30` and `0x1f` are wave32,
  `0x20` and `0x0f` are wave64, `0x10` in byte 17 is wave64, and
  `0x10` in byte 18 with byte 17 `0xff` is wave32.
- `wave32_short_sa`: state blocks of 0, 1, 19, 27 and 29 bytes all
  store wave32 (`compute_request_wave32` returns true for any size
  other than 28).
- `concurrency_distinct`: 8 threads putting 64 distinct keys each
  store 512 entries with no evictions, then 8 threads taking
  disjoint subsets return every key exactly once (hits 512, misses
  0, bytes 0, entries 0).
- `concurrency_same_key_put`: 8 threads putting the same key store
  exactly one entry.
- `concurrency_same_key_take`: 8 threads taking the same key hand
  it to exactly one caller (hits 1, misses 7).

## Mutation controls

[`tests/cmake/frozen_compute_requests.cmake`](../../tests/cmake/frozen_compute_requests.cmake)
registers one CTest test per case plus `frozen_compute_requests_all`,
and six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each control
builds the same check against a configure-time copy of
`frozen_compute_requests.h` with one guard changed (the fragment
fails configure if the anchor is gone), and runs the case that guard
must catch. The mutated header copy is included `BEFORE` `src`, so
the check picks it up while `shader_compute_request.h` still comes
from `src`:

| Control | Changed guard | Control case |
| --- | --- | --- |
| `frozen_compute_requests_enabled_bytes_mut` | `enabled()` returns `max_entries_` only: a zero byte budget reports enabled | `enabled_defaults` |
| `frozen_compute_requests_byte_guard_mut` | byte eviction compares against the whole budget instead of the remaining headroom: a put never evicts for bytes | `byte_eviction_single` |
| `frozen_compute_requests_duplicate_mut` | the duplicate-key early return becomes `if (false)`: a duplicate put evicts the oldest request | `duplicate_before_eviction_entries` |
| `frozen_compute_requests_evicted_counter_mut` | `++evicted_` becomes `evicted_ += 0`: evictions are no longer counted | `stats_accounting` |
| `frozen_compute_requests_wave32_assign_mut` | `put()` forces `wave32` true instead of reading state block A | `wave32_clear` |
| `frozen_compute_requests_take_bytes_mut` | `take()` returns no bytes to the budget: the next put evicts instead of fitting | `take_restores_headroom` |

## Checks

[`tests/frozen_compute_requests_meta_check.py`](../../tests/frozen_compute_requests_meta_check.py)
audits the contract on Linux and then executes it natively with
`g++ -std=c++17 -Wall -Wextra -Werror -pthread`: it compiles and
runs the real C++ test (all 20 cases, each also run singly) and
compiles and runs every CMake-anchored header mutation against its
pinned control case, expecting each mutant to fail loudly. The C++
and meta-check mutation sets are 1:1: every mutation is compiled
against a real C++ copy, with no model-only mutation. All 6
mutations are killed natively on Linux.

One flag is downgraded, and only that one: the unmodified
`src/shader_compute_request.cpp` triggers
`-Wmissing-field-initializers` on g++ 13 at the `GraphicsRequest`
aggregate initialiser in `read_graphics_request` (the `rtv_request`
and `rtv_formats` members have no explicit initialiser there), so
the native compile adds `-Wno-error=missing-field-initializers`.
Every other warning stays an error, and the source itself is
unchanged.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/frozen_compute_requests_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^frozen_compute_requests' -V
```
