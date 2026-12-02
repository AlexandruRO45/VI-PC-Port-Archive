# Command list slot names: reuse the fixture for the mutation controls

`x2w_list_slots::name` and the slot constants in
[`src/startup_stubs/command_list_slot_names.h`](../../src/startup_stubs/command_list_slot_names.h)
name the slots of the desktop graphics command list for the
`x2w-noop` log, so a line reads
`CommandList::slot14(Dispatch)` instead of
`CommandList::slot14`. The 0 to 61, 139 and 148 rows were
checked against the GXDK 261000 desktop command-list table
through a local oracle outside the repository; the header
itself records only the public desktop method names and the
slot numbers. The source itself is unchanged by this change;
only tests are added.

The console table shifts the desktop order. Slots 28 to 31
are `BeginQuery`, `EndQuery`, `ResolveQueryData` and
`SetPredication`, which sit before the desktop
`SetDescriptorHeaps` rather than after `DiscardResource`, so
slots 32 to 55 are the desktop slots 28 to 51 plus four
(`SetDescriptorHeaps` through `DiscardResource`). Slots 56 to
58 are the unshifted desktop `SetMarker`, `BeginEvent` and
`EndEvent`. Slot 61 is `ExecuteIndirect` (desktop 59, plus
two). Slot 139 is the console reset path the title calls,
named `Reset (console)` so it stays distinct from the base
`Reset` at slot 10. Slots 59, 60, 62 to 138 and 140 and above
stay unnamed, including 148, the allocation path used by
`list_allocate_upload`.

## Reuse instead of a duplicate table

PR #3870 first added a second table as the
`command_list_slot_names_unit` suite. Review pointed out that
[`tests/startup_command_list_slot_names.cpp`](../../tests/startup_command_list_slot_names.cpp)
already checks the named slots 0–58, 61 and 139 and the
relevant shifted boundaries, and its explicit assertions at
slots 0, 31, 32, 55, 57, 58, 61 and 139 catch the six
mutations below, so the duplicate suite is removed in full
(the five `command_list_slot_names_unit` files are gone) and
the fixture carries the mutation controls instead. That keeps
one expected mapping for future slot changes.

Two small changes make the fixture usable as the mutation
runner. Its include changed from
`../src/startup_stubs/command_list_slot_names.h` to
`startup_stubs/command_list_slot_names.h`, so a mutated copy
placed earlier on the include path replaces the real header
instead of the relative path resolving past it, and
[`tests/cmake/startup_command_list_slot_names.cmake`](../../tests/cmake/startup_command_list_slot_names.cmake)
adds `target_include_directories(startup_command_list_slot_names
PRIVATE src)` to the existing target defined in
`CMakeLists.txt`, which is untouched. The fixture also gained
the assertions the duplicate suite had and it lacked: every
slot constant, the desktop table entries the shifted and
marker ranges index into, the integer limits, and the whole
unnamed 62 to 138 range spelled out explicitly.

## Added assertions

- Constants: `desktop_method_count == 51`,
  `first_desktop_method == 9`, `console_shift == 4`,
  `resource_barrier_slot == 26`, `first_shifted_slot == 32`,
  `last_shifted_slot == 55`, `first_desktop_marker_slot == 56`,
  `last_desktop_marker_slot == 58`,
  `execute_indirect_slot == 61`, `reset_slot == 139`.
- Desktop table entries: `desktop_names[0]` is `Close`, `[17]`
  is `ResourceBarrier` (desktop slot 26), `[19]` is
  `SetDescriptorHeaps` (desktop slot 28), `[42]` is
  `DiscardResource` (desktop slot 51), `[43]` is `BeginQuery`
  (desktop slot 52), `[47]` is `SetMarker` (desktop slot 56),
  and `[50]` is `ExecuteIndirect` (desktop slot 59).
- Integer limits: `name(-2)`, `INT_MIN` and `INT_MAX` all
  return `nullptr`.
- Explicit unnamed range: every slot from 62 to 138 returns
  `nullptr`, and so do 140, 141 and 1000.

The rest of the fixture is unchanged: the handled slots 0 to
58, 61 and 139 with the desktop method each one is, the runs
between them, the shifted run 32 to 55, the uniqueness sweep
over slots 0 to 199 (61 named slots), and the spot-checked
unnamed slots (59, 60, 62, 63, 64, 66, 68, 70, 71, 72, 74,
75, 100, 126, 131, 132, 138, 140, 142, 146, 147, 148, 149,
255, 256, 999, 4096, -1, -100).

## Mutation controls

[`tests/cmake/startup_command_list_slot_names.cmake`](../../tests/cmake/startup_command_list_slot_names.cmake)
registers six `WILL_FAIL TRUE` controls, mirroring
`era_gpu_alias_open_base_control` in `CMakeLists.txt`. Each
control builds the same fixture `.cpp` against a
configure-time copy of
`src/startup_stubs/command_list_slot_names.h` with one guard
dropped or weakened (the fragment fails configure if the
anchor is gone), and runs the fixture, which that guard must
catch. The edits keep the header compiling, so a control fails
because the result is wrong, not because the build fails.

- `startup_command_list_slot_names_iunknown_lower_mut`: the
  IUnknown range drops its lower bound (`slot >= 0` becomes
  `slot > 0`), so slot 0 falls through every branch and
  returns `nullptr`; the fixture then expects
  `QueryInterface` at slot 0 and fails.
- `startup_command_list_slot_names_query_upper_mut`: the query
  range ends one slot early (`slot <= 31` becomes
  `slot <= 30`), so slot 31 falls into the shifted range and
  returns `ExecuteBundle`; the fixture then expects
  `SetPredication` at slot 31 and fails.
- `startup_command_list_slot_names_shift_amount_mut`: the console
  shift grows by one (`slot - console_shift` becomes
  `slot - console_shift + 1`), so slot 32 returns
  `SetComputeRootSignature` instead of `SetDescriptorHeaps`
  and slot 55 returns `BeginQuery` instead of
  `DiscardResource`; the fixture then fails at both ends of
  the shifted range.
- `startup_command_list_slot_names_marker_upper_mut`: the marker
  range ends at its first slot (`slot <=
  last_desktop_marker_slot` becomes `slot <=
  first_desktop_marker_slot`), so slots 57 and 58 fall through
  to `nullptr`; the fixture then expects `BeginEvent` and
  `EndEvent` there and fails.
- `startup_command_list_slot_names_execute_indirect_name_mut`:
  slot 61 returns the wrong name (`ExecuteIndirect` becomes
  `ExecuteBundle`); the fixture then expects `ExecuteIndirect`
  at slot 61 and fails.
- `startup_command_list_slot_names_reset_console_name_mut`: slot
  139 returns the base name (`Reset (console)` becomes
  `Reset`); the fixture then expects the console name at slot
  139 and fails, because the two reset rows are no longer
  distinct.

## Verification

[`tests/startup_command_list_slot_names_meta_check.py`](../../tests/startup_command_list_slot_names_meta_check.py)
audits the contract, compiles and runs the real fixture with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the six CMake mutation copies the same way, expecting 6/6
mutations killed.

Linux (this host, `g++ -std=c++17`):

```text
/tmp/pe-env/bin/python -B tests/startup_command_list_slot_names_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^startup_command_list_slot_names' -V
```
