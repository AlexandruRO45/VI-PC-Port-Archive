# CI regression guard for startup_stubs coverage

The `startup_stubs` test is the source-built control for the startup
stand-ins (`tests/startup_stub_check.py`, registered in `CMakeLists.txt`).
Issue #1149 item 1 noted the coverage can quietly vanish if a `-R` filter
is added to a Windows CI `ctest` invocation, so this guard is a CI
meta-check: it audits the registration and the CI invocations instead of
trusting that the test still runs.

## What the check verifies

`tests/startup_stubs_ci_check.py` (no-arg mode, standard library only;
the workflow is read with a line/indent parser because the CI Python
environment has no YAML package) verifies all of:

(a) `add_test(NAME startup_stubs ...)` exists in `CMakeLists.txt` (or a
    `tests/cmake/*.cmake` fragment), runs `tests/startup_stub_check.py`,
    and is not gated behind an off-by-default option or `WILL_FAIL`.
    The registration sits inside `if(EXISTS "${INTAKE_PYTHON}")`, a
    tool-presence guard, not an option gate.
(b) The non-PR Windows jobs run their full-suite invocations without
    dropping the test: `build-and-test` runs
    `ctest --preset dev --no-tests=error --parallel 4 -E '_hardware$'`
    in the non-PR branch, and `build-and-test-release` runs the matching
    `ctest --preset release ...` invocation. Neither carries a `-R`
    filter, and the `-E '_hardware$'` pattern does not match
    `startup_stubs`.
(c) The `pr` test preset in `CMakePresets.json` is recorded accurately:
    its include filter is a smoke subset that excludes `startup_stubs`,
    so pull-request runs do not execute it. That is reported, not treated
    as a failure; the enforced failure is a `-R` / `-E` that drops the
    test from a dev/release run. Any such addition fails loudly naming
    the exact job, line and regex.
(d) Every violation prints `FAIL: <reason>` to stderr.

A full-suite invocation is a `ctest` line carrying `--parallel` or
`--output-junit`. The separate focused step
`ctest --preset dev -R '^native_dxil_llvm_ident_controls$'` is an extra
check on top of the full run, not a replacement for it, so its `-R` is
not flagged.

## Self-mutation suite

The check runs 7 mutations against scratch copies of the real repo files
(never the repo itself); each must be killed with its exact expected
error substring:

- `-R '^native_'` added to the Debug `ctest --preset dev` command
- `-R '^foo'` added to the Release `ctest --preset release` command
- `-E '_hardware$'` widened to `-E '(_hardware|startup_stubs)$'` on Debug
- `-E '_hardware$'` widened to `-E '.*'` on Release
- the `ctest --preset dev` invocation deleted
- `add_test(NAME startup_stubs` removed from `CMakeLists.txt`
- the `dev` preset name typoed to `deev` in the workflow

## Registration and runs

- CTest: `tests/cmake/startup_stubs_ci.cmake` registers
  `startup_stubs_ci_check` (auto-globbed by `CMakeLists.txt`).
- Linux CI: `tests/checks/python-linux/startup_stubs_ci.txt`.
- Linux:

```bash
./out/pe-env/bin/python -B tests/startup_stubs_ci_check.py
```

- Windows (after configure, proves the guard itself is registered):

```powershell
ctest --preset dev --no-tests=error -R '^startup_stubs_ci_check$' --output-on-failure
```

Windows CTest execution of the new test awaits Windows verification.
