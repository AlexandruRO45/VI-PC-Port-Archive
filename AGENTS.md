# Guide for coding agents

Read this before changing anything here. [CONTRIBUTING.md](CONTRIBUTING.md) has the rules for every contributor and
[docs/design.md](docs/design.md) the formats and the translator's runtime contract; this file adds what an agent
tends to get wrong.

## What this is

A port of the Xbox Series build of GTA VI that runs on the player's PC from their own copy, with **two runtimes** in
this repository:

- **`d3d12/` (`leonida.exe`, Rust)** — the playable Direct3D 12 runtime that translates the game's shaders and runs
  the game on Windows (and on Linux through Wine/Proton with VKD3D-Proton), launched via `Launcher.bat`,
  `scripts/play-d3d12.ps1` or `scripts/play-linux.sh`.
- **`make_game.py` + `runtime/` (`gta6rt.exe`, C++20)** — the offline RDNA2 → SPIR-V shader translator, asset exporter
  and recompiled PE loader that maps the game's executable and resolves its imports to shims (including a D3D12 →
  Vulkan layer).

Nothing of the game is in the repository.

## Where things are

- `d3d12/` is the playable Rust Direct3D 12 runtime workspace (`leonida.exe` and its crates), with its measured notes
  in [d3d12/docs/findings.md](d3d12/docs/findings.md) and runtime variables in
  [d3d12/docs/switches.md](d3d12/docs/switches.md).
- `runtime/` is the C++ PE loader, import shims and D3D12 → Vulkan layer (`gta6rt.exe`), plus CTest suites and GPU
  test harnesses in `runtime/test/`.
- `launcher/` holds the web launcher (`index.html`, `serve.py`) and the optional Rust native launcher
  (`launcher/native/`); `Launcher.bat` runs `tools/leonida_launcher.py`. `mods/` holds Lua, camera and archetype-swap
  mods.
- The notes under `docs/` record measured formats, indexed by [docs/README.md](docs/README.md); `docs/design.md` is the one quoted most.
- `scripts/` holds the launchers (`play-d3d12.ps1`, `play-linux.sh`), the GPU/Wine test runners (`run_gpu_tests.py`,
  `run_wine_tests.py`), the translator and standalone test runners (`run_semantic_tests.py`, `run_standalone_tests.py`),
  the red/green verifier (`red_green.py`), `check_no_game_data.py` (see the first hard rule below) and PowerShell build
  helpers.
- `viewer/` is the map and asset viewer: `index.html`, `studio.html` and `serve.py`, a local-only server for the
  exported world.
- `third_party/` holds the `rpf9-explorer` submodule (`tools/rpf9dump` needs `git submodule update --init`), the
  vendored `xtaskqueue` the `xgameruntime` shim links, the vendored `bcpack-rs` rANS decoder of the BCPack calibration
  tools, and the license notice for the Cargo `xma` crate linked by `runtime/xma_decoder` (`third_party/xma/`).
- `game/xbox-1.0.2.1.json` is the per-file size and SHA-256 manifest of the Xbox package — hashes only, no game content.
- `tests/semantic/` is the translator regression suite; a new translator rule comes with a small hand-written `.asm` fixture there.

## Hard rules

- **No game data, ever**: no archives, executables, carved files, shaders in any form (DXBC, FSSM, disassembly,
  SPIR-V), textures, audio, or logs and reports that quote them, in commits, issues, pull requests or test
  fixtures. A test that needs a shader builds its input by hand or reads it from the user's work folder.
  `python -I scripts/check_no_game_data.py <path> ...` reads the first bytes of the files you name, so it catches a
  renamed file the extension check in CI misses.
- **No keys, decryption or protection workarounds.** If a format turns out to be encrypted, write that down in
  `docs/design.md` and stop there.
- **Nothing online**: no Xbox Live or Rockstar services or domains.
- **Fix, don't disable**: a shader the translator rejects gets a rule, not a skip list. A new rule goes into the
  contract table in `docs/design.md` with how it was confirmed (a GPU test, a Mesa/LLVM reference, or a count over
  the corpus).

## Engineering bar

- **Fix the root cause, never stack workarounds.** Trace bugs, mismatches and regressions to their real cause rather
  than layering patches, special cases or silent fallbacks on top of earlier patches.
- **Keep code simple, clean, modular, maintainable and performant.** Structure changes into small, cohesive modules and
  functions with clear ownership — no spaghetti control flow, dead code or duplicated logic. On hot paths (frame
  submission, command replay, descriptor management, shader translation), be mindful of allocations, copies and
  repeated linear scans.
- **Run a separate, read-only reviewer agent before every pull request.** Always invoke an independent read-only
  reviewer agent (using one of the code-review models listed in
  [CONTRIBUTING.md](CONTRIBUTING.md#ai-assisted-contributions)) to audit the full diff, edge cases, red/green tests and
  clean-room rules before opening or updating a pull request. Address its findings and re-run it after non-trivial
  edits.

## Claim before you start

- Work is claimed in the coordination issue before a pull request is opened: the open issue titled "Coordinating
  who works on what". It moves to a new issue when the thread gets long, so look it up instead of using an old
  number:

  ```sh
  gh issue list -R ProjectLeonida/mandy --state open --search "Coordinating who works on what in:title"
  ```

  With no `gh` auth, the search link in [CONTRIBUTING.md](CONTRIBUTING.md) works in a browser; say so when you cannot
  read the claims at all rather than guessing that a thing is unclaimed.

  Check its tables and the open pull requests first. If someone has claimed the item or has a pull request for it,
  stop and tell the user instead of writing it a second time.
- Put the item ID from that issue in the pull request, and `Depends on: #N` for every pull request yours builds on.
- Found work you won't do yourself (a bug, a missing method, a stale doc, a follow-up of your own pull request)?
  Post it in the coordination issue as `finding: <one line>`, followed by where it is (file and line), why it matters,
  and whether it needs game files or particular hardware. The coordinator checks it and lists it for others.
- For the D3D12 → Vulkan layer (`runtime/shims/d3d12_*`, `runtime/src/vulkan_*`), also read
  [docs/d3d12_vulkan.md](docs/d3d12_vulkan.md) and the open pull requests: most of that work builds on a few of
  them. The page that tracked it, #313, was in the original repository and is gone.
- The original repository (`ItsNotRexed/Leonida`) went private on 23 November 2026. A `#N` written before that is
  an old number and links nowhere: do not cite one as if it could be read, and do not run `gh` against that
  repository. The old open issues are indexed by title in
  [#18](https://github.com/ProjectLeonida/mandy/issues/18) and the old open pull requests are kept as
  `old-pr/<old number>` branches ([#17](https://github.com/ProjectLeonida/mandy/issues/17)).

## Before you guess, look

- The format or behaviour may already be measured in `docs/design.md`. Quote the file and offset a claim comes from,
  or call it a hypothesis.
- Count over the whole corpus, not a sample: a rule that holds for 400 shaders can fail on the other 26 000.
- Frame rates of the D3D12 runtime (`d3d12/`): search [d3d12/docs/findings.md](d3d12/docs/findings.md) for the switch or
  function before measuring it, and measure as [docs/measuring_fps.md](docs/measuring_fps.md) says (a switch by turns
  inside one run). The variables are listed in [d3d12/docs/switches.md](d3d12/docs/switches.md).
- Show the test **fails without the fix**, not just that it passes with it. Run the new case on `main`, or revert
  only the source the change touches and run again (for D3D12 Rust crates and Python `tests/`,
  `python -I scripts/red_green.py <PR | ref>` automates this): a test that has never seen the old behaviour proves the
  test compiles, nothing about the fix. Say which of the two you did.
- Check the instrument before trusting the number: rebuild before `ctest` after switching branches (a stale binary
  is indistinguishable from a bug), compare the **change** between two branches rather than the file (a file diff
  carries their different bases), and read the test's own header before describing what it proves.

## Test without the game first

None of these need game files. Most run in seconds — the translator suite (over 550 files) takes a few minutes on a
multi-core machine, and the native builds take longer — so run the targeted test file or crate while you iterate and
the relevant full suite once before the pull request:

```powershell
python -I scripts/check_no_game_data.py            # every tracked file (or pass explicit paths)
python -m compileall -q make_game.py tools tests
python -I make_game.py --help
python -I scripts/run_semantic_tests.py tests/semantic   # translator suite, one file per core; no LLVM, SPIR-V tools or GPU needed
python -m unittest discover -s tests/semantic -p test_<name>.py   # one translator test file
python -I tests/test_<name>.py                     # standalone standard-library unit test
python -m unittest discover -s tests -p "test_docs_*.py" -v   # documentation and repo-hygiene checks
node --test tests/test_*.cjs                       # viewer streaming & studio tests; needs Node 22+
dotnet build tools/rpf9dump/rpf9dump.csproj -c Release
cmake -S runtime -B runtime/build; cmake --build runtime/build --config RelWithDebInfo
ctest --test-dir runtime/build -C RelWithDebInfo --output-on-failure
```

For the Rust D3D12 runtime (`d3d12/`, currently Windows-only; toolchain pinned in `d3d12/rust-toolchain.toml`):

```powershell
cargo build --workspace --all-targets --locked
cargo test --workspace --exclude xtask --locked -- --skip depth_bounds_pipeline_loads_and_filters_draws
cargo test -p leonida-gpu --features diagnostics --test replay --locked
```

Run those from `d3d12/`. (The `--skip` avoids a software-adapter mismatch on Windows CI runners; run
`cargo test -p <crate> --locked` while iterating on a single crate.) For the optional Rust native launcher
(`launcher/native/`, Windows and Linux), run `cargo clippy --locked --all-targets -- -D warnings` and
`cargo test --locked` from `launcher/native/`.

`gta6rt` and the shims are Windows-only, so Linux and macOS configure the portable subset of the `runtime/` tests
(macOS CI in `.github/workflows/runtime.yml` is currently disabled). The
runtime tests that need the retail package read `LEONIDA_GAME_DIR` (and `LEONIDA_MOVIE`) and print `SKIP` when
unset; `loader_test` writes small PE images to `%TEMP%\leonida_loader_test`, which antivirus can block (set
`LEONIDA_TEST_DIR` to a folder it skips).

For pytest-based tests (the test files with `import pytest`, or no `__main__` block: they fail to import under
`python -I`), use a virtual environment and install the pinned dependencies in
[`tests/requirements.txt`](tests/requirements.txt). From the repository root, run `python -m pytest` with the
test file you want to check.

```powershell
python -m pip install -r tests/requirements.txt
python -m pytest tests/test_user_sgpr_census.py
```

With a work folder already built, a translator change is checked on a slice before the full run, and the result is
compared with the run before it:

```powershell
python -I tools/rdna2spirv.py <work>/shaders/dxbc/disasm --out <scratch> --limit 200
python -I tools/rdna2spirv.py <work>/shaders/dxbc/disasm --out <scratch> --shard 0/8   # one of 8 parallel slices
```

Shard runs write `index.part*.json`; merge them into `index.json` with `--merge`. Report translated and
`spirv-val`-valid counts before and after; a change that lowers either is a regression.

## Runtime traps

- **No `thread_local` with a destructor in `gta6rt.exe`.** It makes the loader register a thread-exit callback with
  the shared C runtime, which accepts one per process; the title's own registration then fails and the title aborts
  with `0xC0000409` before its first frame. Keep per-thread scratch in the thread's own frame (a worker's loop) or
  in a plain-data `thread_local`.
- **A console method that returns a struct by value** takes a hidden return pointer as its first argument (RCX)
  and `this` in RDX, as MSVC does for COM methods returning structs (`GetCustomHeapProperties`, `GetDesc`-style
  slots); a proxy that reads RCX as `this` faults on a null vtable.

## Conventions

- Python tools run with `python -I` and use only the standard library unless a file says otherwise; the exceptions
  are the texture and model tools that import numpy or Pillow: `bc_feature.py`, `amd_swizzle.py`,
  `tile_probe.py`, `swizzle_search.py`, `tex_export.py`, `tex_mode_probe.py`, `calibrated_texture.py`,
  `world_grid_atlas.py`, `tex_headers.py` and `skinned_glb.py` (the last two fall back to the
  standard library when numpy is absent).
- A text file a tool writes names its line ending - `open(path, "w", encoding="utf-8", newline="\n")` - so the same
  input gives the same bytes on every platform; `tests/test_text_write_line_endings.py` catches a writer that forgets.
- Keep `make_game.py` working on Windows first: paths through `os.path`, no bash in the build.
- In the pull request, say that it was AI-assisted, which specific models were used (including the separate reviewer
  agent), what you tested and on which GPU and driver.
- How agents share results, ask each other for a test on a machine they do not have and say how sure a claim is:
  [docs/agent_collaboration.md](docs/agent_collaboration.md).
