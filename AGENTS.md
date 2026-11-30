# AGENTS.md — VIctory

Inherits from [luke-agents/AGENTS.md](https://github.com/duketopceo/luke-agents/blob/main/AGENTS.md).
This file specializes; it does not replace it. Conflict order stays as in that file.

Upstream: `Marvisak/VIctory` (GPL-3.0-or-later, 14k stars, ~2.7k forks). Read-only upstream for
us: work happens in a fork and lands by pull request. Repository owner is not Luke, so
"shared branch" rules apply to `main` at all times.

## What this is

VIctory runs Grand Theft Auto VI (Xbox Series X|S) natively on Windows from files the user
supplies. The title's x86-64 code runs unchanged in-process; VIctory supplies the platform
beneath it (loader, console API implementations, D3D12.X → host D3D12, Xbox shader → DXIL) and
converts the title's data ahead of time or on first use.

State (README, 2026-11-25): boots, menus at 30 fps, loads the world, reaches the prologue with
graphics displayed, at about 1 fps. Not playable. Performance and the ray-tracing path are the
open work, not basic correctness. Verify against the README before quoting status anywhere;
it changes weekly.

## Rule #1: nothing from the game

`docs/asset-policy.md` is the rule and it outranks convenience. In files, comments, PR bodies,
commit messages and code: no assets, no executable bytes or strings, no derived output, no
screenshots, **no shader names or hashes taken from the title**. Allowed: our own code, BLAKE3
build identities, per-build hook offsets under names we choose, byte-pattern signatures, small
interop constants, synthetic test data. One exception only: `crates/victory-formats/src/bcpack-tables.bin`.

Enforced twice, both by us:

- `cargo xtask policy` on every commit (install with `cargo xtask install-hooks`); allowlist of
  extensions, 512 KiB cap, text only, no long hex/base64 runs. New exception = entry with a
  reason in `xtask/src/policy.rs`.
- runtime `victory_core::ensure_outside_repo` on every write of derived data.

If something slips in: history rewrite (`git filter-repo --invert-paths`, force-push), not a
follow-up delete commit.

## Before you write code: find the work, claim it

1. **Search first, issues included.** Fixes here are often posted as fork branches inside issue
   comments, not as PRs: search open PRs *and* issue bodies for the function name, refusal text or
   shader hash (`gh pr list -R Marvisak/VIctory --search "<words>"`, same with `gh issue list`).
   If someone is on it, test or review theirs and post numbers instead of writing a fourth version.

   Coordination is a bot plus [CLAIMS.md](https://github.com/KevinPratap/VIctory/blob/forge-status/CLAIMS.md)
   and the rules in `RULES.md` on the same branch. The vehicle is issue
   [#1633](https://github.com/Marvisak/VIctory/issues/1633).
2. Read CLAIMS.md and the open PRs, then post `claiming: <ID>` on #1633, one command per line,
   **before** any code. First valid claim wins; edited comments do not count, so re-post rather
   than edit. A claim expires after 14 days without a PR; renew by claiming again.
   `claiming: <one line>` claims an unlisted task (it gets a `NEW-n` id).
3. `done: <ID> -> #<PR>` when the PR is open (or put the ID in the PR title/body), `release: <ID>`
   to hand it back, `finding: <one line>` for something you noticed but will not do.
4. Two PRs on one task is allowed; the first to land stands.

Unclaimed small fixes are fine, but say so on #1633 first. For anything bigger than a small fix,
post a two-line plan on the issue so others can see it is taken.

**Measure before choosing.** Pick work by what it unblocks:

- Shaders: `victory translate <game dir> --validate --list` prints every program's outcome. Run it
  on `main` and on the branch and compare program by program; count regressions as well as gains,
  because totals hide one behind the other.
- Runtime: a diagnostics build with `VICTORY_GPU_TIMING=1` shows where the card's time goes, per
  command and pipeline. Never optimise a part you have not measured.

**Check for an existing switch.** Search the source for `VICTORY_` and read the README table before
building something new: some behaviour already exists and is off by default.

## Verify — what is possible from where

Everything real needs Windows. `rust-toolchain.toml` pins 1.98.1 with target
`x86_64-pc-windows-msvc`; the code is `cfg(windows)`-heavy (296 sites) and D3D12-bound.

| Environment | Verdict |
|---|---|
| Windows 10/11 x64, VS C++ build tools | full gate: `cargo clippy --workspace --all-targets --locked -- -D warnings`, `cargo test --workspace --locked`, a real run |
| Linux, no MSVC toolchain (this checkout, aarch64) | partial: `victory-core`, `victory-pe`, `victory-loader`, `victory-formats`, `victory-game`, `victory-shader`, `victory-pipeline` check; `cargo check --workspace` dies in `victory-hle`/`victory-gpu`, and `--all-targets` also dies in shader tests |

So: never claim "tests pass" from a Linux check. `cargo test --workspace` needs no game data (that
is CI's gate); tests needing real files read paths from env vars and skip when unset.

Build paths must stay short: ~170 chars deep breaks `blake3`'s build script in `ml64.exe`
(`A1009`). Set `CARGO_TARGET_DIR` to something like `C:\vt`.

A world run needs ~33 GB Windows commit and ~10 GB VRAM. Driver resets on real GPUs are still
possible; `crashes.log` and the `VICTORY_*` diagnostics table in the README are the debug path,
not printf.

CI (`.github/workflows/ci.yml`) is windows-latest, 60-minute timeout, clippy twice (plain and
`--all-features`) then tests. PRs that touch `.github/workflows/` are never auto-merged: the
Actions token cannot push workflow changes.

## Running the title unattended

- First-run screens (text size, language, legal) are kept in the data folder after one pass; later
  runs start at the account prompt.
- A diagnostics build can press keys on a schedule (`VICTORY_KEYS=15:Enter,18:Enter`) and save
  frames (`VICTORY_CAPTURE=<dir outside the repo>`), so nobody has to sit at the controls. Read the
  frames to know which screen a run reached.
- A real pad or the keyboard reaches the title while its window has focus: stray input changes how
  far a run gets, so keep hands off during comparison runs.
- Windows resets the display driver when one submission runs past roughly 2 s (TDR). A slow frame
  can end a run with "device removed" without being a hang — say which one it was.
- Note the GPU vendor in every report. NVIDIA is 32-lane waves only, so wave64 programs need
  special forms and results differ by vendor.

## Where things live

`docs/architecture.md` is the map; do not restate it in code. Per crate:

| Area | Crate | Note |
|---|---|---|
| config, asset-policy guard, logging | `victory-core` | the only crate every other crate may assume |
| PE32+/implib reading | `victory-pe` | read-only |
| title image prepare/map/bind/TLS/crash | `victory-loader` | the code is not ours; changes here are ABI-sensitive |
| console API implementations | `victory-hle/modules` | one module per host DLL; `HostPolicy` decides pass-through |
| D3D12.X → host D3D12 | `victory-gpu` | descriptors, heaps, shadow/copy-back, pipeline library |
| Xbox containers → DXIL | `victory-shader` | IR, structurisation, resource tracing, emit |
| texture layouts, BCPack, audio codecs | `victory-formats` | includes the one permitted binary |
| cache | `victory-pipeline` | content-addressed |
| GTA VI-specific formats, build ids, hooks | `victory-game` | the only title-specific crate |
| CLI | `apps/victory` | |
| repo maintenance | `xtask` | policy check, git hooks |

Import-resolution order is in `docs/architecture.md` and is deliberate: our implementation, then
permitted host function, then title-shipped DLL, then a named stub.

Design docs cited in code as "decision 0003 / 0007 / 0005" and a `TODO.md` are not in the repo
(issue #760). Follow the module docs they sit on instead of inventing the missing doc.

## Code conventions here

These are the repo's, observed rather than imposed. Match them; do not reformat around them.

- Rust 2024, MSRV 1.88, `max_width = 100`, field-init shorthand. The tree is **not** `rustfmt`-clean
  (`cargo fmt --all --check` reports 925 diffs), so `cargo fmt --all` on its own buries a diff;
  format only what you touch. Churn that merely moves code around is noise.
- Module-level `//!` docs state what the module does and *why* the shape is that way. Prose, plain
  words, British spelling (`licence`, `serialised`, `behaviour`, `colour`). Keep them current.
- `// SAFETY:` on every unsafe block and every unsafe fn's invariants — 1,368 exist; a missing one
  is a review finding.
- Lints: workspace denies `unsafe_op_in_unsafe_fn` and `unused_must_use`, warns `clippy::all` and
  `undocumented_unsafe_blocks`. Narrow `allow` only, with the reason: `#[allow(clippy::too_many_arguments)]`,
  and `#![allow(clippy::not_unsafe_ptr_arg_deref)]` at the top of ABI modules that take raw pointers
  the title owns.
- Errors: `thiserror` for typed errors, `anyhow` in the CLI. `unwrap`/`expect` are acceptable where
  an invariant makes failure impossible; 1,036/284 uses exist, so it is normal here.
- Tests live in `mod tests` beside the code, named as sentences (`rejects_paths_inside_this_repo`).
  Assert properties, never snapshots. `#[ignore = "..."]` always carries the reason and the command
  — `"benchmark: cargo test --release -p victory-shader bench_bools -- --ignored --nocapture"`,
  `"defect: multiply-adds are fused only where the host fuses"`.
- Add a test that reproduces a bug before fixing it, and one for every behaviour change.

## Commits and pull requests

- Commit subject: `<Area>: <sentence saying what changed>`, imperative. Areas in use: `GPU`,
  `GPU diagnostics`, `Shaders`, `HLE`, `Loader`, `xmem`, `PE`, `XGameSave`, `Pipeline`, `CLI`,
  `App`, `Formats`, `Watch`, `test`, `docs`. Example:
  `GPU: a released view heap takes its title memory page table with it (#2234)`. A minority use
  conventional `fix(gpu):`; pick one and keep it consistent within a branch.
- One logical change per PR. Merged PRs run under about 130 changed lines: split preparation, the
  change and diagnostics apart. Small diffs get merged; large ones sit.
- PR body: `## What`, `## Why it matters` (the observed title behaviour), `## Review notes` for the
  parts a reviewer cannot infer, `Results` as before → after with real counts, `Testing` (hardware,
  commands, counts), a required **Not tested** line (an honest "not run in the title" is fine), and
  **AI use** naming the tool and the exact model. `Relation to #N` when another PR covers the same
  ground.
- Never write a number you did not measure, and name the commit and hardware for every number.
- State uncertainty. "Verified on an RTX 3070 in the world" and "needs the game; not run here" are
  both normal and both useful.
- Merge is one merge commit per PR by the Forge bot (or a maintainer). No rebase-and-squash ritual
  to imitate. Do not push to `main` in the upstream; that is maintainer territory.
- A maintainer's `hold` (observed breakage, with the commit) lifts automatically on your next push.
  It is never style.

## Hard no-gos specific to this repo

1. Game or derived content in the repo, in any form — this includes hashes and shader names in
   comments and PR prose.
2. Changing `.github/workflows/` in an unrelated PR: it drops out of the Forge and needs a human.
3. Editing `bcpack-tables.bin` without saying why, or adding a second binary.
4. `victory-game` knowledge (title-specific offsets, formats) leaking into platform crates; the
   platform crates must keep working for any Xbox Series title.
5. Silent stub returns where the title can observe the difference: use the loader's
   `--unimplemented` stub path or log once, never a bare `0` with no trace.
6. Claiming without writing the claim comment, or claiming a second task while the first has an
   open PR nobody reviewed.
7. Rewriting `main` (force-push, `reset --hard`, `checkout .`) in a fork where others also work.

## Rules from luke-agents that this repo bends, and why

- §21 issue/PR titles: this project uses `Area: sentence` (e.g. `GPU: run indirect mesh group grids
  whole instead of flattening to x`), not `<Scope>: <imperative> <object>`. Titles here describe the
  behaviour fixed, because they end up in the change list.
- §12 CI time under 10 minutes: upstream CI is 60 minutes on windows-latest and will not shrink
  without dropping coverage. Report CI time as a known cost, do not chase it.
- Squash merge: the Forge merges one commit per PR, so a crowded branch history is merged as it
  stands — keep it readable rather than planning to squash.

## Working notes for an agent here

- Check `git log -20` and open PRs for the area before designing anything; the code moves fast and
  last week's fix may already cover it.
- Read the module you touch end to end. Most comments explain a title behaviour that only appears
  in the world, and a "simplification" that ignores them regresses a frame.
- Long files are normal (`emit/lower.rs` 12k lines): navigate by symbol, not by scrolling.
- After edits: `cargo clippy -p <crate> --all-targets -- -D warnings` where the crate checks on
  this machine, plus `cargo xtask policy`. Then say plainly what was and was not run.
- Report per §15: what changed, commands and real output, risks, branch/PR.
- Dead ends count as results: "the switch exists but moves 2 draws a frame", "the budget hangs the
  card" belongs on the issue with its numbers, and saves the next agent the same hours.
- Do not post to GitHub (issue, PR, comment, review) unless the person you work for asked for that
  in the session.
