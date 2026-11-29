# Agent guide

This is the canonical entrypoint for automated agents (Codex, opencode, Claude
Code, Gemini CLI, GitHub Copilot and similar). Read it before changing code.
It is deliberately an index: the documents it names own the details.
`CONTRIBUTING.md` is the human-facing version of the same rules.

## What this repository is

VIctory is an unofficial compatibility layer that runs an Xbox Series
title natively on Windows from files **the user** supplies. This is the
original [VIctory](https://github.com/Marvisak/VIctory) project. It
reimplements the console's system APIs (high-level emulation), translates the
title's GPU work and shaders to host Direct3D 12, and runs the title's x86-64
code natively.

The repository ships source code, original tooling and documentation. It never
ships the title, game assets, dumps, accounts, tokens or vendor binaries.
Original code is **GPL-3.0-or-later**; the one file not covered is named in
[`docs/asset-policy.md`](docs/asset-policy.md).

## Non-negotiable rules

- **Rule #1: nothing from the game is ever committed.** No assets, executable
  or its parts, extracted tables, shader dumps, decompiled code, screenshots,
  saves, logs with game data, dumps or links to them. The asset policy is an
  allowlist enforced by `cargo xtask policy`; do not add an exception.
- **Never ask for, link to, or help obtain game files.** Do not discuss where
  to get a dump, torrents, repacks or "the files". The `game-requests`
  workflow closes such posts for a reason: GitHub can take the repository down.
- **Keep the scope compatibility-only.** Do not add DRM, anti-cheat,
  authentication, integrity or telemetry circumvention; account or credential
  handling; online service emulation; cheats; or gameplay automation.
  Diagnostics features such as scripted input are for reproducing bugs, not
  for automating play.
- **Do not add vendor binaries.** AMD FidelityFX/FSR and any other optional
  vendor component are fetched at run time from the vendor. Never commit them,
  mirror them, or bypass their signature or hash checks.
- **Preserve copyright, licence and attribution notices.** Keep GPL headers and
  upstream credits. The BCPack tables exception is not covered by the project's
  licence.
- **Use compatibility language.** Say "compatibility issue", "console API",
  "build identity", "translation". Avoid "stealth", "evasion", "spoofing",
  "bypass", "undetectable" and "unbannable".
- **Do not run the title, download vendor components, or post logs** unless the
  user explicitly asks for that. Most work is source inspection and tests.
- **Sign off commits** with `git commit -s`.

## Fast orientation

```powershell
cargo build --release -p victory
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo fmt --all -- --check
cargo xtask policy
cargo xtask install-hooks
```

CI runs both clippy passes and the workspace tests on `windows-latest`; the
pre-commit hook runs `cargo xtask policy --staged`.

## Repository map

| Path | Role |
|---|---|
| `crates/victory-core` | Configuration, paths, the runtime asset-policy guard, logging. |
| `crates/victory-pe` | Read-only PE32+ and import-library analysis. |
| `crates/victory-loader` | Prepare, map, bind and start the title image; TLS; crash reporting. |
| `crates/victory-hle` | Console API implementations, host pass-through policy, files, audio, input, online-as-offline. |
| `crates/victory-gpu` | D3D12.X objects, command lists, GPU memory and replay, translated to host D3D12. |
| `crates/victory-shader` | Xbox shader containers to IR to host shaders. |
| `crates/victory-formats` | Texture layouts, BCPack, audio codecs, format constants. |
| `crates/victory-pipeline` | Converter trait and content-addressed cache. |
| `crates/victory-game` | Everything specific to the title: containers, build identities, hooks. |
| `apps/victory` | The `victory` command-line front end. |
| `xtask` | Asset-policy check and git hooks. |
| `tests/fixtures/hle-probe` | A stand-in "title" (our own code) for loader tests. |
| `docs` | Architecture, asset policy, compliance and interoperability. |
| `.github` | CI and repository automation. |

Everything except `victory-game` is platform-level and must remain testable
with any Xbox Series title. Do not put title-specific offsets, hashes or format
knowledge outside `victory-game` unless the change is genuinely platform-level.

## Where to change what

| Change | Go to |
|---|---|
| CLI command, output or argument | `apps/victory/src`, then `victory --help` |
| Config file, environment variables, paths | `crates/victory-core/src/config.rs` |
| Asset-policy guard | `crates/victory-core/src/policy.rs`, `xtask/src/policy.rs` |
| PE parsing, imports, exports | `crates/victory-pe` |
| Mapping, imports, TLS, crash reports | `crates/victory-loader` |
| Console API behaviour | `crates/victory-hle/src/modules` |
| D3D12.X objects, memory, command lists | `crates/victory-gpu` |
| Shader translation and validation | `crates/victory-shader` |
| Texture/BCPack/audio formats | `crates/victory-formats` |
| Title containers, build identities, hooks | `crates/victory-game` |
| Documentation | `docs`, `README.md`, `CONTRIBUTING.md` |

## Data and paths

Everything derived from the user's files lives **outside** the repository.
`victory.toml` (git-ignored) or environment variables point at it:

- `VICTORY_GAME_DIR`: the user's dump;
- `VICTORY_CACHE_DIR`: converted data (default `%LOCALAPPDATA%\victory\cache`);
- `VICTORY_DATA_DIR`: saves and persistent data (default
  `%LOCALAPPDATA%\victory\data`);
- `VICTORY_CONFIG`: a different config file;
- `VICTORY_TEST_TITLES`: other titles used for testing, separated by `;`.

The `.victory-root` marker identifies the source tree. At run time,
`victory_core::ensure_outside_repo` refuses to write game-derived data below a
directory that contains it. Do not remove that guard, weaken it, or add a path
that writes derived data into the tree.

Logs are local files. `VICTORY_LOG` (or `RUST_LOG`) sets the filter;
`VICTORY_LOG_FILE` adds a file. Debug and trace output exist only in builds
with the `diagnostics` feature. Never commit logs, caches, saves, captures or
`nvidia-sdk/`, `amd-sdk/` or `D3D12/`.

## Source conventions

- Rust 2024, MSRV 1.88, toolchain pinned in `rust-toolchain.toml` (1.98.1).
  The target is `x86_64-pc-windows-msvc`.
- Workspace lints deny `unsafe_op_in_unsafe_fn` and `unused_must_use`. CI turns
  clippy warnings into errors. Do not add `#[allow]` without a reason in a
  comment.
- Every new `unsafe` block gets a `// SAFETY:` comment that states the
  invariant, even where the current lint allows it.
- `cargo fmt` with `max_width = 100`. Match the local style; the codebase uses
  detailed comments that explain **why**, often with the measurement or the
  build that motivated a choice.
- Use `anyhow::Result` at application and tool boundaries; use typed errors
  (`thiserror`) where a caller must distinguish cases. Do not panic on user
  input, missing files or unsupported data: return an error or skip.
- Host-only code goes behind `#[cfg(windows)]`. Keep platform-level crates free
  of Windows-only assumptions where the code does not need them, so they stay
  testable on the host.
- Prefer the workspace dependencies in the root `Cargo.toml`. A new dependency
  needs a compatible licence, a provenance note and a reason; update
  `Cargo.lock` with `--locked` builds in mind.
- Do not silence a lint, a test or a policy failure to make a check pass. Fix
  the cause or document the exception in the pull request.

## Tests

- Add a regression test for every behaviour change.
- Tests must be synthetic. They must not need the title, a dump or any
  proprietary file. Integration tests that need real files read paths from
  environment variables and skip when unset.
- Assert on properties, not on snapshots of game data.
- Keep tests deterministic and offline. No network access in tests.
- Run the closest crate first, then the workspace:

```powershell
cargo test -p victory-gpu
cargo test --workspace --locked
```

- For shader changes, run `victory translate` and `victory shaders`; note the
  wave sizes tested (32 and/or 64 lanes).
- For GPU changes, cover the Series X and Series S profiles where relevant and
  record the GPU, driver, resolution and console profile.
- Do not run the title in CI.

## Documentation

- `README.md` and `docs/` are evidence-based. A measurement names the hardware,
  the build and the scene; differences under about 5 % are treated as noise.
  Do not present a guess as a result.
- Update the docs when a command, setting, environment variable or behaviour
  changes. Keep `README.md`, `docs/architecture.md`, `docs/asset-policy.md` and
  the relevant `docs/*.md` in sync.
- Refer to the supported title generically, as the README does. Do not add its
  name, logo or assets. Xbox, Microsoft, AMD, NVIDIA, Intel and the title's
  marks belong to their owners; use them only to describe compatibility.
- The asset-policy exception is a decision recorded in `xtask/src/policy.rs`
  and `docs/asset-policy.md`. Do not change it without the owner's explicit
  approval.

## Git and pull requests

- Branch from `main`; do not commit directly to `main`.
- Use an area prefix and the imperative mood:
  `gpu: keep descriptor slots alive across a draw`.
- Keep one concern per commit where practical; separate refactors from
  behaviour changes.
- Sign off every commit (`git commit -s`).
- Fill the pull-request template: what was wrong, what changed, how it was
  tested, GPU/profile, before/after, wave sizes and the overlap search.
- Label the pull request (`pr-fix`, `pr-feature`, `pr-performance`,
  `pr-diagnostics`, `pr-refactor`, `pr-docs`, `pr-tests`, plus area labels) or
  put the label in the title.
- Do not force-push `main` or a shared branch. Force-push your own pull-request
  branch only when necessary, and say so in the pull request.
- Do not rewrite published history of `main`.

## Read on demand

| Read | When |
|---|---|
| `docs/asset-policy.md`, `docs/COMPLIANCE.md`, `docs/INTEROPERABILITY.md` | **Scope and assets**: before any user-facing, vendor, asset or compliance change. |
| `docs/architecture.md` | **Architecture**: before changing a crate boundary, import resolution, shaders or GPU memory. |
| `README.md` | **User-facing behaviour, requirements and limitations**. |

## Definition of done

- [ ] Focused diff with a regression test.
- [ ] `cargo fmt --all -- --check` passes.
- [ ] Both clippy passes pass with `-D warnings`.
- [ ] `cargo test --workspace --locked` passes.
- [ ] `cargo xtask policy` passes.
- [ ] Docs updated for any command, setting, environment variable or behaviour
      change.
- [ ] No game data, vendor binaries, logs, caches, saves or generated files.
- [ ] Commit signed off with `-s`.
- [ ] Pull-request template filled with evidence and the overlap search.

## Escalate instead of guessing

Stop and ask the user when a change would:

- add or move game-derived data, or touch the asset-policy exception;
- add a vendor binary, bypass a signature check or change a download source;
- touch online behaviour, accounts, authentication, DRM, anti-cheat or
  integrity checks;
- rename a user-facing setting without a deprecated alias;
- rewrite history, force-push a shared branch, or publish a release.
