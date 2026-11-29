# Contributing

Thank you for improving VIctory. This project is an unofficial
interoperability effort: a compatibility layer that runs an Xbox Series title
natively on Windows from files **you** supply. Contributions must keep it in
that scope.

The project is licensed under **GPL-3.0-or-later**. By contributing you agree
to license your work under those terms. See [License of
contributions](#license-of-contributions).

## Before you start

- Read [`docs/asset-policy.md`](docs/asset-policy.md). It is rule #1 and it is
  enforced by `cargo xtask policy`.
- Read [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) and
  [`docs/INTEROPERABILITY.md`](docs/INTEROPERABILITY.md).
- Read [`docs/architecture.md`](docs/architecture.md) to see which crate owns
  the code you want to change.
- Search the open issues and pull requests before starting. If the same
  problem is already reported, add your logs there instead of opening a
  duplicate.

## Ground rules

1. **Nothing from the game is ever committed.** No executables, data sections,
   assets, textures, shaders, audio, video, text, archives, extracted tables,
   shader dumps, decompiled or disassembled code, screenshots, saves, dumps or
   links to them. The repository is an allowlist: only small text files we
   wrote pass `cargo xtask policy`. The single exception is
   `crates/victory-formats/src/bcpack-tables.bin`, described in
   [`docs/asset-policy.md`](docs/asset-policy.md); do not add another.
2. **Do not ask for, link to, or offer game files.** That includes dumps,
   torrents, "where to get it" links and repacks. GitHub can take the
   repository down over it, and the `game-requests` workflow closes such posts.
3. **Compatibility only.** Do not add DRM, anti-cheat, authentication,
   integrity or telemetry circumvention; account or credential handling; online
   service emulation; cheats; or gameplay automation. Diagnostics features such
   as scripted input exist to reproduce bugs, not to play the game for you.
4. **No vendor binaries in the repository.** AMD FidelityFX/FSR and any other
   optional vendor component are fetched at run time by the user from the
   vendor. They are not GPL, they are not distributed here, and their licences
   apply.
5. **Preserve notices.** Keep GPL headers and upstream attribution. Do not
   relicense upstream code. The BCPack tables exception is **not** covered by
   the project's licence.
6. **Evidence, not guesses.** This project records measurements with hardware,
   build and scene. A performance or rendering claim without a before/after
   measurement is a guess.
7. **Keep all project channels clean.** The rules against sharing dumps,
   copyrighted assets, decryption keys, or instructions on how to obtain or
   extract files apply equally to official and informal project channels (issue
   trackers, discussions, chat servers, and private developer groups). Testing
   and debugging must rely on user-owned copies or synthetic fixtures; never
   share title binaries or assets between contributors.

## License of contributions

- The project is **GPL-3.0-or-later**; see [`LICENSE`](LICENSE).
- New third-party code, data or assets must have a licence compatible with
  GPL-3.0-or-later and a provenance note in the pull request. Ask before adding
  a dependency or a vendored file.
- Patches and files that carry an upstream licence keep that licence and its
  notices.
- By submitting a contribution, you confirm that you have the right to submit
  it and agree to license it under the applicable terms above.

## Developer Certificate of Origin

Sign off every commit:

```sh
git commit -s -m "area: short description"
```

The sign-off certifies the Developer Certificate of Origin 1.1
(<https://developercertificate.org/>): you created the contribution or have the
right to submit it under the project's licence, and you understand that the
contribution and its sign-off are public and may be redistributed.

## Setting up

You need Windows 10 or 11 (x64), a CPU with AVX2, a Direct3D 12 GPU with shader
model 6.6 (and mesh shaders for the world), Rust (the toolchain is pinned in
`rust-toolchain.toml`), and the Visual Studio Build Tools with **Desktop
development with C++**. The tested machine is an AMD RX 6700 XT 12 GB; the
world is not playable yet (about 1 fps).

```powershell
git clone https://github.com/Marvisak/VIctory
cd VIctory
copy victory.example.toml victory.toml   # then set game_dir to YOUR dump, outside this repo
cargo xtask install-hooks                 # once: every commit runs the asset-policy check
```

## Building

```powershell
cargo build --release -p victory
# diagnostics build: debug/trace logs, frame capture, replay, stack dumps
cargo build --profile diag -p victory --features diagnostics
```

The program is `target\release\victory.exe`. `victory config` prints the
resolved paths and checks them. `victory run` starts the title; `victory
--help` lists the other commands.

## Checks before a pull request

Run these from the repository root:

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo xtask policy
```

CI runs the two clippy passes and `cargo test --workspace --locked` on
`windows-latest`; `cargo xtask policy` is also run by the pre-commit hook. The
format check is not in CI yet, but keep the tree formatted.

Do not weaken, skip or delete a test to make a check pass. Fix the cause, or
explain in the pull request why the test is wrong.

## Tests

- Add or update a test for every behaviour change.
- Tests must not need the title, a dump or any proprietary file. Use synthetic
  data generated by our own code. Integration tests that do need real files
  take their paths from environment variables and **skip** when unset.
- Assert on properties, never on snapshots of game data.
- Run the closest crate first, then the workspace:

```powershell
cargo test -p victory-shader
cargo test --workspace --locked
```

- For shader changes, run `victory translate` and `victory shaders` and note the
  wave sizes tested (32 and/or 64 lanes).
- For GPU changes, test the Series X and Series S profiles where relevant and
  record the GPU, driver, resolution and console profile.
- Do not run the title in CI, and do not add network access to tests.

## Pull requests

Use a clear title with an area prefix and describe:

- what was wrong and what the change does;
- the GPU, console profile (Series X or S) and resolution;
- before and after, with numbers where the change is about performance;
- the wave sizes tested for shader changes;
- whether `cargo test` passed for the crates it touches;
- a search for open pull requests that touch the same files or issue.

Keep the diff focused. Separate a refactor from a behaviour change. Mention
every change that touches assets, vendor components, online behaviour, account
risk or the compliance wording, and describe it as compatibility work, not as
stealth or evasion.

If a pull request changes a user-facing setting, keep the old name as a
deprecated alias for at least one release.

## Commit messages

Use an area prefix and the imperative mood:

```text
gpu: keep descriptor slots alive across a draw
shader: lower buffer_load_format_d16 on integer views
docs: explain the shader cache layout
```

The body should say what was wrong, what changed and how it was tested. Keep
one concern per commit where practical. Sign off every commit.

## Review

Maintainers read pull requests line by line. Where a change touches the game,
they build it and run it on the hardware named in the pull request before
merging. Expect requests for measurements, a smaller diff or a wording change.
A wording change is about keeping the project's scope accurate, not about
hiding technical details.

There is no guarantee that a pull request will be merged. Out-of-scope
contributions (game assets, game-file requests, DRM/anti-cheat circumvention,
online service emulation) are closed.

## Reporting bugs

Attach the logs from the run that went wrong:

1. the console or file log you captured with `VICTORY_LOG`;
2. the crash log at `%LOCALAPPDATA%\victory\data\crashes.log`.

Say which GPU, Windows version (10 or 11), build or commit you used. Redact
personal paths and anything you do not want public. Do not paste game content,
and never post download links.

## Security

Do not open a public issue for a vulnerability that could harm users. Use
GitHub's private vulnerability reporting for this repository, or contact the
maintainer through the repository profile, and include the affected version,
the impact and a way to reproduce it. Do not include exploit details in a
public issue.

## Scope and legal notes

This document is not legal advice. See
[`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) and
[`docs/INTEROPERABILITY.md`](docs/INTEROPERABILITY.md) for the project's scope,
asset policy, licensing and interoperability position.
