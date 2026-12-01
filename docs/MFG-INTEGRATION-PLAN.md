# MFG Unlocker integration plan

Status: **plan only, nothing implemented.** Written 2026-12-01 after the Phase 1 audit; for review before any code
changes.

## 1. Goal and scope

Foxhound stays the only runtime. On GeForce RTX 20 and RTX 30 cards, it can optionally load **MFG Unlocker**, a
third-party DLL that lets NVIDIA's DLSS Frame Generation run on those cards. The mod is downloaded only after the
user explicitly agrees, checked against a pinned SHA-256, and loaded only when DLSS Frame Generation is on.

Decisions taken (2026-12-01):

- The unlocking mechanism is **not** reimplemented, and no VIctory-NVIDIA engine code is imported. Foxhound writes
  its own small glue code. The one exception is the download script, adapted from VIctory-NVIDIA under GPL-3.0
  (§9).
- Download only after explicit confirmation. Pinned release, SHA-256 checked at download **and before every load**.
  Stored in `%LOCALAPPDATA%\victory\mfg-unlocker\`.
- Nothing is downloaded or turned on silently. With the mod off, Foxhound behaves exactly as it does today.

Out of scope: RTX 40 "force 3x" (a VIctory-NVIDIA feature), Vulkan, OptiScaler, the mod's XeSS route, and any
change to texture rendering, shader translation, DLSS Super Resolution, FSR 3 or Lossless Scaling.

## 2. What the mod is (audit summary)

| | |
|---|---|
| Project | github.com/dashdogy/MFG-Unlocker, MIT, © 2026 Michael Robles |
| Pinned release | v1.7.2, `MFGUnlocker-v1.7.2.zip` |
| Zip SHA-256 | `E002D624E3E7BA5CEDAB7211043C096FE8F555C30FF43500235A0686C7893F22` |
| DLL SHA-256 | `A9B1C01727FA72763BEF8F604E44EC165CE1C98272DE00719572B766A11CF28F` |
| Size | about 15.8 MB DLL (about 5 MB zipped) |

Everything below comes from the mod's own logs and status file (`RTXMFG-*.log`, `RTXMFG-Universal.status.json`)
from VIctory-NVIDIA runs on the development PC (RTX 3060 Ti, driver 621.40), plus the strings in the DLL. The mod
was not run for this audit.

- **Hooks the GPU description.** The game executable's DXGI `GetDesc`, `GetDesc1`, `GetDesc2` and `GetDesc3` are
  hooked, so an RTX 20/30 adapter is reported as **"NVIDIA GeForce RTX 4090", device ID 0x2684**. Other callers in
  the system see the real GPU, but `victory.exe` *is* the game executable, so Foxhound's own DXGI queries are faked
  once the mod is loaded.
- **Patches Streamline in memory.** It patches the entry points of `slInit`, `slSetD3DDevice`,
  `slUpgradeInterface` and `slShutdown` in `sl.interposer.dll`, and patches `sl.dlss_g.dll`. The files on disk are
  untouched, so the Authenticode check Foxhound runs on `sl.interposer.dll` still passes.
- **Patches NGX** (`_nvngx.dll`, NVIDIA's driver-level DLSS runtime), and **runs NVIDIA's own DLSS-FG model**
  (310.9.16 on the test PC). It takes the model from the driver's download cache
  (`C:\ProgramData\NVIDIA\NGX\models\dlssg\...`), not from the Streamline folder.
- **Emulates flip metering** (the frame-pacing hardware RTX 50 cards have) in software for Ampere, and reports a
  driver maximum of 5 generated frames, i.e. up to 6x.
- **Has its own multiplier setting and menu.** It writes `RTXMFG-*.ini`, `RTXMFG-*.json` and `RTXMFG-*.log` beside
  the executable, and Backspace opens its menu. With `"followGame": false` it applies its **own** multiplier: VIctory
  asked for 4x and the mod ran 6x.
- Also contains an Intel XeSS Frame Generation route, built from embedded Intel data, plus OptiScaler, Vulkan and
  other features. Foxhound does not use these.

Evidence from the RTX 3060 Ti, all from VIctory-NVIDIA runs, not Foxhound:

- DLSS-FG reported "supported" and switching it on returned ok.
- One session ran 6x with 8,117 frame-generation evaluations and 0 failures. It ended in **device removed
  (0x887A0004)** after about 2 minutes.
- Other sessions presented only 1 or 2 frames with 4x asked.
- Two sessions ended in a crash of the game.
- Repeated "Exceeded VRAM budget" warnings and out-of-memory pipeline failures (0x8007000e) on 8 GB.

The cause of the crashes is not established.

## 3. Architecture

```
Foxhound.exe (launcher, C#)                       victory.exe run <title> --execute
 ├─ reads the real GPU (WMI PNPDeviceID)            │
 ├─ consent dialog → victory mfg install            ├─ 1. adapter::snapshot()    real GPU, before any mod
 ├─ settings: mfg_unlocker=on/off                   ├─ 2. mfg::load_if_enabled() gate → verify → LoadLibrary
 └─ env: VICTORY_MFG_UNLOCKER=1 (only with DLSS FG) ├─ 3. load_mods()            %LOCALAPPDATA%\victory\mods
                                                    ├─ 4. streamline::init()     slInit (patched by the mod)
                                                    └─ 5. run::run …             device, swap chain, frame generation
```

Foxhound keeps ownership of everything: whether the mod loads, which adapter is real, how many frames are asked
for, what is logged and what the user is told. The mod only answers inside NGX and Streamline.

## 4. Files to modify

Each stage below is one small, reviewable change. Stages 1 to 3 change no behaviour while the mod is disabled.

| # | File | Change |
|---|---|---|
| 1 | `crates/victory-gpu/src/adapter_id.rs` **(new)** | `RealAdapter { luid, vendor_id, device_id, name, dedicated_mb }` from DXGI `GetDesc1`, taken once by `snapshot()` before any mod is loaded and kept in a `OnceLock`. `arch(vendor, device) -> Arch { Turing, Ampere, Ada, Blackwell, Other }` from a PCI device-ID table (§7). `is_rtx(name)` uses the name from the snapshot, which is still real. Unit tests with known IDs: `0x2486` (RTX 3060 Ti, read on the development PC) and `0x2684` (RTX 4090, as the mod reports it). |
| 1 | `crates/victory-gpu/src/lib.rs` | `pub mod adapter_id;` |
| 2 | `apps/victory/src/mfg.rs` **(new)** | `PINNED` (version, zip and DLL SHA-256, URL). `status()`, `install()` (runs the embedded script), `remove()`, `verify(path) -> Result<Verified, MfgError>`, `gate(env, adapter) -> Result<(), Refusal>`, `load_if_enabled()`, and a `last-run.json` writer. A typed `MfgError`/`Refusal` for every way it can fail (§6). |
| 2 | `scripts/get-mfg-unlocker.ps1` **(new)** | Adapted from VIctory-NVIDIA's (GPL-3.0, credited in its header). Downloads the pinned zip and checks the zip hash, extracts only `MFGUnlocker.dll` plus its licence and notice files, checks the DLL hash, renames the file into place in one step, and deletes the partial file on any failure. Run only by `victory mfg install`. |
| 2 | `apps/victory/src/main.rs` | New subcommand `victory mfg <status\|install\|remove>`. `install` asks `[y/N]` when run from a terminal; the launcher asks first and passes `--yes`. |
| 3 | `apps/victory/src/main.rs` | In `Command::Run` (only with `--execute`) and in `Command::UpscalerCheck` (new `--mfg` flag): `adapter_id::snapshot()` first, then `mfg::load_if_enabled()`, then `load_mods()`. `load_mods()` skips any DLL whose SHA-256 is the mod's, with a warning, so the mod is never loaded twice or without its conditions. |
| 4 | `crates/victory-gpu/src/streamline.rs` | `set_mfg_loaded()` and `mfg_loaded()`. In `load_and_init`: name the real adapter from the snapshot, plus the name DXGI now reports. When the mod is loaded, log "DLSS Frame Generation answered by MFG Unlocker (third-party), real GPU RTX 3060 Ti [10DE:2486]" instead of "supported on this GPU". In `frames_to_generate`: accept 2 to 6 **only when the mod is loaded**, otherwise keep exactly today's 2 to 4. After a switch, compare the frames asked, the driver's `num_frames_to_generate_max` and `num_frames_actually_presented`, and warn when they differ (multiplier capped, or overridden by the mod's own setting). |
| 4 | `crates/victory-gpu/src/streamline.rs` (`check`) | With `--mfg`: print real vs reported GPU, mod loaded or refused (with the reason), driver maximum, and frames presented for each multiplier tried. |
| 5 | `launcher/Launcher.cs` | `Card` gets `VendorId`/`DeviceId` from WMI `PNPDeviceID`; the launcher is a separate process, so the mod cannot fake these. A new row, **"MFG Unlocker (third-party mod, experimental)"**, shown only for RTX 20/30. Turning it on opens a consent dialog (§5) and buttons for Install / Remove / Status. For RTX 20/30 with the mod on, the Frame Generation choices are **2x (recommended)** and 3x, 4x, 5x, 6x (experimental). `VICTORY_MFG_UNLOCKER=1` is set only when DLSS is usable and DLSS Frame Generation is chosen. `VICTORY_MFG_UNLOCKER` is added to `NotOfShaders`. After a run, `last-run.json` is shown in the status line. |
| 6 | `docs/dlss.md`, `README.md`, `THIRD_PARTY_NOTICES.md` | A section on the mod: what it does, the risks, how to remove it. Notices name MFG Unlocker (MIT, **not distributed**) and credit the adapted VIctory-NVIDIA script. Fix the README sentence "neither program goes online": it must name `victory mfg install` (and the existing `get-d3d12`) as explicit, user-started downloads. |

Not touched: `crates/victory-shader`, texture and BCPack code, `native_1440p.rs`, the DLSS Super Resolution path in
`streamline.rs` (`record`, evaluate), `streamline/fsr.rs`, the present and swap chain code, and the existing 2x path
on RTX 40/50.

## 5. Installation lifecycle

States, as reported by `victory mfg status` and the launcher:

| State | Meaning |
|---|---|
| `not-installed` | No `MFGUnlocker.dll` in the folder |
| `installed-verified` | DLL present, SHA-256 = pinned v1.7.2 |
| `installed-unverified` | DLL present, wrong hash (another version, or damaged): **never loaded**. Offer to replace it or remove it. |
| `enabled` / `disabled` | The user's choice in the launcher, stored as `mfg_unlocker` in `%LOCALAPPDATA%\foxhound\launcher.ini` |

**Install** (only after the user confirms):

1. The launcher shows the consent dialog. Default button: **Cancel**. It says:
   - this is a third-party mod, not made or supported by NVIDIA or Foxhound;
   - it changes how the game process sees the GPU and patches NVIDIA's runtime in memory;
   - it is experimental and may crash or freeze the game or cause a device-removed error;
   - it downloads about 5 MB from github.com/dashdogy/MFG-Unlocker, release v1.7.2;
   - how to remove it.
2. On **Install**: `victory mfg install --yes` runs the script. Its output goes to the launcher's log and status
   line.
3. Afterwards, `status` must read `installed-verified`. Otherwise the launcher reports the failure and leaves the mod
   disabled.
4. **Installing does not enable the mod.** Enabling is a separate checkbox. A DLL already present with the right hash
   (for example from VIctory-NVIDIA) is shown as `installed-verified`, but is still not enabled until the user turns
   it on.

**Remove**: `victory mfg remove` deletes `MFGUnlocker.dll`, the licence and notice files the script kept, and
`last-run.json`, then sets `mfg_unlocker=off`. It **lists** any `RTXMFG-*` files beside `victory.exe` and deletes
them only if the user confirms (they are the mod's own settings and logs). Because the mod is loaded with its own
name from its own folder, nothing system-wide is left behind. The `declined` file is VIctory-NVIDIA's and is left
alone.

**Update**: a new pinned version is a code change: new hashes in `mfg.rs` and the script, re-tested before release.
Foxhound never downloads "latest".

## 6. DLL loading sequence and gating

`mfg::load_if_enabled()` runs in `victory.exe` before Streamline is loaded. It loads the mod only if **every**
condition holds. Each refusal is logged with its reason, printed on the console and written to `last-run.json`.

1. `VICTORY_MFG_UNLOCKER=1`
2. `VICTORY_DLSS=1` and `VICTORY_FRAMEGEN=1` (DLSS Frame Generation chosen). Never with FG off, FSR 3 or Lossless
   Scaling.
3. The submission line is on (`VICTORY_THIN=1` or `VICTORY_ASYNC_SUBMIT=1`). Without it Foxhound does not start
   frame generation at all, so the mod would be loaded for nothing.
4. `VICTORY_STREAMLINE_DIR` holds `sl.interposer.dll` and its signature checks out (the same check `streamline.rs`
   runs).
5. Real adapter (from the snapshot): vendor `0x10DE`, architecture Turing or Ampere, RTX name. RTX 40/50 and
   unknown IDs: refuse (fail closed). RTX 50 already has native MFG; RTX 40 is out of scope.
6. `VICTORY_ADAPTER` is not set. It picks the adapter **by name**, which the mod fakes. Until adapter selection can be
   pinned by LUID, refuse with an explanation.
7. Hardware GPU scheduling (HAGS) is on: registry `HwSchMode = 2`.
8. The DLL is not a link or other reparse point. (A `Zone.Identifier` check was dropped in stage 2: the pinned
   SHA-256 already proves the file, and the mark would refuse a correct file unpacked from a browser download.) It is opened with read-only sharing (no write or delete
   by others), its SHA-256 is checked, `LoadLibraryW` loads it **while that handle is still open**, and only then is
   the handle closed. This prevents the file being swapped between the check and the load.

After a successful load: `streamline::set_mfg_loaded()`. The DXGI name is read again and compared with the snapshot;
if they differ, it is logged as "GPU name faked by MFG Unlocker: game sees X, real GPU Y [10DE:2486]". All
Foxhound logs, diagnostics and launcher text use the snapshot. **No Foxhound output ever presents the card as an
RTX 4090.**

Failures and what happens next. Nothing silently switches to another mode.

| Failure | Result |
|---|---|
| Any refusal or verification failure | Mod not loaded. The start continues exactly as with the mod off: on RTX 20/30 Streamline reports DLSS-FG unsupported, FG stays off, and the log and console say why. **No automatic switch to FSR 3.** |
| `LoadLibraryW` fails | Windows error code logged. Same as above. |
| Mod loaded, but Streamline or DLSS-FG then fails | FG off, reason logged. The mod stays in the process: a DLL with live hooks cannot be safely unloaded. The message says "restart with MFG Unlocker off". |
| Multiplier capped, or overridden by the mod | Warning with the frames asked, the driver maximum and the frames presented, plus a line in `last-run.json` shown by the launcher. |
| Device removed, or a crash with the mod loaded | Foxhound's existing device-removed log, plus `mfg_loaded=true` and the mod version in it and in `last-run.json`. The launcher suggests turning the mod off. |

**The mod's own multiplier setting** (`RTXMFG-Universal.json`, `"followGame": false, "multiplier": 6`) can override
what Foxhound asks for. Foxhound does not edit that file silently. Diagnostics detect the mismatch (frames
presented ≠ asked + 1) and name the file. Whether setting `followGame: true` makes the mod follow Foxhound's
`numFramesToGenerate` is **to be verified on hardware** before 3x to 6x are offered as working.

## 7. GPU capability checks

The authoritative check is in `victory.exe` (`adapter_id.rs`), based on PCI IDs read before the mod loads. The
launcher's check is only there to show or hide options.

| Architecture | NVIDIA device ID ranges (to be checked against a published ID list during implementation) | Mod |
|---|---|---|
| Turing (RTX 20) | 0x1E00–0x1FFF, 0x2180–0x21FF. **GTX 16 cards share these ranges**, so the RTX name in the snapshot is also required. | allowed |
| Ampere (RTX 30) | 0x2200–0x25FF (the 3060 Ti here: **0x2486**, subsystem 147A10DE) | allowed |
| Ada (RTX 40) | 0x2680–0x28FF (0x2684 = RTX 4090) | refused (out of scope) |
| Blackwell (RTX 50) | GB202 0x2B80–0x2BFF, GB203 0x2C00–0x2CFF, GB206 0x2D00–0x2D7F, GB207 0x2D80–0x2DFF, GB205 0x2F00–0x2F7F | refused (native MFG) |
| Anything else / unknown | including B200 (0x29xx), Jetson Thor (0x2B00), GB10/Spark (0x2Exx), audio functions | refused |

Stage 1 (`crates/victory-gpu/src/adapter_id.rs`) implements this table, checked against pci.ids 2026.11.30, including
the non-RTX cards that sit inside RTX chip ranges (GTX 16 on TU106, CMP, MX570).

Multipliers offered:

- **2x**: the recommended default on RTX 20/30 with the mod.
- **3x to 6x**: "experimental". At run time Foxhound asks for no more than the driver's `num_frames_to_generate_max`
  reports (5 with the mod, i.e. 6x). Above that, the request is capped and a warning is given.

Without the mod nothing changes: RTX 50 keeps 2x to 4x, and RTX 40 keeps 2x.

## 8. Compatibility limitations and risks

- **Not supported by NVIDIA.** It relies on in-memory patches of NVIDIA's runtime, so any driver, Streamline or
  NGX-model update can break it. It is pinned to mod v1.7.2 and tested with Streamline 2.14.16 and driver 621.40.
- **Pacing.** Ampere and Turing have no hardware flip metering, so the mod paces frames in software. Expect less even
  frame times and more latency than on RTX 50, especially above 2x. Not measured yet.
- **VRAM (8 GB).** Frame generation costs about 1.5–2 GB. The 3060 Ti already ran out of memory (0x8007000e, "Exceeded
  VRAM budget") in VIctory-NVIDIA runs with the mod. The launcher recommends the Series S profile and DLSS
  Performance on cards under 12 GB, and warns about the extra VRAM 3x to 6x need.
- **Stability.** Device removed (0x887A0004) and title crashes were seen with the mod loaded. The cause is unknown.
- **Generated frames appear only in full screen with a frame-generation-enabled present.** That is unchanged from
  today's FG.
- **Side effects of the mod:** files beside `victory.exe`, a Backspace hotkey (may clash with game input), its own
  in-game menu, and the faked GPU name inside the process.
- **Anti-cheat:** the mod's README says games with anti-cheat are not supported. This title runs offline under
  Foxhound, so no conflict is expected.
- **Rendering paths:** none change, but the mod hooks the device and swap chain. Any visual regression with the mod
  on (such as the black textures in VIctory-NVIDIA #955) must be compared against the same run with the mod off.

## 9. Licensing and redistribution

| Component | Licence | What Foxhound does |
|---|---|---|
| Foxhound | GPL-3.0 | n/a |
| `get-mfg-unlocker.ps1`, adapted from VIctory-NVIDIA | GPL-3.0(-or-later) | Adapted with credit in the file header and in `THIRD_PARTY_NOTICES.md`. Compatible. |
| MFG Unlocker's own code | MIT, © 2026 Michael Robles | **Not shipped.** Downloaded by the user's own action; its LICENSE and NOTICE are kept beside it. |
| Intel XeSS FG data embedded in the DLL | Intel's licence, **not** MIT | Not shipped by Foxhound. This is the main reason the DLL must never be bundled in releases. |
| OptiScaler | GPL-3.0, separate download | Not used. |
| NVIDIA Streamline, DLSS, DLSS-G model, NGX | NVIDIA RTX SDK and driver licences | Unchanged: the user supplies them. Whether running DLSS-G on hardware NVIDIA does not support complies with NVIDIA's terms is **for the user to judge**; the consent dialog and docs say NVIDIA does not support it. |

Release rule: no `MFGUnlocker.dll`, no NVIDIA files and no Intel data in the repository or in release zips. CI
check: fail if any of those file names appears in the release package.

## 10. Test plan

### 10.1 Automated (cargo test, no GPU needed)

- `adapter_id`:
  - device-ID → architecture table (`0x2486` → Ampere, `0x2684` → Ada, a GTX 16 ID with a "GTX" name → refused,
    `0x2B85` → Blackwell, unknown → Other);
  - the snapshot is taken once and later calls do not change it.
- `mfg::verify`, using temporary files:
  - the right hash → Ok;
  - wrong hash, empty file, truncated file → refused;
  - missing file → `not-installed`;
  - a directory or a link → refused;
  - a file with a `Zone.Identifier` stream → refused.
- `mfg::gate`, one test per condition in §6. Includes:
  - FG off → never loaded;
  - FSR 3 or Lossless chosen → never loaded;
  - RTX 40/50 → never loaded;
  - `VICTORY_ADAPTER` set → refused.
- `load_mods` skips a DLL with the mod's hash.
- `frames_to_generate`:
  - mod off: 2 to 4 exactly as today (regression test with today's values);
  - mod on: 2 to 6, capped to the driver maximum, warning when capped.
- `last-run.json` round-trips; every `MfgError`/`Refusal` has a user-facing message.
- Install script, run against a local file server or saved fixtures in a temporary folder:
  - bad zip hash → nothing kept;
  - bad DLL hash → nothing kept;
  - interrupted download → no partial file left.
- Launcher: `Card` parses `PCI\VEN_10DE&DEV_2486&...` correctly, and the environment it builds for every
  FG choice sets `VICTORY_MFG_UNLOCKER` only for DLSS FG with the mod enabled. This launcher logic moves to a pure
  function so it can be tested.

### 10.2 Diagnostics on the RTX 3060 Ti (`victory upscaler-check`)

| Run | Expect |
|---|---|
| `--present` (mod off) | Exactly as today: DLSS-FG unsupported, FG off, the reason given |
| `--present --mfg`, mod not installed | `not-installed`, refusal, as above |
| `--present --mfg`, wrong-hash DLL | `installed-unverified`, not loaded |
| `--present --mfg`, verified | Mod loaded. Real GPU RTX 3060 Ti [10DE:2486], faked name reported. DLSS-FG on. Driver maximum and frames presented per second at 2x, 3x, 4x, 6x. |
| HAGS off | Refused, with the reason |

### 10.3 In-game manual tests on the RTX 3060 Ti

Each is run once with the mod **off** (baseline) and once **on**, same scene and settings (Series S profile,
DLSS Performance, 1080p output unless noted). Recorded for each run:

- rendered and shown fps (Foxhound's FG counters);
- frame-time percentiles (PresentMon, if the user installs it);
- VRAM use (DXGI `QueryVideoMemoryInfo`, logged every 10 s; a new log line, diagnostics only);
- "Exceeded VRAM budget" count;
- device removed or crash;
- whether the interface is drawn correctly in generated frames.

1. Mod disabled: the whole run is identical to today's build. Compare logs and screenshots; texture and shader
   output must match.
2. Mod enabled, FG off: the log shows the mod refused because FG is off, and no `RTXMFG-*` file is written.
3. 2x: 15-minute soak, including menus, loading screens and cutscenes.
4. 3x, 4x, 6x: 5 minutes each. Check that frames presented match the setting, including the `followGame` question.
5. Live toggling of FG through the existing paths: on/off in menus and loads (switching is logged today).
6. Failure injection: remove the Streamline folder, then use a wrong DLL hash, then make the download fail with no
   network. Each must end in a clean start with the mod off and a clear message.

### 10.4 RTX 20, 40 and 50

Only an RTX 3060 Ti is available. For the other series this plan guarantees by **tests**, not hardware, that:

- RTX 40/50 never load the mod, and their existing FG and 3x/4x behaviour is unchanged (the §10.1 regression
  tests);
- RTX 20 takes the same path as RTX 30.

Real RTX 20/40/50 results need volunteers. Until then the docs say "**tested on RTX 3060 Ti only**". No support is
claimed for any configuration that was not run.

## 11. Order of work after approval

1. `adapter_id.rs` and its tests (no behaviour change).
2. `mfg.rs` status/verify/remove, the script, and `victory mfg` (no loading yet).
3. Gated loading in `main.rs`, `load_mods` de-duplication, `last-run.json`.
4. Mod-aware `streamline.rs` logging, 5x/6x when loaded, and `upscaler-check --mfg`.
5. Launcher UI and consent dialog.
6. Docs and notices, then the §10.2 and §10.3 runs on the 3060 Ti. Results go into this file.

Each stage is reviewed before the next starts.

## 12. Open questions, to be answered on hardware or before stage 5

1. Does `followGame: true` in the mod's settings make it follow Foxhound's frame count? If not, 3x to 6x stay
   "controlled by the mod's own menu" and Foxhound shows only what was actually presented.
2. Can the mod's GPU-name override be turned off in its settings without breaking the unlock? If so, Foxhound can
   offer that, and `VICTORY_ADAPTER` would work with the mod.
3. What caused the device removed and crashes in the VIctory-NVIDIA sessions: VRAM, the mod, or the title? To be
   compared using runs 1–3 of §10.3.
4. The exact device-ID table: to be checked against a published PCI ID list before stage 1 is merged.

Answers so far (2026-12-01, §13): 2. yes: with `GpuNameOverride=0` frame generation ran at 2x and DXGI kept the real
name. 4. done in stage 1 (pci.ids 2026.11.30). 1. and 3. still open (1 is tested in stage 4d).

## 13. Hardware results, RTX 3060 Ti FE (2026-12-01)

Stage 3 build, an isolated test folder (own `LOCALAPPDATA`, copies of cache and saves; the
game folder, Streamline and the installed mod only read). MFG Unlocker v1.7.2 pinned to fixed 2x and
`GpuNameOverride=0` through its own settings files beside `victory.exe`. Driver 621.40, Streamline 2.14.16.

| Run | Settings | Result |
|---|---|---|
| `upscaler-check --mfg` (a, b, c) | windowed diagnostic | Loaded, device fine, frame generation set up; 0 frames generated in a window (as documented) |
| run 1 | Series X 1440p, DLSS Balanced, fullscreen | 2x confirmed for 11 s (2 shown per rendered, 38 evaluations, 0 failures); ~2.5 fps in that stretch; stopped by the watchdog when the mod's menu was used to pick 4x |
| run A | Series S 1080p, DLSS Performance, **no mod, no FG** | gameplay median 6 fps (shader translation of new places); the same ~2.5 fps stretches: **not caused by the mod** |
| run B | as run A, **mod, fixed 2x** | 151 s with FG on: **exactly 2.00 shown per rendered frame**; rendered median 11 fps, shown median 22 fps; 1,722 evaluations, 0 failures; no faults, no errors, no device removed; settings unchanged |

Findings that shape stage 4:

- The mod's multiplier is set by **its own settings files beside the executable** (`RTXMFG-Universal.json`,
  `RTXMFG-UI.ini`), read at start (`Initial control: … config: <path>`). Clean installs default to "Follow game".
  Its in-game menu (Backspace) changes them live and **saves** them (run 1: `Multiplier=4` and `GpuNameOverride=1`
  written).
- Foxhound and the mod must agree: Foxhound asks `numFramesToGenerate` (`VICTORY_FRAMEGEN_FRAMES`), the mod applies
  its own setting. With both at 2x, 2x is what was shown.
- On this PC the base frame rate (about 6 to 15 fps in gameplay) is the limit, not frame generation. NVIDIA's
  guidance is a base of about 30 fps or more for frame generation; below that, input latency and artefacts grow, and
  more so at 3x and above.
- 1440p output on a 1080p screen costs about 78% more pixels for little visible gain; the launcher already
  recommends 1080p (Series S) and DLSS Performance for cards under 10 GB.

## 14. Stage 4 plan: multiplier selection (for approval; not started)

Goal: the player picks the multiplier before the start (2x recommended, 3x to 6x experimental), Foxhound and the
mod are set to that same value, and what was actually shown is checked and reported. Nothing changes for players
without the mod, and the RTX 50 path (native 3x/4x) stays as it is.

### 14.1 Where each value comes from

| Value | Set by | Used by |
|---|---|---|
| Multiplier chosen (2–6) | launcher (or `VICTORY_FRAMEGEN_FRAMES` by hand) | Foxhound's request and the mod's settings |
| What the card allows | `slDLSSGGetState().numFramesToGenerateMax` at run time (5 with the mod = 6x) | Foxhound caps its request to it and says so |
| What was shown | Foxhound's counters (`numFramesActuallyPresented`) | checked against the choice; reported |

### 14.2 Changes

**4a. `apps/victory/src/mfg.rs` + `crates/victory-gpu/src/streamline.rs` (Rust)**

1. `mfg::pin_settings(dir, multiplier)`: just before the mod is loaded (gate passed), writes the mod's settings
   beside `victory.exe`: `RTXMFG-Universal.json` (`followGame:false`, `mode:fixed`, `multiplier:N`, the mod's own
   layout, version 13) and `RTXMFG-UI.ini` (`Multiplier=N`), and sets `GpuNameOverride=0` in `RTX40MFG-UI.ini`,
   keeping its other lines. The first time, the player's existing files are copied to `*.foxhound-backup`. If the
   folder cannot be written, the mod is **not loaded** (a new refusal: its multiplier could not be guaranteed).
2. New refusal: `VICTORY_FRAMEGEN_FRAMES` outside 2–6 → not loaded (no guessing).
3. `streamline::frames_to_generate`: 2 to 6 accepted **only when the mod is loaded**; otherwise exactly today's 2 to 4.
   Capped to `numFramesToGenerateMax` as now, with a warning that names both numbers.
4. Check of what was shown: after 10 s with frame generation on, frames shown per rendered frame are compared with the
   choice. Mismatch (for example the mod's menu was used) → a warning in the log and in `last-run.json`
   (`requested`, `observed`). Frame generation is not switched off for it, and nothing else takes its place.
5. `victory mfg check --json`: real card (PCI ID, architecture), eligible or not with the reason, installed and
   verified, HAGS, the multipliers offered. The launcher reads it, so the device-ID table stays in one place (Rust).
6. `last-run.json` gains `requested_multiplier`, `observed_multiplier`, `frame_generation_seconds`, and
   `frame_generation_verified: true` only when frames were actually generated at the requested ratio.

**4b. `launcher/Launcher.cs`**

1. A row **"MFG Unlocker (third-party mod, experimental)"**, shown only when `victory mfg check` says RTX 20/30:
   Install (consent dialog of §5, default Cancel), Remove, status line, and an Enable checkbox (off by default).
2. With the mod installed and enabled, **Frame Generation** on RTX 20/30 offers: Off, **DLSS 2x (MFG Unlocker,
   recommended)**, DLSS 3x / 4x / 5x / 6x (MFG Unlocker, experimental), AMD FSR 3 2x, Lossless Scaling. 5x and 6x
   are shown only if the last check of the driver's maximum allowed them. Without the mod, the choices stay as today.
3. Picking 3x or more shows once: base frame rate needed (about 30 fps or more), added input latency and artefacts,
   more card memory, and that the mod is not supported by NVIDIA.
4. Environment: `VICTORY_MFG_UNLOCKER=1`, `VICTORY_FRAMEGEN=1`, `VICTORY_FRAMEGEN_FRAMES=N` only for a DLSS choice with
   the mod enabled on an eligible card; `VICTORY_MFG_UNLOCKER` added to `NotOfShaders` (no shader re-translation).
5. In F1 while playing: the multiplier is marked "after restart" (Foxhound reads it at the start).
6. After a run: the launcher's status line shows `last-run.json` (requested and observed multiplier, or why the mod
   was not loaded).
7. The automatic "recommend settings" button never turns the mod on.

**4c. Docs**: README section, `docs/dlss.md`, `THIRD_PARTY_NOTICES.md` (§9), this file.

### 14.3 Tests

- Rust: `pin_settings` (contents, backup kept once, other `RTX40MFG-UI.ini` lines kept, unwritable folder → refused);
  `VICTORY_FRAMEGEN_FRAMES` 1, 7, "abc" → refused; `frames_to_generate` 2–6 only with the mod loaded and today's
  2–4 otherwise (regression); cap to the driver's maximum; ratio check (2.00 at 2x passes, 2.00 at 4x warns);
  `mfg check --json` for RTX 20/30/40/50, AMD, unknown NVIDIA.
- Launcher: the environment for every Frame Generation choice × mod on/off × card (RTX 30, RTX 40, RTX 50, AMD),
  through a `--print-env` self-test run by a PowerShell test script (the launcher has no test framework).
- Hardware (RTX 3060 Ti, isolated folder, watchdog stopping on any ratio other than the choice, device removed or
  crash): 2x again (regression), then 3x, 4x, 6x, about 2 minutes each, 1080p Series S. Recorded: rendered and
  shown fps, card memory warnings, the mod's counters. Also: `followGame:true` once at 3x, to answer §12.1.

### 14.4 Risks

- With a base of about 11 fps on this PC, 3x to 6x will show more frames but feel less responsive; the launcher says
  so and recommends 2x.
- Foxhound writes the mod's settings files beside `victory.exe` (the mod reads them only there). The player's own
  versions are kept as `*.foxhound-backup`.
- The mod's menu can still change the multiplier during a session; Foxhound detects and reports it, and the next
  start restores the choice.
- Card memory: 8 GB is tight at 1440p; 3x and more need more of it. The launcher recommends 1080p on such cards.

### 14.5 Order

4a (Rust, with its tests) → review → 4b (launcher) → review → 4c (docs) → hardware runs of §14.3 → results here.

## 15. Stage 4b as built (2026-12-01; for review)

- `victory mfg probe [--json] [--force]`: a short process of its own (about 9 s on the RTX 3060 Ti; a small window
  presents for 3 s; never the game). It loads the mod through the same gate and pinned settings (2x) as a start, sets
  frame generation up, reads `numFramesToGenerateMax`, and keeps the answer in `probe.json` with a **fingerprint**:
  card (PCI IDs, subsystem, revision), driver version (DXGI), `sl.dlss_g.dll` (file version + SHA-256 start), mod
  (version + SHA-256 start). Without `--force` a stored result for the same fingerprint is returned and nothing is
  loaded. 1 to 5 generated frames is an answer; 0, more than 5, or a failure to load means **2x only**, with the
  reason. On the RTX 3060 Ti (driver 32.0.16.2140, Streamline 2.14.16, mod 1.7.2): `driver_max_generated: 5`, up to
  6x; the mod's own log for that run: `capability bootstrap: nativeGet=0x00000001 nativeMax=1 startupMax=5`,
  `FG Create accepted: generatedCapacity=5`, no faults.
- `victory mfg check --json` (version 2): the probe's state for **this** fingerprint (`needed`, `ok`, `failed` and
  why), `most`, and each multiplier as `available`, `confirmed` (with what was observed) or `not_as_requested`. The
  layer's report (`frame-generation.json`, now with the fingerprint) is taken into `multipliers.txt` when it covers
  10 s or more of frame generation for the same fingerprint; a change of card, driver, Streamline or mod empties it.
- Launcher: an **MFG Unlocker** row (RTX 20/30 by PCI ID only) with **Manage...**: what the mod is (not NVIDIA's,
  experimental, 3x and more not an NVIDIA feature of the card), the card, the install (consent, default No), Remove,
  **Use MFG Unlocker**, **Check again** (a forced probe), and the multipliers with their state. With it on, Frame
  Generation lists "DLSS Nx with MFG Unlocker (mod, experimental) - available / confirmed in game / not as requested:
  N.NNx seen", 2x marked recommended. A new setup (fingerprint) is probed when the launcher opens (not with `--play`).
  A start with an MFG choice that cannot be honoured now (mod off or removed, not available on this setup, DLSS off)
  is **refused with the reason**; no other frame generation is used. After a game the status line says what the
  chosen multiplier showed.
- `FOXHOUND_HOME`: another folder for the launcher's settings and logs (used for isolated tests).
- Tests: `cargo test -p victory` (63), launcher logic `scripts\test-launcher.ps1` (45).
- Deviation: the history is a separate `multipliers.txt` (the game's process writes the report, the check merges it).
- Not yet: 4c (README, notices), the 3x–6x gameplay tests.
- Found while writing the docs: the mod's menu opens on Backspace, which foxhound's keyboard controls give the
  pad's B button. The settings pin now also sets `ToggleKey=119` (F8, unused by foxhound) under `[Overlay]` in
  `RTX40MFG-UI.ini`.

## 16. Stage 4c (2026-12-01)

README (fork notice, the *MFG Unlocker* section, credits), `THIRD_PARTY_NOTICES.md` (MFG Unlocker: MIT, not
included, Intel's data; the adapted VIctory-NVIDIA fetcher), `launcher/README.txt`, `docs/dlss.md`.
