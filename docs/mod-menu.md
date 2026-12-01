# F4 trainer menu

The runtime draws a single-player trainer menu over the presented picture, in
release and diagnostics builds. F4, or RB + d-pad Left on an XInput pad, opens
and closes it. Arrows or numpad 8/2/4/6 navigate; Enter or numpad 5 selects;
Backspace or numpad 0 goes back. Keyboard navigation is withheld from the title
while the menu is open, including keys held when it closes. The menu takes no
keyboard input when a window of another process, such as the F1 launcher menu,
has focus.

`VICTORY_MENU=0` disables the menu and its clock override. `VICTORY_MENU_OPEN=1`
starts it open for validation. A polling thread paints only when something
changes; the present path checks an atomic work word and draws one blended quad
while the menu is open. The overlay is drawn after the title's display planes
are composed and before presentation. It uses system fonts; no game art or
font data is included.

## Features and limits

- Menu size, host frame pacing and experimental game-speed control are wired
  to the runtime. The frame-cap control changes host pacing; it does not raise
  the title's internal rate selected at launch. Game speed scales the title's
  imported performance counter; code reading the hardware counter directly
  keeps its own rate.
- The FPS panel, screenshots and frame recording require diagnostics. Frame
  recording also requires `VICTORY_CAPTURE`. Screenshots omit the overlay.
- Live DLSS sharpness is unavailable in this Foxhound backend. Lua loading is
  not part of this port; a Mods page is not offered without a provider.
- God mode, weapons and most vehicle modifications remain unavailable. Their
  rows explain this rather than pretending to perform an action.
- The menu's state lasts for the run; it does not save launcher settings.

## Experimental gameplay actions

`VICTORY_GAME_ACTIONS=1` opts into the ported gameplay backend. It is off by
default. From the launcher, add `GAME_ACTIONS=1` under further switches.

Short byte signatures must uniquely locate the required functions and state in
the user's mapped executable. Missing or ambiguous sites leave the associated
actions unavailable; a missing update hook or deferred-call function disables
the backend. It installs its guarded hook before any title code runs. Menu
requests are queued and executed through the title's own cheat update and
deferred-call queue on the title's thread.

This wires health/armour, wanted level, time, weather and the title's nine
vehicle cheats. Which vehicle each cheat creates has not been established;
the menu's category labels are provisional. The title's own cheats may have
their usual effects on save-game bookkeeping. Moving the player is still an
experiment (`VICTORY_GAME_ACTIONS_WARP=1`, off by default); general-purpose
teleport and god mode have not been implemented by this backend.

`VICTORY_GAME_ACTIONS_RUN="15:info;45:info"` requests read-only observations for
testing; output stays on the user's PC in `%TEMP%/foxhound-actions/log.txt`.
Never attach game-containing logs, screenshots or generated files to reports.
Nothing in this port accesses online services.

## Provenance

Adapted from [ProjectLeonida/mandy](https://github.com/ProjectLeonida/mandy),
under GPL-3.0-or-later, including its menu, overlay, input model, clock shim,
player support, pattern matcher, guarded patch writer and gameplay actions.
Credit belongs to that project's authors and contributors. The menu and game
actions source is available at
[68a13c4d5e41d57477eb03d49729b5c49332b1bc](https://github.com/ProjectLeonida/mandy/commit/68a13c4d5e41d57477eb03d49729b5c49332b1bc).
The source checkout was at
[dd87aa405a0d48cbce4269c9d20e50c3ec8b5dbc](https://github.com/ProjectLeonida/mandy/commit/dd87aa405a0d48cbce4269c9d20e50c3ec8b5dbc),
including later player-context and Lua/menu changes. Foxhound adapters use its
existing button mapping, frame clock and present path. This port was
AI-assisted with Codex.

## Validation

Relevant commands, from the repository root:

```powershell
cargo test -p victory-menu -p victory-loader -p victory -- --test-threads=1
cargo test -p victory-gpu --lib host::trainer -- --test-threads=1
cargo test -p victory-gpu --lib frame::tests -- --test-threads=1
cargo test -p victory-hle --lib trainer_pad_mask -- --test-threads=1
cargo check -p victory --features diagnostics
cargo build --release --locked -p victory
cargo xtask policy
```

With `VICTORY_GAME_DIR` pointing at the user's own supported package, the
loader's `every_place_is_in_the_retail_executable_once` test checks the
signatures against that executable; otherwise it skips. The offscreen overlay
test needs a D3D12 device and otherwise skips.

On 2026-12-01, on Windows 11 with an RTX 5060 Laptop 8 GB and NVIDIA driver
616.56, the local v0.8.2 port passed the focused tests, rendered the overlay
offscreen and resolved all 20 gameplay sites against the user's executable.
One live run with an existing local Native 720p display patch drew the menu,
ran the title update hook and read player/time/weather state; the user
confirmed that the menu worked. That display patch is not included here.
Individual cheat actions, frame generation and long-session stability were
not verified. Tests on the rebased PR branch are reported in its description.
