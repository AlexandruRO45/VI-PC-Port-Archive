# Automated Benchmark & Teleport Harness (`VICTORY_BENCH`)

`victory-hle::bench` and `scripts/bench.ps1` automate repeatable performance measurements across multiple map locations without manual controller input or window focus.

## Quick Start

### 1. Bookmark Heavy Locations (`F9`)

Launch the game in bookmark mode, walk or drive to heavy areas (e.g., dense downtown, sunset traffic, beach, interiors), and press **`F9`** at each spot:

```powershell
scripts\bench.ps1 -Exe C:\Games\GTA6\game_scarlett_master.exe -Bookmark
```

Each `F9` press reads the player's live world position and heading (`PLAYER_PED` / `PLAYER_VEHICLE` packed sector transform at `+0x70` and forward vector at `+0x50`) and appends a `[[spot]]` entry to:

```text
%LOCALAPPDATA%\ReVIctory\bench_bookmarks.toml
```

(Saved outside the repository per `docs/asset-policy.md`.)

### 2. Run the Full Automated Benchmark (Idle + Noclip Cruise in One Run)

```powershell
scripts\bench.ps1 -Exe C:\Games\GTA6\game_scarlett_master.exe
```

What happens automatically:
1. Launches `scripts\play.ps1` with the built-in `-SkipIntro` (`VICTORY_SKIP_BINK=intro`, also enabled automatically whenever `VICTORY_BENCH` is set unless `VICTORY_SKIP_BINK=0`), `-Log`, uncapped FPS (`VICTORY_FRAME_INTERVAL_MS=0`), and `VICTORY_RECOMP=2`.
2. Uses `%LOCALAPPDATA%\ReVIctory\bench_bookmarks.toml` if present (or `-Config <path.toml>`, or `builtin:cruise` if no bookmarks exist yet).
3. Injects synthetic `GameInput` presses (`A`) until the player spawns at a real map coordinate (ignoring placeholder `(0, 0)` during load) — works even without window focus — then waits `world_settle_s` (default **16 s**) for the post-load world-intro camera vignette to finish.
4. Locks time of day (`CLOCK_SetTimeOfDayExact`) and weather (`WEATHER_SetWeatherTypeImmediate(idx, 1)`) on the game's task queue 4.
5. Before teleporting/gliding, automatically frees the player: exits any vehicle (`Y`) and nudges left stick forward (`ly = 1.0` for `1.0 s`), verifying actual movement (`>= 0.15 m`) and retrying up to 3× if the spawn intro is still finishing.
6. For **each saved `[[spot]]`** in one run:
   - Teleports to `(x, y, z, heading)` via verified `CEntity::SetMatrix` (`vtable + 0x170`), verifying the player stayed within 25 m (re-freeing and retrying once if snapped back).
   - Measures `<spot>_idle` (6 s settle + 12 s measure).
   - Lifts `+8 m` (`cruise_z_offset = 8.0`) and **noclip-glides forward along `<spot>`'s saved `heading` at `30 m/s` (~67 mph) for `15 s`** (`<spot>_cruise`) to stress world streaming and `VICTORY_THIN` right through that bookmarked area. *(Set `cruise_s = 0` to skip cruising, or `glide_between = true` to fly point-to-point between spots.)*
7. Flushes pipeline caches and exits cleanly (`ExitProcess(0)`), after which `scripts/bench.ps1` prints a per-spot summary table (FPS, frame ms, prep ms, `VICTORY_THIN` stall ms, write-watch ms, refresh ms, draw count).

### 3. Re-parse Any Saved Log

```powershell
scripts\bench.ps1 -ParseLog
scripts\bench.ps1 -LogPath "$env:LOCALAPPDATA\ReVIctory\logs\play-20261201-214912-fast-softpages.log"
```

## Config Reference (`VICTORY_BENCH=<path.toml>`)

A config can use shorthand `[[spot]]` blocks (what `F9` writes), explicit `[[step]]` actions, or both:

```toml
# Global defaults (all optional)
auto_enter_world = true
world_timeout_s = 180
world_settle_s = 14.0
settle_s = 6.0
measure_s = 15.0
hour = 12
minute = 0
weather = 0
exit_vehicle = true
free_move_s = 0.9
auto_exit = true

[[spot]]
name = "downtown"
x = 100.50
y = -200.25
z = 22.00
heading = 90.0

# Optional noclip cruise/flyover (simulates steady-speed driving for streaming benchmarks):
[[step]]
type = "glide"
name = "downtown_cruise"
speed = 30.0          # m/s (~67 mph)
seconds = 15.0
z_offset = 8.0        # lift clear of traffic/props
measure = true

# Or point-to-point flyover between two coordinates:
[[step]]
type = "glide"
name = "avenue_flyover"
x = 100.0
y = -200.0
z = 30.0
to_x = 100.0
to_y = 350.0
to_z = 30.0
speed = 35.0
measure = true
```

## Environment Variables

- `VICTORY_BENCH=<path.toml | builtin:smoke>`: enables the automated runner. Zero overhead when unset.
- `VICTORY_BENCH_COORDS=1`: enables periodic 5 s coordinate logging and the `F9` bookmark hotkey without running an automated script.

## Safety Guards

All game-code hooks (`RUN_IN_PHASE`, `PLAYER_GetPlayerPedWorldPosition`, `CEntity::SetMatrix` call site, `CLOCK_SetTimeOfDayExact`, `WEATHER_SetWeatherTypeImmediate`) are verified against expected instruction bytes with `victory_loader::same_code` at startup, and entity pointers are probed with `ReadProcessMemory` before dereferencing. Mismatched builds safely disable only the unverified hooks instead of crashing.
