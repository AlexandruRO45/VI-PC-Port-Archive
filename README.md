# VIctory xmem

[VIctory](https://github.com/Marvisak/VIctory) on Linux with an AMD card.
A patched RADV maps the title's memory straight into the GPU, the way the
console shares it, so nothing is copied back and forth every frame.

No game files in here. Bring your own dump.

## Status (2026-11-27)

About 44 fps at 1080p (Series X profile, ray tracing off) on the one machine
tested: Ryzen 9 5950X, 32 GB, RX 9070 XT, Arch, Wine 11.22.

## Run

```sh
./setup.sh
echo 'GAME=/path/to/your/dump' > run.conf
./run.sh shaders
./run.sh play
```

`setup.sh` fetches and builds Mesa, vkd3d-proton, a wineserver for your Wine,
the Windows SDK and VIctory itself. It names any tool it misses.
Saves, caches and logs stay in `local/`.

The first `play` prepares every pipeline from your dump before the game opens:
several minutes and about 6 GiB of cache. If you interrupt it, run `play` again
and it resumes.

Settings go after the mode, or in `run.conf`:

| Setting | Effect |
|---------|--------|
| `CONSOLE=series-s` | Series S profile |
| `VICTORY_OUTPUT=2560x1440` | Render size |
| `VICTORY_BVH_BUILDER=0` | No ray tracing |
| `VICTORY_FSR_4K=performance` | FSR 4 to 4K, after `./setup.sh fsr4` |
| `MUTE=1` | No sound |

## Keyboard and mouse

A port of [gta6-mnk-mod](https://github.com/PhialsBasement/gta6-mnk-mod) runs
inside VIctory. It drives the game's own pad from the keyboard, and turns the
mouse into camera motion through the right stick, using the game's own
stick-to-turn-rate curve inverted, so the camera turns exactly as far as the
mouse moves. It also patches the game's camera in memory so it behaves like a
mouse camera (below).

Press **0** (the top-row key) in game to take control: the cursor is hidden and
kept in the window. Press 0 again to give it back. Ctrl+Alt+Backspace always
gives it back. While it has control it replaces the native keyboard and mouse
mode; when you give it back, that mode is as before. A controller keeps working
beside it.

Set these in the game's options first; the mouse is only exact with them:

| Option | Value |
|--------|-------|
| Right stick dead zone | 0 |
| Sensitivity sliders | all at maximum |
| Targeting mode | Free aim |
| Response curve | default |
| Invert look | off (use `VICTORY_MNK_INVERT_Y=1`) |

Keys follow GTA V's PC defaults where GTA VI has the same action:

| Key | Pad |
|-----|-----|
| W A S D | left stick (move) |
| Mouse | camera; right button aims, left fires |
| Space, Enter | A |
| Left Ctrl, H, Backspace | B |
| R, T | X |
| E, F | Y |
| Tab, Page Up | LB |
| Q, Page Down | RB |
| Left Shift | L3 |
| C | R3 |
| Caps Lock | L3 + R3 |
| Arrows, G (right), Z (down), B (left) | D-pad |
| Left Alt | D-pad right (character wheel) |
| , and . | D-pad left (radio) |
| M, V | View (map) |
| Esc, P | Menu |
| Middle button | D-pad up |
| Side buttons | X, D-pad left |
| Wheel, while aiming | D-pad up / down (scope zoom) |
| I J K L | right stick (minigames) |
| Numpad 8 5 4 6 / 7 9 / 1 3 / 0 | flight stick / yaw / D-pad / fire |

In a vehicle W and S are throttle and brake, left click is RB, Q and E are
D-pad left and right, G is L3, and Left Shift / Left Ctrl lean a bike. The
layout changes by itself: the bridge reads the game's input actions to know
when you are in a vehicle or a menu.

* Hold **X** for gentle input (half stick, half throttle).
* **[** and **]** make the mouse 10% slower or faster; the log prints the value
  to keep.

After 10 s of play it also applies the mod's camera patches in memory: the look
actions' scale goes to 3, and the look speed slew and axis snapping are turned
off, so fast flicks and small diagonal moves come through.

| Setting | Effect |
|---------|--------|
| `VICTORY_MNK=0` | Off |
| `VICTORY_MNK_SPEED=16000` | Mouse counts per second that turn the camera at its fastest; lower is faster |
| `VICTORY_MNK_LOOK_SCALE=3` | Look scale patch (0 leaves the game stock) |
| `VICTORY_MNK_INVERT_Y=1` | Inverted look |

The patch sites are the Xbox build v1.0.2.1's: each is checked before it is
written, and left alone on any other build.

## Patches

`patches/` holds what changes in Mesa, vkd3d-proton and Wine. Edit under
`deps/<name>`, rebuild with `./setup.sh <name>`, save with
`tools/patch.sh <name>`.

## Credits

[VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors,
through [avatarmanz](https://github.com/avatarmanz/VIctory-7900XTX),
[fxceless](https://github.com/fxceless/victory-fork),
[DexNom](https://github.com/DexNom/VIctory),
[Belobug](https://github.com/Belobug/VIctory-Belobug-AMD),
[FQY55kai](https://github.com/FQY55kai/ZJOU-VICTORY),
[myokex](https://github.com/myokex/victory-amd),
[triippywhale](https://github.com/triippywhale/VIctory-7900XTX),
[trustno1-coder](https://github.com/trustno1-coder/VIctory-NVIDIA),
[PastiiJay](https://github.com/PastiiJay/klbf-lab), Geckomacabre,
cxy0072019-sketch and [gassy](https://codeberg.org/erry/coasting/src/branch/sex) for being a larper

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
