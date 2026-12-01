# VIctory xmem (FSR output + BrLock tuned build)

[VIctory](https://github.com/Marvisak/VIctory) on Linux with an AMD card, forked from [lobomfz/VIctory-xmem](https://github.com/lobomfz/VIctory-xmem) (base commit `5a60834`).
A patched RADV maps the title's memory straight into the GPU, the way the console shares it, so nothing is copied back and forth every frame.

No game files in here. Bring your own dump.

## What this fork adds

On top of `lobomfz/VIctory-xmem`:

- **FSR 4 custom output size (`VICTORY_OUTPUT` + `VICTORY_FSR_4K`)**: allows running FSR 4 Performance at `2560x1440` (720p internal render) instead of being locked to 4K (`3840x2160`), improving CPU/GPU headroom.
- **Distributed view-table reader-writer lock (`BrLock`)**: replaces `std::sync::RwLock` on `VIEWS` in `victory-gpu` so recording threads do not contend on a single atomic counter.
- **`VICTORY_RECORDS_CBV_ASIDE=1`** & extended pipeline warm timeout (`900s`).
- **`play-best.sh`**: ready-to-use launch preset with the best measured stability and visuals (`VICTORY_PORT_HEAP=0`, `VICTORY_TEXTURE_ROOM_PERCENT=85`, `VICTORY_RECORDS=0`, `VICTORY_TEXTURE_NO_WAIT=0`, `VICTORY_FSR_4K=performance`, `VICTORY_OUTPUT=2560x1440`, `VICTORY_RECORDS_SNAPSHOT=1`).

Measured on RX 9070 XT + i7-14700F (Linux, Wine + patched RADV): ~36–37 fps avg (intro 36.8–37.0 fps, post-intro 36.4–37.1 fps, max ~49 fps) with clean character faces.

## Quick start (Linux AMD)

### Option A: Use the prebuilt `victory.exe` from GitHub Releases

1. Clone this repository:
   ```sh
   git clone https://github.com/Lciarallo/VIctory-xmem.git
   cd VIctory-xmem
   ```
2. Set up the Linux runtime dependencies (Mesa RADV, vkd3d-proton, wineserver, SDK/DLLs, FSR 4):
   ```sh
   ./setup.sh sdk dlls mesa vkd3d wine prefix fsr4
   ```
3. Download `victory.exe` from the [Releases](https://github.com/Lciarallo/VIctory-xmem/releases) page and place it at:
   ```sh
   mkdir -p target/x86_64-pc-windows-msvc/diag
   mv ~/Downloads/victory.exe target/x86_64-pc-windows-msvc/diag/victory.exe
   chmod +x target/x86_64-pc-windows-msvc/diag/victory.exe
   ```
4. Point to your own game dump and run:
   ```sh
   echo 'GAME=/path/to/your/dump' > run.conf
   ./run.sh shaders
   ./play-best.sh
   ```

### Option B: Build everything from source

```sh
git clone https://github.com/Lciarallo/VIctory-xmem.git
cd VIctory-xmem
./setup.sh
./setup.sh fsr4
echo 'GAME=/path/to/your/dump' > run.conf
./run.sh shaders
./play-best.sh
```

`setup.sh` fetches and builds Mesa, vkd3d-proton, a wineserver for your Wine, the Windows SDK and VIctory itself. It names any tool it misses. Saves, caches and logs stay in `local/`.

The first `play` prepares every pipeline from your dump before the game opens: several minutes and about 6 GiB of cache. If you interrupt it, run `./play-best.sh` again and it resumes.

## Options

You can override settings directly when calling `./play-best.sh` or `./run.sh`:

| Setting | Effect |
|---------|--------|
| `RT=1` (`VICTORY_BVH_BUILDER=1`) | Enable ray tracing (`VICTORY_BVH_BUILDER=0` disables it) |
| `VICTORY_BVH_HARDWARE=0` | Ray tracing without the card's own node test |
| `CONSOLE=series-s` | Series S profile (default in `play-best.sh`: `series-x`) |
| `OUT=3840x2160` (`VICTORY_OUTPUT`) | FSR output / render size (default in `play-best.sh`: `2560x1440`) |
| `VICTORY_FULLSCREEN=1` | Borderless full screen |
| `VICTORY_FULLSCREEN_RES=2560x1440` | Full screen size, if not the screen's |
| `FSR=0` (`VICTORY_FSR_4K=performance`) | Disable/configure FSR 4 upscaler |
| `ROOM=75` | Lower texture VRAM budget percent (default in `play-best.sh`: `85`) |
| `VICTORY_PAGES=0` | Title memory stays where it starts, RAM or card |
| `VICTORY_POOL_MOVE=1` | Move textures in use out of blocks being emptied (reduces VRAM fragmentation and pop-in) |
| `VICTORY_FIDELITYFX_FRAMEGEN=1` | AMD frame generation (FSR 3.1) on top of `VICTORY_FSR_4K`. An interface the title presents on a plane of its own stays sharp; otherwise it is interpolated with the scene |
| `VICTORY_SKIP_BINK=1` | Skip the title's movies that play once (logos, intro); `all` skips the looping menu backgrounds too (they stay dark). Off by default |
| `VICTORY_PLACED_COPIED=1` | A GPU copy into a texture also goes into the views the title placed over it before (baked prints, tattoos, make-up). Off by default |
| `GAMESCOPE=0` | Run without `gamescope` |
| `SAFE=1` (`./run.sh play SAFE=1`) | Without the newer, faster paths |
| `MUTE=1` (`./run.sh play MUTE=1`) | No sound |

## Patches

`patches/` holds what changes in Mesa, vkd3d-proton and Wine
(`<name>.<submodule>.patch`: in a submodule of it). Edit under
`deps/<name>`, rebuild with `./setup.sh <name>`, save with
`tools/patch.sh <name>`.

## Credits

Forked from [lobomfz/VIctory-xmem](https://github.com/lobomfz/VIctory-xmem).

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
