# v0.2.0 under plain Wine 11.23 on an RTX 4090 — bring-up evidence

Run date 2026-12-03. Our box: Arch Linux (kernel 7.3.6-arch1-2), proprietary NVIDIA driver
on an RTX 4090 24 GB, 60 GB RAM, 8 cores. No Proton/umu launcher: plain Wine 11.23 (GE
Proton build), prefix made with `winecfg -v win11`.

**Loader stack (md5-verified)**

| file | origin | md5 |
|---|---|---|
| `d3d12.dll` in prefix | our vkd3d-proton build at `55efc5324aec1c9` | `2255367890af2d8823e72637a4ee5fe3` |
| `d3d12core.dll` in prefix | same build | (paired) |
| `dxgi.dll` in prefix | DXVK `v3.1.1-235-gf90f1bf180f4135-GE-Proton11-14` (`info: DXVK: v3.1.1-235-...` in log) | `2383c4265af1ee4f267663c99f3acb6a` |
| `D3D12/D3D12Core.dll` beside the exe | our own Agility copy | `cef5eda699a615464f9c980896b340f9` |

`WINEDLLOVERRIDES=d3d12=n,b;d3d12core=n,b;dxgi=n,b`.
`victory.exe` itself is the v0.2.0 release asset, sha256
`8917d22f96a79d244a87010bce5688e79e8937824cfdfb141914802b556fbbf6` (176,126,464 B);
the console banner reports `build unknown (b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93)`.

**Steps**

1. `wine victory.exe config` — `victory.toml` resolves; game dir, cache dir and the
   2048 MB title storage all found.
2. A `shaders` pass over the title's rpf files (G drive): cache ends at
   `25982 shaders in the cache, 3 do not translate` after 81 s; the 3 refusals are all
   `GFX10 code at 0x218: a lane mask exchanged where not every lane runs is not
   supported`. File scan reported `93 files read; 16 large archives skipped, over 2 GB each`.
   (A later boot logged `packed shader cache ready entries=25984` — the live pass adds two.)
3. `wine victory.exe run --execute <title.exe>` with the README env
   (`VICTORY_FRAME_INTERVAL_MS=33.333`, NVIDIA auto-on), three variants below.

**What boots fine (verbatim log lines)**

```
build          unknown (b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93)
console        Xbox Series X
title          7952987A, storage .../data/7952987A/storage (2048 MB)
[loader] static TLS redirected index=3 patched=53246
[shader] packed shader cache ready entries=25984 bytes=924148336
[hle] virtual drive drive=G root=Z:\<our title directory>
[hle] XUserAddAsync: the offline local user options=1        <- 1.9 s after start
[vram] 1655/22939 MB (7%, target 85%) | shared=247 MB | tex=896 MB, rt=432 MB, buf=0 MB
[gpu] 30.0 fps | 33.3ms (prep 0.0ms, gpu 0.0ms, readback 0.0ms) | draws=21
```

Window title `Americas | VIctory 30 fps 33.3 ms/frame 21 draws/frame`; runs 20+ minutes,
no crash, no device loss, `gpu 0.0ms` — the card never waits. The host stack is not the
problem; the front end is.

**Front end, one variable per run**

1. No pad at boot: steady `21 draws/frame`, black window interior. Interior verified with
   KWin's `ScreenShot2` workspace capture (neighbour windows composite correctly, so the
   capture path is trustworthy ground truth; the game interior is pure black in it).
2. uinput x360 pad (`Microsoft X-Box 360 pad`, vendor/product `045e:028e`) created
   **before** launch: `frame presented ... frame=1` at 03:24:48, then the 4K startup intro
   movie plays end to end at the full 30 fps cap **with audio**
   (`Bink movie sound opened ... opened=true ... width=3840 height=2160`,
   `first samples written to the title's ring`); vram climbs 1655→1839 MB and the state
   settles at `39 draws/frame`. Mashing **pad A every ~2 s** through the movie and after
   never moves it further.
3. `-SkipIntro` after the `--` separator reaches the title
   (`[hle] the title's arguments args=["-SkipIntro"]`, movie lines gone) plus
   `VICTORY_KBM_GTA=1`: still steady `39 draws/frame`, black interior, ~20 min watched.
   XTEST keyboard with the window confirmed active and focused (`Return` ×12,
   `F1` `F2` `F3`) moves no counter and draws nothing inside the window.

Hot-plugging the pad after launch does nothing (the title enumerates devices only at boot;
`[input] GameInputCreate` appears, a device list line never shows the pad later).

**Open questions for the NVIDIA lane owner**

1. What follows `XUserAddAsync` in your Windows 4070-SUPER runs, and what carries you
   past the shell — a keyboard key, a menu, or only a real pad? Here the shell accepts
   neither pad A nor focused XTEST keyboard input.
2. Does the shell need a pad in slot 0 at boot, and must `VICTORY_KBM_GTA` be on before
   the first present for keyboard `Enter` to register as pad A? Our runs had it on from
   launch with no effect.
3. Are the 3 `do not translate` refusals (`GFX10 ... lane mask exchanged`, at `0x218`)
   the expected NVIDIA-lane set, or a lowering bug worth chasing from this side?
4. Which log line or counter proves you are past the front end (`draws` jumping from
   ~39 toward ~1000/frame)? We want a marker to watch for.

Everything up to the shell is fine under Wine here; the shell itself is the wall.

*AI-assisted (Hermes Agent). No game files included — counts, log lines and md5s only.*
