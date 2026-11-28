# VicVX: VIctory num notebook com Intel Iris Xe (em andamento)

A work-in-progress fork of [VIctory](https://github.com/Marvisak/VIctory), a
compatibility layer that runs an Xbox Series title natively on Windows from
files the user supplies. This fork follows upstream
`main` and adds fixes aimed at one goal: getting the game's world to render
correctly and playably on one particular PC.

**This repository contains no game files, code or assets.** You need your own
copy of the game. It is not affiliated with or endorsed by the game's
developer or publisher.

## Credits

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors is the base of everything here: the loader, the runtime
  services, the Direct3D 12 back end and the shader recompiler. Licensed
  GPL-3.0-or-later; so is this fork. Upstream's history is kept intact below
  the single commit that carries this fork's changes.
- **[XCL](https://github.com/ivall/xcl)** by ivall and its contributors
  (GPL-2.0-only) was used as a reference for how the same title behaves under
  another layer. Fixes inspired by it were written anew in VIctory's code.
- This fork's changes were developed with [Claude Code](https://claude.com/claude-code).

## VicVX: o objetivo deste fork

O VIctory e os forks dele são feitos e testados em placas de vídeo de desktop
(NVIDIA RTX 4070, AMD RX 6700 XT, RX 580). **O VicVX tenta rodar o mesmo título
num notebook comum, com vídeo integrado Intel**, e documenta tudo o que isso
exige:

| | Máquina de teste do VicVX |
|---|---|
| Processador | Intel Core i7-1255U (2 núcleos P + 8 núcleos E, 12 threads) |
| Vídeo | Intel Iris Xe integrada (memória compartilhada com o sistema) |
| Memória | RAM do notebook + arquivo de paginação de 30 GB no C: |
| Perfil do console | Series S (`--console series-s`) |

A Iris Xe é bem mais limitada que as placas para as quais o código foi escrito:

- só roda waves de **16 lanes** (o console usa 32 e 64);
- não tem **mesh shaders** nem **atomics de 64 bits** em texturas;
- o compilador de shaders da Intel (IGC) **trava o driver** com algumas traduções.

## Estado no notebook (2026-11-28)

**Ainda não é jogável: ~1 quadro por segundo no mundo.** Menus, vídeo de
abertura e cartelas rodam a 30 fps. O mundo (a primeira cena) aparece com
personagens, paredes e luz, mas lento e com texturas chegando aos poucos.

| Parte | Estado |
|---|---|
| Inicialização, menus, tela de conta, vídeo | funciona, 30 fps, sem piscar |
| Cartelas de carregamento | funciona |
| Primeira cena do mundo | desenha personagens, paredes, sombras e luz ambiente |
| Imagem | exposição corrigida (não fica mais toda branca); sem pontos nas paredes nem cortes na sombra |
| Cabelo por fios | **desligado por padrão** (a simulação gera lixo; `VICTORY_HAIR=1` liga) |
| Velocidade no mundo | ~1,1 fps; o limite é o processador, não a placa |
| Carregamento | as texturas sobem ~70% mais rápido; o cache de shaders sobrevive a recompilar o VicVX |

### O que o VicVX mudou

Placa Intel / waves de 16:
- Uma wave64 do console roda como 4 waves de 16. Somas, votos e trocas entre lanes
  passam pela memória do grupo (LDS) quando cruzam waves (`narrow_combine`,
  `narrow_xchg`). Isso tirou os pontos das paredes e o corte vertical da sombra.
- Conversões e cálculos que derrubavam o compilador da Intel foram trocados por
  formas equivalentes (`VICTORY_CVT_U32`; `VICTORY_CVT_SATURATE` ficou opcional).
- Mesh shaders são emulados (vertex shaders + compute), porque a Iris Xe não os tem.
- `VICTORY_IGC_ALLOW` lista os shaders já testados contra o compilador da Intel.
  `compiling.txt` no cache lembra o que estava sendo compilado quando o driver
  caiu, e esse shader é pulado na próxima vez.

Imagem:
- A exposição automática lia a luz da cena errada e deixava tudo branco
  (`VICTORY_EXPOSURE_METER`).
- Luz ambiente constante no lugar da iluminação por raios, que a placa não roda
  (`VICTORY_AMBIENT=constant:0.25`), com filtro contra o magenta.
- Planos de tela (jogo + interface) compostos como o hardware do console faz.

Carregamento:
- O cache de shaders é indexado pela versão do tradutor, não pelo executável:
  recompilar o VicVX sem mexer no tradutor mantém as traduções e os pipelines.
- A fila de texturas recebe 3 vezes o orçamento enquanto tem mais de 1.024
  texturas (`VICTORY_TEXTURE_CATCHUP=0` desliga).
- O tempo para olhar de novo uma textura cuja memória ainda não chegou é contado
  em milissegundos, não em quadros (`VICTORY_TEXTURE_LOOK_MS`).

Cada opção `VICTORY_*` é explicada num comentário onde é lida no código.

### Como rodar no notebook

A melhor configuração medida até agora:

```powershell
$env:VICTORY_MEMORY_GUARD="1024"; $env:VICTORY_MEMORY_GUARD_RAM="0"
$env:VICTORY_D3D12_BACKGROUND="0"; $env:VICTORY_CARD_FETCH_INFLIGHT="1"
$env:VICTORY_INDIRECT_WINDOW="1"; $env:VICTORY_PAGE_WRITES="all"
$env:VICTORY_AMBIENT="constant:0.25"; $env:VICTORY_EXPOSURE_METER="3"
target
target\release\victory.exe run <pasta do jogo>\<exe do título> --execute --console series-s
```

- Nunca use `VICTORY_ASYNC_SUBMIT` nem `VICTORY_ASYNC_PRESENT`: os menus piscam em preto.
- Deixe um arquivo de paginação grande (30 GB): a Iris Xe usa a memória do sistema.
- A primeira execução traduz milhares de shaders. `tools/re/prebuild_all.sh`
  compila todos antes, mas só precisa rodar de novo quando o tradutor muda.

Scripts de teste em `tools/re/` (o caminho do jogo vem de `VICTORY_GAME_EXE`):
- `try.sh` / `trypw.sh`: rodam o título com um nome de teste, e o log vai para `VICTORY_LOGS`.
- `play.sh`: aperta Enter na tela de título e tira uma imagem por minuto.
- `shot_run.sh`: espera o mundo, tira 3 imagens e fecha o jogo.
- `live.py`: manda teclas e pedidos de imagem para o jogo aberto (`VICTORY_LIVE`).

### O que estamos tentando agora

1. **Velocidade:** o processador do notebook é o gargalo. O maior custo é a vigilância
   da memória do título e as cópias para a placa (~400 MB por quadro).
2. **Carregamento:** ao entrar no mundo ficam ~20 mil texturas na fila, esperando o
   próprio título trazer os dados do disco (DirectStorage, descompressão no
   processador). Próximos passos: textura numa thread própria, texturas convertidas
   guardadas em disco e pipelines gráficos compilados antes do mundo.
3. **Cabelo por fios:** o erro está no shader de simulação `CS_PreSkinSim`, e a
   causa ainda não foi achada.
4. **Iluminação:** chegar perto do tom quente do console sem a iluminação por raios.

### Problemas conhecidos

- ~1 fps no mundo; texturas pretas ou brancas nos primeiros minutos.
- Cabelo por fios desligado.
- Sem iluminação por raios: a luz ambiente é uma constante.
- Muitas mudanças são específicas deste título e da Iris Xe. As aproximações
  estão marcadas com `shortcut:` no código.

### A base deste fork

O fork de onde o VicVX partiu foi testado numa RTX 4070 (2,5 a 4 fps, Series X).
As correções dele (meshlets, tabelas de descritores, programas de neblina,
sombra e cabelo, gathers por mip, base de ray tracing) continuam aqui. Detalhes em
[docs/fork-ray-tracing.md](docs/fork-ray-tracing.md).

Everything below this line is upstream VIctory's own README, unchanged; its
status section describes upstream, not this fork.

---

# VIctory

Runs the title (Xbox Series X|S) natively on Windows, from files
the user supplies.

The title's x86-64 code runs unchanged inside our process; VIctory supplies
the platform underneath it and converts the title's data, ahead of time where
it can and on first use where it must (shaders). See
[docs/architecture.md](docs/architecture.md).

## Status (2026-11-23)

**Not playable yet.** The title boots, runs its menus at its own 30 fps and
loads the world, where rendering fails.

| Stage | State |
|-------|-------|
| Boot, first-boot screens (accessibility, language, settings, legal) | works, 30 fps |
| Intro video with sound | works |
| Start screen, profile and saves | works |
| Loading into the world (about 50 s) | works |
| The world (first mission's intro) | reached and runs with indirect draws; its title card renders, the scene after it is still dark; 0.5-1.8 s per frame |

Tested on one machine: Windows 11, AMD RX 6700 XT.

> **Warning.** Entering the world on a real GPU can currently hang it, and
> Windows then resets the display driver (every monitor goes black for a
> moment). To look further, use a diagnostics build with
> `VICTORY_D3D12_WARP=1`, which renders on the software adapter.

What each part does today and what it still needs:

| Subsystem | Today | Needs |
|-----------|-------|-------|
| Loader | Runs the title's executable and its DLLs in our process; crash reports name the faulting code and are kept in `crashes.log` | – |
| Runtime services | One signed-in offline user, licences, packages, saves that survive a kill at any step, text entry dialog | Speech is silent; the dialog and relaunch are untested live |
| Network | Offline by design: the title cannot reach the network | – |
| Files and streaming | Archives and streamed data read, zlib and BCPack decoded in parallel | Loading is limited by writes into title memory |
| Input | XInput pads, keyboard, keyboard stand-in pad | Trigger rumble |
| Audio | Menu, video and loading sound; XMA voices and Opus streams decode | Reverb is silent; Opus results unverified against the title |
| GPU: menus | Draws, compute and presentation on host D3D12; only changed title memory is copied | Frame pacing drifts on one screen in release builds |
| GPU: world | Mesh pipelines, shader-written buffers, descriptor lifetimes, indirect execution (arguments clamped), pipelines made by worker threads and kept on disk | Most of the scene is still missing (untranslated shaders drop draws); frames take seconds; real queries, depth bounds, HDR and scaling are missing |
| Shaders | Console GPU code recompiled to DXIL at first use, cached on disk. Menus: all. World: mesh 8,191 of 8,506, vertex/pixel 10,617 of 12,346, compute 1,643 of 2,539 | 64-bit image atomics, merged geometry stages, the ray-tracing builder's shaders; some compute programs need a GPU with 64-lane waves |
| Textures | Console tiled layouts and detiling for the modes the title uses | Render-target metadata planes |
| Series S mode | Runs through the menus to the loading screen | The world, as above |

## Getting started

Requirements: Windows 10/11 x64, a CPU with AVX2, a Direct3D 12 GPU with
shader model 6.6 (and mesh shaders for the world), Rust (pinned in
`rust-toolchain.toml`).

The title also needs several GiB of available Windows commit at startup.
Check **Committed** under **Task Manager → Performance → Memory**. If
`crashes.log` reports Windows error 1455, close other applications or increase
the Windows paging file size, then retry.

```powershell
cargo xtask install-hooks                # asset-policy check on every commit
copy victory.example.toml victory.toml   # then set your paths (outside the repo)
cargo test --workspace                   # needs no game data
cargo run -p victory -- config           # check your paths
```

Run the title:

```powershell
cargo build --release -p victory
target\release\victory.exe run <game dir>\<the title's exe> --execute
```

The window caption shows the framerate. Saves, settings and `crashes.log`
are kept under the data folder (default `%LOCALAPPDATA%\victory\data`), derived
data under the cache folder.

Input: XInput pads. With none connected the keyboard is a pad while the
title's window has focus:

| Keys | Pad |
|------|-----|
| W A S D / I J K L | left / right stick |
| arrows | D-pad |
| Enter, Backspace, X, Y | A, B, X, Y |
| Q / E, Z / C | shoulders, triggers |
| F / H | stick clicks |
| Esc, Tab | Menu, View |

## Commands

```
victory inspect <exe|dll> [--imports] [--exports]
victory census [paths...] [--missing] [--strict]
victory lib-exports <import.lib> [--list]
victory shader-info [paths...] [--verbose] [--disasm]
victory translate [paths...] [--validate] [--pipelines] [--list] [--jobs N]
victory run <exe> [--execute] [--unimplemented trap|zero] [--strict]
            [--console series-x|series-s] [-- <title arguments>]
victory config
```

Logging: `VICTORY_LOG=victory_loader=trace,info` (a release build logs
info and above).

## Debugging

A release build has no debugging aids. Build them in with

```powershell
cargo build --profile diag -p victory --features diagnostics   # target\diag\victory.exe
```

| Variable | Effect |
|----------|--------|
| `VICTORY_LOG=<target>=debug,...` | debug and trace output |
| `VICTORY_STACKS=20,60` | every thread's stack at those seconds |
| `VICTORY_WATCH=<rva>,...` | logs a title u32 when it changes |
| `VICTORY_KEYS=30:Enter,35:X` | presses keys at those seconds, focus or not |
| `VICTORY_CRASH_SAVE=<rva>:<len>,...` | saves title memory to the cache folder on a crash |
| `VICTORY_CAPTURE=<dir>` | saves presented frames (powers of two, or `VICTORY_CAPTURE_FRAMES=<list>`) |
| `VICTORY_DUMP_TARGETS=1` | with the two above, saves every render target of those frames |
| `VICTORY_D3D12_DEBUG=1` | host debug layer |
| `VICTORY_D3D12_GBV=1` | with the above, GPU-based validation (bad descriptor use reported, not faulted; slow) |
| `VICTORY_D3D12_DRED=1` | on a GPU failure, the allocation hit and the commands in flight |
| `VICTORY_PIPELINE_WAIT_MS=24` | reduce the per-frame wait for background pipeline creation from the default of 500 ms. A draw can be omitted until its pipeline is ready |
| `VICTORY_SKIP_PIPELINES=<hash>,...` | omit draws and dispatches, including indirect ones, whose pipeline contains a listed 16-digit shader hash |
| `VICTORY_GPU_TIMING=1` | with the above, each list of a submission run and timed on its own; slow lists logged with their slowest commands |
| `VICTORY_D3D12_WARP=1` | host device on the software adapter (slow; cannot reset the driver) |
| `VICTORY_SHADER_LOOP_LIMIT=<n>` | translated shader loops stop after `n` iterations per lane instead of 2^20 (own shader cache entries); if a lower `n` makes world frames much faster, loops hitting the limit are what makes them slow |
| `VICTORY_AUDIO_CAPTURE=<file.wav>` | records what the title plays (our process only) |
| `VICTORY_XMA_DUMP=<dir>` | saves the first 32 XMA voices' context and input |

Every build appends crashes and host GPU failures to `crashes.log` in the
title's data folder.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
