# Scope and compliance guidance

VIctory is an unofficial compatibility layer that runs an Xbox Series
title natively on Windows from files the user supplies. It is not affiliated
with, endorsed by, or sponsored by the title's developer or publisher, by
Microsoft or Xbox, or by any graphics vendor. See [interoperability and compliance
scope](INTEROPERABILITY.md) for the project's practices on interoperability,
copyright, access controls and trademarks. Neither document is legal advice.

## Scope

- The project is about **compatibility**: making the title's code run, render
  and behave correctly on a Windows PC from the user's own copy.
- It does **not** aim to circumvent DRM, anti-cheat, licensing, authentication,
  integrity checks, telemetry or platform security controls. It does not
  distribute the title, its assets, its executable, dumps, accounts or tokens.
- It does **not** provide online services, accounts, authentication,
  matchmaking, purchases, telemetry or game servers. Online console areas are
  answered as an offline console; the project does not connect to Xbox Live or
  to the title's services.
- It does **not** forge authentication tokens, credentials, entitlements or
  server-side integrity attestations. The console model it presents (Series X
  or Series S) is local compatibility metadata, not a real console and not an
  attestation.
- Do not describe or present the project as a tool for evading detection,
  preventing bans, bypassing DRM or defeating anti-cheat. Do not promise that
  an account will not be restricted.

## Terminology

Prefer accurate compatibility language:

| Prefer | Avoid |
|---|---|
| compatibility issue, console API, build identity | detection vector, stealth, evasion |
| API reimplementation, translation, high-level emulation | spoofing, bypass, crack |
| hardware/platform reporting, console profile | telemetry leak, fake console |
| runtime/loader fix | anti-cheat bypass, unlock |

Technical facts can be described precisely without framing the work as
evasion. If a change touches a console API, a build identity or a title check,
say what it does and why it is needed for compatibility.

## What the project is not

- It is not a game, a game server, an account service or an online platform.
- It is not a source of dumps, game files, torrents or "where to get it"
  links. Such requests are closed; GitHub can take the repository down over
  them.
- It is not a cheat, an input automation tool or a way to gain an advantage.
  Diagnostics features such as scripted input exist to reproduce bugs.
- It is not a DRM, anti-cheat or licence-circumvention tool.
- It is not a promise that the title is stable, playable or supported. It is a
  work in progress on specific hardware.

## Assets and rule #1

- **Nothing from the game is stored in this repository.** Everything is built
  on the user's machine from files the user supplies. This applies to the
  supported title, to other titles used for testing, and to any other
  proprietary material.
- The repository is an allowlist enforced by `cargo xtask policy`: small text
  files we wrote, build identities, per-build offsets, byte-pattern signatures
  and small interoperability constants. It rejects binaries, known binary
  signatures and long encoded runs.
- The single exception is
  `crates/victory-formats/src/bcpack-tables.bin` (about 78 KB), the constant
  tables of the BCPack format. A BCPack stream cannot be decoded without them
  and they cannot be derived. They ship by the owner's decision and are **not**
  covered by the project's licence. See
  [`asset-policy.md`](asset-policy.md).
- Derived data (caches, converted assets, prepared images, logs with game data)
  lives outside the repository, under `VICTORY_CACHE_DIR` or
  `VICTORY_DATA_DIR`. The `.victory-root` marker and
  `victory_core::ensure_outside_repo` enforce this at run time.
- Do not add third-party game assets: models, textures, shaders, audio, video,
  text, archives, screenshots, saves or extracted tables. Project artwork must
  be original; forks must use their own name and icon.
- Do not commit local runtime folders, logs, captures, vendor binaries or
  compiled title/runtime files.
- **No private or off-repository file sharing:** Contributors and maintainers
  must not use project-affiliated chats, Discord servers, or private groups to
  share, trade, or distribute game dumps, extracted assets, proprietary
  shaders, or extraction guides. Every contributor is responsible for supplying
  their own lawfully obtained copy independently for local testing.

## Vendor components

Some optional features load proprietary components that the repository does
**not** distribute. The user obtains them from the vendor:

- **AMD FidelityFX** (the PC upscaler used in Series S mode): the SDK is
  obtained from AMD's GPUOpen release. AMD's licence applies, and the user
  points the project at the SDK folder.
- Any other graphics-vendor runtime the user installs is supplied by that
  vendor under its own licence.

These components are not GPL, are not part of this repository, and are not
covered by its licence. Do not mirror them, bundle them, or bypass their
signature or hash checks.

## Online services and accounts

- The layer answers online console APIs as an **offline console**. It does not
  authenticate to Xbox Live, does not provide accounts or entitlements, and
  does not emulate matchmaking, purchases, telemetry or game servers.
- At the socket level, the layer keeps the title on loopback: outbound
  connects, DNS lookups and WinHTTP connections to anything but `localhost`
  fail, proxy auto-detection fails, and a bind to all interfaces is narrowed to
  loopback. This is a compatibility shim, not a general-purpose sandbox.
- Saves are local files under `VICTORY_DATA_DIR`; they are not a service.
- Do not use the project to access online services, and do not present it as a
  way to play online. The project cannot grant online access and does not
  handle accounts.
- The publisher's terms for the title and the law where the user lives still
  apply. The project does not authorise any violation of them.

## Access, authentication and integrity controls

- The project does not provide tools or features whose purpose is to defeat
  DRM, anti-cheat, authentication, payment or integrity controls.
- It does not decrypt content, extract keys, forge entitlements or attestations,
  or emulate a protected service.
- It changes the user's own executable **in memory** before the image is
  mapped, identified by build and guarded by a byte signature; it does not
  distribute patched binaries or modify the user's file on disk.
- It does not automate gameplay input or provide cheats. Diagnostics features
  that script input are for reproducing bugs.
- How the user obtained their copy is the user's responsibility. The project
  does not provide tools or instructions to obtain, decrypt or extract a dump,
  and does not condone circumvention of technical protection measures.

## Logs and privacy

- VIctory itself does not add telemetry or analytics and does not download
  content automatically. Optional vendor components are obtained by the user.
  Logs are local files.
- Logs can contain local paths, build identities and data read from the title.
  Redact personal paths and anything you do not want public before posting
  them. Never commit logs or paste game content.
- The layer's network shim keeps the title on loopback, but it is not a
  general-purpose sandbox. The title's behaviour beyond the APIs the layer
  intercepts is outside the scope of this document.

## Trademarks

Xbox and Microsoft are trademarks of Microsoft Corporation. AMD, Radeon,
FidelityFX and FSR are trademarks of Advanced Micro Devices, Inc. NVIDIA,
GeForce, RTX, DLSS, Reflex and Streamline are trademarks of NVIDIA
Corporation. Intel and Arc are trademarks of Intel Corporation. The supported
title's name and marks belong to its developer and publisher. They are used
only to describe compatibility (nominative use).

The project:

- does not use the title's logos, game art or other brand assets;
- uses its own project name and, if it has one, its own mark;
- is not affiliated with, endorsed by, or sponsored by Microsoft, AMD, NVIDIA,
  Intel, the title's developer or publisher, or any of their affiliates;
- asks forks to use their own name and icon and not to imply endorsement.

## Pull requests and issues

- Describe the compatibility problem and the fix. Avoid "stealth", "spoof",
  "evade", "undetectable" and "unbannable" framing.
- Maintainers may ask for wording changes before merging. This keeps the
  project's scope accurate; it is not about hiding technical details.
- Contributions that add third-party game assets, vendor binaries, game-file
  requests or DRM/anti-cheat circumvention are out of scope.
- Sign off commits under the Developer Certificate of Origin; see
  [`CONTRIBUTING.md`](../CONTRIBUTING.md). By contributing, you confirm that you
  have the right to submit the work and license it under the project's terms.

## Note

This document describes project scope and review expectations. It is not legal
advice. See [interoperability and compliance scope](INTEROPERABILITY.md) and
[`LICENSE`](../LICENSE).
