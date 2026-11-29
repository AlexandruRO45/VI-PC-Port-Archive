# amdgpu userptr shim (Linux, Proton)

A finding and a small `LD_PRELOAD` tool for anyone running the runtime under Proton on an AMD
card with RADV.

## What it shows

vkd3d-proton opens a heap on existing memory (`OpenExistingHeapFromAddress`) by importing it
with `VK_EXT_external_memory_host`, which RADV turns into an amdgpu userptr buffer. libdrm's
`amdgpu_create_bo_from_user_mem` always asks for `AMDGPU_GEM_USERPTR_ANONONLY`, so the kernel
refuses any memory that is a file mapping. Wine keeps sections, and so the title's physical
pages and every alias of them, in memfds. The import fails, and vkd3d-proton silently gives the
heap memory of its own: the card reads zeros where the title's bytes should be.

The shim clears only that flag in only that ioctl (`DRM_AMDGPU_GEM_USERPTR`). The kernel then
pins and mirrors the shmem pages as it does anonymous ones, and every view of the section sees
what the card writes.

## What it costs

The kernel walks every page of a userptr buffer again at every submission that lists it
(`hmm_range_fault`): 0.9 ms for 185 MB in 2 MiB pages, 2.4 ms in 4 KiB pages, some 30 times a
frame. So it is a proof that the import can work, not a fast path. A faster way round, measured
on the `linux-belobug2` branch of fsrajner/VIctory-7900XTX: the runtime makes heaps of the
card's in system memory (`CUSTOM`, `WRITE_BACK`, `L0`) and maps the same pages at the title's
addresses, so nothing is imported and nothing is walked (see `docs/LINUX-PERFORMANCE.md`
there).

## Build and use

```sh
cc -O2 -shared -fPIC -o libvictory_userptr_shim.so userptr_shim.c
LD_PRELOAD=$PWD/libvictory_userptr_shim.so <your launcher>
```

- `VICTORY_USERPTR_SHIM_LOG=1` (or `2`: every call) logs the imports it changed;
  `VICTORY_USERPTR_SHIM_LOG_FILE=<file>` writes them to a file.
- `VICTORY_USERPTR_SHIM_THP=1` makes the range 2 MiB pages where the kernel allows it.
- umu-run clears `LD_PRELOAD` when `XDG_CURRENT_DESKTOP`/`XDG_SESSION_DESKTOP` say
  `gamescope`; unset them for the launch if you use gamescope.
