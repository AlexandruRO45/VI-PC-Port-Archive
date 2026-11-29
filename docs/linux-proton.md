# Running under Linux and Proton: what was found

Notes for anyone running this runtime on Linux through Proton. They come from one PC and one
branch, and are meant as pointers, not as a supported path of this repository.

- **PC:** Ryzen 7 7800X3D, Radeon RX 9070 XT 16 GB (RDNA 4), CachyOS, Mesa 26.3.1 RADV,
  Proton Experimental.
- **Profile:** Series X, ray tracing on, FSR 4 Quality 1440p to 4K.
- **Where it went:** from 0.3 fps to about 23 fps (43-45 ms a frame) in four days.
- **The code:** the `linux-belobug2` branch of
  [fsrajner/VIctory-7900XTX](https://github.com/fsrajner/VIctory-7900XTX/tree/linux-belobug2),
  built on avatarmanz's VIctory-7900XTX renderer ports. Its `docs/LINUX-PERFORMANCE.md` has
  every step with measurements; `docs/findings-proton-2.md` has what did not help.

## What costs the most under Wine, and what helped

1. **The wineserver's list of views.** The title maps its 64 KiB physical pages thousands of
   times a second. Wine walks the process's whole view list for every map and unmap (Wine bug
   60868); with ~15,000 views that was most of a busy server. Mapping the pages with the
   host's `mmap` instead (avatarmanz#440, `VICTORY_WINE_MAP`), or a wineserver that keeps the
   views in a tree, removes it.
2. **A coherence probe that always fails under Wine.** A one-time check of section-view
   coherence in renderer port 1 ran before the Wine paths and kept the port off. Skipping it
   under Wine let port 1 engage.
3. **amdgpu userptr refuses Wine's memory.** libdrm imports host memory with
   `AMDGPU_GEM_USERPTR_ANONONLY`, so vkd3d-proton's `OpenExistingHeapFromAddress` on title
   memory (memfd sections under Wine) fails, and the heap silently gets memory of its own.
   Without that flag it works, but the kernel walks every page at every submission (about
   0.9 ms per 185 MB, some 30 times a frame).
4. **The other way round: the card's heaps as the title's memory.** The runtime creates
   `CUSTOM`/`WRITE_BACK`/`L0` heaps, finds their pages in the DRM file
   (`/proc/self/maps`, `fdinfo`) and maps the same pages at the title's addresses. The title
   and the card then share one memory, as on the console, and nothing is imported or walked.
   It needs a larger GTT limit (`amdgpu.gttsize=24576 ttm.pages_limit=6291456`).
5. **The card's ray-tracing hardware.** The title's ray walkers use
   `image_bvh_intersect_ray`; emulated, they took 60-80 ms of card time a frame. Proton has
   no AMD driver extension for `IntersectBvhNode`, but the chain can be built: a dxil-spirv
   patch in vkd3d-proton turns the AGS intrinsic into an extended instruction, and a Mesa
   patch turns that into `nir_bvh64_intersect_ray_amd`. Walkers dropped to about 1 ms, frames
   from 95 to 58 ms, picture clean. The runtime side is Kyhan's AMD hardware BVH path
   (avatarmanz/VIctory-7900XTX#317) plus a switch that takes the intrinsic as present under
   Wine. The patches and a build script are in `scripts/linux/hwbvh` on that branch.
6. **Constants read where the title wrote them.** About 16 ms a frame of the submitting
   thread was waiting for the card. The cause was three small constant blocks that the card
   writes and the title's CPU writes again after sending, which the console allows. With
   the title's private GPU memory also in the card's heaps, renderer port 5
   (`VICTORY_PORT_CBV=1`) reads them in place: the waits fell to about 3 ms, and frames from
   46 to 43 ms.

## Tools

- [scripts/linux/prof](../scripts/linux/prof) (if merged): profiling without `perf` or root.
- [scripts/linux/userptr-shim](../scripts/linux/userptr-shim) (if merged): the
  `ANONONLY` finding as an `LD_PRELOAD` shim.

Reports from other cards are welcome, especially RDNA 2 and RDNA 3, which should run the same
paths but have not been tried.
