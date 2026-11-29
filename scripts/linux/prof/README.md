# Profiling the runtime under Proton without perf or root

Small tools for finding where the runtime, Wine and the kernel spend their time when the
title runs under Proton, on a desktop where `perf` is not installed and there is no sudo.
`kernel.perf_event_paranoid=2` (the usual default) still allows user-space sampling of your
own processes, which is all these need.

| Tool | What it does |
|---|---|
| `sampler.c` | Samples every thread of a pid with `perf_event_open` (task clock, user only, fixed period) and prints `tid ip` lines. Build: `cc -O2 -o sampler sampler.c`. Usage: `sampler <pid> <seconds> [hz=499] > samples.txt`. Ring buffers are 8 pages: larger ones run out of `RLIMIT_MEMLOCK` past ~50 threads. |
| `analyze.py` | Groups the samples by module (`/proc/<pid>/maps` saved beside them) and symbolizes `victory.exe` by its PDB (`llvm-readobj`, `llvm-symbolizer`). |
| `pesym.py` | Symbolizes PE images by their exports: the title image, `vcruntime140`, Wine's PE DLLs. |
| `unixsym.py` | Symbolizes ELF objects: libc, Wine's `ntdll.so`, `wineserver`. Pressure-vessel's `/run/host/` paths are mapped back to `/`. |
| `statsnap.sh`, `statdiff.py` | Per-thread user and system time between two snapshots of `/proc/<pid>/task/*/stat`. |
| `offcpu.py` | Thread states and `wchan` at ~50 Hz: where threads wait (futex, ntsync, the wineserver, page faults). |

A typical round, with the world on screen:

```sh
pid=$(pgrep -f 'victory.exe' | head -1)
cat /proc/$pid/maps > maps.txt
./statsnap.sh $pid > before.txt
./sampler $pid 20 > samples.txt & ./offcpu.py $pid 20 offcpu.txt; wait
./statsnap.sh $pid > after.txt
./statdiff.py before.txt after.txt
./analyze.py samples.txt maps.txt <path>/victory.exe 60
```

Sample the wineserver the same way (`pgrep wineserver`) to see server-side costs.

What these found on one PC (RX 9070 XT, Proton Experimental) is written up on the
`linux-belobug2` branch of fsrajner/VIctory-7900XTX (`docs/findings-proton-2.md`): for
example the wineserver's list of views walked at every map and unmap (Wine bug 60868), and
the kernel walking every userptr page at every submission.
