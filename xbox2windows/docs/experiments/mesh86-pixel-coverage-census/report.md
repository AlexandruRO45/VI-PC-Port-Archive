# Mesh86 and pixel coverage census status

Date: 3 December 2026

Current public `main` at the time of this note: `adfc0d945` (`startup: opt-in snapshot of an untracked
indirect index range`). The last published pixel board was measured at `9dfe168a0`; the last published mesh
board was measured at `368a045df`.

## Result

This change does not claim a new before/after count on integrated `main`. The available local
`X2W_SHADER_CACHE` has 17,930 distinct `.m86` requests and the same number of `.ps86` requests, but it has no
manifest tying those files to one capture. Its `.fail` files are mutable translation results, not an immutable
census. Consequently, the exact 6,436-stage set and the 24 scene pipeline keys described in #3814 cannot be
reconstructed from the repository. Publishing a count from that mixed cache would not reproduce the issue's
measurement.

The count above is an inventory check only. No request key, shader container, raw diagnostic or stand-in log is
included in this document.

## Published evidence

The following are published measurements from the issues, not measurements made by this change:

| Revision | Scope | Result | Source |
|---|---|---|---|
| `9dfe168a0` | pixel stages | 548 of 6,436 stages translate | [#3814](https://github.com/R0Y00/Xbox2Windows/issues/3814) |
| `368a045df` | Mesh86 programs | 2,063 of 6,685 programs translate | [#3703](https://github.com/R0Y00/Xbox2Windows/issues/3703) |

At the `9dfe168a0` pixel census, all 24 pixel partners of the selected Mesh86 draws stopped at the first refusal
`unsupported wave64 scalar mask operation`, which was item L2. #3918 implemented that form and is merged at
`353503b0b`. Its own PR states that the census delta was not measured. There is no open pull request in this
search that duplicates the already-merged L2 work.

The first refusal after the merged L2 change is therefore unknown for the full corpus. It needs the new census
before any instruction shape is claimed as the next task. A single key's post-change refusal is not sufficient
evidence for that proposal.

## Required capture

A defensible rerun needs one immutable request set from a single run:

- all `req_<16-digit key>.m86`, `.ps86`, `.root` and `.stream86` files;
- the complete stand-in stderr log for that run;
- a key manifest for the small scene subset when comparing the 24 pipelines;
- the exact before and after commits and an independently built `compile_dxil.exe` for each;
- the DXC directory and version used by both builds.

The capture and logs stay outside the repository or below its gitignored `out/` directory. The checksum of the
request files is the capture identity; do not use the current `.fail` files for that purpose.

## Reproduction

[The README](README.md) gives the exact commands. It runs the existing `mesh86_translate.py` and
`refusal_census.py` tools against separate mesh and pixel staging caches, writes reports below `out/`, and makes
no network calls or repository writes. `refusal_census.py` now recognizes a `.ps86`-only cache as
`mesh86-pixel`, prints request/refused/translated/unknown totals per stage and compares the first-refusal
outcome of two paired caches key by key. A standalone stage needs its non-empty `<key>.cso`. A paired cache
requires the ready `<key>.mesh86.txt` and every stage expected by `mesh86_translate.pending_keys`. A request
without `.fail` or complete output is reported as `(unknown / no result evidence)`.

## Limits

- The local cache is not a clean single-run capture and is not tracked.
- No normalized source-built request is sufficient to stand in for the captured scene corpus.
- The local Windows SDK DXC is 1.8.2502.11. The merged pixel tests record DXC 1.9.2602.17, so a rerun should use
  the compiler version recorded by that run.
- This change measures no full stage corpus on integrated `main` and proposes no follow-up refusal task. The
  comparison must use two request caches taken from the same capture.
