# Census preparation receipt

Base revision: `adfc0d945` (`origin/main` after the final read-only fetch).

Content commit: `97c36b42` (`tooling: census Mesh86 and pixel refusals`).

## Commands run

```powershell
git fetch origin --prune
gh issue view 3703 -R R0Y00/Xbox2Windows --json number,title,state,url,body
gh issue view 3814 -R R0Y00/Xbox2Windows --json number,title,state,url,body
gh pr view 3918 -R R0Y00/Xbox2Windows --json number,title,state,mergedAt,mergeCommit,url,body
gh pr list -R R0Y00/Xbox2Windows --state all --search '#3814 in:body' --limit 80
Get-ChildItem out\startup\shader_cache -File -Filter 'req_*.m86'
Get-ChildItem out\startup\shader_cache -File -Filter 'req_*.ps86'
cmake --preset dev
cmake --build --preset dev --target compile_dxil -- -j 6
pwsh -NoProfile -File tools\startup\mesh86_pixel_census.ps1 ... -Limit 1 ...
python -B tests\startup_refusal_census_check.py
python -B tests\docs_links_check.py
git diff --check
```

## Result

- `origin/main` was inspected at `adfc0d945`; the relevant pixel merge #3918 is at `353503b0b`.
- The local private cache contains 17,930 `.m86` and 17,930 `.ps86` request files. It has no single-run
  manifest, so this is an availability check rather than a comparable census.
- The before revision `9dfe168a0` and the current revision `adfc0d945` were configured with the Windows x64
  toolchain. Both `compile_dxil` targets built successfully.
- The wrapper's one-request smoke test exercised both stage compilers, `mesh86_translate.py` and
  `refusal_census.py`. It wrote `mesh=1 translated`, `pixel=1 refused` and `pair=1 refused`, with zero unknown
  entries, in its local `summary.tsv`; this is a command-path check, not a corpus result. The pixel report
  classified the entry as `mesh86-pixel`.
- `tests/startup_refusal_census_check.py` passed all 11 tests. The synthetic paired-cache tests cover distinct
  `compute`, `graphics` and `mesh86-pixel` stages, zero-weight keys, one-side-only keys, translated outcomes
  and first-refusal transitions. The request-only negative control checks that a missing `.fail` without an
  output remains `(unknown / no result evidence)`. Partial Mesh86 pairs without the ready manifest and complete
  expected stages are also unknown; a complete pair is translated.
- `tests/docs_links_check.py` passed with 281 Markdown files and 1,005 links. `git diff --check` was clean.
- The last published counts remain 548/6,436 pixel stages at `9dfe168a0` and 2,063/6,685 mesh programs at
  `368a045df`. They are cited evidence, not new results from this branch.

## Limits

- No honest full before/after corpus count is claimed on `adfc0d945`.
- The 6,436-stage capture and its 24-key scene subset were not available as an immutable manifest.
- The local `.fail` files had been rewritten by later translator runs and cannot identify the original first
  refusal set.
- The locally installed DXC is 1.8.2502.11, while #3918 recorded DXC 1.9.2602.17.
- No corpus files, shader containers, raw logs, keys from the private capture, or SDK files are tracked.
- The smoke test does not establish a stage pass rate. A real census still requires the paired single-run
  capture and key manifest described in [the report](report.md).
