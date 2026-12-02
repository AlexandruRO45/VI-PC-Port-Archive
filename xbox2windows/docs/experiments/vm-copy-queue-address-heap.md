# vm_copy_queue section heaps opened from the mapped address (#2234)

`SectionPage::init` in
[`tests/vm_copy_queue_check.cpp`](../../tests/vm_copy_queue_check.cpp)
opened each 64 KiB section heap with
`ID3D12Device3::OpenExistingHeapFromFileMapping` on the section handle.
`OpenExistingHeapFromFileMapping` can leave the section committed after the
process exits (#2234), so the two `SectionPage` heaps now open with
`ID3D12Device3::OpenExistingHeapFromAddress` on the mapped CPU view
(`canonical`), mirroring #2393 / `7092683a` in
[`tests/vm_translation_check.cpp`](../../tests/vm_translation_check.cpp)
(`SectionBuffer::open`).

## What changed

- `SectionPage::init` maps the section with `FILE_MAP_ALL_ACCESS` instead
  of `FILE_MAP_WRITE`, so the view the heap opens on is the same view the
  test writes its patterns through.
- The heap opens on `canonical`:
  `device->OpenExistingHeapFromAddress(canonical, IID_PPV_ARGS(&heap))`.
  There are no `OpenExistingHeapFromFileMapping` calls left in
  `tests/vm_copy_queue_check.cpp`.
- Nothing else in the lifetime changed. The section is still created
  pagefile-backed with `PAGE_READWRITE` at `tile_bytes`
  (`D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES`, 64 KiB), the placed staging
  buffer still has `D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER`, and the
  error returns are unchanged: a null section or view returns
  `HRESULT_FROM_WIN32(GetLastError())`, and a failed open returns its
  `HRESULT`. The destructor still releases `staging`, then `heap`, before
  it unmaps `canonical` and closes `section`, so the heap is gone before
  the view it was opened on disappears. The section handle stays alive
  because `SectionWindow::init` remaps it with `MapViewOfFile3`.
- The other cases in the same binary are untouched: `run()` (COPY queue),
  `raw_srv()` and `raw_uav()` use committed resources, and all four CTest
  families (`vm_copy_queue_*`, `vm_page_provenance_*`, `vm_raw_srv_*`,
  `vm_raw_uav_*`) are still registered in `CMakeLists.txt` and dispatched
  by `main()`.

## Checks

[`tests/vm_copy_queue_heap_check.py`](../../tests/vm_copy_queue_heap_check.py)
audits the source text with no device: the `SectionPage` contract (map
access, open call and argument, map-then-open-then-place order, teardown
order, cross-adapter flag, error returns, section creation and its reuse
by `SectionWindow`), this note, and the four CTest families. It also runs
a mutation audit of 8 targeted source mutations, each killed with its
exact expected error message.

Run the Linux checks with:

```text
/tmp/pe-env/bin/python -B tests/vm_copy_queue_heap_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py
```

D3D12 execution awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^vm_(copy_queue|page_provenance|raw_srv|raw_uav)_(warp|hardware)$' -V
```
