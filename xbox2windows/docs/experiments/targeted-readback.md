# Targeted GPU-to-CPU readback prototype

`tests/startup_targeted_readback.cpp` records one GPU copy into a 4 KiB range of a
256 KiB synthetic buffer, copies that range to a READBACK-heap resource, waits for the
queue fence, and compares the mapped bytes with the writer. A second full-buffer
readback checks that the other 252 KiB retain their sentinel pattern. The
`wrong-offset` control reads 512 bytes later and must differ.

This establishes the selective transfer primitive and its fence boundary. It does not
wire a writeback into title memory: the runtime should do that only after a measured
run shows a CPU read that depends on a GPU-written range whose backing cannot alias
the title pages.

Run both cases on WARP and a physical adapter:

```text
cmake --build --preset dev --target startup_targeted_readback
ctest --preset dev --no-tests=error -R '^startup_targeted_readback_' -V
```
