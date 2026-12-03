// Line and heap-type check for the GPU-to-CPU census. No D3D12 device.
//
//   startup_gpu_to_cpu_line_check
//   startup_gpu_to_cpu_line_check --mutate readback
//
// The mutated run treats a DEFAULT heap as READBACK. The real check does not, so that run fails.
#include "startup_stubs/gpu_to_cpu_counters.h"

#include <cstdio>
#include <cstring>

namespace {
int failures = 0;

void check(bool ok, const char* what)
{
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main(int argc, char** argv)
{
    const bool mutate = argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "readback") == 0;
    if (argc != 1 && !mutate) {
        std::puts("usage: startup_gpu_to_cpu_line_check [--mutate readback]");
        return 2;
    }

    using x2w_startup::GpuToCpuCounts;
    using x2w_startup::gpu_to_cpu_heap_default;
    using x2w_startup::gpu_to_cpu_heap_readback;
    using x2w_startup::gpu_to_cpu_heap_upload;

    const int heaps[] = {gpu_to_cpu_heap_default, gpu_to_cpu_heap_upload, gpu_to_cpu_heap_readback, 4, 0};
    for (int heap : heaps) {
        const bool got = x2w_startup::gpu_to_cpu_map_is_readback(heap);
        // The mutant counts every non-zero heap as readback, so DEFAULT is attributed to map_readback.
        const bool expect = mutate ? heap != 0 : heap == gpu_to_cpu_heap_readback;
        if (got != expect) {
            std::printf("FAIL: misattribute heap %d readback=%d expected=%d\n", heap, got ? 1 : 0, expect ? 1 : 0);
            ++failures;
        }
    }

    GpuToCpuCounts counts{};
    counts.map_readback = 2;
    counts.copy_dest_title = 3;
    counts.resolve_dest_title = 1;
    counts.dest_title_refusals = 4;
    counts.dest_title_query_refusals = 2;
    char line[320];
    x2w_startup::gpu_to_cpu_line(counts, line, sizeof(line));
    const char* expect =
        "x2w-d3d12 gpu-to-cpu: map_readback 2, copy_dest_title 3, resolve_dest_title 1, dest_title_refusals 4, "
        "dest_title_query_refusals 2";
    check(std::strcmp(line, expect) == 0, "census line");
    if (std::strcmp(line, expect) != 0) std::printf("line: %s\n", line);

    GpuToCpuCounts zeros{};
    x2w_startup::gpu_to_cpu_line(zeros, line, sizeof(line));
    check(std::strcmp(line, "x2w-d3d12 gpu-to-cpu: map_readback 0, copy_dest_title 0, resolve_dest_title 0, "
                            "dest_title_refusals 0, dest_title_query_refusals 0") == 0,
          "zero line");

    char tiny[1] = {'X'};
    x2w_startup::gpu_to_cpu_line(counts, tiny, 1);
    check(tiny[0] == 0, "truncated line stays terminated");
    x2w_startup::gpu_to_cpu_line(counts, nullptr, 0);

    if (failures) {
        std::printf("FAIL: %d check(s)\n", failures);
        return 1;
    }
    std::puts("PASS");
    return 0;
}
