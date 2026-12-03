#pragma once

// GPU-to-CPU census snapshot (#3676 item f). Counts only: a Map on a READBACK heap, forwarded
// copies and resolves whose destination has title memory, all refused copy or resolve calls whose
// destination has title memory, and the subset of those refusals where ResolveQueryData rejects
// title memory specifically. No D3D12 types, so a host without the Windows SDK can compile the
// line and the heap-type check.

#include <cstddef>
#include <cstdio>

namespace x2w_startup {

// D3D12_HEAP_TYPE. d3d12_xs_device.cpp static_asserts these against the SDK enum.
constexpr int gpu_to_cpu_heap_default = 1;
constexpr int gpu_to_cpu_heap_upload = 2;
constexpr int gpu_to_cpu_heap_readback = 3;

struct GpuToCpuCounts {
    long long map_readback = 0;
    long long copy_dest_title = 0;
    long long resolve_dest_title = 0;
    long long dest_title_refusals = 0;
    long long dest_title_query_refusals = 0;
};

inline bool gpu_to_cpu_map_is_readback(int heap_type)
{
    return heap_type == gpu_to_cpu_heap_readback;
}

// dest_title_refusals counts every refused copy or resolve whose destination has title memory.
// dest_title_query_refusals is the subset refused because ResolveQueryData cannot write title memory.
inline void gpu_to_cpu_line(const GpuToCpuCounts& counts, char* out, std::size_t size)
{
    if (!out || size == 0) return;
    const int wrote = std::snprintf(
        out, size,
        "x2w-d3d12 gpu-to-cpu: map_readback %lld, copy_dest_title %lld, resolve_dest_title %lld, "
        "dest_title_refusals %lld, dest_title_query_refusals %lld",
        counts.map_readback, counts.copy_dest_title, counts.resolve_dest_title, counts.dest_title_refusals,
        counts.dest_title_query_refusals);
    if (wrote < 0) out[0] = 0;
}

}  // namespace x2w_startup
