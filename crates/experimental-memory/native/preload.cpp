#include "preload.h"

extern "C" uint64_t fox_preload_limit(uint32_t depth, uint32_t host_pressure,
    uint32_t gpu_room, uint32_t urgent)
{
    constexpr uint64_t mib = 1ull << 20;
    if (host_pressure || !gpu_room) {
        return urgent ? 16 * mib : 0;
    }
    if (depth >= 64) {
        return urgent ? 48 * mib : 24 * mib;
    }
    return 96 * mib;
}
