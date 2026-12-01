#pragma once
#include <cstdint>

struct DiagnosticSpan {
    std::uint64_t base = 0, size = 0, distance = (std::uint64_t{64} << 20) + 1;
    void consider(std::uint64_t address, std::uint64_t candidate, std::uint64_t bytes) {
        if (!candidate || !bytes) return;
        const auto delta = address >= candidate ? address - candidate : candidate - address;
        const auto gap = address >= candidate && delta < bytes ? 0 :
                         address >= candidate ? delta - bytes + 1 : delta;
        if (gap <= (std::uint64_t{64} << 20) && gap < distance) {
            base = candidate; size = bytes; distance = gap;
        }
    }
};
