// Experimental (docs/startup-runtime.md): which noted descriptor heap a desktop CPU handle belongs to.
//
// Desktop CPU handles need not be addresses. A driver may hand out small tagged values whose heaps interleave
// (one heap at 0x3, the next at 0x4, both with a 0x20 increment), so a handle inside one heap's span can belong to
// another (#3563). The lookup prefers a heap the handle sits on a descriptor boundary of.
//
// Heaps are searched newest first. A released heap keeps its entry, so when the driver hands its handle range (an
// address or a tag) to a new heap, the new heap is the one the handle names.
//
// The handle alone cannot settle two cases, and the result says when either happened:
// - boundary_matches > 1: several heaps have the handle on a boundary (starts that differ by a multiple of the
//   increment, such as 0x3 and 0x23 with 0x20). The newest one is taken.
// - off_boundary: no heap has the handle on a boundary, so the newest heap whose span holds it is taken, with the
//   index rounded down. With address handles this is a handle inside a descriptor; with tagged handles it is wrong.
#pragma once

#include <cstddef>
#include <cstdint>

namespace x2w_startup {

struct DescriptorHeapSpan {
    std::uint64_t start;
    std::uint32_t increment, count;
};

struct DescriptorHeapMatch {
    static constexpr std::size_t none = static_cast<std::size_t>(-1);
    std::size_t heap = none;          // position in the searched sequence
    std::uint64_t index = 0;          // descriptor index within that heap
    std::uint32_t boundary_matches = 0;
    bool off_boundary = false;
    bool found() const noexcept { return heap != none; }
};

// span(i) gives the i-th heap's span, or returns false for a heap that cannot be matched (no shadow, say).
template<class SpanAt>
DescriptorHeapMatch match_descriptor_heap(std::size_t heap_count, std::uint64_t handle, SpanAt span) noexcept
{
    DescriptorHeapMatch match;
    std::size_t fallback = DescriptorHeapMatch::none;
    std::uint64_t fallback_index = 0;
    for (std::size_t i = heap_count; i-- > 0;) {
        DescriptorHeapSpan s{};
        if (!span(i, s) || !s.increment || handle < s.start) continue;
        const std::uint64_t offset = handle - s.start;
        if (offset / s.increment >= s.count) continue;
        if (offset % s.increment == 0) {
            if (match.boundary_matches++ == 0) {
                match.heap = i;
                match.index = offset / s.increment;
            }
        } else if (fallback == DescriptorHeapMatch::none) {
            fallback = i;
            fallback_index = offset / s.increment;
        }
    }
    if (!match.found() && fallback != DescriptorHeapMatch::none) {
        match.heap = fallback;
        match.index = fallback_index;
        match.off_boundary = true;
    }
    return match;
}

}  // namespace x2w_startup
