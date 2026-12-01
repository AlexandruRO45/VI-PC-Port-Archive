// Checks src/startup_stubs/descriptor_heap_match.h without a device: which noted heap a desktop CPU handle names
// when handles are small tagged values whose heap spans interleave (#3563), as a GTX 1060 driver hands out, and
// when they are addresses, as WARP hands out. The mutated runs are the negative controls: --mutate first-contains
// takes the first heap whose span holds the handle (the lookup before #3563), and --mutate oldest-first searches
// the heaps in the order they were noted, so a released heap shadows a new one at the same handle.
#include "startup_stubs/descriptor_heap_match.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using x2w_startup::DescriptorHeapMatch;
using x2w_startup::DescriptorHeapSpan;

enum class Mutation { none, first_contains, oldest_first };
Mutation mutation = Mutation::none;
int failures = 0;

DescriptorHeapMatch lookup(const std::vector<DescriptorHeapSpan>& heaps, std::uint64_t handle)
{
    if (mutation == Mutation::none)
        return x2w_startup::match_descriptor_heap(heaps.size(), handle, [&](std::size_t i, DescriptorHeapSpan& s) {
            s = heaps[i];
            return true;
        });
    if (mutation == Mutation::oldest_first) {
        // The same lookup over the heaps in reverse, so the oldest heap is searched first.
        const std::size_t n = heaps.size();
        DescriptorHeapMatch m = x2w_startup::match_descriptor_heap(n, handle, [&](std::size_t i, DescriptorHeapSpan& s) {
            s = heaps[n - 1 - i];
            return true;
        });
        if (m.found()) m.heap = n - 1 - m.heap;
        return m;
    }
    DescriptorHeapMatch m;
    for (std::size_t i = 0; i < heaps.size(); ++i) {
        const DescriptorHeapSpan& s = heaps[i];
        if (handle < s.start || handle >= s.start + std::uint64_t{s.count} * s.increment) continue;
        m.heap = i;
        m.index = (handle - s.start) / s.increment;
        break;
    }
    return m;
}

void expect(const char* name, const std::vector<DescriptorHeapSpan>& heaps, std::uint64_t handle, std::size_t heap,
            std::uint64_t index, std::uint32_t boundary_matches, bool off_boundary)
{
    const DescriptorHeapMatch m = lookup(heaps, handle);
    const bool want_found = heap != DescriptorHeapMatch::none;
    bool ok = m.heap == heap && (!want_found || m.index == index);
    if (mutation == Mutation::none) ok = ok && m.boundary_matches == boundary_matches && m.off_boundary == off_boundary;
    if (!ok) {
        std::printf("FAIL %s: handle 0x%llx gave heap %lld index %llu (boundary matches %u%s), expected heap %lld index %llu\n",
                    name, static_cast<unsigned long long>(handle), m.found() ? static_cast<long long>(m.heap) : -1LL,
                    static_cast<unsigned long long>(m.index), m.boundary_matches, m.off_boundary ? ", off boundary" : "",
                    want_found ? static_cast<long long>(heap) : -1LL, static_cast<unsigned long long>(index));
        ++failures;
    }
}

constexpr std::size_t none = DescriptorHeapMatch::none;

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0) {
        if (std::strcmp(argv[2], "first-contains") == 0) mutation = Mutation::first_contains;
        else if (std::strcmp(argv[2], "oldest-first") == 0) mutation = Mutation::oldest_first;
        else {
            std::printf("unknown mutation %s\n", argv[2]);
            return 2;
        }
    } else if (argc != 1) {
        std::printf("usage: %s [--mutate first-contains|oldest-first]\n", argv[0]);
        return 2;
    }

    // Tagged handles: three heaps at 0x3, 0x4 and 0x5, increment 0x20, two descriptors each. Each span holds the
    // start of the next heap, so only the descriptor boundary says which heap a handle names.
    const std::vector<DescriptorHeapSpan> tagged{{0x3, 0x20, 2}, {0x4, 0x20, 2}, {0x5, 0x20, 2}};
    expect("tagged heap 0 slot 0", tagged, 0x3, 0, 0, 1, false);
    expect("tagged heap 1 slot 0", tagged, 0x4, 1, 0, 1, false);
    expect("tagged heap 2 slot 0", tagged, 0x5, 2, 0, 1, false);
    expect("tagged heap 1 slot 1", tagged, 0x24, 1, 1, 1, false);
    expect("tagged heap 2 slot 1", tagged, 0x25, 2, 1, 1, false);
    expect("tagged past every heap", tagged, 0x45, none, 0, 0, false);

    // The limit: a fourth heap at 0x23 puts its slot 0 on heap 0's slot 1 boundary. The handle cannot tell them
    // apart; the newest heap is taken and the ambiguity is reported.
    std::vector<DescriptorHeapSpan> ambiguous = tagged;
    ambiguous.push_back({0x23, 0x20, 2});
    expect("tagged shared boundary", ambiguous, 0x23, 3, 0, 2, false);

    // No heap has the handle on a boundary: the newest containing heap, index rounded down, reported.
    expect("tagged off every boundary", tagged, 0x26, 2, 1, 0, true);

    // Address handles: spans do not overlap, so the containing heap is the answer, on or off a boundary.
    const std::vector<DescriptorHeapSpan> addresses{{0x10000, 32, 4}, {0x20000, 32, 8}};
    expect("address heap 0 slot 3", addresses, 0x10060, 0, 3, 1, false);
    expect("address heap 1 slot 7", addresses, 0x200e0, 1, 7, 1, false);
    expect("address inside a descriptor", addresses, 0x20030, 1, 1, 0, true);
    expect("address past heap 0", addresses, 0x10080, none, 0, 0, false);

    // A released heap keeps its entry. A new heap at the same tag or address is the one the handle names.
    const std::vector<DescriptorHeapSpan> reused{{0x3, 0x20, 2}, {0x4, 0x20, 2}, {0x3, 0x20, 4}};
    expect("reused tag", reused, 0x63, 2, 3, 1, false);
    expect("reused tag slot 0", reused, 0x3, 2, 0, 2, false);
    const std::vector<DescriptorHeapSpan> reused_address{{0x10000, 32, 4}, {0x10000, 32, 4}};
    expect("reused address", reused_address, 0x10020, 1, 1, 2, false);

    // A zero increment never matches (and never divides).
    expect("zero increment", {{0x3, 0, 2}}, 0x3, none, 0, 0, false);

    if (failures) {
        std::printf("descriptor heap match: %d failed\n", failures);
        return 1;
    }
    std::printf("descriptor heap match: all cases passed\n");
    return 0;
}
