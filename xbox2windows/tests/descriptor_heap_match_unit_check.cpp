// Portable C++17 unit and header-mutation tests for
// x2w_startup::match_descriptor_heap
// (src/startup_stubs/descriptor_heap_match.h, Refs #1149).
//
// The header says which noted descriptor heap a desktop CPU
// handle belongs to. Handles need not be addresses: a driver
// may hand out small tagged values whose heaps interleave, so
// a handle inside one heap's span can belong to another, and
// the lookup prefers a heap the handle sits on a descriptor
// boundary of. Heaps are searched newest first; a released
// heap keeps its entry, so a new heap at the same handle range
// is the one the handle names. It needs no device, no loader
// and no title data: every case below is pure integer
// arithmetic over in-memory spans, so it compiles and runs
// with any C++17 compiler. No temporary files are used. The
// span callback is a functor, not a lambda, and every constant
// the cases share is static constexpr, so no lambda-capture
// constant rule can bite under MSVC.
//
// Usage: descriptor_heap_match_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a
// WILL_FAIL mutation control fails loudly instead of passing
// silently.
#include "startup_stubs/descriptor_heap_match.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using x2w_startup::DescriptorHeapMatch;
using x2w_startup::DescriptorHeapSpan;

int g_failures = 0;

static constexpr std::size_t kNone = DescriptorHeapMatch::none;

// One heap the span callback may report, or refuse to report.
// When present is false the callback writes absent_span (a
// span that would match the handle) and returns false, so a
// lookup that ignores the return value is caught: it must not
// match a heap with no shadow.
struct FakeHeap {
    DescriptorHeapSpan span;
    bool present;
    DescriptorHeapSpan absent_span;
};

FakeHeap heap(u64 start, u32 increment, u32 count)
{
    return FakeHeap{{start, increment, count}, true, DescriptorHeapSpan{}};
}

FakeHeap absent_heap(u64 start, u32 increment, u32 count)
{
    return FakeHeap{DescriptorHeapSpan{}, false, DescriptorHeapSpan{start, increment, count}};
}

// The span callback for match_descriptor_heap: a functor, not
// a lambda, holding a pointer to caller-owned heaps and an
// optional call counter.
struct SpanSource {
    const FakeHeap* heaps;
    std::size_t count;
    int* calls;

    bool operator()(std::size_t i, DescriptorHeapSpan& s) const
    {
        if (calls != nullptr) ++*calls;
        if (i >= count) return false;
        const FakeHeap& h = heaps[i];
        if (!h.present) {
            s = h.absent_span;
            return false;
        }
        s = h.span;
        return true;
    }
};

DescriptorHeapMatch lookup_count(std::size_t heap_count, const std::vector<FakeHeap>& heaps,
                                 u64 handle, int* calls = nullptr)
{
    const SpanSource source{heaps.data(), heaps.size(), calls};
    return x2w_startup::match_descriptor_heap(heap_count, handle, source);
}

DescriptorHeapMatch lookup(const std::vector<FakeHeap>& heaps, u64 handle, int* calls = nullptr)
{
    return lookup_count(heaps.size(), heaps, handle, calls);
}

void expect_match(const char* name, const DescriptorHeapMatch& got, std::size_t heap, u64 index,
                  u32 boundary_matches, bool off_boundary, const char* what)
{
    const bool want_found = heap != kNone;
    if (got.heap != heap || got.index != index || got.boundary_matches != boundary_matches ||
        got.off_boundary != off_boundary || got.found() != want_found) {
        std::fprintf(stderr,
                     "FAIL: %s: %s: got heap %lld index %llu boundary_matches %u off_boundary %d "
                     "found %d, expected heap %lld index %llu boundary_matches %u off_boundary %d "
                     "found %d\n",
                     name, what, got.found() ? static_cast<long long>(got.heap) : -1LL,
                     static_cast<unsigned long long>(got.index), got.boundary_matches,
                     static_cast<int>(got.off_boundary), static_cast<int>(got.found()),
                     want_found ? static_cast<long long>(heap) : -1LL,
                     static_cast<unsigned long long>(index), boundary_matches,
                     static_cast<int>(off_boundary), static_cast<int>(want_found));
        ++g_failures;
    }
}

void expect_none(const char* name, const DescriptorHeapMatch& got, const char* what)
{
    expect_match(name, got, kNone, 0, 0, false, what);
}

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

// ---------------------------------------------------------- empty_count

bool empty_count()
{
    const char* name = "empty_count";
    // No heaps at all: nothing matches, and the span callback
    // is never invoked.
    int calls = 0;
    expect_none(name, lookup(std::vector<FakeHeap>{}, 0x1000, &calls),
                "an empty heap list to match nothing");
    expect_true(name, calls == 0, "an empty heap list never to invoke span");
    expect_none(name, lookup(std::vector<FakeHeap>{}, 0, &calls), "handle 0 to match nothing");
    // heap_count == 0 governs even when a heap that would
    // match is supplied: the loop never runs.
    const std::vector<FakeHeap> one{heap(0x1000, 32, 4)};
    calls = 0;
    expect_none(name, lookup_count(0, one, 0x1000, &calls),
                "heap_count 0 to match nothing despite a matching heap");
    expect_true(name, calls == 0, "heap_count 0 never to invoke span");
    expect_none(name, lookup_count(0, one, 0, &calls), "heap_count 0, handle 0, to match nothing");
    // heap_count truncates the search: with count 1 only heap
    // 0 is searched, so a handle naming heap 1 is unmatched,
    // and with count 2 it is matched.
    const std::vector<FakeHeap> two{heap(0x1000, 32, 4), heap(0x2000, 32, 4)};
    expect_none(name, lookup_count(1, two, 0x2000),
                "heap_count 1 to skip heap 1");
    expect_match(name, lookup_count(2, two, 0x2000), 1, 0, 1, false,
                 "heap_count 2 to match heap 1");
    expect_match(name, lookup_count(1, two, 0x1020), 0, 1, 1, false,
                 "heap_count 1 to match heap 0");
    return true;
}

// ------------------------------------------------------------ span_false

bool span_false()
{
    const char* name = "span_false";
    // A heap whose span callback returns false is never
    // matched, even though the span it would have reported
    // sits exactly on the handle.
    expect_none(name, lookup(std::vector<FakeHeap>{absent_heap(0x1000, 32, 4)}, 0x1000),
                "a heap with no span to match nothing at its start");
    expect_none(name, lookup(std::vector<FakeHeap>{absent_heap(0x1000, 32, 4)}, 0x1010),
                "a heap with no span to match nothing off its boundary");
    // The newest heap has no span, so the older heap that does
    // is the one the handle names, with one boundary match.
    expect_match(name,
                 lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4), absent_heap(0x1000, 32, 4)},
                        0x1000),
                 0, 0, 1, false, "a span-less newest heap to defer to the older heap");
    // The oldest heap has no span, so the newer heap that does
    // is the one the handle names; the absent span must not
    // add a second boundary match.
    expect_match(name,
                 lookup(std::vector<FakeHeap>{absent_heap(0x1000, 32, 4), heap(0x1000, 32, 4)},
                        0x1020),
                 1, 1, 1, false, "a span-less oldest heap not to add a boundary match");
    // Two span-less heaps match nothing at all.
    expect_none(name,
                lookup(std::vector<FakeHeap>{absent_heap(0x1000, 32, 4),
                                             absent_heap(0x2000, 32, 4)},
                       0x2000),
                "two heaps with no span to match nothing");
    return true;
}

// --------------------------------------------------------- zero_increment

bool zero_increment()
{
    const char* name = "zero_increment";
    // A zero increment never matches (and never divides), at
    // its start or inside its span.
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 0, 4)}, 0x1000),
                "increment 0 at the heap start to match nothing");
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 0, 4)}, 0x1010),
                "increment 0 inside the span to match nothing");
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 0, 4)}, 0),
                "increment 0 with handle 0 to match nothing");
    // A zero-increment heap is skipped and a valid heap at the
    // same start still matches.
    expect_match(name,
                 lookup(std::vector<FakeHeap>{heap(0x1000, 0, 4), heap(0x1000, 32, 4)}, 0x1020),
                 1, 1, 1, false, "a zero-increment heap to defer to a valid heap");
    expect_match(name,
                 lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4), heap(0x1000, 0, 4)}, 0x1020),
                 0, 1, 1, false, "a zero-increment newest heap to defer to the older heap");
    // Increment 1 is the smallest valid increment: every
    // handle is on a boundary.
    expect_match(name, lookup(std::vector<FakeHeap>{heap(0x1000, 1, 4)}, 0x1003), 0, 3, 1,
                 false, "increment 1, handle start + 3, to match index 3");
    return true;
}

// ----------------------------------------------------- handle_below_start

bool handle_below_start()
{
    const char* name = "handle_below_start";
    // A handle below the heap start matches nothing, even one
    // below it or zero.
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4)}, 0xfff),
                "handle one below the start to match nothing");
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4)}, 0),
                "handle 0 below the start to match nothing");
    // A handle below the newest heap still matches an older
    // heap whose span holds it.
    expect_match(name,
                 lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4), heap(0x2000, 32, 4)}, 0x1020),
                 0, 1, 1, false, "a handle below the newest heap to match the older heap");
    // A handle below the newest heap and past the older heap
    // matches nothing, even though the unsigned difference to
    // the older start would land on a record.
    expect_none(name,
                lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4), heap(0x2000, 32, 4)}, 0x1fff),
                "a handle below the newest heap and past the older heap to match nothing");
    return true;
}

// ---------------------------------------------------------- count_boundary

bool count_boundary()
{
    const char* name = "count_boundary";
    // offset / increment == count - 1 is the last descriptor
    // and matches; == count is past the heap and does not.
    const std::vector<FakeHeap> four{heap(0x1000, 32, 4)};
    expect_match(name, lookup(four, 0x1060), 0, 3, 1, false,
                 "offset / increment == count - 1 to match index 3");
    expect_none(name, lookup(four, 0x1080), "offset / increment == count to match nothing");
    expect_none(name, lookup(four, 0x10a0), "offset / increment == count + 1 to match nothing");
    expect_match(name, lookup(four, 0x1000), 0, 0, 1, false,
                 "offset / increment == 0 to match index 0");
    // A one-descriptor heap matches only its start.
    const std::vector<FakeHeap> one{heap(0x1000, 32, 1)};
    expect_match(name, lookup(one, 0x1000), 0, 0, 1, false,
                 "count 1 at the start to match index 0");
    expect_none(name, lookup(one, 0x1020), "count 1 one increment past the start to match nothing");
    // A zero-count heap matches nothing, not even its start:
    // offset / increment == 0 is already >= count.
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 32, 0)}, 0x1000),
                "count 0 at the start to match nothing");
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 32, 0)}, 0x1020),
                "count 0 past the start to match nothing");
    return true;
}

// ------------------------------------------------- exact_newest_boundary

bool exact_newest_boundary()
{
    const char* name = "exact_newest_boundary";
    // Tagged handles: three heaps at 0x3, 0x4 and 0x5,
    // increment 0x20, two descriptors each. Each span holds
    // the start of the next heap, so only the descriptor
    // boundary says which heap a handle names.
    const std::vector<FakeHeap> tagged{heap(0x3, 0x20, 2), heap(0x4, 0x20, 2),
                                       heap(0x5, 0x20, 2)};
    expect_match(name, lookup(tagged, 0x3), 0, 0, 1, false, "tagged heap 0 slot 0");
    expect_match(name, lookup(tagged, 0x4), 1, 0, 1, false, "tagged heap 1 slot 0");
    expect_match(name, lookup(tagged, 0x5), 2, 0, 1, false, "tagged heap 2 slot 0");
    expect_match(name, lookup(tagged, 0x24), 1, 1, 1, false, "tagged heap 1 slot 1");
    expect_match(name, lookup(tagged, 0x25), 2, 1, 1, false, "tagged heap 2 slot 1");
    expect_none(name, lookup(tagged, 0x45), "tagged handle past every heap to match nothing");
    // The limit: a fourth heap at 0x23 puts its slot 0 on heap
    // 0's slot 1 boundary. The handle cannot tell them apart;
    // the newest heap is taken and the ambiguity is reported.
    std::vector<FakeHeap> ambiguous = tagged;
    ambiguous.push_back(heap(0x23, 0x20, 2));
    expect_match(name, lookup(ambiguous, 0x23), 3, 0, 2, false,
                 "a shared boundary to take the newest heap with boundary_matches 2");
    // A released heap keeps its entry. A new heap at the same
    // tag is the one the handle names, and the shared boundary
    // is reported.
    const std::vector<FakeHeap> reused{heap(0x3, 0x20, 2), heap(0x4, 0x20, 2),
                                       heap(0x3, 0x20, 4)};
    expect_match(name, lookup(reused, 0x3), 2, 0, 2, false,
                 "a reused tag slot 0 to take the newest heap with boundary_matches 2");
    expect_match(name, lookup(reused, 0x63), 2, 3, 1, false, "a reused tag slot 3");
    const std::vector<FakeHeap> reused_address{heap(0x10000, 32, 4), heap(0x10000, 32, 4)};
    expect_match(name, lookup(reused_address, 0x10020), 1, 1, 2, false,
                 "a reused address to take the newest heap with boundary_matches 2");
    return true;
}

// --------------------------------------------------- off_boundary_newest

bool off_boundary_newest()
{
    const char* name = "off_boundary_newest";
    // No heap has the handle on a boundary: the newest heap
    // whose span holds it is taken, index rounded down, and
    // the miss is reported.
    const std::vector<FakeHeap> tagged{heap(0x3, 0x20, 2), heap(0x4, 0x20, 2),
                                       heap(0x5, 0x20, 2)};
    expect_match(name, lookup(tagged, 0x26), 2, 1, 0, true,
                 "tagged handle off every boundary to take the newest heap, off boundary");
    // Address handles: a handle inside a descriptor takes the
    // containing heap, index rounded down.
    const std::vector<FakeHeap> addresses{heap(0x10000, 32, 4), heap(0x20000, 32, 8)};
    expect_match(name, lookup(addresses, 0x20030), 1, 1, 0, true,
                 "address inside a descriptor to take its heap, off boundary");
    expect_match(name, lookup(addresses, 0x10060), 0, 3, 1, false,
                 "address heap 0 slot 3 to be an exact hit, not a fallback");
    // Two overlapping spans both hold the handle off a
    // boundary: the newest one wins, not the older one.
    const std::vector<FakeHeap> overlapping{heap(0x1000, 32, 4), heap(0x1010, 32, 4)};
    expect_match(name, lookup(overlapping, 0x1028), 1, 0, 0, true,
                 "an off-boundary handle in two spans to take the newest heap");
    // Only the older heap holds the handle: it is the
    // fallback, even though it is not the newest heap.
    expect_match(name, lookup(addresses, 0x10010), 0, 0, 0, true,
                 "an off-boundary handle in only the older heap to take that heap");
    return true;
}

// ---------------------------------------------- boundary_beats_fallback

bool boundary_beats_fallback()
{
    const char* name = "boundary_beats_fallback";
    // The newest heap holds the handle off a boundary, but an
    // older heap has it exactly on a boundary: the boundary
    // wins, even though the fallback was seen first in the
    // newest-first search.
    const std::vector<FakeHeap> heaps{heap(0x10000, 32, 4), heap(0x10010, 32, 4)};
    expect_match(name, lookup(heaps, 0x10040), 0, 2, 1, false,
                 "an older exact boundary to beat a newer off-boundary fallback");
    const std::vector<FakeHeap> tagged{heap(0x1000, 32, 4), heap(0x1008, 32, 4)};
    expect_match(name, lookup(tagged, 0x1040), 0, 2, 1, false,
                 "a tagged older exact boundary to beat a newer off-boundary fallback");
    // The fallback is only used when no boundary matches at
    // all: the same heaps off every boundary take the newest.
    expect_match(name, lookup(heaps, 0x10051), 1, 2, 0, true,
                 "the same heaps off every boundary to take the newest fallback");
    return true;
}

// ---------------------------------------------------------- large_uint64

bool large_uint64()
{
    const char* name = "large_uint64";
    // A heap near the top of the address space: 64-bit
    // offsets, increments and counts, with no wrapping.
    static constexpr u64 kStart = 0xfffffffffffffF00ULL;
    const std::vector<FakeHeap> top{heap(kStart, 0x40, 3)};
    expect_match(name, lookup(top, kStart), 0, 0, 1, false, "top-of-address heap start");
    expect_match(name, lookup(top, kStart + 0x80), 0, 2, 1, false,
                 "top-of-address heap last descriptor");
    expect_none(name, lookup(top, kStart + 0xc0),
                "top-of-address heap one increment past the last descriptor");
    expect_match(name, lookup(top, kStart + 0x41), 0, 1, 0, true,
                 "top-of-address heap off-boundary handle to round down");
    expect_none(name, lookup(top, kStart - 1), "a handle one below a top heap to match nothing");
    expect_none(name, lookup(top, UINT64_MAX), "UINT64_MAX past a top heap to match nothing");
    // A 32-bit increment at a large start: the second
    // descriptor is one increment on, one past it is off a
    // boundary, and two increments on is past the heap.
    static constexpr u64 kBigStart = 0x1000000000000000ULL;
    static constexpr u32 kBigIncrement = 0x10000000U;
    const std::vector<FakeHeap> big{heap(kBigStart, kBigIncrement, 2)};
    expect_match(name, lookup(big, kBigStart + kBigIncrement), 0, 1, 1, false,
                 "a large increment, second descriptor");
    expect_match(name, lookup(big, kBigStart + kBigIncrement + 1), 0, 1, 0, true,
                 "a large increment, one past the second descriptor, to round down");
    expect_none(name, lookup(big, kBigStart + 2ULL * kBigIncrement),
                "a large increment, two increments on, to match nothing");
    // UINT64_MAX as a start: only that exact handle matches.
    const std::vector<FakeHeap> max_start{heap(UINT64_MAX, 1, 1)};
    expect_match(name, lookup(max_start, UINT64_MAX), 0, 0, 1, false,
                 "a heap starting at UINT64_MAX to match only that handle");
    expect_none(name, lookup(max_start, UINT64_MAX - 1),
                "a handle below a UINT64_MAX heap to match nothing");
    return true;
}

// ------------------------------------------------------------- found_none

bool found_none()
{
    const char* name = "found_none";
    // The default match is none: heap is the none sentinel,
    // found() is false, and the other fields are zero.
    const DescriptorHeapMatch def{};
    expect_true(name, def.heap == kNone, "the default match to have heap none");
    expect_true(name, !def.found(), "the default match to report found() false");
    expect_true(name, def.index == 0 && def.boundary_matches == 0 && !def.off_boundary,
                "the default match to have zero index, boundary_matches and off_boundary");
    expect_true(name, kNone == static_cast<std::size_t>(-1),
                "none to be the SIZE_MAX sentinel");
    // A lookup that matches nothing reports none the same way.
    expect_none(name, lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4)}, 0x1080),
                "a handle past the heap to report none");
    // A lookup that matches heap 0 reports found() true: heap
    // 0 is a real heap, not none.
    const DescriptorHeapMatch hit = lookup(std::vector<FakeHeap>{heap(0x1000, 32, 4)}, 0x1000);
    expect_true(name, hit.found() && hit.heap == 0, "a heap 0 hit to report found() true");
    expect_match(name, hit, 0, 0, 1, false, "a heap 0 hit to be heap 0 index 0");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"empty_count", empty_count},
    {"span_false", span_false},
    {"zero_increment", zero_increment},
    {"handle_below_start", handle_below_start},
    {"count_boundary", count_boundary},
    {"exact_newest_boundary", exact_newest_boundary},
    {"off_boundary_newest", off_boundary_newest},
    {"boundary_beats_fallback", boundary_beats_fallback},
    {"large_uint64", large_uint64},
    {"found_none", found_none},
};

}  // namespace

int main(int argc, char** argv)
{
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: descriptor_heap_match_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: descriptor_heap_match_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: descriptor_heap_match_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: descriptor_heap_match_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
