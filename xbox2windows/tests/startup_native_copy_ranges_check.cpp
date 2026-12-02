// Portable C++17 unit and differential-fuzz test for
// x2w_startup::NativeCopyRanges (src/startup_stubs/native_copy_ranges.h,
// Refs #1149).
//
// The header is a union of disjoint half-open offsets in one placement
// (add / cpu_write / coverage), used by the native recording path
// (src/startup_stubs/native_recording.h). It needs no device, no graphics
// API and no title data: every case below is pure arithmetic over
// std::uint64_t offsets, so it compiles and runs with any C++17 compiler.
//
// Usage: startup_native_copy_ranges_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero, so
// a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/native_copy_ranges.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {

using Ranges = x2w_startup::NativeCopyRanges;
using Coverage = x2w_startup::CopyCoverage;
using Span = Ranges::Span;
using U64 = std::uint64_t;

constexpr U64 kMax = (std::numeric_limits<U64>::max)();

int g_failures = 0;

const char* coverage_name(Coverage c)
{
    switch (c) {
        case Coverage::none: return "none";
        case Coverage::partial: return "partial";
        case Coverage::full: return "full";
    }
    return "?";
}

void print_spans(const std::vector<Span>& spans)
{
    std::fprintf(stderr, "[");
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (i != 0) std::fprintf(stderr, ", ");
        std::fprintf(stderr, "[%llu, %llu)", static_cast<unsigned long long>(spans[i].begin),
                     static_cast<unsigned long long>(spans[i].end));
    }
    std::fprintf(stderr, "]");
}

// The span list must be sorted, non-empty, and strictly non-touching:
// touching spans would have been coalesced by add().
void check_invariants(const char* name, const Ranges& ranges)
{
    const std::vector<Span>& spans = ranges.spans;
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].begin >= spans[i].end) {
            std::fprintf(stderr, "FAIL: %s: span %zu is empty or inverted: [%llu, %llu)\n", name, i,
                         static_cast<unsigned long long>(spans[i].begin),
                         static_cast<unsigned long long>(spans[i].end));
            ++g_failures;
        }
        if (i != 0 && spans[i - 1].end >= spans[i].begin) {
            std::fprintf(stderr, "FAIL: %s: spans %zu and %zu overlap or touch: [%llu, %llu) and [%llu, %llu)\n",
                         name, i - 1, i, static_cast<unsigned long long>(spans[i - 1].begin),
                         static_cast<unsigned long long>(spans[i - 1].end),
                         static_cast<unsigned long long>(spans[i].begin),
                         static_cast<unsigned long long>(spans[i].end));
            ++g_failures;
        }
    }
}

void expect_spans(const char* name, const Ranges& ranges, std::vector<Span> expected)
{
    check_invariants(name, ranges);
    const std::vector<Span>& got = ranges.spans;
    if (got.size() != expected.size()) {
        std::fprintf(stderr, "FAIL: %s: expected %zu span(s), got %zu: ", name, expected.size(), got.size());
        print_spans(got);
        std::fprintf(stderr, ", expected ");
        print_spans(expected);
        std::fprintf(stderr, "\n");
        ++g_failures;
        return;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i].begin != expected[i].begin || got[i].end != expected[i].end) {
            std::fprintf(stderr, "FAIL: %s: span %zu is [%llu, %llu), expected [%llu, %llu)\n", name, i,
                         static_cast<unsigned long long>(got[i].begin),
                         static_cast<unsigned long long>(got[i].end),
                         static_cast<unsigned long long>(expected[i].begin),
                         static_cast<unsigned long long>(expected[i].end));
            ++g_failures;
        }
    }
}

void expect_coverage(const char* name, const Ranges& ranges, U64 begin, U64 end, Coverage expected)
{
    const Coverage got = ranges.coverage(begin, end);
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: coverage([%llu, %llu)) returned %s, expected %s\n", name,
                     static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end),
                     coverage_name(got), coverage_name(expected));
        ++g_failures;
    }
}

bool empty_and_inverted()
{
    const char* name = "empty_and_inverted";
    Ranges fresh;
    fresh.add(5, 5);
    fresh.add(10, 5);
    fresh.add(0, 0);
    fresh.cpu_write(5, 5);
    fresh.cpu_write(10, 5);
    expect_spans(name, fresh, {});
    expect_coverage(name, fresh, 7, 7, Coverage::none);
    expect_coverage(name, fresh, 10, 5, Coverage::none);

    Ranges ranges;
    ranges.add(0, 10);
    ranges.add(5, 5);
    ranges.add(10, 10);
    ranges.add(20, 10);
    ranges.cpu_write(5, 5);
    ranges.cpu_write(30, 20);
    ranges.cpu_write(10, 0);
    expect_spans(name, ranges, {{0, 10}});
    expect_coverage(name, ranges, 5, 5, Coverage::none);
    expect_coverage(name, ranges, 10, 5, Coverage::none);
    expect_coverage(name, ranges, 0, 0, Coverage::none);
    expect_coverage(name, ranges, 10, 10, Coverage::none);
    return true;
}

bool adjacent_coalesce()
{
    const char* name = "adjacent_coalesce";
    Ranges forward;
    forward.add(0, 10);
    forward.add(10, 20);
    expect_spans(name, forward, {{0, 20}});

    Ranges reverse;
    reverse.add(10, 20);
    reverse.add(0, 10);
    expect_spans(name, reverse, {{0, 20}});

    Ranges chain;
    chain.add(0, 10);
    chain.add(20, 30);
    chain.add(10, 20);
    expect_spans(name, chain, {{0, 30}});

    Ranges empty_touch;
    empty_touch.add(0, 5);
    empty_touch.add(5, 5);
    expect_spans(name, empty_touch, {{0, 5}});
    empty_touch.add(5, 10);
    expect_spans(name, empty_touch, {{0, 10}});
    return true;
}

bool bridge_multi_spans()
{
    const char* name = "bridge_multi_spans";
    Ranges ranges;
    ranges.add(0, 5);
    ranges.add(10, 15);
    ranges.add(20, 25);
    expect_spans(name, ranges, {{0, 5}, {10, 15}, {20, 25}});
    ranges.add(5, 20);
    expect_spans(name, ranges, {{0, 25}});

    Ranges reverse;
    reverse.add(20, 25);
    reverse.add(10, 15);
    reverse.add(0, 5);
    reverse.add(5, 20);
    expect_spans(name, reverse, {{0, 25}});

    Ranges extend;
    extend.add(0, 5);
    extend.add(10, 15);
    extend.add(5, 12);
    expect_spans(name, extend, {{0, 15}});

    Ranges overshoot;
    overshoot.add(0, 5);
    overshoot.add(10, 15);
    overshoot.add(20, 25);
    overshoot.add(4, 26);
    expect_spans(name, overshoot, {{0, 26}});
    return true;
}

bool split_middle()
{
    const char* name = "split_middle";
    Ranges middle;
    middle.add(10, 40);
    middle.cpu_write(20, 30);
    expect_spans(name, middle, {{10, 20}, {30, 40}});

    Ranges multi;
    multi.add(0, 10);
    multi.add(20, 30);
    multi.cpu_write(5, 25);
    expect_spans(name, multi, {{0, 5}, {25, 30}});

    Ranges exact;
    exact.add(0, 10);
    exact.cpu_write(0, 10);
    expect_spans(name, exact, {});

    Ranges left_trim;
    left_trim.add(10, 40);
    left_trim.cpu_write(10, 20);
    expect_spans(name, left_trim, {{20, 40}});

    Ranges right_trim;
    right_trim.add(10, 40);
    right_trim.cpu_write(30, 40);
    expect_spans(name, right_trim, {{10, 30}});

    Ranges outside;
    outside.add(10, 20);
    outside.cpu_write(30, 40);
    outside.cpu_write(0, 5);
    expect_spans(name, outside, {{10, 20}});

    Ranges cover_many;
    cover_many.add(0, 5);
    cover_many.add(10, 15);
    cover_many.add(20, 25);
    cover_many.cpu_write(4, 21);
    expect_spans(name, cover_many, {{0, 4}, {21, 25}});

    Ranges split_twice;
    split_twice.add(0, 100);
    split_twice.cpu_write(10, 20);
    split_twice.cpu_write(30, 40);
    expect_spans(name, split_twice, {{0, 10}, {20, 30}, {40, 100}});

    // A write starting before a span and ending inside it left-trims the
    // span to where the write ends. A write ending exactly at the trimmed
    // span's begin, or starting exactly at its end, only touches it and
    // is a no-op.
    Ranges left_overhang;
    left_overhang.add(10, 20);
    left_overhang.cpu_write(5, 15);
    expect_spans(name, left_overhang, {{15, 20}});
    left_overhang.cpu_write(0, 15);
    left_overhang.cpu_write(20, 30);
    expect_spans(name, left_overhang, {{15, 20}});

    // A write ending before a later span begins never visits that span:
    // the loop stops at the first span beginning at or after the write
    // end, so [40, 50) is untouched.
    Ranges early_stop;
    early_stop.add(0, 10);
    early_stop.add(20, 30);
    early_stop.add(40, 50);
    early_stop.cpu_write(0, 35);
    expect_spans(name, early_stop, {{40, 50}});

    // Near UINT64_MAX: two touching spans coalesce to the top in both
    // insertion orders, a middle clear splits the merged span, and
    // empty or inverted adds at the top are no-ops (no wraparound).
    Ranges top;
    top.add(kMax - 32, kMax - 16);
    top.add(kMax - 16, kMax);
    expect_spans(name, top, {{kMax - 32, kMax}});

    Ranges top_reverse;
    top_reverse.add(kMax - 16, kMax);
    top_reverse.add(kMax - 32, kMax - 16);
    expect_spans(name, top_reverse, {{kMax - 32, kMax}});

    Ranges top_split;
    top_split.add(kMax - 32, kMax);
    top_split.cpu_write(kMax - 24, kMax - 8);
    expect_spans(name, top_split, {{kMax - 32, kMax - 24}, {kMax - 8, kMax}});

    Ranges top_empty;
    top_empty.add(kMax - 16, kMax);
    top_empty.add(kMax, kMax);
    top_empty.add(kMax, kMax - 1);
    expect_spans(name, top_empty, {{kMax - 16, kMax}});
    return true;
}

bool boundary_coverage()
{
    const char* name = "boundary_coverage";
    Ranges ranges;
    ranges.add(0, 10);
    ranges.add(20, 30);
    expect_coverage(name, ranges, 0, 10, Coverage::full);
    expect_coverage(name, ranges, 0, 5, Coverage::full);
    expect_coverage(name, ranges, 5, 10, Coverage::full);
    expect_coverage(name, ranges, 9, 10, Coverage::full);
    expect_coverage(name, ranges, 0, 11, Coverage::partial);
    expect_coverage(name, ranges, 5, 25, Coverage::partial);
    expect_coverage(name, ranges, 15, 25, Coverage::partial);
    expect_coverage(name, ranges, 20, 30, Coverage::full);
    expect_coverage(name, ranges, 25, 30, Coverage::full);
    expect_coverage(name, ranges, 29, 30, Coverage::full);
    expect_coverage(name, ranges, 20, 31, Coverage::partial);
    // A query starting right at a prior span's end sees only the gap.
    expect_coverage(name, ranges, 10, 20, Coverage::none);
    expect_coverage(name, ranges, 10, 15, Coverage::none);
    expect_coverage(name, ranges, 30, 40, Coverage::none);
    expect_coverage(name, ranges, 40, 50, Coverage::none);

    Ranges top;
    top.add(kMax - 16, kMax);
    expect_coverage(name, top, kMax - 16, kMax, Coverage::full);
    expect_coverage(name, top, kMax - 8, kMax, Coverage::full);
    expect_coverage(name, top, kMax - 16, kMax - 1, Coverage::full);
    expect_coverage(name, top, kMax - 17, kMax, Coverage::partial);
    expect_coverage(name, top, kMax - 17, kMax - 15, Coverage::partial);
    expect_coverage(name, top, kMax - 1, kMax, Coverage::full);
    expect_coverage(name, top, kMax, kMax, Coverage::none);
    expect_coverage(name, top, 0, 1, Coverage::none);

    Ranges mixed;
    mixed.add(0, 10);
    mixed.add(kMax - 16, kMax);
    expect_coverage(name, mixed, 0, 10, Coverage::full);
    expect_coverage(name, mixed, kMax - 16, kMax, Coverage::full);
    expect_coverage(name, mixed, 10, kMax - 16, Coverage::none);
    return true;
}

// Independent reference model for diff_fuzz: naive sort-and-merge for add,
// rebuild-by-subtraction for cpu_write, and a direct overlap test for
// coverage. It shares no code with the header under test.
struct Model {
    std::vector<Span> spans;

    void add(U64 begin, U64 end)
    {
        if (begin >= end) return;
        spans.push_back({begin, end});
        std::sort(spans.begin(), spans.end(),
                  [](const Span& a, const Span& b) { return a.begin < b.begin; });
        std::vector<Span> merged;
        for (const Span& row : spans) {
            if (!merged.empty() && row.begin <= merged.back().end) {
                if (row.end > merged.back().end) merged.back().end = row.end;
            } else {
                merged.push_back(row);
            }
        }
        spans = merged;
    }

    void cpu_write(U64 begin, U64 end)
    {
        if (begin >= end) return;
        std::vector<Span> kept;
        for (const Span& row : spans) {
            if (row.end <= begin || row.begin >= end) {
                kept.push_back(row);
            } else if (row.begin < begin && row.end > end) {
                kept.push_back({row.begin, begin});
                kept.push_back({end, row.end});
            } else if (row.begin < begin) {
                kept.push_back({row.begin, begin});
            } else if (row.end > end) {
                kept.push_back({end, row.end});
            }
        }
        spans = kept;
    }

    Coverage coverage(U64 begin, U64 end) const
    {
        if (begin >= end) return Coverage::none;
        bool overlaps = false;
        for (const Span& row : spans) {
            if (row.begin <= begin && end <= row.end) return Coverage::full;
            if (row.begin < end && begin < row.end) overlaps = true;
        }
        return overlaps ? Coverage::partial : Coverage::none;
    }
};

// Deterministic splitmix64 PRNG: fixed seed, no host entropy, so the fuzz
// run is identical on every host and every run.
struct Prng {
    U64 state = 0x9E3779B97F4A7C15ULL;
    U64 next()
    {
        U64 z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

U64 fuzz_coord(Prng& prng)
{
    const U64 r = prng.next();
    switch (r % 5) {
        case 0: return r % 64;
        case 1: return (U64{1} << (r % 32)) + (r % 16);
        case 2: return U64{1} << (32 + (r % 31));
        case 3: return kMax - (r % 64);
        default: return (r % 1024) * 7;
    }
}

void fuzz_check_spans(const char* name, const Ranges& ranges, const Model& model)
{
    check_invariants(name, ranges);
    const std::vector<Span>& got = ranges.spans;
    if (got.size() != model.spans.size()) {
        std::fprintf(stderr, "FAIL: %s: fuzz span count %zu, model %zu\n", name, got.size(),
                     model.spans.size());
        ++g_failures;
        return;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i].begin != model.spans[i].begin || got[i].end != model.spans[i].end) {
            std::fprintf(stderr, "FAIL: %s: fuzz span %zu is [%llu, %llu), model [%llu, %llu)\n", name, i,
                         static_cast<unsigned long long>(got[i].begin),
                         static_cast<unsigned long long>(got[i].end),
                         static_cast<unsigned long long>(model.spans[i].begin),
                         static_cast<unsigned long long>(model.spans[i].end));
            ++g_failures;
        }
    }
}

void fuzz_check_coverage(const char* name, const Ranges& ranges, const Model& model, U64 begin, U64 end)
{
    const Coverage got = ranges.coverage(begin, end);
    const Coverage expected = model.coverage(begin, end);
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: fuzz coverage([%llu, %llu)) returned %s, model %s\n", name,
                     static_cast<unsigned long long>(begin), static_cast<unsigned long long>(end),
                     coverage_name(got), coverage_name(expected));
        ++g_failures;
    }
}

bool diff_fuzz()
{
    const char* name = "diff_fuzz";
    constexpr int kSteps = 1500;
    Prng prng;
    Ranges ranges;
    Model model;
    for (int step = 0; step < kSteps; ++step) {
        const U64 op = prng.next() % 3;
        U64 a = fuzz_coord(prng);
        U64 b = fuzz_coord(prng);
        // Mostly a valid range (sorted, non-empty); sometimes the raw
        // order, so empty and inverted inputs are exercised too.
        if (prng.next() % 5 != 0) {
            if (a > b) std::swap(a, b);
            if (a == b) {
                if (a == kMax) {
                    a = kMax - 1;
                } else {
                    b = a + 1;
                }
            }
        }
        if (op == 0) {
            ranges.add(a, b);
            model.add(a, b);
            fuzz_check_spans(name, ranges, model);
        } else if (op == 1) {
            ranges.cpu_write(a, b);
            model.cpu_write(a, b);
            fuzz_check_spans(name, ranges, model);
        } else {
            fuzz_check_coverage(name, ranges, model, a, b);
        }
        // Sample coverage after every mutating step as well.
        if (op != 2) {
            const U64 qa = fuzz_coord(prng);
            const U64 qb = fuzz_coord(prng);
            fuzz_check_coverage(name, ranges, model, qa < qb ? qa : qb, qa < qb ? qb : qa);
        }
        if (g_failures != 0) return false;
    }
    std::printf("PASS: diff_fuzz: %d steps, %zu final span(s)\n", kSteps, ranges.spans.size());
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"empty_and_inverted", empty_and_inverted},
    {"adjacent_coalesce", adjacent_coalesce},
    {"bridge_multi_spans", bridge_multi_spans},
    {"split_middle", split_middle},
    {"boundary_coverage", boundary_coverage},
    {"diff_fuzz", diff_fuzz},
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
        std::fprintf(stderr, "FAIL: usage: startup_native_copy_ranges_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: startup_native_copy_ranges %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: startup_native_copy_ranges: %d failure(s) in %d case(s)\n", g_failures,
                     ran);
        return 1;
    }
    std::printf("PASS: startup_native_copy_ranges: %d/%d cases passed\n", ran, ran);
    return 0;
}
