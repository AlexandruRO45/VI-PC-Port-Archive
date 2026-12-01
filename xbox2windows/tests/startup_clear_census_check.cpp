// Portable C++17 device-free unit test for x2w_startup::clear_size_class
// and x2w_startup::ClearCensus (src/startup_stubs/clear_census.h,
// Refs #1149).
//
// The header is the per-frame clear census behind the render clear log
// (the startup device code): size classes round a dimension
// up to a power of two, and the census dedups clears by shape, counts
// repeats, caps at 128 shapes, and reports either the periodic delta
// (only_if_changed) or the full shutdown report. It needs no device, no
// graphics API and no title data, so it compiles and runs with any C++17
// compiler.
//
// Usage: startup_clear_census_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero, so
// a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/clear_census.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using Census = x2w_startup::ClearCensus;
using Key = x2w_startup::ClearKey;
using Kind = x2w_startup::ClearKind;

constexpr std::uint64_t kMax = (std::numeric_limits<std::uint64_t>::max)();

int g_failures = 0;

struct Sink {
    std::vector<std::string> lines;
    void operator()(const char* line) { lines.emplace_back(line); }
};

std::vector<std::string> report(Census& census, bool only_if_changed)
{
    Sink sink;
    census.report([&sink](const char* line) { sink(line); }, only_if_changed);
    return sink.lines;
}

Key make_key(Kind kind, unsigned format, unsigned dimension, unsigned width, unsigned height,
             unsigned depth, std::uint32_t b0 = 0, std::uint32_t b1 = 0, std::uint32_t b2 = 0,
             std::uint32_t b3 = 0)
{
    Key key{kind, format, dimension, width, height, depth,
            std::array<std::uint32_t, 4>{b0, b1, b2, b3}};
    return key;
}

// The exact entry line format pinned by the header:
// "x2w-render clear <kind> fmt=%u dim=%u size_log2=%ux%ux%u
//  value_bits=%08x,%08x,%08x,%08x calls=%llu first_seen_frame=%ld".
// This copy of the format string is the pin: if the header changes its
// wording, order, or spelling, the expected lines below no longer match.
std::string format_entry(const Key& key, unsigned long long calls, long frame)
{
    const char* names[] = {"rtv", "dsv", "uav_uint", "uav_float"};
    char line[256];
    std::snprintf(line, sizeof(line),
                  "x2w-render clear %s fmt=%u dim=%u size_log2=%ux%ux%u "
                  "value_bits=%08x,%08x,%08x,%08x calls=%llu first_seen_frame=%ld",
                  names[static_cast<unsigned>(key.kind)], key.format, key.dimension, key.width_class,
                  key.height_class, key.depth_class, key.bits[0], key.bits[1], key.bits[2], key.bits[3],
                  calls, frame);
    return line;
}

std::string format_header(unsigned long long total, unsigned shapes, unsigned long long overflow)
{
    char line[256];
    std::snprintf(line, sizeof(line), "x2w-render clear census: total %llu; shapes %u (overflow calls %llu)",
                  total, shapes, overflow);
    return line;
}

void expect_lines(const char* name, const std::vector<std::string>& got,
                  const std::vector<std::string>& expected)
{
    if (got.size() != expected.size()) {
        std::fprintf(stderr, "FAIL: %s: expected %zu line(s), got %zu:\n", name, expected.size(),
                     got.size());
        for (const std::string& line : got) std::fprintf(stderr, "  got: %s\n", line.c_str());
        for (const std::string& line : expected)
            std::fprintf(stderr, "  expected: %s\n", line.c_str());
        ++g_failures;
        return;
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != expected[i]) {
            std::fprintf(stderr, "FAIL: %s: line %zu is '%s', expected '%s'\n", name, i,
                         got[i].c_str(), expected[i].c_str());
            ++g_failures;
        }
    }
}

void expect_no_lines(const char* name, const std::vector<std::string>& got)
{
    if (!got.empty()) {
        std::fprintf(stderr, "FAIL: %s: expected no lines, got %zu:\n", name, got.size());
        for (const std::string& line : got) std::fprintf(stderr, "  got: %s\n", line.c_str());
        ++g_failures;
    }
}

bool size_class_bounds()
{
    const char* name = "size_class_bounds";
    // clear_size_class rounds up to a power of two and reports its
    // exponent: 0 and 1 are class 0, and class n covers (2^(n-1), 2^n].
    const struct {
        std::uint64_t size;
        unsigned expected;
    } kTable[] = {
        {0, 0}, {1, 0}, {2, 1}, {3, 2}, {4, 2}, {5, 3}, {6, 3}, {7, 3}, {8, 3}, {9, 4},
        {16, 4}, {17, 5}, {65535, 16}, {65536, 16}, {65537, 17},
        {std::uint64_t{1} << 63, 63}, {(std::uint64_t{1} << 63) + 1, 64}, {kMax, 64},
    };
    for (const auto& row : kTable) {
        const unsigned got = x2w_startup::clear_size_class(row.size);
        if (got != row.expected) {
            std::fprintf(stderr, "FAIL: %s: clear_size_class(%llu) returned %u, expected %u\n", name,
                         static_cast<unsigned long long>(row.size), got, row.expected);
            ++g_failures;
        }
    }
    return true;
}

bool dedup_and_fields()
{
    const char* name = "dedup_and_fields";

    // All four kinds are distinct shapes, even with identical fields.
    {
        Census census;
        const Key base = make_key(Kind::rtv, 28, 2, 10, 9, 0);
        census.note(make_key(Kind::rtv, 28, 2, 10, 9, 0), 1);
        census.note(make_key(Kind::dsv, 28, 2, 10, 9, 0), 2);
        census.note(make_key(Kind::uav_uint, 28, 2, 10, 9, 0), 3);
        census.note(make_key(Kind::uav_float, 28, 2, 10, 9, 0), 4);
        (void)base;
        expect_lines(name, report(census, false),
                     {format_header(4, 4, 0), format_entry(make_key(Kind::rtv, 28, 2, 10, 9, 0), 1, 1),
                      format_entry(make_key(Kind::dsv, 28, 2, 10, 9, 0), 1, 2),
                      format_entry(make_key(Kind::uav_uint, 28, 2, 10, 9, 0), 1, 3),
                      format_entry(make_key(Kind::uav_float, 28, 2, 10, 9, 0), 1, 4)});
    }

    // A repeated key keeps its first-seen frame and counts the repeats.
    {
        Census census;
        const Key key = make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc,
                                 0xddeeff00);
        census.note(key, 10);
        census.note(key, 20);
        census.note(key, 30);
        expect_lines(name, report(census, false),
                     {format_header(3, 1, 0),
                      "x2w-render clear rtv fmt=28 dim=2 size_log2=10x9x0 "
                      "value_bits=11223344,55667788,99aabbcc,ddeeff00 calls=3 first_seen_frame=10"});
    }

    // Any single differing ClearKey field makes a distinct entry: kind,
    // format, dimension, each size class, and each word of bits.
    {
        Census census;
        const Key base = make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc,
                                  0xddeeff00);
        const Key variants[] = {
            base,
            make_key(Kind::dsv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 29, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 28, 3, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 28, 2, 11, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 28, 2, 10, 8, 0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 28, 2, 10, 9, 1, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223345, 0x55667788, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667789, 0x99aabbcc, 0xddeeff00),
            make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcd, 0xddeeff00),
            make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff01),
        };
        for (const Key& key : variants) census.note(key, 7);
        std::vector<std::string> expected{format_header(11, 11, 0)};
        for (const Key& key : variants) expected.push_back(format_entry(key, 1, 7));
        expect_lines(name, report(census, false), expected);
    }
    return true;
}

bool capacity_overflow()
{
    const char* name = "capacity_overflow";
    Census census;
    // 128 distinct shapes (one per format value) fill the census exactly.
    for (unsigned i = 0; i < 128; ++i) census.note(make_key(Kind::rtv, i, 2, 0, 0, 0), i);
    {
        std::vector<std::string> got = report(census, false);
        if (got.size() != 129 || got[0] != format_header(128, 128, 0)) {
            std::fprintf(stderr, "FAIL: %s: at capacity expected header '%s' plus 128 lines, got %zu "
                         "lines, first '%s'\n", name, format_header(128, 128, 0).c_str(), got.size(),
                         got.empty() ? "" : got[0].c_str());
            ++g_failures;
        } else {
            if (got[1] != format_entry(make_key(Kind::rtv, 0, 2, 0, 0, 0), 1, 0)) {
                std::fprintf(stderr, "FAIL: %s: first shape line is '%s'\n", name, got[1].c_str());
                ++g_failures;
            }
            if (got[128] != format_entry(make_key(Kind::rtv, 127, 2, 0, 0, 0), 1, 127)) {
                std::fprintf(stderr, "FAIL: %s: last shape line is '%s'\n", name, got[128].c_str());
                ++g_failures;
            }
        }
    }

    // Shapes 129 and 130 are counted as overflow and stored nowhere: the
    // census stays capped at 128 shapes and no earlier shape is lost.
    census.note(make_key(Kind::rtv, 128, 2, 0, 0, 0), 200);
    census.note(make_key(Kind::rtv, 129, 2, 0, 0, 0), 201);
    {
        std::vector<std::string> got = report(census, false);
        if (got.size() != 129 || got[0] != format_header(130, 128, 2)) {
            std::fprintf(stderr, "FAIL: %s: past capacity expected header '%s' plus 128 lines, got %zu "
                         "lines, first '%s'\n", name, format_header(130, 128, 2).c_str(), got.size(),
                         got.empty() ? "" : got[0].c_str());
            ++g_failures;
        }
        for (const std::string& line : got) {
            if (line.find("fmt=128 ") != std::string::npos ||
                line.find("fmt=129 ") != std::string::npos) {
                std::fprintf(stderr, "FAIL: %s: overflow shape leaked into the report: '%s'\n", name,
                             line.c_str());
                ++g_failures;
            }
        }
        if (got.size() == 129 &&
            got[128] != format_entry(make_key(Kind::rtv, 127, 2, 0, 0, 0), 1, 127)) {
            std::fprintf(stderr, "FAIL: %s: last shape overwritten past capacity: '%s'\n", name,
                         got[128].c_str());
            ++g_failures;
        }
    }

    // Repeating an existing shape still counts, without touching overflow.
    census.note(make_key(Kind::rtv, 0, 2, 0, 0, 0), 999);
    {
        std::vector<std::string> got = report(census, false);
        if (got.size() != 129 || got[0] != format_header(131, 128, 2)) {
            std::fprintf(stderr, "FAIL: %s: after a repeat expected header '%s', got %zu lines, first "
                         "'%s'\n", name, format_header(131, 128, 2).c_str(), got.size(),
                         got.empty() ? "" : got[0].c_str());
            ++g_failures;
        } else if (got[1] != format_entry(make_key(Kind::rtv, 0, 2, 0, 0, 0), 2, 0)) {
            std::fprintf(stderr, "FAIL: %s: repeated shape 0 should keep first_seen_frame=0 with "
                         "calls=2, got '%s'\n", name, got[1].c_str());
            ++g_failures;
        }
    }
    return true;
}

bool periodic_vs_forced()
{
    const char* name = "periodic_vs_forced";
    const Key key_a = make_key(Kind::rtv, 28, 2, 10, 9, 0);
    const Key key_b = make_key(Kind::dsv, 28, 2, 10, 9, 0);

    // An empty census emits nothing, periodic or forced.
    {
        Census empty;
        expect_no_lines(name, report(empty, true));
        expect_no_lines(name, report(empty, false));
    }

    Census census;
    census.note(key_a, 5);
    census.note(key_b, 6);

    // A forced report emits everything, and does NOT consume the delta:
    // the next periodic report still emits the same two entries.
    expect_lines(name, report(census, false),
                 {format_header(2, 2, 0), format_entry(key_a, 1, 5), format_entry(key_b, 1, 6)});
    expect_lines(name, report(census, true),
                 {format_header(2, 2, 0), format_entry(key_a, 1, 5), format_entry(key_b, 1, 6)});

    // A second unchanged periodic report emits nothing at all, not even a header.
    expect_no_lines(name, report(census, true));

    // Incrementing one entry makes the next periodic report emit the
    // header plus ONLY that changed entry.
    census.note(key_a, 7);
    expect_lines(name, report(census, true),
                 {format_header(3, 2, 0), format_entry(key_a, 2, 5)});

    // A forced report after that emits ALL entries even when unchanged.
    expect_lines(name, report(census, false),
                 {format_header(3, 2, 0), format_entry(key_a, 2, 5), format_entry(key_b, 1, 6)});

    // The forced report did not consume the delta either: the next
    // unchanged periodic report still emits nothing, and a new increment
    // still yields a delta of only that entry.
    expect_no_lines(name, report(census, true));
    census.note(key_b, 8);
    expect_lines(name, report(census, true),
                 {format_header(4, 2, 0), format_entry(key_b, 2, 6)});
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"size_class_bounds", size_class_bounds},
    {"dedup_and_fields", dedup_and_fields},
    {"capacity_overflow", capacity_overflow},
    {"periodic_vs_forced", periodic_vs_forced},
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
        std::fprintf(stderr, "FAIL: usage: startup_clear_census_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: startup_clear_census %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: startup_clear_census: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: startup_clear_census: %d/%d cases passed\n", ran, ran);
    return 0;
}
