// Portable C++17 unit and header-mutation tests for
// x2w_startup::clear_size_class, ClearKey, and ClearCensus
// (src/startup_stubs/clear_census.h, Refs #1149).
//
// The header is the per-frame clear census behind the render
// clear log: size classes round a dimension up to a power of
// two, the census dedups clears by shape, counts repeats, caps
// at 128 shapes, and reports either the periodic delta
// (only_if_changed) or the full report. It needs no device, no
// graphics API and no title data, so it compiles and runs with
// any C++17 compiler.
//
// This suite re-pins the contract of
// tests/startup_clear_census_check.cpp at finer granularity:
// one CTest test per boundary instead of four combined cases,
// direct ClearKey operator== assertions for every field, exact
// literal report lines (not only lines rebuilt from a copy of
// the format string), size classes at the 2^32 boundary, and a
// re-note of an overflowed shape. The existing check is
// untouched, and this check uses the disjoint
// clear_census_unit prefix so test names do not collide.
//
// Usage: clear_census_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a
// WILL_FAIL mutation control fails loudly instead of passing
// silently.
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

static constexpr std::uint64_t kMax = (std::numeric_limits<std::uint64_t>::max)();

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
// This copy of the format string is the pin for counts and
// frames in most cases; report_kind_names_formats pins the
// format itself with hand-written literal lines instead.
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

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_size_class(const char* name, std::uint64_t size, unsigned expected)
{
    const unsigned got = x2w_startup::clear_size_class(size);
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: clear_size_class(%llu) returned %u, expected %u\n", name,
                     static_cast<unsigned long long>(size), got, expected);
        ++g_failures;
    }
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

// The 128-shape report head: a header plus one line per shape.
// Used by the capacity case, which checks the head at each
// stage instead of spelling out all 128 entry lines.
void expect_report_head(const char* name, const std::vector<std::string>& got,
                        unsigned long long total, unsigned shapes, unsigned long long overflow)
{
    if (got.size() != static_cast<std::size_t>(shapes) + 1 || got.empty() ||
        got[0] != format_header(total, shapes, overflow)) {
        std::fprintf(stderr,
                     "FAIL: %s: expected header '%s' plus %u shape line(s), got %zu line(s), first "
                     "'%s'\n",
                     name, format_header(total, shapes, overflow).c_str(), shapes, got.size(),
                     got.empty() ? "" : got[0].c_str());
        ++g_failures;
    }
}

void expect_no_overflow_leak(const char* name, const std::vector<std::string>& got)
{
    for (const std::string& line : got) {
        if (line.find("fmt=128 ") != std::string::npos ||
            line.find("fmt=129 ") != std::string::npos) {
            std::fprintf(stderr, "FAIL: %s: overflow shape leaked into the report: '%s'\n", name,
                         line.c_str());
            ++g_failures;
        }
    }
}

// ------------------------------------------------------- clear_size_class

bool size_class_zero_one()
{
    const char* name = "size_class_zero_one";
    // 0 and 1 are both class 0: the loop counts the bits of
    // size - 1, and 1 - 1 == 0 has no bits. A size-class loop
    // without the - 1 would put 1 in class 1.
    expect_size_class(name, 0, 0);
    expect_size_class(name, 1, 0);
    return true;
}

bool size_class_small()
{
    const char* name = "size_class_small";
    // Class n covers (2^(n-1), 2^n]: 2 is class 1, 3 and 4 are
    // class 2, and 5, 6 and 7 are class 3.
    expect_size_class(name, 2, 1);
    expect_size_class(name, 3, 2);
    expect_size_class(name, 4, 2);
    expect_size_class(name, 5, 3);
    expect_size_class(name, 6, 3);
    expect_size_class(name, 7, 3);
    return true;
}

bool size_class_pow2()
{
    const char* name = "size_class_pow2";
    // An exact power of two is its own class: 2^n is class n.
    expect_size_class(name, 8, 3);
    expect_size_class(name, 16, 4);
    expect_size_class(name, std::uint64_t{1} << 32, 32);
    expect_size_class(name, std::uint64_t{1} << 63, 63);
    return true;
}

bool size_class_pow2_plus1()
{
    const char* name = "size_class_pow2_plus1";
    // One past a power of two rounds up to the next class:
    // 2^n + 1 is class n + 1.
    expect_size_class(name, 9, 4);
    expect_size_class(name, 17, 5);
    expect_size_class(name, (std::uint64_t{1} << 32) + 1, 33);
    expect_size_class(name, (std::uint64_t{1} << 63) + 1, 64);
    return true;
}

bool size_class_max()
{
    const char* name = "size_class_max";
    // UINT64_MAX is class 64: UINT64_MAX - 1 has 64 bits.
    expect_size_class(name, kMax, 64);
    return true;
}

// ------------------------------------------------------------ ClearKey

bool key_equality()
{
    const char* name = "key_equality";
    const Key base = make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc,
                              0xddeeff00);
    expect_true(name, base == base, "a key to equal itself");
    const Key copy = base;
    expect_true(name, copy == base, "a copy to equal the original");
    expect_true(name, base == copy, "equality to be symmetric for a copy");
    // Varying exactly one field at a time makes the key unequal,
    // in both directions: kind, format, dimension, each size
    // class, and each word of bits.
    const Key variants[] = {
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
    static constexpr const char* kFields[] = {"kind",     "format",   "dimension", "width_class",
                                              "height_class", "depth_class", "bits[0]",
                                              "bits[1]",  "bits[2]",  "bits[3]"};
    for (std::size_t i = 0; i < 10; ++i) {
        char what[128];
        std::snprintf(what, sizeof(what), "a key differing only in %s to be unequal", kFields[i]);
        expect_true(name, !(base == variants[i]), what);
        std::snprintf(what, sizeof(what), "a key differing only in %s to be unequal, reversed",
                      kFields[i]);
        expect_true(name, !(variants[i] == base), what);
    }
    return true;
}

// ---------------------------------------------------------- ClearCensus

bool note_merge_first_frame()
{
    const char* name = "note_merge_first_frame";
    Census census;
    const Key key = make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc,
                             0xddeeff00);
    // A repeated key keeps its first-seen frame and counts the repeats.
    census.note(key, 10);
    census.note(key, 20);
    census.note(key, 30);
    expect_lines(name, report(census, false),
                 {format_header(3, 1, 0),
                  "x2w-render clear rtv fmt=28 dim=2 size_log2=10x9x0 "
                  "value_bits=11223344,55667788,99aabbcc,ddeeff00 calls=3 first_seen_frame=10"});
    // A second shape keeps its own first frame, not the first shape's.
    const Key other = make_key(Kind::dsv, 28, 2, 10, 9, 0);
    census.note(other, 40);
    census.note(other, 50);
    expect_lines(name, report(census, false),
                 {format_header(5, 2, 0), format_entry(key, 3, 10), format_entry(other, 2, 40)});
    return true;
}

bool note_cap_overflow()
{
    const char* name = "note_cap_overflow";
    Census census;
    // 128 distinct shapes (one per format value) fill the census exactly.
    for (unsigned i = 0; i < 128; ++i)
        census.note(make_key(Kind::rtv, i, 2, 0, 0, 0), static_cast<long>(i));
    {
        const std::vector<std::string> got = report(census, false);
        expect_report_head(name, got, 128, 128, 0);
        if (got.size() == 129) {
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

    // Shapes 129 and 130 are counted as overflow and stored
    // nowhere: the census stays capped at 128 shapes and no
    // earlier shape is lost.
    census.note(make_key(Kind::rtv, 128, 2, 0, 0, 0), 200);
    {
        const std::vector<std::string> got = report(census, false);
        expect_report_head(name, got, 129, 128, 1);
        expect_no_overflow_leak(name, got);
    }
    census.note(make_key(Kind::rtv, 129, 2, 0, 0, 0), 201);
    {
        const std::vector<std::string> got = report(census, false);
        expect_report_head(name, got, 130, 128, 2);
        expect_no_overflow_leak(name, got);
        if (got.size() == 129 &&
            got[128] != format_entry(make_key(Kind::rtv, 127, 2, 0, 0, 0), 1, 127)) {
            std::fprintf(stderr, "FAIL: %s: last shape overwritten past capacity: '%s'\n", name,
                         got[128].c_str());
            ++g_failures;
        }
    }

    // Re-noting an overflowed shape counts overflow again: it
    // was never stored, so there is nothing to merge into.
    census.note(make_key(Kind::rtv, 128, 2, 0, 0, 0), 202);
    {
        const std::vector<std::string> got = report(census, false);
        expect_report_head(name, got, 131, 128, 3);
        expect_no_overflow_leak(name, got);
    }

    // Repeating a stored shape still counts calls, without
    // touching overflow, and keeps its first-seen frame.
    census.note(make_key(Kind::rtv, 0, 2, 0, 0, 0), 999);
    {
        const std::vector<std::string> got = report(census, false);
        expect_report_head(name, got, 132, 128, 3);
        if (got.size() == 129 &&
            got[1] != format_entry(make_key(Kind::rtv, 0, 2, 0, 0, 0), 2, 0)) {
            std::fprintf(stderr, "FAIL: %s: repeated shape 0 should keep first_seen_frame=0 with "
                         "calls=2, got '%s'\n", name, got[1].c_str());
            ++g_failures;
        }
    }
    return true;
}

bool report_empty()
{
    const char* name = "report_empty";
    // An empty census emits nothing, periodic or forced: not
    // even a header line.
    Census empty;
    expect_no_lines(name, report(empty, true));
    expect_no_lines(name, report(empty, false));
    return true;
}

bool report_delta_only_if_changed()
{
    const char* name = "report_delta_only_if_changed";
    const Key key_a = make_key(Kind::rtv, 28, 2, 10, 9, 0);
    const Key key_b = make_key(Kind::dsv, 28, 2, 10, 9, 0);
    Census census;
    census.note(key_a, 5);
    census.note(key_b, 6);

    // The first periodic report emits the header and both entries.
    expect_lines(name, report(census, true),
                 {format_header(2, 2, 0), format_entry(key_a, 1, 5), format_entry(key_b, 1, 6)});

    // A second unchanged periodic report emits nothing at all, not even a header.
    expect_no_lines(name, report(census, true));

    // Incrementing one entry makes the next periodic report emit
    // the header plus ONLY that changed entry.
    census.note(key_a, 7);
    expect_lines(name, report(census, true),
                 {format_header(3, 2, 0), format_entry(key_a, 2, 5)});

    // Once that delta is consumed, another unchanged periodic report emits nothing.
    expect_no_lines(name, report(census, true));

    // Incrementing the other entry twice yields a delta of only that entry, with calls=3.
    census.note(key_b, 8);
    census.note(key_b, 9);
    expect_lines(name, report(census, true),
                 {format_header(5, 2, 0), format_entry(key_b, 3, 6)});
    expect_no_lines(name, report(census, true));
    return true;
}

bool report_always()
{
    const char* name = "report_always";
    const Key key_a = make_key(Kind::rtv, 28, 2, 10, 9, 0);
    const Key key_b = make_key(Kind::dsv, 28, 2, 10, 9, 0);
    Census census;
    census.note(key_a, 5);
    census.note(key_b, 6);
    const std::vector<std::string> full{format_header(2, 2, 0), format_entry(key_a, 1, 5),
                                        format_entry(key_b, 1, 6)};

    // A forced report emits everything, and re-emits everything on the next forced report too.
    expect_lines(name, report(census, false), full);
    expect_lines(name, report(census, false), full);

    // A forced report does NOT consume the delta: the next
    // periodic report still emits the same two entries.
    expect_lines(name, report(census, true), full);

    // That periodic report does consume the delta: the next unchanged periodic report emits nothing.
    expect_no_lines(name, report(census, true));

    // A new increment still yields a delta of only that entry.
    census.note(key_a, 7);
    expect_lines(name, report(census, true),
                 {format_header(3, 2, 0), format_entry(key_a, 2, 5)});
    return true;
}

bool report_kind_names_formats()
{
    const char* name = "report_kind_names_formats";
    // All four ClearKind names, with exact literal lines: the
    // header wording, the entry wording and field order, and the
    // %08x zero padding of the value bits are pinned here
    // literally, not through a copy of the format string.
    Census census;
    census.note(make_key(Kind::rtv, 28, 2, 10, 9, 0, 0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00),
                1);
    census.note(make_key(Kind::dsv, 28, 2, 10, 9, 0, 0x00000001, 0x00000000, 0x0000000a, 0xffffffff),
                2);
    census.note(make_key(Kind::uav_uint, 7, 3, 3, 2, 1, 0xdeadbeef, 0x00000000, 0x12345678,
                         0x00000001),
                3);
    census.note(make_key(Kind::uav_float, 0, 1, 0, 0, 0), 4);
    expect_lines(name, report(census, false),
                 {"x2w-render clear census: total 4; shapes 4 (overflow calls 0)",
                  "x2w-render clear rtv fmt=28 dim=2 size_log2=10x9x0 "
                  "value_bits=11223344,55667788,99aabbcc,ddeeff00 calls=1 first_seen_frame=1",
                  "x2w-render clear dsv fmt=28 dim=2 size_log2=10x9x0 "
                  "value_bits=00000001,00000000,0000000a,ffffffff calls=1 first_seen_frame=2",
                  "x2w-render clear uav_uint fmt=7 dim=3 size_log2=3x2x1 "
                  "value_bits=deadbeef,00000000,12345678,00000001 calls=1 first_seen_frame=3",
                  "x2w-render clear uav_float fmt=0 dim=1 size_log2=0x0x0 "
                  "value_bits=00000000,00000000,00000000,00000000 calls=1 first_seen_frame=4"});
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"size_class_zero_one", size_class_zero_one},
    {"size_class_small", size_class_small},
    {"size_class_pow2", size_class_pow2},
    {"size_class_pow2_plus1", size_class_pow2_plus1},
    {"size_class_max", size_class_max},
    {"key_equality", key_equality},
    {"note_merge_first_frame", note_merge_first_frame},
    {"note_cap_overflow", note_cap_overflow},
    {"report_empty", report_empty},
    {"report_delta_only_if_changed", report_delta_only_if_changed},
    {"report_always", report_always},
    {"report_kind_names_formats", report_kind_names_formats},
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
        std::fprintf(stderr, "FAIL: usage: clear_census_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: clear_census_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: clear_census_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: clear_census_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
