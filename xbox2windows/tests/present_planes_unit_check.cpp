// Portable C++17 unit, boundary, and header-mutation tests for
// the x2w_startup presented-plane helpers in
// src/startup_stubs/present_planes.h (Refs #1149).
//
// present_plane_resource() reads the first resource of one plane
// record (0x48 bytes by default: +0x08 the resource count, +0x10
// a pointer to the resource array) only when the caller-supplied
// readability check allows the 0x18-byte record and the 8-byte
// resource array. select_presented_planes() keeps plane 0 alone
// by default, every plane when composite is opted in, and a single
// diagnostic plane (wanted >= 0) over composite, falling back to
// plane 0 when wanted is past the count. composite_steps() walks
// the planes bottom to top, skipping null surfaces and repeats of
// a surface already drawn, making the first drawn plane opaque
// and every later one blended, up to max_steps.
//
// The check is pure in-memory: plane records and resource arrays
// are local byte buffers built with std::memcpy (no aliasing UB),
// the readability callbacks are small functors holding pointers
// to buffers that stay alive for the whole call, and no temp files
// are used. It compiles and runs with any C++17 compiler.
//
// Usage: present_planes_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently.
#include "startup_stubs/present_planes.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using x2w_startup::PlaneSelection;
using x2w_startup::PlaneStep;

int g_failures = 0;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_u64(const char* name, std::uint64_t got, std::uint64_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got 0x%llx, expected 0x%llx\n", name, what,
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(expected));
        ++g_failures;
    }
}

void expect_uint(const char* name, unsigned got, unsigned expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %u, expected %u\n", name, what, got, expected);
        ++g_failures;
    }
}

void expect_selection(const char* name, PlaneSelection got, bool all, unsigned only,
                      const char* what)
{
    if (got.all != all || got.only != only) {
        std::fprintf(stderr, "FAIL: %s: %s: got all=%d only=%u, expected all=%d only=%u\n", name,
                     what, static_cast<int>(got.all), got.only, static_cast<int>(all), only);
        ++g_failures;
    }
}

void expect_step(const char* name, const PlaneStep* steps, unsigned index, unsigned plane,
                 bool blended, const char* what)
{
    if (steps[index].plane != plane || steps[index].blended != blended) {
        std::fprintf(stderr, "FAIL: %s: %s: step %u got plane=%u blended=%d, expected plane=%u "
                             "blended=%d\n",
                     name, what, index, steps[index].plane,
                     static_cast<int>(steps[index].blended), plane, static_cast<int>(blended));
        ++g_failures;
    }
}

// The readability callbacks are functors, not lambdas, so no
// constant is ever captured by a lambda body (MSVC /W4-safe).
// Each holds pointers to buffers owned by the calling case, which
// stay alive until present_plane_resource() returns.
bool inside_range(const void* address, std::size_t bytes, const void* base, std::size_t size)
{
    const auto* a = static_cast<const unsigned char*>(address);
    const auto* b = static_cast<const unsigned char*>(base);
    return b != nullptr && a >= b && a + bytes <= b + size;
}

struct AllowAllReadable {
    bool operator()(const void*, std::size_t) const { return true; }
};

struct NeverReadable {
    bool operator()(const void*, std::size_t) const { return false; }
};

// True only inside the given ranges (unused ranges are null).
struct RangeReadable {
    const void* base_a = nullptr;
    std::size_t size_a = 0;
    const void* base_b = nullptr;
    std::size_t size_b = 0;
    const void* base_c = nullptr;
    std::size_t size_c = 0;
    bool operator()(const void* address, std::size_t bytes) const
    {
        return inside_range(address, bytes, base_a, size_a) ||
               inside_range(address, bytes, base_b, size_b) ||
               inside_range(address, bytes, base_c, size_c);
    }
};

// Records the byte count asked for at the record and at the
// resource array, while allowing every read (both are real buffers).
struct RecordingReadable {
    const void* record = nullptr;
    const void* resources = nullptr;
    mutable std::size_t record_bytes = 0;
    mutable std::size_t resource_bytes = 0;
    bool operator()(const void* address, std::size_t bytes) const
    {
        if (address == record) record_bytes = bytes;
        if (address == resources) resource_bytes = bytes;
        return true;
    }
};

void put_u64(unsigned char* at, std::uint64_t value) { std::memcpy(at, &value, 8); }

// Writes one plane record: +0x00 a frame token, +0x08 the resource
// count, +0x10 the resource-array pointer (0 for a null array).
void put_record(unsigned char* record, std::uint64_t token, std::uint64_t resource_count,
                const std::uint64_t* resources)
{
    put_u64(record + 0x00, token);
    put_u64(record + 0x08, resource_count);
    put_u64(record + 0x10,
            resources == nullptr ? 0 : reinterpret_cast<std::uint64_t>(resources));
}

// ------------------------------------------------------- present_plane_resource

bool resource_null_planes()
{
    const char* name = "resource_null_planes";
    expect_u64(name,
               x2w_startup::present_plane_resource(nullptr, 2, 0, NeverReadable{}), 0,
               "a null plane array to have no resource");
    expect_u64(name,
               x2w_startup::present_plane_resource(nullptr, 0, 0, NeverReadable{}), 0,
               "a null plane array with count 0 to have no resource");
    return true;
}

bool resource_index_zero_count()
{
    const char* name = "resource_index_zero_count";
    // index == count == 0: the bounds check fires before any read,
    // so even a readable record cannot yield a resource.
    static constexpr std::size_t kRecordsSize = 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    put_record(records, 7, 1, first);
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 0, 0, AllowAllReadable{}), 0,
               "index 0 of 0 planes to have no resource");
    return true;
}

bool resource_index_at_count()
{
    const char* name = "resource_index_at_count";
    // index == count is past the end, exactly as index > count is.
    // The buffer holds four records (only two are presented), so a
    // mutant that reads past the count still reads in-bounds memory
    // and fails by value, not by a build error or out-of-bounds read.
    static constexpr std::size_t kRecordsSize = 4 * 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    const std::uint64_t second[] = {0x2222};
    put_record(records, 7, 1, first);
    put_record(records + 0x48, 7, 1, second);
    put_record(records + 2 * 0x48, 7, 1, second);
    put_record(records + 3 * 0x48, 7, 1, second);
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 2, 2, AllowAllReadable{}), 0,
               "index 2 of 2 planes to have no resource");
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 2, 3, AllowAllReadable{}), 0,
               "index 3 of 2 planes to have no resource");
    return true;
}

bool resource_unreadable_record()
{
    const char* name = "resource_unreadable_record";
    static constexpr std::size_t kRecordsSize = 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    put_record(records, 7, 1, first);
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 1, 0, NeverReadable{}), 0,
               "an unreadable record to have no resource");
    return true;
}

bool resource_zero_resource_count()
{
    const char* name = "resource_zero_resource_count";
    static constexpr std::size_t kRecordsSize = 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    put_record(records, 7, 0, first);
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 1, 0, AllowAllReadable{}), 0,
               "a plane with resource_count == 0 to have no resource even with a live array");
    return true;
}

bool resource_null_resources()
{
    const char* name = "resource_null_resources";
    static constexpr std::size_t kRecordsSize = 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    put_record(records, 7, 1, nullptr);
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 1, 0, AllowAllReadable{}), 0,
               "a plane with a null resource array to have no resource");
    return true;
}

bool resource_unreadable_resource_array()
{
    const char* name = "resource_unreadable_resource_array";
    // Readable only inside the records: the record itself passes,
    // but the resource array (a separate, live buffer) does not.
    static constexpr std::size_t kRecordsSize = 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    put_record(records, 7, 1, first);
    const RangeReadable readable{records, kRecordsSize, nullptr, 0, nullptr, 0};
    expect_u64(name, x2w_startup::present_plane_resource(records, 1, 0, readable), 0,
               "an unreadable resource array to have no resource");
    return true;
}

bool resource_first_of_many()
{
    const char* name = "resource_first_of_many";
    static constexpr std::size_t kRecordsSize = 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    // resource_count > 1 still returns the first entry, not the
    // second or third.
    const std::uint64_t resources[] = {0x1111, 0x2222, 0x3333};
    put_record(records, 7, 3, resources);
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 1, 0, AllowAllReadable{}), 0x1111,
               "a plane with 3 resources to return its first entry");
    return true;
}

bool resource_multi_plane_default_stride()
{
    const char* name = "resource_multi_plane_default_stride";
    // The second record starts at +0x48 with the default stride,
    // and both resource arrays stay alive during both callbacks.
    static constexpr std::size_t kStride = x2w_startup::present_plane_stride;
    static constexpr std::size_t kRecordsSize = 2 * kStride;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    const std::uint64_t second[] = {0x2222, 0x3333};
    put_record(records, 7, 1, first);
    put_record(records + kStride, 7, 2, second);
    const RangeReadable readable{records, kRecordsSize, first, sizeof(first), second,
                                 sizeof(second)};
    expect_u64(name, x2w_startup::present_plane_resource(records, 2, 0, readable), 0x1111,
               "plane 0 at the default stride to return 0x1111");
    expect_u64(name, x2w_startup::present_plane_resource(records, 2, 1, readable), 0x2222,
               "plane 1 at +0x48 to return its first entry 0x2222, not the second 0x3333");
    return true;
}

bool resource_multi_plane_custom_stride()
{
    const char* name = "resource_multi_plane_custom_stride";
    // A 0x30 stride puts the second record at +0x30, not +0x48:
    // reading with the default stride would find zeros there.
    static constexpr std::size_t kStride = 0x30;
    static constexpr std::size_t kRecordsSize = 2 * kStride;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    const std::uint64_t second[] = {0x2222, 0x3333};
    put_record(records, 7, 1, first);
    put_record(records + kStride, 7, 2, second);
    const RangeReadable readable{records, kRecordsSize, first, sizeof(first), second,
                                 sizeof(second)};
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 2, 0, readable, kStride), 0x1111,
               "plane 0 at a custom stride to return 0x1111");
    expect_u64(name,
               x2w_startup::present_plane_resource(records, 2, 1, readable, kStride), 0x2222,
               "plane 1 at +0x30 to return its first entry 0x2222");
    return true;
}

bool resource_readable_sizes()
{
    const char* name = "resource_readable_sizes";
    static constexpr std::size_t kRecordsSize = 0x48;
    alignas(8) unsigned char records[kRecordsSize] = {};
    const std::uint64_t first[] = {0x1111};
    put_record(records, 7, 1, first);
    const RecordingReadable readable{records, first};
    expect_u64(name, x2w_startup::present_plane_resource(records, 1, 0, readable), 0x1111,
               "a readable plane to return 0x1111");
    expect_uint(name, static_cast<unsigned>(readable.record_bytes), 0x18,
                "the record readability check to ask for 0x18 bytes");
    expect_uint(name, static_cast<unsigned>(readable.resource_bytes), 8,
                "the resource-array readability check to ask for 8 bytes");
    return true;
}

// ------------------------------------------------------ select_presented_planes

bool select_default_plane0()
{
    const char* name = "select_default_plane0";
    expect_selection(name, x2w_startup::select_presented_planes(2, -1, false), false, 0,
                     "two planes to keep plane 0 alone by default");
    expect_selection(name, x2w_startup::select_presented_planes(4, -1, false), false, 0,
                     "four planes to keep plane 0 alone by default");
    expect_selection(name, x2w_startup::select_presented_planes(0, -1, false), false, 0,
                     "zero planes to keep plane 0 alone by default");
    expect_selection(name, x2w_startup::select_presented_planes(1, -1, false), false, 0,
                     "one plane to keep plane 0 alone by default");
    return true;
}

bool select_composite_opt_in()
{
    const char* name = "select_composite_opt_in";
    expect_selection(name, x2w_startup::select_presented_planes(2, -1, true), true, 0,
                     "composite opt-in with two planes to keep every plane");
    expect_selection(name, x2w_startup::select_presented_planes(4, -1, true), true, 0,
                     "composite opt-in with four planes to keep every plane");
    return true;
}

bool select_composite_single_plane()
{
    const char* name = "select_composite_single_plane";
    expect_selection(name, x2w_startup::select_presented_planes(1, -1, true), true, 0,
                     "composite opt-in to keep the only plane of a one-plane present");
    return true;
}

bool select_composite_zero_planes()
{
    const char* name = "select_composite_zero_planes";
    expect_selection(name, x2w_startup::select_presented_planes(0, -1, true), true, 0,
                     "composite opt-in to keep every plane even when there are 0 planes");
    return true;
}

bool select_wanted_overrides_composite()
{
    const char* name = "select_wanted_overrides_composite";
    expect_selection(name, x2w_startup::select_presented_planes(2, 1, true), false, 1,
                     "wanted 1 with composite to keep plane 1 alone, not every plane");
    expect_selection(name, x2w_startup::select_presented_planes(2, 1, false), false, 1,
                     "wanted 1 without composite to keep plane 1 alone");
    return true;
}

bool select_wanted_zero_overrides_composite()
{
    const char* name = "select_wanted_zero_overrides_composite";
    expect_selection(name, x2w_startup::select_presented_planes(2, 0, true), false, 0,
                     "wanted 0 with composite to keep plane 0 alone, not every plane");
    return true;
}

bool select_wanted_last_plane()
{
    const char* name = "select_wanted_last_plane";
    expect_selection(name, x2w_startup::select_presented_planes(4, 3, true), false, 3,
                     "wanted == planes - 1 with composite to keep the last plane alone");
    expect_selection(name, x2w_startup::select_presented_planes(4, 3, false), false, 3,
                     "wanted == planes - 1 without composite to keep the last plane alone");
    return true;
}

bool select_wanted_at_count_fallback()
{
    const char* name = "select_wanted_at_count_fallback";
    // wanted == planes is out of range, so it falls back to plane 0
    // and does not keep every plane even when composite is on.
    expect_selection(name, x2w_startup::select_presented_planes(2, 2, true), false, 0,
                     "wanted == planes with composite to fall back to plane 0 alone");
    expect_selection(name, x2w_startup::select_presented_planes(2, 2, false), false, 0,
                     "wanted == planes without composite to fall back to plane 0 alone");
    return true;
}

bool select_wanted_past_count_fallback()
{
    const char* name = "select_wanted_past_count_fallback";
    expect_selection(name, x2w_startup::select_presented_planes(2, 9, false), false, 0,
                     "wanted 9 of 2 planes to fall back to plane 0 alone");
    expect_selection(name, x2w_startup::select_presented_planes(1, 1, false), false, 0,
                     "wanted 1 of 1 plane to fall back to plane 0 alone");
    return true;
}

bool select_wanted_zero_planes_fallback()
{
    const char* name = "select_wanted_zero_planes_fallback";
    // wanted 0 with 0 planes is out of range (0 >= 0), so the
    // diagnostic does not win and composite does not apply either:
    // the result resets to only=0, all=false.
    expect_selection(name, x2w_startup::select_presented_planes(0, 0, true), false, 0,
                     "wanted 0 with 0 planes and composite to fall back to plane 0 alone");
    expect_selection(name, x2w_startup::select_presented_planes(0, 0, false), false, 0,
                     "wanted 0 with 0 planes to fall back to plane 0 alone");
    return true;
}

// ------------------------------------------------------------- composite_steps

bool composite_null_resources()
{
    const char* name = "composite_null_resources";
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(nullptr, 2, steps, 4), 0,
                "a null resource list to give no steps");
    expect_uint(name, x2w_startup::composite_steps(nullptr, 0, steps, 4), 0,
                "a null resource list with count 0 to give no steps");
    return true;
}

bool composite_zero_count()
{
    const char* name = "composite_zero_count";
    const std::uint64_t resources[] = {0x1111, 0x2222};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 0, steps, 4), 0,
                "count 0 to give no steps even with live resources");
    return true;
}

bool composite_zero_max_steps()
{
    const char* name = "composite_zero_max_steps";
    const std::uint64_t resources[] = {0x1111, 0x2222};
    PlaneStep steps[8] = {};
    steps[0] = PlaneStep{99, true};
    expect_uint(name, x2w_startup::composite_steps(resources, 2, steps, 0), 0,
                "max_steps 0 to give no steps");
    expect_uint(name, steps[0].plane, 99, "max_steps 0 to leave the steps buffer untouched");
    expect_true(name, steps[0].blended, "max_steps 0 to leave the sentinel blended flag untouched");
    return true;
}

bool composite_first_opaque_rest_blended()
{
    const char* name = "composite_first_opaque_rest_blended";
    const std::uint64_t resources[] = {0x1111, 0x2222, 0x3333};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 3, steps, 4), 3,
                "three distinct planes to give three steps");
    expect_step(name, steps, 0, 0, false, "the lowest plane to be drawn first, opaque");
    expect_step(name, steps, 1, 1, true, "the second plane to be blended over it");
    expect_step(name, steps, 2, 2, true, "the third plane to be blended over it");
    return true;
}

bool composite_skip_null_first_plane_opaque()
{
    const char* name = "composite_skip_null_first_plane_opaque";
    // Plane 0 cannot be shown, so the FIRST drawn plane (plane 1)
    // is opaque, not blended: opacity follows the first drawn
    // plane, not plane index 0.
    const std::uint64_t resources[] = {0, 0x2222, 0x3333};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 3, steps, 4), 2,
                "a null plane 0 to give two steps");
    expect_step(name, steps, 0, 1, false, "plane 1 to be the first drawn plane, opaque");
    expect_step(name, steps, 1, 2, true, "plane 2 to be blended over plane 1");
    return true;
}

bool composite_skip_null_middle()
{
    const char* name = "composite_skip_null_middle";
    const std::uint64_t resources[] = {0x1111, 0, 0x3333};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 3, steps, 4), 2,
                "a null middle plane to give two steps");
    expect_step(name, steps, 0, 0, false, "plane 0 to be drawn first, opaque");
    expect_step(name, steps, 1, 2, true, "plane 2 to be blended over plane 0");
    return true;
}

bool composite_dedup_adjacent()
{
    const char* name = "composite_dedup_adjacent";
    const std::uint64_t resources[] = {0x1111, 0x1111, 0x2222};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 3, steps, 4), 2,
                "an adjacent repeat surface to be drawn once");
    expect_step(name, steps, 0, 0, false, "the first occurrence to be kept, opaque");
    expect_step(name, steps, 1, 2, true, "the next distinct surface to be blended");
    return true;
}

bool composite_dedup_nonadjacent()
{
    const char* name = "composite_dedup_nonadjacent";
    // The repeat of 0x1111 at plane 2 is dropped, and the earliest
    // plane index (0) is the one kept for that surface.
    const std::uint64_t resources[] = {0x1111, 0x2222, 0x1111, 0x3333};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 4, steps, 4), 3,
                "a non-adjacent repeat surface to be drawn once");
    expect_step(name, steps, 0, 0, false, "plane 0 to be kept for 0x1111, opaque");
    expect_step(name, steps, 1, 1, true, "plane 1 to be blended");
    expect_step(name, steps, 2, 3, true, "plane 3 to be blended, after the dropped repeat");
    return true;
}

bool composite_max_steps_truncation()
{
    const char* name = "composite_max_steps_truncation";
    const std::uint64_t resources[] = {0x1111, 0x2222, 0x3333, 0x4444};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 4, steps, 2), 2,
                "max_steps 2 to truncate four distinct planes to two steps");
    expect_step(name, steps, 0, 0, false, "the first step to be plane 0, opaque");
    expect_step(name, steps, 1, 1, true, "the second step to be plane 1, blended");
    return true;
}

bool composite_max_steps_after_nulls_duplicates()
{
    const char* name = "composite_max_steps_after_nulls_duplicates";
    // Truncation happens mid-list, after a null and a duplicate
    // have already been skipped: plane 1 is the first step, plane 3
    // the second, and plane 4 never gets a step.
    const std::uint64_t resources[] = {0, 0x1111, 0x1111, 0x2222, 0x3333};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 5, steps, 2), 2,
                "max_steps 2 to truncate after nulls and duplicates");
    expect_step(name, steps, 0, 1, false, "plane 1 to be the first drawn plane, opaque");
    expect_step(name, steps, 1, 3, true, "plane 3 to be the second drawn plane, blended");
    return true;
}

bool composite_single_plane()
{
    const char* name = "composite_single_plane";
    const std::uint64_t resources[] = {0x1111};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 1, steps, 4), 1,
                "one plane to give one step");
    expect_step(name, steps, 0, 0, false, "the single plane to be opaque");
    return true;
}

bool composite_all_null()
{
    const char* name = "composite_all_null";
    const std::uint64_t resources[] = {0, 0, 0};
    PlaneStep steps[8] = {};
    expect_uint(name, x2w_startup::composite_steps(resources, 3, steps, 4), 0,
                "all-null resources to give no steps");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"resource_null_planes", resource_null_planes},
    {"resource_index_zero_count", resource_index_zero_count},
    {"resource_index_at_count", resource_index_at_count},
    {"resource_unreadable_record", resource_unreadable_record},
    {"resource_zero_resource_count", resource_zero_resource_count},
    {"resource_null_resources", resource_null_resources},
    {"resource_unreadable_resource_array", resource_unreadable_resource_array},
    {"resource_first_of_many", resource_first_of_many},
    {"resource_multi_plane_default_stride", resource_multi_plane_default_stride},
    {"resource_multi_plane_custom_stride", resource_multi_plane_custom_stride},
    {"resource_readable_sizes", resource_readable_sizes},
    {"select_default_plane0", select_default_plane0},
    {"select_composite_opt_in", select_composite_opt_in},
    {"select_composite_single_plane", select_composite_single_plane},
    {"select_composite_zero_planes", select_composite_zero_planes},
    {"select_wanted_overrides_composite", select_wanted_overrides_composite},
    {"select_wanted_zero_overrides_composite", select_wanted_zero_overrides_composite},
    {"select_wanted_last_plane", select_wanted_last_plane},
    {"select_wanted_at_count_fallback", select_wanted_at_count_fallback},
    {"select_wanted_past_count_fallback", select_wanted_past_count_fallback},
    {"select_wanted_zero_planes_fallback", select_wanted_zero_planes_fallback},
    {"composite_null_resources", composite_null_resources},
    {"composite_zero_count", composite_zero_count},
    {"composite_zero_max_steps", composite_zero_max_steps},
    {"composite_first_opaque_rest_blended", composite_first_opaque_rest_blended},
    {"composite_skip_null_first_plane_opaque", composite_skip_null_first_plane_opaque},
    {"composite_skip_null_middle", composite_skip_null_middle},
    {"composite_dedup_adjacent", composite_dedup_adjacent},
    {"composite_dedup_nonadjacent", composite_dedup_nonadjacent},
    {"composite_max_steps_truncation", composite_max_steps_truncation},
    {"composite_max_steps_after_nulls_duplicates", composite_max_steps_after_nulls_duplicates},
    {"composite_single_plane", composite_single_plane},
    {"composite_all_null", composite_all_null},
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
        std::fprintf(stderr, "FAIL: usage: present_planes_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: present_planes_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: present_planes_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: present_planes_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
