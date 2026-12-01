// Portable C++17 unit and header-mutation tests for
// x2w_startup::ViewTable, sampled_table_neighbor, and
// resolve_view_table (src/startup_stubs/logical_view_table.h,
// Refs #1149).
//
// The header bounds the window of title-owned descriptor memory
// that a logical GPU handle resolves to, the 12-byte records a
// draw may read from it, and the sampled neighbours of one such
// record. It needs no device, no loader and no title data: every
// case below is pure integer arithmetic over in-memory byte
// buffers (filled with memcpy), so it compiles and runs with any
// C++17 compiler. No temporary files are used. Readability is
// probed with a functor, not a lambda, and every constant the
// cases share is static constexpr, so no lambda-capture constant
// rule can bite under MSVC.
//
// Usage: logical_view_table_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a
// WILL_FAIL mutation control fails loudly instead of passing
// silently.
#include "startup_stubs/logical_view_table.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using u64 = std::uint64_t;
using u32 = std::uint32_t;

int g_failures = 0;

static constexpr u64 kWindowAddress = 0x1000;
static constexpr u64 kWindowBytes = 128;
static constexpr u64 kGpu = 0x10000000000ULL;
static constexpr u64 kCpu = 0x20000000000ULL;
static constexpr unsigned kCount = 1245184;
static constexpr unsigned kStride = 32;
static constexpr u64 kTableBytes = u64{kCount} * kStride;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_u64(const char* name, u64 got, u64 expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got 0x%llx, expected 0x%llx\n", name, what,
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(expected));
        ++g_failures;
    }
}

void expect_table(const char* name, const x2w_startup::ViewTable& got, u64 address, u64 bytes,
                  const char* what)
{
    if (got.address != address || got.bytes != bytes) {
        std::fprintf(stderr,
                     "FAIL: %s: %s: got address 0x%llx bytes 0x%llx, expected address 0x%llx "
                     "bytes 0x%llx\n",
                     name, what, static_cast<unsigned long long>(got.address),
                     static_cast<unsigned long long>(got.bytes),
                     static_cast<unsigned long long>(address),
                     static_cast<unsigned long long>(bytes));
        ++g_failures;
    }
}

void expect_record(const char* name, const x2w_startup::ViewTable& table, u64 offset, u64 size,
                   u64 expected)
{
    char what[128];
    std::snprintf(what, sizeof(what), "record(offset 0x%llx, size 0x%llx) to be 0x%llx",
                  static_cast<unsigned long long>(offset),
                  static_cast<unsigned long long>(size),
                  static_cast<unsigned long long>(expected));
    expect_u64(name, table.record(offset, size), expected, what);
}

// Records how sampled_table_neighbor used its readable probe:
// how many times it was called, and the exact pointer and size
// of the last call. The functor holds pointers to caller-owned
// state, so its operator() can stay const.
struct ReadableProbe {
    int* calls;
    const void** seen;
    std::size_t* seen_size;
    bool answer;

    bool operator()(const void* p, std::size_t n) const
    {
        if (calls != nullptr) ++*calls;
        if (seen != nullptr) *seen = p;
        if (seen_size != nullptr) *seen_size = n;
        return answer;
    }
};

void expect_neighbor(const char* name, const x2w_startup::SampledTableNeighbor& got, bool present,
                     u32 w0, u32 w1, u32 w2, const char* what)
{
    if (got.present != present || got.words[0] != w0 || got.words[1] != w1 ||
        got.words[2] != w2) {
        std::fprintf(stderr,
                     "FAIL: %s: %s: got present=%d words={0x%x, 0x%x, 0x%x}, expected "
                     "present=%d words={0x%x, 0x%x, 0x%x}\n",
                     name, what, static_cast<int>(got.present), got.words[0], got.words[1],
                     got.words[2], static_cast<int>(present), w0, w1, w2);
        ++g_failures;
    }
}

void expect_absent(const char* name, const x2w_startup::SampledTableNeighbor& got,
                   const char* what)
{
    expect_neighbor(name, got, false, 0, 0, 0, what);
}

// Nine distinct 32-bit words in a 36-byte in-memory buffer; the
// table address is the buffer address, so memcpy in the header
// reads real memory. The three 12-byte records are
// {10, 20, 30}, {40, 50, 60} and {70, 80, 90}.
void fill_words(std::uint8_t* storage)
{
    static constexpr u32 kWords[9] = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    std::memcpy(storage, kWords, sizeof(kWords));
}

x2w_startup::ViewTable words_table(std::uint8_t* storage, u64 bytes)
{
    return x2w_startup::ViewTable{
        static_cast<u64>(reinterpret_cast<std::uintptr_t>(storage)), bytes};
}

// ------------------------------------------------------- ViewTable::record

bool record_zero_address()
{
    const char* name = "record_zero_address";
    // A zero address gives no record at any offset or size, even
    // an empty record at offset zero.
    const x2w_startup::ViewTable zero{0, kWindowBytes};
    expect_record(name, zero, 0, 0, 0);
    expect_record(name, zero, 0, kStride, 0);
    expect_record(name, zero, 64, 0, 0);
    expect_record(name, zero, 64, kStride, 0);
    // The default table is zero address and zero bytes.
    const x2w_startup::ViewTable def{};
    expect_true(name, def.address == 0 && def.bytes == 0, "ViewTable{} to be address 0, bytes 0");
    expect_record(name, def, 0, 0, 0);
    expect_record(name, def, 0, kStride, 0);
    expect_record(name, def, 2 * kStride, 0, 0);
    // A zero-byte table with a nonzero address still gives no
    // record except the empty record at offset zero, which is
    // the exact end of a zero-byte window.
    const x2w_startup::ViewTable empty{kWindowAddress, 0};
    expect_record(name, empty, 0, 0, kWindowAddress);
    expect_record(name, empty, 0, 1, 0);
    expect_record(name, empty, 1, 0, 0);
    return true;
}

bool record_bounds()
{
    const char* name = "record_bounds";
    const x2w_startup::ViewTable window{kWindowAddress, kWindowBytes};
    expect_record(name, window, 0, kStride, kWindowAddress);
    expect_record(name, window, 0, kWindowBytes, kWindowAddress);
    expect_record(name, window, 96, kStride, kWindowAddress + 96);
    // Exact end: offset + size == bytes is a valid record.
    expect_record(name, window, 127, 1, kWindowAddress + 127);
    expect_record(name, window, 64, 64, kWindowAddress + 64);
    expect_record(name, window, 32, 96, kWindowAddress + 32);
    // An empty record at the exact end is valid: offset == bytes
    // and size == 0 returns address + bytes.
    expect_record(name, window, kWindowBytes, 0, kWindowAddress + kWindowBytes);
    // Past the end: offset > bytes gives no record, even empty.
    expect_record(name, window, kWindowBytes + 1, 0, 0);
    expect_record(name, window, kWindowBytes + 1, kStride, 0);
    expect_record(name, window, 200, 0, 0);
    expect_record(name, window, 200, kStride, 0);
    // Crossing the end by one byte gives no record.
    expect_record(name, window, 127, 2, 0);
    expect_record(name, window, 96, kStride + 1, 0);
    expect_record(name, window, 0, kWindowBytes + 1, 0);
    expect_record(name, window, kWindowBytes, 1, 0);
    return true;
}

bool record_overflow()
{
    const char* name = "record_overflow";
    const x2w_startup::ViewTable window{kWindowAddress, kWindowBytes};
    // size > bytes - offset must refuse, even when size <= bytes:
    // 64 > 128 - 96 == 32, and 65 > 128 - 64 == 64. A guard that
    // compared size against bytes instead of bytes - offset
    // would wrongly admit both.
    expect_record(name, window, 96, 64, 0);
    expect_record(name, window, 64, 65, 0);
    expect_record(name, window, 32, 97, 0);
    expect_record(name, window, 1, kWindowBytes, 0);
    // The same records at the exact boundary are valid.
    expect_record(name, window, 96, 32, kWindowAddress + 96);
    expect_record(name, window, 64, 64, kWindowAddress + 64);
    expect_record(name, window, 32, 96, kWindowAddress + 32);
    // SIZE_MAX / UINT64_MAX sizes must refuse without wrapping:
    // bytes - offset is computed only after offset <= bytes,
    // so it cannot underflow, and no size near the top of the
    // address space can fit in a 128-byte window.
    expect_record(name, window, 0, SIZE_MAX, 0);
    expect_record(name, window, 0, UINT64_MAX, 0);
    expect_record(name, window, 1, UINT64_MAX, 0);
    expect_record(name, window, 127, UINT64_MAX, 0);
    expect_record(name, window, 64, SIZE_MAX, 0);
    // Offsets at the top of the address space refuse outright.
    expect_record(name, window, UINT64_MAX, kStride, 0);
    expect_record(name, window, UINT64_MAX, 0, 0);
    expect_record(name, window, UINT64_MAX - 1, 1, 0);
    return true;
}

// ------------------------------------------- sampled_table_neighbor

bool neighbor_zero_increment()
{
    const char* name = "neighbor_zero_increment";
    std::uint8_t storage[36];
    fill_words(storage);
    const x2w_startup::ViewTable table = words_table(storage, sizeof(storage));
    int calls = 0;
    const void* seen = nullptr;
    std::size_t seen_size = 0;
    const ReadableProbe probe{&calls, &seen, &seen_size, true};
    // increment == 0 gives no neighbour in either direction, and
    // the readable probe is never invoked, at any offset.
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 12, 0, true, probe),
                  "increment 0, next, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 12, 0, false, probe),
                  "increment 0, prev, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 0, 0, true, probe),
                  "increment 0 at offset 0, next, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, UINT64_MAX, 0, true, probe),
                  "increment 0 at UINT64_MAX, next, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, UINT64_MAX, 0, false, probe),
                  "increment 0 at UINT64_MAX, prev, to be absent");
    expect_true(name, calls == 0, "increment 0 never to invoke readable");
    expect_true(name, seen == nullptr && seen_size == 0,
                "increment 0 never to present a pointer to readable");
    return true;
}

bool neighbor_underflow_overflow()
{
    const char* name = "neighbor_underflow_overflow";
    std::uint8_t storage[36];
    fill_words(storage);
    const x2w_startup::ViewTable table = words_table(storage, sizeof(storage));
    int calls = 0;
    const void* seen = nullptr;
    std::size_t seen_size = 0;
    const ReadableProbe probe{&calls, &seen, &seen_size, true};
    // Backward underflow: offset < increment has no previous
    // record, and readable is never invoked for it.
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 11, 12, false, probe),
                  "offset 11 < increment 12, prev, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 0, 12, false, probe),
                  "offset 0 < increment 12, prev, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 0, 1, false, probe),
                  "offset 0 < increment 1, prev, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 5, 12, false, probe),
                  "offset 5 < increment 12, prev, to be absent");
    expect_true(name, calls == 0, "backward underflow never to invoke readable");
    // offset == increment is NOT underflow: the previous record
    // is at offset zero, and it decodes.
    expect_neighbor(name, x2w_startup::sampled_table_neighbor(table, 12, 12, false, probe), true,
                    10, 20, 30, "offset == increment, prev, to decode the first record");
    expect_true(name, calls == 1, "offset == increment, prev, to invoke readable exactly once");
    // Forward overflow: offset > UINT64_MAX - increment has no
    // next record, and readable is never invoked for it.
    const int calls_before = calls;
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, UINT64_MAX, 12, true, probe),
                  "offset UINT64_MAX, increment 12, next, to be absent");
    expect_absent(name,
                  x2w_startup::sampled_table_neighbor(table, UINT64_MAX - 11, 12, true, probe),
                  "offset UINT64_MAX - 11 > UINT64_MAX - 12, next, to be absent");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, UINT64_MAX, 1, true, probe),
                  "offset UINT64_MAX, increment 1, next, to be absent");
    expect_absent(name,
                  x2w_startup::sampled_table_neighbor(table, UINT64_MAX - 1, 2, true, probe),
                  "offset UINT64_MAX - 1 > UINT64_MAX - 2, next, to be absent");
    expect_true(name, calls == calls_before,
                "forward overflow never to invoke readable");
    // offset == UINT64_MAX - increment does not overflow the
    // addition, but its neighbour is past the table, so it is
    // absent without invoking readable either.
    expect_absent(name,
                  x2w_startup::sampled_table_neighbor(table, UINT64_MAX - 12, 12, true, probe),
                  "offset UINT64_MAX - 12, next to UINT64_MAX, to be absent");
    expect_true(name, calls == calls_before,
                "a next neighbour past the table never to invoke readable");
    return true;
}

bool neighbor_bounds_readable()
{
    const char* name = "neighbor_bounds_readable";
    std::uint8_t storage[36];
    fill_words(storage);
    int calls = 0;
    const void* seen = nullptr;
    std::size_t seen_size = 0;
    const ReadableProbe probe{&calls, &seen, &seen_size, true};
    // A 12-byte window is too short for a neighbour record: the
    // previous record from offset 12 would need bytes [0, 12)
    // of an 11-byte table, and readable is never invoked.
    const x2w_startup::ViewTable short_table = words_table(storage, 11);
    expect_absent(name, x2w_startup::sampled_table_neighbor(short_table, 12, 12, false, probe),
                  "11-byte table, prev record, to be absent");
    expect_true(name, calls == 0, "an out-of-bounds prev record never to invoke readable");
    // A neighbour at the exact end of the table is out of
    // bounds: record(12, 12) in a 12-byte table needs
    // 12 <= 12 - 12 == 0, which fails.
    const x2w_startup::ViewTable exact_table = words_table(storage, 12);
    expect_absent(name, x2w_startup::sampled_table_neighbor(exact_table, 24, 12, false, probe),
                  "neighbour at offset == bytes in a 12-byte table, to be absent");
    expect_true(name, calls == 0, "a neighbour at the exact end never to invoke readable");
    // A next neighbour past a 24-byte table is out of bounds.
    const x2w_startup::ViewTable two_table = words_table(storage, 24);
    expect_absent(name, x2w_startup::sampled_table_neighbor(two_table, 12, 12, true, probe),
                  "next neighbour at offset 24 in a 24-byte table, to be absent");
    expect_true(name, calls == 0, "a next neighbour past the table never to invoke readable");
    // readable == false: the neighbour is in bounds and the
    // probe is invoked with the exact pointer and 12 bytes, but
    // nothing is decoded and the words stay zero.
    const x2w_startup::ViewTable table = words_table(storage, sizeof(storage));
    const ReadableProbe refusing{&calls, &seen, &seen_size, false};
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 12, 12, false, refusing),
                  "readable == false, prev, to be absent");
    expect_true(name, calls == 1, "readable == false, prev, to invoke readable exactly once");
    expect_true(name, seen == static_cast<const void*>(storage) && seen_size == 12,
                "readable == false, prev, to be called with the record pointer and 12 bytes");
    expect_absent(name, x2w_startup::sampled_table_neighbor(table, 12, 12, true, refusing),
                  "readable == false, next, to be absent");
    expect_true(name, calls == 2, "readable == false, next, to invoke readable exactly once");
    expect_true(name, seen == static_cast<const void*>(storage + 24) && seen_size == 12,
                "readable == false, next, to be called with the record pointer and 12 bytes");
    return true;
}

bool neighbor_valid_words()
{
    const char* name = "neighbor_valid_words";
    std::uint8_t storage[36];
    fill_words(storage);
    const x2w_startup::ViewTable table = words_table(storage, sizeof(storage));
    int calls = 0;
    const void* seen = nullptr;
    std::size_t seen_size = 0;
    const ReadableProbe probe{&calls, &seen, &seen_size, true};
    // Valid previous neighbours decode all three uint32_t words.
    expect_neighbor(name, x2w_startup::sampled_table_neighbor(table, 12, 12, false, probe), true,
                    10, 20, 30, "prev from offset 12 to decode {10, 20, 30}");
    expect_neighbor(name, x2w_startup::sampled_table_neighbor(table, 24, 12, false, probe), true,
                    40, 50, 60, "prev from offset 24 to decode {40, 50, 60}");
    expect_neighbor(name, x2w_startup::sampled_table_neighbor(table, 36, 12, false, probe), true,
                    70, 80, 90, "prev from offset 36 to decode {70, 80, 90}");
    // Valid next neighbours decode all three uint32_t words.
    expect_neighbor(name, x2w_startup::sampled_table_neighbor(table, 0, 12, true, probe), true,
                    40, 50, 60, "next from offset 0 to decode {40, 50, 60}");
    expect_neighbor(name, x2w_startup::sampled_table_neighbor(table, 12, 12, true, probe), true,
                    70, 80, 90, "next from offset 12 to decode {70, 80, 90}");
    // A non-12 increment steps by that many bytes: from offset
    // 12 with increment 4, the previous record starts at offset
    // 8, which is the second word of the first record.
    std::uint8_t storage4[36];
    fill_words(storage4);
    const x2w_startup::ViewTable table4 = words_table(storage4, sizeof(storage4));
    expect_neighbor(name, x2w_startup::sampled_table_neighbor(table4, 12, 4, false, probe), true,
                    30, 40, 50, "prev with increment 4 to decode {30, 40, 50}");
    expect_true(name, calls == 6, "six valid neighbours to invoke readable six times");
    expect_true(name, seen == static_cast<const void*>(storage4 + 8) && seen_size == 12,
                "the last valid neighbour to be called with its record pointer and 12 bytes");
    return true;
}

// ------------------------------------------------- resolve_view_table

bool resolve_zero_fields()
{
    const char* name = "resolve_zero_fields";
    // Each zero field alone, and all together, give no window.
    expect_table(name, x2w_startup::resolve_view_table(0, kCpu, kCount, kStride, kGpu), 0, 0,
                 "gpu == 0 to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, 0, kCount, kStride, kGpu), 0, 0,
                 "cpu == 0 to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, 0, kStride, kGpu), 0, 0,
                 "count == 0 to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, kCount, 0, kGpu), 0, 0,
                 "stride == 0 to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(0, 0, 0, 0, 0), 0, 0,
                 "all zero fields to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(0, 0, kCount, kStride, kGpu), 0, 0,
                 "gpu == 0 and cpu == 0 to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, 0, 0, kGpu), 0, 0,
                 "count == 0 and stride == 0 to resolve to nothing");
    // A zero count still gives nothing even with a handle that
    // would otherwise be the base of the table.
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, 0, kStride, kGpu + kStride),
                 0, 0, "count == 0 with a later handle to resolve to nothing");
    return true;
}

bool resolve_cpu_overflow()
{
    const char* name = "resolve_cpu_overflow";
    // cpu > UINT64_MAX - bytes must refuse: the table would run
    // past the top of the address space.
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, UINT64_MAX - kTableBytes + 1, kCount,
                                                 kStride, kGpu),
                 0, 0, "cpu one past UINT64_MAX - bytes to resolve to nothing");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, UINT64_MAX, kCount, kStride, kGpu), 0, 0,
                 "cpu == UINT64_MAX to resolve to nothing");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, UINT64_MAX - kTableBytes + 1, kCount,
                                                 kStride, kGpu + kStride),
                 0, 0, "cpu overflow with a mid-table handle to resolve to nothing");
    // The exact top boundary is valid: memory may end exactly
    // at UINT64_MAX.
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, UINT64_MAX - kTableBytes, kCount, kStride,
                                                 kGpu),
                 UINT64_MAX - kTableBytes, kTableBytes,
                 "cpu == UINT64_MAX - bytes to resolve to the full table");
    // The largest heap (UINT_MAX * UINT_MAX bytes) shows the
    // same guard in 64-bit arithmetic.
    static constexpr u64 kLargest = u64{UINT_MAX} * UINT_MAX;
    expect_table(name,
                 x2w_startup::resolve_view_table(0x1000, UINT64_MAX - kLargest + 1, UINT_MAX,
                                                 UINT_MAX, 0x1000),
                 0, 0, "largest heap one past UINT64_MAX - bytes to resolve to nothing");
    expect_table(name,
                 x2w_startup::resolve_view_table(0x1000, UINT64_MAX - kLargest, UINT_MAX,
                                                 UINT_MAX, 0x1000),
                 UINT64_MAX - kLargest, kLargest,
                 "largest heap ending exactly at UINT64_MAX to resolve to the full table");
    return true;
}

bool resolve_handle_offset()
{
    const char* name = "resolve_handle_offset";
    // handle < gpu gives no window, even where the unsigned
    // difference would land on a record.
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu - 1), 0,
                 0, "handle one below gpu to resolve to nothing");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu - kStride), 0,
                 0, "handle one record below gpu to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, 0), 0, 0,
                 "handle 0 below gpu to resolve to nothing");
    // Below a heap at the top of the address space, even where
    // the unsigned difference would land on a record.
    expect_table(name,
                 x2w_startup::resolve_view_table(UINT64_MAX - 63, kCpu, 16, kStride, 0xC0), 0, 0,
                 "handle below a top-of-address heap to resolve to nothing");
    // offset >= bytes gives no window, including offset == bytes.
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu + kTableBytes),
                 0, 0, "offset == bytes to resolve to nothing");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride,
                                                 kGpu + 2 * kTableBytes),
                 0, 0, "offset far past bytes to resolve to nothing");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride,
                                                 kGpu + kTableBytes + kStride),
                 0, 0, "offset one record past bytes to resolve to nothing");
    // offset % stride != 0 gives no window: a handle inside a
    // record is not a record start.
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu + kStride + 8),
                 0, 0, "offset stride + 8 to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu + 1), 0,
                 0, "offset 1 to resolve to nothing");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride,
                                                 kGpu + kTableBytes - 1),
                 0, 0, "offset bytes - 1 to resolve to nothing");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, 4, 48, kGpu + 64), 0, 0,
                 "offset 64 in a stride-48 table to resolve to nothing");
    return true;
}

bool resolve_valid_narrowing()
{
    const char* name = "resolve_valid_narrowing";
    // The base handle resolves to the full table.
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu), kCpu,
                 kTableBytes, "base handle to resolve to {cpu, bytes}");
    // A mid-table handle narrows both fields: the window starts
    // at cpu + offset and runs only to the logical end.
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu + kStride),
                 kCpu + kStride, kTableBytes - kStride,
                 "second record to resolve to {cpu + stride, bytes - stride}");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride,
                                                 kGpu + kTableBytes - kStride),
                 kCpu + kTableBytes - kStride, kStride,
                 "last record to resolve to {cpu + bytes - stride, stride}");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, 1, kStride, kGpu), kCpu,
                 kStride, "one-record heap to resolve to {cpu, stride}");
    expect_table(name, x2w_startup::resolve_view_table(kGpu, kCpu, 4, 48, kGpu + 96), kCpu + 96,
                 96, "stride-48 mid-table handle to resolve to {cpu + 96, 96}");
    // A 64-bit count * stride product above 4 GiB: 134217729
    // records of 32 bytes are 4294967328 bytes, and the second
    // record still narrows to bytes - stride.
    static constexpr unsigned kBigCount = 134217729;
    static constexpr u64 kBigBytes = u64{kBigCount} * kStride;
    expect_true(name, kBigBytes > 0x100000000ULL, "the big table to exceed 4 GiB");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kBigCount, kStride, kGpu), kCpu,
                 kBigBytes, "big-table base handle to resolve to {cpu, bytes > 4 GiB}");
    expect_table(name,
                 x2w_startup::resolve_view_table(kGpu, kCpu, kBigCount, kStride, kGpu + kStride),
                 kCpu + kStride, kBigBytes - kStride,
                 "big-table second record to resolve to {cpu + stride, bytes - stride}");
    // Through both: the final logical record, and nothing beyond it.
    const x2w_startup::ViewTable last =
        x2w_startup::resolve_view_table(kGpu, kCpu, kCount, kStride, kGpu + kTableBytes - kStride);
    expect_table(name, last, kCpu + kTableBytes - kStride, kStride,
                 "last logical record to resolve to {cpu + bytes - stride, stride}");
    expect_record(name, last, 0, kStride, kCpu + kTableBytes - kStride);
    expect_record(name, last, kStride, kStride, 0);
    expect_record(name, last, 0, kStride + 1, 0);
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"record_zero_address", record_zero_address},
    {"record_bounds", record_bounds},
    {"record_overflow", record_overflow},
    {"neighbor_zero_increment", neighbor_zero_increment},
    {"neighbor_underflow_overflow", neighbor_underflow_overflow},
    {"neighbor_bounds_readable", neighbor_bounds_readable},
    {"neighbor_valid_words", neighbor_valid_words},
    {"resolve_zero_fields", resolve_zero_fields},
    {"resolve_cpu_overflow", resolve_cpu_overflow},
    {"resolve_handle_offset", resolve_handle_offset},
    {"resolve_valid_narrowing", resolve_valid_narrowing},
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
        std::fprintf(stderr, "FAIL: usage: logical_view_table_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: logical_view_table_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: logical_view_table_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: logical_view_table_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
