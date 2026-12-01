// Portable C++17 unit, boundary, exception-safety, and header-mutation
// tests for x2w_startup::AddressIndex, address_span_touches, and
// store_indexed (src/startup_stubs/resource_address_index.h, Refs #1149).
//
// The index narrows address lookups to the resources near an address:
// entries live in two groups split at 64 KiB extents, a backward scan
// walks older entries behind the lookup address up to the group's
// max_extent, and store_indexed keeps the record table and the index
// in step when the record insert throws. It needs no device, no
// graphics API and no Windows header: every case below is pure
// integer and container arithmetic over a fresh index, so it compiles
// and runs with any C++17 compiler.
//
// Usage: resource_address_index_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a WILL_FAIL
// mutation control fails loudly instead of passing silently.
#include "startup_stubs/resource_address_index.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

using x2w_startup::AddressIndex;
using x2w_startup::address_span_touches;
using x2w_startup::store_indexed;

using Index = AddressIndex<int>;
const std::uint64_t kMax = (std::numeric_limits<std::uint64_t>::max)();

int g_failures = 0;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_size(const char* name, std::size_t got, std::size_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s to be %zu, got %zu\n", name, what, expected, got);
        ++g_failures;
    }
}

// Keys visited by for_each_reaching(from, span), in visit order.
std::vector<int> reaching(const Index& index, std::uint64_t from, std::uint64_t span)
{
    std::vector<int> seen;
    index.for_each_reaching(from, span, [&seen](int key) {
        seen.push_back(key);
        return false;
    });
    return seen;
}

void expect_keys(const char* name, std::vector<int> got, std::vector<int> expected, const char* what)
{
    std::sort(got.begin(), got.end());
    std::sort(expected.begin(), expected.end());
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s to visit [", name, what);
        for (std::size_t i = 0; i < expected.size(); ++i)
            std::fprintf(stderr, "%s%d", i ? ", " : "", expected[i]);
        std::fprintf(stderr, "], got [");
        for (std::size_t i = 0; i < got.size(); ++i)
            std::fprintf(stderr, "%s%d", i ? ", " : "", got[i]);
        std::fprintf(stderr, "]\n");
        ++g_failures;
    }
}

template <typename F>
void expect_throws_runtime(const char* name, F&& f, const char* what)
{
    try {
        f();
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()) != "injected insert failure") {
            std::fprintf(stderr, "FAIL: %s: %s: runtime_error message was %s, expected "
                                 "\"injected insert failure\"\n",
                         name, what, e.what());
            ++g_failures;
        }
        return;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s: %s: wrong exception type: %s\n", name, what, e.what());
        ++g_failures;
        return;
    }
    std::fprintf(stderr, "FAIL: %s: %s: expected std::runtime_error(\"injected insert failure\"), "
                         "no exception thrown\n",
                 name, what);
    ++g_failures;
}

// A Records table for store_indexed whose insert_or_assign throws on
// demand, so the rollback path can be exercised without allocation
// failure injection.
struct ThrowingRecords {
    std::map<int, int> values;
    bool throw_on_insert = false;
    std::map<int, int>::iterator find(const int& key) { return values.find(key); }
    std::map<int, int>::iterator end() { return values.end(); }
    void insert_or_assign(const int& key, const int& info)
    {
        if (throw_on_insert) throw std::runtime_error("injected insert failure");
        values.insert_or_assign(key, info);
    }
    bool contains_key(int key) const { return values.find(key) != values.end(); }
};

// ------------------------------------------------------- address_span_touches

bool touches_null_base_rejected()
{
    const char* name = "touches_null_base_rejected";
    // A null base never touches, even when the span covers 0 or a huge range.
    expect_true(name, !address_span_touches(0, 1, 0, 0), "base 0, span 1 to be rejected");
    expect_true(name, !address_span_touches(0, 1, 0, 1), "base 0, bytes 1 to be rejected");
    expect_true(name, !address_span_touches(0, kMax, 0, kMax), "base 0, huge span to be rejected");
    expect_true(name, !address_span_touches(100, 50, 0, 1000), "base 0, span past 0 to be rejected");
    expect_true(name, !address_span_touches(0, 100, 0, 100), "base 0, span from 0 to be rejected");
    return true;
}

bool touches_unknown_size_zero_bytes()
{
    const char* name = "touches_unknown_size_zero_bytes";
    // A resource of unknown size (bytes == 0) is touched only at its base:
    // the span must reach the base from at or below it.
    expect_true(name, address_span_touches(1000, 1, 1000, 0), "address == base, span 1 to touch");
    expect_true(name, address_span_touches(999, 2, 1000, 0), "base - address 1 < span 2 to touch");
    expect_true(name, address_span_touches(500, 501, 1000, 0), "base - address 500 < span 501 to touch");
    expect_true(name, address_span_touches(0, kMax, 1000, 0), "a huge span from 0 to touch");
    expect_true(name, !address_span_touches(999, 1, 1000, 0), "base - address == span to miss");
    expect_true(name, !address_span_touches(500, 500, 1000, 0), "base - address == span to miss");
    expect_true(name, !address_span_touches(1000, 0, 1000, 0), "span 0 to miss even at the base");
    expect_true(name, !address_span_touches(1001, 100, 1000, 0), "address > base to miss");
    expect_true(name, !address_span_touches(1001, 1, 1000, 0), "address > base, span 1 to miss");
    return true;
}

bool touches_span_end_edges()
{
    const char* name = "touches_span_end_edges";
    // base 1000, bytes 100: [address, address + span) meets [1000, 1100).
    expect_true(name, !address_span_touches(900, 100, 1000, 100),
                "address + span == base to miss");
    expect_true(name, address_span_touches(900, 101, 1000, 100),
                "address + span == base + 1 to touch");
    expect_true(name, !address_span_touches(1100, 1, 1000, 100),
                "address == base + bytes to miss");
    expect_true(name, address_span_touches(1099, 1, 1000, 100),
                "address == base + bytes - 1 to touch");
    expect_true(name, !address_span_touches(1000, 0, 1000, 100),
                "span 0 at the base to miss");
    expect_true(name, address_span_touches(1000, 1, 1000, 100),
                "span 1 at the base to touch");
    return true;
}

bool touches_inside_before_after()
{
    const char* name = "touches_inside_before_after";
    // base 1000, bytes 100: inside the range, a span reaching in from
    // below, and a span starting past the end.
    expect_true(name, address_span_touches(1050, 1, 1000, 100), "an address inside to touch");
    expect_true(name, address_span_touches(1000, 1, 1000, 100), "the base itself to touch");
    expect_true(name, address_span_touches(900, 101, 1000, 100), "a span reaching the base to touch");
    expect_true(name, !address_span_touches(900, 50, 1000, 100), "a span stopping short to miss");
    expect_true(name, !address_span_touches(1200, 1, 1000, 100), "an address past the end to miss");
    expect_true(name, address_span_touches(1099, 1, 1000, 100), "the last byte to touch");
    expect_true(name, address_span_touches(0, kMax, 1000, 100), "a huge span from 0 to touch");
    return true;
}

// ------------------------------------------------------------------ insert

bool insert_duplicate_noop()
{
    const char* name = "insert_duplicate_noop";
    Index index;
    index.insert(4096, 64, 7);
    index.insert(4096, 64, 7);
    expect_size(name, index.size(), 1, "a duplicate (base, key, extent) to be a no-op");
    expect_true(name, index.contains(4096, 7), "the duplicate to stay present");
    index.insert(8192, 32, 8);
    index.insert(4096, 64, 7);
    expect_size(name, index.size(), 2, "a duplicate after another insert to stay a no-op");
    expect_keys(name, reaching(index, 4096, 1), {7}, "the base to reach only key 7");
    return true;
}

bool insert_upgrade_across_bucket_boundary()
{
    const char* name = "insert_upgrade_across_bucket_boundary";
    // 65536 (64 * 1024) is the last small extent; 65537 is the first large one.
    static constexpr std::uint64_t kSmall = 64 * 1024;
    static constexpr std::uint64_t kLarge = 64 * 1024 + 1;
    Index index;
    index.insert(4096, kSmall, 7);
    expect_size(name, index.size(), 1, "the small insert to add one entry");
    expect_keys(name, reaching(index, 4096 + kSmall - 1, 1), {7}, "the last small byte to reach");
    expect_keys(name, reaching(index, 4096 + kSmall, 1), {}, "one past the small extent to miss");
    index.insert(4096, kLarge, 7);
    expect_size(name, index.size(), 1, "the upgrade across the boundary to migrate, not duplicate");
    expect_true(name, index.contains(4096, 7), "the upgraded entry to stay present");
    expect_keys(name, reaching(index, 4096 + kSmall, 1), {7}, "the new last byte to reach");
    index.insert(4096, kSmall, 7);
    expect_size(name, index.size(), 1, "the downgrade back to migrate, not duplicate");
    expect_keys(name, reaching(index, 4096 + kSmall, 1), {}, "one past the small extent to miss again");
    expect_keys(name, reaching(index, 4096 + kSmall - 1, 1), {7}, "the last small byte to reach again");
    return true;
}

bool insert_replace_same_group_extent()
{
    const char* name = "insert_replace_same_group_extent";
    Index index;
    index.insert(8192, 10, 3);
    expect_keys(name, reaching(index, 8192 + 7, 1), {3}, "offset 7 of extent 10 to reach");
    index.insert(8192, 5, 3);
    expect_size(name, index.size(), 1, "a same-group re-note to replace, not duplicate");
    expect_keys(name, reaching(index, 8192 + 7, 1), {}, "offset 7 of extent 5 to miss");
    expect_keys(name, reaching(index, 8192 + 4, 1), {3}, "offset 4 of extent 5 to reach");
    index.insert(8192, 12, 3);
    expect_size(name, index.size(), 1, "a same-group grow to replace, not duplicate");
    expect_keys(name, reaching(index, 8192 + 11, 1), {3}, "offset 11 of extent 12 to reach");
    expect_keys(name, reaching(index, 8192 + 12, 1), {}, "offset 12 of extent 12 to miss");
    return true;
}

// ------------------------------------------------------------------- erase

bool erase_exact_pair()
{
    const char* name = "erase_exact_pair";
    Index index;
    index.insert(4096, 64, 1);
    index.insert(8192, 64, 1);
    index.insert(4096, 32, 2);
    index.erase(4096, 1);
    expect_true(name, !index.contains(4096, 1), "the erased (base, key) to be gone");
    expect_true(name, index.contains(8192, 1), "the same key at another base to stay");
    expect_true(name, index.contains(4096, 2), "another key at the same base to stay");
    expect_size(name, index.size(), 2, "erase to remove exactly one entry");
    expect_keys(name, reaching(index, 4096, 1), {2}, "the base to reach only the other key");
    return true;
}

bool erase_missing_noop()
{
    const char* name = "erase_missing_noop";
    Index index;
    index.insert(4096, 64, 1);
    index.insert(4096, 32, 2);
    index.erase(8192, 1);
    index.erase(4096, 9);
    index.erase(8192, 9);
    expect_size(name, index.size(), 2, "erasing missing pairs to be a no-op");
    expect_true(name, index.contains(4096, 1), "key 1 to stay after missing erases");
    expect_true(name, index.contains(4096, 2), "key 2 to stay after missing erases");
    Index empty;
    empty.erase(0, 0);
    expect_size(name, empty.size(), 0, "erasing from an empty index to be a no-op");
    return true;
}

// ---------------------------------------------------------- for_each_reaching

bool reaching_forward_range_edges()
{
    const char* name = "reaching_forward_range_edges";
    Index index;
    index.insert(1000, 10, 1);
    index.insert(1099, 1, 2);
    index.insert(1100, 10, 3);
    // [from, from + span) = [1000, 1100): bases 1000 and 1099 match, 1100 does not.
    expect_keys(name, reaching(index, 1000, 100), {1, 2}, "bases inside [from, to) to match");
    expect_keys(name, reaching(index, 1000, 1), {1}, "span 1 at from to match only the base at from");
    expect_keys(name, reaching(index, 1099, 1), {2}, "span 1 at 1099 to match only that base");
    expect_keys(name, reaching(index, 1100, 1), {3}, "span 1 at 1100 to match only that base");
    return true;
}

bool reaching_entry_before_from_spanning()
{
    const char* name = "reaching_entry_before_from_spanning";
    {
        Index index;
        index.insert(900, 200, 3);
        expect_keys(name, reaching(index, 1000, 1), {3}, "an entry spanning from to match");
    }
    {
        // A second, larger entry lifts max_extent past the exact end, so
        // the backward scan must still refuse the entry ending at from:
        // both [0, 1000) and [900, 1000) end exactly at from.
        Index index;
        index.insert(0, 1000, 1);
        index.insert(900, 100, 2);
        expect_keys(name, reaching(index, 1000, 1), {},
                    "entries ending exactly at from to miss even with a raised max_extent");
    }
    {
        Index index;
        index.insert(900, 100, 2);
        expect_keys(name, reaching(index, 1000, 1), {}, "from - base == extent to miss");
    }
    {
        Index index;
        index.insert(900, 99, 2);
        expect_keys(name, reaching(index, 1000, 1), {}, "from - base > extent to miss");
    }
    return true;
}

bool reaching_backward_over_shorter_to_older_larger_small_group()
{
    const char* name = "reaching_backward_over_shorter_to_older_larger_small_group";
    Index index;
    // The larger, older entry goes in first, so a max_extent that only
    // kept the latest extent would stop the backward scan at the short one.
    index.insert(500, 2000, 2);
    index.insert(1000, 100, 1);
    expect_keys(name, reaching(index, 1500, 1), {2},
                "the older larger entry to be found behind the shorter one");
    expect_keys(name, reaching(index, 1050, 1), {1, 2},
                "both entries to match where both span from");
    expect_keys(name, reaching(index, 1100, 1), {2},
                "only the larger entry to span the short one's end");
    return true;
}

bool reaching_backward_over_shorter_to_older_larger_large_group()
{
    const char* name = "reaching_backward_over_shorter_to_older_larger_large_group";
    Index index;
    // Same shape in the large group (extents above 64 KiB): the older
    // entry goes in first, so the group's max_extent must survive the
    // shorter, newer insert.
    index.insert(10000, 200000, 4);
    index.insert(100000, 66000, 3);
    expect_keys(name, reaching(index, 170000, 1), {4},
                "the older larger entry to be found behind the shorter one");
    expect_keys(name, reaching(index, 160000, 1), {3, 4},
                "both large entries to match where both span from");
    expect_keys(name, reaching(index, 166000, 1), {4},
                "only the larger entry to span the short one's end");
    return true;
}

bool reaching_max_extent_cutoff()
{
    const char* name = "reaching_max_extent_cutoff";
    Index index;
    index.insert(0, 10, 1);
    index.insert(1000, 10, 2);
    // from is far beyond both entries: the backward scan stops at the
    // max_extent cutoff instead of walking the whole group.
    expect_keys(name, reaching(index, 100000, 1), {}, "far entries to be cut off");
    expect_keys(name, reaching(index, 100000, 1000), {}, "a far span to be cut off");
    expect_keys(name, reaching(index, 1010, 1), {}, "from at an entry's exact end to miss");
    expect_keys(name, reaching(index, 1009, 1), {2}, "the last byte of an entry to match");
    return true;
}

bool reaching_overflow_span_clamps()
{
    const char* name = "reaching_overflow_span_clamps";
    // span > UINT64_MAX - from clamps the end to UINT64_MAX instead of
    // wrapping: entries just below the top still match.
    static constexpr std::uint64_t kFrom = kMax - 10;
    Index index;
    index.insert(kFrom, 1, 1);
    index.insert(kMax - 5, 1, 2);
    index.insert(kMax - 1, 1, 3);
    expect_keys(name, reaching(index, kFrom, 100), {1, 2, 3},
                "a clamping span to reach entries below UINT64_MAX");
    {
        Index wrapped;
        wrapped.insert(kMax - 1, 1, 9);
        expect_keys(name, reaching(wrapped, 1, kMax), {9},
                    "a span of UINT64_MAX from 1 to reach the top entry");
    }
    return true;
}

bool reaching_early_stop()
{
    const char* name = "reaching_early_stop";
    Index index;
    index.insert(1000, 10, 1);
    index.insert(1001, 10, 2);
    int calls = 0;
    index.for_each_reaching(1000, 10, [&calls](int key) {
        (void)key;
        ++calls;
        return true;
    });
    expect_true(name, calls == 1, "a callback returning true to stop after one call");
    return true;
}

bool reaching_multiple_keys_same_base()
{
    const char* name = "reaching_multiple_keys_same_base";
    Index index;
    index.insert(5000, 10, 1);
    index.insert(5000, 20, 2);
    index.insert(5000, 30, 3);
    expect_keys(name, reaching(index, 5000, 1), {1, 2, 3}, "all keys at one base to match");
    expect_keys(name, reaching(index, 5025, 1), {3},
                "only the longest entry at the base to span offset 25");
    expect_keys(name, reaching(index, 5015, 1), {2, 3},
                "the two longer entries at the base to span offset 15");
    return true;
}

bool reaching_empty_index()
{
    const char* name = "reaching_empty_index";
    Index index;
    expect_keys(name, reaching(index, 1234, 56), {}, "an empty index to visit nothing");
    expect_keys(name, reaching(index, 0, 0), {}, "an empty index with span 0 to visit nothing");
    return true;
}

// ------------------------------------------------------------- store_indexed

bool store_indexed_base_zero_not_indexed()
{
    const char* name = "store_indexed_base_zero_not_indexed";
    Index index;
    ThrowingRecords records;
    store_indexed(index, records, 5, 0, 64, 42);
    expect_true(name, records.contains_key(5), "base 0 to still write the record");
    expect_true(name, records.values.at(5) == 42, "the record to hold the info");
    expect_true(name, !index.contains(0, 5), "base 0 to write no index entry");
    expect_size(name, index.size(), 0, "base 0 to leave the index empty");
    expect_keys(name, reaching(index, 0, 100), {}, "base 0 to be unreachable by lookup");
    return true;
}

bool store_indexed_success_and_replace()
{
    const char* name = "store_indexed_success_and_replace";
    Index index;
    ThrowingRecords records;
    store_indexed(index, records, 5, 4096, 64, 42);
    expect_true(name, index.contains(4096, 5), "a stored key to be indexed");
    expect_true(name, records.values.at(5) == 42, "a stored key to be recorded");
    store_indexed(index, records, 5, 4096, 64, 43);
    expect_true(name, records.values.at(5) == 43, "replacing a record to update its info");
    expect_size(name, index.size(), 1, "replacing a record to keep one index entry");
    // A re-note to another base adds an entry there: insert() only
    // replaces the entry the key already has at that base, and entries
    // stay until the caller erases them, so the old base stays indexed.
    store_indexed(index, records, 5, 8192, 32, 44);
    expect_true(name, index.contains(8192, 5), "a re-noted key to be indexed at the new base");
    expect_true(name, index.contains(4096, 5), "a re-noted key to keep the old base indexed");
    expect_size(name, index.size(), 2, "a re-note to another base to add an entry");
    expect_true(name, records.values.at(5) == 44, "a re-noted record to hold the new info");
    return true;
}

bool store_indexed_throw_new_key_rolls_back()
{
    const char* name = "store_indexed_throw_new_key_rolls_back";
    Index index;
    ThrowingRecords records;
    store_indexed(index, records, 1, 4096, 64, 10);
    records.throw_on_insert = true;
    expect_throws_runtime(name,
                          [&] { store_indexed(index, records, 7, 8192, 64, 70); },
                          "a throwing insert to propagate");
    expect_true(name, !index.contains(8192, 7), "the rolled-back key to leave the index");
    expect_size(name, index.size(), 1, "the rollback to leave only the pre-existing entry");
    expect_true(name, index.contains(4096, 1), "the pre-existing entry to survive the rollback");
    expect_true(name, !records.contains_key(7), "the rolled-back key to leave the records");
    expect_true(name, records.values.at(1) == 10, "the pre-existing record to survive the rollback");
    records.throw_on_insert = false;
    store_indexed(index, records, 7, 8192, 64, 70);
    expect_true(name, index.contains(8192, 7), "the retry after the rollback to index");
    expect_true(name, records.values.at(7) == 70, "the retry after the rollback to record");
    return true;
}

bool store_indexed_throw_known_key_keeps_index()
{
    const char* name = "store_indexed_throw_known_key_keeps_index";
    Index index;
    ThrowingRecords records;
    store_indexed(index, records, 5, 4096, 64, 42);
    records.throw_on_insert = true;
    expect_throws_runtime(name,
                          [&] { store_indexed(index, records, 5, 4096, 64, 99); },
                          "a throwing replace to propagate");
    expect_true(name, index.contains(4096, 5), "a known key to keep its index entry on failure");
    expect_size(name, index.size(), 1, "a failed replace to keep one index entry");
    expect_true(name, records.values.at(5) == 42, "a failed replace to keep the old info");
    records.throw_on_insert = false;
    store_indexed(index, records, 5, 4096, 64, 99);
    expect_true(name, records.values.at(5) == 99, "the retry after the failure to update the info");
    return true;
}

bool store_indexed_throw_base_zero_records_unchanged()
{
    const char* name = "store_indexed_throw_base_zero_records_unchanged";
    Index index;
    ThrowingRecords records;
    store_indexed(index, records, 1, 4096, 64, 10);
    records.throw_on_insert = true;
    expect_throws_runtime(name,
                          [&] { store_indexed(index, records, 9, 0, 64, 1); },
                          "a throwing base-0 insert to propagate");
    expect_true(name, !records.contains_key(9), "a failed base-0 insert to leave the records");
    expect_true(name, records.values.at(1) == 10, "a failed base-0 insert to keep other records");
    expect_size(name, index.size(), 1, "a failed base-0 insert to leave the index");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"touches_null_base_rejected", touches_null_base_rejected},
    {"touches_unknown_size_zero_bytes", touches_unknown_size_zero_bytes},
    {"touches_span_end_edges", touches_span_end_edges},
    {"touches_inside_before_after", touches_inside_before_after},
    {"insert_duplicate_noop", insert_duplicate_noop},
    {"insert_upgrade_across_bucket_boundary", insert_upgrade_across_bucket_boundary},
    {"insert_replace_same_group_extent", insert_replace_same_group_extent},
    {"erase_exact_pair", erase_exact_pair},
    {"erase_missing_noop", erase_missing_noop},
    {"reaching_forward_range_edges", reaching_forward_range_edges},
    {"reaching_entry_before_from_spanning", reaching_entry_before_from_spanning},
    {"reaching_backward_over_shorter_to_older_larger_small_group",
     reaching_backward_over_shorter_to_older_larger_small_group},
    {"reaching_backward_over_shorter_to_older_larger_large_group",
     reaching_backward_over_shorter_to_older_larger_large_group},
    {"reaching_max_extent_cutoff", reaching_max_extent_cutoff},
    {"reaching_overflow_span_clamps", reaching_overflow_span_clamps},
    {"reaching_early_stop", reaching_early_stop},
    {"reaching_multiple_keys_same_base", reaching_multiple_keys_same_base},
    {"reaching_empty_index", reaching_empty_index},
    {"store_indexed_base_zero_not_indexed", store_indexed_base_zero_not_indexed},
    {"store_indexed_success_and_replace", store_indexed_success_and_replace},
    {"store_indexed_throw_new_key_rolls_back", store_indexed_throw_new_key_rolls_back},
    {"store_indexed_throw_known_key_keeps_index", store_indexed_throw_known_key_keeps_index},
    {"store_indexed_throw_base_zero_records_unchanged",
     store_indexed_throw_base_zero_records_unchanged},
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
        std::fprintf(stderr, "FAIL: usage: resource_address_index_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: resource_address_index_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: resource_address_index_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: resource_address_index_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
