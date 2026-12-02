// Portable C++17 unit and header-mutation tests for
// x2w_root_constants::Store
// (src/startup_stubs/root_constant_store.h, Refs #1149).
//
// The header keeps the 32-bit compute root arguments a
// recorded command list holds (list slots 37 and 39; the
// graphics slot 40 keeps its own words): 16 root parameters
// of 8 words each, with one bound bit per word so a later
// dispatch can tell "set to 0" from "never set". A write
// that starts past those limits is dropped and one that runs
// past them is cut off at the end of the parameter, so the
// caller can log either case. It needs no device, no loader
// and no title data: every case below is pure integer work
// over an in-memory store, so it compiles and runs with any
// C++17 compiler. No temporary files are used, and every
// constant the cases share is static constexpr, so no
// lambda-capture constant rule can bite under MSVC.
//
// Usage: root_constant_store_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a
// WILL_FAIL mutation control fails loudly instead of passing
// silently.
#include "startup_stubs/root_constant_store.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

using x2w_root_constants::Result;
using x2w_root_constants::Store;
using x2w_root_constants::parameter_count;
using x2w_root_constants::words_per_parameter;

int g_failures = 0;

static constexpr std::uint32_t kData[8] = {11, 22, 33, 44, 55, 66, 77, 88};
static constexpr std::uint32_t kData9[9] = {11, 22, 33, 44, 55, 66, 77, 88, 99};
static constexpr unsigned kBadParam = std::numeric_limits<unsigned>::max();
static constexpr unsigned kBadOffset = std::numeric_limits<unsigned>::max();

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_result(const char* name, Result got, Result want, const char* what)
{
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: %s: got result %d, expected %d\n", name, what,
                     static_cast<int>(got), static_cast<int>(want));
        ++g_failures;
    }
}

void expect_word(const char* name, const Store& store, int parameter, int offset,
                 std::uint32_t want, const char* what)
{
    const std::uint32_t got = store.word(parameter, offset);
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: %s: word(%d, %d) got %u, expected %u\n", name, what,
                     parameter, offset, got, want);
        ++g_failures;
    }
}

void expect_bound(const char* name, const Store& store, unsigned parameter, unsigned offset,
                  unsigned count, bool want, const char* what)
{
    const bool got = store.is_bound(parameter, offset, count);
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: %s: is_bound(%u, %u, %u) got %d, expected %d\n", name,
                     what, parameter, offset, count, static_cast<int>(got),
                     static_cast<int>(want));
        ++g_failures;
    }
}

void expect_all_zero(const char* name, const Store& store, const char* what)
{
    for (unsigned p = 0; p < parameter_count; ++p) {
        for (unsigned o = 0; o < words_per_parameter; ++o) {
            expect_word(name, store, static_cast<int>(p), static_cast<int>(o), 0, what);
            expect_bound(name, store, p, o, 1, false, what);
        }
    }
}

// ------------------------------------------------------------ constants

bool constants()
{
    const char* name = "constants";
    // The store keeps 16 root parameters of 8 words each.
    expect_true(name, parameter_count == 16, "parameter_count to be 16");
    expect_true(name, words_per_parameter == 8, "words_per_parameter to be 8");
    expect_true(name, Result::stored != Result::truncated && Result::truncated != Result::dropped &&
                         Result::stored != Result::dropped,
                "stored, truncated and dropped to be distinct results");
    // A default store holds nothing: every word reads 0 and
    // no word is bound.
    const Store store;
    expect_all_zero(name, store, "a default store to hold no words and no bound bits");
    expect_bound(name, store, 0, 0, 8, false, "a default store to bind no full row");
    expect_bound(name, store, 15, 0, 8, false, "a default store to bind no last row");
    return true;
}

// ------------------------------------------------------------------ clear

bool clear()
{
    const char* name = "clear";
    Store store;
    // Clearing a fresh store is a no-op.
    store.clear();
    expect_all_zero(name, store, "clearing a fresh store to leave it empty");
    // Fill the first, a middle and the last parameter, then
    // clear: every word reads 0 and no word stays bound.
    expect_result(name, store.set(0, 8, kData, 0), Result::stored, "filling parameter 0");
    expect_result(name, store.set(7, 4, kData, 3), Result::stored, "filling parameter 7 at offset 3");
    expect_result(name, store.set_one(15, 0x5a5a5a5aU, 7), Result::stored,
                  "filling the last word of parameter 15");
    expect_word(name, store, 0, 7, 88, "parameter 0 to hold its last word before clear");
    expect_word(name, store, 15, 7, 0x5a5a5a5aU, "parameter 15 to hold its last word before clear");
    expect_bound(name, store, 0, 0, 8, true, "parameter 0 to be bound before clear");
    expect_bound(name, store, 15, 7, 1, true, "parameter 15 to be bound before clear");
    store.clear();
    expect_all_zero(name, store, "clear to zero every word and forget every bound bit");
    // Clearing twice is still a no-op, and the store is
    // reusable afterwards.
    store.clear();
    expect_all_zero(name, store, "a second clear to leave the store empty");
    expect_result(name, store.set_one(0, 42, 0), Result::stored, "a cleared store to accept a write");
    expect_word(name, store, 0, 0, 42, "the write after clear to read back");
    expect_bound(name, store, 0, 0, 1, true, "the write after clear to be bound");
    return true;
}

// ------------------------------------------------------------ set_stored

bool set_stored()
{
    const char* name = "set_stored";
    Store store;
    // A write that fits is stored whole, reads back at its
    // offsets, and marks exactly the words it wrote.
    expect_result(name, store.set(3, 4, kData, 2), Result::stored, "four words at offset 2 to be stored");
    expect_word(name, store, 3, 2, 11, "the first stored word to read back");
    expect_word(name, store, 3, 5, 44, "the last stored word to read back");
    expect_word(name, store, 3, 1, 0, "the word before the write to stay zero");
    expect_word(name, store, 3, 6, 0, "the word after the write to stay zero");
    expect_bound(name, store, 3, 2, 4, true, "the written range to be bound");
    expect_bound(name, store, 3, 3, 1, true, "a written word inside the range to be bound");
    expect_bound(name, store, 3, 2, 3, true, "a written sub-range to be bound");
    expect_bound(name, store, 3, 1, 1, false, "a word before the write not to be bound");
    expect_bound(name, store, 3, 1, 2, false, "a range with one unwritten word not to be bound");
    expect_bound(name, store, 3, 6, 1, false, "a word after the write not to be bound");
    // A full row at offset 0 is stored, not truncated: the
    // exact fit is the boundary between stored and truncated.
    expect_result(name, store.set(0, 8, kData, 0), Result::stored, "a full row to be stored");
    expect_word(name, store, 0, 7, 88, "the last word of a full row to read back");
    expect_bound(name, store, 0, 0, 8, true, "a full row to be bound");
    // A write ending exactly at the last word is stored too.
    expect_result(name, store.set(5, 5, kData, 3), Result::stored,
                  "a write ending at the last word to be stored");
    expect_word(name, store, 5, 3, 11, "the first word of an end-fitting write to read back");
    expect_word(name, store, 5, 7, 55, "the last word of an end-fitting write to read back");
    expect_bound(name, store, 5, 3, 5, true, "an end-fitting write to be bound");
    // Parameter 15 is the last one kept.
    expect_result(name, store.set(15, 1, kData, 0), Result::stored, "parameter 15 to be stored");
    expect_word(name, store, 15, 0, 11, "parameter 15 to read back");
    // A later write overwrites without disturbing its
    // neighbours or the bound bits.
    expect_result(name, store.set_one(3, 99, 2), Result::stored, "an overwriting word to be stored");
    expect_word(name, store, 3, 2, 99, "the overwritten word to read back");
    expect_word(name, store, 3, 3, 22, "the word after an overwrite to be unchanged");
    expect_bound(name, store, 3, 2, 4, true, "the range to stay bound after an overwrite");
    return true;
}

// --------------------------------------------------------------- set_one

bool set_one()
{
    const char* name = "set_one";
    Store store;
    // A single word at the last offset is stored and bound.
    expect_result(name, store.set_one(5, 77, 7), Result::stored,
                  "a single word at the last offset to be stored");
    expect_word(name, store, 5, 7, 77, "the single word to read back");
    expect_bound(name, store, 5, 7, 1, true, "the single word to be bound");
    expect_bound(name, store, 5, 6, 1, false, "the word before a single write not to be bound");
    expect_bound(name, store, 5, 6, 2, false, "a range spanning an unwritten word not to be bound");
    expect_bound(name, store, 5, 0, 7, false, "the unwritten words before a single write not to be bound");
    // Writing 0 is still a write: word() reads 0 either way,
    // but is_bound() tells "set to 0" from "never set".
    expect_result(name, store.set_one(0, 0, 0), Result::stored, "writing 0 to be stored");
    expect_word(name, store, 0, 0, 0, "a written 0 to read back as 0");
    expect_bound(name, store, 0, 0, 1, true, "a written 0 to be bound");
    // The first word of the last parameter, and an overwrite
    // of a single word.
    expect_result(name, store.set_one(15, 5, 0), Result::stored,
                  "a single word in parameter 15 to be stored");
    expect_word(name, store, 15, 0, 5, "the single word in parameter 15 to read back");
    expect_result(name, store.set_one(5, 99, 7), Result::stored, "an overwriting word to be stored");
    expect_word(name, store, 5, 7, 99, "the overwritten single word to read back");
    expect_bound(name, store, 5, 7, 1, true, "the overwritten single word to stay bound");
    return true;
}

// -------------------------------------------------------------- bad_param

bool bad_param()
{
    const char* name = "bad_param";
    Store store;
    // Sentinels in the first and last parameters, so a bad
    // write that landed anywhere visible is caught.
    expect_result(name, store.set(0, 8, kData, 0), Result::stored, "filling parameter 0");
    expect_result(name, store.set(15, 1, kData, 0), Result::stored, "filling parameter 15");
    // Parameter 16 is one past the last kept parameter, and
    // larger values (including the unsigned -1) are refused
    // the same way, for set and for set_one.
    expect_result(name, store.set(16, 1, kData, 0), Result::dropped, "parameter 16 to be dropped");
    expect_result(name, store.set(17, 4, kData, 0), Result::dropped, "parameter 17 to be dropped");
    expect_result(name, store.set(kBadParam, 1, kData, 0), Result::dropped,
                  "the largest unsigned parameter to be dropped");
    expect_result(name, store.set_one(16, 123, 0), Result::dropped,
                  "set_one at parameter 16 to be dropped");
    expect_result(name, store.set_one(kBadParam, 123, 0), Result::dropped,
                  "set_one at the largest unsigned parameter to be dropped");
    // Nothing landed: the sentinels are unchanged, and no
    // out-of-range parameter reports bound.
    expect_word(name, store, 0, 0, 11, "parameter 0 to be unchanged by a bad-parameter write");
    expect_word(name, store, 0, 7, 88, "parameter 0 to be unchanged by a bad-parameter write");
    expect_word(name, store, 15, 0, 11, "parameter 15 to be unchanged by a bad-parameter write");
    expect_bound(name, store, 0, 0, 8, true, "parameter 0 to stay bound");
    expect_bound(name, store, 15, 0, 1, true, "parameter 15 to stay bound");
    expect_bound(name, store, 16, 0, 1, false, "parameter 16 never to be bound");
    expect_bound(name, store, 17, 0, 1, false, "parameter 17 never to be bound");
    expect_bound(name, store, kBadParam, 0, 1, false, "the largest unsigned parameter never to be bound");
    expect_word(name, store, 16, 0, 0, "word(16, 0) to read 0");
    expect_word(name, store, 17, 0, 0, "word(17, 0) to read 0");
    expect_word(name, store, -1, 0, 0, "word(-1, 0) to read 0");
    expect_word(name, store, std::numeric_limits<int>::max(), 0, 0, "word(INT_MAX, 0) to read 0");
    return true;
}

// ------------------------------------------------------------- bad_offset

bool bad_offset()
{
    const char* name = "bad_offset";
    Store store;
    // A full row as the sentinel, so a bad write that landed
    // anywhere visible is caught.
    expect_result(name, store.set(0, 8, kData, 0), Result::stored, "filling parameter 0");
    // Offset 8 is one past the last kept word, and larger
    // values (including the unsigned -1) are refused the same
    // way, for set and for set_one.
    expect_result(name, store.set(0, 1, kData, 8), Result::dropped, "offset 8 to be dropped");
    expect_result(name, store.set(0, 1, kData, 9), Result::dropped, "offset 9 to be dropped");
    expect_result(name, store.set(0, 1, kData, kBadOffset), Result::dropped,
                  "the largest unsigned offset to be dropped");
    expect_result(name, store.set_one(0, 123, 8), Result::dropped, "set_one at offset 8 to be dropped");
    expect_result(name, store.set_one(0, 123, kBadOffset), Result::dropped,
                  "set_one at the largest unsigned offset to be dropped");
    // Nothing landed: the sentinel row is unchanged, and no
    // out-of-range offset reports bound.
    expect_word(name, store, 0, 0, 11, "parameter 0 to be unchanged by a bad-offset write");
    expect_word(name, store, 0, 7, 88, "parameter 0 to be unchanged by a bad-offset write");
    expect_bound(name, store, 0, 0, 8, true, "parameter 0 to stay bound");
    expect_bound(name, store, 0, 8, 1, false, "offset 8 never to be bound");
    expect_bound(name, store, 0, 9, 1, false, "offset 9 never to be bound");
    expect_bound(name, store, 0, kBadOffset, 1, false, "the largest unsigned offset never to be bound");
    expect_word(name, store, 0, 8, 0, "word(0, 8) to read 0");
    expect_word(name, store, 0, 9, 0, "word(0, 9) to read 0");
    expect_word(name, store, 0, -1, 0, "word(0, -1) to read 0");
    // Offset 7 is the last valid offset.
    expect_result(name, store.set_one(0, 119, 7), Result::stored,
                  "a single word at offset 7 to be stored");
    expect_word(name, store, 0, 7, 119, "the word at offset 7 to read back");
    return true;
}

// ------------------------------------------------------------- zero_count

bool zero_count()
{
    const char* name = "zero_count";
    Store store;
    // A zero-count write is dropped, even with valid data, a
    // valid parameter and a valid offset, and it writes nothing.
    expect_result(name, store.set(0, 0, kData, 0), Result::dropped, "a zero-count write to be dropped");
    expect_result(name, store.set(0, 0, nullptr, 0), Result::dropped,
                  "a zero-count write with no data to be dropped");
    expect_result(name, store.set(5, 0, kData, 3), Result::dropped,
                  "a zero-count write at offset 3 to be dropped");
    expect_all_zero(name, store, "zero-count writes to store nothing");
    // A zero-count range is never bound, even after the whole
    // row is written: there is no word in the range to be set.
    expect_result(name, store.set(0, 8, kData, 0), Result::stored, "filling parameter 0");
    expect_bound(name, store, 0, 0, 0, false, "a zero-count range at offset 0 never to be bound");
    expect_bound(name, store, 0, 3, 0, false, "a zero-count range at offset 3 never to be bound");
    expect_bound(name, store, 0, 7, 0, false, "a zero-count range at offset 7 never to be bound");
    // A range that runs past the end of the row is never bound
    // either, even when every word it names is bound.
    expect_bound(name, store, 0, 0, 8, true, "the full row to be bound");
    expect_bound(name, store, 0, 7, 2, false, "a range running one past the row never to be bound");
    expect_bound(name, store, 0, 0, 9, false, "a range of 9 words never to be bound");
    expect_bound(name, store, 0, 1, 8, false, "a range starting at 1 with 8 words never to be bound");
    return true;
}

// ------------------------------------------------------------- truncation

bool truncation()
{
    const char* name = "truncation";
    Store store;
    // A write that runs past the end of the parameter is cut
    // off: the words that fit are kept, the rest are not
    // stored, and only the kept words are bound.
    expect_result(name, store.set_one(6, 170, 0), Result::stored, "filling the first word of parameter 6");
    expect_result(name, store.set(6, 4, kData, 6), Result::truncated,
                  "a write past the end of the parameter to be truncated");
    expect_word(name, store, 6, 6, 11, "the first fitting word of a truncated write to read back");
    expect_word(name, store, 6, 7, 22, "the last fitting word of a truncated write to read back");
    expect_word(name, store, 6, 0, 170, "a word before a truncated write to be unchanged");
    expect_word(name, store, 6, 5, 0, "a word before a truncated write to stay zero");
    expect_word(name, store, 7, 0, 0, "a truncated write not to spill into the next parameter");
    expect_bound(name, store, 6, 6, 2, true, "the fitting words of a truncated write to be bound");
    expect_bound(name, store, 6, 7, 1, true, "the last fitting word of a truncated write to be bound");
    expect_bound(name, store, 6, 6, 3, false, "a truncated write not to bind past the row");
    expect_bound(name, store, 7, 0, 1, false, "the next parameter not to be bound by a truncated write");
    // Nine words at offset 0 keep the first eight.
    expect_result(name, store.set(0, 9, kData9, 0), Result::truncated,
                  "nine words at offset 0 to be truncated");
    expect_word(name, store, 0, 7, 88, "the eighth word of a nine-word write to read back");
    expect_bound(name, store, 0, 0, 8, true, "the fitting words of a nine-word write to be bound");
    // Two words at offset 7 keep one.
    expect_result(name, store.set(2, 2, kData, 7), Result::truncated,
                  "two words at offset 7 to be truncated");
    expect_word(name, store, 2, 7, 11, "the fitting word of a two-word write at offset 7 to read back");
    expect_bound(name, store, 2, 7, 1, true, "the fitting word at offset 7 to be bound");
    expect_bound(name, store, 2, 7, 2, false, "a truncated write at offset 7 not to bind past the row");
    // The exact fit is stored, not truncated.
    expect_result(name, store.set(4, 5, kData, 3), Result::stored,
                  "a write ending exactly at the last word to be stored");
    expect_word(name, store, 4, 7, 55, "the last word of an exactly fitting write to read back");
    return true;
}

// -------------------------------------------------------------- null_data

bool null_data()
{
    const char* name = "null_data";
    Store store;
    // A null source is dropped at any count, parameter and
    // offset, and writes nothing.
    expect_result(name, store.set(0, 3, nullptr, 0), Result::dropped, "a null source to be dropped");
    expect_result(name, store.set(15, 8, nullptr, 0), Result::dropped,
                  "a null source for a full row to be dropped");
    expect_result(name, store.set(0, 1, nullptr, 7), Result::dropped,
                  "a null source at offset 7 to be dropped");
    expect_result(name, store.set(3, 0, nullptr, 2), Result::dropped,
                  "a null source with count 0 to be dropped");
    expect_all_zero(name, store, "null-source writes to store nothing");
    // The store is intact afterwards: a normal write works.
    expect_result(name, store.set_one(0, 42, 0), Result::stored,
                  "a write after null-source writes to be stored");
    expect_word(name, store, 0, 0, 42, "the write after null-source writes to read back");
    expect_bound(name, store, 0, 0, 1, true, "the write after null-source writes to be bound");
    return true;
}

// --------------------------------------------------------------- word_oob

bool word_oob()
{
    const char* name = "word_oob";
    Store store;
    // Every out-of-range read gives 0 on a fresh store: a
    // negative parameter or offset, one past either limit, and
    // the extremes of int.
    expect_word(name, store, -1, 0, 0, "word(-1, 0) to read 0");
    expect_word(name, store, 16, 0, 0, "word(16, 0) to read 0");
    expect_word(name, store, 17, 0, 0, "word(17, 0) to read 0");
    expect_word(name, store, 0, -1, 0, "word(0, -1) to read 0");
    expect_word(name, store, 0, 8, 0, "word(0, 8) to read 0");
    expect_word(name, store, 0, 9, 0, "word(0, 9) to read 0");
    expect_word(name, store, 15, 8, 0, "word(15, 8) to read 0");
    expect_word(name, store, -1, -1, 0, "word(-1, -1) to read 0");
    expect_word(name, store, std::numeric_limits<int>::max(), 0, 0, "word(INT_MAX, 0) to read 0");
    expect_word(name, store, 0, std::numeric_limits<int>::max(), 0, "word(0, INT_MAX) to read 0");
    expect_word(name, store, std::numeric_limits<int>::min(), std::numeric_limits<int>::min(), 0,
                "word(INT_MIN, INT_MIN) to read 0");
    // Out-of-range reads stay 0 after in-range words are set,
    // while the in-range words read back.
    expect_result(name, store.set_one(15, 0xee, 7), Result::stored,
                  "filling the last word of the last parameter");
    expect_result(name, store.set_one(0, 0x11, 0), Result::stored, "filling the first word");
    expect_word(name, store, 15, 7, 0xee, "word(15, 7) to read back");
    expect_word(name, store, 0, 0, 0x11, "word(0, 0) to read back");
    expect_word(name, store, 16, 7, 0, "word(16, 7) to read 0 after neighbouring words are set");
    expect_word(name, store, 15, 8, 0, "word(15, 8) to read 0 after neighbouring words are set");
    expect_word(name, store, -1, 7, 0, "word(-1, 7) to read 0 after neighbouring words are set");
    // word() reads 0 for a never-written word too; only
    // is_bound() tells it from a word written as 0.
    expect_word(name, store, 1, 0, 0, "word(1, 0) to read 0 for a never-written word");
    expect_bound(name, store, 1, 0, 1, false, "a never-written word not to be bound");
    expect_result(name, store.set_one(1, 0, 0), Result::stored, "writing 0 to parameter 1");
    expect_word(name, store, 1, 0, 0, "a word written as 0 to read 0");
    expect_bound(name, store, 1, 0, 1, true, "a word written as 0 to be bound");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"constants", constants},
    {"clear", clear},
    {"set_stored", set_stored},
    {"set_one", set_one},
    {"bad_param", bad_param},
    {"bad_offset", bad_offset},
    {"zero_count", zero_count},
    {"truncation", truncation},
    {"null_data", null_data},
    {"word_oob", word_oob},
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
        std::fprintf(stderr, "FAIL: usage: root_constant_store_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: root_constant_store_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: root_constant_store_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: root_constant_store_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
