// Portable C++17 unit and header-mutation tests for x2w_api_trace
// (src/startup_stubs/api_trace.h, Refs #1149).
//
// The header declares, for each provider/slot pair, which arguments
// hold the outputs a provider call writes, decides what a comparison
// of those outputs observed (Unknown / Unreadable / Same / Changed,
// with a partial flag when some declared output could not be
// compared), and renders that decision as text. It needs no device,
// no loader and no title data: every case below is pure table and
// byte arithmetic over in-memory buffers, so it compiles and runs
// with any C++17 compiler. No temporary files are used.
//
// Usage: api_trace_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero,
// so a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/api_trace.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>

namespace trace = x2w_api_trace;

namespace {

int g_failures = 0;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_text(const char* name, const char* got, const char* want, const char* what)
{
    if (std::strcmp(got, want) != 0) {
        std::fprintf(stderr, "FAIL: %s: %s: got \"%s\", expected \"%s\"\n", name, what, got, want);
        ++g_failures;
    }
}

void expect_declared(const char* name, const trace::DeclaredOut& want)
{
    const trace::DeclaredOut* got = trace::declared(want.provider, want.slot);
    if (got == nullptr) {
        std::fprintf(stderr, "FAIL: %s: provider 0x%08lx slot %d has no contract\n", name,
                     want.provider, want.slot);
        ++g_failures;
        return;
    }
    if (got->provider != want.provider || got->slot != want.slot || got->first != want.first ||
        got->first_bytes != want.first_bytes || got->size_argument != want.size_argument ||
        got->second != want.second || got->second_bytes != want.second_bytes) {
        std::fprintf(stderr,
                     "FAIL: %s: provider 0x%08lx slot %d declares first %d/%d capacity %d second "
                     "%d/%d, expected first %d/%d capacity %d second %d/%d\n",
                     name, want.provider, want.slot, static_cast<int>(got->first),
                     static_cast<int>(got->first_bytes), static_cast<int>(got->size_argument),
                     static_cast<int>(got->second), static_cast<int>(got->second_bytes),
                     static_cast<int>(want.first), static_cast<int>(want.first_bytes),
                     static_cast<int>(want.size_argument), static_cast<int>(want.second),
                     static_cast<int>(want.second_bytes));
        ++g_failures;
    }
}

// All 15 contracts in the header's table, in table order. An index
// one off reads a handle, a size or an enum value as if it were an
// address; a width too wide compares bytes the call never owned,
// and one too narrow misses part of the write.
static constexpr trace::DeclaredOut kExpected[] = {
    {0x01acd177, 3, 1, 8, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 8, 1, 8, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 9, 1, 8, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 10, 1, 8, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 11, 1, 8, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 12, 1, 8, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 13, 1, 1, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 14, 1, 4, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 15, 3, 0, 2, 4, 8},
    {0x01acd177, 19, 1, 4, trace::no_argument, trace::no_argument, 0},
    {0x01acd177, 20, 3, 1, trace::no_argument, 4, 4},
    {0x01acd177, 40, 1, 8, trace::no_argument, trace::no_argument, 0},
    {0xcef4fac0, 3, 3, 0, 2, 4, 8},
    {0x37e56907, 15, 0, 16, trace::no_argument, trace::no_argument, 0},
    {0x0dd112ac, 3, 1, 8, trace::no_argument, trace::no_argument, 0},
};

trace::Report decide2(const trace::DeclaredOut* contract, bool compared0, bool compared1,
                      std::size_t bytes0, std::size_t bytes1,
                      const unsigned char (*before)[trace::max_snapshot],
                      const unsigned char (*after)[trace::max_snapshot])
{
    const bool compared[2] = {compared0, compared1};
    const std::size_t bytes[2] = {bytes0, bytes1};
    return trace::decide(contract, compared, before, after, bytes);
}

void format_text(const trace::Report& report, const trace::DeclaredOut* contract, char* out,
                 std::size_t size)
{
    trace::format(report, contract, out, size);
}

void expect_format(const char* name, const trace::Report& report,
                   const trace::DeclaredOut* contract, const char* want, const char* what)
{
    char text[48] = {};
    format_text(report, contract, text, sizeof(text));
    expect_text(name, text, want, what);
}

// Fill both buffers with the same pattern over the first `width`
// bytes of output `index`, so a comparison that runs at all sees
// non-zero bytes.
void fill_pattern(unsigned char (*before)[trace::max_snapshot],
                  unsigned char (*after)[trace::max_snapshot], int index, std::size_t width)
{
    for (std::size_t i = 0; i < width; ++i) {
        before[index][i] = static_cast<unsigned char>(0x5a + i);
        after[index][i] = static_cast<unsigned char>(0x5a + i);
    }
}

// ---------------------------------------------------------------- declared

bool declared_all_15()
{
    const char* name = "declared_all_15";
    static constexpr std::size_t kCount = sizeof(kExpected) / sizeof(kExpected[0]);
    expect_true(name, kCount == 15, "the table to hold exactly 15 contracts");
    for (const trace::DeclaredOut& want : kExpected) expect_declared(name, want);
    return true;
}

bool declared_unknown_provider()
{
    const char* name = "declared_unknown_provider";
    expect_true(name, trace::declared(0xdeadbeef, 3) == nullptr,
                "an unknown provider (slot 3) to have no contract");
    expect_true(name, trace::declared(0xdeadbeef, 15) == nullptr,
                "an unknown provider (slot 15) to have no contract");
    expect_true(name, trace::declared(0x00000000, 3) == nullptr,
                "provider 0 to have no contract");
    expect_true(name, trace::declared(0x01acd178, 3) == nullptr,
                "a provider one off (0x01acd178) to have no contract");
    expect_true(name, trace::declared(0xffffffff, 15) == nullptr,
                "provider 0xffffffff to have no contract");
    expect_true(name, trace::declared(0x12345678, 15) == nullptr,
                "an unrelated provider to have no contract");
    return true;
}

bool declared_unknown_slot()
{
    const char* name = "declared_unknown_slot";
    static constexpr int kUnknownSlots[] = {0, 1, 2, 4, 33, 99, -1};
    for (const int slot : kUnknownSlots) {
        char what[64];
        std::snprintf(what, sizeof(what), "provider 0x01acd177 slot %d to have no contract", slot);
        expect_true(name, trace::declared(0x01acd177, slot) == nullptr, what);
    }
    expect_true(name, trace::declared(0xcef4fac0, 0) == nullptr,
                "gamertag-interface slot 0 to have no contract");
    expect_true(name, trace::declared(0xcef4fac0, 4) == nullptr,
                "gamertag-interface slot 4 to have no contract");
    expect_true(name, trace::declared(0x37e56907, 0) == nullptr,
                "connectivity slot 0 to have no contract");
    expect_true(name, trace::declared(0x0dd112ac, 0) == nullptr,
                "store slot 0 to have no contract");
    expect_true(name, trace::declared(0x0dd112ac, 4) == nullptr,
                "store slot 4 to have no contract");
    return true;
}

bool declared_cross_provider_mismatch()
{
    const char* name = "declared_cross_provider_mismatch";
    // A slot declared for one provider is not declared for another:
    // a lookup keyed on the slot alone would answer with the first
    // provider in table order that declares that slot.
    expect_true(name, trace::declared(0xcef4fac0, 15) == nullptr,
                "gamertag-interface slot 15 to have no contract");
    expect_true(name, trace::declared(0x0dd112ac, 20) == nullptr,
                "store slot 20 to have no contract");
    expect_true(name, trace::declared(0x37e56907, 3) == nullptr,
                "connectivity slot 3 to have no contract");
    expect_true(name, trace::declared(0xcef4fac0, 40) == nullptr,
                "gamertag-interface slot 40 to have no contract");
    expect_true(name, trace::declared(0x0dd112ac, 15) == nullptr,
                "store slot 15 to have no contract");
    expect_true(name, trace::declared(0x37e56907, 8) == nullptr,
                "connectivity slot 8 to have no contract");
    expect_true(name, trace::declared(0x01acd177, 15) != nullptr &&
                         trace::declared(0xcef4fac0, 15) == nullptr,
                "slot 15 to belong to 0x01acd177 only among the gamertag providers");
    return true;
}

// ------------------------------------------------------------------ decide

bool decide_null_contract()
{
    const char* name = "decide_null_contract";
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    after[0][0] = 1;
    after[1][0] = 2;
    const trace::Report report = decide2(nullptr, true, true, 8, 8, before, after);
    expect_true(name, report.outcome == trace::Outcome::Unknown,
                "a null contract to decide Unknown");
    expect_true(name, report.changed_count == 0, "a null contract to change nothing");
    expect_true(name, !report.partial, "a null contract to be not partial");
    expect_format(name, report, nullptr, "?", "a null contract to format as \"?\"");
    return true;
}

bool decide_all_unreadable()
{
    const char* name = "decide_all_unreadable";
    const trace::DeclaredOut* one = trace::declared(0x01acd177, 11);
    const trace::DeclaredOut* two = trace::declared(0x01acd177, 20);
    expect_true(name, one != nullptr && two != nullptr, "the contracts under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    after[0][0] = 1;
    after[1][0] = 2;

    // One output, neither compared: nothing could be compared.
    trace::Report report = decide2(one, false, false, 0, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Unreadable,
                "one uncompared output to be Unreadable");
    expect_true(name, report.partial, "one uncompared output to be partial");
    expect_true(name, report.changed_count == 0, "one uncompared output to change nothing");
    // One output, compared but with zero bytes: the width skips it.
    report = decide2(one, true, false, 0, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Unreadable,
                "one output with zero bytes to be Unreadable");
    expect_true(name, report.partial, "one output with zero bytes to be partial");
    // Two outputs, neither compared.
    report = decide2(two, false, false, 0, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Unreadable,
                "two uncompared outputs to be Unreadable");
    expect_true(name, report.partial, "two uncompared outputs to be partial");
    // Two outputs, both compared but both with zero bytes.
    report = decide2(two, true, true, 0, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Unreadable,
                "two outputs with zero bytes to be Unreadable");
    expect_true(name, report.partial, "two outputs with zero bytes to be partial");
    expect_format(name, report, two, "unreadable", "an unreadable decision to format as \"unreadable\"");
    return true;
}

bool decide_one_output_same()
{
    const char* name = "decide_one_output_same";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 11);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 8);
    const trace::Report report = decide2(contract, true, false, 8, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Same,
                "identical bytes to be Same");
    expect_true(name, report.changed_count == 0, "identical bytes to change nothing");
    expect_true(name, !report.partial, "a compared single output to be not partial");
    return true;
}

bool decide_one_output_changed()
{
    const char* name = "decide_one_output_changed";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 11);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 8);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    trace::Report report = decide2(contract, true, false, 8, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "a changed first byte to be Changed");
    expect_true(name, report.changed_count == 1 && report.changed[0] == 0,
                "a changed single output to list output 0");
    expect_true(name, !report.partial, "a compared single output to be not partial");
    // A difference in the last byte of the declared width still counts.
    fill_pattern(before, after, 0, 8);
    after[0][7] = static_cast<unsigned char>(before[0][7] + 1);
    report = decide2(contract, true, false, 8, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "a changed last byte of the width to be Changed");
    return true;
}

bool decide_two_output_same()
{
    const char* name = "decide_two_output_same";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 20);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    const trace::Report report = decide2(contract, true, true, 1, 4, before, after);
    expect_true(name, report.outcome == trace::Outcome::Same,
                "identical bytes in both outputs to be Same");
    expect_true(name, report.changed_count == 0, "identical bytes to change nothing");
    expect_true(name, !report.partial, "two compared outputs to be not partial");
    return true;
}

bool decide_two_output_first_changed()
{
    const char* name = "decide_two_output_first_changed";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 20);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    const trace::Report report = decide2(contract, true, true, 1, 4, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "a changed first output to be Changed");
    expect_true(name, report.changed_count == 1 && report.changed[0] == 0,
                "a changed first output to list output 0 only");
    expect_true(name, !report.partial, "two compared outputs to be not partial");
    return true;
}

bool decide_two_output_second_changed()
{
    const char* name = "decide_two_output_second_changed";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 20);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[1][3] = static_cast<unsigned char>(before[1][3] + 1);
    const trace::Report report = decide2(contract, true, true, 1, 4, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "a changed second output to be Changed");
    expect_true(name, report.changed_count == 1 && report.changed[0] == 1,
                "a changed second output to list output 1 only");
    expect_true(name, !report.partial, "two compared outputs to be not partial");
    return true;
}

bool decide_two_output_both_changed()
{
    const char* name = "decide_two_output_both_changed";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 20);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    after[1][0] = static_cast<unsigned char>(before[1][0] + 1);
    const trace::Report report = decide2(contract, true, true, 1, 4, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "two changed outputs to be Changed");
    expect_true(name, report.changed_count == 2 && report.changed[0] == 0 && report.changed[1] == 1,
                "two changed outputs to list outputs 0 and 1 in order");
    expect_true(name, !report.partial, "two compared outputs to be not partial");
    return true;
}

bool decide_partial_same()
{
    const char* name = "decide_partial_same";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 20);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    // Only the first output could be compared; the identical bytes
    // are Same, and the missing second output makes it partial.
    trace::Report report = decide2(contract, true, false, 1, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Same,
                "one comparable identical output to be Same");
    expect_true(name, report.partial, "one comparable output to be partial");
    expect_true(name, report.changed_count == 0, "identical bytes to change nothing");
    expect_format(name, report, contract, "same,partial",
                  "a partial same decision to format as \"same,partial\"");
    // Only the second output could be compared.
    report = decide2(contract, false, true, 0, 4, before, after);
    expect_true(name, report.outcome == trace::Outcome::Same,
                "one comparable identical second output to be Same");
    expect_true(name, report.partial, "one comparable second output to be partial");
    return true;
}

bool decide_partial_changed()
{
    const char* name = "decide_partial_changed";
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 20);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    // Only the second output could be compared, and it changed.
    after[1][0] = static_cast<unsigned char>(before[1][0] + 1);
    trace::Report report = decide2(contract, false, true, 0, 4, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "a changed comparable output beside an uncompared one to be Changed");
    expect_true(name, report.partial, "a changed output beside an uncompared one to be partial");
    expect_true(name, report.changed_count == 1 && report.changed[0] == 1,
                "the changed output to list output 1");
    expect_format(name, report, contract, "changed:4,partial",
                  "a partial changed decision to format as \"changed:4,partial\"");
    // Only the first output could be compared, and it changed.
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    report = decide2(contract, true, false, 1, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "a changed first output beside an uncompared one to be Changed");
    expect_true(name, report.partial, "a changed first output beside an uncompared one to be partial");
    expect_format(name, report, contract, "changed:3,partial",
                  "a partial first-output change to format as \"changed:3,partial\"");
    return true;
}

bool decide_zero_bytes_skipped()
{
    const char* name = "decide_zero_bytes_skipped";
    const trace::DeclaredOut* one = trace::declared(0x01acd177, 11);
    const trace::DeclaredOut* two = trace::declared(0x01acd177, 20);
    expect_true(name, one != nullptr && two != nullptr, "the contracts under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    // A zero width skips the output even when its buffer bytes
    // differ: the single output is then unreadable, not changed.
    after[0][0] = 1;
    trace::Report report = decide2(one, true, false, 0, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Unreadable,
                "a zero-byte single output with differing bytes to be Unreadable");
    expect_true(name, report.partial, "a zero-byte single output to be partial");
    expect_true(name, report.changed_count == 0,
                "a zero-byte single output to change nothing");
    // Two outputs, first width zero, second identical: the differing
    // first bytes are skipped, so the decision is Same and partial.
    after[1][0] = 0;
    report = decide2(two, true, true, 0, 4, before, after);
    expect_true(name, report.outcome == trace::Outcome::Same,
                "a zero-byte first output with differing bytes to be Same");
    expect_true(name, report.partial, "a zero-byte first output to be partial");
    expect_true(name, report.changed_count == 0,
                "a zero-byte first output to change nothing");
    // Two outputs, second width zero, first identical: the differing
    // second bytes are skipped the same way.
    before[0][0] = 0;
    after[0][0] = 0;
    after[1][0] = 2;
    report = decide2(two, true, true, 1, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Same,
                "a zero-byte second output with differing bytes to be Same");
    expect_true(name, report.partial, "a zero-byte second output to be partial");
    expect_true(name, report.changed_count == 0,
                "a zero-byte second output to change nothing");
    // Both widths zero with differing bytes: unreadable, not changed.
    after[0][0] = 1;
    report = decide2(two, true, true, 0, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Unreadable,
                "two zero-byte outputs with differing bytes to be Unreadable");
    return true;
}

bool decide_diff_at_last_byte()
{
    const char* name = "decide_diff_at_last_byte";
    static constexpr std::size_t kWidth = trace::max_snapshot;
    const trace::DeclaredOut* contract = trace::declared(0x37e56907, 15);
    expect_true(name, contract != nullptr, "the contract under test to exist");
    expect_true(name, kWidth == 64, "max_snapshot to be 64");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, kWidth);
    // A difference at the last byte of max_snapshot (index 63) counts.
    after[0][kWidth - 1] = static_cast<unsigned char>(before[0][kWidth - 1] + 1);
    trace::Report report = decide2(contract, true, false, kWidth, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Changed,
                "a difference at byte 63 of a 64-byte comparison to be Changed");
    expect_true(name, report.changed_count == 1 && report.changed[0] == 0,
                "a difference at byte 63 to list output 0");
    // The same byte is outside a 63-byte comparison, so it does not count.
    report = decide2(contract, true, false, kWidth - 1, 0, before, after);
    expect_true(name, report.outcome == trace::Outcome::Same,
                "a difference at byte 63 of a 63-byte comparison to be Same");
    expect_true(name, report.changed_count == 0,
                "a difference past the compared width to change nothing");
    return true;
}

// ------------------------------------------------------------------ format

bool format_unknown()
{
    const char* name = "format_unknown";
    trace::Report report{};
    report.outcome = trace::Outcome::Unknown;
    expect_format(name, report, nullptr, "?", "an Unknown report to format as \"?\"");
    const trace::DeclaredOut* contract = trace::declared(0x01acd177, 11);
    expect_format(name, report, contract, "?", "an Unknown report with a contract to format as \"?\"");
    return true;
}

bool format_unreadable()
{
    const char* name = "format_unreadable";
    trace::Report report{};
    report.outcome = trace::Outcome::Unreadable;
    report.partial = true;
    expect_format(name, report, trace::declared(0x01acd177, 20), "unreadable",
                  "an Unreadable report to format as \"unreadable\"");
    return true;
}

bool format_same()
{
    const char* name = "format_same";
    trace::Report report{};
    report.outcome = trace::Outcome::Same;
    report.partial = false;
    expect_format(name, report, trace::declared(0x01acd177, 11), "same",
                  "a Same report to format as \"same\"");
    return true;
}

bool format_same_partial()
{
    const char* name = "format_same_partial";
    trace::Report report{};
    report.outcome = trace::Outcome::Same;
    report.partial = true;
    expect_format(name, report, trace::declared(0x01acd177, 20), "same,partial",
                  "a partial Same report to format as \"same,partial\"");
    return true;
}

bool format_changed_arg()
{
    const char* name = "format_changed_arg";
    // Argument index 0 must be listed like any other: the
    // connectivity hint writes at argument 0, and 0 must not double
    // as "nothing changed".
    const trace::DeclaredOut* hint = trace::declared(0x37e56907, 15);
    expect_true(name, hint != nullptr, "the connectivity contract to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 16);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    trace::Report report = decide2(hint, true, false, 16, 0, before, after);
    expect_format(name, report, hint, "changed:0",
                  "a change at argument 0 to format as \"changed:0\"");
    // A single-output contract at argument 1.
    const trace::DeclaredOut* one = trace::declared(0x01acd177, 11);
    fill_pattern(before, after, 0, 8);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    report = decide2(one, true, false, 8, 0, before, after);
    expect_format(name, report, one, "changed:1",
                  "a change at argument 1 to format as \"changed:1\"");
    // A two-output contract: first output at argument 3.
    const trace::DeclaredOut* two = trace::declared(0x01acd177, 20);
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    report = decide2(two, true, true, 1, 4, before, after);
    expect_format(name, report, two, "changed:3",
                  "a change of the first output to format as \"changed:3\"");
    // The same contract: second output at argument 4.
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[1][0] = static_cast<unsigned char>(before[1][0] + 1);
    report = decide2(two, true, true, 1, 4, before, after);
    expect_format(name, report, two, "changed:4",
                  "a change of the second output to format as \"changed:4\"");
    return true;
}

bool format_changed_arg_partial()
{
    const char* name = "format_changed_arg_partial";
    const trace::DeclaredOut* two = trace::declared(0x01acd177, 20);
    expect_true(name, two != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[1][0] = static_cast<unsigned char>(before[1][0] + 1);
    trace::Report report = decide2(two, false, true, 0, 4, before, after);
    expect_format(name, report, two, "changed:4,partial",
                  "a partial change to format as \"changed:4,partial\"");
    const trace::DeclaredOut* hint = trace::declared(0x37e56907, 15);
    fill_pattern(before, after, 0, 16);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    // A single-output change is never partial through decide(), so
    // the partial flag is set on the report directly here.
    report.outcome = trace::Outcome::Changed;
    report.changed_count = 1;
    report.changed[0] = 0;
    report.partial = true;
    expect_format(name, report, hint, "changed:0,partial",
                  "a partial change at argument 0 to format as \"changed:0,partial\"");
    return true;
}

bool format_changed_two_args()
{
    const char* name = "format_changed_two_args";
    const trace::DeclaredOut* two = trace::declared(0x01acd177, 20);
    expect_true(name, two != nullptr, "the contract under test to exist");
    unsigned char before[2][trace::max_snapshot] = {};
    unsigned char after[2][trace::max_snapshot] = {};
    fill_pattern(before, after, 0, 1);
    fill_pattern(before, after, 1, 4);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    after[1][0] = static_cast<unsigned char>(before[1][0] + 1);
    trace::Report report = decide2(two, true, true, 1, 4, before, after);
    expect_format(name, report, two, "changed:3,4",
                  "two changed outputs to format as \"changed:3,4\"");
    // The gamertag contract has the same argument pair (3, 4).
    const trace::DeclaredOut* gamertag = trace::declared(0x01acd177, 15);
    fill_pattern(before, after, 0, 4);
    fill_pattern(before, after, 1, 8);
    after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
    after[1][0] = static_cast<unsigned char>(before[1][0] + 1);
    report = decide2(gamertag, true, true, 4, 8, before, after);
    expect_format(name, report, gamertag, "changed:3,4",
                  "two changed gamertag outputs to format as \"changed:3,4\"");
    return true;
}

bool format_changed_two_args_partial()
{
    const char* name = "format_changed_two_args_partial";
    // decide() can never produce this: two changed outputs means
    // both were compared, so partial is false. format() still renders
    // the flag when it is set, and this case pins that rendering.
    const trace::DeclaredOut* two = trace::declared(0x01acd177, 20);
    expect_true(name, two != nullptr, "the contract under test to exist");
    trace::Report report{};
    report.outcome = trace::Outcome::Changed;
    report.changed_count = 2;
    report.changed[0] = 0;
    report.changed[1] = 1;
    report.partial = true;
    expect_format(name, report, two, "changed:3,4,partial",
                  "two changed outputs with partial set to format as \"changed:3,4,partial\"");
    return true;
}

bool format_slot_argument_mapping()
{
    const char* name = "format_slot_argument_mapping";
    // Every contract in the table, both outputs where declared:
    // the formatted argument must be the contract's own first or
    // second argument index, including 0 for the connectivity hint
    // and 3/4 for the two-output contracts.
    for (const trace::DeclaredOut& want : kExpected) {
        const trace::DeclaredOut* contract = trace::declared(want.provider, want.slot);
        if (contract == nullptr) {
            std::fprintf(stderr, "FAIL: %s: provider 0x%08lx slot %d has no contract\n", name,
                         want.provider, want.slot);
            ++g_failures;
            continue;
        }
        const std::size_t first_width =
            want.first_bytes != 0 ? static_cast<std::size_t>(want.first_bytes) : 4;
        unsigned char before[2][trace::max_snapshot] = {};
        unsigned char after[2][trace::max_snapshot] = {};
        fill_pattern(before, after, 0, first_width);
        if (want.second != trace::no_argument)
            fill_pattern(before, after, 1, want.second_bytes);
        after[0][0] = static_cast<unsigned char>(before[0][0] + 1);
        const std::size_t second_width =
            want.second != trace::no_argument ? static_cast<std::size_t>(want.second_bytes) : 0;
        trace::Report report = decide2(contract, true, want.second != trace::no_argument,
                                       first_width, second_width, before, after);
        char want_text[48] = {};
        std::snprintf(want_text, sizeof(want_text), "changed:%d", static_cast<int>(want.first));
        char what[96] = {};
        std::snprintf(what, sizeof(what),
                      "provider 0x%08lx slot %d first output to format as \"%s\"", want.provider,
                      want.slot, want_text);
        expect_format(name, report, contract, want_text, what);
        if (want.second == trace::no_argument) continue;
        std::memset(before, 0, sizeof(before));
        std::memset(after, 0, sizeof(after));
        fill_pattern(before, after, 0, first_width);
        fill_pattern(before, after, 1, want.second_bytes);
        after[1][0] = static_cast<unsigned char>(before[1][0] + 1);
        report = decide2(contract, true, true, first_width, want.second_bytes, before, after);
        std::snprintf(want_text, sizeof(want_text), "changed:%d", static_cast<int>(want.second));
        std::snprintf(what, sizeof(what),
                      "provider 0x%08lx slot %d second output to format as \"%s\"", want.provider,
                      want.slot, want_text);
        expect_format(name, report, contract, want_text, what);
    }
    return true;
}

bool format_null_contract_fallback()
{
    const char* name = "format_null_contract_fallback";
    // With no contract, format() falls back to argument 0 for the
    // first output and -1 for a second output that does not exist.
    trace::Report report{};
    report.outcome = trace::Outcome::Changed;
    report.changed_count = 1;
    report.changed[0] = 0;
    report.partial = false;
    expect_format(name, report, nullptr, "changed:0",
                  "a changed first output with no contract to format as \"changed:0\"");
    report.changed[0] = 1;
    expect_format(name, report, nullptr, "changed:-1",
                  "a changed second output with no contract to format as \"changed:-1\"");
    return true;
}

bool format_small_buffer_truncation()
{
    const char* name = "format_small_buffer_truncation";
    const trace::DeclaredOut* hint = trace::declared(0x37e56907, 15);
    expect_true(name, hint != nullptr, "the contract under test to exist");
    trace::Report report{};
    report.outcome = trace::Outcome::Changed;
    report.changed_count = 1;
    report.changed[0] = 0;
    report.partial = false;
    // The buffers below are 48 bytes, but format() is told a
    // smaller size (held in a volatile variable, so its value is
    // not known at compile time): that is exactly what truncation
    // means here, and a buffer whose known size is the small size
    // would make -Wformat-truncation reject the header's own
    // snprintf call at the call site.
    // "changed:0" is 9 characters; a 6-byte buffer holds "chang".
    volatile std::size_t size6 = 6;
    const std::unique_ptr<char[]> small(new char[48]());
    format_text(report, hint, small.get(), size6);
    expect_text(name, small.get(), "chang", "a 6-byte buffer to truncate \"changed:0\" to \"chang\"");
    // A 1-byte buffer holds only the terminator.
    volatile std::size_t size1 = 1;
    const std::unique_ptr<char[]> one(new char[48]());
    format_text(report, hint, one.get(), size1);
    expect_text(name, one.get(), "", "a 1-byte buffer to hold an empty string");
    // An exact-fit buffer (9 characters plus terminator) holds it all.
    volatile std::size_t size10 = 10;
    const std::unique_ptr<char[]> exact(new char[48]());
    format_text(report, hint, exact.get(), size10);
    expect_text(name, exact.get(), "changed:0", "a 10-byte buffer to hold \"changed:0\" in full");
    // One byte short of exact fit drops the last character.
    volatile std::size_t size9 = 9;
    const std::unique_ptr<char[]> short_fit(new char[48]());
    format_text(report, hint, short_fit.get(), size9);
    expect_text(name, short_fit.get(), "changed:",
                "a 9-byte buffer to truncate \"changed:0\" to \"changed:\"");
    // "same,partial" is 12 characters; an 8-byte buffer holds "same,pa".
    report.outcome = trace::Outcome::Same;
    report.changed_count = 0;
    report.partial = true;
    volatile std::size_t size8 = 8;
    const std::unique_ptr<char[]> partial_small(new char[48]());
    format_text(report, hint, partial_small.get(), size8);
    expect_text(name, partial_small.get(), "same,pa",
                "an 8-byte buffer to truncate \"same,partial\" to \"same,pa\"");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"declared_all_15", declared_all_15},
    {"declared_unknown_provider", declared_unknown_provider},
    {"declared_unknown_slot", declared_unknown_slot},
    {"declared_cross_provider_mismatch", declared_cross_provider_mismatch},
    {"decide_null_contract", decide_null_contract},
    {"decide_all_unreadable", decide_all_unreadable},
    {"decide_one_output_same", decide_one_output_same},
    {"decide_one_output_changed", decide_one_output_changed},
    {"decide_two_output_same", decide_two_output_same},
    {"decide_two_output_first_changed", decide_two_output_first_changed},
    {"decide_two_output_second_changed", decide_two_output_second_changed},
    {"decide_two_output_both_changed", decide_two_output_both_changed},
    {"decide_partial_same", decide_partial_same},
    {"decide_partial_changed", decide_partial_changed},
    {"decide_zero_bytes_skipped", decide_zero_bytes_skipped},
    {"decide_diff_at_last_byte", decide_diff_at_last_byte},
    {"format_unknown", format_unknown},
    {"format_unreadable", format_unreadable},
    {"format_same", format_same},
    {"format_same_partial", format_same_partial},
    {"format_changed_arg", format_changed_arg},
    {"format_changed_arg_partial", format_changed_arg_partial},
    {"format_changed_two_args", format_changed_two_args},
    {"format_changed_two_args_partial", format_changed_two_args_partial},
    {"format_slot_argument_mapping", format_slot_argument_mapping},
    {"format_null_contract_fallback", format_null_contract_fallback},
    {"format_small_buffer_truncation", format_small_buffer_truncation},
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
        std::fprintf(stderr, "FAIL: usage: api_trace_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: api_trace_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: api_trace_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: api_trace_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
