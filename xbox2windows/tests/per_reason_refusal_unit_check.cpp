// Portable C++17 unit, boundary, ranking, delta-report, and
// header-mutation tests for x2w_startup::PerReasonRefusalCensus
// (src/startup_stubs/per_reason_refusal_census.h, Refs #1149).
//
// The census is a lock-protected, bounded per-(key, reason) refusal
// table: note() sanitizes the label/reason (nullptr/"" fall back,
// '\r'/'\n' become ' ', label to 31 chars, reason to 63 chars),
// counts distinct (key, reason) pairs up to max_entries == 128 with
// detail reporting for the first detail_entries == 8, keeps per-key
// totals up to max_keys == 1024 (key 0 counted apart as unkeyed),
// and report() emits a summary, per-pair lines, the top_keys == 32
// key totals, a key-overflow line, and a no-pipeline-key line, with
// periodic (only_if_changed) deltas that a forced report must not
// clear. It needs no device, no runtime and no disk: every case
// below is pure in-memory note()/report() traffic, so it compiles
// and runs with any C++17 compiler.
//
// Usage: per_reason_refusal_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently.
#include "startup_stubs/per_reason_refusal_census.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

using Census = x2w_startup::PerReasonRefusalCensus;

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
        std::fprintf(stderr, "FAIL: %s: %s: got %llu, expected %llu\n", name, what,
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

std::vector<std::string> collect_report(Census& census, bool only_if_changed)
{
    std::vector<std::string> lines;
    census.report([&](const char* line) { lines.emplace_back(line); }, only_if_changed);
    return lines;
}

bool report_returns(Census& census, bool only_if_changed, std::vector<std::string>& lines)
{
    lines.clear();
    return census.report([&](const char* line) { lines.emplace_back(line); }, only_if_changed);
}

bool contains_line(const std::vector<std::string>& lines, const std::string& expected)
{
    for (const auto& line : lines) {
        if (line == expected) return true;
    }
    return false;
}

bool contains_substring(const std::vector<std::string>& lines, const std::string& needle)
{
    for (const auto& line : lines) {
        if (line.find(needle) != std::string::npos) return true;
    }
    return false;
}

std::size_t count_with_prefix(const std::vector<std::string>& lines, const std::string& prefix)
{
    std::size_t count = 0;
    for (const auto& line : lines) {
        if (line.rfind(prefix, 0) == 0) ++count;
    }
    return count;
}

std::string find_with_prefix(const std::vector<std::string>& lines, const std::string& prefix)
{
    for (const auto& line : lines) {
        if (line.rfind(prefix, 0) == 0) return line;
    }
    return std::string();
}

// Parses "x2w-d3d12 <label> key-total <n>: key=<hex> calls=<n>" for a
// single-token label. Returns false when the line does not parse.
bool parse_key_total(const std::string& line, unsigned* index, std::uint64_t* key,
                     std::uint64_t* calls)
{
    char label[64] = {};
    unsigned parsed_index = 0;
    unsigned long long parsed_key = 0;
    unsigned long long parsed_calls = 0;
    if (std::sscanf(line.c_str(), "x2w-d3d12 %63s key-total %u: key=%llx calls=%llu", label,
                    &parsed_index, &parsed_key, &parsed_calls) != 4)
        return false;
    *index = parsed_index;
    *key = static_cast<std::uint64_t>(parsed_key);
    *calls = static_cast<std::uint64_t>(parsed_calls);
    return true;
}

bool parse_overflow(const std::string& line, unsigned* keys, std::uint64_t* calls,
                    std::uint64_t* unstored)
{
    char label[64] = {};
    unsigned parsed_keys = 0;
    unsigned long long parsed_calls = 0;
    unsigned long long parsed_unstored = 0;
    if (std::sscanf(line.c_str(), "x2w-d3d12 %63s key-overflow: keys %u calls %llu unstored-calls %llu",
                    label, &parsed_keys, &parsed_calls, &parsed_unstored) != 4)
        return false;
    *keys = parsed_keys;
    *calls = static_cast<std::uint64_t>(parsed_calls);
    *unstored = static_cast<std::uint64_t>(parsed_unstored);
    return true;
}

// Ordered key-total (key, calls) pairs from a report, in print order.
std::vector<std::pair<std::uint64_t, std::uint64_t>> key_totals_in_order(
    const std::vector<std::string>& lines, const char* label)
{
    const std::string prefix = std::string("x2w-d3d12 ") + label + " key-total ";
    std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
    for (const auto& line : lines) {
        if (line.rfind(prefix, 0) != 0) continue;
        unsigned index = 0;
        std::uint64_t key = 0;
        std::uint64_t calls = 0;
        if (!parse_key_total(line, &index, &key, &calls)) {
            std::fprintf(stderr, "FAIL: key-total line did not parse: %s\n", line.c_str());
            ++g_failures;
            continue;
        }
        expect_uint("key_totals_in_order", index, static_cast<unsigned>(out.size() + 1),
                    "key-total numbering to be sequential in ranked order");
        out.emplace_back(key, calls);
    }
    return out;
}

// ------------------------------------------------------- constructor/label

bool ctor_default_label()
{
    const char* name = "ctor_default_label";
    Census census;
    expect_true(name, census.note(1, "a"), "first pair to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusals: total 1; distinct keys 1, "
                                     "distinct pairs 1 (overflow calls 0)"),
                "default label to be per-reason in the summary");
    return true;
}

bool ctor_null_label()
{
    const char* name = "ctor_null_label";
    Census census(nullptr);
    expect_true(name, census.note(1, "a"), "first pair to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusals: total 1; distinct keys 1, "
                                     "distinct pairs 1 (overflow calls 0)"),
                "null label to fall back to per-reason in the summary");
    return true;
}

bool ctor_empty_label()
{
    const char* name = "ctor_empty_label";
    Census census("");
    expect_true(name, census.note(1, "a"), "first pair to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusals: total 1; distinct keys 1, "
                                     "distinct pairs 1 (overflow calls 0)"),
                "empty label to fall back to per-reason in the summary");
    return true;
}

bool ctor_long_label_truncated()
{
    const char* name = "ctor_long_label_truncated";
    // 42 chars; max_label_bytes == 32 keeps the first 31 plus the NUL.
    Census census("abcdefghijklmnopqrstuvwxyz0123456789ABCDEF");
    expect_true(name, census.note(1, "a"), "first pair to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 abcdefghijklmnopqrstuvwxyz01234 refusals: total 1; "
                                     "distinct keys 1, distinct pairs 1 (overflow calls 0)"),
                "label to be truncated to its first 31 chars");
    expect_true(name, !contains_substring(lines, "56789ABCDEF"),
                "truncated label tail to be absent from the report");
    return true;
}

bool ctor_label_newlines()
{
    const char* name = "ctor_label_newlines";
    Census census("slot\r67\nx");
    expect_true(name, census.note(1, "a"), "first pair to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 slot 67 x refusals: total 1; distinct keys 1, "
                                     "distinct pairs 1 (overflow calls 0)"),
                "CR/LF in the label to become spaces");
    return true;
}

// ------------------------------------------------------------- reason text

bool reason_null_empty_merge()
{
    const char* name = "reason_null_empty_merge";
    Census census;
    expect_true(name, census.note(1, nullptr), "null reason to be detailed on first insertion");
    expect_true(name, !census.note(1, ""), "empty reason to merge into the null reason");
    expect_u64(name, census.total(), 2, "total to count both notes");
    expect_uint(name, census.entry_count(), 1, "entry_count to stay 1 for the merged reason");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 1: key=0000000000000001 "
                                     "reason=unknown calls=2"),
                "null/empty reason to normalize to unknown with calls=2");
    return true;
}

bool reason_newlines_sanitized()
{
    const char* name = "reason_newlines_sanitized";
    Census census;
    expect_true(name, census.note(2, "line1\nline2\rline3"),
                "newline reason to be detailed on first insertion");
    expect_true(name, census.note(3, "a\rb"), "CR reason to be detailed on first insertion");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 1: key=0000000000000002 "
                                     "reason=line1 line2 line3 calls=1"),
                "LF and CR in a reason to become spaces");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 2: key=0000000000000003 "
                                     "reason=a b calls=1"),
                "CR in a reason to become a space");
    return true;
}

bool reason_long_truncated()
{
    const char* name = "reason_long_truncated";
    // 70 chars; max_reason_bytes == 64 keeps the first 63 plus the NUL.
    Census census;
    const std::string long_reason(70, 'r');
    expect_true(name, census.note(1, long_reason.c_str()), "long reason to be detailed");
    const std::string exact_reason(63, 's');
    expect_true(name, census.note(2, exact_reason.c_str()), "63-char reason to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    const std::string expected_long =
        std::string("x2w-d3d12 per-reason refusal 1: key=0000000000000001 reason=") +
        std::string(63, 'r') + " calls=1";
    const std::string expected_exact =
        std::string("x2w-d3d12 per-reason refusal 2: key=0000000000000002 reason=") +
        std::string(63, 's') + " calls=1";
    expect_true(name, contains_line(lines, expected_long),
                "70-char reason to be truncated to its first 63 chars");
    expect_true(name, contains_line(lines, expected_exact),
                "63-char reason to be kept whole");
    return true;
}

// ------------------------------------------------- distinct pairs and frame

bool distinct_pairs_first_frame()
{
    const char* name = "distinct_pairs_first_frame";
    Census census;
    expect_true(name, census.note(0x1001, "missing_root", 10), "first pair to be detailed");
    expect_true(name, census.note(0x1001, "srv_unavailable", 20),
                "second reason on the same key to be detailed");
    expect_true(name, census.note(0x2002, "missing_root", 30),
                "same reason on a new key to be detailed");
    expect_uint(name, census.entry_count(), 3, "entry_count to be 3 distinct pairs");
    expect_uint(name, census.distinct_keys(), 2, "distinct_keys to be 2");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 1: key=0000000000001001 "
                                     "reason=missing_root calls=1 first_seen_frame=10"),
                "first pair to carry first_seen_frame=10");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 2: key=0000000000001001 "
                                     "reason=srv_unavailable calls=1 first_seen_frame=20"),
                "second pair to carry first_seen_frame=20");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 3: key=0000000000002002 "
                                     "reason=missing_root calls=1 first_seen_frame=30"),
                "third pair to carry first_seen_frame=30");
    return true;
}

bool duplicate_preserves_first_frame()
{
    const char* name = "duplicate_preserves_first_frame";
    Census census;
    expect_true(name, census.note(0x1001, "missing_root", 10), "first pair to be detailed");
    expect_true(name, !census.note(0x1001, "missing_root", 99),
                "duplicate pair to not be detailed");
    expect_true(name, !census.note(0x1001, "missing_root", 42),
                "third hit of the pair to not be detailed");
    expect_u64(name, census.total(), 3, "total to count every duplicate note");
    expect_uint(name, census.entry_count(), 1, "entry_count to stay 1 for duplicates");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 1: key=0000000000001001 "
                                     "reason=missing_root calls=3 first_seen_frame=10"),
                "duplicate notes to increment calls but keep first_seen_frame=10");
    return true;
}

bool frame_negative_omitted_zero_emitted()
{
    const char* name = "frame_negative_omitted_zero_emitted";
    Census census;
    expect_true(name, census.note(1, "a"), "default frame -1 pair to be detailed");
    expect_true(name, census.note(2, "b", 0), "frame 0 pair to be detailed");
    expect_true(name, census.note(3, "c", -1), "explicit frame -1 pair to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    const std::string line_a = find_with_prefix(
        lines, "x2w-d3d12 per-reason refusal 1: key=0000000000000001 ");
    const std::string line_b = find_with_prefix(
        lines, "x2w-d3d12 per-reason refusal 2: key=0000000000000002 ");
    const std::string line_c = find_with_prefix(
        lines, "x2w-d3d12 per-reason refusal 3: key=0000000000000003 ");
    expect_true(name, line_a.find("first_seen_frame") == std::string::npos,
                "default frame -1 to omit first_seen_frame");
    expect_true(name, line_b.find("first_seen_frame=0") != std::string::npos,
                "frame 0 to emit first_seen_frame=0");
    expect_true(name, line_c.find("first_seen_frame") == std::string::npos,
                "explicit frame -1 to omit first_seen_frame");
    return true;
}

// ------------------------------------------------------------- detail budget

bool detail_budget_boundary()
{
    const char* name = "detail_budget_boundary";
    Census census;
    for (unsigned i = 1; i <= 7; ++i) {
        expect_true(name, census.note(i, "r"), "first seven distinct pairs to be detailed");
    }
    // A duplicate consumes no budget: the eighth distinct pair is
    // still detailed even after a repeat note.
    expect_true(name, !census.note(1, "r"), "duplicate pair to not be detailed");
    expect_true(name, census.note(8, "r"), "eighth distinct pair to be detailed");
    expect_true(name, !census.note(9, "r"), "ninth distinct pair to not be detailed");
    expect_true(name, !census.note(10, "r"), "tenth distinct pair to not be detailed");
    expect_uint(name, census.entry_count(), 10, "entry_count to keep growing past the budget");
    expect_u64(name, census.total(), 11, "total to count the duplicate too");
    return true;
}

// ------------------------------------------------------------ entry saturation

bool max_entries_saturation()
{
    const char* name = "max_entries_saturation";
    Census census;
    for (unsigned i = 0; i < Census::max_entries; ++i) {
        expect_true(name, census.note(1000 + i, "fill") == (i < Census::detail_entries),
                    "detail to be true only for the first eight insertions");
    }
    expect_uint(name, census.entry_count(), Census::max_entries, "entry_count to reach the cap");
    expect_uint(name, census.distinct_keys(), Census::max_entries,
                "distinct_keys to reach the cap");
    expect_u64(name, census.overflow_calls(), 0, "overflow_calls to be 0 at the cap");
    expect_true(name, !census.note(5000, "overflow"), "first call past the cap to not be detailed");
    expect_true(name, !census.note(5001, "overflow"), "second call past the cap to not be detailed");
    expect_u64(name, census.overflow_calls(), 2, "overflow_calls to be 2 past the cap");
    expect_u64(name, census.total(), 130, "total to count overflow calls");
    expect_uint(name, census.entry_count(), Census::max_entries,
                "entry_count to stay at the cap");
    expect_uint(name, census.distinct_keys(), Census::max_entries,
                "distinct_keys to stay at the cap for unstored pairs");
    // A duplicate of a stored pair past saturation is not overflow.
    expect_true(name, !census.note(1000, "fill"), "stored duplicate past the cap to not be detailed");
    expect_u64(name, census.overflow_calls(), 2, "stored duplicate to not count as overflow");
    expect_u64(name, census.total(), 131, "total to count the stored duplicate");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusals: total 131; distinct keys 128, "
                                     "distinct pairs 128 (overflow calls 2)"),
                "summary to pin total, distinct keys, pairs, and overflow at saturation");
    return true;
}

bool keys_past_pair_cap()
{
    const char* name = "keys_past_pair_cap";
    Census census("keys");
    static constexpr unsigned kStored = 208;
    static constexpr unsigned kBoosted = 40;
    for (unsigned i = 0; i < kStored; ++i) census.note(0x1000ull + i, "no_translation");
    // The last 40 keys never got a pair (they are past the 128-pair
    // cap), but each gets 10 more notes, so each totals 11 calls.
    for (unsigned i = 0; i < kBoosted; ++i) {
        for (unsigned n = 0; n < 10; ++n)
            census.note(0x1000ull + kStored - kBoosted + i, "no_translation");
    }
    static constexpr std::uint64_t kTotal = kStored + kBoosted * 10ull;
    expect_u64(name, census.total(), kTotal, "total to count every call");
    expect_uint(name, census.entry_count(), Census::max_entries, "pair table to stay at the cap");
    expect_u64(name, census.overflow_calls(), kStored - Census::max_entries + kBoosted * 10ull,
               "overflow_calls to count every call with no stored pair");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_uint(name, static_cast<unsigned>(lines.size()),
                1 + Census::max_entries + Census::top_keys + 1,
                "forced report to list summary, every pair, top keys, and one overflow line");
    expect_uint(name, static_cast<unsigned>(count_with_prefix(lines, "x2w-d3d12 keys refusal ")),
                Census::max_entries, "forced report to list every stored pair");
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> totals =
        key_totals_in_order(lines, "keys");
    expect_uint(name, static_cast<unsigned>(totals.size()), Census::top_keys,
                "report to list top_keys key totals");
    static constexpr std::uint64_t kSmallestBoosted = 0x1000ull + kStored - kBoosted;
    expect_true(name, !totals.empty() && totals[0].first == kSmallestBoosted && totals[0].second == 11,
                "smallest boosted key to rank first with calls=11");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 keys key-total 1: key=00000000000010a8 calls=11"),
                "smallest boosted key-total line to be exact");
    const std::string overflow = find_with_prefix(lines, "x2w-d3d12 keys key-overflow: ");
    unsigned overflow_keys = 0;
    std::uint64_t overflow_calls = 0;
    std::uint64_t unstored = 0;
    expect_true(name, parse_overflow(overflow, &overflow_keys, &overflow_calls, &unstored),
                "overflow line to parse");
    expect_uint(name, overflow_keys, kStored - Census::top_keys,
                "overflow keys to be the stored keys outside the top set");
    expect_u64(name, overflow_calls, kTotal - Census::top_keys * 11ull,
               "overflow calls to be total minus the shown key totals");
    expect_u64(name, unstored, 0, "unstored-calls to be 0 below the key cap");
    // A boosted key has no pair line even though it is ranked first.
    char boosted_hex[32] = {};
    std::snprintf(boosted_hex, sizeof(boosted_hex), "key=%016llx",
                  static_cast<unsigned long long>(kSmallestBoosted));
    bool saw_pair_for_boosted = false;
    for (const auto& line : lines) {
        if (line.rfind("x2w-d3d12 keys refusal ", 0) == 0 &&
            line.find(boosted_hex) != std::string::npos)
            saw_pair_for_boosted = true;
    }
    expect_true(name, !saw_pair_for_boosted, "a key past the pair cap to have no pair line");
    return true;
}

bool max_keys_saturation_unstored()
{
    const char* name = "max_keys_saturation_unstored";
    Census census("cap");
    for (unsigned i = 0; i < Census::max_keys; ++i) census.note(i + 1, "r");
    expect_u64(name, census.total(), Census::max_keys, "total to be max_keys after the fill");
    expect_uint(name, census.entry_count(), Census::max_entries,
                "entry_count to stay at the pair cap");
    expect_u64(name, census.overflow_calls(), Census::max_keys - Census::max_entries,
               "overflow_calls to count the pairs past the cap");
    static constexpr std::uint64_t kDropped = 0xffffffffffffffffull;
    for (int n = 0; n < 5; ++n) census.note(kDropped, "r");
    expect_u64(name, census.total(), Census::max_keys + 5, "total to count unstored-key calls");
    expect_u64(name, census.overflow_calls(), Census::max_keys - Census::max_entries + 5,
               "unstored-key calls to also count as pair overflow");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name, !contains_substring(lines, "ffffffffffffffff"),
                "a key past max_keys to never be printed");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 cap refusals: total 1029; distinct keys 128, "
                                     "distinct pairs 128 (overflow calls 901)"),
                "summary to pin total, distinct keys, pairs, and overflow past the key cap");
    const std::string overflow = find_with_prefix(lines, "x2w-d3d12 cap key-overflow: ");
    unsigned overflow_keys = 0;
    std::uint64_t overflow_calls = 0;
    std::uint64_t unstored = 0;
    expect_true(name, parse_overflow(overflow, &overflow_keys, &overflow_calls, &unstored),
                "overflow line to parse");
    expect_uint(name, overflow_keys, Census::max_keys - Census::top_keys,
                "overflow keys to be the stored keys outside the top set");
    expect_u64(name, overflow_calls, Census::max_keys - Census::top_keys,
               "overflow calls to be the one-call keys outside the top set");
    expect_u64(name, unstored, 5, "unstored-calls to survive the key cap");
    return true;
}

// ------------------------------------------------------------------ key zero

bool key_zero_ranked_excluded()
{
    const char* name = "key_zero_ranked_excluded";
    Census census("pipes");
    expect_true(name, census.note(0, "graphics/no_pipeline_key"), "key 0 pair to be detailed");
    expect_true(name, census.note(0x22, "graphics/no_translation"), "real key pair to be detailed");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_true(name, contains_line(lines, "x2w-d3d12 pipes no-pipeline-key: calls 1"),
                "unkeyed total to be named");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 pipes key-total 1: key=0000000000000022 calls=1"),
                "the real key to be ranked");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 pipes refusal 1: key=0000000000000000 "
                                     "reason=graphics/no_pipeline_key calls=1"),
                "key 0 to still have a pair line");
    for (const auto& line : lines) {
        expect_true(name,
                    !(line.find("key-total") != std::string::npos &&
                      line.find("key=0000000000000000") != std::string::npos),
                    "key 0 to never appear as a ranked pipeline");
    }
    return true;
}

bool key_zero_entry_cap()
{
    const char* name = "key_zero_entry_cap";
    Census census;
    for (unsigned i = 0; i < 130; ++i) {
        census.note(0, ("r" + std::to_string(i)).c_str());
    }
    expect_u64(name, census.total(), 130, "total to count every key-0 note");
    expect_uint(name, census.entry_count(), Census::max_entries,
                "key-0 pairs to fill entries up to the cap");
    expect_uint(name, census.distinct_keys(), 1, "distinct_keys to be 1 for key 0 alone");
    expect_u64(name, census.overflow_calls(), 2, "overflow_calls to be 2 past the key-0 cap");
    const std::vector<std::string> lines = collect_report(census, false);
    expect_uint(name, static_cast<unsigned>(lines.size()), 1 + Census::max_entries + 1,
                "forced report to be summary, 128 key-0 pairs, and the no-pipeline-key line");
    expect_true(name, contains_line(lines, "x2w-d3d12 per-reason no-pipeline-key: calls 130"),
                "unkeyed total to count every key-0 note");
    expect_true(name, !contains_substring(lines, "key-total"),
                "key 0 to produce no ranked key-total line");
    expect_true(name, !contains_substring(lines, "key-overflow"),
                "key 0 alone to produce no key-overflow line");
    return true;
}

// ------------------------------------------------------------ report / delta

bool report_empty_and_forced()
{
    const char* name = "report_empty_and_forced";
    Census census;
    std::vector<std::string> lines;
    expect_true(name, !report_returns(census, true, lines),
                "empty periodic report to return false");
    expect_true(name, lines.empty(), "empty periodic report to emit nothing");
    expect_true(name, report_returns(census, false, lines), "empty forced report to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 1, "empty forced report to emit one line");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusals: total 0; distinct keys 0, "
                                     "distinct pairs 0 (overflow calls 0)"),
                "empty forced report to emit only the zero summary");
    expect_true(name, report_returns(census, false, lines),
                "a second empty forced report to still return true");
    expect_true(name, !report_returns(census, true, lines),
                "empty periodic report to stay false after forced reports");
    return true;
}

bool report_forced_leaves_delta()
{
    const char* name = "report_forced_leaves_delta";
    Census census("delta");
    expect_true(name, census.note(1, "a"), "first pair to be detailed");
    std::vector<std::string> lines;
    expect_true(name, report_returns(census, true, lines), "first periodic report to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 3,
                "first periodic report to be summary, pair, and key-total");
    census.note(1, "a");  // duplicate: increments calls, returns false by design
    expect_true(name, report_returns(census, false, lines), "forced report to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 4,
                "forced report to be summary, pair, key-total, and the overflow line");
    expect_true(name, contains_line(lines, "x2w-d3d12 delta key-overflow: keys 0 calls 0 "
                                           "unstored-calls 0"),
                "forced report to emit the zero key-overflow line");
    // The forced report must not have cleared the delta: the next
    // periodic report still sees the duplicate as a change.
    expect_true(name, report_returns(census, true, lines),
                "periodic report after a forced report to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 3,
                "periodic delta after a forced report to be summary, pair, and key-total");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 delta refusal 1: key=0000000000000001 "
                                     "reason=a calls=2"),
                "delta pair to show calls=2");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 delta key-total 1: key=0000000000000001 calls=2"),
                "delta key-total to show calls=2");
    expect_true(name, !contains_substring(lines, "key-overflow"),
                "delta report to omit the unchanged key-overflow line");
    expect_true(name, !report_returns(census, true, lines),
                "periodic report to return false once the delta is reported");
    expect_true(name, lines.empty(), "unchanged periodic report to emit nothing");
    return true;
}

bool report_periodic_delta_only_changed()
{
    const char* name = "report_periodic_delta_only_changed";
    Census census;
    expect_true(name, census.note(1, "a"), "first pair to be detailed");
    expect_true(name, census.note(2, "b"), "second pair to be detailed");
    std::vector<std::string> lines;
    expect_true(name, report_returns(census, true, lines), "first periodic report to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 5,
                "first periodic report to be summary, two pairs, and two key-totals");
    census.note(2, "b");  // duplicate: increments calls, returns false by design
    expect_true(name, report_returns(census, true, lines), "delta periodic report to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 3,
                "delta to be summary, the changed pair, and its key-total");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 2: key=0000000000000002 "
                                     "reason=b calls=2"),
                "delta to print the changed pair with calls=2");
    // Key 2 now has the most calls, so it ranks first (key-total 1);
    // the unchanged key 1 would rank second and must be omitted.
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason key-total 1: key=0000000000000002 "
                                     "calls=2"),
                "delta to print the changed key-total with calls=2");
    expect_true(name, !contains_substring(lines, "reason=a"),
                "delta to omit the unchanged pair");
    expect_true(name, !contains_substring(lines, "key-total 2:"),
                "delta to omit the unchanged key-total");
    expect_true(name, census.note(3, "c"), "new pair to be detailed");
    expect_true(name, report_returns(census, true, lines), "new-pair delta to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 3,
                "new-pair delta to be summary, the new pair, and its key-total");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 per-reason refusal 3: key=0000000000000003 "
                                     "reason=c calls=1"),
                "new-pair delta to print the new pair");
    return true;
}

// ------------------------------------------------------------ ranking / overflow

bool report_top_keys_sort_tie_break()
{
    const char* name = "report_top_keys_sort_tie_break";
    Census census("top");
    static constexpr std::uint64_t kKeys[] = {0x20, 0x50, 0x10, 0x30, 0x40};
    static constexpr unsigned kCalls[] = {5, 5, 3, 3, 1};
    for (std::size_t i = 0; i < 5; ++i) {
        for (unsigned n = 0; n < kCalls[i]; ++n) census.note(kKeys[i], "r");
    }
    const std::vector<std::string> lines = collect_report(census, false);
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> totals =
        key_totals_in_order(lines, "top");
    static constexpr std::pair<std::uint64_t, std::uint64_t> kExpected[] = {
        {0x20, 5}, {0x50, 5}, {0x10, 3}, {0x30, 3}, {0x40, 1}};
    expect_uint(name, static_cast<unsigned>(totals.size()), 5, "five key totals to be ranked");
    if (totals.size() == 5) {
        for (std::size_t i = 0; i < 5; ++i) {
            if (totals[i] != kExpected[i]) {
                std::fprintf(stderr,
                             "FAIL: %s: rank %zu: got key=%llx calls=%llu, expected key=%llx "
                             "calls=%llu\n",
                             name, i + 1, static_cast<unsigned long long>(totals[i].first),
                             static_cast<unsigned long long>(totals[i].second),
                             static_cast<unsigned long long>(kExpected[i].first),
                             static_cast<unsigned long long>(kExpected[i].second));
                ++g_failures;
            }
        }
    }
    return true;
}

bool report_top_keys_cutoff_32()
{
    const char* name = "report_top_keys_cutoff_32";
    Census census("cut");
    for (unsigned i = 1; i <= 40; ++i) census.note(i, "r");
    for (unsigned n = 0; n < 5; ++n) census.note(100, "r");
    for (unsigned n = 0; n < 5; ++n) census.note(101, "r");
    expect_u64(name, census.total(), 50, "total to be 40 one-call keys plus 5+5 boosted");
    const std::vector<std::string> lines = collect_report(census, false);
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> totals =
        key_totals_in_order(lines, "cut");
    expect_uint(name, static_cast<unsigned>(totals.size()), Census::top_keys,
                "report to list exactly top_keys key totals");
    if (totals.size() == Census::top_keys) {
        expect_true(name, totals[0].first == 100 && totals[0].second == 5,
                    "boosted key 100 to rank first with calls=5");
        expect_true(name, totals[1].first == 101 && totals[1].second == 5,
                    "boosted key 101 to rank second with calls=5");
        expect_true(name, totals[2].first == 1 && totals[2].second == 1,
                    "smallest one-call key to rank third");
        expect_true(name, totals[31].first == 30 && totals[31].second == 1,
                    "thirty-second ranked key to be key 30");
    }
    for (unsigned key = 31; key <= 40; ++key) {
        char needle[64] = {};
        std::snprintf(needle, sizeof(needle), "key=%016llx calls=1",
                      static_cast<unsigned long long>(key));
        bool ranked = false;
        for (const auto& line : lines) {
            if (line.rfind("x2w-d3d12 cut key-total ", 0) == 0 &&
                line.find(needle) != std::string::npos)
                ranked = true;
        }
        expect_true(name, !ranked, "keys 31-40 to be outside the top set");
    }
    const std::string overflow = find_with_prefix(lines, "x2w-d3d12 cut key-overflow: ");
    unsigned overflow_keys = 0;
    std::uint64_t overflow_calls = 0;
    std::uint64_t unstored = 0;
    expect_true(name, parse_overflow(overflow, &overflow_keys, &overflow_calls, &unstored),
                "overflow line to parse");
    expect_uint(name, overflow_keys, 10, "overflow keys to be 42 stored minus 32 shown");
    expect_u64(name, overflow_calls, 10, "overflow calls to be the ten excluded one-call keys");
    expect_u64(name, unstored, 0, "unstored-calls to be 0");
    return true;
}

bool report_key_overflow_omission_emission()
{
    const char* name = "report_key_overflow_omission_emission";
    // At or below the top set, a forced report still emits the zero
    // overflow line, while a first periodic report omits it.
    {
        Census forced("small");
        forced.note(1, "a");
        forced.note(2, "b");
        const std::vector<std::string> lines = collect_report(forced, false);
        expect_true(name,
                    contains_line(lines, "x2w-d3d12 small key-overflow: keys 0 calls 0 "
                                         "unstored-calls 0"),
                    "forced report with two keys to emit the zero overflow line");
    }
    {
        Census periodic("small");
        periodic.note(1, "a");
        periodic.note(2, "b");
        std::vector<std::string> lines;
        expect_true(name, report_returns(periodic, true, lines),
                    "first periodic report with two keys to return true");
        expect_uint(name, static_cast<unsigned>(lines.size()), 5,
                    "first periodic report to be summary, two pairs, and two key-totals");
        expect_true(name, !contains_substring(lines, "key-overflow"),
                    "first periodic report with two keys to omit the overflow line");
    }
    // Above the top set, a first periodic report emits the overflow line.
    {
        Census many("many");
        for (unsigned i = 1; i <= 40; ++i) many.note(i, "r");
        std::vector<std::string> lines;
        expect_true(name, report_returns(many, true, lines),
                    "first periodic report with forty keys to return true");
        expect_true(name,
                    contains_line(lines, "x2w-d3d12 many key-overflow: keys 8 calls 8 "
                                         "unstored-calls 0"),
                    "first periodic report with forty keys to emit the overflow line");
    }
    return true;
}

bool report_key_overflow_delta_change()
{
    const char* name = "report_key_overflow_delta_change";
    Census census("ovf");
    for (unsigned i = 1; i <= 32; ++i) {
        for (unsigned n = 0; n < 10; ++n) census.note(i, "r");
    }
    for (unsigned i = 33; i <= 40; ++i) census.note(i, "r");
    std::vector<std::string> lines;
    expect_true(name, report_returns(census, true, lines), "first periodic report to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 1 + 40 + 32 + 1,
                "first periodic report to be summary, pairs, top keys, and overflow");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 ovf key-overflow: keys 8 calls 8 "
                                     "unstored-calls 0"),
                "first overflow line to be keys 8 calls 8");
    // One more note on a key outside the top set: its pair changes
    // and the overflow total changes, but it still ranks outside.
    census.note(40, "r");  // duplicate: increments calls, returns false by design
    expect_true(name, report_returns(census, true, lines), "overflow delta to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 3,
                "overflow delta to be summary, the changed pair, and the overflow line");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 ovf refusal 40: key=0000000000000028 "
                                     "reason=r calls=2"),
                "overflow delta to print the changed pair with calls=2");
    expect_true(name,
                contains_line(lines, "x2w-d3d12 ovf key-overflow: keys 8 calls 9 "
                                     "unstored-calls 0"),
                "overflow delta to print the updated overflow line with calls 9");
    expect_true(name, !contains_substring(lines, "key-total"),
                "overflow delta to print no key-total for the still-unranked key");
    return true;
}

bool report_unkeyed_delta()
{
    const char* name = "report_unkeyed_delta";
    Census census("unkeyed");
    expect_true(name, census.note(0, "r"), "key 0 pair to be detailed");
    std::vector<std::string> lines;
    expect_true(name, report_returns(census, true, lines), "first unkeyed delta to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 3,
                "first unkeyed delta to be summary, pair, and no-pipeline-key");
    expect_true(name, contains_line(lines, "x2w-d3d12 unkeyed no-pipeline-key: calls 1"),
                "first unkeyed delta to name calls 1");
    expect_true(name, !report_returns(census, true, lines),
                "unchanged unkeyed periodic report to return false");
    census.note(0, "r");  // duplicate: increments calls, returns false by design
    expect_true(name, report_returns(census, true, lines), "second unkeyed delta to return true");
    expect_uint(name, static_cast<unsigned>(lines.size()), 3,
                "second unkeyed delta to be summary, pair, and no-pipeline-key");
    expect_true(name, contains_line(lines, "x2w-d3d12 unkeyed no-pipeline-key: calls 2"),
                "second unkeyed delta to name calls 2");
    expect_true(name, report_returns(census, false, lines), "forced unkeyed report to return true");
    expect_true(name, contains_line(lines, "x2w-d3d12 unkeyed no-pipeline-key: calls 2"),
                "forced unkeyed report to still name calls 2");
    return true;
}

// ------------------------------------------------------------- multithreaded

bool multithreaded_note_report()
{
    const char* name = "multithreaded_note_report";
    // Phase 1: disjoint keys, one per thread, noted concurrently.
    {
        Census census;
        static constexpr int kThreads = 8;
        static constexpr int kNotes = 100;
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&census, t]() {
                static constexpr int kThreadNotes = 100;
                for (int n = 0; n < kThreadNotes; ++n)
                    census.note(static_cast<std::uint64_t>(t + 1), "stress");
            });
        }
        for (auto& thread : threads) thread.join();
        expect_u64(name, census.total(), kThreads * kNotes,
                   "concurrent total to be threads * notes");
        expect_uint(name, census.entry_count(), 8, "concurrent entry_count to be 8 pairs");
        expect_uint(name, census.distinct_keys(), 8, "concurrent distinct_keys to be 8");
        expect_u64(name, census.overflow_calls(), 0, "concurrent overflow_calls to be 0");
        const std::vector<std::string> lines = collect_report(census, false);
        expect_uint(name, static_cast<unsigned>(lines.size()), 1 + 8 + 8 + 1,
                    "forced report after concurrent notes to be summary, pairs, totals, overflow");
        expect_true(name,
                    contains_line(lines, "x2w-d3d12 per-reason refusals: total 800; distinct keys "
                                         "8, distinct pairs 8 (overflow calls 0)"),
                    "summary after concurrent notes to pin total 800");
        // Phase 1b: concurrent forced reports are idempotent: each
        // thread sees the same 18 lines and the same summary.
        std::vector<std::vector<std::string>> reports(static_cast<std::size_t>(kThreads));
        std::vector<std::thread> reporters;
        for (int t = 0; t < kThreads; ++t) {
            reporters.emplace_back([&census, &reports, t]() {
                reports[static_cast<std::size_t>(t)] = collect_report(census, false);
            });
        }
        for (auto& thread : reporters) thread.join();
        for (int t = 0; t < kThreads; ++t) {
            expect_uint(name, static_cast<unsigned>(reports[static_cast<std::size_t>(t)].size()), 18,
                        "each concurrent forced report to emit 18 lines");
            expect_true(name,
                        contains_line(reports[static_cast<std::size_t>(t)],
                                      "x2w-d3d12 per-reason refusals: total 800; distinct keys 8, "
                                      "distinct pairs 8 (overflow calls 0)"),
                        "each concurrent forced report to see total 800");
        }
    }
    // Phase 2: notes and forced reports interleaved concurrently;
    // only the final aggregated totals are asserted.
    {
        Census census;
        static constexpr int kThreads = 4;
        static constexpr int kNotes = 100;
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&census, t]() {
                static constexpr int kThreadNotes = 100;
                for (int n = 0; n < kThreadNotes; ++n) {
                    census.note(static_cast<std::uint64_t>(t + 1), "stress");
                    if (n % 10 == 0) {
                        std::vector<std::string> lines;
                        census.report([&](const char* line) { lines.emplace_back(line); }, false);
                    }
                }
            });
        }
        for (auto& thread : threads) thread.join();
        expect_u64(name, census.total(), kThreads * kNotes,
                   "interleaved total to be threads * notes");
        expect_uint(name, census.entry_count(), 4, "interleaved entry_count to be 4 pairs");
        expect_uint(name, census.distinct_keys(), 4, "interleaved distinct_keys to be 4");
        expect_u64(name, census.overflow_calls(), 0, "interleaved overflow_calls to be 0");
        const std::vector<std::string> lines = collect_report(census, false);
        expect_true(name,
                    contains_line(lines, "x2w-d3d12 per-reason refusals: total 400; distinct keys "
                                         "4, distinct pairs 4 (overflow calls 0)"),
                    "summary after interleaved notes and reports to pin total 400");
    }
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"ctor_default_label", ctor_default_label},
    {"ctor_null_label", ctor_null_label},
    {"ctor_empty_label", ctor_empty_label},
    {"ctor_long_label_truncated", ctor_long_label_truncated},
    {"ctor_label_newlines", ctor_label_newlines},
    {"reason_null_empty_merge", reason_null_empty_merge},
    {"reason_newlines_sanitized", reason_newlines_sanitized},
    {"reason_long_truncated", reason_long_truncated},
    {"distinct_pairs_first_frame", distinct_pairs_first_frame},
    {"duplicate_preserves_first_frame", duplicate_preserves_first_frame},
    {"frame_negative_omitted_zero_emitted", frame_negative_omitted_zero_emitted},
    {"detail_budget_boundary", detail_budget_boundary},
    {"max_entries_saturation", max_entries_saturation},
    {"keys_past_pair_cap", keys_past_pair_cap},
    {"max_keys_saturation_unstored", max_keys_saturation_unstored},
    {"key_zero_ranked_excluded", key_zero_ranked_excluded},
    {"key_zero_entry_cap", key_zero_entry_cap},
    {"report_empty_and_forced", report_empty_and_forced},
    {"report_forced_leaves_delta", report_forced_leaves_delta},
    {"report_periodic_delta_only_changed", report_periodic_delta_only_changed},
    {"report_top_keys_sort_tie_break", report_top_keys_sort_tie_break},
    {"report_top_keys_cutoff_32", report_top_keys_cutoff_32},
    {"report_key_overflow_omission_emission", report_key_overflow_omission_emission},
    {"report_key_overflow_delta_change", report_key_overflow_delta_change},
    {"report_unkeyed_delta", report_unkeyed_delta},
    {"multithreaded_note_report", multithreaded_note_report},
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
        std::fprintf(stderr, "FAIL: usage: per_reason_refusal_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: per_reason_refusal_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: per_reason_refusal_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: per_reason_refusal_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
