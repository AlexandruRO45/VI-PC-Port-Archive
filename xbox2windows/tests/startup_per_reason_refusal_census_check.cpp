// Device-free checks for src/startup_stubs/per_reason_refusal_census.h: counts every refusal
// reason per key rather than overwriting earlier reasons with the last one.
// Compile with -DX2W_CENSUS_KEEP_LAST or -DX2W_CENSUS_KEEP_FIRST for the two negative controls
// (testing the real PerReasonRefusalCensus class under single-reason-per-key regressions).
#include "startup_stubs/per_reason_refusal_census.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(const char* what, bool ok)
{
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what);
}

std::vector<std::string> collect_report(x2w_startup::PerReasonRefusalCensus& census, bool only_if_changed)
{
    std::vector<std::string> lines;
    census.report([&](const char* line) { lines.emplace_back(line); }, only_if_changed);
    return lines;
}

bool contains_line(const std::vector<std::string>& lines, const std::string& expected)
{
    for (const auto& line : lines) {
        if (line == expected) return true;
    }
    return false;
}

void check_two_reasons_per_key()
{
    using namespace x2w_startup;
    constexpr std::uint64_t key1 = 0x1000000000000001ull;
    constexpr std::uint64_t key2 = 0x2000000000000002ull;
    constexpr const char* reason_a = "missing_root";
    constexpr const char* reason_b = "srv_unavailable";

    PerReasonRefusalCensus census("slot 67");
    check("first pair on key1 is detailed", census.note(key1, reason_a));
    check("repeat pair on key1 is not detailed", !census.note(key1, reason_a));
    check("second reason on key1 is detailed", census.note(key1, reason_b));
    check("repeat of second reason on key1 is not detailed", !census.note(key1, reason_b));
    check("third hit of second reason on key1 is not detailed", !census.note(key1, reason_b));

    // Interleave reasons on a second key so reason counts cannot alias across keys.
    check("key2 uav_missing is detailed", census.note(key2, "uav_missing"));
    check("key2 missing_root is detailed", census.note(key2, reason_a));
    check("key2 second uav_missing is not detailed", !census.note(key2, "uav_missing"));

    const std::vector<std::string> observed = collect_report(census, true);
    const std::string exp_summary =
        "x2w-d3d12 slot 67 refusals: total 8; distinct keys 2, distinct pairs 4 (overflow calls 0)";
    const std::string exp_k1_a = "x2w-d3d12 slot 67 refusal 1: key=1000000000000001 reason=missing_root calls=2";
    const std::string exp_k1_b = "x2w-d3d12 slot 67 refusal 2: key=1000000000000001 reason=srv_unavailable calls=3";
    const std::string exp_k2_uav = "x2w-d3d12 slot 67 refusal 3: key=2000000000000002 reason=uav_missing calls=2";
    const std::string exp_k2_root = "x2w-d3d12 slot 67 refusal 4: key=2000000000000002 reason=missing_root calls=1";

    if (!contains_line(observed, exp_k1_a) || !contains_line(observed, exp_k1_b)) {
        std::printf("expected both key1 reasons: %s calls=2 and %s calls=3\n", reason_a, reason_b);
        for (const auto& line : observed) {
            std::printf("  observed: %s\n", line.c_str());
        }
    }

    check("summary includes both keys and all four pairs", contains_line(observed, exp_summary));
    check("key1 keeps first reason missing_root with calls=2", contains_line(observed, exp_k1_a));
    check("key1 keeps second reason srv_unavailable with calls=3", contains_line(observed, exp_k1_b));
    check("key2 keeps interleaved uav_missing with calls=2", contains_line(observed, exp_k2_uav));
    check("key2 keeps interleaved missing_root with calls=1", contains_line(observed, exp_k2_root));
}

void check_limits_and_periodic_deltas()
{
    using namespace x2w_startup;
    PerReasonRefusalCensus census;
    check("empty periodic report is skipped", collect_report(census, true).empty());
    check("empty forced report still emits summary", collect_report(census, false).size() == 1);

    // Null/empty reasons normalize to unknown and newlines become spaces.
    check("null reason is detailed", census.note(1, nullptr));
    check("empty reason merges into unknown", !census.note(1, ""));
    check("newline sanitized reason is detailed", census.note(2, "line1\nline2"));

    for (unsigned i = 2; i < PerReasonRefusalCensus::detail_entries; ++i) {
        check("entries up to detail_entries are detailed", census.note(100 + i, "r"));
    }
    check("ninth distinct entry is not detailed", !census.note(999, "r"));

    while (census.entry_count() < PerReasonRefusalCensus::max_entries) {
        census.note(1000 + census.entry_count(), "fill");
    }
    check("entry past max_entries is not detailed", !census.note(5000, "overflow"));
    check("second call past max_entries counts as overflow", !census.note(5001, "overflow"));
    check("overflow count is two", census.overflow_calls() == 2);

    const auto full = collect_report(census, true);
    // Pair lines stay capped. Key totals add the top keys and one overflow line.
    check("report has summary, every pair, the top keys and the overflow line",
          full.size() == 1 + PerReasonRefusalCensus::max_entries + PerReasonRefusalCensus::top_keys + 1);
    check("unknown normalized and merged",
          contains_line(full, "x2w-d3d12 per-reason refusal 1: key=0000000000000001 reason=unknown calls=2"));
    check("newline replaced by space",
          contains_line(full, "x2w-d3d12 per-reason refusal 2: key=0000000000000002 reason=line1 line2 calls=1"));

    check("unchanged periodic report is skipped", collect_report(census, true).empty());
    census.note(1, nullptr);
    const auto delta = collect_report(census, true);
    check("periodic delta prints the summary, the changed pair and that key total",
          delta.size() == 3 &&
              delta[1] == "x2w-d3d12 per-reason refusal 1: key=0000000000000001 reason=unknown calls=3" &&
              delta[2] == "x2w-d3d12 per-reason key-total 1: key=0000000000000001 calls=3");

    census.note(2, "line1\nline2");
    check("forced report prints every pair, the top keys and the overflow line",
          collect_report(census, false).size() ==
              1 + PerReasonRefusalCensus::max_entries + PerReasonRefusalCensus::top_keys + 1);
    const auto after_forced = collect_report(census, true);
    check("forced report does not hide next periodic delta",
          after_forced.size() == 3 &&
              after_forced[1] == "x2w-d3d12 per-reason refusal 2: key=0000000000000002 reason=line1 line2 calls=2" &&
              after_forced[2] == "x2w-d3d12 per-reason key-total 2: key=0000000000000002 calls=2");
}

void check_key_totals_past_pair_cap()
{
    using namespace x2w_startup;
    PerReasonRefusalCensus census("keys");
    constexpr unsigned extra = 80;
    const unsigned stored = PerReasonRefusalCensus::max_entries + extra;
    for (unsigned i = 0; i < stored; ++i) census.note(0x1000ull + i, "no_translation");
    constexpr unsigned boosted = 40;
    for (unsigned i = 0; i < boosted; ++i)
        for (unsigned n = 0; n < 10; ++n)
            census.note(0x1000ull + stored - boosted + i, "no_translation");

    const unsigned long long total = static_cast<unsigned long long>(stored) + boosted * 10ull;
    check("pair table stays at the cap", census.entry_count() == PerReasonRefusalCensus::max_entries);
    check("pair overflow counts calls with no stored pair",
          census.overflow_calls() == extra + boosted * 10ull);
    check("total counts every call", census.total() == total);

    const auto lines = collect_report(census, false);
    unsigned pairs = 0, key_lines = 0;
    std::string overflow;
    unsigned long long shown_calls = 0;
    std::uint64_t first_key = 0;
    for (const auto& line : lines) {
        if (line.rfind("x2w-d3d12 keys refusal ", 0) == 0) ++pairs;
        if (line.rfind("x2w-d3d12 keys key-total ", 0) == 0) {
            unsigned index = 0;
            unsigned long long key = 0, calls = 0;
            if (std::sscanf(line.c_str(), "x2w-d3d12 keys key-total %u: key=%llx calls=%llu", &index, &key, &calls) != 3) {
                check("key-total line parses", false);
                return;
            }
            if (key_lines == 0) first_key = key;
            ++key_lines;
            shown_calls += calls;
            check("a one-call key is outside the top set", key >= 0x1000ull + stored - boosted);
        }
        if (line.rfind("x2w-d3d12 keys key-overflow:", 0) == 0) overflow = line;
    }
    check("forced report still lists every stored pair", pairs == PerReasonRefusalCensus::max_entries);
    check("report lists top_keys key totals", key_lines == PerReasonRefusalCensus::top_keys);
    const std::uint64_t smallest_boosted = 0x1000ull + stored - boosted;
    check("the smallest tied key is ranked first", first_key == smallest_boosted);
    unsigned overflow_keys = 0;
    unsigned long long overflow_calls = 0, unstored = 0;
    const int parsed = std::sscanf(overflow.c_str(),
                                    "x2w-d3d12 keys key-overflow: keys %u calls %llu unstored-calls %llu",
                                    &overflow_keys, &overflow_calls, &unstored);
    check("overflow line names the keys past the top set", parsed == 3);
    check("overflow key count is the stored keys that were not printed",
          overflow_keys == stored - PerReasonRefusalCensus::top_keys);
    check("printed totals plus overflow equal every call",
          shown_calls + overflow_calls + unstored == total && unstored == 0);

    // A key that never received a pair still keeps its total: the boosted keys are past the pair cap.
    bool saw_pair_for_boosted = false;
    char boosted_hex[32];
    std::snprintf(boosted_hex, sizeof(boosted_hex), "key=%016llx", static_cast<unsigned long long>(smallest_boosted));
    for (const auto& line : lines) {
        if (line.rfind("x2w-d3d12 keys refusal ", 0) == 0 && line.find(boosted_hex) != std::string::npos)
            saw_pair_for_boosted = true;
    }
    check("a key past the pair cap has no pair line", !saw_pair_for_boosted);
    check("that key is still in the key totals",
          contains_line(lines, std::string("x2w-d3d12 keys key-total 1: ") + boosted_hex + " calls=11"));

    PerReasonRefusalCensus capped("cap");
    for (unsigned i = 0; i < PerReasonRefusalCensus::max_keys; ++i) capped.note(i + 1, "r");
    constexpr std::uint64_t dropped = 0xffffffffffffffffull;
    for (int n = 0; n < 5; ++n) capped.note(dropped, "r");
    const auto capped_lines = collect_report(capped, false);
    std::string capped_overflow;
    bool saw_dropped = false;
    for (const auto& line : capped_lines) {
        if (line.find("ffffffffffffffff") != std::string::npos) saw_dropped = true;
        if (line.rfind("x2w-d3d12 cap key-overflow:", 0) == 0) capped_overflow = line;
    }
    check("a key past max_keys is not printed", !saw_dropped);
    unsigned cap_keys = 0;
    unsigned long long cap_calls = 0, cap_unstored = 0;
    const int cap_parsed = std::sscanf(capped_overflow.c_str(),
                                        "x2w-d3d12 cap key-overflow: keys %u calls %llu unstored-calls %llu",
                                        &cap_keys, &cap_calls, &cap_unstored);
    check("unstored calls survive the key cap", cap_parsed == 3 && cap_unstored == 5);
    check("overflow keys are the stored keys outside the top set",
          cap_keys == PerReasonRefusalCensus::max_keys - PerReasonRefusalCensus::top_keys);
    check("unstored calls are outside the stored overflow",
          cap_calls == PerReasonRefusalCensus::max_keys - PerReasonRefusalCensus::top_keys);
}

void check_unkeyed_is_not_ranked()
{
    using namespace x2w_startup;
    PerReasonRefusalCensus census("pipes");
    check("null key is recorded", census.note(0, "graphics/no_pipeline_key"));
    check("a real key is recorded", census.note(0x22, "graphics/no_translation"));
    const auto lines = collect_report(census, false);
    check("unkeyed total is named", contains_line(lines, "x2w-d3d12 pipes no-pipeline-key: calls 1"));
    check("the real key is ranked",
          contains_line(lines, "x2w-d3d12 pipes key-total 1: key=0000000000000022 calls=1"));
    for (const auto& line : lines) {
        const bool ranked_zero = line.find("key-total") != std::string::npos &&
            line.find("key=0000000000000000") != std::string::npos;
        check("key 0 is not a ranked pipeline", !ranked_zero);
    }
    const auto periodic = collect_report(census, true);
    check("periodic report names the unkeyed total",
          contains_line(periodic, "x2w-d3d12 pipes no-pipeline-key: calls 1"));
    const auto quiet = collect_report(census, true);
    check("an unchanged unkeyed total is not repeated",
          !contains_line(quiet, "x2w-d3d12 pipes no-pipeline-key: calls 1"));
}

}  // namespace

int main(int argc, char**)
{
    if (argc != 1) {
        std::fprintf(stderr, "usage: startup_per_reason_refusal_census_check\n");
        return 2;
    }

    check_two_reasons_per_key();
    check_limits_and_periodic_deltas();
    check_key_totals_past_pair_cap();
    check_unkeyed_is_not_ranked();

    if (failures) {
        std::printf("startup_per_reason_refusal_census: FAIL (%d checks)\n", failures);
        return 1;
    }
    std::printf("startup_per_reason_refusal_census: PASS (distinct keys=2, pairs=4, detail=8, max=%u)\n",
                x2w_startup::PerReasonRefusalCensus::max_entries);
    return 0;
}
