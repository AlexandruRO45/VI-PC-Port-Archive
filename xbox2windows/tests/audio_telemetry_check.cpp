// Portable C++17 unit, boundary, thread-saturation, and header-mutation
// tests for x2w_audio (src/startup_stubs/audio_telemetry.h, Refs #1149).
//
// The header is pure helpers with no Windows or Opus calls: saturating
// 64-bit counter increments, a snapshot of the eleven Opus counters, a
// saturating running total, and the total of the eight refusal fields.
// Every case below is pure arithmetic over those helpers (plus
// std::thread for the saturation cases), so it compiles and runs with
// any C++17 compiler.
//
// Usage: audio_telemetry_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero,
// so a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/audio_telemetry.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace {

using namespace x2w_audio;

const std::uint64_t kMax = (std::numeric_limits<std::uint64_t>::max)();

int g_failures = 0;

void expect_u64(const char* name, std::uint64_t got, std::uint64_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s to be %llu, got %llu\n", name, what,
                     static_cast<unsigned long long>(expected),
                     static_cast<unsigned long long>(got));
        ++g_failures;
    }
}

void expect_snapshot_field(const char* name, std::uint64_t got, std::uint64_t expected, const char* field)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected snapshot.%s to be %llu, got %llu\n", name, field,
                     static_cast<unsigned long long>(expected),
                     static_cast<unsigned long long>(got));
        ++g_failures;
    }
}

// ---------------------------------------------------------- saturating_add()

bool saturating_add_zero_amount_zero()
{
    const char* name = "saturating_add_zero_amount_zero";
    std::atomic<std::uint64_t> counter{0};
    saturating_add(counter, 0);
    expect_u64(name, counter.load(), 0, "adding 0 to 0 to stay 0");
    return true;
}

bool saturating_add_zero_amount_max()
{
    const char* name = "saturating_add_zero_amount_max";
    std::atomic<std::uint64_t> counter{kMax};
    saturating_add(counter, 0);
    expect_u64(name, counter.load(), kMax, "adding 0 to UINT64_MAX to stay UINT64_MAX");
    return true;
}

bool saturating_add_default_one()
{
    const char* name = "saturating_add_default_one";
    std::atomic<std::uint64_t> counter{0};
    saturating_add(counter);
    expect_u64(name, counter.load(), 1, "the default amount to add 1 to 0");
    saturating_add(counter);
    expect_u64(name, counter.load(), 2, "the default amount to add 1 again");
    std::atomic<std::uint64_t> full{kMax};
    saturating_add(full);
    expect_u64(name, full.load(), kMax, "the default amount at UINT64_MAX to stay UINT64_MAX");
    return true;
}

bool saturating_add_exact_fit()
{
    const char* name = "saturating_add_exact_fit";
    std::atomic<std::uint64_t> counter{kMax - 10};
    saturating_add(counter, 10);
    expect_u64(name, counter.load(), kMax, "(UINT64_MAX - 10) + 10 to be UINT64_MAX");
    return true;
}

bool saturating_add_overflow_by_one()
{
    const char* name = "saturating_add_overflow_by_one";
    std::atomic<std::uint64_t> counter{kMax - 10};
    saturating_add(counter, 11);
    expect_u64(name, counter.load(), kMax, "(UINT64_MAX - 10) + 11 to clamp to UINT64_MAX, not wrap");
    return true;
}

bool saturating_add_max_to_nonzero()
{
    const char* name = "saturating_add_max_to_nonzero";
    std::atomic<std::uint64_t> counter{5};
    saturating_add(counter, kMax);
    expect_u64(name, counter.load(), kMax, "adding UINT64_MAX to 5 to clamp to UINT64_MAX, not wrap");
    std::atomic<std::uint64_t> one{1};
    saturating_add(one, kMax);
    expect_u64(name, one.load(), kMax, "adding UINT64_MAX to 1 to clamp to UINT64_MAX, not wrap");
    return true;
}

bool saturating_add_concurrent_exact()
{
    const char* name = "saturating_add_concurrent_exact";
    std::atomic<std::uint64_t> counter{0};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&] {
            for (int j = 0; j < 1000; ++j) saturating_add(counter);
        });
    }
    for (auto& thread : threads) thread.join();
    expect_u64(name, counter.load(), 8000, "8 threads x 1000 default increments to sum to exactly 8000");
    return true;
}

bool saturating_add_concurrent_saturation()
{
    const char* name = "saturating_add_concurrent_saturation";
    std::atomic<std::uint64_t> counter{kMax - 100};
    std::vector<std::thread> threads;
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back([&] {
            for (int j = 0; j < 1000; ++j) saturating_add(counter);
        });
    }
    for (auto& thread : threads) thread.join();
    expect_u64(name, counter.load(), kMax,
               "8 threads x 1000 increments from UINT64_MAX - 100 to saturate at UINT64_MAX, never wrap");
    std::atomic<std::uint64_t> big{kMax - 50};
    std::vector<std::thread> big_threads;
    for (int i = 0; i < 8; ++i) {
        big_threads.emplace_back([&] {
            for (int j = 0; j < 10; ++j) saturating_add(big, 100);
        });
    }
    for (auto& thread : big_threads) thread.join();
    expect_u64(name, big.load(), kMax,
               "8 threads x 10 increments of 100 from UINT64_MAX - 50 to saturate at UINT64_MAX, never wrap");
    return true;
}

// ------------------------------------------------- OpusCounters & snapshot()

bool snapshot_zero_init()
{
    const char* name = "snapshot_zero_init";
    OpusCounters counters;
    const OpusCounterSnapshot s = snapshot(counters);
    expect_snapshot_field(name, s.type3_commands, 0, "type3_commands");
    expect_snapshot_field(name, s.packets_decoded, 0, "packets_decoded");
    expect_snapshot_field(name, s.decoded_completions, 0, "decoded_completions");
    expect_snapshot_field(name, s.refused_header, 0, "refused_header");
    expect_snapshot_field(name, s.refused_short_command, 0, "refused_short_command");
    expect_snapshot_field(name, s.refused_unknown_handle, 0, "refused_unknown_handle");
    expect_snapshot_field(name, s.refused_queue_full, 0, "refused_queue_full");
    expect_snapshot_field(name, s.refused_invalid_argument, 0, "refused_invalid_argument");
    expect_snapshot_field(name, s.refused_opus_error, 0, "refused_opus_error");
    expect_snapshot_field(name, s.refused_capacity, 0, "refused_capacity");
    expect_snapshot_field(name, s.refused_out_of_memory, 0, "refused_out_of_memory");
    const OpusCounterSnapshot empty{};
    expect_snapshot_field(name, empty.type3_commands, 0, "default type3_commands");
    expect_snapshot_field(name, empty.refused_out_of_memory, 0, "default refused_out_of_memory");
    return true;
}

bool snapshot_distinct_primes()
{
    const char* name = "snapshot_distinct_primes";
    OpusCounters counters;
    counters.type3_commands.store(2);
    counters.packets_decoded.store(3);
    counters.decoded_completions.store(5);
    counters.refused_header.store(7);
    counters.refused_short_command.store(11);
    counters.refused_unknown_handle.store(13);
    counters.refused_queue_full.store(17);
    counters.refused_invalid_argument.store(19);
    counters.refused_opus_error.store(23);
    counters.refused_capacity.store(29);
    counters.refused_out_of_memory.store(31);
    const OpusCounterSnapshot s = snapshot(counters);
    expect_snapshot_field(name, s.type3_commands, 2, "type3_commands");
    expect_snapshot_field(name, s.packets_decoded, 3, "packets_decoded");
    expect_snapshot_field(name, s.decoded_completions, 5, "decoded_completions");
    expect_snapshot_field(name, s.refused_header, 7, "refused_header");
    expect_snapshot_field(name, s.refused_short_command, 11, "refused_short_command");
    expect_snapshot_field(name, s.refused_unknown_handle, 13, "refused_unknown_handle");
    expect_snapshot_field(name, s.refused_queue_full, 17, "refused_queue_full");
    expect_snapshot_field(name, s.refused_invalid_argument, 19, "refused_invalid_argument");
    expect_snapshot_field(name, s.refused_opus_error, 23, "refused_opus_error");
    expect_snapshot_field(name, s.refused_capacity, 29, "refused_capacity");
    expect_snapshot_field(name, s.refused_out_of_memory, 31, "refused_out_of_memory");
    return true;
}

// -------------------------------------------------------- saturating_total()

bool saturating_total_basic()
{
    const char* name = "saturating_total_basic";
    std::uint64_t total = 0;
    expect_u64(name, saturating_total(total, 5), 5, "the return value of 0 + 5 to be 5");
    expect_u64(name, total, 5, "the in-place total of 0 + 5 to be 5");
    expect_u64(name, saturating_total(total, 7), 12, "the return value of 5 + 7 to be 12");
    expect_u64(name, total, 12, "the in-place total of 5 + 7 to be 12");
    expect_u64(name, saturating_total(total, 0), 12, "adding 0 to leave the total at 12");
    expect_u64(name, total, 12, "the in-place total after adding 0 to stay 12");
    return true;
}

bool saturating_total_exact_fit()
{
    const char* name = "saturating_total_exact_fit";
    std::uint64_t total = kMax - 10;
    expect_u64(name, saturating_total(total, 10), kMax,
               "the return value of (UINT64_MAX - 10) + 10 to be UINT64_MAX");
    expect_u64(name, total, kMax, "the in-place total of (UINT64_MAX - 10) + 10 to be UINT64_MAX");
    return true;
}

bool saturating_total_overflow_by_one()
{
    const char* name = "saturating_total_overflow_by_one";
    std::uint64_t total = kMax - 10;
    expect_u64(name, saturating_total(total, 11), kMax,
               "the return value of (UINT64_MAX - 10) + 11 to clamp to UINT64_MAX, not wrap");
    expect_u64(name, total, kMax, "the in-place total of (UINT64_MAX - 10) + 11 to clamp to UINT64_MAX");
    return true;
}

// ------------------------------------------------------------ refused_total()

bool refused_total_ignores_non_refused()
{
    const char* name = "refused_total_ignores_non_refused";
    OpusCounterSnapshot s{};
    s.type3_commands = 100;
    s.packets_decoded = 200;
    s.decoded_completions = 300;
    expect_u64(name, refused_total(s), 0, "non-refusal fields alone to total 0");
    s.refused_header = 4;
    expect_u64(name, refused_total(s), 4, "one refusal field to total 4 despite non-zero non-refusal fields");
    return true;
}

bool refused_total_single_header()
{
    const char* name = "refused_total_single_header";
    OpusCounterSnapshot s{};
    s.refused_header = 7;
    expect_u64(name, refused_total(s), 7, "only refused_header set to total 7");
    return true;
}

bool refused_total_single_short_command()
{
    const char* name = "refused_total_single_short_command";
    OpusCounterSnapshot s{};
    s.refused_short_command = 11;
    expect_u64(name, refused_total(s), 11, "only refused_short_command set to total 11");
    return true;
}

bool refused_total_single_unknown_handle()
{
    const char* name = "refused_total_single_unknown_handle";
    OpusCounterSnapshot s{};
    s.refused_unknown_handle = 13;
    expect_u64(name, refused_total(s), 13, "only refused_unknown_handle set to total 13");
    return true;
}

bool refused_total_single_queue_full()
{
    const char* name = "refused_total_single_queue_full";
    OpusCounterSnapshot s{};
    s.refused_queue_full = 17;
    expect_u64(name, refused_total(s), 17, "only refused_queue_full set to total 17");
    return true;
}

bool refused_total_single_invalid_argument()
{
    const char* name = "refused_total_single_invalid_argument";
    OpusCounterSnapshot s{};
    s.refused_invalid_argument = 19;
    expect_u64(name, refused_total(s), 19, "only refused_invalid_argument set to total 19");
    return true;
}

bool refused_total_single_opus_error()
{
    const char* name = "refused_total_single_opus_error";
    OpusCounterSnapshot s{};
    s.refused_opus_error = 23;
    expect_u64(name, refused_total(s), 23, "only refused_opus_error set to total 23");
    return true;
}

bool refused_total_single_capacity()
{
    const char* name = "refused_total_single_capacity";
    OpusCounterSnapshot s{};
    s.refused_capacity = 29;
    expect_u64(name, refused_total(s), 29, "only refused_capacity set to total 29");
    return true;
}

bool refused_total_single_out_of_memory()
{
    const char* name = "refused_total_single_out_of_memory";
    OpusCounterSnapshot s{};
    s.refused_out_of_memory = 31;
    expect_u64(name, refused_total(s), 31, "only refused_out_of_memory set to total 31");
    return true;
}

bool refused_total_sum_all_refused()
{
    const char* name = "refused_total_sum_all_refused";
    OpusCounterSnapshot s{};
    s.refused_header = 7;
    s.refused_short_command = 11;
    s.refused_unknown_handle = 13;
    s.refused_queue_full = 17;
    s.refused_invalid_argument = 19;
    s.refused_opus_error = 23;
    s.refused_capacity = 29;
    s.refused_out_of_memory = 31;
    expect_u64(name, refused_total(s), 150, "all eight refusal fields to sum to 150");
    return true;
}

bool refused_total_cross_field_overflow()
{
    const char* name = "refused_total_cross_field_overflow";
    OpusCounterSnapshot s{};
    s.refused_header = kMax - 10;
    s.refused_short_command = 11;
    expect_u64(name, refused_total(s), kMax,
               "(UINT64_MAX - 10) + 11 across two refusal fields to clamp to UINT64_MAX, not wrap");
    OpusCounterSnapshot full{};
    full.refused_header = kMax;
    full.refused_out_of_memory = 1;
    expect_u64(name, refused_total(full), kMax,
               "UINT64_MAX + 1 across two refusal fields to stay UINT64_MAX");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"saturating_add_zero_amount_zero", saturating_add_zero_amount_zero},
    {"saturating_add_zero_amount_max", saturating_add_zero_amount_max},
    {"saturating_add_default_one", saturating_add_default_one},
    {"saturating_add_exact_fit", saturating_add_exact_fit},
    {"saturating_add_overflow_by_one", saturating_add_overflow_by_one},
    {"saturating_add_max_to_nonzero", saturating_add_max_to_nonzero},
    {"saturating_add_concurrent_exact", saturating_add_concurrent_exact},
    {"saturating_add_concurrent_saturation", saturating_add_concurrent_saturation},
    {"snapshot_zero_init", snapshot_zero_init},
    {"snapshot_distinct_primes", snapshot_distinct_primes},
    {"saturating_total_basic", saturating_total_basic},
    {"saturating_total_exact_fit", saturating_total_exact_fit},
    {"saturating_total_overflow_by_one", saturating_total_overflow_by_one},
    {"refused_total_ignores_non_refused", refused_total_ignores_non_refused},
    {"refused_total_single_header", refused_total_single_header},
    {"refused_total_single_short_command", refused_total_single_short_command},
    {"refused_total_single_unknown_handle", refused_total_single_unknown_handle},
    {"refused_total_single_queue_full", refused_total_single_queue_full},
    {"refused_total_single_invalid_argument", refused_total_single_invalid_argument},
    {"refused_total_single_opus_error", refused_total_single_opus_error},
    {"refused_total_single_capacity", refused_total_single_capacity},
    {"refused_total_single_out_of_memory", refused_total_single_out_of_memory},
    {"refused_total_sum_all_refused", refused_total_sum_all_refused},
    {"refused_total_cross_field_overflow", refused_total_cross_field_overflow},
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
        std::fprintf(stderr, "FAIL: usage: audio_telemetry_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: audio_telemetry %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: audio_telemetry: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: audio_telemetry: %d/%d cases passed\n", ran, ran);
    return 0;
}
