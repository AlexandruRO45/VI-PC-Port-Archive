// Portable C++17 unit, boundary, concurrency, and mutation tests for
// x2w::FrozenComputeRequests (src/frozen_compute_requests.h, Refs #1149).
//
// The pool is the slot-67 pre-dispatch cache: put() stores a copy of a
// ComputeRequest until take() hands it to dispatch, evicting oldest
// first when the entry count or the byte budget runs out. No device, no
// graphics API and no title data is needed: every case is pure pool
// arithmetic on synthetic requests, so it compiles and runs with any
// C++17 compiler.
//
// Usage: frozen_compute_requests_check [--case] <case>
//   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently. A case that throws unexpectedly is reported as a
// failure of that case instead of aborting the run.
//
// Capacity, not size, is the budget. FrozenComputeRequests::size()
// sums the six std::string capacities of a request, and the charged
// bytes are measured, never assumed: charged() puts one request into
// a fresh oversized pool and reads stats().bytes. That keeps the
// exact-fit and over-by-one cases true on any standard library,
// where a short string still reserves its small-string capacity and
// a heap string reserves its length. The multi-eviction case never
// searches for an exact charge: MSVC STL grows capacity in 16-byte
// quanta, so some exact targets are unreachable, and it instead
// measures a large request whose charge exceeds twice the small
// charge, which holds on any standard library.
#include "frozen_compute_requests.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
std::string g_case;

void fail(const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", g_case.c_str(), message.c_str());
    ++g_failures;
}

void check(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

void expect_u64(std::uint64_t got, std::uint64_t want, const std::string& label) {
    if (got != want) {
        char text[192];
        std::snprintf(text, sizeof(text), "%s is %llu, expected %llu", label.c_str(),
                      static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        fail(text);
    }
}

void expect_size(std::size_t got, std::size_t want, const std::string& label) {
    if (got != want) {
        char text[192];
        std::snprintf(text, sizeof(text), "%s is %zu, expected %zu", label.c_str(), got, want);
        fail(text);
    }
}

// State block A: 28 bytes. Byte 18 is the low byte of dword 4, whose
// bit 4 (0x10) marks wave32 (see compute_request_wave32 in
// src/shader_compute_request.cpp).
std::string make_sa(unsigned char byte18, unsigned char byte17 = 0) {
    std::string sa(28, 0);
    sa[17] = static_cast<char>(byte17);
    sa[18] = static_cast<char>(byte18);
    return sa;
}

x2w::ComputeRequest fixture(std::uint64_t key, std::size_t code_len = 4, char fill = 'x',
                            std::string sa = make_sa(0x10), bool wave32 = true) {
    x2w::ComputeRequest request{std::string(code_len, fill), "data", "root", std::string(96, 0),
                                std::move(sa), {}, key, wave32};
    return request;
}

// Bytes put() charges for a request of this shape: one put into a
// fresh oversized pool, read back from stats().bytes.
std::size_t charged(const x2w::ComputeRequest& request) {
    x2w::FrozenComputeRequests pool(1u << 30, 4096);
    pool.put(request);
    const auto stats = pool.stats();
    if (stats.entries != 1) throw std::runtime_error("charged: probe request was not stored");
    return stats.bytes;
}

void expect_stats(x2w::FrozenComputeRequests& pool, std::uint64_t hits, std::uint64_t misses,
                  std::uint64_t evicted, std::size_t bytes, std::size_t entries,
                  const std::string& label) {
    const auto stats = pool.stats();
    expect_u64(stats.hits, hits, label + " hits");
    expect_u64(stats.misses, misses, label + " misses");
    expect_u64(stats.evicted, evicted, label + " evicted");
    expect_size(stats.bytes, bytes, label + " bytes");
    expect_size(stats.entries, entries, label + " entries");
}

void expect_take(x2w::FrozenComputeRequests& pool, std::uint64_t key, bool present,
                 const std::string& label) {
    const auto taken = pool.take(key);
    check(static_cast<bool>(taken) == present,
          label + (present ? ": take missed a stored key" : ": take hit an absent key"));
}

void case_enabled_defaults() {
    check(x2w::FrozenComputeRequests().enabled(), "default pool is disabled");
    check(!x2w::FrozenComputeRequests(0, 4096).enabled(), "zero byte budget is enabled");
    check(!x2w::FrozenComputeRequests(32u << 20, 0).enabled(), "zero entry budget is enabled");
    check(!x2w::FrozenComputeRequests(0, 0).enabled(), "zero budgets are enabled");
    check(x2w::FrozenComputeRequests(1, 1).enabled(), "minimal budgets are disabled");
    x2w::FrozenComputeRequests fresh;
    expect_stats(fresh, 0, 0, 0, 0, 0, "fresh pool");
    const auto defaults = x2w::FrozenComputeRequests().stats();
    check(defaults.bytes == 0 && defaults.entries == 0, "default pool starts non-empty");
}

void case_exact_byte_fit() {
    const std::size_t charge = charged(fixture(1));
    x2w::FrozenComputeRequests pool(charge, 4096);
    pool.put(fixture(1));
    expect_stats(pool, 0, 0, 0, charge, 1, "exact fit");
    expect_take(pool, 1, true, "exact fit");
    expect_stats(pool, 1, 0, 0, 0, 0, "exact fit after take");
}

void case_byte_over_by_one_refused() {
    const std::size_t charge = charged(fixture(1));
    check(charge > 1, "probe charge leaves no over-by-one room");
    x2w::FrozenComputeRequests pool(charge - 1, 4096);
    pool.put(fixture(1));
    expect_stats(pool, 0, 0, 0, 0, 0, "over-by-one put");
    expect_take(pool, 1, false, "over-by-one put");
    expect_stats(pool, 0, 1, 0, 0, 0, "over-by-one put after take");
}

void case_oversized_no_evict() {
    const std::size_t charge = charged(fixture(1));
    x2w::FrozenComputeRequests pool(charge, 4096);
    pool.put(fixture(1));
    pool.put(fixture(2, 1000));
    expect_stats(pool, 0, 0, 0, charge, 1, "oversized put");
    expect_take(pool, 1, true, "oversized put kept the stored request");
    expect_take(pool, 2, false, "oversized put stored the oversized request");
}

void case_fifo_entry_eviction() {
    x2w::FrozenComputeRequests pool(1u << 20, 2);
    pool.put(fixture(1));
    pool.put(fixture(2));
    pool.put(fixture(3));
    pool.put(fixture(4));
    expect_stats(pool, 0, 0, 2, 2 * charged(fixture(1)), 2, "entry eviction");
    expect_take(pool, 1, false, "entry eviction kept the oldest request");
    expect_take(pool, 2, false, "entry eviction kept the second request");
    expect_take(pool, 3, true, "entry eviction dropped the third request");
    expect_take(pool, 4, true, "entry eviction dropped the fourth request");
}

void case_byte_eviction_single() {
    const std::size_t charge = charged(fixture(1));
    x2w::FrozenComputeRequests pool(2 * charge, 4096);
    pool.put(fixture(1));
    pool.put(fixture(2));
    pool.put(fixture(3));
    expect_stats(pool, 0, 0, 1, 2 * charge, 2, "single byte eviction");
    expect_take(pool, 1, false, "single byte eviction kept the oldest request");
    expect_take(pool, 2, true, "single byte eviction dropped the second request");
    expect_take(pool, 3, true, "single byte eviction dropped the third request");
}

void case_byte_eviction_multi() {
    const std::size_t small = charged(fixture(1));
    auto large = fixture(99, 2 * small + 64);
    const std::size_t large_charge = charged(large);
    check(large_charge > 2 * small,
          "multi byte eviction large charge is not over twice the small charge");
    x2w::FrozenComputeRequests pool(large_charge + small, 4096);
    pool.put(fixture(1));
    pool.put(fixture(2));
    pool.put(fixture(3));
    pool.put(large);
    expect_stats(pool, 0, 0, 2, small + large_charge, 2, "multi byte eviction");
    expect_take(pool, 1, false, "multi byte eviction kept the first request");
    expect_take(pool, 2, false, "multi byte eviction kept the second request");
    expect_take(pool, 3, true, "multi byte eviction dropped the third request");
    expect_take(pool, 99, true, "multi byte eviction dropped the large request");
}

void case_duplicate_before_eviction_entries() {
    x2w::FrozenComputeRequests pool(1u << 20, 2);
    pool.put(fixture(1, 4, 'x'));
    pool.put(fixture(2));
    pool.put(fixture(1, 4, 'y'));
    expect_stats(pool, 0, 0, 0, 2 * charged(fixture(1)), 2, "duplicate under entry pressure");
    const auto taken = pool.take(1);
    check(taken && taken->code == std::string(4, 'x'), "duplicate replaced the stored request");
    expect_take(pool, 2, true, "duplicate evicted the second request");
}

void case_duplicate_before_eviction_bytes() {
    const std::size_t charge = charged(fixture(1));
    x2w::FrozenComputeRequests pool(2 * charge, 4096);
    pool.put(fixture(1, 4, 'x'));
    pool.put(fixture(2));
    pool.put(fixture(1, 4, 'y'));
    expect_stats(pool, 0, 0, 0, 2 * charge, 2, "duplicate under byte pressure");
    const auto taken = pool.take(1);
    check(taken && taken->code == std::string(4, 'x'), "duplicate replaced the stored request");
    expect_take(pool, 2, true, "duplicate evicted the second request");
}

void case_duplicate_after_take_reinsert() {
    x2w::FrozenComputeRequests pool(1u << 20, 4096);
    pool.put(fixture(1, 4, 'x'));
    const auto first = pool.take(1);
    check(first && first->code == std::string(4, 'x'), "first take returned the wrong request");
    pool.put(fixture(1, 4, 'y'));
    expect_stats(pool, 1, 0, 0, charged(fixture(1)), 1, "re-insert after take");
    const auto second = pool.take(1);
    check(second && second->code == std::string(4, 'y'), "re-insert did not store the new request");
    expect_stats(pool, 2, 0, 0, 0, 0, "re-insert after take");
}

void case_caller_mutation_isolation() {
    x2w::FrozenComputeRequests pool(1u << 20, 4096);
    auto original = fixture(1);
    const std::string expected_code = original.code;
    const std::string expected_sa = original.sa;
    pool.put(original);
    original.code[0] = 'z';
    original.sa[18] = static_cast<char>(0x00);
    original.data = "mutated";
    const auto saved = pool.take(1);
    check(saved && saved->code == expected_code, "caller mutation changed the stored code");
    check(saved && saved->sa == expected_sa, "caller mutation changed the stored state block");
    check(saved && saved->data == "data", "caller mutation changed the stored data");
    expect_stats(pool, 1, 0, 0, 0, 0, "caller mutation isolation");
}

void case_stats_accounting() {
    const std::size_t charge = charged(fixture(1));
    x2w::FrozenComputeRequests pool(2 * charge, 2);
    pool.put(fixture(1));
    pool.put(fixture(2));
    pool.put(fixture(1));
    expect_stats(pool, 0, 0, 0, 2 * charge, 2, "stats after duplicate");
    expect_take(pool, 99, false, "stats accounting");
    expect_take(pool, 1, true, "stats accounting");
    expect_stats(pool, 1, 1, 0, charge, 1, "stats after first take");
    pool.put(fixture(3));
    pool.put(fixture(4));
    expect_stats(pool, 1, 1, 1, 2 * charge, 2, "stats after eviction");
    expect_take(pool, 2, false, "stats accounting");
    expect_take(pool, 3, true, "stats accounting");
    expect_take(pool, 4, true, "stats accounting");
    expect_stats(pool, 3, 2, 1, 0, 0, "stats final");
}

void case_take_restores_headroom() {
    const std::size_t charge = charged(fixture(1));
    x2w::FrozenComputeRequests pool(2 * charge, 4096);
    pool.put(fixture(1));
    pool.put(fixture(2));
    expect_take(pool, 1, true, "take restores headroom");
    pool.put(fixture(3));
    expect_stats(pool, 1, 0, 0, 2 * charge, 2, "take restores headroom");
    expect_take(pool, 2, true, "take restores headroom evicted the second request");
    expect_take(pool, 3, true, "take restores headroom dropped the third request");
}

void case_wave32_set() {
    x2w::FrozenComputeRequests pool(1u << 20, 4096);
    pool.put(fixture(1, 4, 'x', make_sa(0x10), false));
    const auto taken = pool.take(1);
    check(taken && taken->wave32, "wave32 state was not set from state block A");
}

void case_wave32_clear() {
    x2w::FrozenComputeRequests pool(1u << 20, 4096);
    pool.put(fixture(1, 4, 'x', make_sa(0x00), true));
    const auto taken = pool.take(1);
    check(taken && !taken->wave32, "wave64 state was not set from state block A");
}

void case_wave32_bit_variants() {
    struct Variant { unsigned char byte18, byte17; bool wave32; };
    const Variant variants[] = {{0x30, 0x00, true}, {0x20, 0x00, false}, {0x1f, 0x00, true},
                                {0x0f, 0x00, false}, {0x00, 0x10, false}, {0x10, 0xff, true}};
    for (const auto& variant : variants) {
        x2w::FrozenComputeRequests pool(1u << 20, 4096);
        pool.put(fixture(1, 4, 'x', make_sa(variant.byte18, variant.byte17), !variant.wave32));
        const auto taken = pool.take(1);
        char label[96];
        std::snprintf(label, sizeof(label), "byte18 0x%02x byte17 0x%02x", variant.byte18,
                      variant.byte17);
        check(taken && taken->wave32 == variant.wave32, label);
    }
}

void case_wave32_short_sa() {
    for (const std::size_t size : {0u, 1u, 19u, 27u, 29u}) {
        x2w::FrozenComputeRequests pool(1u << 20, 4096);
        pool.put(fixture(1, 4, 'x', std::string(size, 0), false));
        const auto taken = pool.take(1);
        char label[64];
        std::snprintf(label, sizeof(label), "short state block A of %zu bytes", size);
        check(taken && taken->wave32, label);
    }
}

void case_concurrency_distinct() {
    const std::size_t charge = charged(fixture(1));
    static constexpr int threads = 8, per_thread = 64;
    x2w::FrozenComputeRequests pool(1u << 20, 4096);
    {
        std::vector<std::thread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&pool, t] {
                for (int i = 0; i < per_thread; ++i)
                    pool.put(fixture(1000 + t * per_thread + i));
            });
        }
        for (auto& worker : workers) worker.join();
    }
    expect_stats(pool, 0, 0, 0, threads * per_thread * charge, threads * per_thread,
                 "concurrent distinct puts");
    std::atomic<int> taken_ok{0};
    {
        std::vector<std::thread> workers;
        for (int t = 0; t < threads; ++t) {
            workers.emplace_back([&pool, t, &taken_ok] {
                for (int i = 0; i < per_thread; ++i) {
                    const auto key = 1000 + t * per_thread + i;
                    const auto taken = pool.take(key);
                    if (taken && taken->key == static_cast<std::uint64_t>(key)) ++taken_ok;
                }
            });
        }
        for (auto& worker : workers) worker.join();
    }
    check(taken_ok == threads * per_thread, "concurrent distinct takes lost or duplicated a request");
    expect_stats(pool, threads * per_thread, 0, 0, 0, 0, "concurrent distinct takes");
}

void case_concurrency_same_key_put() {
    const std::size_t charge = charged(fixture(42));
    x2w::FrozenComputeRequests pool(1u << 20, 4096);
    {
        std::vector<std::thread> workers;
        for (int t = 0; t < 8; ++t)
            workers.emplace_back([&pool] { pool.put(fixture(42)); });
        for (auto& worker : workers) worker.join();
    }
    expect_stats(pool, 0, 0, 0, charge, 1, "concurrent same-key puts");
    expect_take(pool, 42, true, "concurrent same-key puts");
}

void case_concurrency_same_key_take() {
    x2w::FrozenComputeRequests pool(1u << 20, 4096);
    pool.put(fixture(43));
    std::atomic<int> hits{0};
    {
        std::vector<std::thread> workers;
        for (int t = 0; t < 8; ++t)
            workers.emplace_back([&pool, &hits] {
                if (pool.take(43)) ++hits;
            });
        for (auto& worker : workers) worker.join();
    }
    check(hits == 1, "concurrent same-key takes handed the request to more than one caller");
    expect_stats(pool, 1, 7, 0, 0, 0, "concurrent same-key takes");
}

struct Case {
    const char* name;
    void (*run)();
};

const Case kCases[] = {
    {"enabled_defaults", case_enabled_defaults},
    {"exact_byte_fit", case_exact_byte_fit},
    {"byte_over_by_one_refused", case_byte_over_by_one_refused},
    {"oversized_no_evict", case_oversized_no_evict},
    {"fifo_entry_eviction", case_fifo_entry_eviction},
    {"byte_eviction_single", case_byte_eviction_single},
    {"byte_eviction_multi", case_byte_eviction_multi},
    {"duplicate_before_eviction_entries", case_duplicate_before_eviction_entries},
    {"duplicate_before_eviction_bytes", case_duplicate_before_eviction_bytes},
    {"duplicate_after_take_reinsert", case_duplicate_after_take_reinsert},
    {"caller_mutation_isolation", case_caller_mutation_isolation},
    {"stats_accounting", case_stats_accounting},
    {"take_restores_headroom", case_take_restores_headroom},
    {"wave32_set", case_wave32_set},
    {"wave32_clear", case_wave32_clear},
    {"wave32_bit_variants", case_wave32_bit_variants},
    {"wave32_short_sa", case_wave32_short_sa},
    {"concurrency_distinct", case_concurrency_distinct},
    {"concurrency_same_key_put", case_concurrency_same_key_put},
    {"concurrency_same_key_take", case_concurrency_same_key_take},
};

} // namespace

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: frozen_compute_requests_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        g_case = c.name;
        const int before = g_failures;
        // A case that throws unexpectedly (for example a mutation that
        // breaks a valid path) is a failure of that case, not an abort
        // of the whole run: report it and move on.
        try {
            c.run();
        } catch (const std::exception& error) {
            fail(std::string("threw unexpectedly: ") + error.what());
        } catch (...) {
            fail("threw a non-standard exception");
        }
        ++ran;
        if (g_failures == before) std::printf("PASS: frozen_compute_requests %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: frozen_compute_requests: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: frozen_compute_requests: %d/%d cases passed\n", ran, ran);
    return 0;
}
