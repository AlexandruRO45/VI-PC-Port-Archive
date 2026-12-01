// Portable C++17 unit, boundary, concurrency, and mutation tests for
// x2w_startup::IndirectCrossListCopy
// (src/startup_stubs/indirect_cross_list_copy.h, Refs #1149).
//
// A recording is published only after its command list is submitted:
// record() files byte ranges per (list, resource), insert() coalesces
// overlapping and adjacent intervals, reset() drops one list's pending
// ranges, submit() merges a list's pending ranges into the committed
// set, recording_covers() sweeps the pending and committed ranges
// together, covers() reads only the committed set, and
// forget_resource() erases one resource from both stores. No device,
// no graphics API and no title data is needed: every case is pure
// interval arithmetic over synthetic lists and resources, so it
// compiles and runs with any C++17 compiler.
//
// Usage: indirect_cross_list_unit_check [--case] <case>
//   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently. A case that throws unexpectedly is reported as a
// failure of that case instead of aborting the run.
#include "startup_stubs/indirect_cross_list_copy.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

using Tracker = x2w_startup::IndirectCrossListCopy<int, int>;
constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();

int g_failures = 0;
std::string g_case;

void fail(const std::string& message)
{
    std::fprintf(stderr, "FAIL: %s: %s\n", g_case.c_str(), message.c_str());
    ++g_failures;
}

void check(bool condition, const std::string& message)
{
    if (!condition) fail(message);
}

// ------------------------------------------------------------------ record

void case_record_ignored_zero_resource()
{
    Tracker tracker;
    tracker.record(1, 0, 0, 8);
    tracker.record(1, 1, 0, 8);
    tracker.submit(1);
    check(!tracker.recording_covers(1, 0, 0, 8), "a record for resource 0 was kept in pending");
    check(!tracker.covers(0, 0, 8), "a record for resource 0 was committed");
    check(tracker.covers(1, 0, 8), "a record for resource 1 was lost");
}

void case_record_ignored_zero_bytes()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 0);
    tracker.record(1, 1, 4, 4);
    check(!tracker.recording_covers(1, 1, 0, 8), "a zero-byte record covered bytes");
    check(tracker.recording_covers(1, 1, 4, 4), "a valid record after a zero-byte record was lost");
    tracker.record(1, 1, 0, 4);
    tracker.record(1, 1, 0, 0);
    check(tracker.recording_covers(1, 1, 0, 4), "a zero-byte record disturbed a valid record");
}

void case_record_overflow_refused()
{
    Tracker tracker;
    tracker.record(1, 1, kMax, 2);
    tracker.record(1, 1, kMax - 7, 8);
    tracker.record(1, 1, 1, kMax);
    check(!tracker.recording_covers(1, 1, kMax, 2), "an overflowing record was kept in pending");
    check(!tracker.recording_covers(1, 1, kMax - 7, 8), "an overflowing record was kept in pending");
    check(!tracker.recording_covers(1, 1, 1, kMax), "an overflowing record was kept in pending");
    tracker.submit(1);
    check(!tracker.covers(1, kMax, 2), "an overflowing record was committed");
    tracker.record(1, 1, 0, 4);
    check(tracker.recording_covers(1, 1, 0, 4), "refused records disturbed later valid records");
}

void case_record_exact_fit_max()
{
    Tracker tracker;
    tracker.record(1, 1, kMax - 8, 8);
    check(tracker.recording_covers(1, 1, kMax - 8, 8), "an exact-fit record at the top was refused");
    tracker.submit(1);
    check(tracker.covers(1, kMax - 8, 8), "an exact-fit record at the top was not committed");
    check(tracker.covers(1, kMax - 7, 7), "the tail of an exact-fit record was not covered");
    check(!tracker.covers(1, kMax, 1), "a query at the top with no headroom was accepted");
    check(!tracker.covers(1, kMax - 8, 9), "a query one byte past the top was accepted");
    check(!tracker.recording_covers(1, 1, kMax - 8, 9), "a query one byte past the top was accepted");
}

void case_record_adjacent_coalesce()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 4);
    tracker.record(1, 1, 4, 4);
    check(tracker.recording_covers(1, 1, 0, 8), "touching intervals [0,4) + [4,8) did not coalesce");
    tracker.submit(1);
    check(tracker.covers(1, 0, 8), "touching intervals [0,4) + [4,8) did not coalesce");
    check(!tracker.covers(1, 0, 9), "coalesced intervals covered a byte past the end");
}

void case_record_overlap_coalesce()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.record(1, 1, 4, 8);
    check(tracker.recording_covers(1, 1, 0, 12), "overlapping intervals [0,8) + [4,12) did not coalesce");
    tracker.submit(1);
    check(tracker.covers(1, 0, 12), "overlapping intervals [0,8) + [4,12) did not coalesce");
    check(!tracker.covers(1, 0, 13), "coalesced intervals covered a byte past the end");
}

void case_record_contained_coalesce()
{
    Tracker tracker;
    tracker.record(1, 1, 4, 4);
    tracker.record(1, 1, 0, 16);
    check(tracker.recording_covers(1, 1, 0, 16), "an inner interval recorded first did not coalesce");
    tracker.submit(1);
    check(tracker.covers(1, 0, 16), "an inner interval recorded first did not coalesce");
    Tracker other;
    other.record(1, 2, 0, 16);
    other.record(1, 2, 4, 4);
    other.submit(1);
    check(other.covers(2, 0, 16), "an inner interval recorded second did not coalesce");
    check(!other.covers(2, 0, 17), "coalesced intervals covered a byte past the end");
}

void case_record_reverse_order_coalesce()
{
    Tracker tracker;
    tracker.record(1, 1, 8, 4);
    tracker.record(1, 1, 0, 8);
    tracker.record(1, 1, 4, 2);
    check(tracker.recording_covers(1, 1, 0, 12), "reverse-order intervals did not coalesce");
    tracker.submit(1);
    check(tracker.covers(1, 0, 12), "reverse-order intervals did not coalesce");
    Tracker other;
    other.record(1, 2, 8, 4);
    other.record(1, 2, 0, 4);
    check(!other.recording_covers(1, 2, 0, 12), "disjoint reverse-order intervals spanned the gap");
    check(other.recording_covers(1, 2, 0, 4), "a disjoint reverse-order interval was lost");
    check(other.recording_covers(1, 2, 8, 4), "a disjoint reverse-order interval was lost");
}

void case_record_separated_gap()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 4);
    tracker.record(1, 1, 5, 3);
    check(!tracker.recording_covers(1, 1, 0, 8), "separated intervals [0,4) + [5,8) spanned gap byte 4");
    check(!tracker.recording_covers(1, 1, 4, 1), "gap byte 4 was covered");
    check(tracker.recording_covers(1, 1, 0, 4), "the first separated interval was lost");
    check(tracker.recording_covers(1, 1, 5, 3), "the second separated interval was lost");
    tracker.submit(1);
    check(!tracker.covers(1, 0, 8), "separated intervals [0,4) + [5,8) spanned gap byte 4");
    check(tracker.covers(1, 0, 4), "the first separated interval was not committed");
    check(tracker.covers(1, 5, 3), "the second separated interval was not committed");
    check(!tracker.covers(1, 4, 1), "gap byte 4 was committed");
}

void case_record_bridging_coalesce()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 4);
    tracker.record(1, 1, 8, 4);
    check(!tracker.recording_covers(1, 1, 0, 12), "intervals with a gap coalesced early");
    tracker.record(1, 1, 4, 4);
    check(tracker.recording_covers(1, 1, 0, 12), "a bridging interval did not join [0,4) and [8,12)");
    tracker.submit(1);
    check(tracker.covers(1, 0, 12), "a bridging interval did not join [0,4) and [8,12)");
}

void case_record_duplicate()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.record(1, 1, 0, 8);
    check(tracker.recording_covers(1, 1, 0, 8), "a duplicated record was lost");
    tracker.submit(1);
    check(tracker.covers(1, 0, 8), "a duplicated record was not committed");
    check(!tracker.covers(1, 0, 9), "a duplicated record covered a byte past the end");
}

// ------------------------------------------------------------------- reset

void case_reset_drops_only_list()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.submit(1);
    tracker.record(1, 1, 16, 8);
    tracker.record(2, 1, 32, 8);
    tracker.record(2, 2, 0, 4);
    tracker.reset(2);
    check(!tracker.recording_covers(2, 1, 32, 8), "reset did not drop the list's pending intervals");
    check(!tracker.recording_covers(2, 2, 0, 4), "reset did not drop the list's pending intervals");
    check(tracker.recording_covers(1, 1, 16, 8), "reset dropped another list's pending intervals");
    check(tracker.covers(1, 0, 8), "reset dropped committed intervals");
    check(tracker.recording_covers(1, 1, 0, 8), "reset dropped a pending interval that was also committed");
    tracker.reset(99);
    check(tracker.recording_covers(1, 1, 16, 8), "resetting an unknown list disturbed pending intervals");
}

// ------------------------------------------------------------------ submit

void case_submit_merges_pending()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 4);
    tracker.record(1, 2, 0, 8);
    tracker.record(1, 1, 4, 4);
    tracker.submit(1);
    check(tracker.covers(1, 0, 8), "submit did not merge the first resource's ranges");
    check(tracker.covers(2, 0, 8), "submit did not merge the second resource's ranges");
    check(tracker.recording_covers(1, 1, 0, 8), "submit cleared the pending ranges it merged");
}

void case_submit_leaves_other_pending()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.record(2, 1, 16, 8);
    tracker.record(2, 2, 0, 4);
    tracker.submit(1);
    check(tracker.covers(1, 0, 8), "submit did not commit the submitted list's ranges");
    check(!tracker.covers(1, 16, 8), "submit committed another list's pending ranges");
    check(!tracker.covers(2, 0, 4), "submit committed another list's pending ranges");
    check(tracker.recording_covers(2, 1, 16, 8), "submit cleared another list's pending ranges");
    check(tracker.recording_covers(2, 2, 0, 4), "submit cleared another list's pending ranges");
}

void case_submit_unknown_list_noop()
{
    Tracker tracker;
    tracker.submit(99);
    check(!tracker.covers(1, 0, 8), "submitting an unknown list committed a range");
    tracker.record(1, 1, 0, 8);
    tracker.submit(1);
    tracker.submit(1);
    check(tracker.covers(1, 0, 8), "submitting the same list twice lost its ranges");
}

void case_submit_after_reset_noop()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.reset(1);
    tracker.submit(1);
    check(!tracker.covers(1, 0, 8), "a reset list repopulated the committed set on submit");
    check(!tracker.recording_covers(1, 1, 0, 8), "a reset list kept pending ranges");
}

// --------------------------------------------------------- recording_covers

void case_recording_covers_pending_committed_sweep()
{
    Tracker tracker;
    tracker.record(1, 1, 4, 4);
    tracker.submit(1);
    tracker.record(2, 1, 0, 4);
    tracker.record(2, 1, 8, 4);
    check(tracker.recording_covers(2, 1, 0, 12),
          "pending [0,4) + committed [4,8) + pending [8,12) did not cover [0,12)");
    check(!tracker.recording_covers(2, 1, 0, 13),
          "pending [0,4) + committed [4,8) + pending [8,12) covered [0,13)");
    check(tracker.recording_covers(2, 1, 4, 4), "the committed slice alone was not covered");
    check(tracker.recording_covers(2, 1, 8, 4), "the trailing pending slice alone was not covered");
    check(tracker.recording_covers(2, 1, 2, 10), "a mid-range query over the sweep was not covered");
}

void case_recording_covers_gap_and_short_end()
{
    Tracker tracker;
    tracker.record(1, 1, 6, 2);
    tracker.submit(1);
    tracker.record(2, 1, 0, 4);
    check(!tracker.recording_covers(2, 1, 0, 8), "a gap between pending and committed was covered");
    check(!tracker.recording_covers(2, 1, 0, 6), "a query ending in the gap was covered");
    check(tracker.recording_covers(2, 1, 0, 4), "the pending prefix before the gap was lost");
    check(tracker.recording_covers(2, 1, 6, 2), "the committed suffix after the gap was lost");
    tracker.record(1, 2, 4, 2);
    tracker.submit(1);
    tracker.record(2, 2, 0, 4);
    check(!tracker.recording_covers(2, 2, 0, 8), "a query with a short end was covered");
    check(tracker.recording_covers(2, 2, 0, 6), "a query ending exactly at the covered end was not covered");
}

void case_recording_covers_zero_bytes_and_overflow()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.submit(1);
    check(!tracker.recording_covers(1, 1, 0, 0), "a zero-byte query was covered");
    check(!tracker.recording_covers(1, 1, 0, kMax), "an overflowing query was covered");
    check(!tracker.recording_covers(1, 1, kMax, 2), "an overflowing query at the top was covered");
    check(!tracker.recording_covers(1, 1, kMax - 8, 8), "an uncovered query at the top was covered");
    check(tracker.recording_covers(1, 1, 4, 4), "a covered query was lost");
}

void case_recording_covers_wrong_resource_or_list()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.record(2, 2, 0, 8);
    check(!tracker.recording_covers(1, 2, 0, 8), "a pending range covered a different resource");
    check(!tracker.recording_covers(2, 1, 0, 8), "a pending range covered a different list");
    check(!tracker.recording_covers(3, 1, 0, 8), "a pending range covered an unrelated list");
    check(!tracker.recording_covers(3, 2, 0, 8), "a pending range covered an unrelated list");
    tracker.submit(1);
    check(tracker.recording_covers(3, 1, 0, 8), "a committed range did not cover an unrelated list");
    check(!tracker.recording_covers(3, 2, 0, 8), "an unsubmitted resource covered an unrelated list");
}

void case_recording_covers_committed_only()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.submit(1);
    check(tracker.recording_covers(99, 1, 0, 8), "a committed range did not cover a list that never recorded");
    check(!tracker.recording_covers(99, 1, 0, 9), "a committed range covered a byte past the end");
    check(!tracker.recording_covers(99, 2, 0, 8), "a committed range covered a different resource");
    tracker.record(2, 1, 16, 8);
    check(tracker.recording_covers(2, 1, 16, 8), "a pending-only range was not covered");
    check(!tracker.recording_covers(2, 1, 0, 24), "pending and committed ranges spanned an unrecorded gap");
}

void case_recording_covers_overlap_across_stores()
{
    Tracker tracker;
    tracker.record(1, 1, 5, 3);
    tracker.record(1, 1, 9, 3);
    tracker.submit(1);
    tracker.record(2, 1, 0, 10);
    check(tracker.recording_covers(2, 1, 0, 12),
          "pending [0,10) over committed [5,8) + [9,12) did not cover [0,12)");
    check(!tracker.recording_covers(2, 1, 0, 15),
          "pending [0,10) over committed [5,8) + [9,12) covered [0,15)");
    tracker.record(1, 2, 5, 10);
    tracker.submit(1);
    tracker.record(2, 2, 0, 10);
    check(tracker.recording_covers(2, 2, 0, 15), "overlapping pending and committed ranges did not cover [0,15)");
    check(!tracker.recording_covers(2, 2, 0, 16), "overlapping pending and committed ranges covered [0,16)");
}

// ------------------------------------------------------------------ covers

void case_covers_committed_only()
{
    Tracker tracker;
    tracker.record(1, 1, 10, 10);
    check(!tracker.covers(1, 10, 10), "covers saw an unsubmitted pending range");
    tracker.submit(1);
    check(tracker.covers(1, 10, 10), "covers did not see a submitted range");
    check(!tracker.covers(1, 9, 2), "covers accepted a query starting before the range");
    check(tracker.covers(1, 19, 1), "covers did not see the last byte of a submitted range");
    check(!tracker.covers(1, 19, 2), "covers accepted a query ending past the range");
    check(!tracker.covers(2, 10, 1), "covers saw a range under a different resource");
}

void case_covers_span_needs_coalescing()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 4);
    tracker.record(1, 1, 5, 3);
    tracker.submit(1);
    check(!tracker.covers(1, 0, 8), "covers spanned two separated committed intervals");
    check(tracker.covers(1, 0, 4), "covers did not see the first committed interval");
    check(!tracker.covers(1, 4, 1), "covers saw the gap byte");
    check(tracker.covers(1, 5, 3), "covers did not see the second committed interval");
    tracker.record(1, 1, 4, 1);
    tracker.submit(1);
    check(tracker.covers(1, 0, 8), "covers did not span the intervals after the bridging record");
}

void case_covers_zero_bytes_overflow_and_short_end()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.submit(1);
    check(!tracker.covers(1, 0, 0), "covers accepted a zero-byte query");
    check(!tracker.covers(1, 0, kMax), "covers accepted an overflowing query");
    check(!tracker.covers(1, 4, kMax), "covers accepted a wrapping query");
    check(tracker.covers(1, 4, 4), "covers did not see the tail of a submitted range");
    check(!tracker.covers(1, 4, 5), "covers accepted a query ending past the range");
    check(!tracker.covers(1, 8, 1), "covers accepted a query starting at the end");
    check(!tracker.covers(1, 0, 9), "covers accepted a query one byte past the range");
}

// ---------------------------------------------------------- forget_resource

void case_forget_resource_both_stores()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.submit(1);
    tracker.record(2, 1, 16, 8);
    tracker.record(2, 2, 0, 4);
    tracker.record(1, 2, 8, 8);
    tracker.submit(1);
    tracker.forget_resource(1);
    check(!tracker.covers(1, 0, 8), "forget_resource left the resource in the committed set");
    check(!tracker.recording_covers(2, 1, 16, 8), "forget_resource left the resource in a pending list");
    check(!tracker.recording_covers(1, 1, 0, 8), "forget_resource left the resource in a pending list");
    check(tracker.covers(2, 8, 8), "forget_resource dropped another resource from the committed set");
    check(tracker.recording_covers(2, 2, 0, 4), "forget_resource dropped another resource from a pending list");
    check(tracker.recording_covers(1, 2, 8, 8), "forget_resource dropped another resource from a pending list");
}

void case_forget_resource_reuse_clean()
{
    Tracker tracker;
    tracker.record(1, 1, 0, 8);
    tracker.record(1, 1, 16, 8);
    tracker.submit(1);
    check(tracker.covers(1, 0, 8) && tracker.covers(1, 16, 8), "the setup ranges were not committed");
    tracker.forget_resource(1);
    check(!tracker.covers(1, 0, 8), "forget_resource left the first committed range");
    check(!tracker.covers(1, 16, 8), "forget_resource left the second committed range");
    tracker.record(1, 1, 0, 4);
    tracker.submit(1);
    check(tracker.covers(1, 0, 4), "a reused resource key did not start clean");
    check(!tracker.covers(1, 16, 8), "a reused resource key kept an old committed range");
    check(tracker.recording_covers(1, 1, 0, 4), "a reused resource key did not record cleanly");
}

void case_forget_resource_pending_not_resubmitted()
{
    Tracker tracker;
    tracker.record(1, 1, 10, 1);
    tracker.submit(1);
    check(tracker.covers(1, 10, 1), "the setup range was not committed");
    tracker.forget_resource(1);
    tracker.submit(1);
    check(!tracker.covers(1, 10, 1), "an older recording repopulated the committed set after forget");
    check(!tracker.recording_covers(1, 1, 10, 1), "an older recording stayed pending after forget");
}

// ------------------------------------------------- indirect_cross_list_enabled

void case_enabled_truth_table()
{
    check(!x2w_startup::indirect_cross_list_enabled(false, false), "enabled(false, false) was true");
    check(!x2w_startup::indirect_cross_list_enabled(true, false), "enabled(true, false) was true");
    check(!x2w_startup::indirect_cross_list_enabled(false, true), "enabled(false, true) was true");
    check(x2w_startup::indirect_cross_list_enabled(true, true), "enabled(true, true) was false");
}

// ------------------------------------------------------------- concurrency

void case_concurrency_contention()
{
    Tracker tracker;
    tracker.record(0, 1, 0, 1024);
    tracker.submit(0);
    static constexpr int kThreads = 8;
    static constexpr int kIters = 200;
    std::atomic<int> bad{0};
    {
        std::vector<std::thread> workers;
        for (int t = 0; t < kThreads; ++t) {
            workers.emplace_back([&tracker, &bad, t] {
                const int list = 10 + t;
                const int resource = 20 + t;
                for (int i = 0; i < kIters; ++i) {
                    const std::uint64_t off = static_cast<std::uint64_t>(i % 64) * 16;
                    tracker.record(list, resource, off, 16);
                    tracker.record(list, 1, static_cast<std::uint64_t>(t) * 128, 128);
                    if (!tracker.covers(1, 0, 1024)) ++bad;
                    if (!tracker.recording_covers(0, 1, 0, 1024)) ++bad;
                    if (!tracker.recording_covers(list, resource, off, 16)) ++bad;
                    tracker.reset(90 + t);
                    tracker.forget_resource(900 + t);
                }
            });
        }
        for (auto& worker : workers) worker.join();
    }
    check(bad.load() == 0, "concurrent reads saw committed or pending ranges disappear");
    for (int t = 0; t < kThreads; ++t) {
        const int list = 10 + t;
        const int resource = 20 + t;
        tracker.submit(list);
        check(tracker.covers(resource, 0, 1024), "concurrent records did not cover the per-thread range");
        check(tracker.recording_covers(list, 1, static_cast<std::uint64_t>(t) * 128, 128),
              "concurrent shared-resource records were lost");
        tracker.forget_resource(resource);
        check(!tracker.covers(resource, 0, 1024), "forget_resource did not drop the per-thread range");
    }
    check(tracker.covers(1, 0, 1024), "the shared committed range was lost under contention");
    check(tracker.recording_covers(0, 1, 0, 1024), "the shared recording was lost under contention");
}

struct Case {
    const char* name;
    void (*run)();
};

const Case kCases[] = {
    {"record_ignored_zero_resource", case_record_ignored_zero_resource},
    {"record_ignored_zero_bytes", case_record_ignored_zero_bytes},
    {"record_overflow_refused", case_record_overflow_refused},
    {"record_exact_fit_max", case_record_exact_fit_max},
    {"record_adjacent_coalesce", case_record_adjacent_coalesce},
    {"record_overlap_coalesce", case_record_overlap_coalesce},
    {"record_contained_coalesce", case_record_contained_coalesce},
    {"record_reverse_order_coalesce", case_record_reverse_order_coalesce},
    {"record_separated_gap", case_record_separated_gap},
    {"record_bridging_coalesce", case_record_bridging_coalesce},
    {"record_duplicate", case_record_duplicate},
    {"reset_drops_only_list", case_reset_drops_only_list},
    {"submit_merges_pending", case_submit_merges_pending},
    {"submit_leaves_other_pending", case_submit_leaves_other_pending},
    {"submit_unknown_list_noop", case_submit_unknown_list_noop},
    {"submit_after_reset_noop", case_submit_after_reset_noop},
    {"recording_covers_pending_committed_sweep", case_recording_covers_pending_committed_sweep},
    {"recording_covers_gap_and_short_end", case_recording_covers_gap_and_short_end},
    {"recording_covers_zero_bytes_and_overflow", case_recording_covers_zero_bytes_and_overflow},
    {"recording_covers_wrong_resource_or_list", case_recording_covers_wrong_resource_or_list},
    {"recording_covers_committed_only", case_recording_covers_committed_only},
    {"recording_covers_overlap_across_stores", case_recording_covers_overlap_across_stores},
    {"covers_committed_only", case_covers_committed_only},
    {"covers_span_needs_coalescing", case_covers_span_needs_coalescing},
    {"covers_zero_bytes_overflow_and_short_end", case_covers_zero_bytes_overflow_and_short_end},
    {"forget_resource_both_stores", case_forget_resource_both_stores},
    {"forget_resource_reuse_clean", case_forget_resource_reuse_clean},
    {"forget_resource_pending_not_resubmitted", case_forget_resource_pending_not_resubmitted},
    {"enabled_truth_table", case_enabled_truth_table},
    {"concurrency_contention", case_concurrency_contention},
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
        std::fprintf(stderr, "FAIL: usage: indirect_cross_list_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        g_case = c.name;
        try {
            c.run();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL: %s: unexpected exception: %s\n", c.name, e.what());
            ++g_failures;
        }
        ++ran;
        if (g_failures == before) std::printf("PASS: indirect_cross_list_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: indirect_cross_list_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: indirect_cross_list_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
