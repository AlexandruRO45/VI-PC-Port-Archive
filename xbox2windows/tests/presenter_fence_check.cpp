// Unit tests for src/startup_stubs/fence_completion.h and src/startup_stubs/presenter_fence.h.
#include "fence_completion.h"
#include "presenter_fence.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const char* label)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++failures;
    }
}

using x2w_startup::FenceCompletion;
using x2w_startup::FenceSlice;
using x2w_startup::FenceWait;
using x2w_startup::fence_completion;
using x2w_startup::wait_for_submission;

void test_fence_completion()
{
    // Device removal (UINT64_MAX) always takes precedence over completion, even at target == UINT64_MAX or 0.
    expect(fence_completion(UINT64_MAX, 0) == FenceCompletion::removed, "removed when target=0");
    expect(fence_completion(UINT64_MAX, 1) == FenceCompletion::removed, "removed when target=1");
    expect(fence_completion(UINT64_MAX, UINT64_MAX - 1) == FenceCompletion::removed, "removed when target=MAX-1");
    expect(fence_completion(UINT64_MAX, UINT64_MAX) == FenceCompletion::removed, "removed when target=MAX");

    // Exact equality and strictly greater complete; strictly less stays pending.
    expect(fence_completion(0, 0) == FenceCompletion::completed, "0 >= 0 completed");
    expect(fence_completion(5, 5) == FenceCompletion::completed, "5 >= 5 completed");
    expect(fence_completion(6, 5) == FenceCompletion::completed, "6 >= 5 completed");
    expect(fence_completion(UINT64_MAX - 1, UINT64_MAX - 1) == FenceCompletion::completed, "MAX-1 >= MAX-1 completed");

    expect(fence_completion(0, 1) == FenceCompletion::pending, "0 < 1 pending");
    expect(fence_completion(4, 5) == FenceCompletion::pending, "4 < 5 pending");
    expect(fence_completion(UINT64_MAX - 1, UINT64_MAX) == FenceCompletion::pending, "MAX-1 < MAX pending");
}

struct FakeOps {
    struct Step {
        bool removed = false;
        std::uint64_t completed = 0;
        FenceSlice slice = FenceSlice::signaled;
        std::uint64_t time_after_wait = 0;
    };

    std::uint64_t start_time = 1000;
    std::uint64_t current_time = 1000;
    bool arm_ok = true;
    std::vector<Step> steps;
    std::size_t index = 0;

    int removed_calls = 0;
    int completed_calls = 0;
    int arm_calls = 0;
    std::uint64_t last_armed = 0;
    int wait_calls = 0;
    int slow_calls = 0;

    std::uint64_t now() const { return current_time; }

    bool removed()
    {
        ++removed_calls;
        return index < steps.size() ? steps[index].removed : false;
    }

    std::uint64_t completed()
    {
        ++completed_calls;
        return index < steps.size() ? steps[index].completed : 0;
    }

    bool arm(std::uint64_t target)
    {
        ++arm_calls;
        last_armed = target;
        return arm_ok;
    }

    FenceSlice wait()
    {
        ++wait_calls;
        const auto& step = steps[index];
        current_time = step.time_after_wait;
        ++index;
        return step.slice;
    }

    void slow() { ++slow_calls; }
};

void test_wait_immediate_outcomes()
{
    // Device already removed: returns removed without checking completed, arming, or waiting.
    {
        FakeOps ops;
        ops.steps = {{true, 99, FenceSlice::signaled, 1000}};
        expect(wait_for_submission(ops, 10) == FenceWait::removed, "immediate removed");
        expect(ops.completed_calls == 0 && ops.arm_calls == 0 && ops.wait_calls == 0 && ops.slow_calls == 0,
               "immediate removed skips completed/arm/wait/slow");
    }

    // Already reached (exact equality and greater): returns reached without arming or waiting.
    for (std::uint64_t obs : {std::uint64_t{10}, std::uint64_t{11}}) {
        FakeOps ops;
        ops.steps = {{false, obs, FenceSlice::signaled, 1000}};
        expect(wait_for_submission(ops, 10) == FenceWait::reached, "immediate reached");
        expect(ops.arm_calls == 0 && ops.wait_calls == 0 && ops.slow_calls == 0,
               "immediate reached skips arm/wait/slow");
    }

    // Submitted == 0 completes immediately.
    {
        FakeOps ops;
        ops.steps = {{false, 0, FenceSlice::signaled, 1000}};
        expect(wait_for_submission(ops, 0) == FenceWait::reached, "submitted=0 immediate reached");
        expect(ops.arm_calls == 0 && ops.wait_calls == 0, "submitted=0 skips arm/wait");
    }

    // Arm failure returns arm_failed without waiting.
    {
        FakeOps ops;
        ops.arm_ok = false;
        ops.steps = {{false, 3, FenceSlice::signaled, 1000}};
        expect(wait_for_submission(ops, 10) == FenceWait::arm_failed, "arm failure");
        expect(ops.arm_calls == 1 && ops.last_armed == 10 && ops.wait_calls == 0,
               "arm failure records target and skips wait");
    }

    // Wait failure returns wait_failed immediately.
    {
        FakeOps ops;
        ops.steps = {{false, 3, FenceSlice::failed, 5000}};
        expect(wait_for_submission(ops, 10) == FenceWait::wait_failed, "wait failure");
        expect(ops.arm_calls == 1 && ops.wait_calls == 1 && ops.slow_calls == 0,
               "wait failure returns before slow warning");
    }
}

void test_wait_timeout_rearm_and_slow_threshold()
{
    // Timeout keeps armed=true (no re-arm on next slice).
    // Elapsed == 2000 does NOT trigger slow(); elapsed == 2001 triggers slow() ONCE even if later slices also exceed 2000.
    FakeOps ops;
    ops.start_time = 1000;
    ops.current_time = 1000;
    ops.steps = {
        {false, 1, FenceSlice::timeout, 3000},   // elapsed = 2000 -> no slow warning, stays armed
        {false, 2, FenceSlice::timeout, 3001},   // elapsed = 2001 -> slow warning #1, stays armed
        {false, 3, FenceSlice::timeout, 6000},   // elapsed = 5000 -> already warned, no second slow warning
        {false, 10, FenceSlice::signaled, 6000}, // reached on next loop check
    };
    expect(wait_for_submission(ops, 10) == FenceWait::reached, "timeout sequence reaches target");
    expect(ops.arm_calls == 1, "timeout keeps armed without re-arming");
    expect(ops.wait_calls == 3, "three timeout waits before reaching");
    expect(ops.slow_calls == 1, "slow() called exactly once after >2000 ms");

    // Exact boundary: elapsed == 2000 never calls slow().
    {
        FakeOps boundary;
        boundary.start_time = 500;
        boundary.current_time = 500;
        boundary.steps = {
            {false, 0, FenceSlice::timeout, 2500}, // elapsed = 2000 exactly
            {false, 5, FenceSlice::signaled, 2500},
        };
        expect(wait_for_submission(boundary, 5) == FenceWait::reached, "exact 2000 ms boundary reached");
        expect(boundary.slow_calls == 0, "elapsed == 2000 does not trigger slow()");
    }

    // Spurious signaled wakeup (completed still < submitted) clears armed and re-arms before waiting again.
    {
        FakeOps spurious;
        spurious.start_time = 0;
        spurious.current_time = 0;
        spurious.steps = {
            {false, 4, FenceSlice::signaled, 10}, // signaled early -> must clear armed
            {false, 5, FenceSlice::signaled, 20}, // still < 10 -> must re-arm before waiting
            {false, 10, FenceSlice::signaled, 20},
        };
        expect(wait_for_submission(spurious, 10) == FenceWait::reached, "spurious signaled eventually reaches");
        expect(spurious.arm_calls == 2, "signaled clears armed and re-arms on next iteration");
        expect(spurious.wait_calls == 2, "two waits across spurious wakeup");
        expect(spurious.slow_calls == 0, "fast spurious wakeup does not warn");
    }

    // Device removed mid-wait is detected on the next loop iteration.
    {
        FakeOps mid_removed;
        mid_removed.steps = {
            {false, 1, FenceSlice::timeout, 1500},
            {true, 1, FenceSlice::timeout, 1500},
        };
        expect(wait_for_submission(mid_removed, 10) == FenceWait::removed, "device removed mid-wait");
        expect(mid_removed.arm_calls == 1 && mid_removed.wait_calls == 1, "stops cleanly once removed");
    }
}

}  // namespace

int main()
{
    test_fence_completion();
    test_wait_immediate_outcomes();
    test_wait_timeout_rearm_and_slow_threshold();
    if (failures) {
        std::fprintf(stderr, "presenter_fence_check: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("presenter_fence_check: PASS\n");
    return 0;
}
