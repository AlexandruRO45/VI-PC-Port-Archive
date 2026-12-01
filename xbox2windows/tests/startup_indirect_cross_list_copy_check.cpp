#include "startup_stubs/indirect_cross_list_copy.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdint>
#include <limits>

int main() {
    using namespace x2w_startup;
    IndirectCrossListCopy<int, int*> tracker;
    int resource = 0, other = 0;
    assert(!indirect_cross_list_enabled(false, false));
    assert(!indirect_cross_list_enabled(true, false));
    assert(!indirect_cross_list_enabled(false, true));
    assert(indirect_cross_list_enabled(true, true));
    tracker.record(1, &resource, 10, 10);
    tracker.record(1, &resource, 20, 10);
    tracker.record(1, &resource, 35, 5);
    assert(tracker.recording_covers(1, &resource, 10, 20));
    assert(!tracker.recording_covers(2, &resource, 10, 20));
    assert(!tracker.covers(&resource, 10, 20)); // not submitted
    tracker.submit(1);
    assert(tracker.covers(&resource, 10, 20));
    assert(!tracker.covers(&resource, 9, 2));
    assert(!tracker.covers(&resource, 29, 7));
    assert(!tracker.covers(&other, 10, 1));
    tracker.record(2, &resource, 30, 5);
    assert(!tracker.covers(&resource, 10, 30));
    tracker.submit(2);
    assert(tracker.covers(&resource, 10, 30));
    tracker.record(3, &resource, 40, 10);
    tracker.reset(3); // reset or failed Close
    tracker.submit(3);
    assert(!tracker.covers(&resource, 40, 1));
    // Committed and this recording's pending ranges jointly cover the input.
    tracker.forget_resource(&resource);
    tracker.record(10, &resource, 0, 64);
    tracker.submit(10);
    tracker.record(11, &resource, 64, 4);
    assert(tracker.recording_covers(11, &resource, 0, 68));
    assert(!tracker.recording_covers(12, &resource, 0, 68));
    assert(!tracker.covers(&resource, 0, 68));
    assert(!tracker.recording_covers(11, &resource, 0, 69));
    tracker.record(10, &resource, 72, 4);
    tracker.submit(10);
    assert(!tracker.recording_covers(11, &resource, 0, 76));
    tracker.record(11, &resource, 68, 4);
    assert(tracker.recording_covers(11, &resource, 0, 76));
    assert(!tracker.recording_covers(12, &resource, 0, 76));
    tracker.forget_resource(&resource);
    tracker.record(1, &resource, 10, 1);
    tracker.submit(1);
    tracker.forget_resource(&resource);
    tracker.submit(1); // an older recording cannot repopulate a reused address
    assert(!tracker.covers(&resource, 10, 1));
    tracker.record(4, &resource, std::numeric_limits<std::uint64_t>::max(), 2);
    tracker.submit(4);
    assert(!tracker.covers(&resource, std::numeric_limits<std::uint64_t>::max(), 2));
}
