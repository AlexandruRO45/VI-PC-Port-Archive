#include "startup_stubs/unique_recording_holds.h"
#include <cstdlib>

void check(bool condition) { if (!condition) std::abort(); }
#include <memory>

struct Hold {
    std::shared_ptr<int> value;
    int* Get() const { return value.get(); }
};

int main() {
    x2w_startup::UniqueRecordingHolds<int, Hold> holds;
    auto first = std::make_shared<int>(1);
    auto second = std::make_shared<int>(2);
    for (int i = 0; i < 36947; ++i) holds.retain({first});
    check(holds.size() == 1 && first.use_count() == 2);
    holds.retain({second});
    check(holds.size() == 2 && second.use_count() == 2);
    holds.clear();
    check(holds.size() == 0 && first.use_count() == 1 && second.use_count() == 1);
    holds.retain({first});
    check(holds.size() == 1 && first.use_count() == 2);
}
