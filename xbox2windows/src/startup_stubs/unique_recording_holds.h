#pragma once

#include <cstddef>
#include <unordered_map>
#include <utility>

namespace x2w_startup {
// One reference per resource per allocator. The allocator lock protects this set;
// clear it only after its recordings and all queue submissions have retired.
template <typename Resource, typename Hold>
class UniqueRecordingHolds {
    std::unordered_map<Resource*, Hold> holds_;
public:
    void retain(Hold resource) {
        Resource* const key = resource.Get();
        holds_.try_emplace(key, std::move(resource));
    }
    void clear() { holds_.clear(); }
    std::size_t size() const { return holds_.size(); }
};
}
