#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace x2w_startup {
// A recording is published only after its command list is submitted. Keys are
// opaque identities; forget_resource must run before an identity can be reused.
template <typename List, typename Resource> class IndirectCrossListCopy {
    struct Interval { std::uint64_t begin, end; };
    using Ranges = std::unordered_map<Resource, std::vector<Interval>>;
    std::mutex mutex_;
    std::unordered_map<List, Ranges> pending_;
    Ranges committed_;
    static void insert(std::vector<Interval>& ranges, Interval value) {
        auto it = ranges.begin();
        while (it != ranges.end() && it->end < value.begin) ++it;
        while (it != ranges.end() && it->begin <= value.end) {
            value.begin = std::min(value.begin, it->begin);
            value.end = std::max(value.end, it->end);
            it = ranges.erase(it);
        }
        ranges.insert(it, value);
    }
public:
    void record(List list, Resource resource, std::uint64_t offset, std::uint64_t bytes) {
        if (!resource || !bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return;
        std::lock_guard<std::mutex> lock(mutex_);
        insert(pending_[list][resource], {offset, offset + bytes});
    }
    void reset(List list) { std::lock_guard<std::mutex> lock(mutex_); pending_.erase(list); }
    void submit(List list) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = pending_.find(list);
        if (found == pending_.end()) return;
        for (const auto& resource : found->second)
            for (const auto& range : resource.second) insert(committed_[resource.first], range);
    }
    bool recording_covers(List list, Resource resource, std::uint64_t offset, std::uint64_t bytes) {
        if (!bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto recording = pending_.find(list);
        const auto committed = committed_.find(resource);
        const std::vector<Interval>* pending_ranges = nullptr;
        if (recording != pending_.end()) {
            const auto found = recording->second.find(resource);
            if (found != recording->second.end()) pending_ranges = &found->second;
        }
        const std::vector<Interval>* committed_ranges =
            committed == committed_.end() ? nullptr : &committed->second;
        std::size_t pending_index = 0, committed_index = 0;
        const auto end = offset + bytes;
        while ((pending_ranges && pending_index < pending_ranges->size()) ||
               (committed_ranges && committed_index < committed_ranges->size())) {
            const bool use_pending = pending_ranges && pending_index < pending_ranges->size() &&
                (!committed_ranges || committed_index == committed_ranges->size() ||
                 (*pending_ranges)[pending_index].begin <= (*committed_ranges)[committed_index].begin);
            const auto& range = use_pending ? (*pending_ranges)[pending_index++] :
                                              (*committed_ranges)[committed_index++];
            if (range.begin > offset) return false;
            offset = std::max(offset, range.end);
            if (offset >= end) return true;
        }
        return false;
    }
    void forget_resource(Resource resource) {
        std::lock_guard<std::mutex> lock(mutex_);
        committed_.erase(resource);
        for (auto& list : pending_) list.second.erase(resource);
    }
    bool covers(Resource resource, std::uint64_t offset, std::uint64_t bytes) {
        if (!bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        const auto found = committed_.find(resource);
        if (found == committed_.end()) return false;
        for (const auto& range : found->second)
            if (range.begin <= offset && range.end >= offset + bytes) return true;
        return false;
    }
};
inline bool indirect_cross_list_enabled(bool copy_ranges, bool cross_list) {
    return copy_ranges && cross_list;
}
}
