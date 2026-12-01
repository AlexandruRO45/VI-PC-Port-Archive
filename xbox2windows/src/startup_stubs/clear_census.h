#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace x2w_startup {

enum class ClearKind { rtv, dsv, uav_uint, uav_float };

struct ClearKey {
    ClearKind kind;
    unsigned format, dimension, width_class, height_class, depth_class;
    std::array<std::uint32_t, 4> bits{};

    bool operator==(const ClearKey& other) const
    {
        return kind == other.kind && format == other.format && dimension == other.dimension &&
               width_class == other.width_class && height_class == other.height_class &&
               depth_class == other.depth_class && bits == other.bits;
    }
};

// Classes round up to a power of two, represented by its exponent.
inline unsigned clear_size_class(std::uint64_t size)
{
    unsigned result = 0;
    for (auto n = size ? size - 1 : 0; n; n >>= 1) ++result;
    return result;
}

class ClearCensus {
    struct Entry {
        ClearKey key;
        long first_frame;
        unsigned long long calls = 1, reported = 0;
    };
    std::mutex mutex_;
    std::array<Entry, 128> entries_{};
    unsigned used_ = 0;
    unsigned long long total_ = 0, overflow_ = 0, reported_ = 0;

public:
    void note(const ClearKey& key, long frame)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++total_;
        for (unsigned i = 0; i < used_; ++i) {
            if (entries_[i].key == key) {
                ++entries_[i].calls;
                return;
            }
        }
        if (used_ == entries_.size()) ++overflow_;
        else entries_[used_++] = {key, frame};
    }

    template <class Emit>
    void report(Emit emit, bool only_if_changed)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!total_ || (only_if_changed && total_ == reported_)) return;
        if (only_if_changed) reported_ = total_;
        char line[256];
        std::snprintf(line, sizeof(line), "x2w-render clear census: total %llu; shapes %u (overflow calls %llu)",
                      total_, used_, overflow_);
        emit(line);
        constexpr const char* names[] = {"rtv", "dsv", "uav_uint", "uav_float"};
        for (unsigned i = 0; i < used_; ++i) {
            auto& entry = entries_[i];
            if (only_if_changed && entry.calls == entry.reported) continue;
            if (only_if_changed) entry.reported = entry.calls;
            const auto& k = entry.key;
            std::snprintf(line, sizeof(line), "x2w-render clear %s fmt=%u dim=%u size_log2=%ux%ux%u "
                          "value_bits=%08x,%08x,%08x,%08x calls=%llu first_seen_frame=%ld",
                          names[static_cast<unsigned>(k.kind)], k.format, k.dimension, k.width_class, k.height_class,
                          k.depth_class, k.bits[0], k.bits[1], k.bits[2], k.bits[3], entry.calls, entry.first_frame);
            emit(line);
        }
    }
};

}  // namespace x2w_startup
