// Experimental (docs/startup-runtime.md): lock-protected, bounded per-(key, reason) refusal census.
//
// Records distinct (key, reason) refusal pairs so a later refusal on the same pipeline key does
// not overwrite or hide earlier reasons. Memory is bounded by max_entries; calls past the table
// continue to advance total_ and overflow_calls_. Per-key totals are kept separately, up to
// max_keys, so a run whose pairs exceed the cap still reports the top_keys keys and an overflow
// count. note() takes the mutex and scans those tables. It is a bounded sample or an opt-in,
// not the per-draw path: a caller that sees every refused draw counts elsewhere and calls note()
// only for that sample.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace x2w_startup {

class PerReasonRefusalCensus {
public:
    static constexpr unsigned max_entries = 128;
    static constexpr unsigned detail_entries = 8;
    static constexpr unsigned max_keys = 1024;
    static constexpr unsigned top_keys = 32;
    static constexpr std::size_t max_label_bytes = 32;
    static constexpr std::size_t max_reason_bytes = 64;

    explicit PerReasonRefusalCensus(const char* label = "per-reason")
    {
        copy_sanitized(label_, sizeof(label_), label, "per-reason");
    }

    // Counts one refusal for (key, reason_name). Returns true on the first insertion of one of
    // the first detail_entries distinct (key, reason) pairs so callers can budget detail logs.
    bool note(std::uint64_t key, const char* reason_name, std::int64_t frame = -1)
    {
        char reason[max_reason_bytes] = {};
        copy_sanitized(reason, sizeof(reason), reason_name, "unknown");

        std::lock_guard<std::mutex> lock(mutex_);
        ++total_;
        note_key_locked(key);
        // The scan is the keyed sample, not the per-draw path. Callers count every refusal outside this lock.
        for (unsigned i = 0; i < entry_count_; ++i) {
#if defined(X2W_CENSUS_KEEP_LAST) || defined(X2W_CENSUS_KEEP_FIRST)
            if (entries_[i].key == key) {
                if (std::strcmp(entries_[i].reason, reason) == 0) {
                    ++entries_[i].calls;
#ifdef X2W_CENSUS_KEEP_LAST
                } else {
                    std::memcpy(entries_[i].reason, reason, sizeof(reason));
                    entries_[i].calls = 1;
#endif
                }
                return false;
            }
#else
            if (entries_[i].key == key && std::strcmp(entries_[i].reason, reason) == 0) {
                ++entries_[i].calls;
                return false;
            }
#endif
        }
        if (entry_count_ >= max_entries) {
            ++overflow_calls_;
            return false;
        }
        if (!has_key_locked(key)) ++distinct_keys_;
        Entry& entry = entries_[entry_count_];
        entry.key = key;
        std::memcpy(entry.reason, reason, sizeof(reason));
        entry.calls = 1;
        entry.reported_calls = 0;
        entry.first_frame = frame;
        const bool detail = entry_count_ < detail_entries;
        ++entry_count_;
        return detail;
    }

    template <class Emit>
    bool report(Emit emit, bool only_if_changed)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool changed = total_ != reported_;
        if (only_if_changed) reported_ = total_;  // a forced report leaves periodic deltas intact
        if (only_if_changed && !changed) return false;

        char line[256];
        std::snprintf(line, sizeof(line),
                      "x2w-d3d12 %s refusals: total %llu; distinct keys %u, distinct pairs %u (overflow calls %llu)",
                      label_, static_cast<unsigned long long>(total_), distinct_keys_, entry_count_,
                      static_cast<unsigned long long>(overflow_calls_));
        emit(static_cast<const char*>(line));

        for (unsigned i = 0; i < entry_count_; ++i) {
            Entry& entry = entries_[i];
            if (only_if_changed && entry.calls == entry.reported_calls) continue;
            if (only_if_changed) entry.reported_calls = entry.calls;
            const int used = std::snprintf(line, sizeof(line),
                          "x2w-d3d12 %s refusal %u: key=%016llx reason=%s calls=%llu",
                          label_, i + 1, static_cast<unsigned long long>(entry.key), entry.reason,
                          static_cast<unsigned long long>(entry.calls));
            if (entry.first_frame >= 0 && used > 0 && static_cast<std::size_t>(used) < sizeof(line))
                std::snprintf(line + used, sizeof(line) - used, " first_seen_frame=%lld",
                              static_cast<long long>(entry.first_frame));
            emit(static_cast<const char*>(line));
        }
        emit_key_totals_locked(emit, only_if_changed, line, sizeof(line));
        return true;
    }

    std::uint64_t total() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return total_;
    }

    unsigned distinct_keys() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return distinct_keys_;
    }

    unsigned entry_count() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return entry_count_;
    }

    std::uint64_t overflow_calls() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return overflow_calls_;
    }

private:
    struct Entry {
        std::uint64_t key = 0;
        char reason[max_reason_bytes] = {};
        std::uint64_t calls = 0;
        std::uint64_t reported_calls = 0;
        std::int64_t first_frame = -1;
    };

    static void copy_sanitized(char* out, std::size_t out_size, const char* src, const char* fallback)
    {
        const char* input = (src && src[0] != '\0') ? src : fallback;
        std::size_t i = 0;
        for (; i + 1 < out_size && input[i] != '\0'; ++i) {
            const char c = input[i];
            out[i] = (c == '\r' || c == '\n') ? ' ' : c;
        }
        out[i] = '\0';
    }

    bool has_key_locked(std::uint64_t key) const
    {
        for (unsigned i = 0; i < entry_count_; ++i) {
            if (entries_[i].key == key) return true;
        }
        return false;
    }

    void note_key_locked(std::uint64_t key)
    {
        // Key 0 is not a pipeline. It is counted apart from the ranked totals.
        if (key == 0) {
            ++unkeyed_calls_;
            return;
        }
        for (unsigned i = 0; i < key_count_; ++i) {
            if (keys_[i].key == key) {
                ++keys_[i].calls;
                return;
            }
        }
        if (key_count_ >= max_keys) {
            ++unstored_key_calls_;
            return;
        }
        KeyTotal& slot = keys_[key_count_++];
        slot.key = key;
        slot.calls = 1;
        slot.reported_calls = 0;
    }

    // Highest totals first. Equal totals keep the smaller key, so the printed set is stable.
    template <class Emit>
    void emit_key_totals_locked(Emit emit, bool only_if_changed, char* line, std::size_t line_size)
    {
        if (!key_count_ && !unstored_key_calls_ && !unkeyed_calls_) return;
        bool picked[max_keys] = {};
        unsigned ranked[top_keys] = {};
        unsigned shown = 0;
        std::uint64_t shown_calls = 0;
        const unsigned limit = key_count_ < top_keys ? key_count_ : top_keys;
        for (unsigned n = 0; n < limit; ++n) {
            unsigned best = key_count_;
            for (unsigned i = 0; i < key_count_; ++i) {
                if (picked[i]) continue;
                if (best == key_count_ || keys_[i].calls > keys_[best].calls ||
                    (keys_[i].calls == keys_[best].calls && keys_[i].key < keys_[best].key))
                    best = i;
            }
            picked[best] = true;
            ranked[shown++] = best;
            shown_calls += keys_[best].calls;
        }
        for (unsigned n = 0; n < shown; ++n) {
            KeyTotal& slot = keys_[ranked[n]];
            if (only_if_changed && slot.calls == slot.reported_calls) continue;
            if (only_if_changed) slot.reported_calls = slot.calls;
            std::snprintf(line, line_size, "x2w-d3d12 %s key-total %u: key=%016llx calls=%llu", label_, n + 1,
                          static_cast<unsigned long long>(slot.key), static_cast<unsigned long long>(slot.calls));
            emit(static_cast<const char*>(line));
        }
        const unsigned rest_keys = key_count_ - shown;
        const std::uint64_t accounted = shown_calls + unstored_key_calls_ + unkeyed_calls_;
        const std::uint64_t rest_calls = total_ > accounted ? total_ - accounted : 0;
        const bool overflow_changed = rest_keys != reported_overflow_keys_ || rest_calls != reported_overflow_calls_ ||
            unstored_key_calls_ != reported_unstored_calls_;
        if (!(only_if_changed && !overflow_changed) && (key_count_ || unstored_key_calls_)) {
            if (only_if_changed) {
                reported_overflow_keys_ = rest_keys;
                reported_overflow_calls_ = rest_calls;
                reported_unstored_calls_ = unstored_key_calls_;
            }
            if (!only_if_changed || rest_keys || rest_calls || unstored_key_calls_) {
                std::snprintf(line, line_size, "x2w-d3d12 %s key-overflow: keys %u calls %llu unstored-calls %llu", label_,
                              rest_keys, static_cast<unsigned long long>(rest_calls),
                              static_cast<unsigned long long>(unstored_key_calls_));
                emit(static_cast<const char*>(line));
            }
        }
        if (!unkeyed_calls_ || (only_if_changed && unkeyed_calls_ == reported_unkeyed_calls_)) return;
        if (only_if_changed) reported_unkeyed_calls_ = unkeyed_calls_;
        std::snprintf(line, line_size, "x2w-d3d12 %s no-pipeline-key: calls %llu", label_,
                      static_cast<unsigned long long>(unkeyed_calls_));
        emit(static_cast<const char*>(line));
    }

    struct KeyTotal {
        std::uint64_t key = 0;
        std::uint64_t calls = 0;
        std::uint64_t reported_calls = 0;
    };

    mutable std::mutex mutex_;
    char label_[max_label_bytes] = {};
    Entry entries_[max_entries] = {};
    KeyTotal keys_[max_keys] = {};
    unsigned entry_count_ = 0;
    unsigned key_count_ = 0;
    unsigned distinct_keys_ = 0;
    unsigned reported_overflow_keys_ = 0;
    std::uint64_t total_ = 0;
    std::uint64_t reported_ = 0;
    std::uint64_t overflow_calls_ = 0;
    std::uint64_t unstored_key_calls_ = 0;
    std::uint64_t reported_overflow_calls_ = 0;
    std::uint64_t reported_unstored_calls_ = 0;
    std::uint64_t unkeyed_calls_ = 0;
    std::uint64_t reported_unkeyed_calls_ = 0;
};

}  // namespace x2w_startup
