#pragma once

// Upload-heap columns of the D3D12 resource budget. No Windows or D3D12 types: the
// counters in resource_budget.h charge one of these for every UPLOAD object, and the
// log prints them beside the existing upload total. The columns add up to that total.

#include <cstdint>
#include <cstdio>
#include <cstddef>

namespace x2w_budget {

enum UploadCreator {
    upload_ring = 0,  // draw upload ring and the title-input snapshot pool
    upload_slot27,    // guest committed resources, device slots 27 and 127
    upload_slot70,    // unplaced memory-SRV upload fallback
    upload_slot148,   // list upload pages
    upload_linear,    // linear-buffer staging
    upload_mesh86,    // Mesh86 texture slot map
    upload_other,     // every other upload-heap object
    upload_creator_count
};

inline constexpr const char* upload_creator_names[] = {
    "upload_ring", "upload_slot27", "upload_slot70", "upload_slot148",
    "upload_linear", "upload_mesh86", "upload_other"};

static_assert(sizeof(upload_creator_names) / sizeof(upload_creator_names[0]) == upload_creator_count,
              "one log name per upload creator");
static_assert(upload_other + 1 == upload_creator_count, "upload_other is the default column");

struct UploadTally {
    std::uint64_t bytes = 0;
    std::uint64_t objects = 0;
};

inline UploadTally upload_sum(const UploadTally* parts, int count = upload_creator_count)
{
    UploadTally total{};
    for (int i = 0; i < count; ++i) {
        total.bytes += parts[i].bytes;
        total.objects += parts[i].objects;
    }
    return total;
}

// True when the creator columns are the same objects and bytes as the upload total.
inline bool upload_parts_match(UploadTally total, const UploadTally* parts, int count = upload_creator_count)
{
    const UploadTally sum = upload_sum(parts, count);
    return sum.bytes == total.bytes && sum.objects == total.objects;
}

// Append " name=live-bytes/live-objects+retained-bytes/retained-objects" for every creator.
// Returns the number of bytes written, or -1 when the buffer cannot hold every column.
inline int append_upload_creator_fields(char* out, std::size_t cap, const UploadTally* live, const UploadTally* retained)
{
    std::size_t used = 0;
    for (int i = 0; i < upload_creator_count; ++i) {
        if (used >= cap) return -1;
        const int n = std::snprintf(out + used, cap - used, " %s=%llu/%llu+%llu/%llu", upload_creator_names[i],
                                    static_cast<unsigned long long>(live[i].bytes),
                                    static_cast<unsigned long long>(live[i].objects),
                                    static_cast<unsigned long long>(retained[i].bytes),
                                    static_cast<unsigned long long>(retained[i].objects));
        if (n < 0 || static_cast<std::size_t>(n) >= cap - used) return -1;
        used += static_cast<std::size_t>(n);
    }
    return static_cast<int>(used);
}

}
