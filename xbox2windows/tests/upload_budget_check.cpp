// Upload-creator columns without a device: each column, their sum, and the log text.
#include "startup_stubs/upload_budget.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int failures = 0;

void expect(bool ok, const char* what)
{
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

void check_sum()
{
    x2w_budget::UploadTally live[x2w_budget::upload_creator_count]{};
    x2w_budget::UploadTally retained[x2w_budget::upload_creator_count]{};
    x2w_budget::UploadTally live_total{};
    x2w_budget::UploadTally retained_total{};
    for (int i = 0; i < x2w_budget::upload_creator_count; ++i) {
        live[i] = {1000u + static_cast<std::uint64_t>(i) * 3u, static_cast<std::uint64_t>(i + 1)};
        retained[i] = {10u + static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(i)};
        live_total.bytes += live[i].bytes;
        live_total.objects += live[i].objects;
        retained_total.bytes += retained[i].bytes;
        retained_total.objects += retained[i].objects;
    }
    expect(x2w_budget::upload_parts_match(live_total, live), "live columns add up");
    expect(x2w_budget::upload_parts_match(retained_total, retained), "retained columns add up");
    expect(x2w_budget::upload_sum(live).bytes == live_total.bytes, "live byte sum");
    expect(x2w_budget::upload_sum(retained).objects == retained_total.objects, "retained object sum");

    x2w_budget::UploadTally broken[x2w_budget::upload_creator_count];
    for (int i = 0; i < x2w_budget::upload_creator_count; ++i) broken[i] = live[i];
    broken[x2w_budget::upload_other].bytes += 1;
    expect(!x2w_budget::upload_parts_match(live_total, broken), "one extra byte must fail the sum");
    broken[x2w_budget::upload_other].bytes -= 1;
    broken[x2w_budget::upload_ring].objects += 1;
    expect(!x2w_budget::upload_parts_match(live_total, broken), "one extra object must fail the sum");

    char text[1024];
    const int written = x2w_budget::append_upload_creator_fields(text, sizeof(text), live, retained);
    expect(written > 0, "creator columns fit");
    if (written > 0) {
        expect(text[written] == '\0', "formatter writes a terminator");
        int seen = 0;
        for (int i = 0; i < x2w_budget::upload_creator_count; ++i) {
            char piece[96];
            std::snprintf(piece, sizeof(piece), " %s=%llu/%llu+%llu/%llu", x2w_budget::upload_creator_names[i],
                          static_cast<unsigned long long>(live[i].bytes),
                          static_cast<unsigned long long>(live[i].objects),
                          static_cast<unsigned long long>(retained[i].bytes),
                          static_cast<unsigned long long>(retained[i].objects));
            const char* found = std::strstr(text, piece);
            expect(found != nullptr, x2w_budget::upload_creator_names[i]);
            if (found) {
                ++seen;
                expect(std::strstr(found + 1, piece) == nullptr, "creator column is printed once");
            }
        }
        expect(seen == x2w_budget::upload_creator_count, "every creator column is printed");
        expect(std::strncmp(text, " upload_ring=", 13) == 0, "upload_ring is the first column");
        expect(std::strstr(text, " upload=") == nullptr, "the formatter does not rename the upload total");
    }
    expect(x2w_budget::append_upload_creator_fields(text, 8, live, retained) < 0, "a short buffer is refused");
}

void check_names()
{
    expect(x2w_budget::upload_other + 1 == x2w_budget::upload_creator_count, "upload_other is the last column");
    for (int i = 0; i < x2w_budget::upload_creator_count; ++i) {
        expect(x2w_budget::upload_creator_names[i][0] != '\0', "creator name is not empty");
        for (int j = i + 1; j < x2w_budget::upload_creator_count; ++j)
            expect(std::strcmp(x2w_budget::upload_creator_names[i], x2w_budget::upload_creator_names[j]) != 0,
                   "creator names are distinct");
    }
}

}

int main()
{
    check_names();
    check_sum();
    if (failures) {
        std::fprintf(stderr, "%d upload budget check(s) failed\n", failures);
        return 1;
    }
    std::puts("upload budget checks passed");
    return 0;
}
