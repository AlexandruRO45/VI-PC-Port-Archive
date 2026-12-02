// Portable C++17 unit, boundary, and header-mutation tests for
// the upload reservation queues, recycling, snapshot pools, and
// totals in src/startup_stubs/upload_reservation.h (Refs #1149).
//
// UploadQueue<FakeFence> records, per chunk index, the fence
// value a signalled submit left behind, or UINT64_MAX for an
// unsignalled submit, which no later signalled submit may
// overwrite. completed() returns true for a never-used index
// (target 0) without touching the fence, false for a target of
// UINT64_MAX, false when the fence itself reports UINT64_MAX
// (device removal), and otherwise compares the fence value
// against the target with < vs == vs >. UploadRingChunk::hold()
// counts a recording once per chunk; discard_upload_chunks()
// clears the recording mask and decrements both the ring and
// the snapshot pool (indices snapshot_chunk_base .. 39);
// release_upload_chunks_at_submit() records the released chunks
// and their generations, and resubmitted_upload_chunks() splits
// them into intact vs recycled by comparing generations.
// SnapshotPoolTotals::note_reserved() subtracts the recycled
// bytes before adding the rounded ones and tracks the high
// water; note_refusal() counts every refusal, never logs
// invalid_size, and logs at most eight others in total.
// reserve_upload_chunk() refuses an exact-capacity overflow
// with overflow-safe subtraction; reuse_upload_chunk() blocks
// on recordings or an incomplete queue, bumps the generation,
// and increments totals->reservations exactly once;
// reserve_existing_upload_chunk() prefers an unused tail
// anywhere before recycling any chunk.
//
// The check is pure in-memory: a fake fence supplies
// GetCompletedValue(), storage is local, no temp files are
// used, and no lambdas capture constants (the values below are
// namespace-scope constexpr). It compiles and runs with any
// C++17 compiler.
//
// Usage: upload_reservation_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently.
#include "startup_stubs/upload_reservation.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

namespace {

int g_failures = 0;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_u64(const char* name, std::uint64_t got, std::uint64_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got 0x%llx, expected 0x%llx\n", name, what,
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(expected));
        ++g_failures;
    }
}

void expect_ull(const char* name, unsigned long long got, unsigned long long expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %llu, expected %llu\n", name, what, got, expected);
        ++g_failures;
    }
}

void expect_str(const char* name, const char* got, const char* expected, const char* what)
{
    if (std::strcmp(got, expected) != 0) {
        std::fprintf(stderr, "FAIL: %s: %s: got \"%s\", expected \"%s\"\n", name, what, got,
                     expected);
        ++g_failures;
    }
}

constexpr std::uint64_t u64_max = ~std::uint64_t{0};
constexpr std::uint64_t kAlign = 512;

struct FakeFence {
    std::uint64_t value = 0;
    std::uint64_t GetCompletedValue() const { return value; }
};

using QueueMap = std::map<unsigned, UploadQueue<FakeFence>>;

// ------------------------------------------------------------- UploadQueue

bool queue_unsignaled_sticky()
{
    const char* name = "queue_unsignaled_sticky";
    FakeFence fence;
    fence.value = 7;
    UploadQueue<FakeFence> queue{&fence, 5};
    queue.submitted(UploadChunkMask{1}, false);
    expect_u64(name, queue.last_use[0], u64_max, "an unsignalled submit to record UINT64_MAX");
    expect_true(name, !queue.completed(0), "an unsignalled chunk to be incomplete");
    queue.submitted(UploadChunkMask{1}, true);
    expect_u64(name, queue.last_use[0], u64_max,
               "a later signalled submit to leave the unsignalled bit sticky");
    expect_true(name, !queue.completed(0),
                "the sticky chunk to stay incomplete once the fence reaches the signalled value");
    // The other direction also sticks: signalled, then unsignalled, then signalled.
    UploadQueue<FakeFence> second{&fence, 3};
    second.submitted(UploadChunkMask{1}, true);
    expect_u64(name, second.last_use[0], 3, "a signalled submit to record the queue value");
    second.submitted(UploadChunkMask{1}, false);
    expect_u64(name, second.last_use[0], u64_max, "an unsignalled submit to overwrite a signalled one");
    second.submitted(UploadChunkMask{1}, true);
    expect_u64(name, second.last_use[0], u64_max,
               "a signalled submit after an unsignalled one to stay sticky");
    expect_true(name, !second.completed(0), "the re-signalled chunk to stay incomplete");
    expect_true(name, queue.completed(1), "a never-submitted index to be complete");
    return true;
}

bool queue_completed_zero_null_fence()
{
    const char* name = "queue_completed_zero_null_fence";
    UploadQueue<FakeFence> queue{nullptr, 0};
    expect_true(name, queue.completed(0), "target 0 to be complete with a null fence");
    expect_true(name, queue.completed(39), "a never-used snapshot index to be complete with a null fence");
    queue.submitted(UploadChunkMask{1}, true);
    expect_u64(name, queue.last_use[0], 0, "a signalled submit at value 0 to record target 0");
    expect_true(name, queue.completed(0), "target 0 after a value-0 submit to be complete with a null fence");
    UploadQueue<FakeFence> other{nullptr, 7};
    other.submitted(UploadChunkMask{1}, true);
    expect_u64(name, other.last_use[0], 7, "a signalled submit at value 7 to record target 7");
    // completed() is not called here: target 7 with a null fence would dereference it.
    return true;
}

bool queue_completed_max_target()
{
    const char* name = "queue_completed_max_target";
    FakeFence fence;
    fence.value = u64_max;
    UploadQueue<FakeFence> queue{&fence, 9};
    queue.submitted(UploadChunkMask{1}, false);
    expect_u64(name, queue.last_use[0], u64_max, "an unsignalled submit to record UINT64_MAX");
    expect_true(name, !queue.completed(0),
                "target UINT64_MAX to be incomplete even when the fence reports UINT64_MAX");
    UploadQueue<FakeFence> null_queue{nullptr, 9};
    null_queue.submitted(UploadChunkMask{1}, false);
    expect_true(name, !null_queue.completed(0),
                "target UINT64_MAX to be incomplete with a null fence (no dereference)");
    return true;
}

bool queue_completed_bounds()
{
    const char* name = "queue_completed_bounds";
    FakeFence fence;
    UploadQueue<FakeFence> queue{&fence, 5};
    queue.submitted(UploadChunkMask{1}, true);
    expect_u64(name, queue.last_use[0], 5, "a signalled submit to record target 5");
    fence.value = 0;
    expect_true(name, !queue.completed(0), "a fence of 0 to be below target 5");
    fence.value = 4;
    expect_true(name, !queue.completed(0), "a fence of 4 to be below target 5");
    fence.value = 5;
    expect_true(name, queue.completed(0), "a fence equal to target 5 to complete");
    fence.value = 6;
    expect_true(name, queue.completed(0), "a fence above target 5 to complete");
    fence.value = u64_max;
    expect_true(name, !queue.completed(0),
                "a fence of UINT64_MAX to be device removal, not completion");
    fence.value = u64_max - 1;
    expect_true(name, queue.completed(0), "a fence of UINT64_MAX - 1 to complete");
    expect_true(name, queue.completed(1), "a never-submitted index to be complete at any fence value");
    return true;
}

bool queue_signaled_value_and_mask()
{
    const char* name = "queue_signaled_value_and_mask";
    FakeFence fence;
    UploadQueue<FakeFence> queue{&fence, 2};
    queue.submitted(UploadChunkMask{0x5}, true);
    expect_u64(name, queue.last_use[0], 2, "bit 0 of mask 0x5 to record value 2");
    expect_u64(name, queue.last_use[1], 0, "bit 1 outside mask 0x5 to stay 0");
    expect_u64(name, queue.last_use[2], 2, "bit 2 of mask 0x5 to record value 2");
    expect_true(name, queue.completed(1), "an index outside the mask to be complete");
    fence.value = 2;
    expect_true(name, queue.completed(0) && queue.completed(2),
                "both masked indices to complete at fence 2");
    queue.value = 7;
    queue.submitted(UploadChunkMask{1}, true);
    expect_u64(name, queue.last_use[0], 7, "a later submit to overwrite bit 0 with the new value");
    expect_u64(name, queue.last_use[2], 2, "a later submit of bit 0 only to leave bit 2 at 2");
    expect_true(name, !queue.completed(0) && queue.completed(2),
                "bit 0 to be incomplete and bit 2 to be complete at fence 2");
    queue.value = 99;
    queue.submitted(UploadChunkMask{0}, true);
    expect_u64(name, queue.last_use[0], 7, "an empty mask to submit nothing");
    queue.value = 3;
    queue.submitted(UploadChunkMask{1} << 39, true);
    expect_u64(name, queue.last_use[39], 3, "bit 39 (last snapshot index) to record value 3");
    fence.value = 3;
    expect_true(name, queue.completed(39), "index 39 to complete at fence 3");
    return true;
}

// ------------------------------------------------------- hold() / discard()

bool hold_duplicate_no_double_count()
{
    const char* name = "hold_duplicate_no_double_count";
    UploadRingChunk chunk{};
    UploadChunkMask recording = 0;
    chunk.hold(recording, 3);
    expect_u64(name, recording, UploadChunkMask{1} << 3, "a first hold to set bit 3");
    expect_u64(name, chunk.recordings, 1, "a first hold to count once");
    chunk.hold(recording, 3);
    expect_u64(name, recording, UploadChunkMask{1} << 3, "a duplicate hold to leave the mask unchanged");
    expect_u64(name, chunk.recordings, 1, "a duplicate hold to not double-count");
    chunk.hold(recording, 5);
    expect_u64(name, recording, (UploadChunkMask{1} << 3) | (UploadChunkMask{1} << 5),
               "a hold of another index to set its bit too");
    expect_u64(name, chunk.recordings, 2, "a hold of another index to count again");
    chunk.hold(recording, 32);
    expect_u64(name, recording,
               (UploadChunkMask{1} << 3) | (UploadChunkMask{1} << 5) | (UploadChunkMask{1} << 32),
               "a hold of snapshot index 32 to set bit 32");
    expect_u64(name, chunk.recordings, 3, "a hold of snapshot index 32 to count again");
    chunk.hold(recording, 39);
    expect_true(name, (recording & (UploadChunkMask{1} << 39)) != 0,
                "a hold of snapshot index 39 to set bit 39");
    expect_u64(name, chunk.recordings, 4, "a hold of snapshot index 39 to count again");
    return true;
}

bool discard_clears_both_pools()
{
    const char* name = "discard_clears_both_pools";
    std::array<UploadRingChunk, 2> ring{};
    std::array<UploadRingChunk, 8> snapshots{};
    UploadChunkMask recording = 0;
    ring[0].hold(recording, 0);
    ring[1].hold(recording, 1);
    snapshots[0].hold(recording, snapshot_chunk_base + 0);
    snapshots[7].hold(recording, snapshot_chunk_base + 7);
    expect_u64(name, recording,
               (UploadChunkMask{1} << 0) | (UploadChunkMask{1} << 1) |
                   (UploadChunkMask{1} << 32) | (UploadChunkMask{1} << 39),
               "holds in both pools to set bits 0, 1, 32, and 39");
    expect_u64(name, ring[0].recordings, 1, "ring chunk 0 to be held once");
    expect_u64(name, ring[1].recordings, 1, "ring chunk 1 to be held once");
    expect_u64(name, snapshots[0].recordings, 1, "snapshot chunk 0 to be held once");
    expect_u64(name, snapshots[7].recordings, 1, "snapshot chunk 7 to be held once");
    discard_upload_chunks(recording, ring.data(), snapshots.data());
    expect_u64(name, recording, 0, "discard to clear the recording mask");
    expect_u64(name, ring[0].recordings, 0, "discard to release ring chunk 0");
    expect_u64(name, ring[1].recordings, 0, "discard to release ring chunk 1");
    expect_u64(name, snapshots[0].recordings, 0, "discard to release snapshot chunk 0");
    expect_u64(name, snapshots[7].recordings, 0, "discard to release snapshot chunk 7");
    // A ring-only recording discards without a snapshot pool.
    UploadChunkMask ring_only = 0;
    ring[0].hold(ring_only, 0);
    discard_upload_chunks(ring_only, ring.data());
    expect_u64(name, ring_only, 0, "a ring-only discard to clear its mask");
    expect_u64(name, ring[0].recordings, 0, "a ring-only discard to release ring chunk 0");
    // An empty recording discards nothing.
    UploadChunkMask empty = 0;
    discard_upload_chunks(empty, ring.data(), snapshots.data());
    expect_u64(name, empty, 0, "an empty discard to stay empty");
    return true;
}

// ------------------------------------------- release / resubmit at submit

bool release_and_resubmit_split()
{
    const char* name = "release_and_resubmit_split";
    unsigned char storage[2][2048];
    std::array<UploadRingChunk, 2> chunks{};
    UploadChunkMask recording = 0;
    chunks[0] = {nullptr, storage[0], 2048, 2048, 0, 0};
    chunks[1] = {nullptr, storage[1], 2048, 2048, 5, 0};
    chunks[0].hold(recording, 0);
    chunks[1].hold(recording, 1);
    FakeFence fence;
    QueueMap queues{{0, {&fence, 1}}};
    queues[0].submitted(recording, true);
    expect_true(name, !reuse_upload_chunk(chunks[0], 0, 2048, queues).mapped,
                "a held chunk to be unusable before release");
    ReleasedUploadChunks released;
    release_upload_chunks_at_submit(recording, chunks.data(), released);
    expect_u64(name, recording, 0, "release to clear the recording mask");
    expect_u64(name, chunks[0].recordings, 0, "release to drop the hold on chunk 0");
    expect_u64(name, chunks[1].recordings, 0, "release to drop the hold on chunk 1");
    expect_u64(name, released.chunks, 3, "release to record chunks 0 and 1");
    expect_u64(name, released.generation[0], 0, "release to save chunk 0 generation 0");
    expect_u64(name, released.generation[1], 5, "release to save chunk 1 generation 5");
    expect_true(name, !reuse_upload_chunk(chunks[0], 0, 2048, queues).mapped,
                "the fence to still guard chunk 0 after release");
    fence.value = 1;
    const auto reused = reuse_upload_chunk(chunks[0], 0, 2048, queues);
    expect_true(name, reused.mapped == storage[0] && reused.generation == 1,
                "chunk 0 to be reused after the fence, at generation 1");
    UploadChunkMask recycled = u64_max;
    const auto intact = resubmitted_upload_chunks(released, chunks.data(), recycled);
    expect_u64(name, intact, 2, "a resubmit to find chunk 1 intact");
    expect_u64(name, recycled, 1, "a resubmit to find chunk 0 recycled");
    ++queues[0].value;
    queues[0].submitted(intact, true);
    expect_true(name, !reuse_upload_chunk(chunks[1], 1, 2048, queues).mapped,
                "the resubmit to fence the intact chunk 1");
    fence.value = 2;
    const auto reused_later = reuse_upload_chunk(chunks[1], 1, 2048, queues);
    expect_true(name, reused_later.mapped == storage[1] && reused_later.generation == 6,
                "chunk 1 to be reused after the resubmit fence, at generation 6");
    expect_u64(name, resubmitted_upload_chunks(released, chunks.data(), recycled), 0,
               "a resubmit to find nothing intact once both chunks are reused");
    expect_u64(name, recycled, 3, "a resubmit to find both chunks recycled once reused");
    return true;
}

bool release_snapshot_boundary()
{
    const char* name = "release_snapshot_boundary";
    unsigned char storage[2][kAlign];
    std::array<UploadRingChunk, max_upload_chunks> ring{};
    std::array<UploadRingChunk, max_snapshot_chunks> snapshots{};
    auto& ring_chunk = ring.back();
    auto& snapshot = snapshots.back();
    ring_chunk = {nullptr, storage[0], kAlign, kAlign, 2, 0};
    snapshot = {nullptr, storage[1], kAlign, kAlign, 3, 0};
    constexpr unsigned ring_index = max_upload_chunks - 1;
    constexpr unsigned snapshot_index = upload_chunk_bits - 1;
    constexpr UploadChunkMask both =
        (UploadChunkMask{1} << ring_index) | (UploadChunkMask{1} << snapshot_index);
    UploadChunkMask recording = 0;
    ring_chunk.hold(recording, ring_index);
    snapshot.hold(recording, snapshot_index);
    expect_u64(name, recording, both, "holds at indices 31 and 39 to set both boundary bits");
    FakeFence fence;
    QueueMap queues{{0, {&fence, 1}}};
    queues[0].submitted(recording, true);
    ReleasedUploadChunks released;
    release_upload_chunks_at_submit(recording, ring.data(), released, snapshots.data());
    expect_u64(name, recording, 0, "release to clear the boundary recording");
    expect_u64(name, ring_chunk.recordings, 0, "release to drop the ring hold");
    expect_u64(name, snapshot.recordings, 0, "release to drop the snapshot hold");
    expect_u64(name, released.chunks, both, "release to record both boundary chunks");
    expect_u64(name, released.generation[ring_index], 2, "release to save the ring generation 2");
    expect_u64(name, released.generation[snapshot_index], 3,
               "release to save the snapshot generation 3");
    UploadChunkMask recycled = u64_max;
    expect_u64(name, resubmitted_upload_chunks(released, ring.data(), recycled, snapshots.data()),
               both, "a resubmit to find both boundary chunks intact");
    expect_u64(name, recycled, 0, "a resubmit to find nothing recycled yet");
    expect_true(name, !reuse_upload_chunk(snapshot, snapshot_index, kAlign, queues).mapped,
                "the fence to guard the snapshot after release");
    fence.value = 1;
    const auto reused = reuse_upload_chunk(snapshot, snapshot_index, kAlign, queues);
    expect_true(name, reused.mapped == storage[1] && reused.generation == 4,
                "the snapshot to be reused after the fence, at generation 4");
    expect_u64(name, resubmitted_upload_chunks(released, ring.data(), recycled, snapshots.data()),
               UploadChunkMask{1} << ring_index,
               "a resubmit to find only the ring chunk intact after the snapshot is recycled");
    expect_u64(name, recycled, UploadChunkMask{1} << snapshot_index,
               "a resubmit to find only the snapshot recycled");
    return true;
}

// ------------------------------------------------------ SnapshotPoolTotals

bool totals_note_reserved()
{
    const char* name = "totals_note_reserved";
    SnapshotPoolTotals totals;
    totals.note_reserved(512);
    expect_ull(name, totals.used_bytes, 512, "a first reservation of 512 to use 512 bytes");
    expect_ull(name, totals.high_water_bytes, 512, "a first reservation to set the high water to 512");
    expect_ull(name, totals.reserved_bytes, 512, "a first reservation to reserve 512 bytes");
    expect_ull(name, totals.reservations, 1, "a first reservation to count once");
    totals.note_reserved(1024, 512);
    expect_ull(name, totals.used_bytes, 1024,
               "used to be 512 - 512 recycled + 1024 rounded");
    expect_ull(name, totals.high_water_bytes, 1024, "the high water to rise to 1024");
    expect_ull(name, totals.reserved_bytes, 1536, "reserved bytes to add only the rounded 1024");
    expect_ull(name, totals.reservations, 2, "a second reservation to count twice");
    totals.note_reserved(256, 1024);
    expect_ull(name, totals.used_bytes, 256,
               "used to be 1024 - 1024 recycled + 256 rounded");
    expect_ull(name, totals.high_water_bytes, 1024,
               "the high water to stay at 1024 when use falls");
    expect_ull(name, totals.reserved_bytes, 1792, "reserved bytes to add only the rounded 256");
    expect_ull(name, totals.reservations, 3, "a third reservation to count three times");
    totals.note_reserved(0);
    expect_ull(name, totals.used_bytes, 256, "a zero reservation to leave used bytes unchanged");
    expect_ull(name, totals.reservations, 4, "a zero reservation to still count");
    totals.note_reserved(2048, 256);
    expect_ull(name, totals.used_bytes, 2048,
               "used to be 256 - 256 recycled + 2048 rounded");
    expect_ull(name, totals.high_water_bytes, 2048, "the high water to rise to 2048");
    expect_ull(name, totals.reserved_bytes, 3840, "reserved bytes to total 3840");
    expect_ull(name, totals.reservations, 5, "a fifth reservation to count five times");
    return true;
}

bool totals_note_refusal_budget()
{
    const char* name = "totals_note_refusal_budget";
    SnapshotPoolTotals totals;
    expect_true(name, !totals.note_refusal(SnapshotRefusal::invalid_size),
                "invalid_size to never log");
    expect_ull(name, totals.refused(SnapshotRefusal::invalid_size), 1,
               "invalid_size to still count once");
    expect_ull(name, totals.logged_refusals, 0, "invalid_size to leave the log budget untouched");
    expect_true(name, !totals.note_refusal(SnapshotRefusal::invalid_size),
                "a second invalid_size to never log either");
    expect_ull(name, totals.refused(SnapshotRefusal::invalid_size), 2,
               "invalid_size to count twice");
    for (int i = 0; i < 10; ++i) {
        expect_true(name, totals.note_refusal(SnapshotRefusal::no_unused_capacity) == (i < 8),
                    "the first eight capacity refusals to log, the rest not to");
    }
    expect_ull(name, totals.refused(SnapshotRefusal::no_unused_capacity), 10,
               "capacity refusals to count all ten");
    expect_ull(name, totals.logged_refusals, 8, "the log budget to stop at eight");
    expect_true(name, !totals.note_refusal(SnapshotRefusal::no_device),
                "a device refusal after the cap to not log");
    expect_true(name, !totals.note_refusal(SnapshotRefusal::create_failed),
                "a create refusal after the cap to not log");
    expect_true(name, !totals.note_refusal(SnapshotRefusal::map_failed),
                "a map refusal after the cap to not log");
    expect_true(name, !totals.note_refusal(SnapshotRefusal::map_failed),
                "a repeat map refusal after the cap to not log");
    expect_true(name, !totals.note_refusal(SnapshotRefusal::bookkeeping_failed),
                "a bookkeeping refusal after the cap to not log");
    expect_ull(name, totals.refused(SnapshotRefusal::no_device), 1, "no_device to count once");
    expect_ull(name, totals.refused(SnapshotRefusal::create_failed), 1,
               "create_failed to count once");
    expect_ull(name, totals.refused(SnapshotRefusal::map_failed), 2, "map_failed to count twice");
    expect_ull(name, totals.refused(SnapshotRefusal::bookkeeping_failed), 1,
               "bookkeeping_failed to count once");
    expect_ull(name, totals.logged_refusals, 8, "the log budget to stay at eight");
    return true;
}

bool totals_report()
{
    const char* name = "totals_report";
    SnapshotPoolTotals totals;
    totals.note_reserved(1536);
    totals.note_reserved(2048, 512);
    totals.note_refusal(SnapshotRefusal::invalid_size);
    totals.note_refusal(SnapshotRefusal::no_unused_capacity);
    totals.note_refusal(SnapshotRefusal::no_unused_capacity);
    totals.note_refusal(SnapshotRefusal::no_device);
    char line[512];
    totals.report(line, sizeof(line), 3);
    expect_str(name, line,
               "snapshot pool: used 3072 bytes, high-water 3072 bytes, chunks 3, "
               "reserved 3584 bytes in 2 reservations, "
               "refusals (invalid_size 1, no_unused_capacity 2, no_device 1, "
               "create_failed 0, map_failed 0, bookkeeping_failed 0)",
               "report() to spell the used, high-water, reserved, and refusal counts");
    SnapshotPoolTotals empty;
    empty.report(line, sizeof(line), 0);
    expect_str(name, line,
               "snapshot pool: used 0 bytes, high-water 0 bytes, chunks 0, "
               "reserved 0 bytes in 0 reservations, "
               "refusals (invalid_size 0, no_unused_capacity 0, no_device 0, "
               "create_failed 0, map_failed 0, bookkeeping_failed 0)",
               "report() on fresh totals to spell all zeroes");
    return true;
}

// ------------------------------------------------------ reserve_upload_chunk

bool reserve_exact_capacity()
{
    const char* name = "reserve_exact_capacity";
    unsigned char storage[2048];
    UploadRingChunk chunk{nullptr, storage, 2048, 0, 7, 0};
    const auto full = reserve_upload_chunk(chunk, 2048);
    expect_true(name, full.mapped == storage && full.offset == 0 && full.generation == 7,
                "an exact-capacity reservation to start at offset 0 with generation 7");
    expect_u64(name, chunk.used, 2048, "an exact-capacity reservation to fill the chunk");
    expect_true(name, !reserve_upload_chunk(chunk, 1).mapped,
                "one byte past a full chunk to refuse");
    expect_u64(name, chunk.used, 2048, "a refusal on a full chunk to preserve the cursor");
    unsigned char tail_storage[2048];
    UploadRingChunk tail{nullptr, tail_storage, 2048, 1024, 0, 0};
    const auto tail_res = reserve_upload_chunk(tail, 1024);
    expect_true(name, tail_res.mapped == tail_storage + 1024 && tail_res.offset == 1024,
                "a reservation of exactly the remaining tail to start at offset 1024");
    expect_u64(name, tail.used, 2048, "an exact-tail reservation to fill the chunk");
    unsigned char zero_storage[512];
    UploadRingChunk zero{nullptr, zero_storage, 512, 0, 0, 0};
    const auto zero_res = reserve_upload_chunk(zero, 0);
    expect_true(name, zero_res.mapped == zero_storage && zero_res.offset == 0,
                "a zero reservation to return the base pointer at offset 0");
    expect_u64(name, zero.used, 0, "a zero reservation to leave the cursor at 0");
    return true;
}

bool reserve_overflow_safe()
{
    const char* name = "reserve_overflow_safe";
    unsigned char storage[2048];
    UploadRingChunk overused{nullptr, storage, 2048, 4096, 0, 0};
    expect_true(name, !reserve_upload_chunk(overused, 1).mapped,
                "a chunk used past its capacity to refuse without wrapping the subtraction");
    expect_u64(name, overused.used, 4096, "a refusal on an overused chunk to preserve the cursor");
    UploadRingChunk chunk{nullptr, storage, 2048, 0, 0, 0};
    expect_true(name, !reserve_upload_chunk(chunk, u64_max).mapped,
                "a UINT64_MAX reservation to refuse");
    expect_u64(name, chunk.used, 0, "a UINT64_MAX refusal to preserve the cursor");
    expect_true(name, !reserve_upload_chunk(chunk, 2049).mapped,
                "a reservation one byte past capacity to refuse");
    chunk.used = 1024;
    expect_true(name, !reserve_upload_chunk(chunk, 1025).mapped,
                "a reservation one byte past the remaining tail to refuse");
    expect_u64(name, chunk.used, 1024, "a tail refusal to preserve the cursor");
    const auto exact = reserve_upload_chunk(chunk, 1024);
    expect_true(name, exact.mapped == storage + 1024 && exact.offset == 1024,
                "a reservation of exactly the remaining tail to succeed");
    UploadRingChunk empty_cap{nullptr, storage, 0, 0, 0, 0};
    expect_true(name, !reserve_upload_chunk(empty_cap, 1).mapped,
                "a zero-capacity chunk to refuse one byte");
    return true;
}

// ------------------------------------------------------- reuse_upload_chunk

bool reuse_blocks_on_recordings()
{
    const char* name = "reuse_blocks_on_recordings";
    unsigned char storage[2048];
    UploadRingChunk chunk{nullptr, storage, 2048, 1024, 2, 1};
    FakeFence fence;
    fence.value = 1;
    QueueMap queues{{0, {&fence, 1}}};
    queues[0].submitted(UploadChunkMask{1}, true);
    SnapshotPoolTotals totals;
    expect_true(name, !reuse_upload_chunk(chunk, 0, 512, queues, &totals).mapped,
                "a chunk with recordings == 1 to block reuse even when the queue is complete");
    expect_u64(name, chunk.generation, 2, "a blocked reuse to leave the generation at 2");
    expect_u64(name, chunk.used, 1024, "a blocked reuse to leave used at 1024");
    expect_ull(name, totals.reservations, 0, "a blocked reuse to leave totals untouched");
    chunk.recordings = 2;
    expect_true(name, !reuse_upload_chunk(chunk, 0, 512, queues, &totals).mapped,
                "a chunk with recordings == 2 to block reuse too");
    expect_u64(name, chunk.generation, 2, "a second blocked reuse to leave the generation at 2");
    expect_ull(name, totals.reservations, 0, "a second blocked reuse to leave totals untouched");
    return true;
}

bool reuse_blocks_on_incomplete_queue()
{
    const char* name = "reuse_blocks_on_incomplete_queue";
    unsigned char storage[2048];
    UploadRingChunk chunk{nullptr, storage, 2048, 1024, 0, 0};
    FakeFence first;
    FakeFence second;
    first.value = 5;
    second.value = 4;
    QueueMap queues{{0, {&first, 5}}, {1, {&second, 5}}};
    queues[0].submitted(UploadChunkMask{1}, true);
    queues[1].submitted(UploadChunkMask{1}, true);
    expect_true(name, queues[0].completed(0), "the first queue to be complete at fence 5");
    expect_true(name, !queues[1].completed(0), "the second queue to be incomplete at fence 4");
    expect_true(name, !reuse_upload_chunk(chunk, 0, 512, queues).mapped,
                "reuse to block while any queue is incomplete");
    expect_u64(name, chunk.generation, 0, "a blocked reuse to leave the generation at 0");
    expect_u64(name, chunk.used, 1024, "a blocked reuse to leave used at 1024");
    second.value = 5;
    const auto reused = reuse_upload_chunk(chunk, 0, 512, queues);
    expect_true(name, reused.mapped == storage && reused.generation == 1,
                "reuse to succeed once every queue completes, at generation 1");
    return true;
}

bool reuse_success_bumps_generation()
{
    const char* name = "reuse_success_bumps_generation";
    unsigned char storage[2048];
    UploadRingChunk chunk{nullptr, storage, 2048, 0, 3, 0};
    SnapshotPoolTotals totals;
    const auto first = reserve_upload_chunk(chunk, 1024, &totals);
    expect_true(name, first.mapped == storage && first.offset == 0,
                "a first reservation to start at offset 0");
    expect_ull(name, totals.used_bytes, 1024, "totals to track the first reservation");
    expect_ull(name, totals.reserved_bytes, 1024, "totals to reserve 1024 bytes");
    expect_ull(name, totals.reservations, 1, "totals to count one reservation");
    FakeFence fence;
    fence.value = 1;
    QueueMap queues{{0, {&fence, 1}}};
    queues[0].submitted(UploadChunkMask{1}, true);
    const auto reused = reuse_upload_chunk(chunk, 0, 512, queues, &totals);
    expect_true(name, reused.mapped == storage && reused.offset == 0 && reused.generation == 4,
                "reuse to restart at offset 0 with generation bumped 3 -> 4");
    expect_u64(name, chunk.used, 512, "reuse to leave used at the new rounded size 512");
    expect_ull(name, totals.used_bytes, 512,
               "totals used to be 1024 - 1024 recycled + 512 rounded");
    expect_ull(name, totals.high_water_bytes, 1024, "totals high water to stay at 1024");
    expect_ull(name, totals.reserved_bytes, 1536, "totals reserved to add only the rounded 512");
    expect_ull(name, totals.reservations, 2,
               "reuse to increment totals->reservations exactly once");
    // Without totals, reuse still bumps the generation and restarts the cursor.
    unsigned char other_storage[2048];
    UploadRingChunk other{nullptr, other_storage, 2048, 512, 0, 0};
    const auto plain = reuse_upload_chunk(other, 0, 256, queues);
    expect_true(name, plain.mapped == other_storage && plain.generation == 1,
                "reuse without totals to restart at generation 1");
    expect_u64(name, other.used, 256, "reuse without totals to leave used at 256");
    // A rounded size past capacity refuses without touching the chunk.
    UploadRingChunk too_big{nullptr, storage, 512, 512, 9, 0};
    SnapshotPoolTotals untouched;
    expect_true(name, !reuse_upload_chunk(too_big, 0, 513, queues, &untouched).mapped,
                "a rounded size past capacity to refuse reuse");
    expect_u64(name, too_big.generation, 9, "an oversized reuse to leave the generation at 9");
    expect_u64(name, too_big.used, 512, "an oversized reuse to leave used at 512");
    expect_ull(name, untouched.reservations, 0, "an oversized reuse to leave totals untouched");
    // An exact-capacity reuse restarts the whole chunk.
    UploadRingChunk whole{nullptr, storage, 2048, 2048, 1, 0};
    const auto whole_res = reuse_upload_chunk(whole, 0, 2048, queues);
    expect_true(name, whole_res.mapped == storage && whole_res.generation == 2,
                "an exact-capacity reuse to restart the chunk at generation 2");
    expect_u64(name, whole.used, 2048, "an exact-capacity reuse to fill the chunk");
    return true;
}

// -------------------------------------------- reserve_existing_upload_chunk

bool reserve_existing_prefers_tail()
{
    const char* name = "reserve_existing_prefers_tail";
    unsigned char storage[3][2048];
    FakeFence fence;
    fence.value = 1;
    QueueMap queues{{0, {&fence, 1}}};
    queues[0].submitted(UploadChunkMask{0x7}, true);
    std::vector<UploadRingChunk> chunks{
        {nullptr, storage[0], 2048, 512, 0, 0},
        {nullptr, storage[1], 2048, 2048, 5, 0},
        {nullptr, storage[2], 2048, 0, 0, 0},
    };
    unsigned index = 99;
    const auto tail = reserve_existing_upload_chunk(chunks, 0, 512, queues, index);
    expect_true(name, tail.mapped == storage[0] + 512 && tail.offset == 512 && index == 0,
                "an unused tail in chunk 0 to win at index 0");
    expect_u64(name, chunks[1].generation, 5,
               "preferring the tail to leave the recyclable chunk 1 at generation 5");
    expect_u64(name, chunks[0].used, 1024, "the tail reservation to advance chunk 0 to used 1024");
    // A tail in a later chunk still wins over recycling an earlier full chunk.
    std::vector<UploadRingChunk> ordered{
        {nullptr, storage[0], 2048, 2048, 0, 0},
        {nullptr, storage[1], 2048, 1024, 0, 0},
    };
    const auto later_tail = reserve_existing_upload_chunk(ordered, 0, 512, queues, index);
    expect_true(name, later_tail.mapped == storage[1] + 1024 && index == 1,
                "a tail in chunk 1 to win over recycling chunk 0, at index 1");
    expect_u64(name, ordered[0].generation, 0,
               "preferring the later tail to leave chunk 0 at generation 0");
    return true;
}

bool reserve_existing_recycles_first_completed()
{
    const char* name = "reserve_existing_recycles_first_completed";
    unsigned char storage[3][1024];
    FakeFence fence;
    fence.value = 1;
    QueueMap queues{{0, {&fence, 1}}};
    queues[0].submitted(UploadChunkMask{0x7}, true);
    std::vector<UploadRingChunk> chunks{
        {nullptr, storage[0], 1024, 1024, 0, 1},
        {nullptr, storage[1], 1024, 1024, 2, 0},
        {nullptr, storage[2], 1024, 1024, 3, 0},
    };
    unsigned index = 99;
    const auto recycled = reserve_existing_upload_chunk(chunks, 0, 512, queues, index);
    expect_true(name, recycled.mapped == storage[1] && recycled.generation == 3 && index == 1,
                "the first recyclable chunk (index 1) to be recycled, skipping the held chunk 0");
    expect_u64(name, chunks[0].generation, 0, "the held chunk 0 to stay at generation 0");
    expect_u64(name, chunks[2].generation, 3, "the later chunk 2 to stay at generation 3");
    // The same preference holds in the snapshot pool, with base 32 queue indices.
    unsigned char snap_storage[2][1024];
    std::vector<UploadRingChunk> snapshots{
        {nullptr, snap_storage[0], 1024, 1024, 4, 0},
        {nullptr, snap_storage[1], 1024, 1024, 5, 0},
    };
    QueueMap snap_queues{{0, {&fence, 1}}};
    snap_queues[0].submitted(UploadChunkMask{1} << snapshot_chunk_base, true);
    const auto snap_recycled =
        reserve_existing_upload_chunk(snapshots, snapshot_chunk_base, 512, snap_queues, index);
    expect_true(name, snap_recycled.mapped == snap_storage[0] && snap_recycled.generation == 5 &&
                        index == 0,
                "a snapshot chunk to be recycled at queue index 32, at index 0");
    return true;
}

bool reserve_existing_refuses_when_blocked()
{
    const char* name = "reserve_existing_refuses_when_blocked";
    unsigned char storage[2][1024];
    FakeFence fence;
    QueueMap queues{{0, {&fence, 1}}};
    queues[0].submitted(UploadChunkMask{0x3}, true);
    std::vector<UploadRingChunk> chunks{
        {nullptr, storage[0], 1024, 1024, 0, 1},
        {nullptr, storage[1], 1024, 1024, 0, 0},
    };
    unsigned index = 99;
    expect_true(name, !reserve_existing_upload_chunk(chunks, 0, 512, queues, index).mapped,
                "a held chunk plus an in-flight chunk to refuse");
    expect_u64(name, index, 2, "a refusal to leave the index at the chunk count");
    expect_u64(name, chunks[0].generation, 0, "a refusal to leave chunk 0 at generation 0");
    expect_u64(name, chunks[1].generation, 0, "a refusal to leave chunk 1 at generation 0");
    std::vector<UploadRingChunk> empty;
    expect_true(name, !reserve_existing_upload_chunk(empty, 0, 512, queues, index).mapped,
                "an empty chunk list to refuse");
    expect_u64(name, index, 0, "an empty chunk list to leave the index at 0");
    return true;
}

// ------------------------------------------------------------- numbering

bool snapshot_pool_numbering()
{
    const char* name = "snapshot_pool_numbering";
    expect_u64(name, initial_upload_chunk_bytes, 16ull << 20, "the initial chunk to be 16 MiB");
    expect_u64(name, max_upload_ring_bytes, 256ull << 20, "the ring to be 256 MiB");
    expect_u64(name, max_released_upload_ring_bytes, 512ull << 20, "the released ring to be 512 MiB");
    expect_u64(name, max_snapshot_pool_bytes, 128ull << 20, "the snapshot pool to be 128 MiB");
    expect_u64(name, max_upload_chunks, 32, "the ring to hold 32 chunks");
    expect_u64(name, max_snapshot_chunks, 8, "the snapshot pool to hold 8 chunks");
    expect_u64(name, snapshot_chunk_base, 32, "the snapshot pool to start at index 32");
    expect_u64(name, upload_chunk_bits, 40, "the ring plus snapshot pools to use 40 bits");
    std::array<UploadRingChunk, max_upload_chunks> ring{};
    std::array<UploadRingChunk, max_snapshot_chunks> snapshots{};
    unsigned char ring_storage[32];
    unsigned char snap_storage[8];
    for (unsigned i = 0; i < ring.size(); ++i) ring[i].mapped = ring_storage + i;
    for (unsigned i = 0; i < snapshots.size(); ++i) snapshots[i].mapped = snap_storage + i;
    expect_true(name, &upload_chunk_at(0, ring.data(), snapshots.data()) == &ring[0],
                "index 0 to map to ring chunk 0");
    expect_true(name, &upload_chunk_at(31, ring.data(), snapshots.data()) == &ring[31],
                "index 31 to map to the last ring chunk");
    expect_true(name, &upload_chunk_at(32, ring.data(), snapshots.data()) == &snapshots[0],
                "index 32 to map to snapshot chunk 0");
    expect_true(name, &upload_chunk_at(39, ring.data(), snapshots.data()) == &snapshots[7],
                "index 39 to map to the last snapshot chunk");
    UploadChunkMask recording = 0;
    for (unsigned i = 0; i < snapshots.size(); ++i)
        snapshots[i].hold(recording, snapshot_chunk_base + i);
    expect_u64(name, recording, UploadChunkMask{0xff} << 32,
               "holds of snapshot indices 32..39 to set bits 32..39");
    for (unsigned i = 0; i < snapshots.size(); ++i)
        expect_u64(name, snapshots[i].recordings, 1, "each snapshot chunk to be held once");
    expect_u64(name, ring[0].recordings, 0, "no ring chunk to be held by snapshot holds");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"queue_unsignaled_sticky", queue_unsignaled_sticky},
    {"queue_completed_zero_null_fence", queue_completed_zero_null_fence},
    {"queue_completed_max_target", queue_completed_max_target},
    {"queue_completed_bounds", queue_completed_bounds},
    {"queue_signaled_value_and_mask", queue_signaled_value_and_mask},
    {"hold_duplicate_no_double_count", hold_duplicate_no_double_count},
    {"discard_clears_both_pools", discard_clears_both_pools},
    {"release_and_resubmit_split", release_and_resubmit_split},
    {"release_snapshot_boundary", release_snapshot_boundary},
    {"totals_note_reserved", totals_note_reserved},
    {"totals_note_refusal_budget", totals_note_refusal_budget},
    {"totals_report", totals_report},
    {"reserve_exact_capacity", reserve_exact_capacity},
    {"reserve_overflow_safe", reserve_overflow_safe},
    {"reuse_blocks_on_recordings", reuse_blocks_on_recordings},
    {"reuse_blocks_on_incomplete_queue", reuse_blocks_on_incomplete_queue},
    {"reuse_success_bumps_generation", reuse_success_bumps_generation},
    {"reserve_existing_prefers_tail", reserve_existing_prefers_tail},
    {"reserve_existing_recycles_first_completed", reserve_existing_recycles_first_completed},
    {"reserve_existing_refuses_when_blocked", reserve_existing_refuses_when_blocked},
    {"snapshot_pool_numbering", snapshot_pool_numbering},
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
        std::fprintf(stderr, "FAIL: usage: upload_reservation_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: upload_reservation_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: upload_reservation_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: upload_reservation_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
