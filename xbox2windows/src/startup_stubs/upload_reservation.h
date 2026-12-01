#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

struct ID3D12Resource;

inline constexpr std::uint64_t initial_upload_chunk_bytes = 16ull << 20;
inline constexpr std::uint64_t max_upload_ring_bytes = 256ull << 20;
// X2W_D3D12_RING_RELEASE_AT_SUBMIT=1: chunks of the initial size, up to this total.
inline constexpr std::uint64_t max_released_upload_ring_bytes = 512ull << 20;
// Each allocation except possibly the final remainder is at least the initial size.
inline constexpr unsigned max_upload_chunks = max_released_upload_ring_bytes / initial_upload_chunk_bytes;
// Title input snapshots have a pool of their own, built like the ring (chunks reused once no recording can submit them and every
// queue that used them has finished), so draw and texture uploads cannot starve them and they cannot starve the ring. Its chunks
// are numbered after the ring's in the same recording mask: bit snapshot_chunk_base + i is chunk i of the snapshot pool.
inline constexpr std::uint64_t max_snapshot_pool_bytes = 128ull << 20;
inline constexpr unsigned max_snapshot_chunks = max_snapshot_pool_bytes / initial_upload_chunk_bytes;
inline constexpr unsigned snapshot_chunk_base = max_upload_chunks;
inline constexpr unsigned upload_chunk_bits = max_upload_chunks + max_snapshot_chunks;
using UploadChunkMask = std::uint64_t;
static_assert(upload_chunk_bits <= std::numeric_limits<UploadChunkMask>::digits);

template <class Fence>
struct UploadQueue {
    Fence* fence = nullptr;
    std::uint64_t value = 0;
    std::array<std::uint64_t, upload_chunk_bits> last_use{};

    void submitted(UploadChunkMask chunks, bool signaled)
    {
        for (unsigned i = 0; chunks; ++i, chunks >>= 1) {
            if ((chunks & 1) && last_use[i] != UINT64_MAX)
                last_use[i] = signaled ? value : UINT64_MAX;
        }
    }

    bool completed(unsigned index) const
    {
        const auto target = last_use[index];
        if (!target) return true;
        if (target == UINT64_MAX) return false;
        const auto completed = fence->GetCompletedValue();
        return completed != UINT64_MAX && completed >= target;
    }
};

struct UploadRingChunk {
    ID3D12Resource* resource = nullptr;
    unsigned char* mapped = nullptr;
    std::uint64_t capacity = 0;
    std::uint64_t used = 0;
    std::uint64_t generation = 0;
    unsigned recordings = 0;

    void hold(UploadChunkMask& recording, unsigned index)
    {
        const auto bit = UploadChunkMask{1} << index;
        if (!(recording & bit)) {
            recording |= bit;
            ++recordings;
        }
    }
};

// Indices below snapshot_chunk_base belong to the upload ring.
template <class Chunk>
inline Chunk& upload_chunk_at(unsigned index, Chunk* chunks, Chunk* snapshot_chunks)
{
    return index < snapshot_chunk_base ? chunks[index] : snapshot_chunks[index - snapshot_chunk_base];
}
inline void discard_upload_chunks(UploadChunkMask& recording, UploadRingChunk* chunks, UploadRingChunk* snapshot_chunks = nullptr)
{
    for (unsigned i = 0; recording; ++i, recording >>= 1)
        if (recording & 1) --upload_chunk_at(i, chunks, snapshot_chunks).recordings;
}

// X2W_D3D12_RING_RELEASE_AT_SUBMIT=1: the chunks a closed list stopped holding when its submit was fenced, and
// each chunk's generation at that moment. The queue fence keeps those chunks from reuse until the GPU passes it.
struct ReleasedUploadChunks {
    UploadChunkMask chunks = 0;
    std::array<std::uint64_t, upload_chunk_bits> generation{};
};

// Caller holds the lock, after the queue recorded a signalled fence for the recording's chunks.
inline void release_upload_chunks_at_submit(UploadChunkMask& recording, UploadRingChunk* chunks,
                                            ReleasedUploadChunks& released, UploadRingChunk* snapshot_chunks = nullptr)
{
    for (unsigned i = 0; recording; ++i, recording >>= 1) {
        if (!(recording & 1)) continue;
        released.chunks |= UploadChunkMask{1} << i;
        auto& chunk = upload_chunk_at(i, chunks, snapshot_chunks);
        released.generation[i] = chunk.generation;
        --chunk.recordings;
    }
}

// Caller holds the lock. A closed list submitted again before its Reset still reads the bytes it reserved: returns
// the released chunks that were not reused since, which the new submit must fence again, and sets `recycled` to
// those that were.
inline UploadChunkMask resubmitted_upload_chunks(const ReleasedUploadChunks& released, const UploadRingChunk* chunks,
                                                 UploadChunkMask& recycled, const UploadRingChunk* snapshot_chunks = nullptr)
{
    UploadChunkMask intact = 0;
    recycled = 0;
    for (unsigned i = 0; i < upload_chunk_bits; ++i) {
        const auto bit = UploadChunkMask{1} << i;
        if (!(released.chunks & bit)) continue;
        (upload_chunk_at(i, chunks, snapshot_chunks).generation == released.generation[i] ? intact : recycled) |= bit;
    }
    return intact;
}

struct UploadReservation {
    unsigned char* mapped = nullptr;
    std::uint64_t offset = 0;
    ID3D12Resource* resource = nullptr;
    std::uint64_t generation = 0;
};

enum class SnapshotRefusal {
    invalid_size, no_unused_capacity, no_device, create_failed, map_failed, bookkeeping_failed, count
};

// Protected by the allocator lock. Used bytes are the allocated prefixes of all chunks,
// cleared per chunk when it is recycled. Reservations and refusals are cumulative.
struct SnapshotPoolTotals {
    unsigned long long used_bytes = 0, high_water_bytes = 0, reserved_bytes = 0, reservations = 0;
    unsigned long long logged_refusals = 0;
    std::array<unsigned long long, static_cast<unsigned>(SnapshotRefusal::count)> refusals{};

    void note_reserved(std::uint64_t rounded, std::uint64_t recycled = 0)
    {
        used_bytes = used_bytes - recycled + rounded;
        if (used_bytes > high_water_bytes) high_water_bytes = used_bytes;
        reserved_bytes += rounded;
        ++reservations;
    }

    bool note_refusal(SnapshotRefusal reason)
    {
        ++refusals[static_cast<unsigned>(reason)];
        if (reason == SnapshotRefusal::invalid_size || logged_refusals == 8) return false;
        ++logged_refusals;
        return true;
    }

    void report(char* line, std::size_t size, std::size_t chunks) const
    {
        std::snprintf(line, size,
                      "snapshot pool: used %llu bytes, high-water %llu bytes, chunks %zu, reserved %llu bytes in %llu reservations, "
                      "refusals (invalid_size %llu, no_unused_capacity %llu, no_device %llu, create_failed %llu, map_failed %llu, bookkeeping_failed %llu)",
                      used_bytes, high_water_bytes, chunks, reserved_bytes, reservations,
                      refused(SnapshotRefusal::invalid_size), refused(SnapshotRefusal::no_unused_capacity),
                      refused(SnapshotRefusal::no_device), refused(SnapshotRefusal::create_failed),
                      refused(SnapshotRefusal::map_failed), refused(SnapshotRefusal::bookkeeping_failed));
    }

    unsigned long long refused(SnapshotRefusal reason) const
    {
        return refusals[static_cast<unsigned>(reason)];
    }
};

// Caller holds the lock. A successful reservation owns previously unused bytes.
inline UploadReservation reserve_upload_chunk(UploadRingChunk& chunk, std::uint64_t rounded,
                                              SnapshotPoolTotals* totals = nullptr)
{
    if (chunk.used > chunk.capacity || rounded > chunk.capacity - chunk.used) return {};
    const auto start = chunk.used;
    chunk.used += rounded;
    if (totals) totals->note_reserved(rounded);
    return {chunk.mapped + start, start, chunk.resource, chunk.generation};
}

// Called after unused tails have been tried.
template <class Queues>
UploadReservation reuse_upload_chunk(UploadRingChunk& chunk, unsigned index, std::uint64_t rounded, const Queues& queues,
                                     SnapshotPoolTotals* totals = nullptr)
{
    if (rounded > chunk.capacity || chunk.recordings) return {};
    for (const auto& queue : queues)
        if (!queue.second.completed(index)) return {};
    const auto recycled = chunk.used;
    chunk.used = 0;
    ++chunk.generation;
    if (totals) totals->note_reserved(rounded, recycled);
    return reserve_upload_chunk(chunk, rounded);
}

// Prefer existing safe space before allocating another chunk. Caller holds the lock.
template <class Chunks, class Queues>
UploadReservation reserve_existing_upload_chunk(Chunks& chunks, unsigned base, std::uint64_t rounded,
                                                const Queues& queues, unsigned& index,
                                                SnapshotPoolTotals* totals = nullptr)
{
    for (index = 0; index < chunks.size(); ++index) {
        auto reservation = reserve_upload_chunk(chunks[index], rounded, totals);
        if (reservation.mapped) return reservation;
    }
    for (index = 0; index < chunks.size(); ++index) {
        auto reservation = reuse_upload_chunk(chunks[index], base + index, rounded, queues, totals);
        if (reservation.mapped) return reservation;
    }
    return {};
}
