#pragma once

#include <atomic>
#include <iterator>
#include <unordered_set>

// Coherent persistent backing for unaligned placed buffers (#3640).
// Tracks 64 KiB page hashes in title memory and incrementally copies only dirty
// subranges into the desktop DEFAULT-heap resource via CopyBufferRegion.
// Page updates are staged per command list while recording and committed to
// BackingState only when ExecuteCommandLists submits that list.

namespace x2w_coherent_placed {

constexpr u64 kPageSize = 64u * 1024u;

// X2W_COHERENT_PLACED_REFRESH=1 lets the draw input and compute root SRV paths refresh a
// non-aliased placed buffer through refresh_range. Off by default until the full-run stall seen
// since #3776 is understood: the callers then refuse these buffers as before #3776. Read once;
// GetLastError is preserved because shim callers observe it.
inline bool refresh_enabled()
{
    static const bool on = [] {
        const DWORD saved = GetLastError();
        char value[4]{};
        const bool set = GetEnvironmentVariableA("X2W_COHERENT_PLACED_REFRESH", value, sizeof(value)) &&
                         value[0] == '1';
        SetLastError(saved);
        return set;
    }();
    return on;
}

enum class UploadFaultMode : int {
    none = 0,
    create = 1,
    map = 2,
};

inline std::atomic<int>& upload_fault_mode()
{
    static std::atomic<int> mode{0};
    return mode;
}

inline void set_upload_fault_for_test(UploadFaultMode mode)
{
    upload_fault_mode().store(static_cast<int>(mode), std::memory_order_relaxed);
}

struct PageReader {
    ID3D12CommandQueue* queue = nullptr;
    x2w_startup::ComPtr<ID3D12Fence> fence;
    u64 fence_value = 0;
};

struct BackingState {
    std::mutex lock;
    u64 title_base = 0;
    u64 width = 0;
    std::vector<u64> page_hashes;
    std::vector<std::uint8_t> page_valid;
    // Per page, the last recorded consumer on each queue that read the page. A dirty
    // refresh on another queue waits for these before overwriting the backing.
    std::vector<std::vector<PageReader>> page_readers;
    u64 total_copied_bytes = 0;
    u64 last_copied_bytes = 0;
    u64 refresh_count = 0;
    bool gpu_written = false;
    ID3D12CommandQueue* last_submit_queue = nullptr;
    x2w_startup::ComPtr<ID3D12Fence> last_submit_fence;
    u64 last_submit_fence_value = 0;
};

inline std::mutex& registry_lock()
{
    static std::mutex m;
    return m;
}

inline std::unordered_map<ID3D12Resource*, std::shared_ptr<BackingState>>& registry()
{
    static std::unordered_map<ID3D12Resource*, std::shared_ptr<BackingState>> r;
    return r;
}

inline std::unordered_set<ID3D12Resource*>& gpu_written_set()
{
    static std::unordered_set<ID3D12Resource*> s;
    return s;
}

inline void mark_gpu_written(ID3D12Resource* resource)
{
    if (!resource) return;
    std::lock_guard<std::mutex> guard(registry_lock());
    gpu_written_set().insert(resource);
    auto& reg = registry();
    auto it = reg.find(resource);
    if (it != reg.end()) {
        std::lock_guard<std::mutex> sguard(it->second->lock);
        it->second->gpu_written = true;
    }
}

inline bool is_gpu_written(ID3D12Resource* resource)
{
    if (!resource) return false;
    std::lock_guard<std::mutex> guard(registry_lock());
    if (gpu_written_set().count(resource) != 0) return true;
    auto& reg = registry();
    auto it = reg.find(resource);
    if (it == reg.end()) return false;
    std::lock_guard<std::mutex> sguard(it->second->lock);
    return it->second->gpu_written;
}

inline bool committed_page_valid(ID3D12Resource* resource, std::size_t page)
{
    if (!resource) return false;
    std::shared_ptr<BackingState> state;
    {
        std::lock_guard<std::mutex> guard(registry_lock());
        auto& reg = registry();
        auto it = reg.find(resource);
        if (it == reg.end()) return false;
        state = it->second;
    }
    std::lock_guard<std::mutex> sguard(state->lock);
    return page < state->page_valid.size() && state->page_valid[page] != 0;
}

inline std::mutex& list_cache_lock()
{
    static std::mutex m;
    return m;
}

struct ListSpan {
    ID3D12Resource* resource = nullptr;
    u64 offset = 0;
    u64 bytes = 0;
};

struct PendingResourceUpdate {
    u64 title_base = 0;
    u64 width = 0;
    std::unordered_map<std::size_t, u64> page_hashes;
    u64 copied_bytes = 0;
};

struct ListPending {
    std::vector<ListSpan> spans;
    std::unordered_map<ID3D12Resource*, PendingResourceUpdate> updates;
    std::unordered_set<ID3D12Resource*> referenced_resources;
    // Pages the recording reads through the backing, dirty or already clean. Committed
    // as reader metadata at submit so a later cross-queue dirty refresh waits for them.
    std::unordered_map<ID3D12Resource*, std::vector<std::size_t>> read_pages;
    std::vector<x2w_startup::ComPtr<ID3D12Resource>> uploads;
};

struct QueueFence {
    std::mutex signal_lock;
    x2w_startup::ComPtr<ID3D12Fence> fence;
    u64 next_value = 1;
};

struct SubmittedBatch {
    x2w_startup::ComPtr<ID3D12Fence> fence;
    u64 fence_value = 0;
    std::vector<x2w_startup::ComPtr<ID3D12Resource>> uploads;
};

inline std::unordered_map<ID3D12CommandList*, ListPending>& list_cache()
{
    static std::unordered_map<ID3D12CommandList*, ListPending> c;
    return c;
}

inline std::unordered_map<ID3D12CommandQueue*, std::shared_ptr<QueueFence>>& queue_fences()
{
    static std::unordered_map<ID3D12CommandQueue*, std::shared_ptr<QueueFence>> q;
    return q;
}

inline std::vector<SubmittedBatch>& submitted_batches()
{
    static std::vector<SubmittedBatch> b;
    return b;
}

inline std::vector<x2w_startup::ComPtr<ID3D12Resource>>& retained_uploads()
{
    static std::vector<x2w_startup::ComPtr<ID3D12Resource>> r;
    return r;
}

inline void reap_submitted_uploads_locked()
{
    auto& batches = submitted_batches();
    batches.erase(std::remove_if(batches.begin(), batches.end(), [](const SubmittedBatch& b) {
        return b.fence && b.fence->GetCompletedValue() >= b.fence_value;
    }), batches.end());
}

inline void discard_list(ID3D12CommandList* cmd_list)
{
    if (!cmd_list) return;
    std::lock_guard<std::mutex> guard(list_cache_lock());
    list_cache().erase(cmd_list);
    reap_submitted_uploads_locked();
}

inline void clear_list(ID3D12GraphicsCommandList* cmd_list)
{
    discard_list(cmd_list);
}

inline bool list_already_refreshed(ID3D12CommandList* cmd_list, ID3D12Resource* resource,
                                   u64 offset, u64 bytes)
{
    std::lock_guard<std::mutex> guard(list_cache_lock());
    auto& cache = list_cache();
    auto it = cache.find(cmd_list);
    if (it == cache.end()) return false;
    for (const auto& s : it->second.spans) {
        if (s.resource == resource && s.offset <= offset) {
            const u64 rel = offset - s.offset;
            if (rel < s.bytes && bytes <= s.bytes - rel)
                return true;
        }
    }
    return false;
}

inline void erase(ID3D12Resource* resource)
{
    if (!resource) return;
    {
        std::lock_guard<std::mutex> guard(registry_lock());
        gpu_written_set().erase(resource);
        registry().erase(resource);
    }
    {
        std::lock_guard<std::mutex> lguard(list_cache_lock());
        for (auto& kv : list_cache()) {
            auto& spans = kv.second.spans;
            spans.erase(std::remove_if(spans.begin(), spans.end(), [resource](const ListSpan& s) {
                return s.resource == resource;
            }), spans.end());
            kv.second.updates.erase(resource);
            kv.second.referenced_resources.erase(resource);
            kv.second.read_pages.erase(resource);
        }
    }
}

inline std::shared_ptr<BackingState> get_or_create_state(ID3D12Resource* resource, u64 title_base, u64 width)
{
    std::lock_guard<std::mutex> guard(registry_lock());
    auto& reg = registry();
    auto it = reg.find(resource);
    if (it != reg.end() && it->second->width == width && it->second->title_base == title_base)
        return it->second;
    auto state = std::make_shared<BackingState>();
    state->title_base = title_base;
    state->width = width;
    const std::size_t pages = static_cast<std::size_t>((width + kPageSize - 1) / kPageSize);
    state->page_hashes.assign(pages, 0);
    state->page_valid.assign(pages, 0);
    state->page_readers.assign(pages, {});
    reg[resource] = state;
    return state;
}

inline u64 hash_page(const void* data, std::size_t bytes)
{
    const auto* p = static_cast<const std::uint64_t*>(data);
    const std::size_t words = bytes / sizeof(std::uint64_t);
    u64 h = 14695981039346656037ull;
    for (std::size_t i = 0; i < words; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    const auto* tail = reinterpret_cast<const std::uint8_t*>(p + words);
    const std::size_t rem = bytes % sizeof(std::uint64_t);
    for (std::size_t i = 0; i < rem; ++i) {
        h ^= tail[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline bool refresh_range(ID3D12Device* device, ID3D12GraphicsCommandList* cmd_list,
                          ID3D12Resource* resource, u64 title_base, u64 width,
                          u64 offset, u64 bytes, u64* out_copied_bytes,
                          std::vector<x2w_startup::ComPtr<ID3D12Resource>>& keepalive)
{
    if (out_copied_bytes) *out_copied_bytes = 0;
    if (!device || !cmd_list || !resource || !title_base || offset > width || bytes > width - offset)
        return false;
    if (bytes == 0) return true;
    if (is_gpu_written(resource)) return false;

    ID3D12CommandList* const list_key = cmd_list;
    if (list_already_refreshed(list_key, resource, offset, bytes)) return true;

    std::shared_ptr<BackingState> state = get_or_create_state(resource, title_base, width);

    std::unordered_map<std::size_t, u64> list_pending_hashes;
    {
        std::lock_guard<std::mutex> lguard(list_cache_lock());
        auto& cache = list_cache();
        auto lit = cache.find(list_key);
        if (lit != cache.end()) {
            auto uit = lit->second.updates.find(resource);
            if (uit != lit->second.updates.end() &&
                uit->second.title_base == title_base && uit->second.width == width) {
                list_pending_hashes = uit->second.page_hashes;
            }
        }
    }

    std::vector<std::uint8_t> committed_valid;
    std::vector<u64> committed_hashes;
    {
        std::lock_guard<std::mutex> sguard(state->lock);
        committed_valid = state->page_valid;
        committed_hashes = state->page_hashes;
    }

    const std::size_t first_page = static_cast<std::size_t>(offset / kPageSize);
    const std::size_t last_page = static_cast<std::size_t>((offset + bytes - 1) / kPageSize);

    struct PageUpdate { std::size_t page; u64 hash; };
    struct DirtySpan { u64 start; u64 len; };
    std::vector<PageUpdate> new_updates;
    std::vector<DirtySpan> spans;
    u64 total_dirty = 0;
    bool relied_on_committed = false;

    for (std::size_t p = first_page; p <= last_page; ++p) {
        const u64 p_start = static_cast<u64>(p) * kPageSize;
        const u64 p_end = (std::min)(p_start + kPageSize, width);
        const u64 p_len = p_end - p_start;
        const u64 addr = title_base + p_start;
        const u64 h = hash_page(reinterpret_cast<const void*>(addr), static_cast<std::size_t>(p_len));

        bool has_valid = false;
        u64 known_hash = 0;
        auto pit = list_pending_hashes.find(p);
        if (pit != list_pending_hashes.end()) {
            has_valid = true;
            known_hash = pit->second;
        } else if (p < committed_valid.size() && committed_valid[p]) {
            has_valid = true;
            known_hash = committed_hashes[p];
            if (known_hash == h) relied_on_committed = true;
        }

        if (!has_valid || known_hash != h) {
            new_updates.push_back({p, h});
            total_dirty += p_len;
            if (!spans.empty() && spans.back().start + spans.back().len == p_start) {
                spans.back().len += p_len;
            } else {
                spans.push_back({p_start, p_len});
            }
        }
    }

    if (spans.empty()) {
        std::lock_guard<std::mutex> lguard(list_cache_lock());
        auto& pending = list_cache()[list_key];
        if (pending.spans.size() < 256) pending.spans.push_back({resource, offset, bytes});
        if (relied_on_committed) pending.referenced_resources.insert(resource);
        auto& pages = pending.read_pages[resource];
        for (std::size_t p = first_page; p <= last_page; ++p) pages.push_back(p);
        return true;
    }

    D3D12_HEAP_PROPERTIES upload_heap{};
    upload_heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC upload_desc{};
    upload_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    upload_desc.Width = total_dirty;
    upload_desc.Height = 1;
    upload_desc.DepthOrArraySize = 1;
    upload_desc.MipLevels = 1;
    upload_desc.SampleDesc.Count = 1;
    upload_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    const int fault = upload_fault_mode().load(std::memory_order_relaxed);
    x2w_startup::ComPtr<ID3D12Resource> upload;
    if (fault == static_cast<int>(UploadFaultMode::create) ||
        FAILED(device->CreateCommittedResource(&upload_heap, D3D12_HEAP_FLAG_NONE, &upload_desc,
                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                               IID_PPV_ARGS(upload.GetAddressOf()))))
        return false;

    void* mapped = nullptr;
    D3D12_RANGE read_range{0, 0};
    if (fault == static_cast<int>(UploadFaultMode::map) ||
        FAILED(upload->Map(0, &read_range, &mapped)) || !mapped)
        return false;

    u64 dst_off = 0;
    for (const auto& s : spans) {
        std::memcpy(static_cast<std::uint8_t*>(mapped) + dst_off,
                    reinterpret_cast<const void*>(title_base + s.start),
                    static_cast<std::size_t>(s.len));
        dst_off += s.len;
    }
    upload->Unmap(0, nullptr);

    D3D12_RESOURCE_BARRIER to_copy{};
    to_copy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    to_copy.Transition.pResource = resource;
    to_copy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    to_copy.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
    to_copy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    cmd_list->ResourceBarrier(1, &to_copy);

    dst_off = 0;
    for (const auto& s : spans) {
        cmd_list->CopyBufferRegion(resource, s.start, upload.Get(), dst_off, s.len);
        dst_off += s.len;
    }

    D3D12_RESOURCE_BARRIER to_srv{};
    to_srv.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    to_srv.Transition.pResource = resource;
    to_srv.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    to_srv.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    to_srv.Transition.StateAfter = D3D12_RESOURCE_STATE_COMMON;
    cmd_list->ResourceBarrier(1, &to_srv);

    {
        std::lock_guard<std::mutex> lguard(list_cache_lock());
        auto& pending = list_cache()[list_key];
        if (pending.spans.size() < 256) pending.spans.push_back({resource, offset, bytes});
        auto& res_upd = pending.updates[resource];
        if (res_upd.title_base != title_base || res_upd.width != width) {
            res_upd.title_base = title_base;
            res_upd.width = width;
            res_upd.page_hashes.clear();
            res_upd.copied_bytes = 0;
        }
        for (const auto& u : new_updates) {
            res_upd.page_hashes[u.page] = u.hash;
        }
        res_upd.copied_bytes += total_dirty;
        if (relied_on_committed) pending.referenced_resources.insert(resource);
        auto& pages = pending.read_pages[resource];
        for (std::size_t p = first_page; p <= last_page; ++p) pages.push_back(p);
        pending.uploads.push_back(upload);
    }

    keepalive.push_back(std::move(upload));
    if (out_copied_bytes) *out_copied_bytes = total_dirty;
    return true;
}

inline void before_submit(ID3D12CommandQueue* queue, const std::vector<ID3D12CommandList*>& lists)
{
    if (!queue || lists.empty()) return;

    std::unordered_set<ID3D12Resource*> resources;
    std::unordered_map<ID3D12Resource*, std::vector<std::size_t>> dirty_pages;
    {
        std::lock_guard<std::mutex> lguard(list_cache_lock());
        auto& cache = list_cache();
        for (ID3D12CommandList* cmd_list : lists) {
            auto it = cache.find(cmd_list);
            if (it == cache.end()) continue;
            for (ID3D12Resource* r : it->second.referenced_resources) resources.insert(r);
            for (const auto& kv : it->second.updates) {
                resources.insert(kv.first);
                auto& pages = dirty_pages[kv.first];
                for (const auto& ph : kv.second.page_hashes) pages.push_back(ph.first);
            }
        }
    }
    if (resources.empty()) return;

    struct FenceWait {
        x2w_startup::ComPtr<ID3D12Fence> fence;
        u64 value = 0;
    };
    std::vector<FenceWait> waits;
    auto add_wait = [&waits](ID3D12Fence* fence, u64 value) {
        for (auto& w : waits) {
            if (w.fence.Get() == fence) {
                w.value = (std::max)(w.value, value);
                return;
            }
        }
        waits.push_back({x2w_startup::ComPtr<ID3D12Fence>(fence), value});
    };

    for (ID3D12Resource* resource : resources) {
        std::shared_ptr<BackingState> state;
        {
            std::lock_guard<std::mutex> rguard(registry_lock());
            auto& reg = registry();
            auto rit = reg.find(resource);
            if (rit != reg.end()) state = rit->second;
        }
        if (!state) continue;
        std::lock_guard<std::mutex> sguard(state->lock);
        if (state->last_submit_queue && state->last_submit_queue != queue &&
            state->last_submit_fence &&
            state->last_submit_fence->GetCompletedValue() < state->last_submit_fence_value) {
            add_wait(state->last_submit_fence.Get(), state->last_submit_fence_value);
        }
        // A dirty copy into these pages must not start while a clean consumer on
        // another queue is still reading them from the backing.
        auto dit = dirty_pages.find(resource);
        if (dit != dirty_pages.end()) {
            for (std::size_t page : dit->second) {
                if (page >= state->page_readers.size()) continue;
                for (const auto& reader : state->page_readers[page]) {
                    if (reader.queue == queue || !reader.fence) continue;
                    if (reader.fence->GetCompletedValue() < reader.fence_value)
                        add_wait(reader.fence.Get(), reader.fence_value);
                }
            }
        }
    }

    for (const auto& w : waits) {
        queue->Wait(w.fence.Get(), w.value);
    }
}

inline void commit_lists(ID3D12CommandQueue* queue, const std::vector<ID3D12CommandList*>& lists)
{
    if (lists.empty()) return;

    struct StagedResourceUpdate {
        ID3D12Resource* resource = nullptr;
        PendingResourceUpdate update;
    };
    struct StagedResourceReads {
        ID3D12Resource* resource = nullptr;
        std::vector<std::size_t> pages;
    };
    std::vector<StagedResourceUpdate> staged_updates;
    std::vector<StagedResourceReads> staged_reads;
    std::vector<x2w_startup::ComPtr<ID3D12Resource>> staged_uploads;

    {
        std::lock_guard<std::mutex> lguard(list_cache_lock());
        reap_submitted_uploads_locked();
        auto& cache = list_cache();
        for (ID3D12CommandList* cmd_list : lists) {
            auto it = cache.find(cmd_list);
            if (it == cache.end()) continue;
            for (const auto& kv : it->second.updates) {
                staged_updates.push_back({kv.first, kv.second});
            }
            for (const auto& kv : it->second.read_pages) {
                staged_reads.push_back({kv.first, kv.second});
            }
            for (const auto& up : it->second.uploads) {
                staged_uploads.push_back(up);
            }
        }
    }

    if (staged_updates.empty() && staged_uploads.empty() && staged_reads.empty()) return;

    x2w_startup::ComPtr<ID3D12Fence> submit_fence;
    u64 submit_fence_value = 0;
    if (queue) {
        std::shared_ptr<QueueFence> qf;
        {
            std::lock_guard<std::mutex> lguard(list_cache_lock());
            auto& entry = queue_fences()[queue];
            if (!entry) entry = std::make_shared<QueueFence>();
            qf = entry;
        }
        std::lock_guard<std::mutex> qguard(qf->signal_lock);
        if (!qf->fence) {
            x2w_startup::ComPtr<ID3D12Device> dev;
            if (SUCCEEDED(queue->GetDevice(IID_PPV_ARGS(dev.GetAddressOf())))) {
                dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(qf->fence.GetAddressOf()));
            }
        }
        if (qf->fence && SUCCEEDED(queue->Signal(qf->fence.Get(), qf->next_value))) {
            submit_fence = qf->fence;
            submit_fence_value = qf->next_value++;
        }
    }

    if (!staged_uploads.empty()) {
        std::lock_guard<std::mutex> lguard(list_cache_lock());
        if (submit_fence) {
            submitted_batches().push_back({submit_fence, submit_fence_value, std::move(staged_uploads)});
        } else {
            retained_uploads().insert(retained_uploads().end(),
                                      std::make_move_iterator(staged_uploads.begin()),
                                      std::make_move_iterator(staged_uploads.end()));
        }
    }

    for (const auto& item : staged_updates) {
        std::shared_ptr<BackingState> state;
        {
            std::lock_guard<std::mutex> rguard(registry_lock());
            auto& reg = registry();
            auto rit = reg.find(item.resource);
            if (rit != reg.end() &&
                rit->second->title_base == item.update.title_base &&
                rit->second->width == item.update.width) {
                state = rit->second;
            }
        }
        if (!state) continue;
        std::lock_guard<std::mutex> sguard(state->lock);
        if (state->title_base != item.update.title_base || state->width != item.update.width) continue;
        for (const auto& ph : item.update.page_hashes) {
            if (ph.first < state->page_hashes.size()) {
                state->page_hashes[ph.first] = ph.second;
                state->page_valid[ph.first] = 1;
            }
        }
        state->last_copied_bytes = item.update.copied_bytes;
        state->total_copied_bytes += item.update.copied_bytes;
        ++state->refresh_count;
        state->last_submit_queue = queue;
        state->last_submit_fence = submit_fence;
        state->last_submit_fence_value = submit_fence_value;
    }

    if (submit_fence) {
        // Record this submission as the last reader of each page it touched, per queue.
        // A later submit on the same queue supersedes the earlier reader; readers on
        // other queues stay until that queue's next read of the page.
        for (const auto& item : staged_reads) {
            std::shared_ptr<BackingState> state;
            {
                std::lock_guard<std::mutex> rguard(registry_lock());
                auto& reg = registry();
                auto rit = reg.find(item.resource);
                if (rit != reg.end()) state = rit->second;
            }
            if (!state) continue;
            std::lock_guard<std::mutex> sguard(state->lock);
            for (std::size_t page : item.pages) {
                if (page >= state->page_readers.size()) continue;
                auto& readers = state->page_readers[page];
                bool replaced = false;
                for (auto& reader : readers) {
                    if (reader.queue == queue) {
                        reader.fence = submit_fence;
                        reader.fence_value = submit_fence_value;
                        replaced = true;
                        break;
                    }
                }
                if (!replaced) readers.push_back({queue, submit_fence, submit_fence_value});
            }
        }
    }
}

inline void commit_list(ID3D12CommandQueue* queue, ID3D12CommandList* cmd_list)
{
    if (!cmd_list) return;
    std::vector<ID3D12CommandList*> one{cmd_list};
    commit_lists(queue, one);
}

}  // namespace x2w_coherent_placed
