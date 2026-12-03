#pragma once
#include <d3d12.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>
#include "resource_budget.h"

namespace x2w_upload {
using Microsoft::WRL::ComPtr;
struct Page {
    ComPtr<ID3D12Resource> resource;
    unsigned char* cpu = nullptr;
    UINT64 gpu = 0, size = 0, cursor = 0;
};
struct UploadFailure {
    const char* stage = nullptr;
    HRESULT hr = S_OK;
    UINT64 requested_page = 0;
};
inline HRESULT make_page(ID3D12Device* device, UINT64 bytes, Page& page, UploadFailure* failure = nullptr) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    HRESULT hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&page.resource));
    if (FAILED(hr)) {
        if (failure) *failure = {"CreateCommittedResource", hr, bytes};
        return hr;
    }
    x2w_budget::committed(device, page.resource.Get(), D3D12_HEAP_TYPE_UPLOAD, x2w_budget::upload_slot148);
    D3D12_RANGE no_reads{};
    void* mapped = nullptr;
    hr = page.resource->Map(0, &no_reads, &mapped);
    if (FAILED(hr)) {
        if (failure) *failure = {"Map", hr, bytes};
        return hr;
    }
    page.cpu = static_cast<unsigned char*>(mapped);
    page.gpu = page.resource->GetGPUVirtualAddress();
    page.size = bytes;
    if (!page.cpu || !page.gpu) {
        if (failure) *failure = {page.cpu ? "null GPU address" : "null mapped address", E_FAIL, bytes};
        return E_FAIL;
    }
    return S_OK;
}
// One request the arena answered. `cpu_only` marks a slice of the CPU reserve: writable CPU memory
// with no desktop upload page behind it, so `gpu` stays 0 and every lookup that needs a desktop
// address refuses the range.
struct Allocation {
    uintptr_t cpu = 0;
    UINT64 gpu = 0, bytes = 0;
    ID3D12Resource* resource = nullptr;
    UINT64 offset = 0;
    bool cpu_only = false;
};

// The console builder fills fixed records through the pointer list slot 148 returns and never
// checks it. Creating the desktop upload page behind that pointer can fail when the process is out
// of memory, and a null return then faults on the builder's first store, at the address of the
// record it meant to fill. A request that no page can back is therefore served from this reserve:
// the store lands in zeroed writable memory, the slice carries no desktop address, and every
// consumer that needs one refuses the range instead of writing to a null pointer. The reserve is
// bounded and is created once, while an upload page still succeeds, so it cannot hide an
// out-of-memory run: once it is spent the arena refuses the request as before.
class CpuReserve {
public:
    static constexpr std::uint64_t default_bytes = 4ull << 20;

    CpuReserve() = default;
    CpuReserve(const CpuReserve&) = delete;
    CpuReserve& operator=(const CpuReserve&) = delete;
    ~CpuReserve() { release(); }

    // Slices live until the process exits: a title pointer may still name one.
    void release() noexcept
    {
        AcquireSRWLockExclusive(&lock_);
        if (base_) VirtualFree(base_, 0, MEM_RELEASE);
        base_ = nullptr;
        size_ = used_ = 0;
        ReleaseSRWLockExclusive(&lock_);
    }

    // Asks for the region while memory is still available. Cheap and idempotent.
    void prime() noexcept
    {
        AcquireSRWLockExclusive(&lock_);
        region();
        ReleaseSRWLockExclusive(&lock_);
    }

    // A zeroed, `alignment`-aligned slice, or null once the reserve is spent or cannot be created.
    void* take(std::uint64_t bytes, std::uint64_t alignment) noexcept
    {
        if (!bytes) return nullptr;
        alignment = (std::max)(alignment, UINT64{16});
        AcquireSRWLockExclusive(&lock_);
        void* slice = nullptr;
        if (unsigned char* base = region()) {
            const auto cursor = reinterpret_cast<std::uintptr_t>(base) + used_;
            const std::uint64_t gap = (0 - cursor) & (alignment - 1);
            if (gap <= size_ - used_ && bytes <= size_ - used_ - gap) {
                slice = base + used_ + gap;
                used_ += gap + bytes;
                ++slices_;
            }
        }
        ReleaseSRWLockExclusive(&lock_);
        return slice;
    }

    std::uint64_t size() const noexcept
    {
        AcquireSRWLockShared(&lock_);
        const std::uint64_t size = size_;
        ReleaseSRWLockShared(&lock_);
        return size;
    }
    std::uint64_t used() const noexcept
    {
        AcquireSRWLockShared(&lock_);
        const std::uint64_t used = used_;
        ReleaseSRWLockShared(&lock_);
        return used;
    }
    unsigned slices() const noexcept
    {
        AcquireSRWLockShared(&lock_);
        const unsigned slices = slices_;
        ReleaseSRWLockShared(&lock_);
        return slices;
    }

private:
    // Caller holds the lock. MEM_COMMIT hands back zeroed pages, so a record read before it is
    // written reads zeros rather than another recording's bytes.
    unsigned char* region() noexcept
    {
        if (base_) return base_;
        const std::uint64_t sizes[] = {default_bytes, default_bytes / 16, std::uint64_t{65536}};
        for (const std::uint64_t bytes : sizes) {
            void* base = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!base) continue;
            base_ = static_cast<unsigned char*>(base);
            size_ = bytes;
            break;
        }
        return base_;
    }

    mutable SRWLOCK lock_ = SRWLOCK_INIT;
    unsigned char* base_ = nullptr;
    std::uint64_t size_ = 0, used_ = 0;
    unsigned slices_ = 0;
};

// One reserve per process: an upload page failure in one recording must not spend memory another
// recording may need.
inline CpuReserve& upload_cpu_reserve()
{
    static CpuReserve reserve;
    return reserve;
}

struct Arena {
    // Creates the desktop upload page behind a request. The default asks the device; a source-built
    // fixture replaces it so both outcomes run without a device or an upload heap.
    using PageMaker = HRESULT (*)(ID3D12Device*, UINT64, Page&, UploadFailure*);

    std::vector<std::unique_ptr<Page>> pages;
    std::vector<Allocation> allocations;  // Backed by a page, so `gpu` is a desktop address.
    PageMaker page_maker = &x2w_upload::make_page;

    // The caller must retire all recordings and GPU submissions before releasing their pages.
    void reset() { allocations.clear(); pages.clear(); }

    Allocation range(UINT64 cpu, UINT64 bytes, bool remaining = false) const {
        if (!bytes) return {};
        for (auto it = allocations.rbegin(); it != allocations.rend(); ++it) {
            if (cpu < it->cpu) continue;
            UINT64 offset = cpu - it->cpu;
            if (offset < it->bytes && bytes <= it->bytes - offset)
                return {static_cast<uintptr_t>(cpu), it->gpu + offset, remaining ? it->bytes - offset : bytes, it->resource, it->offset + offset};
        }
        return {};
    }
    UINT64 translate(UINT64 cpu, UINT64 bytes) const {
        return range(cpu, bytes).gpu;
    }
    Allocation allocate(ID3D12Device* device, UINT64 bytes, UINT64 alignment, UploadFailure* failure = nullptr) {
        if (!device || !bytes || !alignment || (alignment & (alignment - 1))) {
            if (failure) *failure = {"invalid request", E_INVALIDARG};
            return {};
        }
        alignment = (std::max)(alignment, UINT64{16});
        if (bytes > UINT64_MAX - alignment) {
            if (failure) *failure = {"size overflow", E_INVALIDARG};
            return {};
        }
        auto take = [&](Page& page) -> Allocation {
            const auto base = reinterpret_cast<uintptr_t>(page.cpu);
            const UINT64 mask = alignment - 1;
            if ((base ^ page.gpu) & mask) return {};
            const UINT64 gap = (0 - (base + page.cursor)) & mask;
            if (gap > page.size - page.cursor) return {};
            const UINT64 offset = page.cursor + gap;
            if (bytes > page.size - offset) return {};
            Allocation result{base + offset, page.gpu + offset, bytes, page.resource.Get(), offset};
            allocations.push_back(result);
            page.cursor = offset + bytes;
            return result;
        };
        if (!pages.empty()) {
            Allocation a = take(*pages.back());
            if (a.cpu) return a;
        }
        auto page = std::make_unique<Page>();
        const auto page_bytes = (std::max)(UINT64{65536}, bytes + alignment - 1);
        const HRESULT created = page_maker(device, page_bytes, *page, failure);
        if (SUCCEEDED(created) && page->cpu) {
            pages.push_back(std::move(page));
            Allocation a = take(*pages.back());
            if (a.cpu) {
                upload_cpu_reserve().prime();
                return a;
            }
            pages.pop_back();
            if (failure) *failure = {"new page alignment", E_FAIL, page_bytes};
        } else if (failure && !failure->stage) {
            *failure = {"page has no CPU mapping", created, page_bytes};
        }
        // No page backs this request. Serve it from the CPU reserve rather than return null, which
        // a title that stores through the pointer, like the console builder, would fault on. The
        // slice has no desktop address, so a later GPU use of the range is refused.
        return from_reserve(bytes, alignment);
    }

    // A zeroed, `alignment`-aligned slice with no desktop page behind it, or an empty allocation.
    Allocation from_reserve(UINT64 bytes, UINT64 alignment) {
        void* cpu = upload_cpu_reserve().take(bytes, alignment);
        if (!cpu) return {};
        return {reinterpret_cast<uintptr_t>(cpu), 0, bytes, nullptr, 0, true};
    }
};
}
