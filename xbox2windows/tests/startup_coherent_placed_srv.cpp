#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

using u64 = std::uint64_t;
namespace x2w_startup {
template <typename T>
using ComPtr = Microsoft::WRL::ComPtr<T>;
}  // namespace x2w_startup
#include "../src/startup_stubs/coherent_placed_buffer.inl"

namespace {
using Microsoft::WRL::ComPtr;

constexpr UINT64 kPageSize = 64ull * 1024ull;
constexpr UINT64 kBufferSize = 4ull * kPageSize;  // 256 KiB (4 pages)

int fail(const char* msg)
{
    std::fprintf(stderr, "startup_coherent_placed_srv FAIL: %s\n", msg);
    return 1;
}

ComPtr<ID3D12Device> create_device(bool warp)
{
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return nullptr;
    ComPtr<IDXGIAdapter1> adapter;
    if (warp) {
        if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)))) return nullptr;
    } else {
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adapter->GetDesc1(&desc);
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            ComPtr<ID3D12Device> dev;
            if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))))
                return dev;
        }
        return nullptr;
    }
    ComPtr<ID3D12Device> dev;
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev))))
        return nullptr;
    return dev;
}

bool wait_for_fence(ID3D12CommandQueue* queue, ID3D12Fence* fence, HANDLE event_handle, UINT64 value)
{
    if (FAILED(queue->Signal(fence, value))) return false;
    if (fence->GetCompletedValue() < value) {
        if (FAILED(fence->SetEventOnCompletion(value, event_handle))) return false;
        WaitForSingleObject(event_handle, 5000);
    }
    return fence->GetCompletedValue() >= value;
}

}  // namespace

int main(int argc, char** argv)
{
    // The draw and compute callers refresh only with X2W_COHERENT_PLACED_REFRESH=1. The registered
    // tests set it; the switch-off test sets it to 0 and checks that the callers' gate reads off.
    if (argc > 2 && std::strcmp(argv[2], "switch-off") == 0)
        return x2w_coherent_placed::refresh_enabled() ? fail("refresh_enabled() is on with the switch set to 0") : 0;
    if (!x2w_coherent_placed::refresh_enabled())
        return fail("refresh_enabled() is off; the test expects X2W_COHERENT_PLACED_REFRESH=1");
    const bool warp = argc > 1 && std::strcmp(argv[1], "warp") == 0;
    ComPtr<ID3D12Device> picked_device = create_device(warp);
    if (!picked_device) {
        if (!warp) {
            std::fprintf(stderr, "startup_coherent_placed_srv SKIP: no hardware adapter\n");
            return 77;
        }
        return fail("failed to create WARP device");
    }
    ID3D12Device* device = picked_device.Get();

    D3D12_COMMAND_QUEUE_DESC qdesc{};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue_a, queue_b;
    if (FAILED(device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&queue_a))) ||
        FAILED(device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&queue_b))))
        return fail("CreateCommandQueue failed");

    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list))))
        return fail("CreateCommandList failed");

    ComPtr<ID3D12Fence> fence;
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        return fail("CreateFence failed");
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev) return fail("CreateEventW failed");

    // Simulate title memory (256 KiB) + canary guard page after it.
    std::vector<std::uint8_t> title_mem(kBufferSize + kPageSize, 0xCC);
    auto* words0 = reinterpret_cast<std::uint32_t*>(title_mem.data());
    auto* words2 = reinterpret_cast<std::uint32_t*>(title_mem.data() + 2 * kPageSize);
    words0[0] = 0x11223344u;
    words2[0] = 0x55667788u;

    // Create default-heap backing + readback buffer.
    D3D12_HEAP_PROPERTIES def_heap{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_HEAP_PROPERTIES rb_heap{D3D12_HEAP_TYPE_READBACK};
    D3D12_HEAP_PROPERTIES up_heap{D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC buf_desc{};
    buf_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buf_desc.Width = kBufferSize;
    buf_desc.Height = 1;
    buf_desc.DepthOrArraySize = 1;
    buf_desc.MipLevels = 1;
    buf_desc.SampleDesc.Count = 1;
    buf_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ComPtr<ID3D12Resource> backing, readback, upload;
    if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&backing))) ||
        FAILED(device->CreateCommittedResource(&rb_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))) ||
        FAILED(device->CreateCommittedResource(&up_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload))))
        return fail("CreateCommittedResource failed");

    // 1. Copy page 0 and page 2 (two distinct SRV ranges) via upload -> backing, then readback on queue_b after fence.
    void* mapped = nullptr;
    D3D12_RANGE empty_range{0, 0};
    if (FAILED(upload->Map(0, &empty_range, &mapped)) || !mapped) return fail("upload Map failed");
    std::memcpy(mapped, title_mem.data(), kPageSize);
    std::memcpy(static_cast<std::uint8_t*>(mapped) + 2 * kPageSize, title_mem.data() + 2 * kPageSize, kPageSize);
    upload->Unmap(0, nullptr);

    list->CopyBufferRegion(backing.Get(), 0, upload.Get(), 0, kPageSize);
    list->CopyBufferRegion(backing.Get(), 2 * kPageSize, upload.Get(), 2 * kPageSize, kPageSize);
    if (FAILED(list->Close())) return fail("list Close failed");

    ID3D12CommandList* lists[] = {list.Get()};
    queue_a->ExecuteCommandLists(1, lists);
    if (FAILED(queue_a->Signal(fence.Get(), 1))) return fail("queue_a Signal failed");

    // Cross-queue wait on queue_b before readback.
    if (FAILED(queue_b->Wait(fence.Get(), 1))) return fail("queue_b Wait failed");
    if (FAILED(alloc->Reset()) || FAILED(list->Reset(alloc.Get(), nullptr)))
        return fail("Reset failed");
    list->CopyResource(readback.Get(), backing.Get());
    if (FAILED(list->Close())) return fail("readback list Close failed");
    ID3D12CommandList* rb_lists[] = {list.Get()};
    queue_b->ExecuteCommandLists(1, rb_lists);
    if (!wait_for_fence(queue_b.Get(), fence.Get(), ev, 2)) return fail("wait_for_fence failed");

    void* rb_ptr = nullptr;
    D3D12_RANGE full_range{0, kBufferSize};
    if (FAILED(readback->Map(0, &full_range, &rb_ptr)) || !rb_ptr) return fail("readback Map failed");
    const auto* rb_words0 = static_cast<const std::uint32_t*>(rb_ptr);
    const auto* rb_words2 = reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(rb_ptr) + 2 * kPageSize);
    if (rb_words0[0] != 0x11223344u || rb_words2[0] != 0x55667788u) {
        readback->Unmap(0, &empty_range);
        return fail("two distinct SRV ranges did not match expected values");
    }
    readback->Unmap(0, &empty_range);

    // 2. Simulate compute root SRV dirty-page refresh + mixed GPU/CPU write guard.
    words0[1] = 0xAABBCCDDu;
    if (FAILED(upload->Map(0, &empty_range, &mapped)) || !mapped) return fail("upload Map 2 failed");
    std::memcpy(mapped, title_mem.data(), kPageSize);
    upload->Unmap(0, nullptr);
    if (FAILED(alloc->Reset()) || FAILED(list->Reset(alloc.Get(), nullptr))) return fail("Reset 2 failed");
    list->CopyBufferRegion(backing.Get(), 0, upload.Get(), 0, kPageSize);
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = backing.Get();
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    list->ResourceBarrier(1, &b);
    list->CopyResource(readback.Get(), backing.Get());
    if (FAILED(list->Close())) return fail("list Close 2 failed");
    ID3D12CommandList* lists2[] = {list.Get()};
    queue_a->ExecuteCommandLists(1, lists2);
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, 3)) return fail("wait_for_fence 2 failed");

    if (FAILED(readback->Map(0, &full_range, &rb_ptr)) || !rb_ptr) return fail("readback Map 2 failed");
    if (static_cast<const std::uint32_t*>(rb_ptr)[1] != 0xAABBCCDDu) {
        readback->Unmap(0, &empty_range);
        return fail("compute root SRV dirty-page refresh did not propagate");
    }
    readback->Unmap(0, &empty_range);

    // Negative control (provenance): a GPU CopyBufferRegion into a fresh unaliased placed buffer
    // BEFORE the first refresh_range must mark the resource gpu_written so that a subsequent
    // refresh_range refuses (mixed GPU and CPU writes) and leaves the GPU-written bytes untouched.
    ComPtr<ID3D12Resource> gpu_first_backing;
    D3D12_HEAP_PROPERTIES gpu_first_heap{};
    gpu_first_heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    if (FAILED(device->CreateCommittedResource(&gpu_first_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&gpu_first_backing))))
        return fail("create gpu_first_backing failed");

    void* gpu_up_ptr = nullptr;
    if (FAILED(upload->Map(0, &empty_range, &gpu_up_ptr)) || !gpu_up_ptr) return fail("upload Map 3 failed");
    std::memset(gpu_up_ptr, 0, kPageSize);
    static_cast<std::uint32_t*>(gpu_up_ptr)[0] = 0xCAFEBABEu;
    upload->Unmap(0, nullptr);

    if (FAILED(alloc->Reset())) return fail("alloc Reset 3 failed");
    if (FAILED(list->Reset(alloc.Get(), nullptr))) return fail("list Reset 3 failed");
    list->CopyBufferRegion(gpu_first_backing.Get(), 0, upload.Get(), 0, kPageSize);
    x2w_coherent_placed::mark_gpu_written(gpu_first_backing.Get());
    if (FAILED(list->Close())) return fail("list Close 3 failed");
    ID3D12CommandList* lists3[] = {list.Get()};
    queue_a->ExecuteCommandLists(1, lists3);
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, 4)) return fail("wait_for_fence 3 failed");

    if (!x2w_coherent_placed::is_gpu_written(gpu_first_backing.Get()))
        return fail("gpu_first_backing was not marked gpu_written before first refresh_range");

    std::vector<std::uint8_t> stale_title_memory(kBufferSize, 0);
    std::uint32_t stale_word = 0xDEAD0001u;
    std::memcpy(stale_title_memory.data(), &stale_word, sizeof(stale_word));

    if (FAILED(alloc->Reset())) return fail("alloc Reset 4 failed");
    if (FAILED(list->Reset(alloc.Get(), nullptr))) return fail("list Reset 4 failed");
    u64 copied_bytes = 0;
    std::vector<ComPtr<ID3D12Resource>> keepalive;
    if (x2w_coherent_placed::refresh_range(device, list.Get(), gpu_first_backing.Get(),
                                           reinterpret_cast<u64>(stale_title_memory.data()),
                                           kBufferSize, 0, kPageSize, &copied_bytes, keepalive))
        return fail("refresh_range succeeded after GPU CopyBufferRegion (expected mixed GPU/CPU refusal)");
    if (copied_bytes != 0)
        return fail("refresh_range reported non-zero copied_bytes on refused gpu_written resource");

    list->CopyResource(readback.Get(), gpu_first_backing.Get());
    if (FAILED(list->Close())) return fail("list Close 4 failed");
    ID3D12CommandList* lists4[] = {list.Get()};
    queue_a->ExecuteCommandLists(1, lists4);
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, 5)) return fail("wait_for_fence 4 failed");

    if (FAILED(readback->Map(0, &full_range, &rb_ptr)) || !rb_ptr) return fail("readback Map 3 failed");
    if (static_cast<const std::uint32_t*>(rb_ptr)[0] != 0xCAFEBABEu) {
        readback->Unmap(0, &empty_range);
        return fail("GPU-written bytes were overwritten after refused refresh_range");
    }
    readback->Unmap(0, &empty_range);
    x2w_coherent_placed::erase(gpu_first_backing.Get());
    x2w_coherent_placed::discard_list(list.Get());

    auto transition_resource = [](ID3D12GraphicsCommandList* cmd, ID3D12Resource* res,
                                  D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = res;
        barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        barrier.Transition.StateBefore = before;
        barrier.Transition.StateAfter = after;
        cmd->ResourceBarrier(1, &barrier);
    };
    UINT64 next_fence_value = 6;

    // 3. Disjoint page same-list control: [0, 64 KiB) followed by [128 KiB, 128 KiB + 4) on the same list.
    ComPtr<ID3D12Resource> disjoint_backing;
    if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&disjoint_backing))))
        return fail("create disjoint_backing failed");

    std::vector<std::uint8_t> disjoint_title_mem(kBufferSize, 0x11);
    reinterpret_cast<std::uint32_t*>(disjoint_title_mem.data())[0] = 0x10203040u;
    reinterpret_cast<std::uint32_t*>(disjoint_title_mem.data() + 2 * kPageSize)[0] = 0xCAFE1234u;

    if (FAILED(alloc->Reset()) || FAILED(list->Reset(alloc.Get(), nullptr)))
        return fail("Reset 5 failed");
    u64 copied_disjoint_0 = 0;
    u64 copied_disjoint_2 = 0;
    u64 copied_disjoint_2_dup = 0;
    if (!x2w_coherent_placed::refresh_range(device, list.Get(), disjoint_backing.Get(),
                                            reinterpret_cast<u64>(disjoint_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_disjoint_0, keepalive) ||
        copied_disjoint_0 != kPageSize)
        return fail("disjoint same-list first range [0, 64 KiB) did not copy expected page");

    if (!x2w_coherent_placed::refresh_range(device, list.Get(), disjoint_backing.Get(),
                                            reinterpret_cast<u64>(disjoint_title_mem.data()),
                                            kBufferSize, 2 * kPageSize, 4, &copied_disjoint_2, keepalive) ||
        copied_disjoint_2 != kPageSize)
        return fail("disjoint same-list second range [128 KiB, 128 KiB + 4) was skipped or failed");

    if (!x2w_coherent_placed::refresh_range(device, list.Get(), disjoint_backing.Get(),
                                            reinterpret_cast<u64>(disjoint_title_mem.data()),
                                            kBufferSize, 2 * kPageSize, 4, &copied_disjoint_2_dup, keepalive) ||
        copied_disjoint_2_dup != 0)
        return fail("disjoint same-list duplicate range should be deduplicated within same list");

    transition_resource(list.Get(), disjoint_backing.Get(),
                        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyResource(readback.Get(), disjoint_backing.Get());
    if (FAILED(list->Close())) return fail("list Close 5 failed");
    ID3D12CommandList* lists5[] = {list.Get()};
    queue_a->ExecuteCommandLists(1, lists5);
    x2w_coherent_placed::commit_list(queue_a.Get(), list.Get());
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, next_fence_value++))
        return fail("wait_for_fence 5 failed");

    if (FAILED(readback->Map(0, &full_range, &rb_ptr)) || !rb_ptr) return fail("readback Map 4 failed");
    if (static_cast<const std::uint32_t*>(rb_ptr)[0] != 0x10203040u ||
        *reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(rb_ptr) + 2 * kPageSize) != 0xCAFE1234u) {
        readback->Unmap(0, &empty_range);
        return fail("disjoint same-list readback did not observe expected values on page 0 and page 2");
    }
    readback->Unmap(0, &empty_range);
    x2w_coherent_placed::erase(disjoint_backing.Get());
    x2w_coherent_placed::discard_list(list.Get());

    // 4. Failed-allocation and failed-Map retry control.
    ComPtr<ID3D12Resource> retry_backing;
    if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&retry_backing))))
        return fail("create retry_backing failed");

    std::vector<std::uint8_t> retry_title_mem(kBufferSize, 0x22);
    reinterpret_cast<std::uint32_t*>(retry_title_mem.data())[0] = 0xABCD0001u;
    reinterpret_cast<std::uint32_t*>(retry_title_mem.data() + kPageSize)[0] = 0xABCD0002u;

    if (FAILED(alloc->Reset()) || FAILED(list->Reset(alloc.Get(), nullptr)))
        return fail("Reset 6 failed");

    u64 copied_retry = 999;
    x2w_coherent_placed::set_upload_fault_for_test(x2w_coherent_placed::UploadFaultMode::create);
    if (x2w_coherent_placed::refresh_range(device, list.Get(), retry_backing.Get(),
                                           reinterpret_cast<u64>(retry_title_mem.data()),
                                           kBufferSize, 0, kPageSize, &copied_retry, keepalive)) {
        x2w_coherent_placed::set_upload_fault_for_test(x2w_coherent_placed::UploadFaultMode::none);
        return fail("refresh_range succeeded despite simulated upload allocation failure");
    }
    x2w_coherent_placed::set_upload_fault_for_test(x2w_coherent_placed::UploadFaultMode::none);
    if (copied_retry != 0 || x2w_coherent_placed::committed_page_valid(retry_backing.Get(), 0))
        return fail("failed upload allocation mutated copied_bytes or committed page state");

    if (!x2w_coherent_placed::refresh_range(device, list.Get(), retry_backing.Get(),
                                            reinterpret_cast<u64>(retry_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_retry, keepalive) ||
        copied_retry != kPageSize)
        return fail("retry after upload allocation failure did not upload page 0");

    x2w_coherent_placed::set_upload_fault_for_test(x2w_coherent_placed::UploadFaultMode::map);
    if (x2w_coherent_placed::refresh_range(device, list.Get(), retry_backing.Get(),
                                           reinterpret_cast<u64>(retry_title_mem.data()),
                                           kBufferSize, kPageSize, kPageSize, &copied_retry, keepalive)) {
        x2w_coherent_placed::set_upload_fault_for_test(x2w_coherent_placed::UploadFaultMode::none);
        return fail("refresh_range succeeded despite simulated upload Map failure");
    }
    x2w_coherent_placed::set_upload_fault_for_test(x2w_coherent_placed::UploadFaultMode::none);
    if (copied_retry != 0 || x2w_coherent_placed::committed_page_valid(retry_backing.Get(), 1))
        return fail("failed upload Map mutated copied_bytes or committed page state");

    if (!x2w_coherent_placed::refresh_range(device, list.Get(), retry_backing.Get(),
                                            reinterpret_cast<u64>(retry_title_mem.data()),
                                            kBufferSize, kPageSize, kPageSize, &copied_retry, keepalive) ||
        copied_retry != kPageSize)
        return fail("retry after upload Map failure did not upload page 1");

    transition_resource(list.Get(), retry_backing.Get(),
                        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyResource(readback.Get(), retry_backing.Get());
    if (FAILED(list->Close())) return fail("list Close 6 failed");
    ID3D12CommandList* lists6[] = {list.Get()};
    queue_a->ExecuteCommandLists(1, lists6);
    x2w_coherent_placed::commit_list(queue_a.Get(), list.Get());
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, next_fence_value++))
        return fail("wait_for_fence 6 failed");

    if (FAILED(readback->Map(0, &full_range, &rb_ptr)) || !rb_ptr) return fail("readback Map 5 failed");
    if (static_cast<const std::uint32_t*>(rb_ptr)[0] != 0xABCD0001u ||
        *reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(rb_ptr) + kPageSize) != 0xABCD0002u) {
        readback->Unmap(0, &empty_range);
        return fail("failed-allocation/Map retry readback did not observe expected bytes");
    }
    readback->Unmap(0, &empty_range);
    x2w_coherent_placed::erase(retry_backing.Get());
    x2w_coherent_placed::discard_list(list.Get());

    // 5. Unsubmitted / reset-list control (both Reset without submit and concurrent unsubmitted list A before list B).
    ComPtr<ID3D12CommandAllocator> alloc_a, alloc_b;
    ComPtr<ID3D12GraphicsCommandList> list_a, list_b;
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_a))) ||
        FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_b))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_a.Get(), nullptr,
                                         IID_PPV_ARGS(&list_a))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_b.Get(), nullptr,
                                         IID_PPV_ARGS(&list_b))))
        return fail("CreateCommandList for list_a/list_b failed");

    // 5a. list A records upload, then Reset()s without ExecuteCommandLists; list B records and submits.
    ComPtr<ID3D12Resource> reset_backing;
    if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&reset_backing))))
        return fail("create reset_backing failed");

    std::vector<std::uint8_t> reset_title_mem(kBufferSize, 0x33);
    reinterpret_cast<std::uint32_t*>(reset_title_mem.data())[0] = 0x22223333u;

    u64 copied_a = 0;
    if (!x2w_coherent_placed::refresh_range(device, list_a.Get(), reset_backing.Get(),
                                            reinterpret_cast<u64>(reset_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_a, keepalive) ||
        copied_a != kPageSize)
        return fail("list_a refresh_range before reset failed");
    if (x2w_coherent_placed::committed_page_valid(reset_backing.Get(), 0))
        return fail("unsubmitted list_a committed page_valid before ExecuteCommandLists");

    if (FAILED(list_a->Close()) || FAILED(alloc_a->Reset()) || FAILED(list_a->Reset(alloc_a.Get(), nullptr)))
        return fail("list_a Reset failed");
    x2w_coherent_placed::discard_list(list_a.Get());

    u64 copied_b = 0;
    if (!x2w_coherent_placed::refresh_range(device, list_b.Get(), reset_backing.Get(),
                                            reinterpret_cast<u64>(reset_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_b, keepalive) ||
        copied_b != kPageSize)
        return fail("list_b skipped upload after unsubmitted list_a was reset");

    transition_resource(list_b.Get(), reset_backing.Get(),
                        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_b->CopyResource(readback.Get(), reset_backing.Get());
    if (FAILED(list_b->Close())) return fail("list_b Close 1 failed");
    ID3D12CommandList* lists_b1[] = {list_b.Get()};
    queue_a->ExecuteCommandLists(1, lists_b1);
    x2w_coherent_placed::commit_list(queue_a.Get(), list_b.Get());
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, next_fence_value++))
        return fail("wait_for_fence 7 failed");
    if (!x2w_coherent_placed::committed_page_valid(reset_backing.Get(), 0))
        return fail("list_b commit_list did not mark page 0 committed");

    if (FAILED(readback->Map(0, &full_range, &rb_ptr)) || !rb_ptr) return fail("readback Map 6 failed");
    if (static_cast<const std::uint32_t*>(rb_ptr)[0] != 0x22223333u) {
        readback->Unmap(0, &empty_range);
        return fail("reset-list control readback did not observe expected bytes");
    }
    readback->Unmap(0, &empty_range);
    x2w_coherent_placed::erase(reset_backing.Get());
    x2w_coherent_placed::discard_list(list_b.Get());

    // 5b. list A records upload and stays unsubmitted (not reset); list B records and submits before list A.
    ComPtr<ID3D12Resource> unsubmitted_backing;
    if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&unsubmitted_backing))))
        return fail("create unsubmitted_backing failed");

    std::vector<std::uint8_t> unsubmitted_title_mem(kBufferSize, 0x44);
    reinterpret_cast<std::uint32_t*>(unsubmitted_title_mem.data())[0] = 0x44445555u;

    if (FAILED(alloc_b->Reset()) || FAILED(list_b->Reset(alloc_b.Get(), nullptr)))
        return fail("list_b Reset 2 failed");

    u64 copied_a2 = 0;
    if (!x2w_coherent_placed::refresh_range(device, list_a.Get(), unsubmitted_backing.Get(),
                                            reinterpret_cast<u64>(unsubmitted_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_a2, keepalive) ||
        copied_a2 != kPageSize)
        return fail("list_a refresh_range in unsubmitted control failed");
    if (x2w_coherent_placed::committed_page_valid(unsubmitted_backing.Get(), 0))
        return fail("unsubmitted list_a committed page_valid before ExecuteCommandLists (5b)");

    u64 copied_b2 = 0;
    if (!x2w_coherent_placed::refresh_range(device, list_b.Get(), unsubmitted_backing.Get(),
                                            reinterpret_cast<u64>(unsubmitted_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_b2, keepalive) ||
        copied_b2 != kPageSize)
        return fail("list_b skipped upload because of unsubmitted list_a");

    transition_resource(list_b.Get(), unsubmitted_backing.Get(),
                        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_b->CopyResource(readback.Get(), unsubmitted_backing.Get());
    if (FAILED(list_b->Close())) return fail("list_b Close 2 failed");
    ID3D12CommandList* lists_b2[] = {list_b.Get()};
    queue_a->ExecuteCommandLists(1, lists_b2);
    x2w_coherent_placed::commit_list(queue_a.Get(), list_b.Get());
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, next_fence_value++))
        return fail("wait_for_fence 8 failed");

    if (FAILED(readback->Map(0, &full_range, &rb_ptr)) || !rb_ptr) return fail("readback Map 7 failed");
    if (static_cast<const std::uint32_t*>(rb_ptr)[0] != 0x44445555u) {
        readback->Unmap(0, &empty_range);
        return fail("unsubmitted-list control readback did not observe expected bytes");
    }
    readback->Unmap(0, &empty_range);
    if (SUCCEEDED(list_a->Close())) x2w_coherent_placed::discard_list(list_a.Get());
    x2w_coherent_placed::discard_list(list_b.Get());
    x2w_coherent_placed::erase(unsubmitted_backing.Get());

    // 6. Cross-queue clean consumer control (PR #3776 review): a gated clean reader on
    // queue_a records no staged uploads, so commit_lists used to return without tracking
    // its completion; a later dirty refresh on queue_b could then overwrite the backing
    // while the clean consumer was still reading it. The shim must insert the queue wait
    // itself — no manual queue->Wait between the reader and the writer here.
    ComPtr<ID3D12Resource> clean_backing;
    if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &buf_desc,
                                               D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&clean_backing))))
        return fail("create clean_backing failed");

    D3D12_RESOURCE_DESC out_desc = buf_desc;
    out_desc.Width = 256;
    ComPtr<ID3D12Resource> out_a, out_b;
    if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &out_desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&out_a))) ||
        FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &out_desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&out_b))))
        return fail("create gated readback outputs failed");

    std::vector<std::uint8_t> gated_title_mem(kBufferSize, 0x55);
    auto* gated_words = reinterpret_cast<std::uint32_t*>(gated_title_mem.data());
    gated_words[0] = 0x11223344u;

    // Commit the initial value and let queue_a drain it.
    if (FAILED(alloc_a->Reset()) || FAILED(list_a->Reset(alloc_a.Get(), nullptr)))
        return fail("gated: list_a Reset failed");
    u64 copied_gated = 0;
    if (!x2w_coherent_placed::refresh_range(device, list_a.Get(), clean_backing.Get(),
                                            reinterpret_cast<u64>(gated_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_gated, keepalive) ||
        copied_gated != kPageSize)
        return fail("gated: initial refresh_range failed");
    if (FAILED(list_a->Close())) return fail("gated: initial Close failed");
    ID3D12CommandList* gated_lists0[] = {list_a.Get()};
    x2w_coherent_placed::before_submit(queue_a.Get(), {list_a.Get()});
    queue_a->ExecuteCommandLists(1, gated_lists0);
    x2w_coherent_placed::commit_lists(queue_a.Get(), {list_a.Get()});
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, next_fence_value++))
        return fail("gated: initial upload did not complete");

    // Gate queue_a on the GPU, then submit a clean-page reader there (no staged updates).
    ComPtr<ID3D12Fence> gate;
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&gate))))
        return fail("gated: CreateFence failed");
    if (FAILED(queue_a->Wait(gate.Get(), 1))) return fail("gated: queue_a Wait failed");
    if (FAILED(alloc_a->Reset()) || FAILED(list_a->Reset(alloc_a.Get(), nullptr)))
        return fail("gated: list_a Reset 2 failed");
    x2w_coherent_placed::discard_list(list_a.Get());
    if (!x2w_coherent_placed::refresh_range(device, list_a.Get(), clean_backing.Get(),
                                            reinterpret_cast<u64>(gated_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_gated, keepalive) ||
        copied_gated != 0)
        return fail("gated: clean refresh_range should copy nothing");
    transition_resource(list_a.Get(), clean_backing.Get(),
                        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_a->CopyBufferRegion(out_a.Get(), 0, clean_backing.Get(), 0, 4);
    transition_resource(list_a.Get(), clean_backing.Get(),
                        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    if (FAILED(list_a->Close())) return fail("gated: reader Close failed");
    ID3D12CommandList* gated_lists1[] = {list_a.Get()};
    x2w_coherent_placed::before_submit(queue_a.Get(), {list_a.Get()});
    queue_a->ExecuteCommandLists(1, gated_lists1);
    x2w_coherent_placed::commit_lists(queue_a.Get(), {list_a.Get()});

    // Dirty refresh on queue_b while queue_a's clean reader is still gated: no manual
    // queue_b->Wait here; before_submit must order the copy after the reader.
    gated_words[0] = 0x99AABBCCu;
    if (FAILED(alloc_b->Reset()) || FAILED(list_b->Reset(alloc_b.Get(), nullptr)))
        return fail("gated: list_b Reset failed");
    x2w_coherent_placed::discard_list(list_b.Get());
    if (!x2w_coherent_placed::refresh_range(device, list_b.Get(), clean_backing.Get(),
                                            reinterpret_cast<u64>(gated_title_mem.data()),
                                            kBufferSize, 0, kPageSize, &copied_gated, keepalive) ||
        copied_gated != kPageSize)
        return fail("gated: dirty refresh_range on queue_b list failed");
    transition_resource(list_b.Get(), clean_backing.Get(),
                        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_b->CopyBufferRegion(out_b.Get(), 0, clean_backing.Get(), 0, 4);
    transition_resource(list_b.Get(), clean_backing.Get(),
                        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    if (FAILED(list_b->Close())) return fail("gated: writer Close failed");
    ID3D12CommandList* gated_lists2[] = {list_b.Get()};
    x2w_coherent_placed::before_submit(queue_b.Get(), {list_b.Get()});
    queue_b->ExecuteCommandLists(1, gated_lists2);
    x2w_coherent_placed::commit_lists(queue_b.Get(), {list_b.Get()});

    if (FAILED(gate->Signal(1))) return fail("gated: gate Signal failed");
    if (!wait_for_fence(queue_a.Get(), fence.Get(), ev, next_fence_value++))
        return fail("gated: queue_a reader did not complete");
    if (!wait_for_fence(queue_b.Get(), fence.Get(), ev, next_fence_value++))
        return fail("gated: queue_b writer did not complete");

    ComPtr<ID3D12Resource> gate_rb;
    if (FAILED(device->CreateCommittedResource(&rb_heap, D3D12_HEAP_FLAG_NONE, &out_desc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&gate_rb))))
        return fail("gated: create readback failed");
    if (FAILED(alloc_b->Reset()) || FAILED(list_b->Reset(alloc_b.Get(), nullptr)))
        return fail("gated: list_b Reset 2 failed");
    transition_resource(list_b.Get(), out_a.Get(),
                        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition_resource(list_b.Get(), out_b.Get(),
                        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list_b->CopyBufferRegion(gate_rb.Get(), 0, out_a.Get(), 0, 4);
    list_b->CopyBufferRegion(gate_rb.Get(), 4, out_b.Get(), 0, 4);
    if (FAILED(list_b->Close())) return fail("gated: final Close failed");
    ID3D12CommandList* gated_lists3[] = {list_b.Get()};
    queue_b->ExecuteCommandLists(1, gated_lists3);
    if (!wait_for_fence(queue_b.Get(), fence.Get(), ev, next_fence_value++))
        return fail("gated: final readback did not complete");

    D3D12_RANGE gate_range{0, 8};
    if (FAILED(gate_rb->Map(0, &gate_range, &rb_ptr)) || !rb_ptr) return fail("gated: readback Map failed");
    const auto* gate_words = static_cast<const std::uint32_t*>(rb_ptr);
    if (gate_words[0] != 0x11223344u) {
        gate_rb->Unmap(0, &empty_range);
        return fail("gated: dirty refresh overwrote the backing before the clean reader finished");
    }
    if (gate_words[1] != 0x99AABBCCu) {
        gate_rb->Unmap(0, &empty_range);
        return fail("gated: writer readback did not observe the dirty value");
    }
    gate_rb->Unmap(0, &empty_range);
    x2w_coherent_placed::erase(clean_backing.Get());
    x2w_coherent_placed::discard_list(list_a.Get());
    x2w_coherent_placed::discard_list(list_b.Get());

    CloseHandle(ev);
    std::printf("startup_coherent_placed_srv PASS (%s)\n", warp ? "warp" : "hardware");
    return 0;
}
