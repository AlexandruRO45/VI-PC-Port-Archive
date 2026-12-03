#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using Microsoft::WRL::ComPtr;

constexpr UINT64 kBufferBytes = 256ull * 1024ull;
constexpr UINT64 kTargetOffset = 64ull * 1024ull;
constexpr UINT64 kTargetBytes = 4ull * 1024ull;

int fail(const char* message)
{
    std::fprintf(stderr, "startup_targeted_readback FAIL: %s\n", message);
    return 1;
}

ComPtr<ID3D12Device> create_device(bool warp)
{
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return nullptr;

    if (warp) {
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)))) return nullptr;
        ComPtr<ID3D12Device> device;
        if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)))) return nullptr;
        return device;
    }

    for (UINT index = 0; factory->EnumAdapters1(index, nullptr) != DXGI_ERROR_NOT_FOUND; ++index) {
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumAdapters1(index, &adapter))) continue;
        DXGI_ADAPTER_DESC1 description{};
        if (FAILED(adapter->GetDesc1(&description))) continue;
        if (description.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        ComPtr<ID3D12Device> device;
        if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)))) return device;
    }
    return nullptr;
}

D3D12_RESOURCE_DESC buffer_description(UINT64 bytes)
{
    D3D12_RESOURCE_DESC description{};
    description.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    description.Width = bytes;
    description.Height = 1;
    description.DepthOrArraySize = 1;
    description.MipLevels = 1;
    description.SampleDesc.Count = 1;
    description.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return description;
}

bool wait_for_fence(ID3D12CommandQueue* queue, ID3D12Fence* fence, HANDLE event_handle, UINT64 value)
{
    if (FAILED(queue->Signal(fence, value))) return false;
    if (fence->GetCompletedValue() < value) {
        if (FAILED(fence->SetEventOnCompletion(value, event_handle))) return false;
        if (WaitForSingleObject(event_handle, 5000) != WAIT_OBJECT_0) return false;
    }
    return fence->GetCompletedValue() >= value;
}

void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    list->ResourceBarrier(1, &barrier);
}

std::uint8_t initial_byte(UINT64 offset)
{
    return static_cast<std::uint8_t>((offset * 37u + 11u) & 0xffu);
}

std::uint8_t written_byte(UINT64 relative)
{
    std::uint32_t value = static_cast<std::uint32_t>(relative) + 0x9e3779b9u;
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    return static_cast<std::uint8_t>(value & 0xffu);
}

bool copy_upload(ID3D12Resource* upload, UINT64 offset, UINT64 bytes, const std::uint8_t* source)
{
    void* mapped = nullptr;
    D3D12_RANGE no_read{0, 0};
    if (FAILED(upload->Map(0, &no_read, &mapped)) || !mapped) return false;
    std::memcpy(static_cast<std::uint8_t*>(mapped) + offset, source, static_cast<std::size_t>(bytes));
    upload->Unmap(0, nullptr);
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    const bool warp = argc > 1 && std::strcmp(argv[1], "warp") == 0;
    const bool wrong_offset_control = argc > 2 && std::strcmp(argv[2], "wrong-offset") == 0;
    ComPtr<ID3D12Device> device = create_device(warp);
    if (!device) {
        if (!warp) {
            std::fprintf(stderr, "startup_targeted_readback SKIP: no hardware adapter\n");
            return 77;
        }
        return fail("failed to create WARP device");
    }

    D3D12_COMMAND_QUEUE_DESC queue_description{};
    queue_description.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    if (FAILED(device->CreateCommandQueue(&queue_description, IID_PPV_ARGS(&queue))) ||
        FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr,
                                         IID_PPV_ARGS(&list))) ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))
        return fail("D3D12 setup failed");

    HANDLE event_handle = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event_handle) return fail("CreateEventW failed");

    const auto full_description = buffer_description(kBufferBytes);
    const auto target_description = buffer_description(kTargetBytes);
    D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_HEAP_PROPERTIES upload_heap{D3D12_HEAP_TYPE_UPLOAD};
    D3D12_HEAP_PROPERTIES readback_heap{D3D12_HEAP_TYPE_READBACK};

    ComPtr<ID3D12Resource> source;
    ComPtr<ID3D12Resource> initial_upload;
    ComPtr<ID3D12Resource> write_upload;
    ComPtr<ID3D12Resource> full_readback;
    ComPtr<ID3D12Resource> target_readback;
    if (FAILED(device->CreateCommittedResource(&default_heap, D3D12_HEAP_FLAG_NONE, &full_description,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&source))) ||
        FAILED(device->CreateCommittedResource(&upload_heap, D3D12_HEAP_FLAG_NONE, &full_description,
                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&initial_upload))) ||
        FAILED(device->CreateCommittedResource(&upload_heap, D3D12_HEAP_FLAG_NONE, &target_description,
                                               D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&write_upload))) ||
        FAILED(device->CreateCommittedResource(&readback_heap, D3D12_HEAP_FLAG_NONE, &full_description,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&full_readback))) ||
        FAILED(device->CreateCommittedResource(&readback_heap, D3D12_HEAP_FLAG_NONE, &target_description,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&target_readback))))
        return fail("CreateCommittedResource failed");

    std::vector<std::uint8_t> expected_initial(static_cast<std::size_t>(kBufferBytes));
    std::vector<std::uint8_t> expected_write(static_cast<std::size_t>(kTargetBytes));
    for (UINT64 offset = 0; offset < kBufferBytes; ++offset) expected_initial[static_cast<std::size_t>(offset)] = initial_byte(offset);
    for (UINT64 offset = 0; offset < kTargetBytes; ++offset) expected_write[static_cast<std::size_t>(offset)] = written_byte(offset);
    if (!copy_upload(initial_upload.Get(), 0, kBufferBytes, expected_initial.data()) ||
        !copy_upload(write_upload.Get(), 0, kTargetBytes, expected_write.data()))
        return fail("upload Map/Unmap failed");

    list->CopyBufferRegion(source.Get(), 0, initial_upload.Get(), 0, kBufferBytes);
    if (FAILED(list->Close())) return fail("initial list Close failed");
    ID3D12CommandList* initial_lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, initial_lists);
    if (!wait_for_fence(queue.Get(), fence.Get(), event_handle, 1)) return fail("initial fence timeout");

    if (FAILED(allocator->Reset()) || FAILED(list->Reset(allocator.Get(), nullptr))) return fail("Reset failed");
    transition(list.Get(), source.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(list.Get(), source.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyBufferRegion(source.Get(), kTargetOffset, write_upload.Get(), 0, kTargetBytes);
    transition(list.Get(), source.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    const UINT64 read_offset = wrong_offset_control ? kTargetOffset + 512 : kTargetOffset;
    list->CopyBufferRegion(target_readback.Get(), 0, source.Get(), read_offset, kTargetBytes);
    list->CopyBufferRegion(full_readback.Get(), 0, source.Get(), 0, kBufferBytes);
    if (FAILED(list->Close())) return fail("targeted list Close failed");
    ID3D12CommandList* targeted_lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, targeted_lists);
    if (!wait_for_fence(queue.Get(), fence.Get(), event_handle, 2)) return fail("targeted fence timeout");

    void* target_mapped = nullptr;
    void* full_mapped = nullptr;
    D3D12_RANGE target_range{0, kTargetBytes};
    D3D12_RANGE full_range{0, kBufferBytes};
    if (FAILED(target_readback->Map(0, &target_range, &target_mapped)) || !target_mapped ||
        FAILED(full_readback->Map(0, &full_range, &full_mapped)) || !full_mapped)
        return fail("readback Map failed");

    bool target_matches = std::memcmp(target_mapped, expected_write.data(), static_cast<std::size_t>(kTargetBytes)) == 0;
    bool target_in_full = true;
    bool neighbours_intact = true;
    const auto* full = static_cast<const std::uint8_t*>(full_mapped);
    for (UINT64 index = 0; index < kTargetBytes; ++index) {
        if (full[kTargetOffset + index] != expected_write[static_cast<std::size_t>(index)]) target_in_full = false;
    }
    for (UINT64 offset = 0; offset < kBufferBytes; ++offset) {
        if (offset >= kTargetOffset && offset < kTargetOffset + kTargetBytes) continue;
        if (full[offset] != initial_byte(offset)) neighbours_intact = false;
    }

    D3D12_RANGE no_read{0, 0};
    target_readback->Unmap(0, &no_read);
    full_readback->Unmap(0, &no_read);
    CloseHandle(event_handle);

    if (wrong_offset_control) {
        if (target_matches || !target_in_full || !neighbours_intact) {
            std::fprintf(stderr, "startup_targeted_readback FAIL: wrong-offset control unexpectedly matched\n");
            return 2;
        }
        std::printf("startup_targeted_readback control PASS: wrong offset rejected; neighbours %s\n",
                    neighbours_intact ? "intact" : "changed");
        return 0;
    }

    if (!target_matches || !target_in_full || !neighbours_intact) {
        std::fprintf(stderr, "startup_targeted_readback FAIL: target=%s in_full=%s neighbours=%s\n",
                     target_matches ? "match" : "mismatch", target_in_full ? "match" : "mismatch",
                     neighbours_intact ? "intact" : "changed");
        return 1;
    }
    std::printf("startup_targeted_readback PASS: %llu bytes after fence; neighbours intact\n",
                static_cast<unsigned long long>(kTargetBytes));
    return 0;
}
