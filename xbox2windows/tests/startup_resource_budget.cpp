#include "startup_stubs/resource_budget.h"
#include "startup_stubs/upload_reservation.h"

#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <vector>

using Microsoft::WRL::ComPtr;
extern "C" __declspec(dllimport) HRESULT WINAPI D3D12XboxCreateDevice(IUnknown*, const void*, REFIID, void**);
extern "C" __declspec(dllimport) BOOL x2w_d3d12_budget_snapshot(x2w_budget::Snapshot*, SIZE_T);
extern "C" __declspec(dllimport) HRESULT x2w_budget_mesh86_upload_for_test(ID3D12Device*, ID3D12Resource**);

namespace {
using namespace x2w_budget;
constexpr UINT64 page = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;

template<class Result = HRESULT, class... Args>
Result invoke(IUnknown* object, unsigned slot, Args... args)
{
    using Call = Result (WINAPI*)(IUnknown*, Args...);
    return reinterpret_cast<Call>((*reinterpret_cast<void***>(object))[slot])(object, args...);
}

template<class T>
ComPtr<T> desktop_object(IUnknown* guest, ID3D12Device* device, IUnknown* object)
{
    // Same temporary private-data bridge as the slot 148 fixture. Clear it before releasing the wrapper.
    constexpr GUID key{0x0e34d52f, 0xd5a5, 0x4790, {0x91, 0xd4, 0x11, 0xa6, 0x7c, 0xbc, 0x2b, 0xc1}};
    ComPtr<T> output;
    if (FAILED(invoke(guest, 5, &key, object))) return output;
    ComPtr<IUnknown> reference;
    UINT bytes = sizeof(IUnknown*);
    const HRESULT hr = device->GetPrivateData(key, &bytes, reference.GetAddressOf());
    invoke(guest, 5, &key, static_cast<IUnknown*>(nullptr));
    if (SUCCEEDED(hr)) reference.As(&output);
    return output;
}

D3D12_RESOURCE_DESC buffer_desc(UINT64 bytes)
{
    return {D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
            D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
}

bool require(HRESULT hr, const char* stage)
{
    if (FAILED(hr)) std::printf("FAIL: %s hr=0x%08lx\n", stage, static_cast<unsigned long>(hr));
    return SUCCEEDED(hr);
}

bool snap(Snapshot& counts)
{
    if (x2w_d3d12_budget_snapshot(&counts, sizeof(counts))) return true;
    std::puts("FAIL: budget snapshot unavailable");
    return false;
}

bool same(Counts a, Counts b) { return a.bytes == b.bytes && a.objects == b.objects; }
bool same_tally(UploadTally a, UploadTally b) { return a.bytes == b.bytes && a.objects == b.objects; }

bool matches(const Snapshot& expected, const Snapshot& actual, const char* stage)
{
    bool pass = expected.unmeasured == actual.unmeasured;
    if (!pass) std::printf("FAIL: %s unmeasured=%llu expected=%llu\n", stage, actual.unmeasured, expected.unmeasured);
    for (unsigned i = 0; i < category_count; ++i) {
        if (!same(expected.live[i], actual.live[i]) || !same(expected.retained[i], actual.retained[i])) {
            const auto a = actual.live[i], b = expected.live[i], c = actual.retained[i], d = expected.retained[i];
            std::printf("FAIL: %s %s live=%llu/%llu expected=%llu/%llu retained=%llu/%llu expected=%llu/%llu\n",
                        stage, names[i], a.bytes, a.objects, b.bytes, b.objects, c.bytes, c.objects, d.bytes, d.objects);
            pass = false;
        }
    }
    for (unsigned i = 0; i < upload_creator_count; ++i) {
        if (!same_tally(expected.upload_live[i], actual.upload_live[i]) ||
            !same_tally(expected.upload_retained[i], actual.upload_retained[i])) {
            const auto a = actual.upload_live[i], b = expected.upload_live[i];
            const auto c = actual.upload_retained[i], d = expected.upload_retained[i];
            std::printf("FAIL: %s %s live=%llu/%llu expected=%llu/%llu retained=%llu/%llu expected=%llu/%llu\n",
                        stage, upload_creator_names[i], a.bytes, a.objects, b.bytes, b.objects, c.bytes, c.objects,
                        d.bytes, d.objects);
            pass = false;
        }
    }
    const auto live_ok = upload_parts_match(UploadTally{actual.live[upload].bytes, actual.live[upload].objects},
                                            actual.upload_live);
    const auto retained_ok = upload_parts_match(
        UploadTally{actual.retained[upload].bytes, actual.retained[upload].objects}, actual.upload_retained);
    if (!live_ok || !retained_ok) {
        std::printf("FAIL: %s upload columns do not add up to upload\n", stage);
        pass = false;
    }
    return pass;
}

ComPtr<IDXGIAdapter1> pick_adapter(IDXGIFactory4* factory, bool warp)
{
    ComPtr<IDXGIAdapter1> adapter;
    if (warp) {
        factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter));
        return adapter;
    }
    wchar_t name[128]{};
    GetEnvironmentVariableW(L"XBOX2WINDOWS_ADAPTER", name, static_cast<DWORD>(std::size(name)));
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; ++i, adapter.Reset()) {
        DXGI_ADAPTER_DESC1 desc{};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
            (!name[0] || std::wcsstr(desc.Description, name)) &&
            SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr)))
            return adapter;
    }
    return nullptr;
}

int check(IUnknown* guest, ID3D12Device* device, ID3D12InfoQueue* debug, bool control)
{
    constexpr auto allocation_size = [](ID3D12Device* d, const D3D12_RESOURCE_DESC& desc) {
        return d->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
    };
    Snapshot baseline{};
    if (!snap(baseline)) return 4;
    Snapshot active = baseline, retired = baseline;
    const auto measure = [&](Category category, UINT64 bytes, bool guest_owned = true,
                             UploadCreator creator = upload_other) {
        active.live[category].bytes += bytes;
        ++active.live[category].objects;
        if (category == upload) {
            active.upload_live[creator].bytes += bytes;
            ++active.upload_live[creator].objects;
        }
        if (guest_owned) {
            retired.retained[category].bytes += bytes;
            ++retired.retained[category].objects;
            if (category == upload) {
                retired.upload_retained[creator].bytes += bytes;
                ++retired.upload_retained[creator].objects;
            }
        }
    };
    const auto resource_bytes = [&](IUnknown* child) {
        const auto native = desktop_object<ID3D12Resource>(guest, device, child);
        return native ? allocation_size(device, native->GetDesc()) : UINT64{0};
    };

    const D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
    const D3D12_HEAP_PROPERTIES readback_heap{D3D12_HEAP_TYPE_READBACK};
    const auto b = buffer_desc(8192);
    const D3D12_RESOURCE_DESC t{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 32, 16, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM,
        {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
    const GUID& resource_iid = __uuidof(ID3D12Resource);
    ComPtr<IUnknown> committed_texture, committed_buffer, readback_buffer;
    if (!require(invoke(guest, 127, &default_heap, D3D12_HEAP_FLAG_NONE, &t, D3D12_RESOURCE_STATE_COMMON,
                        nullptr, nullptr, 0u, nullptr, &resource_iid, committed_texture.GetAddressOf()), "slot 127 texture")
        || !require(invoke(guest, 27, &default_heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COMMON,
                           nullptr, &resource_iid, committed_buffer.GetAddressOf()), "slot 27 buffer")
        || !require(invoke(guest, 27, &readback_heap, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_COPY_DEST,
                           nullptr, &resource_iid, readback_buffer.GetAddressOf()), "slot 27 readback")) return 4;
    measure(texture, resource_bytes(committed_texture.Get()));
    const auto buffer_bytes = resource_bytes(committed_buffer.Get());
    measure(buffer, buffer_bytes);
    measure(readback, resource_bytes(readback_buffer.Get()));

    // Two buffers share one real heap. A second real heap supports the placed-texture case on tier 1 too.
    const auto make_heap = [&](UINT64 bytes, D3D12_HEAP_FLAGS flags, ComPtr<IUnknown>& out) {
        const D3D12_HEAP_DESC desc{bytes, default_heap, 0, flags};
        if (!require(invoke(guest, 28, &desc, &__uuidof(ID3D12Heap), out.GetAddressOf()), "slot 28 heap")) return false;
        const auto native = desktop_object<ID3D12Heap>(guest, device, out.Get());
        if (!native) return false;
        measure(heap, native->GetDesc().SizeInBytes);
        return true;
    };
    const auto place = [&](IUnknown* owner, UINT64 offset, const D3D12_RESOURCE_DESC& desc, ComPtr<IUnknown>& out) {
        if (!require(invoke(guest, 29, owner, offset, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                            &resource_iid, out.GetAddressOf()), "slot 29 placement")) return false;
        const auto bytes = resource_bytes(out.Get());
        if (!bytes) return false;
        measure(placed, bytes);
        return true;
    };
    ComPtr<IUnknown> buffer_heap, texture_heap, first, second, placed_texture;
    if (!make_heap(2 * page, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, buffer_heap)
        || !make_heap(page, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, texture_heap)
        || !place(buffer_heap.Get(), 0, b, first) || !place(buffer_heap.Get(), page, b, second)
        || !place(texture_heap.Get(), 0, t, placed_texture)) return 4;

    // The unaligned offset forces the documented slot 133 committed backing on both adapters.
    auto* memory = static_cast<char*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(page), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!memory) return 4;
    ComPtr<IUnknown> copied_buffer, copied_texture;
    if (!require(invoke(guest, 133, memory + 16, &b, D3D12_RESOURCE_STATE_COMMON, nullptr, &resource_iid,
                        copied_buffer.GetAddressOf()), "slot 133 buffer")
        || !require(invoke(guest, 133, memory, &t, D3D12_RESOURCE_STATE_COMMON, nullptr, &resource_iid,
                           copied_texture.GetAddressOf()), "slot 133 texture")) return 4;
    measure(buffer, resource_bytes(copied_buffer.Get()));
    measure(texture, resource_bytes(copied_texture.Get()));

    ComPtr<IUnknown> mapped_first, mapped_second;
    D3D12_FEATURE_DATA_EXISTING_HEAPS existing{};
    if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, &existing, sizeof(existing))) && existing.Supported) {
        // Keep this range until exit because the shim caches its opened heap.
        auto* mapped = static_cast<char*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(2 * page),
                                                      MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!mapped) return 4;
        ComPtr<ID3D12Device3> device3;
        ComPtr<ID3D12Heap> probe;
        if (!require(device->QueryInterface(IID_PPV_ARGS(&device3)), "existing heap device")
            || !require(device3->OpenExistingHeapFromAddress(mapped, IID_PPV_ARGS(&probe)), "existing heap probe")) return 4;
        const auto bytes = probe->GetDesc().SizeInBytes;
        probe.Reset();
        const auto place_mapped = [&](char* address, ComPtr<IUnknown>& out) {
            if (!require(invoke(guest, 133, address, &b, D3D12_RESOURCE_STATE_COMMON, nullptr, &resource_iid,
                                out.GetAddressOf()), "slot 133 mapped placement")) return false;
            const auto native = desktop_object<ID3D12Resource>(guest, device, out.Get());
            if (!native || !(native->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER)) {
                std::puts("FAIL: slot 133 fell back on an existing heap");
                return false;
            }
            measure(placed, allocation_size(device, native->GetDesc()));
            return true;
        };
        if (!place_mapped(mapped, mapped_first) || !place_mapped(mapped + page, mapped_second)) return 4;
        measure(heap, bytes);
        std::printf("slot 133 shared mapped heap bytes=%llu\n", bytes);
    } else {
        std::puts("slot 133 mapped-heap subcase unavailable: D3D12_FEATURE_EXISTING_HEAPS");
    }

    const D3D12_COMMAND_QUEUE_DESC q{};
    const auto type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<IUnknown> queue, allocator, next_allocator, list, fence;
    if (!require(invoke(guest, 8, &q, &__uuidof(ID3D12CommandQueue), queue.GetAddressOf()), "queue")
        || !require(invoke(guest, 9, type, &__uuidof(ID3D12CommandAllocator), allocator.GetAddressOf()), "allocator")
        || !require(invoke(guest, 9, type, &__uuidof(ID3D12CommandAllocator), next_allocator.GetAddressOf()),
                    "next allocator")
        || !require(invoke(guest, 73, &type, allocator.Get(), nullptr, &__uuidof(ID3D12GraphicsCommandList),
                           list.GetAddressOf()), "list")
        || !require(invoke(guest, 36, UINT64{0}, D3D12_FENCE_FLAG_NONE, &__uuidof(ID3D12Fence), fence.GetAddressOf()), "fence")
        || !require(invoke(list.Get(), 139, allocator.Get(), nullptr), "list reset")) return 4;
    auto* a = invoke<char*>(list.Get(), 148, UINT64{0x280}, UINT64{0x10});
    auto* c = invoke<char*>(list.Get(), 148, UINT64{0x40}, UINT64{0x10});
    if (!a || !c || a == c) return 4;
    a[0] = 1;
    c[0] = 2;
    measure(upload, allocation_size(device, buffer_desc(page)), false, upload_slot148);

    Snapshot actual{};
    if (!snap(actual) || !matches(active, actual, "allocated")) return 5;
    for (unsigned i = 0; i < category_count; ++i) {
        const auto bytes = active.live[i].bytes - baseline.live[i].bytes;
        const auto objects = active.live[i].objects - baseline.live[i].objects;
        if (!bytes || !objects) return 5;
        std::printf("allocated %s bytes=%llu objects=%llu\n", names[i], bytes, objects);
    }
    for (unsigned i = 0; i < upload_creator_count; ++i) {
        const auto bytes = active.upload_live[i].bytes - baseline.upload_live[i].bytes;
        const auto objects = active.upload_live[i].objects - baseline.upload_live[i].objects;
        if (bytes || objects)
            std::printf("allocated %s bytes=%llu objects=%llu\n", upload_creator_names[i], bytes, objects);
    }

    if (!require(invoke(list.Get(), 9), "list close")) return 4;
    IUnknown* lists[] = {list.Get()};
    invoke<void>(queue.Get(), 10, 1u, lists);
    if (!require(invoke(queue.Get(), 14, fence.Get(), UINT64{1}), "queue signal")) return 4;
    const auto real_fence = desktop_object<ID3D12Fence>(guest, device, fence.Get());
    if (!real_fence) return 4;
    HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!done) return 4;
    const bool flushed = SUCCEEDED(real_fence->SetEventOnCompletion(1, done)) &&
        WaitForSingleObject(done, 5000) == WAIT_OBJECT_0 && real_fence->GetCompletedValue() == 1;
    CloseHandle(done);
    // A closed list can be submitted again. Move it to another allocator before retiring its old pages.
    if (!flushed || !require(invoke(list.Get(), 139, next_allocator.Get(), nullptr), "list reset on next allocator")
        || !require(invoke(list.Get(), 9), "replacement list close")
        || !require(invoke(allocator.Get(), 8), "allocator reset after completion")) return 4;

    // Let two child placements keep the heap live after the final guest heap Release.
    buffer_heap.Reset();
    if (!snap(actual)) return 5;
    active.live[upload] = baseline.live[upload];
    active.upload_live[upload_slot148] = baseline.upload_live[upload_slot148];
    if (!matches(active, actual, "allocator reset and shared heap released")) return 5;
    const auto first_bytes = resource_bytes(first.Get());
    first.Reset();
    active.live[placed].bytes -= first_bytes;
    --active.live[placed].objects;
    active.retained[placed].bytes += first_bytes;
    ++active.retained[placed].objects;
    if (!snap(actual) || !matches(active, actual, "second placement keeps shared heap live")) return 5;
    second.Reset();
    placed_texture.Reset();
    texture_heap.Reset();
    copied_buffer.Reset();
    copied_texture.Reset();
    mapped_first.Reset();
    mapped_second.Reset();
    VirtualFree(memory, 0, MEM_RELEASE);
    committed_texture.Reset();
    readback_buffer.Reset();
    if (!control) committed_buffer.Reset();
    if (!snap(actual)) return 5;

    const UINT64 errors = debug ? debug->GetNumStoredMessages() : 0;
    std::printf("debug_errors_or_warnings=%llu\n", errors);
    if (errors || FAILED(device->GetDeviceRemovedReason())) return 4;
    if (control) {
        Snapshot skipped = retired;
        skipped.live[buffer].bytes += buffer_bytes;
        ++skipped.live[buffer].objects;
        skipped.retained[buffer].bytes -= buffer_bytes;
        --skipped.retained[buffer].objects;
        if (!matches(skipped, actual, "control isolation") || same(retired.live[buffer], actual.live[buffer])) return 5;
        matches(retired, actual, "released");
        std::puts("FAIL: inline-control missed Release left buffer above baseline");
        return 6;
    }
    if (!matches(retired, actual, "released")) return 5;
    std::puts("all live categories returned to baseline");
    return 0;
}

bool env_is(const char* name, const char* expected)
{
    char value[16]{};
    const DWORD n = GetEnvironmentVariableA(name, value, sizeof(value));
    return n && n < sizeof(value) && std::strcmp(value, expected) == 0;
}

struct MemoryView {
    D3D12_SHADER_RESOURCE_VIEW_DESC view;
    std::uint64_t address;
};
static_assert(offsetof(MemoryView, address) == 0x28, "slot 70 reads the address at 0x28");
static_assert(0x104 % 12 != 0, "the slot 70 address must not be a whole number of 12-byte elements");

// One object on each upload column. Slot 76 is the column that is not a named creator: it must
// land in upload_other and leave upload_slot27 unchanged.
int check_creators(IUnknown* guest, ID3D12Device* device)
{
    if (!env_is("X2W_D3D12_RENDER", "1") || !env_is("X2W_D3D12_LIST_NOOP", "1") ||
        !env_is("X2W_D3D12_LINEAR_BUFFERS", "copy")) {
        std::puts("FAIL: creators mode needs X2W_D3D12_RENDER=1, X2W_D3D12_LIST_NOOP=1 and X2W_D3D12_LINEAR_BUFFERS=copy");
        return 2;
    }
    constexpr auto allocation_size = [](ID3D12Device* d, const D3D12_RESOURCE_DESC& desc) {
        return d->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
    };
    const auto resource_bytes = [&](IUnknown* child) {
        const auto native = desktop_object<ID3D12Resource>(guest, device, child);
        return native ? allocation_size(device, native->GetDesc()) : UINT64{0};
    };
    Snapshot baseline{};
    if (!snap(baseline)) return 4;
    Snapshot previous = baseline;
    const auto expect_delta = [&](UploadCreator creator, UINT64 bytes, const char* stage) {
        Snapshot now{};
        if (!snap(now)) return false;
        bool pass = now.unmeasured == previous.unmeasured;
        const auto upload_bytes = now.live[upload].bytes - previous.live[upload].bytes;
        const auto upload_objects = now.live[upload].objects - previous.live[upload].objects;
        const auto part_bytes = now.upload_live[creator].bytes - previous.upload_live[creator].bytes;
        const auto part_objects = now.upload_live[creator].objects - previous.upload_live[creator].objects;
        if (upload_bytes != bytes || upload_objects != 1 || part_bytes != bytes || part_objects != 1) pass = false;
        if (!same(now.retained[upload], previous.retained[upload])) pass = false;
        for (unsigned i = 0; i < upload_creator_count; ++i) {
            if (!same_tally(now.upload_retained[i], previous.upload_retained[i])) pass = false;
            if (i != static_cast<unsigned>(creator) && !same_tally(now.upload_live[i], previous.upload_live[i]))
                pass = false;
        }
        if (!upload_parts_match(UploadTally{now.live[upload].bytes, now.live[upload].objects}, now.upload_live) ||
            !upload_parts_match(UploadTally{now.retained[upload].bytes, now.retained[upload].objects},
                               now.upload_retained))
            pass = false;
        if (!pass) {
            std::printf("FAIL: %s %s upload delta=%llu/%llu column delta=%llu/%llu expected bytes=%llu\n", stage,
                        upload_creator_names[creator], upload_bytes, upload_objects, part_bytes, part_objects, bytes);
            return false;
        }
        std::printf("%s %s bytes=%llu objects=1\n", stage, upload_creator_names[creator], bytes);
        previous = now;
        return true;
    };
    const auto expect_same_upload = [&](const char* stage) {
        Snapshot now{};
        if (!snap(now)) return false;
        bool pass = same(now.live[upload], previous.live[upload]) && same(now.retained[upload], previous.retained[upload]);
        for (unsigned i = 0; i < upload_creator_count && pass; ++i)
            pass = same_tally(now.upload_live[i], previous.upload_live[i]) &&
                   same_tally(now.upload_retained[i], previous.upload_retained[i]);
        if (!pass) std::printf("FAIL: %s moved an upload column\n", stage);
        else previous = now;
        return pass;
    };

    const D3D12_HEAP_PROPERTIES upload_heap{D3D12_HEAP_TYPE_UPLOAD};
    const D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
    const GUID& resource_iid = __uuidof(ID3D12Resource);
    const auto slot27 = buffer_desc(4096);
    const auto slot127 = buffer_desc(8192);
    const auto slot76 = buffer_desc(2048);
    ComPtr<IUnknown> created27, created127, created76;
    if (!require(invoke(guest, 27, &upload_heap, D3D12_HEAP_FLAG_NONE, &slot27, D3D12_RESOURCE_STATE_GENERIC_READ,
                        nullptr, &resource_iid, created27.GetAddressOf()), "slot 27 upload")) return 4;
    const UINT64 created27_bytes = resource_bytes(created27.Get());
    if (!expect_delta(upload_slot27, created27_bytes, "slot 27")) return 5;
    if (!require(invoke(guest, 127, &upload_heap, D3D12_HEAP_FLAG_NONE, &slot127, D3D12_RESOURCE_STATE_COMMON,
                        nullptr, nullptr, 0u, nullptr, &resource_iid, created127.GetAddressOf()), "slot 127 upload"))
        return 4;
    if (!expect_delta(upload_slot27, resource_bytes(created127.Get()), "slot 127")) return 5;
    if (!require(invoke(guest, 76, &upload_heap, D3D12_HEAP_FLAG_NONE, &slot76, D3D12_RESOURCE_STATE_GENERIC_READ,
                        nullptr, &resource_iid, created76.GetAddressOf()), "slot 76 upload")) return 4;
    if (!expect_delta(upload_other, resource_bytes(created76.Get()), "slot 76")) return 5;

    struct HeapRequest {
        D3D12_DESCRIPTOR_HEAP_DESC desc;
        std::uint64_t address;
        std::uint64_t bytes;
    } heap_request{{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0}, 0, 0};
    ComPtr<IUnknown> heap;
    if (!require(invoke(guest, 14, &heap_request, &__uuidof(ID3D12DescriptorHeap), heap.GetAddressOf()), "slot 14 heap"))
        return 4;
    const auto cpu = invoke<std::uint64_t>(heap.Get(), 9, static_cast<void*>(nullptr));
    if (!cpu) {
        std::puts("FAIL: descriptor heap CPU handle");
        return 4;
    }
    auto* view_memory = static_cast<unsigned char*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(page),
                                                                 MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!view_memory) return 4;
    const D3D12_RESOURCE_DESC view_desc = buffer_desc(256);
    MemoryView memory_view{};
    memory_view.view.Format = DXGI_FORMAT_UNKNOWN;
    memory_view.view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    memory_view.view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    memory_view.view.Buffer.NumElements = 1;
    memory_view.view.Buffer.StructureByteStride = 12;
    memory_view.address = reinterpret_cast<std::uint64_t>(view_memory) + 0x104;
    invoke(guest, 70, &view_desc, &memory_view, cpu);
    if (!expect_delta(upload_slot70, allocation_size(device, buffer_desc(12)), "slot 70")) return 5;

    const auto type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    const D3D12_COMMAND_QUEUE_DESC queue_desc{};
    ComPtr<IUnknown> queue, allocator, list;
    if (!require(invoke(guest, 8, &queue_desc, &__uuidof(ID3D12CommandQueue), queue.GetAddressOf()), "queue")
        || !require(invoke(guest, 9, type, &__uuidof(ID3D12CommandAllocator), allocator.GetAddressOf()), "allocator")
        || !require(invoke(guest, 73, &type, allocator.Get(), nullptr, &__uuidof(ID3D12GraphicsCommandList),
                           list.GetAddressOf()), "list")
        || !require(invoke(list.Get(), 139, allocator.Get(), nullptr), "list reset")) return 4;
    auto* uploaded = invoke<char*>(list.Get(), 148, UINT64{0x280}, UINT64{0x10});
    if (!uploaded) {
        std::puts("FAIL: slot 148 allocation");
        return 4;
    }
    uploaded[0] = 1;
    if (!expect_delta(upload_slot148, allocation_size(device, buffer_desc(page)), "slot 148")) return 5;

    std::vector<unsigned char> texels(64u * 64u * 4u, 1);
    const D3D12_RESOURCE_DESC texture{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 64, 64, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM,
        {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
    ComPtr<IUnknown> source, dest;
    if (!require(invoke(guest, 133, texels.data(), &texture, D3D12_RESOURCE_STATE_COMMON, nullptr, &resource_iid,
                        source.GetAddressOf()), "slot 133 texture")
        || !require(invoke(guest, 127, &default_heap, D3D12_HEAP_FLAG_NONE, &texture, D3D12_RESOURCE_STATE_COMMON,
                           nullptr, nullptr, 0u, nullptr, &resource_iid, dest.GetAddressOf()), "slot 127 texture"))
        return 4;
    if (!expect_same_upload("textures before the ring")) return 5;
    invoke<void>(list.Get(), 17, dest.Get(), source.Get());
    if (!expect_delta(upload_ring, initial_upload_chunk_bytes, "upload ring")) return 5;

    auto* linear_memory = static_cast<unsigned char*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(page),
                                                                   MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!linear_memory) return 4;
    const auto linear_desc = buffer_desc(256);
    ComPtr<IUnknown> linear;
    if (!require(invoke(guest, 133, linear_memory + 16, &linear_desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                        &resource_iid, linear.GetAddressOf()), "slot 133 linear buffer")) return 4;
    if (!expect_same_upload("linear buffer before submit")) return 5;
    if (!require(invoke(list.Get(), 9), "list close")) return 4;
    IUnknown* lists[] = {list.Get()};
    invoke<void>(queue.Get(), 10, 1u, lists);
    if (!expect_delta(upload_linear, allocation_size(device, buffer_desc(65536)), "linear staging")) return 5;

    ComPtr<ID3D12Resource> mesh_map;
    if (!require(x2w_budget_mesh86_upload_for_test(device, mesh_map.GetAddressOf()), "mesh86 upload")) return 4;
    if (!expect_delta(upload_mesh86, allocation_size(device, buffer_desc(256)), "mesh86 map")) return 5;

    Snapshot done{};
    if (!snap(done)) return 4;
    const std::uint64_t objects[upload_creator_count] = {1, 2, 1, 1, 1, 1, 1};
    static_assert(upload_ring == 0 && upload_slot27 == 1 && upload_slot70 == 2 && upload_slot148 == 3 &&
                      upload_linear == 4 && upload_mesh86 == 5 && upload_other == 6,
                  "creator column order");
    for (unsigned i = 0; i < upload_creator_count; ++i) {
        const auto got = done.upload_live[i].objects - baseline.upload_live[i].objects;
        std::printf("column %s bytes=%llu objects=%llu\n", upload_creator_names[i],
                    done.upload_live[i].bytes - baseline.upload_live[i].bytes, got);
        if (got != objects[i]) {
            std::printf("FAIL: %s objects=%llu expected=%llu\n", upload_creator_names[i], got, objects[i]);
            return 5;
        }
    }
    if (!upload_parts_match(UploadTally{done.live[upload].bytes, done.live[upload].objects}, done.upload_live) ||
        !upload_parts_match(UploadTally{done.retained[upload].bytes, done.retained[upload].objects},
                           done.upload_retained)) {
        std::puts("FAIL: creator columns do not add up to upload");
        return 5;
    }

    // Releasing a guest wrapper moves its desktop allocation to retained. Check the aggregate and
    // its creator column together; matches also proves that every other creator stayed unchanged.
    Snapshot retired27 = done;
    retired27.live[upload].bytes -= created27_bytes;
    --retired27.live[upload].objects;
    retired27.retained[upload].bytes += created27_bytes;
    ++retired27.retained[upload].objects;
    retired27.upload_live[upload_slot27].bytes -= created27_bytes;
    --retired27.upload_live[upload_slot27].objects;
    retired27.upload_retained[upload_slot27].bytes += created27_bytes;
    ++retired27.upload_retained[upload_slot27].objects;
    created27.Reset();
    Snapshot after_retire{};
    if (!snap(after_retire) || !matches(retired27, after_retire, "slot 27 release")) return 5;
    std::printf("slot 27 release moved %llu bytes and one object from live to retained\n", created27_bytes);

    VirtualFree(view_memory, 0, MEM_RELEASE);
    VirtualFree(linear_memory, 0, MEM_RELEASE);
    std::puts("upload creators passed");
    return 0;
}
}

int main(int argc, char** argv)
{
    const bool control = argc == 3 && std::strcmp(argv[2], "inline-control") == 0;
    const bool creators = argc == 3 && std::strcmp(argv[2], "creators") == 0;
    if (argc < 2 || argc > 3 || (std::strcmp(argv[1], "warp") && std::strcmp(argv[1], "hardware"))
        || (argc == 3 && !control && !creators)) return 2;
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 3;
    const auto adapter = pick_adapter(factory.Get(), std::strcmp(argv[1], "warp") == 0);
    if (!adapter) return 77;
    char debug_env[2]{};
    const bool debug_on = GetEnvironmentVariableA("X2W_D3D12_DEBUG", debug_env, sizeof(debug_env)) && debug_env[0] == '1';
    if (debug_on) {
        ComPtr<ID3D12Debug> debug;
        if (FAILED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) return 77;
    }
    ComPtr<IUnknown> guest;
    ComPtr<ID3D12Device> device;
    std::array<unsigned char, 64> parameters{};
    if (!require(D3D12XboxCreateDevice(adapter.Get(), parameters.data(), __uuidof(ID3D12Device),
                                      reinterpret_cast<void**>(guest.GetAddressOf())), "Xbox device")
        || !require(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "desktop device")) return 3;
    ComPtr<ID3D12InfoQueue> debug;
    if (debug_on && FAILED(device.As(&debug))) return 3;
    if (debug) {
        D3D12_MESSAGE_SEVERITY severities[] = {
            D3D12_MESSAGE_SEVERITY_CORRUPTION, D3D12_MESSAGE_SEVERITY_ERROR, D3D12_MESSAGE_SEVERITY_WARNING};
        D3D12_INFO_QUEUE_FILTER filter{};
        filter.AllowList.NumSeverities = static_cast<UINT>(std::size(severities));
        filter.AllowList.pSeverityList = severities;
        if (FAILED(debug->AddStorageFilterEntries(&filter))) return 3;
        debug->ClearStoredMessages();
    }
    DXGI_ADAPTER_DESC1 desc{};
    LARGE_INTEGER version{};
    adapter->GetDesc1(&desc);
    adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version);
    const auto driver = static_cast<UINT64>(version.QuadPart);
    std::printf("adapter=%ls driver=%llu.%llu.%llu.%llu debug_layer=%s\n", desc.Description,
                driver >> 48, (driver >> 32) & 0xffff, (driver >> 16) & 0xffff, driver & 0xffff,
                debug ? "enabled" : "off");
    return creators ? check_creators(guest.Get(), device.Get())
                    : check(guest.Get(), device.Get(), debug.Get(), control);
}
