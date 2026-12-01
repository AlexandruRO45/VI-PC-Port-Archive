// X2W_D3D12_TABLE_LOCK=1 gives the resource, placement and heap tables their own lock: the lookups that read only
// them (resource_info, memory_srv_destination, resolve_title_table, placed_buffer_range) take it instead of note_lock
// (docs/startup-runtime.md#d3d12-table-lock). The fixture-only export x2w_d3d12_table_lock_probe runs them while it
// holds note_lock exclusive.
//
//   startup_table_lock <warp|hardware> [control]
//     (X2W_D3D12_TABLE_LOCK=1 X2W_D3D12_PERMISSIVE=1 X2W_D3D12_RENDER=1; control: without X2W_D3D12_TABLE_LOCK)
//
// 1. Held: the lookups for a committed texture and a shader-visible heap return while note_lock is held. The
//    control (switch off) must see them wait for it; that is the only expectation that differs.
// 2. Results: the texture is known, a handle in the heap is a valid destination and one past the heap is not, the
//    heap's GPU start resolves to a table, and the heap's descriptor memory is no placed buffer. A slot 133 placed
//    buffer (created in part 4) is found at its address and at its last byte, and no longer after its final Release.
// 3. Writers race readers: four threads repeat the lookups while this thread creates 16 heaps and 64 textures; every
//    one of them is found afterwards. A smoke test: a writer that skipped table_lock passed it five times out of five.
// 4. Writers take table_lock: while x2w_d3d12_table_lock_hold holds it shared for 2 s, each of the four table
//    writers waits for it, one hold each: a heap creation (note_heap), a slot 76 texture (note_resource), a slot 133
//    placed buffer (publish_placed_buffer) and that buffer's final Release (retire_placement). The control must see
//    each return at once (without the switch a writer takes no table_lock).
#include <windows.h>

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

struct TableLockProbe {
    BOOL held_done, resource_known, destination_valid, table_resolved, placed_owner;
    UINT initial_state;
};
extern "C" __declspec(dllimport) HRESULT WINAPI D3D12XboxCreateDevice(IUnknown*, const void*, REFIID, void**);
extern "C" __declspec(dllimport) void x2w_d3d12_table_lock_probe(void*, void*, unsigned long long, unsigned long long,
                                                                  unsigned, TableLockProbe*);
extern "C" __declspec(dllimport) void x2w_d3d12_table_lock_hold(HANDLE, unsigned);

namespace {

constexpr unsigned hold_ms = 10000;  // far longer than the lookups take; the control waits this long once
constexpr unsigned writer_hold_ms = 2000, writer_waited_ms = 1000;  // a heap creation takes well under 1 s

template<class Result = HRESULT, class... Args>
Result invoke(IUnknown* object, unsigned slot, Args... args)
{
    using Call = Result (WINAPI*)(IUnknown*, Args...);
    return reinterpret_cast<Call>((*reinterpret_cast<void***>(object))[slot])(object, args...);
}

int failures;

void expect(bool ok, const char* what)
{
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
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

struct Heap {
    ComPtr<IUnknown> object;
    UINT64 cpu, gpu;
};

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2 || argc > 3 || (std::strcmp(argv[1], "warp") && std::strcmp(argv[1], "hardware")) ||
        (argc == 3 && std::strcmp(argv[2], "control")))
        return 2;
    const bool control = argc == 3;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    char switch_value[4]{};
    const bool switch_on = GetEnvironmentVariableA("X2W_D3D12_TABLE_LOCK", switch_value, sizeof(switch_value)) == 1 &&
                           switch_value[0] == '1';
    if (switch_on == control) {
        std::puts(control ? "FAIL: the control must run without X2W_D3D12_TABLE_LOCK"
                          : "FAIL: X2W_D3D12_TABLE_LOCK=1 is not set");
        return 2;
    }

    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 3;
    const auto adapter = pick_adapter(factory.Get(), std::strcmp(argv[1], "warp") == 0);
    if (!adapter) return 77;
    DXGI_ADAPTER_DESC1 adapter_desc{};
    if (SUCCEEDED(adapter->GetDesc1(&adapter_desc))) std::printf("adapter=%ls\n", adapter_desc.Description);
    ComPtr<IUnknown> guest;
    std::array<unsigned char, 64> parameters{};
    if (FAILED(D3D12XboxCreateDevice(adapter.Get(), parameters.data(), __uuidof(ID3D12Device),
                                     reinterpret_cast<void**>(guest.GetAddressOf()))))
        return 3;
    const UINT stride = invoke<UINT>(guest.Get(), 15, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    const auto make_heap = [&](Heap& heap) {
        const struct {
            D3D12_DESCRIPTOR_HEAP_DESC desc;
            UINT64 backing, bytes;
        } desc{{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE}, 0, 0};
        if (FAILED(invoke(guest.Get(), 14, &desc, &__uuidof(ID3D12DescriptorHeap), heap.object.GetAddressOf())))
            return false;
        heap.cpu = invoke<UINT64>(heap.object.Get(), 9);
        heap.gpu = invoke<UINT64>(heap.object.Get(), 10);
        return heap.cpu != 0;
    };
    D3D12_HEAP_PROPERTIES default_heap{};
    default_heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC texture_desc{};
    texture_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    texture_desc.Width = texture_desc.Height = 16;
    texture_desc.DepthOrArraySize = texture_desc.MipLevels = 1;
    texture_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    texture_desc.SampleDesc.Count = 1;
    const IID resource_iid = __uuidof(ID3D12Resource);
    // Slot 76: the console CreateCommittedResource, which records the resource (slot 27 forwards to the desktop).
    const auto make_texture = [&](ComPtr<IUnknown>& texture) {
        return SUCCEEDED(invoke(guest.Get(), 76, &default_heap, D3D12_HEAP_FLAG_NONE, &texture_desc,
                                D3D12_RESOURCE_STATE_COMMON, static_cast<const D3D12_CLEAR_VALUE*>(nullptr),
                                &resource_iid, reinterpret_cast<void**>(texture.GetAddressOf())));
    };

    Heap heap;
    ComPtr<IUnknown> texture;
    if (!make_heap(heap) || !make_texture(texture)) return 3;
    const auto probe = [&](void* resource, UINT64 cpu, UINT64 gpu, unsigned hold) {
        TableLockProbe p{};
        x2w_d3d12_table_lock_probe(guest.Get(), resource, cpu, gpu, hold, &p);
        return p;
    };

    // Generic desktop buffers must be recorded without entering title placement, and forgotten on final Release.
    D3D12_RESOURCE_DESC generic_desc{};
    generic_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    generic_desc.Width = 65536;
    generic_desc.Height = generic_desc.DepthOrArraySize = generic_desc.MipLevels = 1;
    generic_desc.SampleDesc.Count = 1;
    generic_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_HEAP_DESC generic_heap_desc{65536, default_heap, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
    ComPtr<IUnknown> generic_heap;
    if (FAILED(invoke(guest.Get(), 28, &generic_heap_desc, &__uuidof(ID3D12Heap), generic_heap.GetAddressOf()))) return 3;
    for (unsigned slot : {27u, 29u, 30u}) {
        ComPtr<IUnknown> buffer;
        HRESULT hr = slot == 27
            ? invoke(guest.Get(), 27, &default_heap, D3D12_HEAP_FLAG_NONE, &generic_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                     static_cast<const D3D12_CLEAR_VALUE*>(nullptr), &resource_iid, buffer.GetAddressOf())
            : slot == 29
            ? invoke(guest.Get(), 29, generic_heap.Get(), UINT64{0}, &generic_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                     static_cast<const D3D12_CLEAR_VALUE*>(nullptr), &resource_iid, buffer.GetAddressOf())
            : invoke(guest.Get(), 30, &generic_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                     static_cast<const D3D12_CLEAR_VALUE*>(nullptr), &resource_iid, buffer.GetAddressOf());
        if (FAILED(hr) && slot == 30) {
            std::printf("SKIP: reserved buffer unavailable (0x%08lx)\n", static_cast<unsigned long>(hr));
            continue;
        }
        if (FAILED(hr) || !buffer) { expect(false, "generic buffer creation failed"); continue; }
        void* const identity = buffer.Get();
        const UINT64 va = invoke<UINT64>(buffer.Get(), 11);
        expect(va != 0, "generic buffer has no GPU address");
        const TableLockProbe buffer_info = probe(identity, va, 0, 0);
        expect(buffer_info.resource_known, "generic buffer has no resource record");
        expect(buffer_info.initial_state == D3D12_RESOURCE_STATE_COPY_DEST, "generic buffer creation state was not preserved");
        expect(!probe(identity, va, 0, 0).placed_owner, "desktop buffer was classified as title placement");
        buffer.Reset();
        expect(!probe(identity, va, 0, 0).resource_known, "released generic buffer retains its record");
    }
    expect(!probe(texture.Get(), 0, 0, 0).placed_owner, "texture was classified as title placement");

    // 1 and 2.
    const TableLockProbe held = probe(texture.Get(), heap.cpu + stride, heap.gpu, hold_ms);
    if (control)
        expect(!held.held_done, "control: the table lookups returned while note_lock was held (they must wait)");
    else
        expect(held.held_done, "the table lookups waited for note_lock");
    expect(held.resource_known, "the committed texture has no resource record");
    expect(held.destination_valid, "a handle inside the heap is not a valid destination");
    expect(held.table_resolved, "the heap's GPU start resolves to no table");
    expect(!held.placed_owner, "the heap's descriptor memory was taken for a placed buffer");
    const TableLockProbe outside = probe(nullptr, heap.cpu + 4ull * stride, heap.gpu, 0);
    expect(!outside.destination_valid, "a handle one past the heap is a valid destination");
    expect(!outside.resource_known, "a null resource has a record");

    // 3.
    std::atomic<bool> stop{false};
    std::atomic<long> lookups{0};
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i)
        readers.emplace_back([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                probe(texture.Get(), heap.cpu, heap.gpu, 0);
                lookups.fetch_add(1, std::memory_order_relaxed);
            }
        });
    std::vector<Heap> heaps(16);
    std::vector<ComPtr<IUnknown>> textures(64);
    bool created = true;
    for (std::size_t i = 0; i < textures.size(); ++i) {
        if (i % 4 == 0) created = make_heap(heaps[i / 4]) && created;
        created = make_texture(textures[i]) && created;
    }
    stop = true;
    for (auto& reader : readers) reader.join();
    std::printf("race: %ld lookups during 16 heap and 64 texture creations\n", lookups.load());
    if (!created) return 3;
    int missing_textures = 0, missing_heaps = 0;
    for (auto& t : textures)
        if (!probe(t.Get(), 0, 0, 0).resource_known) ++missing_textures;
    for (auto& h : heaps) {
        const TableLockProbe p = probe(nullptr, h.cpu, h.gpu, 0);
        if (!p.destination_valid || !p.table_resolved) ++missing_heaps;
    }
    std::printf("missing after the race: %d textures, %d heaps\n", missing_textures, missing_heaps);
    expect(!missing_textures, "a texture created during the race has no resource record");
    expect(!missing_heaps, "a heap created during the race is not found");

    // 4. Each writer runs while table_lock is held shared for writer_hold_ms; returns its time, or -1 if it failed.
    const auto timed_under_hold = [&](const auto& writer) -> long long {
        const HANDLE held_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!held_event) return -1;
        std::thread holder([&] { x2w_d3d12_table_lock_hold(held_event, writer_hold_ms); });
        WaitForSingleObject(held_event, INFINITE);
        const ULONGLONG start = GetTickCount64();
        const bool done = writer();
        const ULONGLONG ms = GetTickCount64() - start;
        holder.join();
        CloseHandle(held_event);
        return done ? static_cast<long long>(ms) : -1;
    };
    const auto expect_writer = [&](long long ms, const char* name) {
        std::printf("%s while table_lock was held: %lld ms\n", name, ms);
        char what[160];
        if (ms < 0) {
            std::snprintf(what, sizeof(what), "%s failed", name);
            expect(false, what);
        } else if (control) {
            std::snprintf(what, sizeof(what), "control: %s waited for table_lock (it must not take it)", name);
            expect(ms < writer_waited_ms, what);
        } else {
            std::snprintf(what, sizeof(what), "%s did not wait for table_lock", name);
            expect(ms >= writer_waited_ms, what);
        }
    };
    Heap late;
    expect_writer(timed_under_hold([&] { return make_heap(late); }), "a heap creation (note_heap)");
    ComPtr<IUnknown> late_texture;
    expect_writer(timed_under_hold([&] { return make_texture(late_texture); }), "a slot 76 texture (note_resource)");

    // Slot 133, the console CreatePlacedResourceX(address, desc, state, clear, riid, out): a buffer at title memory.
    constexpr UINT64 placed_bytes = 65536;
    void* const title_memory = VirtualAlloc(nullptr, placed_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!title_memory) return 3;
    const auto title_address = reinterpret_cast<UINT64>(title_memory);
    D3D12_RESOURCE_DESC buffer_desc{};
    buffer_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer_desc.Width = placed_bytes;
    buffer_desc.Height = buffer_desc.DepthOrArraySize = buffer_desc.MipLevels = 1;
    buffer_desc.SampleDesc.Count = 1;
    buffer_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<IUnknown> placed;
    expect_writer(timed_under_hold([&] {
        return SUCCEEDED(invoke(guest.Get(), 133, title_memory, &buffer_desc, D3D12_RESOURCE_STATE_COMMON,
                                static_cast<const D3D12_CLEAR_VALUE*>(nullptr), &resource_iid,
                                reinterpret_cast<void**>(placed.GetAddressOf()))) && placed;
    }), "a slot 133 placed buffer (publish_placed_buffer)");
    expect(probe(nullptr, title_address, 0, 0).placed_owner, "the slot 133 placed buffer is not found at its address");
    expect(probe(nullptr, title_address + placed_bytes - 1, 0, 0).placed_owner,
           "the last byte of the slot 133 placed buffer is not found");
    expect_writer(timed_under_hold([&] {
        if (!placed) return false;
        placed.Reset();  // the final Release: retire_placement drops it from the placement index
        return true;
    }), "the placed buffer's final Release (retire_placement)");
    expect(!probe(nullptr, title_address, 0, 0).placed_owner, "the released placed buffer is still found at its address");
    VirtualFree(title_memory, 0, MEM_RELEASE);

    if (failures) return 1;
    std::puts(control ? "PASS (control: the lookups waited for note_lock)" : "PASS");
    return 0;
}
