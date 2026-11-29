// X2W_D3D12_INLINE_DESCRIPTORS=1 (docs/startup-runtime.md#d3d12-inline-descriptors): retirement once the title copies
// descriptors itself.
//   startup_inline_retire <warp|hardware> <on|control>
// on: X2W_D3D12_INLINE_DESCRIPTORS=1; control: unset. Both with X2W_D3D12_RELEASE_RETIRED=1 and X2W_D3D12_BUDGET=1.
// The title's own descriptor copy is a plain 32-byte memcpy in title descriptor memory (no slot 24 call), so no slot
// count sees it. With the switch a released texture is freed once its release fences pass, even while descriptors still
// name it; such a stale descriptor must then resolve to a null binding, never to another texture. In the control the
// live descriptor slot keeps the texture until it is overwritten, and a hand copy is not counted.
#include "startup_stubs/resource_budget.h"

#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <deque>
#include <vector>

using Microsoft::WRL::ComPtr;

extern "C" __declspec(dllimport) HRESULT WINAPI D3D12XboxCreateDevice(IUnknown*, const void*, REFIID, void**);
extern "C" __declspec(dllimport) BOOL x2w_d3d12_budget_snapshot(x2w_budget::Snapshot*, SIZE_T);
extern "C" __declspec(dllimport) BOOL x2w_d3d12_token_texture(const void* token, void** wrapper, void** texture);

namespace {
using namespace x2w_budget;

constexpr UINT side = 64;
constexpr DWORD wait_ms = 10000;
constexpr int settle_limit = 200;
constexpr std::size_t token_bytes = 32;
constexpr std::uint32_t view_token_magic = 0x56573258;  // "X2WV", d3d12_capture.inl

template<class Result = HRESULT, class... Args>
Result invoke(IUnknown* object, unsigned slot, Args... args)
{
    using Call = Result (WINAPI*)(IUnknown*, Args...);
    return reinterpret_cast<Call>((*reinterpret_cast<void***>(object))[slot])(object, args...);
}

template<class T>
ComPtr<T> desktop_object(IUnknown* guest, ID3D12Device* device, IUnknown* object)
{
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

bool require(HRESULT hr, const char* stage)
{
    if (FAILED(hr)) std::printf("FAIL: %s hr=0x%08lx\n", stage, static_cast<unsigned long>(hr));
    return SUCCEEDED(hr);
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

struct Res {
    ComPtr<IUnknown> guest;
    UINT64 bytes = 0;
    bool released = false;
    bool freed = false;
};

struct GuestQueue {
    ComPtr<IUnknown> queue, done;
    ComPtr<ID3D12Fence> done_real;
    UINT64 value = 0;
};

struct Context {
    IUnknown* guest;
    ID3D12Device* device;
    HANDLE event = nullptr;
    Snapshot base{};
    std::deque<Res> pool;
    GuestQueue direct, gated;
    ComPtr<IUnknown> drain_allocator, drain_list;
    ComPtr<IUnknown> heap;
    UINT64 heap_cpu = 0;
    UINT increment = 0;
    D3D12_RESOURCE_DESC desc{};
    UINT64 texture_bytes = 0;

    bool make_queue(GuestQueue& q)
    {
        const D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0};
        if (!require(invoke(guest, 8, &qd, &__uuidof(ID3D12CommandQueue), q.queue.GetAddressOf()), "queue") ||
            !require(invoke(guest, 36, UINT64{0}, D3D12_FENCE_FLAG_NONE, &__uuidof(ID3D12Fence), q.done.GetAddressOf()), "fence"))
            return false;
        q.done_real = desktop_object<ID3D12Fence>(guest, device, q.done.Get());
        return q.done_real != nullptr;
    }
    bool sync(GuestQueue& q)
    {
        if (!require(invoke(q.queue.Get(), 14, q.done.Get(), ++q.value), "queue signal")) return false;
        if (q.done_real->GetCompletedValue() >= q.value) return true;
        if (SUCCEEDED(q.done_real->SetEventOnCompletion(q.value, event)) && WaitForSingleObject(event, wait_ms) == WAIT_OBJECT_0)
            return true;
        std::puts("FAIL: guest queue timed out");
        return false;
    }
    bool make_drain_list()
    {
        const unsigned list_desc[] = {static_cast<unsigned>(D3D12_COMMAND_LIST_TYPE_DIRECT), 2, 1, 0};
        return require(invoke(guest, 9, D3D12_COMMAND_LIST_TYPE_DIRECT, &__uuidof(ID3D12CommandAllocator),
                              drain_allocator.GetAddressOf()), "allocator") &&
               require(invoke(guest, 73, list_desc, drain_allocator.Get(), nullptr, &__uuidof(ID3D12GraphicsCommandList),
                              drain_list.GetAddressOf()), "command list") &&
               require(invoke(drain_list.Get(), 139, drain_allocator.Get(), nullptr), "list reset") &&
               require(invoke(drain_list.Get(), 9), "list close");
    }
    // A submission runs the retire drain.
    void drain_once()
    {
        IUnknown* lists[] = {drain_list.Get()};
        invoke<void>(direct.queue.Get(), 10, 1u, lists);
    }
    Res& make_texture(const char* name)
    {
        const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d = desc;
        Res& r = pool.emplace_back();
        r.bytes = texture_bytes;
        if (!require(invoke(guest, 127, &props, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, nullptr, nullptr, 0u,
                            nullptr, &__uuidof(ID3D12Resource), r.guest.GetAddressOf()), name))
            throw 4;
        return r;
    }
    UINT64 slot(UINT index) const { return heap_cpu + std::uint64_t{index} * increment; }
    void view(IUnknown* resource, UINT index)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        invoke<void>(guest, 18, resource, &srv, slot(index));
    }
    // The title's own copy: the token bytes only, no device call.
    void hand_copy(UINT from, UINT to) const
    {
        std::memcpy(reinterpret_cast<void*>(slot(to)), reinterpret_cast<const void*>(slot(from)), token_bytes);
    }
    // What a draw binds for the descriptor at `index`: the wrapper the token names and the desktop texture (or null).
    bool binds(UINT index, const void* want_wrapper, bool want_texture, const char* what) const
    {
        std::uint32_t word = 0;
        std::memcpy(&word, reinterpret_cast<const void*>(slot(index)), sizeof(word));
        void* wrapper = nullptr;
        void* texture = nullptr;
        if (word != view_token_magic || !x2w_d3d12_token_texture(reinterpret_cast<const void*>(slot(index)), &wrapper, &texture)) {
            std::printf("FAIL: %s: slot %u holds no known view token\n", what, index);
            return false;
        }
        if (wrapper == want_wrapper && (texture != nullptr) == want_texture) return true;
        std::printf("FAIL: %s: token names wrapper %p (expected %p), binds %s (expected %s)\n", what, wrapper, want_wrapper,
                    texture ? "a texture" : "null", want_texture ? "a texture" : "null");
        return false;
    }
    bool expect(const char* stage, const char* fail) const
    {
        Snapshot now{};
        if (!x2w_d3d12_budget_snapshot(&now, sizeof(now))) return false;
        UINT64 live_n = base.live[texture].objects, ret_n = base.retained[texture].objects;
        for (const Res& r : pool) {
            if (!r.released) ++live_n;
            else if (!r.freed) ++ret_n;
        }
        const auto& got_live = now.live[texture];
        const auto& got_ret = now.retained[texture];
        if (got_live.objects == live_n && got_ret.objects == ret_n) return true;
        std::printf("FAIL: %s\n  stage '%s' live=%llu expected=%llu retained=%llu expected=%llu\n", fail, stage,
                    got_live.objects, live_n, got_ret.objects, ret_n);
        return false;
    }
    bool stays(const char* stage, const char* fail)
    {
        drain_once();
        return sync(direct) && expect(stage, fail);
    }
    bool settle(const char* stage, const char* fail)
    {
        for (int i = 0; i < settle_limit; ++i) {
            drain_once();
            Snapshot now{};
            if (!x2w_d3d12_budget_snapshot(&now, sizeof(now))) return false;
            UINT64 ret_n = base.retained[texture].objects;
            for (const Res& r : pool) ret_n += r.released && !r.freed;
            if (now.retained[texture].objects == ret_n) break;
        }
        return expect(stage, fail);
    }
};

// 1: a texture with a live descriptor and a hand copy of it, then released.
bool case1_stale_copy(Context& c, bool on, const void*& old_wrapper)
{
    Res& t = c.make_texture("T1");
    old_wrapper = t.guest.Get();
    c.view(t.guest.Get(), 0);
    c.hand_copy(0, 1);
    if (!c.binds(0, old_wrapper, true, "case 1: original before Release") ||
        !c.binds(1, old_wrapper, true, "case 1: hand copy before Release"))
        return false;
    t.guest.Reset();
    t.released = true;
    if (on) {
        t.freed = true;
        if (!c.settle("T1 released, descriptors still name it", "T1 not freed at its fences with inline descriptors"))
            return false;
        return c.binds(0, old_wrapper, false, "case 1: original after the free") &&
               c.binds(1, old_wrapper, false, "case 1: hand copy after the free");
    }
    for (int i = 0; i < 8; ++i)
        if (!c.stays("T1 with a live slot", "T1 freed while its slot was live (control)")) return false;
    if (!c.binds(1, old_wrapper, true, "case 1: hand copy while the slot holds T1 (control)")) return false;
    c.view(nullptr, 0);  // overwrite the counted slot; the hand copy is not counted
    t.freed = true;
    return c.settle("T1 after its slot was overwritten", "T1 not freed after overwrite (control)") &&
           c.binds(1, old_wrapper, false, "case 1: hand copy after the free (control)");
}

// 2: new textures never take the freed texture's wrapper address, and the stale copy keeps naming the dead one.
bool case2_no_reuse(Context& c, const void* old_wrapper)
{
    for (int i = 0; i < 64; ++i) {
        Res& t = c.make_texture("T2");
        if (t.guest.Get() == old_wrapper) {
            std::puts("FAIL: case 2: a new texture reused the freed texture's wrapper address");
            return false;
        }
    }
    return c.binds(1, old_wrapper, false, "case 2: hand copy after 64 new textures");
}

// 3: release behind a closed gate: nothing is freed before the release fences pass.
bool case3_fences(Context& c, bool on)
{
    Res& t = c.make_texture("T3");
    const void* wrapper = t.guest.Get();
    c.view(t.guest.Get(), 2);
    c.hand_copy(2, 3);
    ComPtr<IUnknown> gate;
    if (!require(invoke(c.guest, 36, UINT64{0}, D3D12_FENCE_FLAG_NONE, &__uuidof(ID3D12Fence), gate.GetAddressOf()), "gate") ||
        !require(invoke(c.gated.queue.Get(), 17, gate.Get(), UINT64{1}), "gate wait"))
        return false;
    t.guest.Reset();
    t.released = true;
    for (int i = 0; i < 8; ++i)
        if (!c.stays("T3 behind a closed gate", "T3 freed before its release fences passed")) return false;
    if (!c.binds(3, wrapper, true, "case 3: hand copy before the gate opens")) return false;
    if (!require(invoke(gate.Get(), 10, UINT64{1}), "signal gate") || !c.sync(c.gated)) return false;
    if (!on) {
        for (int i = 0; i < 8; ++i)
            if (!c.stays("T3 after its fences, slot live", "T3 freed while its slot was live (control)")) return false;
        c.view(nullptr, 2);
    }
    t.freed = true;
    return c.settle("T3 after its release fences", "T3 not freed after its fences") &&
           c.binds(3, wrapper, false, "case 3: hand copy after the free");
}

// 4: a live texture with a hand copy is never freed.
bool case4_live(Context& c)
{
    Res& t = c.make_texture("T4");
    c.view(t.guest.Get(), 4);
    c.hand_copy(4, 5);
    for (int i = 0; i < 8; ++i)
        if (!c.stays("T4 live", "a live texture left the budget")) return false;
    return c.binds(5, t.guest.Get(), true, "case 4: hand copy of a live texture");
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3 || (std::strcmp(argv[1], "warp") && std::strcmp(argv[1], "hardware")) ||
        (std::strcmp(argv[2], "on") && std::strcmp(argv[2], "control")))
        return 2;
    const bool on = std::strcmp(argv[2], "on") == 0;
    char value[2]{};
    const bool switch_on = GetEnvironmentVariableA("X2W_D3D12_INLINE_DESCRIPTORS", value, sizeof(value)) == 1 && value[0] == '1';
    if (switch_on != on) return 2;
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 3;
    const auto adapter = pick_adapter(factory.Get(), std::strcmp(argv[1], "warp") == 0);
    if (!adapter) return 77;
    ComPtr<IUnknown> guest;
    ComPtr<ID3D12Device> device;
    std::array<unsigned char, 64> parameters{};
    if (!require(D3D12XboxCreateDevice(adapter.Get(), parameters.data(), __uuidof(ID3D12Device),
                                      reinterpret_cast<void**>(guest.GetAddressOf())), "Xbox device") ||
        !require(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "desktop device"))
        return 3;
    DXGI_ADAPTER_DESC1 adapter_desc{};
    adapter->GetDesc1(&adapter_desc);
    std::printf("adapter=%ls inline_descriptors=%s\n", adapter_desc.Description, on ? "on" : "off");

    Context c{guest.Get(), device.Get()};
    try {
        c.desc = {D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, side, side, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0},
                  D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
        c.texture_bytes = device->GetResourceAllocationInfo(0, 1, &c.desc).SizeInBytes;
        c.increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        c.event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!c.event || c.increment < token_bytes || !c.make_queue(c.direct) || !c.make_queue(c.gated) || !c.make_drain_list())
            return 4;
        const struct {
            D3D12_DESCRIPTOR_HEAP_DESC desc;
            UINT64 backing, bytes;
        } request{{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE}, 0, 0};
        if (!require(invoke(guest.Get(), 14, &request, &__uuidof(ID3D12DescriptorHeap), c.heap.GetAddressOf()), "heap"))
            return 4;
        c.heap_cpu = invoke<UINT64>(c.heap.Get(), 9);
        if (!x2w_d3d12_budget_snapshot(&c.base, sizeof(c.base))) {
            std::puts("FAIL: no budget snapshot (X2W_D3D12_BUDGET=1 and X2W_D3D12_RELEASE_RETIRED=1 required)");
            return 4;
        }
        const void* old_wrapper = nullptr;
        if (!case1_stale_copy(c, on, old_wrapper)) return 5;
        std::puts(on ? "1 released texture freed at its fences; original and hand copy bind null"
                     : "1 control: live slot holds the texture, freed after overwrite; hand copy then binds null");
        if (!case2_no_reuse(c, old_wrapper)) return 5;
        std::puts("2 64 new textures: no reuse of the freed wrapper address; hand copy still binds null");
        if (!case3_fences(c, on)) return 5;
        std::puts("3 nothing freed before the release fences pass");
        if (!case4_live(c)) return 5;
        std::puts("4 live texture with a hand copy stays");
    } catch (int code) {
        return code;
    }
    if (FAILED(device->GetDeviceRemovedReason())) return 4;
    std::puts(on ? "inline retirement checks passed" : "control: slot-count retirement checks passed");
    return 0;
}
