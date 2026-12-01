// Slot 133 placement census by backing (#3676 item b).
//
//   startup_placed_backing_census_check <warp|hardware>
//
// Places one buffer of each backing class through device slot 133 of d3d12_xs.dll and checks
// x2w_d3d12_placed_backing_snapshot: buffers, requested bytes and the UAV-capable share per class.
// The mapped and uncovered buffers sit at offsets that are not multiples of 64 KiB, so a census that
// tested the offset first would count them as unaligned and fail here. X2W_D3D12_CAP_EXISTING_HEAP=1
// is set for the capped class; X2W_D3D12_LINEAR_BUFFERS is cleared, so copied-at-submit stays 0.
// create-failed: a read-only private allocation meets every precondition, and D3D12 refuses to open it as a
// heap (WARP 10.0.26100.9818 and an RTX 4090 on driver 32.0.16.1088).
#include "startup_stubs/placed_buffer_range.h"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <string>

using Microsoft::WRL::ComPtr;
using x2w_startup::PlacedBacking;
using x2w_startup::PlacedBackingCounts;

namespace {
using CreateXboxDeviceFn = HRESULT(WINAPI*)(IUnknown*, const void*, REFIID, void**);
using CensusFn = BOOL (*)(PlacedBackingCounts*, SIZE_T);

constexpr UINT64 kib = 1024, mib = kib * kib;
constexpr UINT uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
constexpr UINT rtas = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;

template<class... Args>
HRESULT invoke(IUnknown* object, unsigned slot, Args... args)
{
    using Call = HRESULT(WINAPI*)(IUnknown*, Args...);
    return reinterpret_cast<Call>((*reinterpret_cast<void***>(object))[slot])(object, args...);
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

struct Expected {
    long long buffers[static_cast<int>(PlacedBacking::count)]{};
    long long bytes[static_cast<int>(PlacedBacking::count)]{};
    long long uav_buffers[static_cast<int>(PlacedBacking::count)]{};
    long long uav_bytes[static_cast<int>(PlacedBacking::count)]{};
};

int failures = 0;

void check(bool ok, const char* what)
{
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// Places a buffer and returns the class the census assigned it (the one row that grew by one).
int place(IUnknown* guest, CensusFn census, void* address, UINT64 width, UINT flags, UINT state, const char* label,
          ComPtr<IUnknown>& out)
{
    PlacedBackingCounts before{}, after{};
    census(&before, sizeof(before));
    const D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_BUFFER, 0, width, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                                   D3D12_TEXTURE_LAYOUT_ROW_MAJOR, static_cast<D3D12_RESOURCE_FLAGS>(flags)};
    const GUID& iid = __uuidof(ID3D12Resource);
    const HRESULT hr = invoke(guest, 133, address, &desc, state, static_cast<const void*>(nullptr), &iid,
                              reinterpret_cast<void**>(out.GetAddressOf()));
    census(&after, sizeof(after));
    int grown = -1;
    for (int i = 0; i < static_cast<int>(PlacedBacking::count); ++i)
        if (after.buffers[i] != before.buffers[i]) grown = grown == -1 ? i : -2;
    std::printf("%-26s hr=0x%08lx class=%s\n", label, static_cast<unsigned long>(hr),
                grown >= 0 ? x2w_startup::placed_backing_names[grown] : grown == -1 ? "(none)" : "(several)");
    return SUCCEEDED(hr) ? grown : -1;
}
} // namespace

int main(int argc, char** argv)
{
    if (argc != 2 || (std::strcmp(argv[1], "warp") && std::strcmp(argv[1], "hardware"))) {
        std::puts("usage: startup_placed_backing_census_check <warp|hardware>");
        return 2;
    }
    const bool warp = std::strcmp(argv[1], "warp") == 0;

    // Pure ordering: a mapped or uncovered range at an unaligned offset keeps its own class.
    check(x2w_startup::placed_refusal(MEM_MAPPED, true, 0x1000, false) == PlacedBacking::mapped, "order: mapped first");
    check(x2w_startup::placed_refusal(MEM_PRIVATE, false, 0x1000, false) == PlacedBacking::uncovered, "order: uncovered");
    check(x2w_startup::placed_refusal(0, false, 0, false) == PlacedBacking::uncovered, "type 0 is not mapped");
    check(x2w_startup::placed_refusal(MEM_PRIVATE, true, 0x10000, true) == PlacedBacking::acceleration, "acceleration");
    check(x2w_startup::placed_refusal(MEM_PRIVATE, true, 0x20000, false) == PlacedBacking::shared, "aligned private");

    SetEnvironmentVariableA("X2W_D3D12_PERMISSIVE", "1");
    SetEnvironmentVariableA("X2W_D3D12_CAP_EXISTING_HEAP", "1");
    SetEnvironmentVariableA("X2W_D3D12_LINEAR_BUFFERS", nullptr);
    SetEnvironmentVariableA("X2W_XMEM_LAZY_STARTUP", nullptr);
    wchar_t exe[MAX_PATH]{};
    std::wstring dir(exe, GetModuleFileNameW(nullptr, exe, MAX_PATH));
    dir.resize(dir.find_last_of(L"\\/") + 1);
    LoadLibraryW((dir + L"xmem.dll").c_str());
    const HMODULE d3d = LoadLibraryW((dir + L"d3d12_xs.dll").c_str());
    const auto create = d3d ? reinterpret_cast<CreateXboxDeviceFn>(GetProcAddress(d3d, "D3D12XboxCreateDevice")) : nullptr;
    const auto census = d3d ? reinterpret_cast<CensusFn>(GetProcAddress(d3d, "x2w_d3d12_placed_backing_snapshot")) : nullptr;
    if (!create || !census) {
        std::printf("FAIL: d3d12_xs.dll (%p) or its exports missing, err=%lu\n", static_cast<void*>(d3d), GetLastError());
        return 3;
    }

    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 3;
    const auto adapter = pick_adapter(factory.Get(), warp);
    if (!adapter) return 77;
    DXGI_ADAPTER_DESC1 adapter_desc{};
    LARGE_INTEGER version{};
    adapter->GetDesc1(&adapter_desc);
    adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version);
    const auto driver = static_cast<UINT64>(version.QuadPart);
    std::printf("adapter=%ls driver=%llu.%llu.%llu.%llu\n", adapter_desc.Description, driver >> 48,
                (driver >> 32) & 0xffff, (driver >> 16) & 0xffff, driver & 0xffff);

    ComPtr<IUnknown> guest;
    std::array<unsigned char, 64> parameters{};
    if (FAILED(create(adapter.Get(), parameters.data(), __uuidof(ID3D12Device), reinterpret_cast<void**>(guest.GetAddressOf())))) {
        std::puts("FAIL: Xbox device");
        return 3;
    }
    {
        ComPtr<ID3D12Device> device;
        D3D12_FEATURE_DATA_EXISTING_HEAPS heaps{};
        if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))) ||
            FAILED(device->CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, &heaps, sizeof(heaps))) || !heaps.Supported) {
            std::puts("SKIP: adapter reports no D3D12_FEATURE_EXISTING_HEAPS, so nothing can be shared");
            return 77;
        }
    }

    // Private, fully committed: shared at aligned offsets, unaligned at +132 KiB, acceleration at +256 KiB.
    auto* const priv = static_cast<char*>(VirtualAlloc(nullptr, 1 * mib, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    // A section view: mapped, at +4 KiB.
    const HANDLE section = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, 1 * mib, nullptr);
    auto* const view = section ? static_cast<char*>(MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, 0)) : nullptr;
    // 256 KiB reserved, the first 64 KiB committed: a 128 KiB buffer at +4 KiB runs into reserved pages.
    auto* const partial = static_cast<char*>(VirtualAlloc(nullptr, 256 * kib, MEM_RESERVE, PAGE_READWRITE));
    // 260 MiB reserved (above the 256 MiB cap), the first 64 KiB committed: covered, aligned, capped.
    auto* const large = static_cast<char*>(VirtualAlloc(nullptr, 260 * mib, MEM_RESERVE, PAGE_READWRITE));
    // Private and fully committed, then read-only: create-failed.
    auto* const readonly = static_cast<char*>(VirtualAlloc(nullptr, 64 * kib, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    DWORD old = 0;
    if (!priv || !view || !partial || !large || !readonly || !VirtualAlloc(partial, 64 * kib, MEM_COMMIT, PAGE_READWRITE) ||
        !VirtualAlloc(large, 64 * kib, MEM_COMMIT, PAGE_READWRITE) || !VirtualProtect(readonly, 64 * kib, PAGE_READONLY, &old)) {
        std::puts("FAIL: test memory");
        return 3;
    }

    struct Case {
        const char* label;
        void* address;
        UINT64 width;
        UINT flags, state;
        PlacedBacking expect;
    } cases[] = {
        {"shared", priv, 64 * kib, 0, 0, PlacedBacking::shared},
        {"shared uav-capable", priv + 64 * kib, 64 * kib, uav, 0, PlacedBacking::shared},
        {"unaligned", priv + 132 * kib, 4 * kib, 0, 0, PlacedBacking::unaligned},
        {"unaligned uav-capable", priv + 140 * kib, 8 * kib, uav, 0, PlacedBacking::unaligned},
        {"acceleration-structure", priv + 256 * kib, 64 * kib, uav, rtas, PlacedBacking::acceleration},
        {"mapped (unaligned offset)", view + 4 * kib, 4 * kib, 0, 0, PlacedBacking::mapped},
        {"uncovered (unaligned)", partial + 4 * kib, 128 * kib, 0, 0, PlacedBacking::uncovered},
        {"capped", large, 64 * kib, 0, 0, PlacedBacking::capped},
        {"read-only", readonly, 64 * kib, 0, 0, PlacedBacking::create_failed},
    };
    Expected expected;
    ComPtr<IUnknown> placed[std::size(cases)];
    long long total = 0;
    for (std::size_t i = 0; i < std::size(cases); ++i) {
        const Case& c = cases[i];
        const int got = place(guest.Get(), census, c.address, c.width, c.flags, c.state, c.label, placed[i]);
        if (got != static_cast<int>(c.expect)) {
            std::printf("FAIL: %s counted as %s, expected %s\n", c.label,
                        got >= 0 ? x2w_startup::placed_backing_names[got] : "(no single class)",
                        x2w_startup::placed_backing_names[static_cast<int>(c.expect)]);
            ++failures;
        }
        const int e = static_cast<int>(c.expect);
        ++expected.buffers[e];
        expected.bytes[e] += static_cast<long long>(c.width);
        if (c.flags & uav) {
            ++expected.uav_buffers[e];
            expected.uav_bytes[e] += static_cast<long long>(c.width);
        }
        ++total;
    }

    PlacedBackingCounts counts{};
    check(census(&counts, sizeof(counts)) == TRUE, "snapshot");
    check(census(&counts, sizeof(counts) - 1) == FALSE, "snapshot refuses a wrong size");
    long long sum = 0;
    for (int i = 0; i < static_cast<int>(PlacedBacking::count); ++i) {
        sum += counts.buffers[i];
        if (counts.buffers[i] != expected.buffers[i] || counts.bytes[i] != expected.bytes[i] ||
            counts.uav_buffers[i] != expected.uav_buffers[i] || counts.uav_bytes[i] != expected.uav_bytes[i]) {
            std::printf("FAIL: %s %lld/%lld uav-capable %lld/%lld, expected %lld/%lld uav-capable %lld/%lld\n",
                        x2w_startup::placed_backing_names[i], counts.buffers[i], counts.bytes[i], counts.uav_buffers[i],
                        counts.uav_bytes[i], expected.buffers[i], expected.bytes[i], expected.uav_buffers[i],
                        expected.uav_bytes[i]);
            ++failures;
        }
    }
    check(sum == total, "classes add up to the placements returned");

    char line[768];
    x2w_startup::placed_backing_line(counts, line, sizeof(line));
    std::puts(line);
    check(std::strstr(line, "x2w-d3d12 placed buffers by backing: shared 2/131072 (uav-capable 1/65536),") == line,
          "census line starts with the shared class");
    check(std::strstr(line, ", unaligned 2/12288 (uav-capable 1/8192),") != nullptr, "census line unaligned class");
    check(std::strstr(line, ", copied-at-submit 0/0 (uav-capable 0/0),") != nullptr, "census line keeps zero classes");

    if (failures) {
        std::printf("FAIL: %d check(s)\n", failures);
        return 1;
    }
    std::puts("PASS");
    return 0;
}
