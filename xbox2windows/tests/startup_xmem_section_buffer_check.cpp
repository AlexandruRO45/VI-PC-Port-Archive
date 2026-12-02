// D3D12 + xmem lease tests for x2w_startup::XMemSectionBuffer
// (src/startup_stubs/xmem_section_buffer.h, Refs #1149).
//
// The buffer opens a leased xmem section as a placed D3D12 resource:
// open() pins the caller's range through the xmem.dll lease exports,
// maps the section window, opens it with OpenExistingHeapFromAddress and
// places a cross-adapter buffer over it. The destructor is the only
// release path: it drops the buffer and heap, closes the section handle,
// unmaps the view and releases the lease.
//
// Usage: startup_xmem_section_buffer_check <warp|hardware> <xmem.dll> [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero,
// so a WILL_FAIL mutation control fails loudly instead of passing silently.
// Hardware mode honors XBOX2WINDOWS_ADAPTER and exits 77 when no hardware
// adapter is available; WARP never skips. A device without existing-heaps
// support also exits 77, before the xmem.dll is loaded.
//
// Cases:
//   refuse_missing_dll: open() before the xmem.dll is loaded must fail.
//     It runs before LoadLibraryW, so it needs only the D3D12 device.
//   refuse_null_device / refuse_zero_address / refuse_zero_size /
//   refuse_overflow / refuse_bad_version / refuse_cpu_address /
//   refuse_unmapped_tail: the early guards and the shim pin must refuse
//     a null device, a zero address, zero bytes, an overflowing range, a
//     wrong lease version, an address outside the mirrored range, and a
//     range whose tail crosses into an unmapped page. A merely unaligned
//     start is valid instead: both valid cases use a non-zero first_byte
//     (0xf000 / 0xf800) inside the first mapped page.
//   refuse_accept: the accept predicate refuses the lease. open() must
//     fail, the lease must be pinned at that point, and the destructor
//     must release it: afterwards the shim no longer matches the lease
//     id, a second release refuses, and the range pins again.
//   refuse_stale_match: accept unmaps the mirrored pages and returns
//     true. open() must still fail, because the final matches(address)
//     check sees the backing changed under the lease; the destructor
//     must release the stale lease and the pages map back afterwards.
//   refuse_reopen: a second open() on an instance that already holds a
//     lease must fail and leave the first buffer, its GPU address and
//     its lease untouched (a GPU fill/readback still works through it).
//   valid_single_page / valid_multi_page: a one-page lease
//     (first_byte 0xf000, 4096 bytes) and a two-page lease
//     (first_byte 0xf800, 4096 bytes, crossing the page boundary) open
//     successfully, report gpu_address() as the placed buffer plus
//     first_byte, match through the shim, pass a GPU fill (CPU mirror
//     sees it) and a CPU write (GPU readback sees it), release exactly
//     once through the destructor, and re-acquire through a new instance
//     afterwards. The class has no release() method; the destructor is
//     the release, so idempotence is checked through the shim: a second
//     release of the same lease id refuses.

#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "desktop_gpu.h"
#include "xmem_section_lease.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <stdexcept>

#include "startup_stubs/xmem_section_buffer.h"
#include "xmem_test_device.h"

namespace {
using Microsoft::WRL::ComPtr;

constexpr std::uint64_t kPage = 65536;
constexpr std::uint64_t kWindow = std::uint64_t{16} << 30;
constexpr UINT kVersion = x2w_xmem_section_lease_version;
constexpr std::uint64_t kSingleFirst = 0xf000;
constexpr std::uint64_t kMultiFirst = 0xf800;
constexpr std::uint64_t kBytes = 4096;

int g_failures = 0;

void require(bool ok, const char* what)
{
    if (!ok) throw std::runtime_error(what);
}

template<class T> T load(HMODULE module, const char* name)
{
    const auto function = reinterpret_cast<T>(GetProcAddress(module, name));
    if (!function) throw std::runtime_error(name);
    return function;
}

struct Fixture {
    ComPtr<ID3D12Device> device;
    HMODULE xmem = nullptr;
    using ReserveFn = void* (WINAPI*)(void*, SIZE_T, DWORD, ULONGLONG, DWORD);
    using AllocFn = BOOL (WINAPI*)(ULONG_PTR, ULONG_PTR*, ULONG_PTR*);
    using FreeFn = BOOL (WINAPI*)(ULONG_PTR, ULONG_PTR*);
    using MapFn = BOOL (WINAPI*)(void* const*, ULONG_PTR, const ULONG_PTR*);
    using PinFn = BOOL (WINAPI*)(UINT, ULONG_PTR, SIZE_T, X2WXMemSectionLease*, SIZE_T);
    using ReleaseFn = BOOL (WINAPI*)(UINT, ULONG64);
    ReserveFn reserve_ = nullptr;
    AllocFn alloc_ = nullptr;
    FreeFn free_ = nullptr;
    MapFn map_ = nullptr;
    PinFn pin_ = nullptr;
    ReleaseFn release_ = nullptr;
    X2WXMemMatchSection match_ = nullptr;
    unsigned char* cpu = nullptr;
    std::uint64_t mirror = 0;
    ULONG_PTR tokens[2]{};

    bool pin_range(ULONG_PTR address, SIZE_T length, X2WXMemSectionLease* out)
    {
        return pin_(kVersion, address, length, out, sizeof(*out)) != FALSE;
    }

    bool shim_match(ULONG64 id, SIZE_T offset, ULONG_PTR address, SIZE_T length)
    {
        return match_(kVersion, id, offset, address, length) != FALSE;
    }

    bool shim_release(ULONG64 id) { return release_(kVersion, id) != FALSE; }

    bool map_raw(const ULONG_PTR* page_tokens)
    {
        void* const addresses[]{cpu, cpu + kPage};
        return map_(addresses, 2, page_tokens) != FALSE;
    }

    void map_pages() { require(map_raw(tokens), "map two adjacent source pages"); }

    void unmap_pages()
    {
        const ULONG_PTR holes[]{0, 0};
        require(map_raw(holes), "unmap mirrored pages");
    }

    // GPU fill of the placed buffer at first_byte, verified through the
    // CPU mirror, then a CPU write at the same range, verified through a
    // GPU readback. The placed buffer stays in COMMON between copies.
    void gpu_fill_readback(ID3D12Resource* placed, std::uint64_t first_byte, std::uint64_t bytes,
                           unsigned char pattern)
    {
        auto upload = make_buffer(device.Get(), bytes, D3D12_HEAP_TYPE_UPLOAD,
                                  D3D12_RESOURCE_STATE_GENERIC_READ);
        auto readback = make_buffer(device.Get(), bytes, D3D12_HEAP_TYPE_READBACK,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
        require(upload && readback, "allocate staging buffers");
        void* data = nullptr;
        const D3D12_RANGE empty{};
        check(upload->Map(0, &empty, &data), "map upload");
        std::memset(data, pattern, static_cast<std::size_t>(bytes));
        upload->Unmap(0, nullptr);
        {
            ComputeCommands copy(device.Get(), nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
            transition(copy.list.Get(), placed, D3D12_RESOURCE_STATE_COMMON,
                       D3D12_RESOURCE_STATE_COPY_DEST);
            copy.list->CopyBufferRegion(placed, first_byte, upload.Get(), 0, bytes);
            transition(copy.list.Get(), placed, D3D12_RESOURCE_STATE_COPY_DEST,
                       D3D12_RESOURCE_STATE_COMMON);
            copy.submit_and_wait(device.Get());
        }
        for (std::uint64_t i = 0; i < bytes; ++i)
            require(cpu[first_byte + i] == pattern, "CPU mirror must see the GPU fill");
        for (std::uint64_t i = 0; i < bytes; ++i)
            cpu[first_byte + i] = static_cast<unsigned char>(i ^ 0x3C);
        {
            ComputeCommands copy(device.Get(), nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
            transition(copy.list.Get(), placed, D3D12_RESOURCE_STATE_COMMON,
                       D3D12_RESOURCE_STATE_COPY_SOURCE);
            copy.list->CopyBufferRegion(readback.Get(), 0, placed, first_byte, bytes);
            transition(copy.list.Get(), placed, D3D12_RESOURCE_STATE_COPY_SOURCE,
                       D3D12_RESOURCE_STATE_COMMON);
            copy.submit_and_wait(device.Get());
        }
        const D3D12_RANGE range{0, bytes};
        check(readback->Map(0, &range, &data), "map readback");
        for (std::uint64_t i = 0; i < bytes; ++i)
            require(static_cast<unsigned char*>(data)[i] == static_cast<unsigned char>(i ^ 0x3C),
                    "GPU readback must see the CPU write");
        readback->Unmap(0, &empty);
    }
};

bool accept_true(const X2WXMemSectionLease&) { return true; }

void run_refuse_null_device(Fixture& f)
{
    x2w_startup::XMemSectionBuffer buffer;
    require(!buffer.open(nullptr, kVersion, f.mirror + kSingleFirst, kBytes, accept_true),
            "null device must fail open");
    require(buffer.lease.id == 0, "null device must not pin a lease");
    require(!buffer.buffer, "null device must not create a buffer");
}

void run_refuse_zero_address(Fixture& f)
{
    x2w_startup::XMemSectionBuffer buffer;
    require(!buffer.open(f.device.Get(), kVersion, 0, kBytes, accept_true),
            "zero address must fail open");
    require(buffer.lease.id == 0, "zero address must not pin a lease");
}

void run_refuse_zero_size(Fixture& f)
{
    x2w_startup::XMemSectionBuffer buffer;
    require(!buffer.open(f.device.Get(), kVersion, f.mirror + kSingleFirst, 0, accept_true),
            "zero size must fail open");
    require(buffer.lease.id == 0, "zero size must not pin a lease");
}

void run_refuse_overflow(Fixture& f)
{
    x2w_startup::XMemSectionBuffer buffer;
    require(!buffer.open(f.device.Get(), kVersion, UINT64_MAX - 100, kBytes, accept_true),
            "overflowing range must fail open");
    require(buffer.lease.id == 0, "overflowing range must not pin a lease");
}

void run_refuse_bad_version(Fixture& f)
{
    x2w_startup::XMemSectionBuffer buffer;
    require(!buffer.open(f.device.Get(), UINT_MAX, f.mirror + kSingleFirst, kBytes, accept_true),
            "wrong lease version must fail open");
    require(buffer.lease.id == 0, "wrong lease version must not pin a lease");
}

void run_refuse_cpu_address(Fixture& f)
{
    x2w_startup::XMemSectionBuffer buffer;
    const auto cpu_address = reinterpret_cast<std::uint64_t>(f.cpu) + kSingleFirst;
    require(!buffer.open(f.device.Get(), kVersion, cpu_address, kBytes, accept_true),
            "CPU address must fail open");
    require(buffer.lease.id == 0, "CPU address must not pin a lease");
}

void run_refuse_unmapped_tail(Fixture& f)
{
    x2w_startup::XMemSectionBuffer buffer;
    require(!buffer.open(f.device.Get(), kVersion, f.mirror + 2 * kPage - 16, 32, accept_true),
            "range crossing into an unmapped page must fail open");
    require(buffer.lease.id == 0, "range crossing into an unmapped page must not pin a lease");
}

void run_refuse_accept(Fixture& f)
{
    const auto address = f.mirror + kSingleFirst;
    std::uint64_t saved_id = 0;
    std::uint64_t saved_first = 0;
    {
        x2w_startup::XMemSectionBuffer buffer;
        require(!buffer.open(f.device.Get(), kVersion, address, kBytes,
                             [](const X2WXMemSectionLease&) { return false; }),
                "accept refusal must fail open");
        require(!buffer.buffer, "accept refusal must not create a buffer");
        require(buffer.lease.id != 0, "accept refusal must pin a lease before the predicate runs");
        saved_id = buffer.lease.id;
        saved_first = buffer.lease.first_byte;
    }
    require(!f.shim_match(saved_id, static_cast<SIZE_T>(saved_first), address, kBytes),
            "destructor must release the lease refused by accept");
    require(!f.shim_release(saved_id), "refused lease must release exactly once");
    X2WXMemSectionLease again{};
    require(f.pin_range(address, kBytes, &again) && again.section,
            "refused range must pin again after release");
    require(again.id != saved_id, "re-pinned lease must be a new lease");
    require(CloseHandle(again.section) && f.shim_release(again.id),
            "re-pinned lease must release");
}

void run_refuse_stale_match(Fixture& f)
{
    const auto address = f.mirror + kMultiFirst;
    std::uint64_t saved_id = 0;
    std::uint64_t saved_first = 0;
    bool unmapped = false;
    {
        x2w_startup::XMemSectionBuffer buffer;
        require(!buffer.open(f.device.Get(), kVersion, address, kBytes,
                             [&](const X2WXMemSectionLease&) {
                                 const ULONG_PTR holes[]{0, 0};
                                 if (!f.map_raw(holes)) return false;
                                 unmapped = true;
                                 return true;
                             }),
                "open must refuse a lease whose backing changed under accept");
        require(unmapped, "accept must unmap the mirrored pages before open maps its view");
        require(!buffer.matches(address), "stale buffer must not match its address");
        require(buffer.lease.id != 0, "stale-match refusal must pin a lease before the predicate runs");
        saved_id = buffer.lease.id;
        saved_first = buffer.lease.first_byte;
    }
    require(!f.shim_match(saved_id, static_cast<SIZE_T>(saved_first), address, kBytes),
            "destructor must release the stale lease");
    f.map_pages();
    X2WXMemSectionLease again{};
    require(f.pin_range(address, kBytes, &again) && again.section,
            "stale range must pin again after release");
    require(CloseHandle(again.section) && f.shim_release(again.id),
            "re-pinned stale lease must release");
}

void run_refuse_reopen(Fixture& f)
{
    const auto address = f.mirror + kSingleFirst;
    std::uint64_t saved_id = 0;
    {
        x2w_startup::XMemSectionBuffer buffer;
        require(buffer.open(f.device.Get(), kVersion, address, kBytes, accept_true),
                "first open must succeed");
        require(buffer.lease.id != 0 && buffer.buffer, "first open must hold a lease and a buffer");
        const auto gpu = buffer.gpu_address();
        require(gpu != 0, "first open must report a GPU address");
        require(f.shim_match(buffer.lease.id, static_cast<SIZE_T>(buffer.lease.first_byte), address,
                             kBytes),
                "first lease must match");
        require(!buffer.open(f.device.Get(), kVersion, f.mirror + kMultiFirst, kBytes, accept_true),
                "second open on the same instance must fail");
        require(buffer.gpu_address() == gpu, "failed second open must not move the first buffer");
        require(buffer.buffer, "failed second open must keep the first buffer");
        require(f.shim_match(buffer.lease.id, static_cast<SIZE_T>(buffer.lease.first_byte), address,
                             kBytes),
                "failed second open must keep the first lease");
        f.gpu_fill_readback(buffer.buffer.Get(), kSingleFirst, kBytes, 0x5A);
        saved_id = buffer.lease.id;
    }
    require(!f.shim_match(saved_id, static_cast<SIZE_T>(kSingleFirst), address, kBytes),
            "destructor must release the first lease after a refused reopen");
}

void run_valid_single_page(Fixture& f)
{
    const auto address = f.mirror + kSingleFirst;
    std::uint64_t saved_id = 0;
    {
        x2w_startup::XMemSectionBuffer buffer;
        require(buffer.open(f.device.Get(), kVersion, address, kBytes, accept_true),
                "single-page open must succeed");
        require(buffer.lease.window_bytes == kPage, "single-page lease window must be exactly one page");
        require(buffer.lease.first_byte == kSingleFirst, "single-page lease first_byte must be 0xf000");
        require(buffer.buffer, "single-page open must create a buffer");
        require(buffer.gpu_address() == buffer.buffer->GetGPUVirtualAddress() + kSingleFirst,
                "gpu_address must be the placed buffer plus first_byte");
        require(buffer.matches(address), "single-page buffer must match its address");
        require(f.shim_match(buffer.lease.id, static_cast<SIZE_T>(kSingleFirst), address, kBytes),
                "single-page lease must match through the shim");
        f.gpu_fill_readback(buffer.buffer.Get(), kSingleFirst, kBytes, 0x5A);
        saved_id = buffer.lease.id;
    }
    require(!f.shim_match(saved_id, static_cast<SIZE_T>(kSingleFirst), address, kBytes),
            "destructor must release the single-page lease");
    require(!f.shim_release(saved_id), "single-page lease must release exactly once");
    {
        x2w_startup::XMemSectionBuffer again;
        require(again.open(f.device.Get(), kVersion, address, kBytes, accept_true),
                "re-acquire after release must succeed");
        require(again.lease.id != saved_id, "re-acquired lease must be a new lease");
        f.gpu_fill_readback(again.buffer.Get(), kSingleFirst, kBytes, 0xA5);
    }
}

void run_valid_multi_page(Fixture& f)
{
    const auto address = f.mirror + kMultiFirst;
    std::uint64_t saved_id = 0;
    {
        x2w_startup::XMemSectionBuffer buffer;
        require(buffer.open(f.device.Get(), kVersion, address, kBytes, accept_true),
                "multi-page open must succeed");
        require(buffer.lease.window_bytes == 2 * kPage,
                "multi-page lease window must be exactly two pages");
        require(buffer.lease.first_byte == kMultiFirst, "multi-page lease first_byte must be 0xf800");
        require(buffer.buffer, "multi-page open must create a buffer");
        require(buffer.gpu_address() == buffer.buffer->GetGPUVirtualAddress() + kMultiFirst,
                "gpu_address must be the placed buffer plus first_byte");
        require(buffer.matches(address), "multi-page buffer must match its address");
        require(f.shim_match(buffer.lease.id, static_cast<SIZE_T>(kMultiFirst), address, kBytes),
                "multi-page lease must match through the shim");
        f.gpu_fill_readback(buffer.buffer.Get(), kMultiFirst, kBytes, 0xC3);
        saved_id = buffer.lease.id;
    }
    require(!f.shim_match(saved_id, static_cast<SIZE_T>(kMultiFirst), address, kBytes),
            "destructor must release the multi-page lease");
    require(!f.shim_release(saved_id), "multi-page lease must release exactly once");
    {
        x2w_startup::XMemSectionBuffer again;
        require(again.open(f.device.Get(), kVersion, address, kBytes, accept_true),
                "re-acquire after release must succeed");
        require(again.lease.id != saved_id, "re-acquired lease must be a new lease");
        f.gpu_fill_readback(again.buffer.Get(), kMultiFirst, kBytes, 0x96);
    }
}

struct Case {
    const wchar_t* name;
    void (*run)(Fixture&);
};

const Case kCases[] = {
    {L"refuse_null_device", run_refuse_null_device},
    {L"refuse_zero_address", run_refuse_zero_address},
    {L"refuse_zero_size", run_refuse_zero_size},
    {L"refuse_overflow", run_refuse_overflow},
    {L"refuse_bad_version", run_refuse_bad_version},
    {L"refuse_cpu_address", run_refuse_cpu_address},
    {L"refuse_unmapped_tail", run_refuse_unmapped_tail},
    {L"refuse_accept", run_refuse_accept},
    {L"refuse_stale_match", run_refuse_stale_match},
    {L"refuse_reopen", run_refuse_reopen},
    {L"valid_single_page", run_valid_single_page},
    {L"valid_multi_page", run_valid_multi_page},
};

// Runs before the xmem.dll is loaded: only the D3D12 device is needed.
// The address is a dummy non-zero range, so the only refusal that can
// fire is the missing-DLL check (the pin would refuse it later too, but
// the DLL check runs first).
void run_refuse_missing_dll(ID3D12Device* device)
{
    x2w_startup::XMemSectionBuffer buffer;
    require(!buffer.open(device, kVersion, 0x10000, kBytes, accept_true),
            "missing xmem.dll must fail open");
    require(buffer.lease.id == 0, "missing xmem.dll must not pin a lease");
    require(!buffer.buffer, "missing xmem.dll must not create a buffer");
}

}  // namespace

int wmain(int argc, wchar_t** argv) try {
    if (argc < 3 || (std::wcscmp(argv[1], L"warp") != 0 && std::wcscmp(argv[1], L"hardware") != 0)) {
        std::fprintf(stderr, "FAIL: usage: startup_xmem_section_buffer_check <warp|hardware> <xmem.dll> "
                             "[<case>]\n");
        return 2;
    }
    const bool warp = std::wcscmp(argv[1], L"warp") == 0;
    const wchar_t* wanted = nullptr;
    if (argc == 4) {
        wanted = argv[3];
    } else if (argc == 5 && std::wcscmp(argv[3], L"--case") == 0) {
        wanted = argv[4];
    } else if (argc != 3) {
        std::fprintf(stderr, "FAIL: usage: startup_xmem_section_buffer_check <warp|hardware> <xmem.dll> "
                             "[<case>]\n");
        return 2;
    }

    ComPtr<ID3D12Debug> debug;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) debug->EnableDebugLayer();

    // One device creation: a filter that matches no adapter is a failure
    // (exit 1), a missing hardware adapter is a skip (exit 77), and a WARP
    // failure is never reported as a skip.
    bool unmatched = false;
    ComPtr<ID3D12Device> device = create_device(warp, unmatched);
    if (unmatched) {
        std::fprintf(stderr, "FAIL: no D3D12 hardware adapter matches XBOX2WINDOWS_ADAPTER\n");
        return 1;
    }
    if (!device) {
        if (warp) {
            std::fprintf(stderr, "FAIL: WARP device unavailable\n");
            return 1;
        }
        std::fputs("No physical D3D12 adapter available\n", stderr);
        return 77;
    }

    int ran = 0;
    if (wanted == nullptr || std::wcscmp(wanted, L"refuse_missing_dll") == 0) {
        try {
            run_refuse_missing_dll(device.Get());
            std::printf("PASS: startup_xmem_section_buffer refuse_missing_dll\n");
        } catch (const std::exception& error) {
            std::fprintf(stderr, "FAIL: refuse_missing_dll: %s\n", error.what());
            ++g_failures;
        }
        ++ran;
        if (wanted != nullptr) {
            if (g_failures != 0) return 1;
            std::printf("PASS: startup_xmem_section_buffer: 1/1 cases passed\n");
            return 0;
        }
    }

    ComPtr<ID3D12Device3> desktop;
    check(device.As(&desktop), "query ID3D12Device3");
    D3D12_FEATURE_DATA_EXISTING_HEAPS existing{};
    if (FAILED(desktop->CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, &existing, sizeof(existing))) ||
        !existing.Supported) {
        std::fputs("existing heaps unsupported, skipping\n", stderr);
        return 77;
    }

    SetEnvironmentVariableA("X2W_XMEM_PERMISSIVE", "1");
    SetEnvironmentVariableA("X2W_XMEM_GPU_MIRROR", "1");
    SetEnvironmentVariableA("X2W_XMEM_LAZY_COMMIT", nullptr);
    Fixture fixture;
    fixture.device = device;
    fixture.xmem = LoadLibraryW(argv[2]);
    require(fixture.xmem != nullptr, "load xmem");
    fixture.reserve_ = load<Fixture::ReserveFn>(fixture.xmem, "XMemVirtualAlloc");
    fixture.alloc_ = load<Fixture::AllocFn>(fixture.xmem, "XMemAllocatePhysicalPages");
    fixture.free_ = load<Fixture::FreeFn>(fixture.xmem, "XMemFreePhysicalPages");
    fixture.map_ = load<Fixture::MapFn>(fixture.xmem, "XMemMapPhysicalPagesScatter");
    fixture.pin_ = load<Fixture::PinFn>(fixture.xmem, "x2w_xmem_lease_section");
    fixture.release_ = load<Fixture::ReleaseFn>(fixture.xmem, "x2w_xmem_release_section");
    fixture.match_ = load<X2WXMemMatchSection>(fixture.xmem, "x2w_xmem_match_section");
    fixture.cpu = static_cast<unsigned char*>(
        fixture.reserve_(nullptr, static_cast<SIZE_T>(kWindow), 0x20402000, 0x21, PAGE_READWRITE));
    fixture.mirror = reinterpret_cast<std::uint64_t>(
        fixture.reserve_(nullptr, static_cast<SIZE_T>(kWindow), 0x20402000, 3, 0x801));
    require(fixture.cpu && fixture.mirror, "reserve mirrored windows");
    ULONG_PTR count = 2;
    require(fixture.alloc_(0x280, &count, fixture.tokens) && count == 2, "allocate two source pages");
    fixture.map_pages();

    for (const Case& c : kCases) {
        if (wanted != nullptr && std::wcscmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        try {
            c.run(fixture);
        } catch (const std::exception& error) {
            std::fprintf(stderr, "FAIL: %ls: %s\n", c.name, error.what());
            ++g_failures;
        }
        ++ran;
        if (g_failures == before) std::printf("PASS: startup_xmem_section_buffer %ls\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%ls'\n", wanted);
        return 1;
    }
    // Best-effort teardown: unmap and free the two source pages. The
    // process exits either way, so a failure here must not mask a case.
    {
        const ULONG_PTR holes[]{0, 0};
        fixture.map_raw(holes);
        fixture.free_(2, fixture.tokens);
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: startup_xmem_section_buffer: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: startup_xmem_section_buffer: %d/%d cases passed\n", ran, ran);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
