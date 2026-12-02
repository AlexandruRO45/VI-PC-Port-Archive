// Two overlapping logical placements inside one buffer over a private VirtualAlloc allocation.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "adapter_name_filter.h"

#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <winternl.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Microsoft::WRL::ComPtr;
using Word = std::uint32_t;

constexpr UINT heap_bytes = 2 * D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
constexpr UINT offset_a = 0x100;
constexpr UINT offset_b = 0x180;
constexpr UINT range_bytes = 0x100;
constexpr UINT range_words = range_bytes / sizeof(Word);
constexpr UINT overlap_in_a = offset_b - offset_a;
constexpr UINT overlap_words = (range_bytes - overlap_in_a) / sizeof(Word);
constexpr Word guard = 0xddddddddu;
constexpr Word cpu_a_seed = 0xa1000000u;
constexpr Word cpu_b_seed = 0xb2000000u;
constexpr Word gpu_b_seed = 0x3b000000u;
constexpr Word gpu_a_seed = 0x4a000000u;
constexpr int offset_mismatch = 3;

static_assert(offset_a > 0 && offset_a < offset_b && offset_b + range_bytes < D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
static_assert(offset_a % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT == 0 && offset_b % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT == 0);
static_assert(range_words == 2 * overlap_words && overlap_words == 32);

constexpr char shader[] = R"hlsl(
RWByteAddressBuffer placement : register(u0);
cbuffer Parameters : register(b0) {
    uint firstWord;
    uint seed;
    uint echoDelta;
};

[numthreads(32, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint word = firstWord + thread.x;
    if (echoDelta != 0)
        placement.Store((word + echoDelta) * 4, placement.Load(word * 4));
    else
        placement.Store(word * 4, seed + thread.x);
}
)hlsl";

void check(HRESULT hr, const char* operation)
{
    if (SUCCEEDED(hr)) return;
    char message[160];
    std::snprintf(message, sizeof(message), "%s failed (0x%08lx)", operation, static_cast<unsigned long>(hr));
    throw std::runtime_error(message);
}

int select_device(bool warp, ComPtr<IDXGIAdapter1>& adapter, ComPtr<ID3D12Device>& device)
{
    ComPtr<IDXGIFactory6> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    if (warp) {
        check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "EnumWarpAdapter");
        check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "Create WARP device");
        return 0;
    }

    AdapterNameFilter filter;
    if (!filter.read()) return 1;
    for (UINT index = 0; ; ++index) {
        const HRESULT hr = factory->EnumAdapterByGpuPreference(
            index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(adapter.ReleaseAndGetAddressOf()));
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        check(hr, "EnumAdapterByGpuPreference");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc), "GetDesc1");
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || !filter.matches(desc.Description)) continue;
        if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) return 0;
    }
    const int result = filter.no_match();
    if (result == 77) std::puts("SKIP: no D3D12 hardware adapter");
    return result;
}

void print_environment(IDXGIAdapter1* adapter)
{
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc), "GetDesc1");
    std::printf("adapter=%ls vendor=%04x device=%04x\n", desc.Description,
                static_cast<unsigned>(desc.VendorId), static_cast<unsigned>(desc.DeviceId));
    LARGE_INTEGER driver{};
    if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver))) {
        std::printf("driver=%u.%u.%u.%u\n", static_cast<unsigned>(HIWORD(driver.HighPart)),
                    static_cast<unsigned>(LOWORD(driver.HighPart)), static_cast<unsigned>(HIWORD(driver.LowPart)),
                    static_cast<unsigned>(LOWORD(driver.LowPart)));
    } else {
        std::puts("driver=unavailable");
    }

    using RtlGetVersionFn = NTSTATUS (NTAPI*)(PRTL_OSVERSIONINFOW);
    const auto get_version = reinterpret_cast<RtlGetVersionFn>(
        GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"));
    RTL_OSVERSIONINFOW version{};
    version.dwOSVersionInfoSize = static_cast<ULONG>(sizeof(version));
    if (get_version && get_version(&version) == 0)
        std::printf("windows=%lu.%lu.%lu\n", version.dwMajorVersion, version.dwMinorVersion, version.dwBuildNumber);
    else
        std::puts("windows=unavailable");
}

bool has_debug_errors(ID3D12InfoQueue* info)
{
    if (!info) return false;
    bool errors = false;
    const UINT64 count = info->GetNumStoredMessages();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T bytes = 0;
        check(info->GetMessage(i, nullptr, &bytes), "Get debug message size");
        std::vector<char> storage(bytes);
        auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
        check(info->GetMessage(i, message, &bytes), "Get debug message");
        if (message->Severity > D3D12_MESSAGE_SEVERITY_ERROR) continue;
        std::fprintf(stderr, "D3D12 debug layer error %d: %s\n", message->ID, message->pDescription);
        errors = true;
    }
    return errors;
}

D3D12_RESOURCE_DESC buffer_desc(UINT64 bytes, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
{
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    return desc;
}

struct Commands {
    explicit Commands(ID3D12Device* device)
    {
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)), "CreateCommandAllocator");
        check(device->CreateCommandList(0, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "CreateCommandList");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    }

    void begin_next()
    {
        check(allocator->Reset(), "Reset allocator");
        check(list->Reset(allocator.Get(), nullptr), "Reset command list");
    }

    void submit_and_wait(ID3D12Device* device)
    {
        check(list->Close(), "Close command list");
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
        check(queue->Signal(fence.Get(), ++value), "Signal fence");
        check(fence->SetEventOnCompletion(value, nullptr), "Wait for fence");
        check(device->GetDeviceRemovedReason(), "GetDeviceRemovedReason");
    }

    void transition(ID3D12Resource* buffer, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        list->ResourceBarrier(1, &barrier);
    }

    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    UINT64 value = 0;
};

struct Kernel {
    Kernel(ID3D12Device* device, ID3D12Resource* buffer, bool corrupt_offset)
    {
        D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
        heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        heap_desc.NumDescriptors = 2;
        heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        check(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&views)), "Create raw UAV descriptor heap");
        const UINT increment = device->GetDescriptorHandleIncrementSize(heap_desc.Type);
        auto handle = views->GetCPUDescriptorHandleForHeapStart();
        a = views->GetGPUDescriptorHandleForHeapStart();
        b = {a.ptr + increment};

        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = DXGI_FORMAT_R32_TYPELESS;
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.NumElements = range_words;
        uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        uav.Buffer.FirstElement = offset_a / sizeof(Word);
        device->CreateUnorderedAccessView(buffer, nullptr, &uav, handle);
        uav.Buffer.FirstElement = corrupt_offset ? 0 : offset_b / sizeof(Word);
        handle.ptr += increment;
        device->CreateUnorderedAccessView(buffer, nullptr, &uav, handle);

        D3D12_DESCRIPTOR_RANGE range{};
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        range.NumDescriptors = 1;
        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {1, &range};
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[1].Constants.Num32BitValues = 3;
        D3D12_ROOT_SIGNATURE_DESC signature{};
        signature.NumParameters = 2;
        signature.pParameters = params;

        ComPtr<ID3DBlob> root_blob, code, diagnostics;
        check(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &root_blob, nullptr),
              "Serialize root signature");
        check(device->CreateRootSignature(0, root_blob->GetBufferPointer(), root_blob->GetBufferSize(),
                                          IID_PPV_ARGS(&root)), "Create root signature");
        const HRESULT hr = D3DCompile(shader, sizeof(shader) - 1, "existing_heap_shared_buffer", nullptr, nullptr,
                                      "main", "cs_5_0", 0, 0, &code, &diagnostics);
        if (FAILED(hr) && diagnostics) std::fputs(static_cast<const char*>(diagnostics->GetBufferPointer()), stderr);
        check(hr, "Compile compute shader");
        D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline_desc{};
        pipeline_desc.pRootSignature = root.Get();
        pipeline_desc.CS = {code->GetBufferPointer(), code->GetBufferSize()};
        check(device->CreateComputePipelineState(&pipeline_desc, IID_PPV_ARGS(&pipeline)), "Create compute pipeline");
    }

    void bind(ID3D12GraphicsCommandList* list) const
    {
        ID3D12DescriptorHeap* heaps[] = {views.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(root.Get());
        list->SetPipelineState(pipeline.Get());
    }

    void dispatch(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE view,
                  Word first_word, Word seed, Word echo_delta = 0) const
    {
        const Word constants[] = {first_word, seed, echo_delta};
        list->SetComputeRootDescriptorTable(0, view);
        list->SetComputeRoot32BitConstants(1, 3, constants, 0);
        list->Dispatch(1, 1, 1);
    }

    ComPtr<ID3D12DescriptorHeap> views;
    D3D12_GPU_DESCRIPTOR_HANDLE a{}, b{};
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
};

void fill_pattern(Word* words, UINT count, Word seed)
{
    for (UINT i = 0; i < count; ++i) words[i] = seed + i;
}

bool compare(const char* stage, const void* address, const Word* expected, UINT count, UINT offset)
{
    const auto* bytes = static_cast<const unsigned char*>(address);
    for (UINT i = 0; i < count; ++i) {
        Word actual;
        std::memcpy(&actual, bytes + i * sizeof(actual), sizeof(actual));
        if (actual == expected[i]) continue;
        std::fprintf(stderr, "FAIL %s at heap byte 0x%04x: expected %08x, got %08x\n",
                     stage, offset + i * static_cast<UINT>(sizeof(Word)), expected[i], actual);
        return false;
    }
    return true;
}

bool check_cpu_to_gpu(ID3D12Device* device, Commands& cmd, ID3D12Resource* buffer, const Word* expected)
{
    constexpr UINT readback_bytes = 2 * range_bytes;
    const auto desc = buffer_desc(readback_bytes);
    D3D12_HEAP_PROPERTIES props{};
    props.Type = D3D12_HEAP_TYPE_READBACK;
    props.CreationNodeMask = props.VisibleNodeMask = 1;
    ComPtr<ID3D12Resource> readback;
    check(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                          nullptr, IID_PPV_ARGS(&readback)), "Create CPU-to-GPU result buffer");
    cmd.transition(buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd.list->CopyBufferRegion(readback.Get(), 0, buffer, offset_a, range_bytes);
    cmd.list->CopyBufferRegion(readback.Get(), range_bytes, buffer, offset_b, range_bytes);
    cmd.transition(buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    cmd.submit_and_wait(device);

    const D3D12_RANGE read_range{0, readback_bytes}, empty{};
    void* mapped = nullptr;
    check(readback->Map(0, &read_range, &mapped), "Map CPU-to-GPU result");
    const auto* bytes = static_cast<const unsigned char*>(mapped);
    const bool pass_a = compare("CPU -> GPU A", bytes, expected + offset_a / sizeof(Word), range_words, offset_a);
    const bool pass_b = compare("CPU -> GPU B", bytes + range_bytes, expected + offset_b / sizeof(Word), range_words, offset_b);
    readback->Unmap(0, &empty);
    return pass_a && pass_b;
}

int run(ID3D12Device3* device, bool corrupt_offset)
{
    const auto release = [](unsigned char* p) { VirtualFree(p, 0, MEM_RELEASE); };
    std::unique_ptr<unsigned char, decltype(release)> memory(
        static_cast<unsigned char*>(VirtualAlloc(nullptr, heap_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)), release);
    if (!memory) throw std::runtime_error("VirtualAlloc failed");
    MEMORY_BASIC_INFORMATION region{};
    if (VirtualQuery(memory.get(), &region, sizeof(region)) != sizeof(region) ||
        region.AllocationBase != memory.get() || region.Type != MEM_PRIVATE || region.State != MEM_COMMIT ||
        region.RegionSize != heap_bytes)
        throw std::runtime_error("expected one committed 128 KiB MEM_PRIVATE allocation");

    // Opened heaps use cross-adapter resources, as in era_gpu_alias.
    ComPtr<ID3D12Heap> heap;
    check(device->OpenExistingHeapFromAddress(memory.get(), IID_PPV_ARGS(&heap)), "OpenExistingHeapFromAddress");
    const auto desc = buffer_desc(heap_bytes,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
    ComPtr<ID3D12Resource> buffer;
    check(device->CreatePlacedResource(heap.Get(), 0, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buffer)),
          "CreatePlacedResource for the whole allocation");

    auto* const base = memory.get();
    auto* const a = base + offset_a;
    auto* const b = base + offset_b;
    std::vector<Word> expected(heap_bytes / sizeof(Word), guard);
    auto* const expected_a = expected.data() + offset_a / sizeof(Word);
    auto* const expected_b = expected.data() + offset_b / sizeof(Word);
    std::memcpy(base, expected.data(), heap_bytes);
    fill_pattern(expected_a, range_words, cpu_a_seed);
    std::memcpy(a, expected_a, range_bytes);
    fill_pattern(expected_b, range_words, cpu_b_seed);  // The second CPU write owns the overlap.
    std::memcpy(b, expected_b, range_bytes);

    Commands cmd(device);
    if (!check_cpu_to_gpu(device, cmd, buffer.Get(), expected.data())) return 1;
    std::puts("PASS CPU -> GPU: all 64 dwords in each logical range");

    const Kernel kernel(device, buffer.Get(), corrupt_offset);
    auto* const list = cmd.list.Get();
    constexpr auto common = D3D12_RESOURCE_STATE_COMMON;
    constexpr auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    cmd.begin_next();
    cmd.transition(buffer.Get(), common, uav);
    kernel.bind(list);
    kernel.dispatch(list, kernel.b, 0, gpu_b_seed);
    cmd.transition(buffer.Get(), uav, common);
    cmd.submit_and_wait(device);

    fill_pattern(expected_b, overlap_words, gpu_b_seed);
    const bool pass_a = compare("GPU -> CPU A overlap", a + overlap_in_a, expected_b, overlap_words, offset_a + overlap_in_a);
    const bool pass_b = compare("GPU -> CPU B overlap", b, expected_b, overlap_words, offset_b);
    if (corrupt_offset) {
        fill_pattern(expected_b, overlap_words, cpu_b_seed);
        fill_pattern(expected.data(), overlap_words, gpu_b_seed);
        if (pass_a || pass_b || !compare("displaced write", base, expected.data(), heap_bytes / sizeof(Word), 0)) {
            std::fputs("FAIL offset control: expected B's write at offset zero\n", stderr);
            return 1;
        }
        std::puts("offset control caught: B's write went to offset zero");
        return offset_mismatch;
    }
    if (!pass_a || !pass_b || !compare("GPU -> CPU allocation", base, expected.data(), heap_bytes / sizeof(Word), 0))
        return 1;
    std::puts("PASS GPU -> CPU: 32 overlap dwords through both host offsets, with guards intact");

    cmd.begin_next();
    cmd.transition(buffer.Get(), common, uav);
    kernel.bind(list);
    kernel.dispatch(list, kernel.a, overlap_in_a / sizeof(Word), gpu_a_seed);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    barrier.UAV.pResource = buffer.Get();
    list->ResourceBarrier(1, &barrier);
    // B loads the shared overlap and echoes it into its non-overlapping tail in the same submission.
    kernel.dispatch(list, kernel.b, 0, 0, overlap_words);
    cmd.transition(buffer.Get(), uav, common);
    cmd.submit_and_wait(device);

    fill_pattern(expected_b, overlap_words, gpu_a_seed);
    fill_pattern(expected_b + overlap_words, overlap_words, gpu_a_seed);
    if (!compare("GPU -> GPU B echo", b + overlap_words * sizeof(Word), expected_b + overlap_words,
                 overlap_words, offset_b + overlap_words * sizeof(Word)) ||
        !compare("GPU -> GPU allocation", base, expected.data(), heap_bytes / sizeof(Word), 0)) return 1;
    std::puts("PASS GPU -> GPU: A's overlap write echoed through B after the UAV barrier, with guards intact");
    return 0;
}
}  // namespace

int main(int argc, char** argv)
{
    const std::string_view adapter_arg = argc > 1 ? argv[1] : "";
    const std::string_view mode = argc > 2 ? argv[2] : "";
    const bool warp = adapter_arg == "--warp";
    const bool offset_control = mode == "--offset-control";
    if ((!warp && adapter_arg != "--hardware") ||
        (argc != 2 && !(argc == 3 && (mode == "--corrupt-offset" || offset_control)))) {
        std::fputs("usage: existing_heap_shared_buffer_check (--warp|--hardware) [--corrupt-offset|--offset-control]\n",
                   stderr);
        return 2;
    }

    try {
        ComPtr<ID3D12Debug> debug;
        const HRESULT debug_hr = D3D12GetDebugInterface(IID_PPV_ARGS(&debug));
        if (debug) debug->EnableDebugLayer();
        std::printf("debug_layer=%s (D3D12GetDebugInterface=0x%08lx)\n",
                    debug ? "enabled" : "unavailable", static_cast<unsigned long>(debug_hr));

        ComPtr<IDXGIAdapter1> adapter;
        ComPtr<ID3D12Device> device;
        const int selection = select_device(warp, adapter, device);
        if (selection != 0) return selection;
        print_environment(adapter.Get());

        D3D12_FEATURE_DATA_EXISTING_HEAPS existing{};
        const HRESULT hr = device->CheckFeatureSupport(D3D12_FEATURE_EXISTING_HEAPS, &existing, sizeof(existing));
        std::printf("D3D12_FEATURE_EXISTING_HEAPS: supported=%d (0x%08lx)\n",
                    existing.Supported != FALSE, static_cast<unsigned long>(hr));
        if (hr == E_INVALIDARG || (SUCCEEDED(hr) && !existing.Supported)) {
            std::puts("SKIP: adapter does not support existing heaps");
            return 77;
        }
        check(hr, "CheckFeatureSupport(EXISTING_HEAPS)");
        ComPtr<ID3D12Device3> device3;
        const HRESULT device3_hr = device.As(&device3);
        if (device3_hr == E_NOINTERFACE) {
            std::puts("SKIP: ID3D12Device3 unavailable");
            return 77;
        }
        check(device3_hr, "Get ID3D12Device3");

        ComPtr<ID3D12InfoQueue> info;
        if (debug) check(device.As(&info), "Get debug info queue");
        const int result = run(device3.Get(), argc == 3);
        if (has_debug_errors(info.Get())) return 1;
        if (offset_control) {
            if (result == offset_mismatch) return 0;
            std::fprintf(stderr, "FAIL existing_heap_shared_buffer: offset control expected mismatch (%d), got %d\n",
                         offset_mismatch, result);
            return 1;
        }
        return result;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL existing_heap_shared_buffer: %s\n", error.what());
        return 1;
    }
}
