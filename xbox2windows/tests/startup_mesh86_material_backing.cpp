// A placed buffer whose desktop backing does not alias title memory, read through the Mesh86
// material path. The test adopts the existing backing, records two raw SRVs at distinct offsets,
// and reads both through a compute dispatch submitted through the queue wrapper. The first
// submission copies the title range; later submissions copy only the changed span. Controls cover
// an out-of-range record, an oversized record, a UAV view token (wrong type) and a released
// resource. Sentinels outside the placed buffer catch reads of unrelated title memory.
//
//   startup_mesh86_material_backing <warp|hardware>
//
// X2W_TEST_LINEAR_BUFFER_MUTANT=skip-refresh makes adoption keep the bytes visible at adoption, so
// the second and third readbacks are stale; the registered mutant test expects that failure.

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <d3dcompiler.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "../src/startup_stubs/linear_buffer_report.h"
#include "../src/startup_stubs/resource_budget.h"

extern "C" __declspec(dllimport) HRESULT WINAPI D3D12XboxCreateDevice(IUnknown*, const void*, REFIID, void**);
extern "C" __declspec(dllimport) bool x2w_d3d12_linear_buffer_info(void*, X2wLinearBufferInfo*);
extern "C" __declspec(dllimport) void x2w_d3d12_linear_buffer_totals(X2wLinearBufferTotals*);
extern "C" __declspec(dllimport) BOOL x2w_d3d12_budget_snapshot(x2w_budget::Snapshot*, SIZE_T);
extern "C" __declspec(dllimport) HRESULT x2w_d3d12_mesh86_material_resolve(
    void*, const UINT*, ID3D12Resource**, UINT64*, UINT64*, int*, const char**);

using Microsoft::WRL::ComPtr;

namespace {
constexpr UINT64 page = 64 * 1024;
constexpr UINT64 buffer_bytes = page;
constexpr UINT64 buffer_offset = 0x1000;  // private allocation, not 64 KiB aligned: the default copied placement
constexpr UINT64 second_srv_offset = 0x8000;
constexpr UINT64 allocation_bytes = 3 * page;
constexpr std::uint32_t sentinel = 0xa5a5a5a5u;
constexpr std::uint32_t a0 = 0x11112222u, b0 = 0x33334444u, c0 = 0x55556666u, d0 = 0x77778888u;
constexpr std::uint32_t e0 = 0x9999aaaau, f0 = 0xbbbbccccu;

unsigned failures = 0;

void check(bool pass, const char* what)
{
    std::printf("%s: %s\n", pass ? "PASS" : "FAIL", what);
    if (!pass) ++failures;
}

std::string hex(HRESULT hr)
{
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08lx", static_cast<unsigned long>(hr));
    return text;
}

template <typename Method>
Method slot(IUnknown* object, unsigned index)
{
    return reinterpret_cast<Method>((*reinterpret_cast<void***>(object))[index]);
}

using Word = std::uint64_t;
Word invoke(void* object, unsigned index, Word a = 0, Word b = 0, Word c = 0, Word d = 0, Word e = 0)
{
    using Slot = Word(WINAPI*)(void*, Word, Word, Word, Word, Word);
    return reinterpret_cast<Slot>((*static_cast<void***>(object))[index])(object, a, b, c, d, e);
}
template <class T> Word arg(T* value) { return reinterpret_cast<Word>(value); }

// The desktop object behind a wrapper: SetPrivateDataInterface unwraps its argument before the
// call reaches the shared desktop device.
template <typename T>
ComPtr<T> underlying(ID3D12Device* desktop, ID3D12Device* guest, IUnknown* object)
{
    constexpr GUID key{0x6c1f0a3e, 0x2b51, 0x4d0e, {0x9b, 0x31, 0x5e, 0x0c, 0x72, 0x14, 0x88, 0x19}};
    ComPtr<T> result;
    if (FAILED(guest->SetPrivateDataInterface(key, object))) return result;
    ComPtr<IUnknown> stored;
    UINT bytes = sizeof(IUnknown*);
    const HRESULT read = desktop->GetPrivateData(key, &bytes, stored.GetAddressOf());
    guest->SetPrivateDataInterface(key, nullptr);
    if (SUCCEEDED(read)) stored.As(&result);
    return result;
}

D3D12_RESOURCE_DESC buffer_desc(UINT64 bytes, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    return desc;
}

struct Device {
    ComPtr<ID3D12Device> desktop, guest;
    ComPtr<ID3D12CommandQueue> guest_queue, native_queue;
    ComPtr<ID3D12Fence> completed;
    UINT64 completed_value = 0;
};

bool init_device(bool warp, Device& device)
{
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;
    ComPtr<IDXGIAdapter1> adapter;
    if (warp) {
        if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)))) return false;
    } else {
        for (UINT i = 0; factory->EnumAdapters1(i, adapter.ReleaseAndGetAddressOf()) == S_OK; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) break;
        }
        if (!adapter) return false;
    }
    DXGI_ADAPTER_DESC1 adapter_desc{};
    if (SUCCEEDED(adapter->GetDesc1(&adapter_desc)))
        std::printf("adapter %ls vendor=%04x device=%04x\n", adapter_desc.Description, adapter_desc.VendorId,
                    adapter_desc.DeviceId);
    if (FAILED(D3D12XboxCreateDevice(adapter.Get(), nullptr, IID_PPV_ARGS(&device.desktop)))) return false;
    unsigned char parameters[64]{};
    if (FAILED(D3D12XboxCreateDevice(adapter.Get(), parameters, IID_PPV_ARGS(&device.guest)))) return false;
    const D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
    if (FAILED(device.guest->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&device.guest_queue)))) return false;
    device.native_queue = underlying<ID3D12CommandQueue>(device.desktop.Get(), device.guest.Get(), device.guest_queue.Get());
    return device.native_queue &&
        SUCCEEDED(device.desktop->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&device.completed)));
}

bool wait_fence(ID3D12Fence* fence, UINT64 value)
{
    if (fence->GetCompletedValue() >= value) return true;
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event) return false;
    const bool ok = SUCCEEDED(fence->SetEventOnCompletion(value, event)) &&
                    WaitForSingleObject(event, 20000) == WAIT_OBJECT_0;
    CloseHandle(event);
    return ok;
}

struct TitleList {
    Device* device = nullptr;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<IUnknown> list;
    ComPtr<ID3D12GraphicsCommandList> native;

    bool begin(Device& d)
    {
        device = &d;
        if (FAILED(d.guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))))
            return false;
        using CreateList = HRESULT(WINAPI*)(IUnknown*, const void*, IUnknown*, IUnknown*, REFIID, void**);
        const UINT list_desc[]{static_cast<UINT>(D3D12_COMMAND_LIST_TYPE_DIRECT), 2, 1, 0};
        auto* create = reinterpret_cast<CreateList>((*reinterpret_cast<void***>(d.guest.Get()))[73]);
        if (FAILED(create(d.guest.Get(), list_desc, allocator.Get(), nullptr, __uuidof(ID3D12GraphicsCommandList),
                          reinterpret_cast<void**>(list.GetAddressOf()))))
            return false;
        if (FAILED(static_cast<HRESULT>(invoke(list.Get(), 139, arg(allocator.Get()))))) return false;
        native = underlying<ID3D12GraphicsCommandList>(d.desktop.Get(), d.guest.Get(), list.Get());
        return native != nullptr;
    }

    void barrier(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        native->ResourceBarrier(1, &barrier);
    }

    void guest_barrier(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
    {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        using Barrier = void (WINAPI*)(IUnknown*, UINT, const D3D12_RESOURCE_BARRIER*);
        slot<Barrier>(list.Get(), 26)(list.Get(), 1, &barrier);
    }

    bool close() { return SUCCEEDED(static_cast<HRESULT>(invoke(list.Get(), 9))); }

    bool submit()
    {
        void* lists[] = {list.Get()};
        invoke(device->guest_queue.Get(), 10, 1, arg(lists));
        if (FAILED(device->native_queue->Signal(device->completed.Get(), ++device->completed_value))) return false;
        return wait_fence(device->completed.Get(), device->completed_value);
    }
};

struct ComputeRead {
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
    ComPtr<ID3D12DescriptorHeap> srv_heap;
    ComPtr<ID3D12Resource> output, readback;
};

// Compile the two-SRV read program and create its descriptor heap over the adopted backing.
bool init_read(Device& device, ID3D12Resource* backing, ComputeRead& read)
{
    constexpr char shader[] = R"(
ByteAddressBuffer first : register(t0);
ByteAddressBuffer second : register(t1);
RWByteAddressBuffer result : register(u0);
[numthreads(1, 1, 1)]
void main() { result.Store2(0, uint2(first.Load(0), second.Load(0))); }
)";
    D3D12_DESCRIPTOR_RANGE range{};
    range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    range.NumDescriptors = 2;
    range.BaseShaderRegister = 0;
    D3D12_ROOT_PARAMETER params[2]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[0].DescriptorTable = {1, &range};
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[1].Descriptor.ShaderRegister = 0;
    const D3D12_ROOT_SIGNATURE_DESC root_desc{2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    ComPtr<ID3DBlob> blob, code, errors;
    if (FAILED(D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr)) ||
        FAILED(device.desktop->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                   IID_PPV_ARGS(&read.root))) ||
        FAILED(D3DCompile(shader, sizeof(shader) - 1, nullptr, nullptr, nullptr, "main", "cs_5_0", 0, 0,
                          &code, &errors)))
        return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
    pso.pRootSignature = read.root.Get();
    pso.CS = {code->GetBufferPointer(), code->GetBufferSize()};
    if (FAILED(device.desktop->CreateComputePipelineState(&pso, IID_PPV_ARGS(&read.pipeline)))) return false;
    const D3D12_DESCRIPTOR_HEAP_DESC heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2,
                                               D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    if (FAILED(device.desktop->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&read.srv_heap)))) return false;
    auto at = read.srv_heap->GetCPUDescriptorHandleForHeapStart();
    const UINT increment = device.desktop->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    for (UINT i = 0; i < 2; ++i) {
        D3D12_SHADER_RESOURCE_VIEW_DESC view{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                             D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        view.Buffer.FirstElement = static_cast<UINT>((i ? second_srv_offset : 0) / 4);
        view.Buffer.NumElements = 4;
        view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        device.desktop->CreateShaderResourceView(backing, &view, at);
        at.ptr += increment;
    }
    const D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
    const auto output_desc = buffer_desc(16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device.desktop->CreateCommittedResource(&default_heap, D3D12_HEAP_FLAG_NONE, &output_desc,
                                                       D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&read.output))))
        return false;
    const D3D12_HEAP_PROPERTIES readback_heap{D3D12_HEAP_TYPE_READBACK};
    const auto readback_desc = buffer_desc(16, D3D12_RESOURCE_FLAG_NONE);
    return SUCCEEDED(device.desktop->CreateCommittedResource(&readback_heap, D3D12_HEAP_FLAG_NONE, &readback_desc,
                                                              D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                              IID_PPV_ARGS(&read.readback)));
}

bool record_read(TitleList& list, ComputeRead& read, ID3D12Resource* backing, std::array<std::uint32_t, 2>& values)
{
    list.barrier(backing, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    list.barrier(read.output.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    ID3D12DescriptorHeap* heap = read.srv_heap.Get();
    list.native->SetDescriptorHeaps(1, &heap);
    list.native->SetComputeRootSignature(read.root.Get());
    list.native->SetPipelineState(read.pipeline.Get());
    list.native->SetComputeRootDescriptorTable(0, read.srv_heap->GetGPUDescriptorHandleForHeapStart());
    list.native->SetComputeRootUnorderedAccessView(1, read.output->GetGPUVirtualAddress());
    list.native->Dispatch(1, 1, 1);
    list.barrier(backing, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON);
    list.barrier(read.output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list.native->CopyBufferRegion(read.readback.Get(), 0, read.output.Get(), 0, 8);
    list.barrier(read.output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    if (!list.close() || !list.submit()) return false;

    void* mapped = nullptr;
    const D3D12_RANGE range{0, 8};
    if (FAILED(read.readback->Map(0, &range, &mapped))) return false;
    std::memcpy(values.data(), mapped, 8);
    const D3D12_RANGE none{0, 0};
    read.readback->Unmap(0, &none);
    return true;
}

void write_word(std::uint8_t* base, UINT64 offset, std::uint32_t value)
{
    std::memcpy(base + offset, &value, sizeof(value));
}

bool resolve_words(Device& device, TitleList& list, const UINT* words, ID3D12Resource** resource, UINT64* offset,
                   UINT64* bytes, int* source, std::string& reason)
{
    (void)device;
    const char* why = nullptr;
    const HRESULT hr = x2w_d3d12_mesh86_material_resolve(list.list.Get(), words, resource, offset, bytes, source, &why);
    reason = why ? why : "";
    return SUCCEEDED(hr) && *resource;
}

std::array<UINT, 8> raw_record(const std::uint8_t* address, UINT64 bytes)
{
    const auto value = reinterpret_cast<UINT64>(address);
    return {static_cast<UINT>(value), static_cast<UINT>(value >> 32) | (4u << 16),
            static_cast<UINT>(bytes / 4), 0x31016facu, 0, 0, 0, 0};
}

std::array<UINT, 8> byte_record(const std::uint8_t* address, UINT64 bytes)
{
    const auto value = reinterpret_cast<UINT64>(address);
    return {static_cast<UINT>(value), static_cast<UINT>(value >> 32) | (1u << 16),
            static_cast<UINT>(bytes), 0x31016facu, 0, 0, 0, 0};
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::puts("usage: startup_mesh86_material_backing <warp|hardware>");
        return 2;
    }
    const bool warp = std::strcmp(argv[1], "warp") == 0;
    if (!warp && std::strcmp(argv[1], "hardware") != 0) return 2;
    SetEnvironmentVariableW(L"X2W_D3D12_PERMISSIVE", L"1");
    SetEnvironmentVariableW(L"X2W_D3D12_LIST_NOOP", L"1");
    SetEnvironmentVariableW(L"X2W_D3D12_RENDER", L"1");
    SetEnvironmentVariableW(L"X2W_D3D12_LINEAR_BUFFERS", nullptr);
    SetEnvironmentVariableW(L"X2W_D3D12_BUDGET", L"1");

    Device device;
    if (!init_device(warp, device)) {
        std::puts(warp ? "WARP device not created" : "no D3D12 hardware adapter");
        return warp ? 1 : 77;
    }

    auto* allocation = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, allocation_bytes, MEM_RESERVE | MEM_COMMIT,
                                                               PAGE_READWRITE));
    if (!allocation) {
        std::puts("FAIL: title allocation");
        return 1;
    }
    std::memset(allocation, 0xa5, allocation_bytes);
    std::uint8_t* title = allocation + buffer_offset;
    std::memset(title, 0, buffer_bytes);
    write_word(title, 0, a0);
    write_word(title, second_srv_offset, b0);

    const bool provenance = GetEnvironmentVariableA("X2W_TEST_LINEAR_BUFFER_PROVENANCE", nullptr, 0) != 0;
    const D3D12_RESOURCE_DESC placed_desc = buffer_desc(buffer_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ComPtr<ID3D12Resource> placed;
    using Place = HRESULT(WINAPI*)(IUnknown*, void*, const D3D12_RESOURCE_DESC*, UINT, const void*, REFIID, void**);
    const HRESULT placed_hr = slot<Place>(device.guest.Get(), 133)(
        device.guest.Get(), title, &placed_desc,
        provenance ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr,
        __uuidof(ID3D12Resource), reinterpret_cast<void**>(placed.GetAddressOf()));
    check(SUCCEEDED(placed_hr), "slot 133 places the 64 KiB title buffer");
    if (FAILED(placed_hr)) return 1;
    ComPtr<ID3D12Resource> backing = underlying<ID3D12Resource>(device.desktop.Get(), device.guest.Get(), placed.Get());
    check(backing != nullptr, "the placed wrapper has a desktop resource");
    if (!backing) return 1;
    x2w_budget::Snapshot placed_budget{}, adopted_budget{};
    check(x2w_d3d12_budget_snapshot(&placed_budget, sizeof(placed_budget)), "budget snapshot before adoption");

    ComputeRead read;
    check(init_read(device, backing.Get(), read), "compute read program and readback");
    if (failures) return 1;

    std::array<UINT, 8> first_record = raw_record(title, 16);
    std::array<UINT, 8> second_record = raw_record(title + second_srv_offset, 16);
    TitleList list;
    check(list.begin(device), "open fixture recording");
    if (failures) return 1;
    ID3D12Resource* first_resource = nullptr;
    ID3D12Resource* second_resource = nullptr;
    UINT64 first_offset = 0, first_bytes = 0, second_offset = 0, second_bytes = 0;
    int first_source = 0, second_source = 0;
    std::string reason;
    if (provenance) {
        // A submitted GPU write precedes the first material bind while linear tracking is off.
        // Its desktop bytes are authoritative; adoption must fail closed and leave them intact.
        const D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
        const auto source_desc = buffer_desc(sizeof(d0), D3D12_RESOURCE_FLAG_NONE);
        ComPtr<ID3D12Resource> source;
        check(SUCCEEDED(device.guest->CreateCommittedResource(&default_heap, D3D12_HEAP_FLAG_NONE, &source_desc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&source))), "provenance source buffer");
        if (failures) return 1;
        ComPtr<ID3D12Resource> source_native =
            underlying<ID3D12Resource>(device.desktop.Get(), device.guest.Get(), source.Get());
        check(source_native != nullptr, "provenance source has a desktop resource");
        if (failures) return 1;
        const D3D12_HEAP_PROPERTIES upload_heap{D3D12_HEAP_TYPE_UPLOAD};
        ComPtr<ID3D12Resource> upload;
        check(SUCCEEDED(device.desktop->CreateCommittedResource(&upload_heap, D3D12_HEAP_FLAG_NONE, &source_desc,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload))), "provenance upload resource");
        if (failures) return 1;
        const D3D12_RANGE empty_range{};
        void* mapped = nullptr;
        check(SUCCEEDED(upload->Map(0, &empty_range, &mapped)), "map provenance upload");
        if (failures) return 1;
        std::memcpy(mapped, &d0, sizeof(d0));
        upload->Unmap(0, nullptr);
        TitleList seed;
        check(seed.begin(device), "open provenance seed recording");
        if (failures) return 1;
        D3D12_RESOURCE_BARRIER transition{};
        transition.Transition = {source_native.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
        seed.native->ResourceBarrier(1, &transition);
        seed.native->CopyBufferRegion(source_native.Get(), 0, upload.Get(), 0, sizeof(d0));
        transition.Transition = {source_native.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON};
        seed.native->ResourceBarrier(1, &transition);
        check(seed.close() && seed.submit(), "seed the provenance source");
        if (failures) return 1;
        TitleList copy_list;
        check(copy_list.begin(device), "open provenance copy recording");
        if (failures) return 1;
        using Copy = void (WINAPI*)(IUnknown*, IUnknown*, UINT64, IUnknown*, UINT64, UINT64);
        slot<Copy>(copy_list.list.Get(), 15)(copy_list.list.Get(), placed.Get(), 0, source.Get(), 0, sizeof(d0));
        transition.Transition = {backing.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON};
        copy_list.native->ResourceBarrier(1, &transition);
        check(copy_list.close() && copy_list.submit(), "submit the provenance GPU write");
        if (failures) return 1;
        ID3D12Resource* resolved = nullptr;
        UINT64 resolved_offset = 0, resolved_bytes = 0;
        int resolved_source = 0;
        const bool refused = !resolve_words(device, list, first_record.data(), &resolved, &resolved_offset,
                                            &resolved_bytes, &resolved_source, reason);
        check(refused, "a GPU-written backing refuses its first adoption");
        std::printf("provenance refusal: %s\n", reason.c_str());
        check(reason.find("no coherent desktop backing") != std::string::npos,
              "the refusal names the missing coherent backing");
        std::array<std::uint32_t, 2> provenance_values{};
        TitleList read_list;
        check(read_list.begin(device) && record_read(read_list, read, backing.Get(), provenance_values),
              "read the GPU-written backing after the refusal");
        std::printf("provenance values: %08x %08x\n", provenance_values[0], provenance_values[1]);
        check(provenance_values[0] == d0 && provenance_values[1] == 0,
              "the submitted GPU bytes survive the refused adoption");
        return failures ? 1 : 0;
    }
    const bool first_ok = resolve_words(device, list, first_record.data(), &first_resource, &first_offset, &first_bytes,
                                        &first_source, reason);
    check(first_ok && first_resource == backing.Get() && first_offset == 0 && first_bytes == 16 && first_source == 4,
          "first raw SRV is adopted on the placed backing");
    const bool second_ok = resolve_words(device, list, second_record.data(), &second_resource, &second_offset,
                                         &second_bytes, &second_source, reason);
    check(second_ok && second_resource == backing.Get() && second_offset == second_srv_offset && second_bytes == 16 &&
              second_source == 4,
          "second raw SRV names a distinct offset of the same backing");
    {
        std::array<UINT, 8> byte_view = byte_record(title, 18);
        ID3D12Resource* resource = nullptr;
        UINT64 offset = 0, bytes = 0;
        int source = 0;
        const bool ok = resolve_words(device, list, byte_view.data(), &resource, &offset, &bytes, &source, reason);
        check(ok && resource == backing.Get() && offset == 0 && bytes == 16,
              ("an 18-byte material descriptor binds as four dwords: " + reason).c_str());
    }
    {
        std::array<UINT, 8> byte_view = byte_record(title, 3);
        ID3D12Resource* resource = nullptr;
        UINT64 offset = 0, bytes = 0;
        int source = 0;
        const bool refused = !resolve_words(device, list, byte_view.data(), &resource, &offset, &bytes, &source, reason);
        check(refused && reason.find("no whole dwords") != std::string::npos,
              ("a three-byte material descriptor is refused: " + reason).c_str());
    }
    if (failures) return 1;

    X2wLinearBufferInfo info{};
    check(x2w_d3d12_linear_buffer_info(placed.Get(), &info) && info.path == 2 && info.adopted == 1 &&
              info.backing == backing.Get() && info.refusal_hr == S_OK,
          "the existing desktop backing is adopted, without a linear placement");
    check(x2w_d3d12_budget_snapshot(&adopted_budget, sizeof(adopted_budget)) &&
              adopted_budget.live[x2w_budget::buffer].objects == placed_budget.live[x2w_budget::buffer].objects &&
              adopted_budget.live[x2w_budget::buffer].bytes == placed_budget.live[x2w_budget::buffer].bytes,
          "adoption grows no default-heap buffer in the budget");
    std::printf("budget buffer: %llu objects / %llu bytes before and after adoption\n",
                static_cast<unsigned long long>(adopted_budget.live[x2w_budget::buffer].objects),
                static_cast<unsigned long long>(adopted_budget.live[x2w_budget::buffer].bytes));
    X2wLinearBufferTotals before_totals{};
    x2w_d3d12_linear_buffer_totals(&before_totals);

    std::array<std::uint32_t, 2> values{};
    check(record_read(list, read, backing.Get(), values), "first GPU read submits and completes");
    check(values[0] == a0 && values[1] == b0, "two GPU-selected SRVs read distinct first-upload values");
    check(x2w_d3d12_linear_buffer_info(placed.Get(), &info) && info.bytes_copied == buffer_bytes &&
              info.refreshes >= 1 && info.last_fence != 0,
          "first refresh copies the full title range and signals its fence");
    const UINT64 first_copied = info.bytes_copied;
    const UINT64 first_staging = info.last_staging;

    write_word(title, 0, c0);
    TitleList second_list;
    check(second_list.begin(device), "open second recording");
    if (failures) return 1;
    ID3D12Resource* again = nullptr;
    UINT64 again_offset = 0, again_bytes = 0;
    int again_source = 0;
    check(resolve_words(device, second_list, first_record.data(), &again, &again_offset, &again_bytes, &again_source, reason) &&
              again == backing.Get() && again_offset == 0 && again_source == 4,
          "second recording reuses the adopted backing");
    check(record_read(second_list, read, backing.Get(), values), "second GPU read submits and completes");
    check(values[0] == c0 && values[1] == b0, "the changed SRV reads its new value and the other keeps its own");
    check(x2w_d3d12_linear_buffer_info(placed.Get(), &info) && info.bytes_copied - first_copied == 4 &&
              info.last_staging == first_staging,
          "the second refresh copies only the four changed bytes and reuses the staging buffer");
    const UINT64 second_copied = info.bytes_copied;

    write_word(title, second_srv_offset, d0);
    TitleList third_list;
    check(third_list.begin(device), "open third recording");
    if (failures) return 1;
    check(resolve_words(device, third_list, second_record.data(), &again, &again_offset, &again_bytes, &again_source, reason),
          "third recording resolves the second SRV");
    check(record_read(third_list, read, backing.Get(), values), "third GPU read submits and completes");
    check(values[0] == c0 && values[1] == d0, "the second SRV reads its new value independently");
    check(x2w_d3d12_linear_buffer_info(placed.Get(), &info), "third refresh reports its bytes");
    const UINT64 third_copied = info.bytes_copied;
    X2wLinearBufferTotals after_totals{};
    x2w_d3d12_linear_buffer_totals(&after_totals);
    check(after_totals.copied == 0 && after_totals.adopted == 1 &&
              after_totals.bytes_copied == first_copied + 8 && after_totals.consumer_waits >= 1,
          "totals report one adopted backing, no second default buffer and fenced consumers");
    check(after_totals.staging_reused >= 2, "staging buffers are reused across submissions");

    // Two changed words more than one compare block apart: each contiguous run is copied, not the
    // span between them. The read sees both the changed first SRV and the unchanged second one.
    {
        write_word(title, 0, e0);
        write_word(title, 0x4000, f0);
        X2wLinearBufferInfo before_runs{};
        x2w_d3d12_linear_buffer_info(placed.Get(), &before_runs);
        TitleList fourth;
        check(fourth.begin(device), "open multi-run recording");
        ID3D12Resource* resource = nullptr;
        UINT64 offset = 0, bytes = 0;
        int source = 0;
        check(resolve_words(device, fourth, first_record.data(), &resource, &offset, &bytes, &source, reason),
              "multi-run recording resolves the first SRV");
        check(record_read(fourth, read, backing.Get(), values), "multi-run read submits");
        check(values[0] == e0 && values[1] == d0, "the multi-run read sees both SRV values");
        X2wLinearBufferInfo after_runs{};
        check(x2w_d3d12_linear_buffer_info(placed.Get(), &after_runs) &&
                  after_runs.bytes_copied - before_runs.bytes_copied == 8,
              "two disjoint changed words copy two four-byte runs");
        std::printf("material backing: first %llu bytes, one-word change %llu bytes, second one-word change %llu bytes, "
                    "two disjoint words %llu bytes; adopted %llu, linear placements %llu\n",
                    static_cast<unsigned long long>(first_copied),
                    static_cast<unsigned long long>(second_copied - first_copied),
                    static_cast<unsigned long long>(third_copied - second_copied),
                    static_cast<unsigned long long>(after_runs.bytes_copied - before_runs.bytes_copied),
                    static_cast<unsigned long long>(after_totals.adopted),
                    static_cast<unsigned long long>(after_totals.copied));
    }

    const auto untouched = [&](const std::uint8_t* begin, const std::uint8_t* end) {
        for (const std::uint8_t* at = begin; at < end; ++at)
            if (*at != 0xa5) return false;
        return true;
    };
    check(untouched(allocation, title) && untouched(title + buffer_bytes, allocation + allocation_bytes),
          "bytes outside the placed range are never read or copied");
    check(std::memcmp(title, &e0, sizeof(e0)) == 0,
          "the title bytes used by the GPU views keep their sentinels");

    TitleList control_list;
    check(control_list.begin(device), "open control recording");
    if (failures) return 1;
    {
        std::array<UINT, 8> outside = raw_record(title + buffer_bytes - 8, 16);
        ID3D12Resource* resource = nullptr;
        UINT64 offset = 0, bytes = 0;
        int source = 0;
        const bool refused = !resolve_words(device, control_list, outside.data(), &resource, &offset, &bytes, &source, reason);
        check(refused && reason.find("crosses the end") != std::string::npos,
              ("out-of-range record is refused: " + reason).c_str());
    }
    {
        std::array<UINT, 8> oversized = raw_record(title, 16);
        oversized[2] = 0xffffffffu;
        ID3D12Resource* resource = nullptr;
        UINT64 offset = 0, bytes = 0;
        int source = 0;
        const bool refused = !resolve_words(device, control_list, oversized.data(), &resource, &offset, &bytes, &source, reason);
        check(refused && reason.find("raw SRV limit") != std::string::npos,
              ("oversized record is refused: " + reason).c_str());
    }
    {
        alignas(64) static UINT table[4096 / 4]{};
        struct { D3D12_DESCRIPTOR_HEAP_DESC desc; UINT64 address, bytes; } heap_desc{
            {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 128, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE},
            reinterpret_cast<UINT64>(table), sizeof(table)};
        ComPtr<ID3D12DescriptorHeap> heap;
        const HRESULT heap_hr = device.guest->CreateDescriptorHeap(&heap_desc.desc, IID_PPV_ARGS(&heap));
        check(SUCCEEDED(heap_hr), "create a guest view heap for the wrong-type control");
        if (SUCCEEDED(heap_hr)) {
            using Handle = UINT64(WINAPI*)(IUnknown*);
            const UINT64 title_cpu = slot<Handle>(heap.Get(), 9)(heap.Get());
            auto* token_words = reinterpret_cast<UINT*>(title_cpu);
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav{DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER};
            uav.Buffer.NumElements = 4;
            uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            using Uav = void(WINAPI*)(IUnknown*, IUnknown*, IUnknown*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, UINT64);
            slot<Uav>(device.guest.Get(), 19)(device.guest.Get(), placed.Get(), nullptr, &uav, title_cpu);
            ID3D12Resource* resource = nullptr;
            UINT64 offset = 0, bytes = 0;
            int source = 0;
            const bool refused = !resolve_words(device, control_list, token_words, &resource, &offset, &bytes, &source, reason);
            check(refused && reason.find("unordered access view") != std::string::npos,
                  ("wrong-type (UAV) descriptor is refused: " + reason).c_str());
        }
    }
    {
        alignas(64) static UINT table[4096 / 4]{};
        struct { D3D12_DESCRIPTOR_HEAP_DESC desc; UINT64 address, bytes; } heap_desc{
            {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 128, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE},
            reinterpret_cast<UINT64>(table), sizeof(table)};
        ComPtr<ID3D12DescriptorHeap> heap;
        if (SUCCEEDED(device.guest->CreateDescriptorHeap(&heap_desc.desc, IID_PPV_ARGS(&heap)))) {
            using Handle = UINT64(WINAPI*)(IUnknown*);
            const UINT64 title_cpu = slot<Handle>(heap.Get(), 9)(heap.Get());
            auto* token_words = reinterpret_cast<UINT*>(title_cpu);
            D3D12_SHADER_RESOURCE_VIEW_DESC srv{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                                D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            srv.Buffer.NumElements = 4;
            srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
            using View = void(WINAPI*)(IUnknown*, IUnknown*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64);
            slot<View>(device.guest.Get(), 18)(device.guest.Get(), placed.Get(), &srv, title_cpu);
            placed.Reset();  // the title's final Release retires the placement and the wrapper
            ID3D12Resource* resource = nullptr;
            UINT64 offset = 0, bytes = 0;
            int source = 0;
            const bool refused = !resolve_words(device, control_list, token_words, &resource, &offset, &bytes, &source, reason);
            check(refused && !reason.empty(), ("released-resource descriptor is refused: " + reason).c_str());
        }
    }

    std::printf("startup_mesh86_material_backing %s: %s (%u failed)\n", argv[1], failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
