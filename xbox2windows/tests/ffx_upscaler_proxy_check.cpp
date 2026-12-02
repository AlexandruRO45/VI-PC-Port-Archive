#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>

using Microsoft::WRL::ComPtr;

namespace {

using ffxContext = void*;
using ffxReturnCode_t = std::uint32_t;
using ffxStructType_t = std::uint64_t;

constexpr ffxReturnCode_t FFX_API_RETURN_OK = 0;

constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12 = 0x00000002ull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V1 = 0x01000002ull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V2 = 0x02000002ull;
constexpr ffxStructType_t FFX_API_DESC_TYPE_OVERRIDE_VERSION = 5ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION = 6ull;
constexpr ffxStructType_t FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG1 = 0x00000001ull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE = 0x00010000ull;
constexpr ffxStructType_t FFX_API_DISPATCH_DESC_TYPE_UPSCALE = 0x00010001ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS = 0x0001000aull;

struct FfxApiHeader {
    ffxStructType_t type;
    FfxApiHeader* pNext;
};

struct FfxCreateBackendDX12Desc {
    FfxApiHeader header;
    void* device;
};

struct FfxCreateContextDescUpscale {
    FfxApiHeader header;
    std::uint32_t flags;
    std::uint32_t maxRenderWidth;
    std::uint32_t maxRenderHeight;
    std::uint32_t maxUpscaleWidth;
    std::uint32_t maxUpscaleHeight;
    void* fpMessage;
};

struct FfxOverrideVersion {
    FfxApiHeader header;
    std::uint64_t versionId;
};

struct FfxConfigureDescGlobalDebug1 {
    FfxApiHeader header;
    void* fpMessage;
    std::uint32_t debugLevel;
};

struct FfxQueryGetProviderVersion {
    FfxApiHeader header;
    std::uint64_t versionId;
    const char* versionName;
};

struct FfxQueryDescUpscaleGetResourceRequirements {
    FfxApiHeader header;
    std::uint64_t required_resources;
    std::uint64_t optional_resources;
};

struct FfxApiResourceDescription {
    std::uint32_t type;
    std::uint32_t format;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t depth;
    std::uint32_t mipCount;
    std::uint32_t flags;
    std::uint32_t usage;
};

struct FfxApiResource {
    void* resource;
    FfxApiResourceDescription description;
    std::uint32_t state;
};

struct FfxDispatchDescUpscale {
    FfxApiHeader header;
    void* commandList;
    FfxApiResource color;
    FfxApiResource depth;
    FfxApiResource motionVectors;
    FfxApiResource exposure;
    FfxApiResource reactive;
    FfxApiResource transparencyAndComposition;
    FfxApiResource output;
    std::uint32_t padding[18];
};

struct MockFfxStats {
    std::uint32_t create_calls;
    std::uint32_t destroy_calls;
    std::uint32_t configure_calls;
    std::uint32_t query_calls;
    std::uint32_t dispatch_calls;
    std::uint64_t last_create_backend_type;
    void* last_create_device;
    void* last_dispatch_cmd_list;
    void* last_dispatch_color;
    void* last_dispatch_depth;
    void* last_dispatch_output;
};

struct D3D12XBOX_CREATE_DEVICE_PARAMETERS {
    UINT Version;
    UINT ProcessDebugFlags;
    BOOL GraphicsCommandQueueRingSizeBytes;
    BOOL GraphicsScratchMemorySizeBytes;
    BOOL ComputeScratchMemorySizeBytes;
    BOOL DisableGeometryShaderAllocations;
    BOOL DisableTessellationShaderAllocations;
    BOOL DisableDXRAllocations;
    BOOL CreateDeviceFlags;
};

using PfnD3D12XboxCreateDevice = HRESULT(WINAPI*)(IUnknown* pAdapter, const D3D12XBOX_CREATE_DEVICE_PARAMETERS* pParams,
                                                  REFIID riid, void** ppDevice);
using PfnFfxCreateContext = ffxReturnCode_t (*)(ffxContext* context, FfxApiHeader* desc, const void* memCb);
using PfnFfxDestroyContext = ffxReturnCode_t (*)(ffxContext* context, const void* memCb);
using PfnFfxConfigure = ffxReturnCode_t (*)(ffxContext* context, const FfxApiHeader* desc);
using PfnFfxQuery = ffxReturnCode_t (*)(ffxContext* context, FfxApiHeader* desc);
using PfnFfxDispatch = ffxReturnCode_t (*)(ffxContext* context, const FfxApiHeader* desc);
using PfnMockResetStats = void (*)();
using PfnMockGetStats = void (*)(MockFfxStats* out);

int fail(const char* msg, HRESULT hr = S_OK)
{
    std::fprintf(stderr, "ffx_upscaler_proxy_check FAIL: %s (hr=0x%08lx)\n", msg, static_cast<unsigned long>(hr));
    return 1;
}

}  // namespace

int main()
{
    SetEnvironmentVariableA("X2W_D3D12_WARP", "1");

    HMODULE d3d12_xs = LoadLibraryA("d3d12_xs.dll");
    if (!d3d12_xs) return fail("LoadLibraryA(d3d12_xs.dll) failed");
    auto pD3D12XboxCreateDevice =
        reinterpret_cast<PfnD3D12XboxCreateDevice>(GetProcAddress(d3d12_xs, "D3D12XboxCreateDevice"));
    if (!pD3D12XboxCreateDevice) return fail("Missing D3D12XboxCreateDevice");

    ComPtr<IDXGIFactory4> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) return fail("CreateDXGIFactory1 failed", hr);
    ComPtr<IDXGIAdapter> warp_adapter;
    hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp_adapter));
    if (FAILED(hr)) return fail("EnumWarpAdapter failed", hr);

    ComPtr<ID3D12Device> device;
    hr = pD3D12XboxCreateDevice(warp_adapter.Get(), nullptr, IID_PPV_ARGS(&device));
    if (FAILED(hr)) return fail("D3D12XboxCreateDevice(WARP) failed", hr);

    ComPtr<ID3D12CommandAllocator> alloc;
    hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    if (FAILED(hr)) return fail("CreateCommandAllocator failed", hr);
    ComPtr<ID3D12GraphicsCommandList> list;
    hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list));
    if (FAILED(hr)) return fail("CreateCommandList failed", hr);

    D3D12_HEAP_PROPERTIES heap_props{};
    heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC tex_desc{};
    tex_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    tex_desc.Width = 64;
    tex_desc.Height = 64;
    tex_desc.DepthOrArraySize = 1;
    tex_desc.MipLevels = 1;
    tex_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    tex_desc.SampleDesc.Count = 1;

    ComPtr<ID3D12Resource> color_res;
    ComPtr<ID3D12Resource> output_res;
    hr = device->CreateCommittedResource(&heap_props, D3D12_HEAP_FLAG_NONE, &tex_desc, D3D12_RESOURCE_STATE_COMMON,
                                         nullptr, IID_PPV_ARGS(&color_res));
    if (FAILED(hr)) return fail("CreateCommittedResource(color) failed", hr);
    hr = device->CreateCommittedResource(&heap_props, D3D12_HEAP_FLAG_NONE, &tex_desc, D3D12_RESOURCE_STATE_COMMON,
                                         nullptr, IID_PPV_ARGS(&output_res));
    if (FAILED(hr)) return fail("CreateCommittedResource(output) failed", hr);

    HMODULE mock = LoadLibraryA("ffx_mock_provider\\amd_fidelityfx_upscaler_dx12.dll");
    if (!mock) mock = LoadLibraryA("amd_fidelityfx_upscaler_dx12.dll");
    if (!mock) return fail("Failed to locate mock amd_fidelityfx_upscaler_dx12.dll");
    HMODULE proxy = LoadLibraryA("amd_fidelityfx_upscaler_xbox.dll");
    if (!proxy) return fail("LoadLibraryA(amd_fidelityfx_upscaler_xbox.dll) failed");

    auto pCreate = reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(proxy, "ffxCreateContext"));
    auto pDestroy = reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(proxy, "ffxDestroyContext"));
    auto pConfigure = reinterpret_cast<PfnFfxConfigure>(GetProcAddress(proxy, "ffxConfigure"));
    auto pQuery = reinterpret_cast<PfnFfxQuery>(GetProcAddress(proxy, "ffxQuery"));
    auto pDispatch = reinterpret_cast<PfnFfxDispatch>(GetProcAddress(proxy, "ffxDispatch"));
    auto pReset = reinterpret_cast<PfnMockResetStats>(GetProcAddress(mock, "mock_ffx_reset_stats"));
    auto pStats = reinterpret_cast<PfnMockGetStats>(GetProcAddress(mock, "mock_ffx_get_stats"));
    if (!pCreate || !pDestroy || !pConfigure || !pQuery || !pDispatch || !pReset || !pStats) {
        return fail("Missing exports from proxy or mock");
    }

    pReset();

    // 1. CreateContext: Xbox V1 (0x01000002) -> DX12 (0x00000002) and unwrap device
    ffxContext ctx = nullptr;
    FfxCreateBackendDX12Desc backend_v1{{FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V1, nullptr}, device.Get()};
    FfxCreateContextDescUpscale upscale_desc{{FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, &backend_v1.header}, 0, 64, 64, 64, 64, nullptr};
    if (pCreate(&ctx, &upscale_desc.header, nullptr) != FFX_API_RETURN_OK || !ctx) {
        return fail("ffxCreateContext(V1) failed");
    }
    MockFfxStats stats{};
    pStats(&stats);
    if (stats.create_calls != 1 || stats.last_create_backend_type != FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12 ||
        !stats.last_create_device) {
        return fail("ffxCreateContext(V1) did not normalize type or pass device");
    }

    // 2. CreateContext: Xbox V2 (0x02000002) -> DX12 (0x00000002)
    pReset();
    FfxCreateBackendDX12Desc backend_v2{{FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V2, nullptr}, device.Get()};
    if (pCreate(&ctx, &backend_v2.header, nullptr) != FFX_API_RETURN_OK) {
        return fail("ffxCreateContext(V2) failed");
    }
    pStats(&stats);
    if (stats.create_calls != 1 || stats.last_create_backend_type != FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12) {
        return fail("ffxCreateContext(V2) did not normalize type");
    }

    // 3. Query writeback
    pReset();
    FfxQueryDescUpscaleGetResourceRequirements req_q{{FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS, nullptr}, 0, 0};
    FfxQueryGetProviderVersion ver_q{{FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION, &req_q.header}, 0, nullptr};
    if (pQuery(&ctx, &ver_q.header) != FFX_API_RETURN_OK) return fail("ffxQuery failed");
    if (ver_q.versionId != 0xCAFEBABE12345678ull || req_q.required_resources != 0xA5A50001ull ||
        req_q.optional_resources != 0x5A5A0002ull) {
        return fail("ffxQuery writeback mismatch");
    }

    // 4. Dispatch unwrapping
    pReset();
    FfxDispatchDescUpscale disp{};
    disp.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    disp.commandList = list.Get();
    disp.color.resource = color_res.Get();
    disp.output.resource = output_res.Get();
    if (pDispatch(&ctx, &disp.header) != FFX_API_RETURN_OK) return fail("ffxDispatch failed");
    pStats(&stats);
    if (stats.dispatch_calls != 1 || !stats.last_dispatch_cmd_list || !stats.last_dispatch_color ||
        !stats.last_dispatch_output) {
        return fail("ffxDispatch did not forward commandList or resources");
    }

    // 5. Negative control: unsupported node type in chain
    pReset();
    FfxApiHeader bad_node{0xdeadbeefull, nullptr};
    FfxQueryGetProviderVersion bad_ver{{FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION, &bad_node}, 0x1111222233334444ull, nullptr};
    if (pCreate(&ctx, &bad_node, nullptr) == FFX_API_RETURN_OK) return fail("ffxCreateContext accepted bad node");
    if (pConfigure(&ctx, &bad_node) == FFX_API_RETURN_OK) return fail("ffxConfigure accepted bad node");
    if (pQuery(&ctx, &bad_ver.header) == FFX_API_RETURN_OK) return fail("ffxQuery accepted bad node");
    if (bad_ver.versionId != 0x1111222233334444ull) return fail("ffxQuery mutated output on error");
    FfxDispatchDescUpscale bad_disp = disp;
    bad_disp.header.pNext = &bad_node;
    if (pDispatch(&ctx, &bad_disp.header) == FFX_API_RETURN_OK) return fail("ffxDispatch accepted bad node");
    pStats(&stats);
    if (stats.create_calls || stats.configure_calls || stats.query_calls || stats.dispatch_calls) {
        return fail("Mock provider was called despite invalid chain");
    }

    // 6. Negative control: chain exceeding kMaxNodes (16)
    pReset();
    FfxOverrideVersion chain_nodes[20]{};
    for (int i = 0; i < 20; ++i) {
        chain_nodes[i].header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
        chain_nodes[i].header.pNext = (i + 1 < 20) ? &chain_nodes[i + 1].header : nullptr;
    }
    if (pConfigure(&ctx, &chain_nodes[0].header) == FFX_API_RETURN_OK) {
        return fail("ffxConfigure accepted oversized chain");
    }
    pStats(&stats);
    if (stats.configure_calls != 0) return fail("Mock provider called on oversized chain");

    pDestroy(&ctx, nullptr);
    std::printf("ffx_upscaler_proxy_check PASS\n");
    return 0;
}
