#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

using Microsoft::WRL::ComPtr;

namespace {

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
using PfnFfxPrePostSync = void(__stdcall*)(void* guest_list, const void* const* guest_resources,
                                           const std::uint32_t* states, std::uint32_t count);

int fail(const char* msg, HRESULT hr = S_OK)
{
    std::fprintf(stderr, "ffx_upscaler_sync_warp FAIL: %s (hr=0x%08lx)\n", msg, static_cast<unsigned long>(hr));
    return 1;
}

}  // namespace

int main()
{
    SetEnvironmentVariableA("X2W_D3D12_DEBUG", "1");
    SetEnvironmentVariableA("X2W_D3D12_WARP", "1");

    HMODULE d3d12_xs = LoadLibraryA("d3d12_xs.dll");
    if (!d3d12_xs) return fail("LoadLibraryA(d3d12_xs.dll) failed");

    auto pD3D12XboxCreateDevice =
        reinterpret_cast<PfnD3D12XboxCreateDevice>(GetProcAddress(d3d12_xs, "D3D12XboxCreateDevice"));
    auto pPreSync = reinterpret_cast<PfnFfxPrePostSync>(GetProcAddress(d3d12_xs, "x2w_d3d12_ffx_pre_dispatch"));
    auto pPostSync = reinterpret_cast<PfnFfxPrePostSync>(GetProcAddress(d3d12_xs, "x2w_d3d12_ffx_post_dispatch"));
    if (!pD3D12XboxCreateDevice || !pPreSync || !pPostSync) {
        return fail("Missing required exports from d3d12_xs.dll");
    }

    ComPtr<IDXGIFactory4> factory;
    HRESULT hr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (FAILED(hr)) return fail("CreateDXGIFactory1 failed", hr);

    ComPtr<IDXGIAdapter> warp_adapter;
    hr = factory->EnumWarpAdapter(IID_PPV_ARGS(&warp_adapter));
    if (FAILED(hr)) return fail("EnumWarpAdapter failed", hr);

    ComPtr<ID3D12Device> device;
    hr = pD3D12XboxCreateDevice(warp_adapter.Get(), nullptr, IID_PPV_ARGS(&device));
    if (FAILED(hr)) return fail("d3d12_xs D3D12XboxCreateDevice(WARP) failed", hr);

    D3D12_COMMAND_QUEUE_DESC qdesc{};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandQueue> queue;
    hr = device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&queue));
    if (FAILED(hr)) return fail("CreateCommandQueue failed", hr);

    ComPtr<ID3D12CommandAllocator> alloc;
    hr = device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc));
    if (FAILED(hr)) return fail("CreateCommandAllocator failed", hr);

    ComPtr<ID3D12GraphicsCommandList> list;
    hr = device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list));
    if (FAILED(hr)) return fail("CreateCommandList failed", hr);

    D3D12_HEAP_PROPERTIES heap_props{};
    heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC depth_desc{};
    depth_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    depth_desc.Width = 64;
    depth_desc.Height = 64;
    depth_desc.DepthOrArraySize = 1;
    depth_desc.MipLevels = 1;
    depth_desc.Format = DXGI_FORMAT_D32_FLOAT;
    depth_desc.SampleDesc.Count = 1;
    depth_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

    ComPtr<ID3D12Resource> depth_res;
    hr = device->CreateCommittedResource(&heap_props, D3D12_HEAP_FLAG_NONE, &depth_desc, D3D12_RESOURCE_STATE_COMMON,
                                         nullptr, IID_PPV_ARGS(&depth_res));
    if (FAILED(hr)) return fail("CreateCommittedResource(depth) failed", hr);

    D3D12_DESCRIPTOR_HEAP_DESC dsv_heap_desc{};
    dsv_heap_desc.NumDescriptors = 1;
    dsv_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    ComPtr<ID3D12DescriptorHeap> dsv_heap;
    hr = device->CreateDescriptorHeap(&dsv_heap_desc, IID_PPV_ARGS(&dsv_heap));
    if (FAILED(hr)) return fail("CreateDescriptorHeap(DSV) failed", hr);

    const D3D12_CPU_DESCRIPTOR_HANDLE dsv_handle = dsv_heap->GetCPUDescriptorHandleForHeapStart();
    device->CreateDepthStencilView(depth_res.Get(), nullptr, dsv_handle);

    D3D12_ROOT_PARAMETER root_param{};
    root_param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    root_param.Constants.Num32BitValues = 1;
    D3D12_ROOT_SIGNATURE_DESC root_desc{};
    root_desc.NumParameters = 1;
    root_desc.pParameters = &root_param;
    ComPtr<ID3DBlob> root_blob;
    ComPtr<ID3DBlob> root_err;
    hr = D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &root_blob, &root_err);
    if (FAILED(hr)) return fail("D3D12SerializeRootSignature failed", hr);
    ComPtr<ID3D12RootSignature> compute_root;
    hr = device->CreateRootSignature(0, root_blob->GetBufferPointer(), root_blob->GetBufferSize(),
                                     IID_PPV_ARGS(&compute_root));
    if (FAILED(hr)) return fail("CreateRootSignature failed", hr);

    // 1. Bind a compute root signature and move depth_res to DEPTH_WRITE via d3d12_xs ClearDepthStencilView.
    list->SetComputeRootSignature(compute_root.Get());
    list->ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);

    // 2. Simulate ffxDispatch: pre_sync transitions depth_res to NON_PIXEL_SHADER_RESOURCE,
    //    then post_sync records that FFX left it in NON_PIXEL_SHADER_RESOURCE and restores compute root/PSO.
    const void* res_ptrs[1] = {depth_res.Get()};
    const std::uint32_t ffx_states[1] = {D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    pPreSync(list.Get(), res_ptrs, ffx_states, 1);
    pPostSync(list.Get(), res_ptrs, ffx_states, 1);

    // 3. Subsequent SetComputeRoot32BitConstant (without re-binding SetComputeRootSignature) and
    //    ClearDepthStencilView must work cleanly.
    list->SetComputeRoot32BitConstant(0, 42, 0);
    list->ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);

    hr = list->Close();
    if (FAILED(hr)) return fail("CommandList::Close failed", hr);

    ID3D12CommandList* lists[] = {list.Get()};
    queue->ExecuteCommandLists(1, lists);

    ComPtr<ID3D12Fence> fence;
    hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    if (FAILED(hr)) return fail("CreateFence failed", hr);

    hr = queue->Signal(fence.Get(), 1);
    if (FAILED(hr)) return fail("Queue::Signal failed", hr);

    if (fence->GetCompletedValue() < 1) {
        HANDLE ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        fence->SetEventOnCompletion(1, ev);
        WaitForSingleObject(ev, 5000);
        CloseHandle(ev);
    }

    std::printf("ffx_upscaler_sync_warp PASS\n");
    return 0;
}
