// Desktop readback for flat parameters in tools/startup/gfx2hlsl.py (v_interp_mov_f32, #1259).
//
// Draws one pixel with a translated vertex and pixel stage and returns the four 32-bit words of
// the colour. The entry constants (cbuffer entry : register(b0)) are visible to both stages, because
// the translated vertex stage reads ud0, the rectangle-list switch; they are all 0 here (plain
// triangles) unless the caller passes four words. The target is R32G32B32A32_FLOAT, so the readback is the raw words the pixel stage
// exported. With srv_words, a root SRV at t0 binds an upload buffer that holds those words, for a
// pixel stage that loads scalars from a root address. With atomic_count, a pixel-visible UAV table
// at u0 binds a zero-initialized raw counter DWORD and copies its final value back.
#include "desktop_gpu.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {
constexpr UINT entry_constants = 4;  // ud0..ud3 of the fixture's manifest

std::vector<char> read_blob(const char* path)
{
    std::ifstream file(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (!file.good() && !file.eof()) throw std::runtime_error(std::string("Cannot read ") + path);
    if (bytes.empty()) throw std::runtime_error(std::string("Empty shader ") + path);
    return bytes;
}
}  // namespace

void check_startup_flat_param(ID3D12Device* device, const char* vertex_path, const char* pixel_path,
                              std::uint32_t* words, UINT width, UINT height,
                              D3D12_CULL_MODE cull, BOOL front_ccw, UINT vertices,
                              const std::uint32_t* constants, const std::uint32_t* srv_words, UINT srv_count,
                              std::uint32_t* atomic_count)
{
    const auto vs = read_blob(vertex_path);
    const auto ps = read_blob(pixel_path);

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants = {0, 0, entry_constants};
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    UINT num_params = 1;
    UINT srv_slot = 0, uav_slot = 0;
    if (srv_count) {
        srv_slot = num_params++;
        params[srv_slot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[srv_slot].Descriptor = {0, 0};
        params[srv_slot].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    const D3D12_DESCRIPTOR_RANGE counter_range{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};
    if (atomic_count) {
        uav_slot = num_params++;
        params[uav_slot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[uav_slot].DescriptorTable = {1, &counter_range};
        params[uav_slot].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    D3D12_ROOT_SIGNATURE_DESC rs{};
    rs.NumParameters = num_params;
    rs.pParameters = params;
    ComPtr<ID3DBlob> signature, errors;
    if (FAILED(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &signature, &errors)))
        throw std::runtime_error(errors ? static_cast<const char*>(errors->GetBufferPointer())
                                        : "Serialize flat parameter root signature");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(), IID_PPV_ARGS(&root)),
          "Create flat parameter root signature");

    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root.Get();
    pd.VS = {vs.data(), vs.size()};
    pd.PS = {ps.data(), ps.size()};
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = UINT_MAX;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = cull;
    pd.RasterizerState.FrontCounterClockwise = front_ccw;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    pd.SampleDesc.Count = 1;
    ComPtr<ID3D12PipelineState> pipeline;
    check(device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pipeline)), "Create flat parameter PSO");

    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = width;
    rd.Height = height;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    rd.SampleDesc.Count = 1;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    const D3D12_CLEAR_VALUE clear{DXGI_FORMAT_R32G32B32A32_FLOAT, {-1.0f, -1.0f, -1.0f, -1.0f}};
    const auto target = resource(device, rd, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RENDER_TARGET, &clear);
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 readback_size = 0;
    device->GetCopyableFootprints(&rd, 0, 1, 0, &footprint, nullptr, nullptr, &readback_size);
    constexpr auto counter_size = sizeof(std::uint32_t);
    const auto total_readback = readback_size + (atomic_count ? counter_size : 0);
    const auto readback = make_buffer(device, total_readback, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE};
    ComPtr<ID3D12DescriptorHeap> rtvs;
    check(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvs)), "Create flat parameter RTV heap");
    const auto rtv = rtvs->GetCPUDescriptorHandleForHeapStart();
    device->CreateRenderTargetView(target.Get(), nullptr, rtv);

    ComPtr<ID3D12Resource> srv;
    if (srv_count) {
        srv = make_buffer(device, srv_count * sizeof(*srv_words), D3D12_HEAP_TYPE_UPLOAD,
                          D3D12_RESOURCE_STATE_GENERIC_READ);
        void* bytes = nullptr;
        const D3D12_RANGE no_reads{0, 0};
        check(srv->Map(0, &no_reads, &bytes), "Map flat parameter root SRV");
        std::memcpy(bytes, srv_words, srv_count * sizeof(*srv_words));
        srv->Unmap(0, nullptr);
    }

    ComputeCommands commands(device, pipeline.Get(), D3D12_COMMAND_LIST_TYPE_DIRECT);
    auto* list = commands.list.Get();
    list->ClearRenderTargetView(rtv, clear.Color, 0, nullptr);
    list->SetGraphicsRootSignature(root.Get());
    const std::uint32_t zeros[entry_constants] = {0, 0, 0, 0};
    list->SetGraphicsRoot32BitConstants(0, entry_constants, constants ? constants : zeros, 0);
    if (srv) list->SetGraphicsRootShaderResourceView(srv_slot, srv->GetGPUVirtualAddress());
    ComPtr<ID3D12Resource> counter, upload;
    ComPtr<ID3D12DescriptorHeap> counter_heap;
    if (atomic_count) {
        counter = make_buffer(device, counter_size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        upload = make_buffer(device, counter_size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mapped = nullptr;
        const D3D12_RANGE none{0, 0};
        check(upload->Map(0, &none, &mapped), "Map pixel counter upload");
        std::memcpy(mapped, zeros, counter_size);
        upload->Unmap(0, nullptr);
        list->CopyBufferRegion(counter.Get(), 0, upload.Get(), 0, counter_size);
        transition(list, counter.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const D3D12_DESCRIPTOR_HEAP_DESC views{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                             D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        check(device->CreateDescriptorHeap(&views, IID_PPV_ARGS(&counter_heap)), "Create pixel counter UAV heap");
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = DXGI_FORMAT_R32_TYPELESS;
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.NumElements = 1;
        uav.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(counter.Get(), nullptr, &uav, counter_heap->GetCPUDescriptorHandleForHeapStart());
        ID3D12DescriptorHeap* heaps[] = {counter_heap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetGraphicsRootDescriptorTable(uav_slot, counter_heap->GetGPUDescriptorHandleForHeapStart());
    }
    const D3D12_VIEWPORT viewport{0, 0, static_cast<float>(width), static_cast<float>(height), 0, 1};
    const D3D12_RECT scissor{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    list->RSSetViewports(1, &viewport);
    list->RSSetScissorRects(1, &scissor);
    list->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->DrawInstanced(vertices, 1, 0, 0);
    transition(list, target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION out{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    out.PlacedFootprint = footprint;
    D3D12_TEXTURE_COPY_LOCATION in{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    list->CopyTextureRegion(&out, 0, 0, 0, &in, nullptr);
    if (atomic_count) {
        transition(list, counter.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(readback.Get(), readback_size, counter.Get(), 0, counter_size);
    }
    commands.submit_and_wait(device);

    void* mapped = nullptr;
    const D3D12_RANGE read{0, static_cast<SIZE_T>(total_readback)};
    const D3D12_RANGE none{0, 0};
    check(readback->Map(0, &read, &mapped), "Map flat parameter readback");
    const auto* first = static_cast<const std::uint8_t*>(mapped) + footprint.Offset;
    for (UINT y = 0; y < height; ++y) {
        std::memcpy(words + size_t(y) * width * 4, first + size_t(y) * footprint.Footprint.RowPitch,
                    size_t(width) * 4 * sizeof(*words));
    }
    if (atomic_count)
        std::memcpy(atomic_count, static_cast<const std::uint8_t*>(mapped) + readback_size, counter_size);
    readback->Unmap(0, &none);
    std::printf("startup_flat_param words=%08x,%08x,%08x,%08x\n", words[0], words[1], words[2], words[3]);
}
