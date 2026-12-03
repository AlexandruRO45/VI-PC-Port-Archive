#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "desktop_gpu.h"
#include "xmem_section_lease.h"
#include "startup_stubs/rect_indirect_args.h"
#include "startup_stubs/mesh57_profile.h"
#include "startup_stubs/plane_compositor.h"
#include "startup_indirect_mesh_mesh.h"
#include "startup_indirect_mesh_amplify.h"
#include "startup_indirect_mesh_amplified_mesh.h"
#include "startup_indirect_mesh_pixel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

extern "C" __declspec(dllimport) HRESULT WINAPI D3D12XboxCreateDevice(IUnknown*, const void*, REFIID, void**);
extern "C" __declspec(dllimport) BOOL x2w_d3d12_distinct_rect_scratch(void*, void*);
extern "C" __declspec(dllimport) std::size_t x2w_d3d12_census_report(char* out, std::size_t capacity);
extern "C" __declspec(dllimport) void x2w_d3d12_mesh57_profile_stats(LONG* lookups, LONG* opens);
extern "C" __declspec(dllimport) std::uint64_t x2w_d3d12_snapshot_pool_used();
extern "C" __declspec(dllimport) BOOL x2w_d3d12_resource_index_probe(void*);
extern "C" __declspec(dllimport) BOOL x2w_d3d12_fixture_wait_mesh57_targets(DWORD timeout);

#if defined(OFFSCREEN_AGILITY_620)
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = 620;
__declspec(dllexport) const char* D3D12SDKPath = ".\\D3D12\\";
}
#endif

// Supply title memory only for the next committed input in the slot 57 fixture.
static thread_local void* mesh57_title_memory;
static void* WINAPI take_mesh57_title_memory(SIZE_T size, ULONGLONG)
{
    void* memory = mesh57_title_memory;
    mesh57_title_memory = nullptr;
    return size <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT ? memory : nullptr;
}
extern "C" __declspec(dllexport) void* __XMemAllocationHooks__[2] = {
    reinterpret_cast<void*>(&take_mesh57_title_memory), nullptr};

namespace {
using Microsoft::WRL::ComPtr;
using Words = std::array<std::uint32_t, 9>;
constexpr UINT width = 4, height = 2;
constexpr auto format = DXGI_FORMAT_R8G8B8A8_UNORM;
constexpr std::uint32_t black = 0xff000000, red = 0xff0000ff, green = 0xff00ff00;
constexpr Words initial{0xa5a5a5a5, 0, 0, 0, 0, 0, 0x5a5a5a5a, 0x12345678, 0x9abcdef0};
constexpr std::array<std::uint16_t, 10> indices{99, 99, 99, 0, 1, 2, 3, 4, 5, 99};
constexpr std::array<std::uint32_t, 10> wide_indices{99, 99, 99, 0, 1, 2, 3, 4, 5, 99};
constexpr UINT argument_offset = sizeof(std::uint32_t);
constexpr UINT64 replay_copy_offset = 0xbfffa0, replay_copy_bytes = 0x44;

constexpr char shader[] = R"(
RWByteAddressBuffer data : register(u0);
ByteAddressBuffer retained_input : register(t0);
[numthreads(1,1,1)]
void consume_retained_compute_root() {
    data.Store(0, retained_input.Load(0));
}

[numthreads(1, 1, 1)]
void write_left() {
    data.Store4(4, uint4(3, 1, 1, 0));
    data.Store(20, 0);
}

[numthreads(1, 1, 1)]
void write_right() {
    data.Store4(4, uint4(3, 1, 4, 0));
    data.Store(20, 0);
}

[numthreads(1, 1, 1)]
void write_indexed_base() {
    data.Store4(8, uint4(3, 1, 1, 3));
    data.Store(24, 0);
}

[numthreads(1, 1, 1)]
void write_four_rectangle_indices() {
    data.Store4(4, uint4(4, 1, 1, 0));
    data.Store(20, 0);
}

[numthreads(1, 1, 1)]
void write_indexed_overrun() {
    data.Store4(8, uint4(3, 1, 1, 5));
    data.Store(24, 0);
}

[numthreads(1, 1, 1)]
void write_one_triangle() {
    data.Store4(4, uint4(3, 1, 0, 0));
}

[numthreads(1, 1, 1)]
void write_two_triangles() {
    data.Store4(4, uint4(6, 1, 0, 0));
}

[numthreads(1, 1, 1)]
void write_buffer_colour() {
    data.Store(16, 0xff00ff00u);
    data.Store(32, 0xff0000ffu);
}

[numthreads(1, 1, 1)]
void write_large_buffer_colour() {
    data.Store(0x100000c, 0xff00ff00u);
    data.Store(0x100001c, 0xff0000ffu);
}

[numthreads(1, 1, 1)]
void write_replay_colour() {
    data.Store(0, 0xff00ff00u);
    data.Store(4, 0xff00ff00u);
    data.Store4(0xbfffa0, uint4(0xff00ff00u, 0xff0000ffu, 0, 0));
    data.Store4(0xbfffb0, uint4(0, 0, 0, 0));
    data.Store4(0xbfffc0, uint4(0, 0, 0, 0));
    data.Store4(0xbfffd0, uint4(0, 0, 0, 0));
    data.Store(0xbfffe0, 0);
}

[numthreads(1, 1, 1)]
void write_one_mesh_group() {
    data.Store3(4, uint3(1, 1, 1));
}

[numthreads(1, 1, 1)]
void write_two_mesh_groups() {
    data.Store3(4, uint3(2, 1, 1));
}

[numthreads(1, 1, 1)]
void initialize_mesh_record() {
    data.Store4(0, uint4(0, 1, 1, 0));
}

[numthreads(2, 1, 1)]
void append_mesh_groups() {
    uint previous;
    data.InterlockedAdd(0, 1u, previous);
}

[numthreads(1, 1, 1)]
void write_one_rect() {
    data.Store4(4, uint4(3, 1, 0, 0));
}

[numthreads(1, 1, 1)]
void write_two_rects() {
    data.Store4(4, uint4(6, 1, 0, 0));
}

[numthreads(1, 1, 1)]
void write_overflowing_rects() {
    data.Store4(4, uint4(0xffffffff, 1, 0, 0));
}

struct Varying {
    float4 position : SV_Position;
    nointerpolation uint side : SIDE;
};

Varying vertex(uint id : SV_VertexID) {
    Varying result;
    uint corner = id % 3;
    result.position = float4(corner == 2 ? 3 : -1, corner == 1 ? 3 : -1, 0, 1);
    result.side = id / 3;
    return result;
}

// One rectangle is three console vertices (bottom-left, bottom-right, top-right); the desktop draw spends six
// vertices on it: the triangles (v0, v1, v2) and (v0, v2, v3) with v3 = v0 + v2 - v1.
Varying vertex_rect(uint id : SV_VertexID) {
    Varying result;
    const uint rect = id / 6;
    // No local array indexed by SV_VertexID: some Gen9 drivers mis-lower that. The corner sequence
    // 0,1,2,0,2,3 is computed with plain arithmetic and the corner is picked with scalar selects.
    const uint k = id % 6;
    const uint c = (k < 3u) ? k : ((k == 3u) ? 0u : (k - 2u));
    const float x0 = (rect == 0) ? -1.0 : 0.0;
    const float x1 = (rect == 0) ? 0.0 : 1.0;
    // v0 = (x0, -1), v1 = (x1, -1), v2 = (x1, 1), v3 = v0 + v2 - v1 = (x0, 1)
    const float x = (c == 0u || c == 3u) ? x0 : x1;
    const float y = (c >= 2u) ? 1.0 : -1.0;
    result.position = float4(x, y, 0, 1);
    result.side = rect;
    return result;
}

float4 pixel(Varying input) : SV_Target {
    if (input.side == 0 && input.position.x < 2) return float4(1, 0, 0, 1);
    if (input.side == 1 && input.position.x >= 2) return float4(0, 1, 0, 1);
    discard;
    return float4(0, 0, 0, 1);
}
cbuffer entry : register(b0) { uint ud0; uint ud1; uint ud2; };
Texture2D<float4> translated_texture : register(t0);
ByteAddressBuffer translated_buffer : register(t0);
Texture2D<float4> translated_indexed_texture : register(t1);

float4 translated_vertex(uint id : SV_VertexID) : SV_Position {
    return float4(id == 2 ? 3 : -1, id == 1 ? 3 : -1, 0, 1);
}

float4 translated_vertex_with_start(uint id : SV_VertexID) : SV_Position {
    return translated_vertex(id + ud1);
}

float4 translated_pixel() : SV_Target {
    return translated_texture.Load(int3(0, 0, 0));
}

float4 translated_buffer_pixel() : SV_Target {
    uint value = translated_buffer.Load(ud2);
    return float4(value & 255, (value >> 8) & 255, (value >> 16) & 255, 255) / 255.0;
}

float4 translated_buffer_tail_pixel() : SV_Target {
    uint value = translated_buffer.Load(0x100000c);
    return float4(value & 255, (value >> 8) & 255, (value >> 16) & 255, 255) / 255.0;
}

struct RectVarying {
    float4 pos : SV_Position;
    float4 uv : PARAM0;
    nointerpolation uint4 flat : FPARAM0;
};
RectVarying translated_rect_vertex(uint id : SV_VertexID) {
    RectVarying o = (RectVarying)0;
    if (ud0) return o;
    const uint offset = (id + ud1) * ud2;
    o.pos = asfloat(translated_buffer.Load4(offset));
    const uint uv = translated_buffer.Load(offset + 16);
    o.uv.xy = float2(f16tof32(uv & 65535), f16tof32(uv >> 16));
    o.flat.x = translated_buffer.Load(offset + 20);
    return o;
}
float4 translated_rect_pixel(RectVarying input) : SV_Target {
    const float2 quantizedUv = floor(input.uv.xy * 255 + .5) / 255;
    return float4(quantizedUv, float(input.flat.x) / 255, 1);
}

Varying translated_indexed_vertex(uint id : SV_VertexID) {
    return vertex(translated_buffer.Load((id + ud1) * ud2));
}

float4 translated_indexed_pixel(Varying input) : SV_Target {
    if ((input.side == 0 && input.position.x < 2) || (input.side == 1 && input.position.x >= 2))
        return translated_indexed_texture.Load(int3(0, 0, 0));
    discard;
    return 0;
}

)";

template <typename Method>
Method slot(IUnknown* object, unsigned index)
{
    return reinterpret_cast<Method>((*reinterpret_cast<void***>(object))[index]);
}

template <typename T>
ComPtr<T> native_object(ID3D12Device* device, ID3D12Device* guest, IUnknown* object, bool allow_missing = false)
{
    // The guest forwards SetPrivateDataInterface with the underlying desktop argument.
    constexpr GUID key{0x18097577, 0x0a4a, 0x427c, {0xac, 0xd5, 0xac, 0x1d, 0x98, 0x90, 0x65, 0x85}};
    check(guest->SetPrivateDataInterface(key, object), "publish underlying object");
    ComPtr<IUnknown> stored;
    UINT bytes = sizeof(IUnknown*);
    const HRESULT read = device->GetPrivateData(key, &bytes, stored.GetAddressOf());
    check(guest->SetPrivateDataInterface(key, nullptr), "clear underlying object");
    if (allow_missing && (read == DXGI_ERROR_NOT_FOUND || (SUCCEEDED(read) && !stored))) return {};
    check(read, "retrieve underlying object");
    ComPtr<T> result;
    check(stored.As(&result), "query underlying object");
    return result;
}

ComPtr<ID3DBlob> compile(const char* entry, const char* profile)
{
    ComPtr<ID3DBlob> code, errors;
    const HRESULT hr = D3DCompile(shader, sizeof(shader) - 1, nullptr, nullptr, nullptr, entry, profile, 0, 0,
                                  &code, &errors);
    if (FAILED(hr) && errors) std::fprintf(stderr, "%s\n", static_cast<const char*>(errors->GetBufferPointer()));
    check(hr, entry);
    return code;
}

ComPtr<ID3D12RootSignature> create_root(ID3D12Device* device, const D3D12_ROOT_SIGNATURE_DESC& desc,
                                       ComPtr<ID3DBlob>* serialized = nullptr)
{
    ComPtr<ID3DBlob> code;
    check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &code, nullptr), "serialize root");
    ComPtr<ID3D12RootSignature> root;
    check(device->CreateRootSignature(0, code->GetBufferPointer(), code->GetBufferSize(), IID_PPV_ARGS(&root)),
          "create root");
    if (serialized) *serialized = code;
    return root;
}

enum class TableSample { texture, buffer, buffer_tail };

ComPtr<IUnknown> translated_pipeline(ID3D12Device* guest, ID3D12RootSignature* root, ID3DBlob* root_blob,
                                    bool needs_start, TableSample sample = TableSample::texture, bool indexed = false, bool rect = false)
{
    // The opaque guest programs identify synthetic cache entries. The actual bound shaders are source-built DXBC.
    constexpr char revision[] = "x2w-startup-shader-29";
    static std::uint32_t vertex_ids[]{0xe0000101, 0xe0000102, 0xe0000103};
    static std::uint32_t pixel_ids[]{0xe0000202, 0xe0000203, 0xe0000205};
    static std::uint32_t indexed_pixel_id = 0xe0000204;
    auto& vertex_id = vertex_ids[indexed ? 2 : needs_start];
    auto& pixel_id = indexed ? indexed_pixel_id : pixel_ids[static_cast<unsigned>(sample)];
    std::uint64_t key = 1469598103934665603ull;
    const auto add = [&key](const void* data, std::size_t bytes) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (std::size_t i = 0; i < bytes; ++i) key = (key ^ p[i]) * 1099511628211ull;
    };
    add(revision, sizeof(revision) - 1);
    add(&vertex_id, sizeof(vertex_id));
    add(&pixel_id, sizeof(pixel_id));
    add(root_blob->GetBufferPointer(), root_blob->GetBufferSize());
    char stem[32];
    std::snprintf(stem, sizeof(stem), "%016llx", static_cast<unsigned long long>(key));
    char directory[MAX_PATH];
    const DWORD size = GetEnvironmentVariableA("X2W_SHADER_CACHE", directory, MAX_PATH);
    check(size && size < MAX_PATH ? S_OK : E_FAIL, "find fixture cache");
    const std::string prefix = std::string(directory) + "\\" + stem;
    const auto write = [&](const char* suffix, const void* bytes, std::size_t count) {
        std::ofstream file(prefix + suffix, std::ios::binary | std::ios::trunc);
        file.write(static_cast<const char*>(bytes), count);
        check(file.good() ? S_OK : E_FAIL, "write fixture cache");
    };
    const auto vs = compile(rect ? "translated_rect_vertex" : indexed ? "translated_indexed_vertex" : needs_start ? "translated_vertex_with_start" : "translated_vertex", "vs_5_1");
    const char* table_pixels[]{"translated_pixel", "translated_buffer_pixel", "translated_buffer_tail_pixel"};
    const auto ps = compile(rect ? "translated_rect_pixel" : indexed ? "translated_indexed_pixel" : table_pixels[static_cast<unsigned>(sample)], "ps_5_1");
    write(".vs.cso", vs->GetBufferPointer(), vs->GetBufferSize());
    write(".ps.cso", ps->GetBufferPointer(), ps->GetBufferSize());
    constexpr char manifest[] = "x2w-manifest 1\nud 2\nudsrc 0 rect\nudsrc 1 basevertex\nsrv 0 tex2d table 0 0\nparams 0\ntargets 0\n";
    constexpr char buffer_manifest[] = "x2w-manifest 1\nud 3\nudsrc 0 rect\nudsrc 1 basevertex\nudsrc 2 stride 0\nsrv 0 buf table 0 0\nparams 0\ntargets 0\n";
    constexpr char indexed_manifest[] = "x2w-manifest 1\nud 3\nudsrc 0 rect\nudsrc 1 basevertex\nudsrc 2 stride 0\nsrv 0 buf vb 0\nsrv 1 tex2d table 0 0\nparams 1\ntargets 0\n";
    if (indexed) write(".txt", indexed_manifest, sizeof(indexed_manifest) - 1);
    else if (sample != TableSample::texture) write(".txt", buffer_manifest, sizeof(buffer_manifest) - 1);
    else write(".txt", manifest, sizeof(manifest) - 1);
    const std::array<UINT64, 0x300 / sizeof(UINT64)> desc{
        reinterpret_cast<UINT64>(root), 0, 0, 0, 0,
        reinterpret_cast<UINT64>(&vertex_id), sizeof(vertex_id), 0, 0,
        reinterpret_cast<UINT64>(&pixel_id), sizeof(pixel_id), 0};
    using Create = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
    ComPtr<IUnknown> result;
    check(slot<Create>(guest, 57)(guest, desc.data(), __uuidof(ID3D12PipelineState),
        reinterpret_cast<void**>(result.GetAddressOf())), "create translated guest pipeline");
    return result;
}

ComPtr<ID3D12PipelineState> writer_pipeline(ID3D12Device* device, ID3D12RootSignature* root, const char* entry)
{
    const auto cs = compile(entry, "cs_5_0");
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = root;
    desc.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
    ComPtr<ID3D12PipelineState> result;
    check(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&result)), "create writer pipeline");
    return result;
}

template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Kind, typename T>
struct alignas(void*) Subobject {
    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type = Kind;
    T value{};
};

enum class StreamDepth { none, writable, read_only };

template <D3D12_PIPELINE_STATE_SUBOBJECT_TYPE Stage, bool CacheControl = false>
ComPtr<IUnknown> guest_pipeline(ID3D12Device* guest, ID3D12RootSignature* root,
                               D3D12_SHADER_BYTECODE source, D3D12_SHADER_BYTECODE pixel,
                               D3D12_SHADER_BYTECODE amplification = {}, UINT targets = 1, StreamDepth depth = StreamDepth::none)
{
    using Depth = std::conditional_t<CacheControl, D3D12_DEPTH_STENCIL_DESC1, D3D12_DEPTH_STENCIL_DESC>;
    constexpr auto depth_type = CacheControl ? D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1
                                             : D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL;
    struct {
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, ID3D12RootSignature*> root;
        Subobject<Stage, D3D12_SHADER_BYTECODE> source;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, D3D12_SHADER_BYTECODE> ps;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, D3D12_RASTERIZER_DESC> raster;
        Subobject<depth_type, Depth> depth;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, D3D12_PRIMITIVE_TOPOLOGY_TYPE> topology;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, D3D12_RT_FORMAT_ARRAY> targets;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, DXGI_SAMPLE_DESC> samples;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, DXGI_FORMAT> dsv;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, D3D12_SHADER_BYTECODE> as;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, D3D12_BLEND_DESC> blend;
        Subobject<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, UINT> sample_mask;
    } stream;
    static_assert(offsetof(decltype(stream), as) == 16 + 24 + 24 + 48 + (CacheControl ? 64 : 56) + 8 + 40 + 16 + 8);
    stream.root.value = root;
    stream.source.value = source;
    stream.ps.value = pixel;
    stream.raster.value.FillMode = D3D12_FILL_MODE_SOLID;
    stream.raster.value.CullMode = D3D12_CULL_MODE_NONE;
    stream.raster.value.DepthClipEnable = TRUE;
    stream.depth.value.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    stream.depth.value.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    if (depth != StreamDepth::none) {
        stream.depth.value.DepthEnable = TRUE;
        if (depth == StreamDepth::writable)
            stream.depth.value.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        stream.depth.value.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        stream.dsv.value = DXGI_FORMAT_D16_UNORM;
    }
    stream.topology.value = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    std::fill_n(stream.targets.value.RTFormats, targets, format);
    stream.targets.value.NumRenderTargets = targets;
    stream.samples.value.Count = 1;
    stream.as.value = amplification;
    using Create = HRESULT (WINAPI*)(IUnknown*, const D3D12_PIPELINE_STATE_STREAM_DESC*, REFIID, void**);
    ComPtr<IUnknown> result;
    const auto create = [&](void* bytes, std::size_t size) {
        const D3D12_PIPELINE_STATE_STREAM_DESC desc{size, bytes};
        check(slot<Create>(guest, 86)(guest, &desc, __uuidof(ID3D12PipelineState),
                                     reinterpret_cast<void**>(result.GetAddressOf())), "create guest graphics pipeline");
    };
    if constexpr (CacheControl) {
        constexpr auto masks = offsetof(Depth, StencilWriteMask) + 1;
        constexpr auto faces = offsetof(Depth, FrontFace);
        constexpr auto write_mask = offsetof(D3D12_RENDER_TARGET_BLEND_DESC, RenderTargetWriteMask) + 1;
        const int padding = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_PADDING", nullptr, 0) ? 0xa5 : 0;
        std::memset(reinterpret_cast<unsigned char*>(&stream.depth.value) + masks, padding, faces - masks);
        for (auto& blend : stream.blend.value.RenderTarget) {
            blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
            blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_ZERO;
            blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            blend.LogicOp = D3D12_LOGIC_OP_NOOP;
            blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
            std::memset(reinterpret_cast<unsigned char*>(&blend) + write_mask, padding, sizeof(blend) - write_mask);
        }
        stream.sample_mask.value = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_SAMPLE_MASK", nullptr, 0)
            ? UINT_MAX ^ 1u : UINT_MAX;

        // Omit the amplification record from this cache profile.
        constexpr auto prefix = offsetof(decltype(stream), as);
        constexpr auto suffix = offsetof(decltype(stream), blend);
        alignas(void*) std::array<unsigned char, sizeof(stream) - sizeof(stream.as)> bytes;
        std::memcpy(bytes.data(), &stream, prefix);
        std::memcpy(bytes.data() + prefix, &stream.blend, sizeof(stream) - suffix);
        create(bytes.data(), bytes.size());
    } else {
        create(&stream, amplification.pShaderBytecode ? offsetof(decltype(stream), blend) : offsetof(decltype(stream), as));
    }
    return result;
}

struct FreeMemory {
    void operator()(void* pointer) const { VirtualFree(pointer, 0, MEM_RELEASE); }
};

struct PlacedBuffer {
    PlacedBuffer(ID3D12Device* device, ID3D12Device* guest, UINT width, D3D12_RESOURCE_FLAGS flags)
        : backing(VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE))
    {
        if (!backing) throw std::bad_alloc();
        // A deliberately unaligned placed address selects the runtime's committed stand-in.
        // Its GPU data is independent of the zero-filled guest virtual address.
        address = static_cast<char*>(backing.get()) + 4;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = width;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        desc.Flags = flags;
        using Place = HRESULT (WINAPI*)(IUnknown*, void*, const D3D12_RESOURCE_DESC*, UINT, const void*, REFIID, void**);
        check(slot<Place>(guest, 133)(guest, address, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, __uuidof(ID3D12Resource),
                                      reinterpret_cast<void**>(wrapped.GetAddressOf())), "place guest buffer");
        native = native_object<ID3D12Resource>(device, guest, wrapped.Get());
    }

    std::unique_ptr<void, FreeMemory> backing;
    void* address{};
    ComPtr<IUnknown> wrapped;
    ComPtr<ID3D12Resource> native;
};

ComPtr<IUnknown> begin_guest_list(ID3D12Device* guest, ID3D12CommandAllocator* allocator,
                                 D3D12_COMMAND_LIST_TYPE type = D3D12_COMMAND_LIST_TYPE_DIRECT)
{
    using CreateList = HRESULT (WINAPI*)(IUnknown*, const void*, IUnknown*, IUnknown*, REFIID, void**);
    const UINT list_desc[]{static_cast<UINT>(type), 2, 1, 0};
    ComPtr<IUnknown> result;
    check(slot<CreateList>(guest, 73)(guest, list_desc, allocator, nullptr, __uuidof(ID3D12GraphicsCommandList),
                                     reinterpret_cast<void**>(result.GetAddressOf())), "create guest command list");
    using Reset = HRESULT (WINAPI*)(IUnknown*, IUnknown*, void*, void*);
    check(slot<Reset>(result.Get(), 139)(result.Get(), allocator, nullptr, nullptr), "reset guest command list");
    return result;
}

void submit(ID3D12Device* device, ID3D12GraphicsCommandList* list)
{
    const D3D12_COMMAND_QUEUE_DESC desc{};
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "create queue");
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "create completion fence");
    ID3D12CommandList* submitted[]{list};
    queue->ExecuteCommandLists(1, submitted);
    check(queue->Signal(fence.Get(), 1), "signal completion fence");
    check(fence->SetEventOnCompletion(1, nullptr), "wait for completion");
    check(device->GetDeviceRemovedReason(), "GPU completion");
}

// The lease fixtures hold a writer queue behind a CPU-signalled gate while run() clears and reads back
// its targets. With NVIDIA driver 32.0.16.2124, releasing a queue during that hold blocks until the test
// times out when another process releases a queue during its own hold. Those clears and copies therefore
// share one DIRECT queue per device that lives until the process exits.
ID3D12CommandQueue* kept_direct_queue(ID3D12Device* device)
{
    static std::mutex lock;
    static std::vector<std::pair<ID3D12Device*, ComPtr<ID3D12CommandQueue>>> queues;
    const std::lock_guard guard(lock);
    for (const auto& [owner, queue] : queues)
        if (owner == device) return queue.Get();
    const D3D12_COMMAND_QUEUE_DESC desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
    ComPtr<ID3D12CommandQueue> queue;
    check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "create kept readback queue");
    queues.emplace_back(device, queue);
    return queue.Get();
}

struct MeshLeaseDraw {
    UINT64 address;
    IUnknown* queue;
    UINT expected;
    bool drop_recording = false;
    std::function<void(ID3D12Fence*)> queued;
    IUnknown* argument{};
    UINT64 argument_offset{};
    std::optional<UINT> expected_right;
    std::function<void()> before_submit;
};

// #3899b: the argument record a run hands to slot 61 instead of the arguments buffer it builds. `buffer` is the
// resource wrapper the shim inspects, `title` the page that wrapper's title_memory names, and `offset` where the
// 16-20 byte record starts inside it. The run writes the record there before recording and corrupts it after.
struct ArgumentSnapshot {
    IUnknown* buffer{};
    char* title{};
    UINT offset{};
};

// #3899b: a resource wrapper whose desktop object is gone while the wrapper still names title memory, the state
// the shim's "argument has no desktop resource" refusal names. Buffers never leave the desktop
// (RetireNever::buffer), so the reachable shape is a slot 133 title-memory texture released under
// X2W_D3D12_RELEASE_RETIRED: the retire drain clears own().real and keeps title_memory. The queue and its closed
// empty list exist only for that drain (a resource is queued on every registered queue's fence), and the title
// page stays the fixture's, so a run can write and overwrite the record the shim copies.
struct RetiredTitleArgument {
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<IUnknown> drain;
    std::unique_ptr<void, FreeMemory> title;
    IUnknown* dead{};
};

bool mesh_fence_reached(ID3D12Fence* fence, DWORD milliseconds)
{
    const auto deadline = GetTickCount64() + milliseconds;
    do {
        const auto completed = fence->GetCompletedValue();
        if (completed == 1) return true;
        if (completed == UINT64_MAX || GetTickCount64() >= deadline) return false;
        Sleep(1);
    } while (true);
}

void submit_wrapped(IUnknown* queue, IUnknown* list)
{
    using Execute = void (WINAPI*)(IUnknown*, UINT, IUnknown* const*);
    slot<Execute>(queue, 10)(queue, list ? 1u : 0u, list ? &list : nullptr);
}

bool retire_title_argument(ID3D12Device* guest, RetiredTitleArgument& out)
{
    const D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
    check(guest->CreateCommandQueue(&queue_desc, __uuidof(ID3D12CommandQueue),
        reinterpret_cast<void**>(out.queue.GetAddressOf())), "create retire queue for the missing-resource argument");
    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&out.allocator)),
        "create retire drain allocator");
    out.drain = begin_guest_list(guest, out.allocator.Get());
    check(slot<HRESULT (WINAPI*)(IUnknown*)>(out.drain.Get(), 9)(out.drain.Get()), "close retire drain list");
    out.title.reset(VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    if (!out.title) return false;
    const D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 4, 2, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0},
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
    using Place = HRESULT (WINAPI*)(IUnknown*, void*, const D3D12_RESOURCE_DESC*, UINT, const void*, REFIID, void**);
    ComPtr<IUnknown> texture;
    check(slot<Place>(guest, 133)(guest, out.title.get(), &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
        __uuidof(ID3D12Resource), reinterpret_cast<void**>(texture.GetAddressOf())), "place the retired argument texture");
    // The wrapper is never freed, so the raw pointer stays valid after the final Release leaves the class.
    out.dead = texture.Get();
    texture.Reset();
    for (unsigned attempt = 0; attempt < 200 && x2w_d3d12_resource_index_probe(out.dead); ++attempt) {
        submit_wrapped(out.queue.Get(), out.drain.Get());
        Sleep(1);
    }
    // The drain erases the title address from the resource index only after it cleared own().real, so a false
    // answer is what makes the run's missing-resource refusal the one under test.
    if (x2w_d3d12_resource_index_probe(out.dead)) {
        std::fprintf(stderr, "retired argument texture kept its desktop object\n");
        return false;
    }
    return true;
}

// Two runs on two threads share one guest device, whose recording state is not meant to be driven from two threads
// at once. The gate serializes everything except the GPU phase and releases both submits together, so the two
// queues run their conversions at the same time.
struct Gate {
    std::mutex state;
    std::mutex wait_lock;
    std::condition_variable changed;
    IUnknown* first = nullptr;
    unsigned generation = 0;
    bool aborted = false;
    bool meet(IUnknown* list) {
        std::unique_lock<std::mutex> guard(wait_lock);
        if (aborted) return false;
        if (first) {
            if (!x2w_d3d12_distinct_rect_scratch(first, list)) {
                std::fprintf(stderr, "rectangle scratch is missing or shared between recordings\n");
                aborted = true;
            }
            first = nullptr;
            ++generation;
            changed.notify_all();
            return !aborted;
        }
        first = list;
        const unsigned mine = generation;
        changed.wait(guard, [&] { return aborted || generation != mine; });
        return !aborted;
    }
    void abort() {
        std::lock_guard<std::mutex> guard(wait_lock);
        aborted = true;
        changed.notify_all();
    }
};

enum class Refusal { none, index_upload_cross, index_upload_foreign, index_upload_unaligned, index_unregistered,
                     alias_no_heap, alias_overlaps, alias_cross_page, alias_off, invalid_index, short_argument, missing_viewport, wrong_root, missing_texture, start_vertex,
                     insufficient_table_range, copied_table_buffer, upload_range_crossing, unproven_copy,
                     indexed_base_overrun, indexed_vertex_range, invalid_mesh_tag,
                     rect_bad_index, rect_bad_count, rect_bad_w, rect_bad_shape,
                     mesh_pixel_array, mesh_pixel_hole, mesh_wrong_heap_format, mesh_empty_heap_slot, mesh_outside_heap, mesh_short_table, mesh_bad_root_address, incomplete_mesh_constants, mesh_attachment_count, mesh_pending, overflowing_count, rect_live_compute,
                     mesh_bad_input, index_snapshot_off, index_snapshot_bound, index_snapshot_unreadable,
                     argument_snapshot_off, argument_snapshot_unreadable };
enum class DrawKind { indexed, vertices, mesh, indexed_rect, rect };

ComPtr<ID3D12Resource> make_gpu_table_buffer(ID3D12Device* guest, UINT64 bytes)
{
    const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
    const D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
        D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    using Create = HRESULT (WINAPI*)(IUnknown*, const D3D12_HEAP_PROPERTIES*, UINT, const D3D12_RESOURCE_DESC*,
        UINT, const void*, void*, UINT, const void*, REFIID, void**);
    ComPtr<ID3D12Resource> result;
    check(slot<Create>(guest, 127)(guest, &props, 0, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, nullptr,
        0, nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(result.GetAddressOf())), "create GPU table buffer");
    return result;
}

struct TranslatedDrawFixture {
    TranslatedDrawFixture(ID3D12Device* guest, std::uint32_t colour, ID3D12Device* desktop = nullptr,
                          bool short_view = false, bool copied = false, bool replay = false, bool allow_rt = false,
                          UINT committed_bytes = 64)
        : wrong_root(create_root(guest, {0, nullptr, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE})),
          backing(VirtualAlloc(nullptr, 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE))
    {
        if (!backing) throw std::bad_alloc();
        if (desktop && !copied) {
            sampled = make_gpu_table_buffer(guest, committed_bytes);
        } else {
            const D3D12_RESOURCE_DESC desc = copied ?
                D3D12_RESOURCE_DESC{D3D12_RESOURCE_DIMENSION_BUFFER, 0, replay ? replay_copy_bytes : 64u, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                                    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS} :
                D3D12_RESOURCE_DESC{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, allow_rt ? width : 1u, allow_rt ? height : 1u, 1, 1, format, {1, 0},
                                    D3D12_TEXTURE_LAYOUT_UNKNOWN, allow_rt ? D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET : D3D12_RESOURCE_FLAG_NONE};
            auto* address = static_cast<unsigned char*>(backing.get()) + (copied ? 16 : 0);
            std::memcpy(address + (replay ? 4 : copied ? 32 : 0), &colour, sizeof(colour));
            using Place = HRESULT (WINAPI*)(IUnknown*, void*, const D3D12_RESOURCE_DESC*, UINT, const void*, REFIID, void**);
            check(slot<Place>(guest, 133)(guest, address, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                __uuidof(ID3D12Resource), reinterpret_cast<void**>(sampled.GetAddressOf())), "place sampled resource");
        }
        if (desktop) gpu_buffer = native_object<ID3D12Resource>(desktop, guest, sampled.Get());
        const struct {
            D3D12_DESCRIPTOR_HEAP_DESC desc;
            UINT64 backing, bytes;
        } heap_desc{{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE}, 0, 0};
        using CreateHeap = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
        check(slot<CreateHeap>(guest, 14)(guest, &heap_desc, __uuidof(ID3D12DescriptorHeap),
            reinterpret_cast<void**>(heap.GetAddressOf())), "create sampled texture heap");
        struct {
            D3D12_SHADER_RESOURCE_VIEW_DESC view{};
            UINT64 address = 0, tail[2]{};
        } storage;
        auto& srv = storage.view;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (desktop) {
            srv.Format = DXGI_FORMAT_UNKNOWN;
            srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            srv.Buffer.FirstElement = replay ? 0 : 1;
            srv.Buffer.NumElements = replay ? static_cast<UINT>(replay_copy_bytes / 4) : short_view ? 1 : 2;
            srv.Buffer.StructureByteStride = replay ? 4 : 16;
            if (committed_bytes > 64)
                srv.Buffer.NumElements = (committed_bytes / 16) - 1 - (short_view ? 1 : 0);
        } else {
            srv.Format = format;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Texture2D.MipLevels = 1;
        }
        using Handle = UINT64 (WINAPI*)(IUnknown*, void*);
        cpu = slot<Handle>(heap.Get(), 9)(heap.Get(), nullptr);
        gpu = slot<Handle>(heap.Get(), 10)(heap.Get(), nullptr);
        check(cpu && gpu ? S_OK : E_FAIL, "get guest texture handles");
        using View = void (WINAPI*)(IUnknown*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64, UINT64);
        slot<View>(guest, 18)(guest, sampled.Get(), &srv, cpu, 0);
    }

    ComPtr<ID3D12RootSignature> wrong_root;
    std::unique_ptr<void, FreeMemory> backing;
    ComPtr<ID3D12Resource> sampled;
    ComPtr<ID3D12Resource> gpu_buffer;
    ComPtr<ID3D12PipelineState> buffer_writer;
    ComPtr<ID3D12DescriptorHeap> heap;
    UINT64 cpu = 0;
    UINT64 gpu = 0;
};

struct ReplayCopy {
    ID3D12Resource* producer;
    ID3D12Resource* native;
    ID3D12PipelineState* writer;
    UINT64 bytes;
    bool uncertified_overwrite = false;
};

constexpr UINT command_stride(DrawKind kind)
{
    switch (kind) {
    case DrawKind::indexed_rect:
    case DrawKind::indexed: return sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    case DrawKind::vertices:
    case DrawKind::rect: return sizeof(D3D12_DRAW_ARGUMENTS);
    case DrawKind::mesh: return sizeof(D3D12_DISPATCH_MESH_ARGUMENTS);
    }
    return 0;
}

bool supports_mesh(ID3D12Device* device)
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 options{};
    return SUCCEEDED(check_feature(device, D3D12_FEATURE_D3D12_OPTIONS7, &options, sizeof(options))) &&
        options.MeshShaderTier >= D3D12_MESH_SHADER_TIER_1;
}

// Failure-path diagnostic for the rectangle-list indirect conversion. Runs the same GPU conversion pass on a copy of
// the four draw words that the title's buffer held and prints the words it wrote, so a log shows the exact
// DrawInstanced arguments (vertex count, instance count, start vertex, start instance) the adapter produced.
void report_rect_conversion(ID3D12Device* device, const Words& observed, UINT word)
{
    const std::uint32_t source_words[4]{observed[word], observed[word + 1], observed[word + 2], observed[word + 3]};
    const std::uint32_t cpu_vertices = source_words[0] / 3 > 0x2AAAAAAAu ? 0 : source_words[0] / 3 * 6;
    std::fprintf(stderr, "rect conversion diagnostic: title words %u %u %u %u, CPU reference vertices %u\n",
                 source_words[0], source_words[1], source_words[2], source_words[3], cpu_vertices);
    const auto source = make_buffer(device, 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    const auto readback = make_buffer(device, 16, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    const auto scratch = x2w_startup::RectIndirectArguments::make_scratch(device);
    void* mapped = nullptr;
    const D3D12_RANGE none{0, 0};
    if (!scratch || FAILED(source->Map(0, &none, &mapped))) {
        std::fprintf(stderr, "rect conversion diagnostic: scratch or source unavailable\n");
        return;
    }
    std::memcpy(mapped, source_words, sizeof(source_words));
    source->Unmap(0, nullptr);
    ComputeCommands commands(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
    if (!x2w_startup::rect_indirect_arguments().convert(commands.list.Get(), source.Get(), 0, scratch.Get())) {
        std::fprintf(stderr, "rect conversion diagnostic: conversion pass unavailable\n");
        return;
    }
    transition(commands.list.Get(), scratch.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    commands.list->CopyBufferRegion(readback.Get(), 0, scratch.Get(), 0, 16);
    commands.submit_and_wait(device);
    const D3D12_RANGE read{0, 16};
    std::uint32_t converted[4]{};
    if (FAILED(readback->Map(0, &read, &mapped))) return;
    std::memcpy(converted, mapped, sizeof(converted));
    readback->Unmap(0, &none);
    std::fprintf(stderr, "rect conversion diagnostic: GPU scratch DrawInstanced words %u %u %u %u (%s)\n", converted[0],
                 converted[1], converted[2], converted[3],
                 converted[0] == cpu_vertices && converted[1] == source_words[1] && converted[2] == source_words[2] &&
                 converted[3] == source_words[3] ? "matches the CPU reference" : "differs from the CPU reference");
}

enum class Mesh57Input { ordinary, strided, swizzle, cache_swizzle, add_tid, short_strided, oversized_strided,
                         committed_token, uav_token, committed_root, short_root, unaligned_root };

struct Mesh57CommittedInput {
    std::unique_ptr<void, FreeMemory> title;
    ComPtr<ID3D12Resource> resource;
};

// Two table bases in a shader-visible guest heap and an independent guest root address.
// Each source contributes different bits to the output color. The raw records keep byte bounds.
static bool bind_fixed_mesh_buffers(ID3D12Device* device, ID3D12Device* guest, IUnknown* list, Refusal refusal,
                                    const x2w_startup::Mesh57Profile& profile, int variant, ComPtr<ID3D12Resource>& heap_resource,
                                    ComPtr<ID3D12DescriptorHeap>& heap, std::vector<ComPtr<ID3D12Resource>>& textures,
                                    Mesh57Input input, Mesh57CommittedInput& committed)
{
    using Allocate = void* (WINAPI*)(IUnknown*, UINT64, UINT64);
    using Heaps = void (WINAPI*)(IUnknown*, UINT, ID3D12DescriptorHeap* const*);
    using Root = void (WINAPI*)(IUnknown*, UINT, UINT64);
    constexpr UINT bytes = 16384, bank = 4096;
    alignas(64) static UINT table[bytes / 4];
    std::fill_n(table, bytes / 4, 0u);
    const UINT step = guest->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    if (!step || bank % step) return false;
    struct { D3D12_DESCRIPTOR_HEAP_DESC desc; UINT64 address, bytes; } desc{
        {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, bytes / step, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE},
        reinterpret_cast<UINT64>(table),bytes};
    using Handle = UINT64 (WINAPI*)(IUnknown*);
    if (FAILED(guest->CreateDescriptorHeap(&desc.desc,IID_PPV_ARGS(&heap))) ||
        slot<Handle>(heap.Get(),9)(heap.Get()) != desc.address) return false;
    const auto gpu = slot<Handle>(heap.Get(),10)(heap.Get());
    auto* native = heap.Get();
    slot<Heaps>(list,32)(list,1,&native);
    slot<Root>(list,36)(list,0,gpu);
    slot<Root>(list,36)(list,1,gpu + bank);
    const auto alloc = [&](UINT value, UINT size = 16) {
        auto* data = static_cast<UINT*>(slot<Allocate>(list,148)(list,size,256));
        if (data) { std::fill_n(data,size / 4,0u); data[1] = value; }
        return reinterpret_cast<UINT64>(data);
    };
    const bool strided = input == Mesh57Input::strided || input == Mesh57Input::swizzle ||
        input == Mesh57Input::cache_swizzle || input == Mesh57Input::add_tid ||
        input == Mesh57Input::short_strided || input == Mesh57Input::oversized_strided;
    const auto a = alloc(0x00400000, strided ? 480 : 16), b = alloc(0x00200000),
               c = alloc(0x00100000), d = alloc(0x00080000);
    if (!a || !b || !c || !d) return false;
    const auto record = [&](UINT at, UINT64 address, UINT size) {
        table[at/4] = static_cast<UINT>(address);
        table[at/4+1] = static_cast<UINT>(address >> 32);
        table[at/4+2] = size;
        table[at/4+3] = 0x31016fac;
    };
    record(2848,a,16);
    record(bank + 32,d,16);
    record(bank + 96,b,refusal == Refusal::mesh_short_table ? 4 : 16);
    if (strided) {
        auto* words = table + 2848 / 4;
        const bool short_range = input == Mesh57Input::short_strided;
        words[1] |= (short_range ? 4u : 16u) << 16;
        if (input == Mesh57Input::cache_swizzle) words[1] |= 1u << 30;
        if (input == Mesh57Input::swizzle) words[1] |= 1u << 31;
        words[2] = short_range ? 1 : 30;
        if (input == Mesh57Input::oversized_strided) words[2] = 0x10000001; // 4 GiB + 16 bytes, wraps to 16 in u32.
        words[3] = 0x0104dfac; // Unified 32x4 FLOAT format with structured bounds.
        if (input == Mesh57Input::add_tid) words[3] |= 1u << 23;
    }
    // The unbacked address is readable CPU memory outside the GPU allocations.
    UINT64 root_address = refusal == Refusal::mesh_bad_root_address ? desc.address : c;
    const bool committed_table = input == Mesh57Input::committed_token || input == Mesh57Input::uav_token;
    if (committed_table || input == Mesh57Input::committed_root || input == Mesh57Input::short_root ||
        input == Mesh57Input::unaligned_root) {
        // Only the GPU backing contains the color contribution. The title hook supplies zeroed
        // memory, and both the token and root cases read from a nonzero offset in the resource.
        constexpr UINT size = 260, offset = D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT;
        committed.title.reset(VirtualAlloc(nullptr, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
                                           MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!committed.title) return false;
        mesh57_title_memory = committed.title.get();
        committed.resource = make_gpu_table_buffer(guest, size);
        if (mesh57_title_memory) {
            mesh57_title_memory = nullptr;
            return false;
        }
        auto buffer = native_object<ID3D12Resource>(device, guest, committed.resource.Get());
        auto upload = make_buffer(device, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mapped = nullptr;
        const D3D12_RANGE none{};
        check(upload->Map(0, &none, &mapped), "map committed mesh input");
        auto* values = static_cast<UINT*>(mapped);
        std::fill_n(values, size / 4, 0u);
        values[offset / 4 + 1] = committed_table ? 0x00400000 : 0x00100000;
        upload->Unmap(0, nullptr);
        ComputeCommands seed(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
        seed.list->CopyBufferRegion(buffer.Get(), 0, upload.Get(), 0, size);
        seed.submit_and_wait(device);

        if (committed_table) {
            if (input == Mesh57Input::uav_token) {
                using View = void (WINAPI*)(IUnknown*, IUnknown*, IUnknown*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, UINT64);
                D3D12_UNORDERED_ACCESS_VIEW_DESC view{DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER};
                view.Buffer = {offset / 4, 4, 0, 0, D3D12_BUFFER_UAV_FLAG_RAW};
                slot<View>(guest,19)(guest, committed.resource.Get(), nullptr, &view, desc.address);
            } else {
                using View = void (WINAPI*)(IUnknown*, IUnknown*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64);
                D3D12_SHADER_RESOURCE_VIEW_DESC view{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
                view.Buffer = {offset / 4, 4, 0, D3D12_BUFFER_SRV_FLAG_RAW};
                slot<View>(guest,18)(guest, committed.resource.Get(), &view, desc.address);
            }
            std::memcpy(table + 2848 / 4, table, 32);
        } else {
            root_address = reinterpret_cast<UINT64>(committed.title.get()) +
                (input == Mesh57Input::short_root ? size - 4 : offset + (input == Mesh57Input::unaligned_root ? 4 : 0));
        }
    }
    const bool pixel_heap = !std::memcmp(profile.magic,"X2WM576",8);
    if (pixel_heap || !std::memcmp(profile.magic,"X2WM575",8)) {
        // Seed one actual desktop buffer. Distinct nonzero view bases and element 1 distinguish
        // selecting the wrong slot, losing FirstElement, or fetching the first element.
        heap_resource = make_gpu_table_buffer(guest,48);
        auto buffer = native_object<ID3D12Resource>(device,guest,heap_resource.Get());
        auto upload = make_buffer(device,48,D3D12_HEAP_TYPE_UPLOAD,D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mapped = nullptr;
        D3D12_RANGE none{};
        check(upload->Map(0,&none,&mapped),"map typed heap fixture input");
        auto* values = static_cast<UINT*>(mapped);
        std::fill_n(values,12,0u);
        values[4] = 0x3e800000;
        values[8] = 0x3f400000;
        upload->Unmap(0,nullptr);
        ComputeCommands seed(device,nullptr,D3D12_COMMAND_LIST_TYPE_DIRECT);
        seed.list->CopyBufferRegion(buffer.Get(),0,upload.Get(),0,48);
        seed.submit_and_wait(device);
        using View = void (WINAPI*)(IUnknown*,IUnknown*,const D3D12_SHADER_RESOURCE_VIEW_DESC*,UINT64);
        for (const UINT index : {147u,151u}) {
            if (index == 147 && refusal == Refusal::mesh_empty_heap_slot) continue;
            D3D12_SHADER_RESOURCE_VIEW_DESC view{index == 147 && refusal == Refusal::mesh_wrong_heap_format ?
                DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R32_UINT, D3D12_SRV_DIMENSION_BUFFER,D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            view.Buffer.FirstElement = index == 147 && variant != 4 ? 3 : 7;
            view.Buffer.NumElements = variant == 5 ? 1 : 2;
            // Create on a guest API descriptor boundary, then copy its recorded bytes into
            // the shader-native heap, whose independently indexed descriptors are 32 bytes.
            const UINT scratch = index == 147 ? 0 : step;
            slot<View>(guest,18)(guest,heap_resource.Get(),&view,desc.address + scratch);
            std::memcpy(table + index * 8,reinterpret_cast<char*>(table) + scratch,32);
        }
    }
    if (pixel_heap) {
        using View = void (WINAPI*)(IUnknown*,IUnknown*,const D3D12_SHADER_RESOURCE_VIEW_DESC*,UINT64);
        using Create = HRESULT (WINAPI*)(IUnknown*, const D3D12_HEAP_PROPERTIES*, UINT, const D3D12_RESOURCE_DESC*,
            UINT, const void*, void*, UINT, const void*, REFIID, void**);
        for (UINT index=32; index<=36; ++index) {
            if (index==34 && refusal==Refusal::mesh_pixel_hole) continue;
            ComPtr<ID3D12Resource> wrapped;
            D3D12_SHADER_RESOURCE_VIEW_DESC view{DXGI_FORMAT_R8G8B8A8_UNORM,D3D12_SRV_DIMENSION_TEXTURE2D,D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            view.Texture2D.MostDetailedMip=1;
            view.Texture2D.MipLevels=1;
            if (GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_WATERFALL",nullptr,0)) {
                view.Texture2D.MostDetailedMip=0;
                view.Texture2D.MipLevels=2;
            }
            if ((index==32 && variant!=5) || index==36) {
                const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
                const D3D12_RESOURCE_DESC texture{D3D12_RESOURCE_DIMENSION_TEXTURE2D,0,2,2,1,2,DXGI_FORMAT_R8G8B8A8_UNORM,{1,0},
                    D3D12_TEXTURE_LAYOUT_UNKNOWN,D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
                check(slot<Create>(guest,127)(guest,&props,0,&texture,D3D12_RESOURCE_STATE_COMMON,nullptr,nullptr,
                    0,nullptr,IID_PPV_ARGS(&wrapped)), "create material texture");
                auto resource=native_object<ID3D12Resource>(device,guest,wrapped.Get());
                D3D12_DESCRIPTOR_HEAP_DESC rtv{D3D12_DESCRIPTOR_HEAP_TYPE_RTV,2};
                ComPtr<ID3D12DescriptorHeap> views;
                check(device->CreateDescriptorHeap(&rtv,IID_PPV_ARGS(&views)), "create material RTVs");
                auto handle=views->GetCPUDescriptorHandleForHeapStart();
                ComputeCommands seed(device,nullptr,D3D12_COMMAND_LIST_TYPE_DIRECT);
                transition(seed.list.Get(),resource.Get(),D3D12_RESOURCE_STATE_COMMON,D3D12_RESOURCE_STATE_RENDER_TARGET);
                for (UINT mip=0;mip<2;++mip) {
                    const float color[]{float(mip && index==32),float(mip && index==36),float(!mip),1.f};
                    D3D12_RENDER_TARGET_VIEW_DESC output{texture.Format,D3D12_RTV_DIMENSION_TEXTURE2D};
                    output.Texture2D.MipSlice=mip;
                    device->CreateRenderTargetView(resource.Get(),&output,handle);
                    seed.list->ClearRenderTargetView(handle,color,0,nullptr);
                    handle.ptr+=device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
                }
                transition(seed.list.Get(),resource.Get(),D3D12_RESOURCE_STATE_RENDER_TARGET,D3D12_RESOURCE_STATE_COMMON);
                seed.submit_and_wait(device);
                textures.push_back(wrapped);
            } else { view.Texture2D.MostDetailedMip=0; view.Texture2D.MipLevels=1; }
            if (index==36 && refusal==Refusal::mesh_pixel_array) {
                view.ViewDimension=D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                view.Texture2DArray.ArraySize=1;
            }
            slot<View>(guest,18)(guest,wrapped.Get(),&view,desc.address+index*step);
            std::memmove(table+index*8,reinterpret_cast<char*>(table)+index*step,32);
        }
    }
    slot<Root>(list,44)(list,3,root_address);
    return true;
}

// Slot 86 heap-buffer window (tests/startup_indirect_mesh_cache_heap.hlsl reads slots 4 and 5 of the bound
// resource heap). One GPU buffer holds A = (1,0,0,0) in element 0 and B = (0,1,1,0) in element 1; the PS writes
// (slot4.x, slot5.y, slot4.z, 1): yellow when both slots hold their views, blue when they are swapped, red when
// slot 5 is bound as null. None of them is the opaque black background. The window reads f32: a uint view in slot 5
// over the same bytes is bound as null too.
enum class Mesh86Heap { views, swapped, empty_second, raw_second, uint_second, texture1d, texture1d_address, texture1d_empty };
struct Mesh86HeapDraw {
    Mesh86Heap variant;
    std::uint32_t expected;  // RGBA8 of the left half
};

struct Mesh86IndexedRawDraw {
    UINT mesh_stride = 16, pixel_stride = 16;
    bool native_descriptor = false, unbacked_pixel = false;
};

static void bind_mesh86_indexed_raw(ID3D12Device* device, ID3D12Device* guest, IUnknown* list,
                                   const Mesh86IndexedRawDraw& input, ComPtr<ID3D12Resource>& buffer,
                                   ComPtr<ID3D12DescriptorHeap>& heap)
{
    // Each record holds a canary, X, Y and green. The MS indexes by vertex lane and the PS reads record 1.
    static constexpr float records[16]{0, -1, -1, 0, 0, 3, -1, 1, 0, -1, 3, 0};
    const struct { D3D12_DESCRIPTOR_HEAP_DESC desc; UINT64 backing, bytes; } desc{
        {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE}, 0, 0};
    check(guest->CreateDescriptorHeap(&desc.desc, IID_PPV_ARGS(&heap)), "create indexed raw table heap");
    using Handle = UINT64 (WINAPI*)(IUnknown*, void*);
    const auto cpu = slot<Handle>(heap.Get(), 9)(heap.Get(), nullptr);
    const auto gpu = slot<Handle>(heap.Get(), 10)(heap.Get(), nullptr);
    const UINT step = guest->GetDescriptorHandleIncrementSize(desc.desc.Type);
    check(cpu && gpu && step >= 32 ? S_OK : E_FAIL, "get indexed raw table handles");
    UINT64 address = 0;
    if (input.native_descriptor) {
        using Allocate = void* (WINAPI*)(IUnknown*, UINT64, UINT64);
        auto* allocation = slot<Allocate>(list, 148)(list, sizeof(records), 16);
        check(allocation ? S_OK : E_FAIL, "allocate indexed raw upload");
        std::memcpy(allocation, records, sizeof(records));
        address = reinterpret_cast<UINT64>(allocation);
    } else {
        buffer = make_gpu_table_buffer(guest, sizeof(records));
        const auto native = native_object<ID3D12Resource>(device, guest, buffer.Get());
        const auto upload = make_buffer(device, sizeof(records), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mapped = nullptr;
        const D3D12_RANGE none{};
        check(upload->Map(0, &none, &mapped), "map indexed raw upload");
        std::memcpy(mapped, records, sizeof(records));
        upload->Unmap(0, nullptr);
        ComputeCommands seed(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
        seed.list->CopyBufferRegion(native.Get(), 0, upload.Get(), 0, sizeof(records));
        seed.submit_and_wait(device);
    }
    using Heaps = void (WINAPI*)(IUnknown*, UINT, ID3D12DescriptorHeap* const*);
    using Table = void (WINAPI*)(IUnknown*, UINT, UINT64);
    using View = void (WINAPI*)(IUnknown*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64, UINT64);
    auto* bound = heap.Get();
    slot<Heaps>(list, 32)(list, 1, &bound);
    const UINT strides[]{input.mesh_stride, input.pixel_stride};
    for (UINT root = 0; root < std::size(strides); ++root) {
        const auto handle = cpu + UINT64{root} * step;
        const auto stride = strides[root];
        if (input.native_descriptor) {
            const auto base = root && input.unbacked_pixel ? reinterpret_cast<UINT64>(records) : address;
            const UINT words[8]{static_cast<UINT>(base), static_cast<UINT>(base >> 32) | (stride << 16), 4};
            std::memcpy(reinterpret_cast<void*>(handle), words, sizeof(words));
        } else {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv{stride ? DXGI_FORMAT_UNKNOWN : DXGI_FORMAT_R32_TYPELESS,
                D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            srv.Buffer = {0, stride ? static_cast<UINT>(sizeof(records) / stride) : 16u, stride,
                          stride ? D3D12_BUFFER_SRV_FLAG_NONE : D3D12_BUFFER_SRV_FLAG_RAW};
            slot<View>(guest, 18)(guest, buffer.Get(), &srv, handle, 0);
        }
        slot<Table>(list, 36)(list, root, gpu + UINT64{root} * step);
    }
}

static bool bind_mesh86_heap_views(ID3D12Device* device, ID3D12Device* guest, IUnknown* list, Mesh86Heap variant,
                                   ComPtr<ID3D12Resource>& buffer, ComPtr<ID3D12DescriptorHeap>& heap)
{
    using Heaps = void (WINAPI*)(IUnknown*, UINT, ID3D12DescriptorHeap* const*);
    using View = void (WINAPI*)(IUnknown*, IUnknown*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64);
    using Handle = UINT64 (WINAPI*)(IUnknown*);
    constexpr UINT bytes = 4096;
    alignas(64) static UINT table[bytes / 4];
    std::fill_n(table, bytes / 4, 0u);
    const UINT step = guest->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    if (!step || bytes % step || bytes / step < 8) return false;
    struct { D3D12_DESCRIPTOR_HEAP_DESC desc; UINT64 address, bytes; } desc{
        {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, bytes / step, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE},
        reinterpret_cast<UINT64>(table), bytes};
    if (FAILED(guest->CreateDescriptorHeap(&desc.desc, IID_PPV_ARGS(&heap))) ||
        slot<Handle>(heap.Get(), 9)(heap.Get()) != desc.address) return false;
    if (variant == Mesh86Heap::texture1d || variant == Mesh86Heap::texture1d_address || variant == Mesh86Heap::texture1d_empty) {
        const UINT scratch = (bytes / step - 1) * step;
        if (variant == Mesh86Heap::texture1d) {
            const D3D12_HEAP_PROPERTIES properties{D3D12_HEAP_TYPE_DEFAULT};
            const D3D12_RESOURCE_DESC texture{D3D12_RESOURCE_DIMENSION_TEXTURE1D, 0, 1, 1, 1, 1,
                DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
            using Create = HRESULT (WINAPI*)(IUnknown*, const D3D12_HEAP_PROPERTIES*, UINT, const D3D12_RESOURCE_DESC*,
                UINT, const void*, void*, UINT, const void*, REFIID, void**);
            check(slot<Create>(guest, 127)(guest, &properties, 0, &texture, D3D12_RESOURCE_STATE_COMMON, nullptr,
                nullptr, 0, nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(buffer.GetAddressOf())),
                "create Texture1D fixture resource");
            auto resident = native_object<ID3D12Resource>(device, guest, buffer.Get());
            auto upload = make_buffer(device, 256, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            void* pixels = nullptr;
            D3D12_RANGE empty{};
            check(upload->Map(0, &empty, &pixels), "map Texture1D fixture upload");
            std::memcpy(pixels, &red, sizeof(red));
            upload->Unmap(0, nullptr);
            D3D12_TEXTURE_COPY_LOCATION from{upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            from.PlacedFootprint.Footprint = {texture.Format, 1, 1, 1, 256};
            D3D12_TEXTURE_COPY_LOCATION to{resident.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            ComputeCommands seed(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition = {resident.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                  D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
            seed.list->ResourceBarrier(1, &barrier);
            seed.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
            std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
            seed.list->ResourceBarrier(1, &barrier);
            seed.submit_and_wait(device);
            D3D12_SHADER_RESOURCE_VIEW_DESC view{texture.Format, D3D12_SRV_DIMENSION_TEXTURE1D,
                                                  D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            view.Texture1D.MipLevels = 1;
            slot<View>(guest, 18)(guest, buffer.Get(), &view, desc.address + scratch);
        } else if (variant == Mesh86Heap::texture1d_address) {
            alignas(256) static std::array<std::uint32_t, 192> row{};
            row[0] = red;
            const D3D12_RESOURCE_DESC texture{D3D12_RESOURCE_DIMENSION_TEXTURE1D, 0, 133, 1, 1, 1,
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, {1, 0}, static_cast<D3D12_TEXTURE_LAYOUT>(0x100), D3D12_RESOURCE_FLAG_NONE};
            struct MemoryView {
                D3D12_SHADER_RESOURCE_VIEW_DESC view;
                UINT64 address;
            } input{{texture.Format, D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING},
                    reinterpret_cast<UINT64>(row.data())};
            input.view.Texture1D.MipLevels = 1;
            using Publish = void (WINAPI*)(IUnknown*, const D3D12_RESOURCE_DESC*, const MemoryView*, UINT64);
            slot<Publish>(guest, 70)(guest, &texture, &input, desc.address + scratch);
        }
        if (variant != Mesh86Heap::texture1d_empty) {
            std::memcpy(table + 4 * 8, reinterpret_cast<const char*>(table) + scratch, 32);
            std::memset(reinterpret_cast<char*>(table) + scratch, 0, 32);
        }
        auto* bound = heap.Get();
        slot<Heaps>(list, 32)(list, 1, &bound);
        return true;
    }
    buffer = make_gpu_table_buffer(guest, 64);
    auto native = native_object<ID3D12Resource>(device, guest, buffer.Get());
    auto upload = make_buffer(device, 64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr;
    D3D12_RANGE none{};
    check(upload->Map(0, &none, &mapped), "map slot 86 heap buffer input");
    constexpr float values[16]{1, 0, 0, 0, 0, 1, 1, 0};
    std::memcpy(mapped, values, sizeof(values));
    upload->Unmap(0, nullptr);
    ComputeCommands seed(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
    seed.list->CopyBufferRegion(native.Get(), 0, upload.Get(), 0, 64);
    seed.submit_and_wait(device);
    // Create each view on a guest API descriptor boundary at the end of the heap, then copy its recorded bytes
    // to the 32-byte slot the shader indexes.
    const auto write = [&](UINT index, const D3D12_SHADER_RESOURCE_VIEW_DESC& view, UINT scratch) {
        const UINT at = (bytes / step - 1 - scratch) * step;
        slot<View>(guest, 18)(guest, buffer.Get(), &view, desc.address + at);
        std::memcpy(table + index * 8, reinterpret_cast<char*>(table) + at, 32);
    };
    D3D12_SHADER_RESOURCE_VIEW_DESC typed{DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_SRV_DIMENSION_BUFFER,
                                          D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    typed.Buffer.NumElements = 1;
    auto a = typed, b = typed;
    b.Buffer.FirstElement = 1;
    if (variant == Mesh86Heap::swapped) std::swap(a, b);
    if (variant == Mesh86Heap::uint_second) b.Format = DXGI_FORMAT_R32G32B32A32_UINT;
    write(4, a, 0);
    if (variant == Mesh86Heap::raw_second) {
        D3D12_SHADER_RESOURCE_VIEW_DESC raw{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        raw.Buffer = {4, 4, 0, D3D12_BUFFER_SRV_FLAG_RAW};
        write(5, raw, 1);
    } else if (variant != Mesh86Heap::empty_second) {
        write(5, b, 1);
    }
    auto* bound = heap.Get();
    slot<Heaps>(list, 32)(list, 1, &bound);
    return true;
}

bool run(ID3D12Device* device, ID3D12Device* guest, ID3D12RootSignature* writer_root, ID3D12PipelineState* writer,
         ID3D12RootSignature* graphics_root, IUnknown* graphics, ID3D12CommandSignature* signature,
         DrawKind kind, bool draw_right, Refusal refusal, const char* label,
         const TranslatedDrawFixture* translated = nullptr, bool upload_table = false, const ReplayCopy* replay = nullptr,
         bool upload_index = false, bool alias_index = false,
         UINT cached_mesh_targets = 0, bool cached_depth_only = false, bool restore_compute = false,
         const MeshLeaseDraw* leased = nullptr, Gate* gate = nullptr, bool cached_depth_pixel = false,
         int fixed_mesh_pixels = 0, const x2w_startup::Mesh57Profile* fixed_profile = nullptr,
         const Mesh86HeapDraw* heap86 = nullptr, const Mesh86IndexedRawDraw* indexed_raw = nullptr,
         Mesh57Input mesh57_input = Mesh57Input::ordinary, bool snapshot_index = false,
         bool cached_root_srv = false, const ArgumentSnapshot* argument_snapshot = nullptr)
{
    if (snapshot_index)
        check(SetEnvironmentVariableA("X2W_INDIRECT_INDEX_SNAPSHOT",
            refusal == Refusal::index_snapshot_off ? nullptr : "1") ? S_OK : E_FAIL, "set index snapshot opt-in");
    // The argument switch is read per recording, so one process can turn it off and on between runs.
    if (argument_snapshot)
        check(SetEnvironmentVariableA("X2W_INDIRECT_ARGUMENT_SNAPSHOT",
            refusal == Refusal::argument_snapshot_off ? nullptr : "1") ? S_OK : E_FAIL, "set argument snapshot opt-in");
    std::unique_lock<std::mutex> recording;
    if (gate) recording = std::unique_lock<std::mutex>(gate->state);
    const bool indexed = kind == DrawKind::indexed || kind == DrawKind::indexed_rect;
    const bool translated_indexed = translated && indexed;
    const UINT indexed_argument_offset = translated_indexed && draw_right ? 8 : argument_offset;
    const bool mesh = kind == DrawKind::mesh;
    const UINT index_bytes = indexed ? (draw_right ? sizeof(wide_indices) : sizeof(indices)) : 0;
    const UINT index_offset = 2 * (draw_right ? sizeof(std::uint32_t) : sizeof(std::uint16_t));
    const bool rect = kind == DrawKind::indexed_rect;
    auto narrow = indices;
    auto wide = wide_indices;
    if (rect) {
        narrow[3] = 2;
        narrow[4] = 0;
        narrow[5] = refusal == Refusal::rect_bad_index ? 9 : 1;
        wide[3] = 0;
        wide[4] = 2;
        wide[5] = 1;
    }
    const void* index_data = draw_right ? static_cast<const void*>(wide.data()) : narrow.data();
    Words initial_words = initial;
    if (!indexed) initial_words[1 + command_stride(kind) / sizeof(std::uint32_t)] = 0x3c3c3c3c;
    const bool external_arguments = leased && leased->argument;
    std::optional<PlacedBuffer> arguments, index_buffer;
    if (!external_arguments)
        arguments.emplace(device, guest, static_cast<UINT>(sizeof(initial_words)), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (indexed && !upload_index && !alias_index && !snapshot_index) index_buffer.emplace(device, guest, index_bytes, D3D12_RESOURCE_FLAG_NONE);
    ComPtr<ID3D12Resource> upload, arg_readback;
    void* memory = nullptr;
    const D3D12_RANGE untouched{0, 0};
    if (arguments) {
        upload = make_buffer(device, sizeof(initial_words) + index_bytes, D3D12_HEAP_TYPE_UPLOAD,
                             D3D12_RESOURCE_STATE_GENERIC_READ);
        arg_readback = make_buffer(device, sizeof(initial), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        check(upload->Map(0, &untouched, &memory), "map upload");
        std::memcpy(memory, initial_words.data(), sizeof(initial_words));
        if (indexed) std::memcpy(static_cast<char*>(memory) + sizeof(initial_words), index_data, index_bytes);
        upload->Unmap(0, nullptr);
    }

    const auto target_format = cached_depth_only ? DXGI_FORMAT_D16_UNORM : format;
    const D3D12_RESOURCE_DESC target_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, target_format, {1, 0},
        D3D12_TEXTURE_LAYOUT_UNKNOWN, cached_depth_only ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL :
                                                          D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
    constexpr float clear[]{0, 0, 0, 1};
    D3D12_CLEAR_VALUE clear_value{target_format, {0, 0, 0, 1}};
    if (cached_depth_only) clear_value.DepthStencil = {1, 0};
    const UINT target_count = fixed_profile ? fixed_profile->targets.NumRenderTargets : cached_mesh_targets ? cached_mesh_targets : 1;
    std::vector<ComPtr<ID3D12Resource>> targets;
    const auto heap_kind = cached_depth_only ? D3D12_DESCRIPTOR_HEAP_TYPE_DSV : D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    const D3D12_DESCRIPTOR_HEAP_DESC heap_desc{heap_kind, target_count,
                                              D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ComPtr<ID3D12DescriptorHeap> heap;
    if (target_count)
        check((cached_depth_only ? guest : device)->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)),
            "create attachment heap");
    std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> rtvs;
    D3D12_CPU_DESCRIPTOR_HANDLE native_dsv{};
    D3D12_CPU_DESCRIPTOR_HANDLE rtv{};
    if (cached_depth_only) {
        using GetCpu = UINT64(WINAPI*)(IUnknown*, void*);
        rtv.ptr = slot<GetCpu>(heap.Get(), 9)(heap.Get(), nullptr);
        native_dsv = native_object<ID3D12DescriptorHeap>(device, guest, heap.Get())->GetCPUDescriptorHandleForHeapStart();
    } else if (heap) {
        rtv = heap->GetCPUDescriptorHandleForHeapStart();
    }
    for (UINT i = 0; i < target_count; ++i) {
        auto attachment = target_desc;
        auto initial_color = clear_value;
        if (fixed_profile) attachment.Format = initial_color.Format = fixed_profile->targets.RTFormats[i];
        targets.push_back(resource(device, attachment, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &initial_color));
        if (cached_depth_only) {
            D3D12_DEPTH_STENCIL_VIEW_DESC depth_view{};
            depth_view.Format = target_format;
            depth_view.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
            guest->CreateDepthStencilView(targets.back().Get(), &depth_view, rtv);
        } else guest->CreateRenderTargetView(targets.back().Get(), nullptr, rtv);
        rtvs.push_back(rtv);
        rtv.ptr += device->GetDescriptorHandleIncrementSize(heap_kind);
    }
    ComPtr<ID3D12Resource> fixed_depth;
    const bool fixed_stencil = fixed_profile && fixed_profile->depth_format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    ComPtr<ID3D12DescriptorHeap> fixed_depth_heap;
    D3D12_CPU_DESCRIPTOR_HANDLE fixed_dsv{}, desktop_fixed_dsv{};
    if (fixed_profile && fixed_profile->depth_format != DXGI_FORMAT_UNKNOWN) {
        auto desc = target_desc;
        desc.Format = fixed_profile->depth_format;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        D3D12_CLEAR_VALUE initial_depth{};
        initial_depth.Format = desc.Format;
        initial_depth.DepthStencil = {0.25f, static_cast<UINT8>(fixed_stencil ? 3 : 0)};
        fixed_depth = resource(device, desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &initial_depth);
        const D3D12_DESCRIPTOR_HEAP_DESC descriptors{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1};
        check(guest->CreateDescriptorHeap(&descriptors,IID_PPV_ARGS(&fixed_depth_heap)), "create fixture DSV heap");
        using GetCpu = UINT64(WINAPI*)(IUnknown*, void*);
        fixed_dsv.ptr = slot<GetCpu>(fixed_depth_heap.Get(),9)(fixed_depth_heap.Get(),nullptr);
        desktop_fixed_dsv = native_object<ID3D12DescriptorHeap>(device,guest,fixed_depth_heap.Get())->GetCPUDescriptorHandleForHeapStart();
        guest->CreateDepthStencilView(fixed_depth.Get(), nullptr, fixed_dsv);
    }

    ComPtr<ID3D12CommandAllocator> allocator;
    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "create guest allocator");
    auto wrapped_list = begin_guest_list(guest, allocator.Get());
    auto* wrapped = wrapped_list.Get();
    const auto native_list = native_object<ID3D12GraphicsCommandList>(device, guest, wrapped);
    auto* list = native_list.Get();
    constexpr UINT64 alias_page_bytes = 65536, alias_ib_offset = 0x224, alias_vb_offset = 0x490;
    static std::vector<std::unique_ptr<void, FreeMemory>> alias_owners;
    char* alias_cpu = nullptr;
    ComPtr<IUnknown> alias_seed, alias_overlap;
    if (alias_index || snapshot_index) {
        void* base = VirtualAlloc(nullptr, 2 * alias_page_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!base) return false;
        alias_owners.emplace_back(base);
        alias_cpu = static_cast<char*>(base);
        const auto place = [&](UINT64 offset, IUnknown** result) {
            using Place = HRESULT (WINAPI*)(IUnknown*, void*, const D3D12_RESOURCE_DESC*, UINT, const void*, REFIID, void**);
            const D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_BUFFER, 0, 16, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
                {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
            return slot<Place>(guest, 133)(guest, alias_cpu + offset, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                __uuidof(ID3D12Resource), reinterpret_cast<void**>(result));
        };
        // #3899: the snapshot case keeps this page outside the placement index, so the existing-heap alias
        // route cannot resolve it even while that route is on and only the private copy can back the draw.
        if (!snapshot_index) {
            if (refusal != Refusal::alias_no_heap)
                check(place(alias_page_bytes, alias_seed.GetAddressOf()), "create reference placed alias in second page");
            if (refusal == Refusal::alias_overlaps)
                check(place(0, alias_overlap.GetAddressOf()), "create overlapping alias on first page");
        }
    }
    char* snapshot_unreadable = nullptr;
    char* snapshot_stale = nullptr;
    UINT snapshot_stale_bytes = 0;
    char* argument_stale = nullptr;
    UINT argument_stale_bytes = 0;
    if (snapshot_index && refusal == Refusal::index_snapshot_unreadable) {
        // A reserved page has no committing mapping, so the readability probe refuses the snapshot.
        void* reserved = VirtualAlloc(nullptr, alias_page_bytes, MEM_RESERVE, PAGE_NOACCESS);
        if (!reserved) return false;
        alias_owners.emplace_back(reserved);
        snapshot_unreadable = static_cast<char*>(reserved);
    }
    if (upload_table) {
        using Allocate = void* (WINAPI*)(IUnknown*, UINT64, UINT64);
        void* allocation = slot<Allocate>(wrapped, 148)(wrapped, 32, 16);
        if (!allocation) return false;
        const std::array<std::uint32_t, 8> words{green, 0, 0, 0, red, 0, 0, 0};
        std::memcpy(allocation, words.data(), sizeof(words));
        const UINT64 address = reinterpret_cast<UINT64>(allocation);
        const std::array<std::uint32_t, 4> view{static_cast<std::uint32_t>(address),
            static_cast<std::uint32_t>(address >> 32) | (16u << 16),
            refusal == Refusal::upload_range_crossing ? 3u : 2u, 0};
        std::memcpy(reinterpret_cast<void*>(translated->cpu), view.data(), sizeof(view));
    }
    if (index_buffer) {
        transition(list, index_buffer->native.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(index_buffer->native.Get(), 0, upload.Get(), sizeof(initial_words), index_bytes);
        transition(list, index_buffer->native.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    }
    if (arguments) {
        transition(list, arguments->native.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(arguments->native.Get(), 0, upload.Get(), 0, sizeof(initial));
        auto argument_state = D3D12_RESOURCE_STATE_COPY_DEST;
        if (writer) {
            transition(list, arguments->native.Get(), argument_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            argument_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            list->SetPipelineState(writer);
            list->SetComputeRootSignature(writer_root);
            list->SetComputeRootUnorderedAccessView(0, arguments->native->GetGPUVirtualAddress());
            list->Dispatch(1, 1, 1);
        }
        transition(list, arguments->native.Get(), argument_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(arg_readback.Get(), 0, arguments->native.Get(), 0, sizeof(initial));
        // The wrapper owns the subsequent COMMON -> INDIRECT_ARGUMENT transition.
        transition(list, arguments->native.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
    }
    if (replay) {
        transition(list, replay->native, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetPipelineState(replay->writer);
        list->SetComputeRootSignature(writer_root);
        list->SetComputeRootUnorderedAccessView(0, replay->native->GetGPUVirtualAddress());
        list->Dispatch(1, 1, 1);
        transition(list, replay->native, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        using Copy = void (WINAPI*)(IUnknown*, IUnknown*, UINT64, IUnknown*, UINT64, UINT64);
        slot<Copy>(wrapped, 15)(wrapped, translated->sampled.Get(), 0, replay->producer, replay_copy_offset, replay->bytes);
        if (replay->uncertified_overwrite)
            slot<Copy>(wrapped, 15)(wrapped, translated->sampled.Get(), 0, replay->native, 0, 4);
    }
    if (translated && translated->gpu_buffer && translated->buffer_writer) {
        auto* table_resource = translated->gpu_buffer.Get();
        transition(list, table_resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetPipelineState(translated->buffer_writer.Get());
        list->SetComputeRootSignature(writer_root);
        list->SetComputeRootUnorderedAccessView(0, table_resource->GetGPUVirtualAddress());
        list->Dispatch(1, 1, 1);
        transition(list, table_resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
    }

    using Bind = void (WINAPI*)(IUnknown*, IUnknown*);
    using Clear = void (WINAPI*)(IUnknown*, SIZE_T, const float*, UINT, const D3D12_RECT*);
    using Targets = void (WINAPI*)(IUnknown*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL,
                                  const D3D12_CPU_DESCRIPTOR_HANDLE*);
    using Topology = void (WINAPI*)(IUnknown*, D3D12_PRIMITIVE_TOPOLOGY);
    using Viewport = void (WINAPI*)(IUnknown*, UINT, const D3D12_VIEWPORT*);
    using Scissor = void (WINAPI*)(IUnknown*, UINT, const D3D12_RECT*);
    using Index = void (WINAPI*)(IUnknown*, const D3D12_INDEX_BUFFER_VIEW*);
    using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);
    const bool material_waterfall = fixed_profile &&
        GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_WATERFALL",nullptr,0)!=0;
    // NDC vertices (0,0), (1,0), (0,1) map to (0,2), (8,2), (0,-6).
    // All eight target pixel centers lie strictly inside the triangle.
    const D3D12_VIEWPORT viewport = material_waterfall ? D3D12_VIEWPORT{-8,-6,16,16,0,1} :
        D3D12_VIEWPORT{0,0,width,height,0,1};
    const D3D12_RECT scissor{rect ? 1 : 0, 0, width, height};
    if (cached_depth_only) {
        slot<Targets>(wrapped, 50)(wrapped, 0, nullptr, FALSE, rtvs.data());
        list->ClearDepthStencilView(native_dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        if (refusal == Refusal::mesh_attachment_count)
            slot<Targets>(wrapped, 50)(wrapped, 0, nullptr, FALSE, nullptr);
    } else {
        if (leased && leased->before_submit) {
            // A submission-level refusal skips the entire wrapped list,
            // including its clear. Initialize the readback target separately.
            ComputeCommands clear_targets(device, kept_direct_queue(device), nullptr);
            for (std::size_t i = 0; i < targets.size(); ++i) {
                auto* target = targets[i].Get();
                transition(clear_targets.list.Get(), target, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
                clear_targets.list->ClearRenderTargetView(rtvs[i], clear, 0, nullptr);
                transition(clear_targets.list.Get(), target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON);
            }
            clear_targets.submit_and_wait(device);
        }
        for (const auto target_view : rtvs) slot<Clear>(wrapped, 52)(wrapped, target_view.ptr, clear, 0, nullptr);
        const UINT bound_targets = target_count - (refusal == Refusal::mesh_attachment_count ? 1 : 0);
        slot<Targets>(wrapped, 50)(wrapped, bound_targets, rtvs.data(), FALSE, fixed_depth ? &fixed_dsv : nullptr);
        if (fixed_depth) {
            const auto flags = fixed_stencil ? D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL : D3D12_CLEAR_FLAG_DEPTH;
            list->ClearDepthStencilView(desktop_fixed_dsv, flags, 0.25f, fixed_stencil ? 3 : 0, 0, nullptr);
            if (fixed_stencil) {
                using StencilRef = void(WINAPI*)(IUnknown*,UINT);
                slot<StencilRef>(wrapped,24)(wrapped,7);
            }
        }
    }
    std::vector<ComPtr<ID3D12Resource>> fixed_textures;
    ComPtr<ID3D12Resource> fixed_heap_resource;
    ComPtr<ID3D12DescriptorHeap> fixed_source_heap;
    Mesh57CommittedInput fixed_committed;
    ComPtr<ID3D12Resource> heap86_buffer;
    ComPtr<ID3D12DescriptorHeap> heap86_heap;
    if (heap86 && !bind_mesh86_heap_views(device, guest, wrapped, heap86->variant, heap86_buffer, heap86_heap)) return false;
    slot<Bind>(wrapped, 25)(wrapped, graphics);
    slot<Bind>(wrapped, 34)(wrapped, refusal == Refusal::wrong_root ? translated->wrong_root.Get() : graphics_root);
    if (label && (std::strcmp(label, "mesh-derived-root") == 0 ||
                  std::strcmp(label, "mesh-derived-root-heap") == 0 ||
                  std::strcmp(label, "mesh-derived-root-sgpr") == 0 ||
                  std::strcmp(label, "mesh-derived-root-zero") == 0)) {
        using Constants = void (WINAPI*)(IUnknown*, UINT, UINT, const UINT*, UINT);
        // 1.0 keeps the triangle. 0 collapses it, so a constant that never reaches b0 stays clear.
        const UINT value = std::strcmp(label, "mesh-derived-root-zero") == 0 ? 0u : 0x3f800000u;
        slot<Constants>(wrapped, 40)(wrapped, 0, 1, &value, 0);
    }
    if (indexed_raw) bind_mesh86_indexed_raw(device, guest, wrapped, *indexed_raw, heap86_buffer, heap86_heap);
    void* root_srv_address = nullptr;
    if (cached_root_srv) {
        using Allocate = void* (WINAPI*)(IUnknown*, UINT64, UINT64);
        root_srv_address = slot<Allocate>(wrapped, 148)(wrapped, 16, 16);
        if (!root_srv_address) return false;
        *static_cast<std::uint32_t*>(root_srv_address) = 0x12345678u;
    }
    if (leased) {
        using RootSrv = void (WINAPI*)(IUnknown*, UINT, UINT64);
        slot<RootSrv>(wrapped, 44)(wrapped, 0, leased->address);
    } else if (cached_root_srv) {
        using RootSrv = void (WINAPI*)(IUnknown*, UINT, UINT64);
        slot<RootSrv>(wrapped, 44)(wrapped, 0, reinterpret_cast<UINT64>(root_srv_address));
    } else if (fixed_profile && (!std::memcmp(fixed_profile->magic, "X2WM573", 8) || !std::memcmp(fixed_profile->magic, "X2WM574", 8) ||
                                 !std::memcmp(fixed_profile->magic, "X2WM575", 8) || !std::memcmp(fixed_profile->magic, "X2WM576", 8))) {
        // Guest root4 is b5/space2. DXIL expects the first word of host b0/space0.
        using Constants = void (WINAPI*)(IUnknown*, UINT, UINT, const UINT*, UINT);
        const bool heap = !std::memcmp(fixed_profile->magic, "X2WM575", 8) || !std::memcmp(fixed_profile->magic, "X2WM576", 8);
        const bool buffers = heap || !std::memcmp(fixed_profile->magic, "X2WM574", 8);
        if (buffers && !bind_fixed_mesh_buffers(device, guest, wrapped, refusal, *fixed_profile, fixed_mesh_pixels,
                                                fixed_heap_resource, fixed_source_heap, fixed_textures,
                                                mesh57_input, fixed_committed)) return false;
        const UINT value = heap ? 0x3e000000u + (refusal == Refusal::mesh_outside_heap ? 490u : fixed_mesh_pixels == 3 ? 151u : 147u) : buffers ? 0x3e000000 : fixed_mesh_pixels == 3 ? 0x3f400000 : 0x3e800000; // 0.75 or 0.25 in PARAM12.y / green
        if (refusal != Refusal::incomplete_mesh_constants)
            slot<Constants>(wrapped, 40)(wrapped, 4, 1, &value, 0);
    } else if (!indexed_raw && (cached_mesh_targets || cached_depth_only)) {
        using Constants = void (WINAPI*)(IUnknown*, UINT, UINT, const UINT*, UINT);
        const UINT values[]{17, 29};
        slot<Constants>(wrapped, 40)(wrapped, 0, 1, values, 0);
        if (refusal != Refusal::incomplete_mesh_constants)
            slot<Constants>(wrapped, 40)(wrapped, 0, 1, values + 1, 1);
    }
    if (translated && refusal != Refusal::missing_texture) {
        ID3D12DescriptorHeap* heaps[]{translated->heap.Get()};
        using Heaps = void (WINAPI*)(IUnknown*, UINT, ID3D12DescriptorHeap* const*);
        using Table = void (WINAPI*)(IUnknown*, UINT, UINT64);
        slot<Heaps>(wrapped, 32)(wrapped, 1, heaps);
        slot<Table>(wrapped, 36)(wrapped, 0, translated->gpu);
    }
    if (!mesh) slot<Topology>(wrapped, 20)(wrapped,
        rect || kind == DrawKind::rect ? static_cast<D3D12_PRIMITIVE_TOPOLOGY>(0x11)
                                       : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    if (refusal != Refusal::missing_viewport) slot<Viewport>(wrapped, 21)(wrapped, 1, &viewport);
    slot<Scissor>(wrapped, 22)(wrapped, 1, &scissor);
    if (translated_indexed) {
        using Allocate = void* (WINAPI*)(IUnknown*, UINT64, UINT64);
        using VertexBuffer = void (WINAPI*)(IUnknown*, UINT, UINT, const D3D12_VERTEX_BUFFER_VIEW*);
        constexpr std::uint32_t vertex_values[]{0, 1, 2, 3, 4, 5};
        struct RectVertex { float x, y, z, w; std::uint16_t u, v; UINT flat; };
        static_assert(sizeof(RectVertex) == 24);
        constexpr RectVertex top_left{-2, 1, 0.5f, 1, 0x0000, 0x3400, 53};
        constexpr RectVertex bottom_left{-2, -1, 0.5f, 1, 0x0000, 0x3a00, 7};
        constexpr RectVertex bottom_right{0.5f, -1, 0.5f, 1, 0x3900, 0x3a00, 11};
        constexpr RectVertex top_right{0.5f, 1, 0.5f, 1, 0x3900, 0x3400, 29};
        RectVertex rectangle[]{bottom_left, bottom_right, top_left, top_left, top_right, bottom_left};
        if (refusal == Refusal::rect_bad_w) rectangle[1].w = 2;
        if (refusal == Refusal::rect_bad_shape) rectangle[0].y = -0.25f;
        const UINT vertex_bytes = rect ? sizeof(rectangle) : sizeof(vertex_values);
        void* allocation = alias_cpu && !snapshot_index ? alias_cpu + alias_vb_offset
            : slot<Allocate>(wrapped, 148)(wrapped, vertex_bytes, 16);
        if (!allocation) return false;
        const void* contents = rect ? static_cast<const void*>(rectangle) : vertex_values;
        std::memcpy(allocation, contents, vertex_bytes);
        const UINT bytes = vertex_bytes + (refusal == Refusal::indexed_vertex_range ? 4 : 0);
        const D3D12_VERTEX_BUFFER_VIEW vertex{reinterpret_cast<UINT64>(allocation), bytes,
            static_cast<UINT>(rect ? sizeof(RectVertex) : sizeof(std::uint32_t))};
        slot<VertexBuffer>(wrapped, 48)(wrapped, 0, 1, &vertex);
    }
    if (index_buffer) {
        const auto address = reinterpret_cast<UINT64>(index_buffer->address);
        const auto start = refusal == Refusal::invalid_index ? index_bytes : index_offset;
        const D3D12_INDEX_BUFFER_VIEW view{address + start, index_bytes - index_offset,
                                         draw_right ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT};
        slot<Index>(wrapped, 47)(wrapped, &view);
    }
    ComPtr<ID3D12CommandAllocator> foreign_allocator;
    ComPtr<IUnknown> foreign_list;
    std::array<std::uint32_t, 4> unregistered{};
    void* late_index_write = nullptr;
    if (alias_index) {
        constexpr std::uint16_t narrow_alias[]{99, 0, 1, 2};
        constexpr std::uint32_t wide_alias[]{99, 0, 1, 2};
        const UINT size = draw_right ? sizeof(wide_alias) : sizeof(narrow_alias);
        const UINT64 at = refusal == Refusal::alias_cross_page ? alias_page_bytes - 4 : alias_ib_offset;
        if (draw_right) std::memcpy(alias_cpu + at, wide_alias, size);
        else std::memcpy(alias_cpu + at, narrow_alias, size);
        const D3D12_INDEX_BUFFER_VIEW view{reinterpret_cast<UINT64>(alias_cpu + at), size,
            draw_right ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT};
        slot<Index>(wrapped, 47)(wrapped, &view);
    }
    if (snapshot_index) {
        constexpr std::uint16_t narrow_snapshot[]{99, 0, 1, 2};
        constexpr std::uint32_t wide_snapshot[]{99, 0, 1, 2};
        // Above the 64 KiB snapshot bound the view is refused; the control only needs the readable bytes behind it.
        const UINT size = refusal == Refusal::index_snapshot_bound ? 64 * 1024 + 8
            : draw_right ? sizeof(wide_snapshot) : sizeof(narrow_snapshot);
        char* const at = refusal == Refusal::index_snapshot_unreadable ? snapshot_unreadable : alias_cpu + alias_ib_offset;
        // Valid indices in every readable case: the default-off control must fail if the switch leaks in.
        // The bound control only needs a size above 64 KiB; it must not copy that many bytes out of an
        // eight-byte array, and the shim refuses on the size before it probes readability anyway.
        if (refusal != Refusal::index_snapshot_unreadable) {
            const std::size_t copied = (std::min)(static_cast<std::size_t>(size),
                                                  draw_right ? sizeof(wide_snapshot) : sizeof(narrow_snapshot));
            std::memcpy(at, draw_right ? static_cast<const void*>(wide_snapshot) : static_cast<const void*>(narrow_snapshot),
                        copied);
            if (refusal == Refusal::none) {
                snapshot_stale = at;
                snapshot_stale_bytes = size;
            }
        }
        const D3D12_INDEX_BUFFER_VIEW view{reinterpret_cast<UINT64>(at), size,
            draw_right ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT};
        slot<Index>(wrapped, 47)(wrapped, &view);
    }
    if (upload_index) {
        using Allocate = void* (WINAPI*)(IUnknown*, UINT64, UINT64);
        const UINT element_size = draw_right ? sizeof(std::uint32_t) : sizeof(std::uint16_t);
        const UINT size = 4 * element_size;
        auto* owner = wrapped;
        if (refusal == Refusal::index_upload_foreign) {
            check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&foreign_allocator)),
                "create another recording allocator");
            foreign_list = begin_guest_list(guest, foreign_allocator.Get());
            owner = foreign_list.Get();
        }
        const UINT subview_offset = refusal == Refusal::index_upload_unaligned ? 2 : 4;
        const UINT allocation_size = subview_offset + size - (refusal == Refusal::index_upload_cross ? 2 : 0);
        auto* allocation = refusal == Refusal::index_unregistered ? reinterpret_cast<char*>(unregistered.data())
            : static_cast<char*>(slot<Allocate>(owner, 148)(owner, allocation_size, 16));
        if (!allocation) return false;
        // An invalid index is deliberately visible while ExecuteIndirect records.
        // The current recording upload is GPU-readable and the caller finalizes
        // the contents before submission.
        if (refusal == Refusal::none) {
            std::memset(allocation + subview_offset, 0xff, size);
            late_index_write = allocation + subview_offset;
        }
        const D3D12_INDEX_BUFFER_VIEW view{reinterpret_cast<UINT64>(allocation + subview_offset), size,
            draw_right ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT};
        slot<Index>(wrapped, 47)(wrapped, &view);
    }
    ComPtr<ID3D12RootSignature> retained_compute_root;
    ComPtr<ID3D12PipelineState> retained_compute_pipeline;
    ComPtr<ID3D12Resource> retained_result;
    ComPtr<ID3D12Resource> retained_readback;
    const UINT retained_value = draw_right ? 0xcafe0489 : 0x31ac1579;
    if (restore_compute) {
        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        retained_compute_root = create_root(guest, {2, params, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});
        const auto native_root = native_object<ID3D12RootSignature>(device, guest, retained_compute_root.Get());
        retained_compute_pipeline = writer_pipeline(device, native_root.Get(), "consume_retained_compute_root");
        retained_result = make_buffer(device, 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        retained_readback = make_buffer(device, 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        using Root = void (WINAPI*)(IUnknown*, IUnknown*);
        using Allocate = void* (WINAPI*)(IUnknown*, UINT64, UINT64);
        using Srv = void (WINAPI*)(IUnknown*, UINT, UINT64);
        slot<Root>(wrapped, 33)(wrapped, retained_compute_root.Get());
        auto* const input = static_cast<UINT*>(slot<Allocate>(wrapped, 148)(wrapped, 16, 16));
        if (!input) return false;
        *input = retained_value;
        slot<Srv>(wrapped, 43)(wrapped, 0, reinterpret_cast<UINT64>(input));
        if (draw_right) slot<Root>(wrapped, 33)(wrapped, nullptr);
        else if (kind == DrawKind::rect) slot<Root>(wrapped, 33)(wrapped, retained_compute_root.Get());
    }
    const UINT64 offset = refusal == Refusal::short_argument
        ? sizeof(initial_words) - command_stride(kind) + sizeof(std::uint32_t) : indexed_argument_offset;
    if (argument_snapshot && refusal != Refusal::argument_snapshot_unreadable) {
        // The record the translated signature executes: three indices from StartIndex 1, one instance and the
        // BaseVertex the binding's colour needs for a DrawIndexed, or the same triangle as a Draw. These are the
        // bytes the shim copies while slot 61 records.
        static_assert(sizeof(D3D12_DRAW_ARGUMENTS) == 4 * sizeof(UINT) &&
                      sizeof(D3D12_DRAW_INDEXED_ARGUMENTS) == 5 * sizeof(UINT));
        const UINT record[]{3, 1, indexed ? 1u : 0u, indexed && draw_right ? 3u : 0u, 0};
        argument_stale_bytes = command_stride(kind);
        std::memcpy(argument_snapshot->title + argument_snapshot->offset, record, argument_stale_bytes);
        argument_stale = argument_snapshot->title + argument_snapshot->offset;
    }
    const bool snapshot_pool = snapshot_index || argument_snapshot;
    const UINT64 snapshot_used_before = snapshot_pool ? x2w_d3d12_snapshot_pool_used() : 0;
    const bool direct_psless_dispatch = cached_root_srv &&
        GetEnvironmentVariableA("X2W_MESH86_FIXTURE_PSLESS_DIRECT_DISPATCH", nullptr, 0) != 0;
    if (direct_psless_dispatch) {
        using DispatchMesh = void (WINAPI*)(IUnknown*, UINT, UINT, UINT);
        slot<DispatchMesh>(wrapped, 129)(wrapped, 1, 1, 1);
    } else {
        slot<Execute>(wrapped, 61)(wrapped, signature, 1,
                                   external_arguments ? leased->argument
                                   : argument_snapshot ? argument_snapshot->buffer : arguments->wrapped.Get(),
                                   external_arguments ? leased->argument_offset
                                   : argument_snapshot ? argument_snapshot->offset : offset, nullptr, 0);
    }
    if (snapshot_pool) {
        // Only the snapshot branch can take these bytes during slot 61: this list's recording uploads are the
        // other pool and the alias route never reserves. 8 and 16 bytes round to the same 512-byte chunk unit,
        // and so do the 20 bytes of a DrawIndexed record.
        const UINT64 snapshot_used = x2w_d3d12_snapshot_pool_used() - snapshot_used_before;
        const UINT64 snapshot_expected = refusal == Refusal::none ? 512 : 0;
        if (snapshot_used != snapshot_expected) {
            std::fprintf(stderr, "%s: snapshot pool grew by %llu bytes, expected %llu\n", label,
                         static_cast<unsigned long long>(snapshot_used), static_cast<unsigned long long>(snapshot_expected));
            return false;
        }
    }
    // Slot 61 has already frozen the desktop heap and retained its backing. Release the guest
    // resource before closing/submitting the list, including for the positive readbacks.
    fixed_source_heap.Reset();
    fixed_heap_resource.Reset();
    if (restore_compute) {
        // Leave the previously forwarded root + SRV alone. Only install the
        // consumer PSO and the output UAV that this fixture owns.
        transition(list, retained_result.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetPipelineState(retained_compute_pipeline.Get());
        list->SetComputeRootUnorderedAccessView(1, retained_result->GetGPUVirtualAddress());
        list->Dispatch(1, 1, 1);
        transition(list, retained_result.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyBufferRegion(retained_readback.Get(), 0, retained_result.Get(), 0, 4);
    }
    if (late_index_write) {
        constexpr std::uint16_t narrow_upload[]{99, 0, 1, 2};
        constexpr std::uint32_t wide_upload[]{99, 0, 1, 2};
        if (draw_right) std::memcpy(late_index_write, wide_upload, sizeof(wide_upload));
        else std::memcpy(late_index_write, narrow_upload, sizeof(narrow_upload));
    }
    // The copy is taken while ExecuteIndirect records, so corrupting the title bytes before the submit must
    // not change the draw: a draw that still paints here read the snapshot, not title memory. The argument
    // record is the same proof: a submit-time read of the record would execute 0x4d4d4d4d counts instead.
    if (snapshot_stale) std::memset(snapshot_stale, 0x4d, snapshot_stale_bytes);
    if (argument_stale) std::memset(argument_stale, 0x4d, argument_stale_bytes);
    if (foreign_list) check(slot<HRESULT (WINAPI*)(IUnknown*)>(foreign_list.Get(), 9)(foreign_list.Get()),
        "close other recording");
    const HRESULT closed = slot<HRESULT (WINAPI*)(IUnknown*)>(wrapped, 9)(wrapped);
    if (FAILED(closed)) {
        ComPtr<ID3D12InfoQueue> messages;
        if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&messages)))) {
            for (UINT64 i = 0; i < messages->GetNumStoredMessages(); ++i) {
                SIZE_T size = 0;
                if (FAILED(messages->GetMessage(i, nullptr, &size))) continue;
                std::vector<char> storage(size);
                auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
                if (SUCCEEDED(messages->GetMessage(i, message, &size))) std::fprintf(stderr, "%s\n", message->pDescription);
            }
        }
    }
    check(closed, "close guest command list");
    if (leased) {
        const auto queue = native_object<ID3D12CommandQueue>(device, guest, leased->queue);
        ComPtr<ID3D12Fence> completion;
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&completion)), "create mesh consumer fence");
        if (leased->before_submit) leased->before_submit();
        submit_wrapped(leased->queue, wrapped);
        check(queue->Signal(completion.Get(), 1), "signal mesh consumer completion");
        if (leased->drop_recording) wrapped_list.Reset();
        if (leased->queued) leased->queued(completion.Get());
        check(mesh_fence_reached(completion.Get(), 5000) ? S_OK : E_FAIL, "wait for mesh consumer");
        check(device->GetDeviceRemovedReason(), "leased mesh GPU completion");
    } else {
        if (gate) {
            recording.unlock();
            if (!gate->meet(wrapped)) return false;
        }
        submit(device, list);
        if (gate) recording.lock();
    }

    if (restore_compute) {
        const D3D12_RANGE read{0, 4}, none{0, 0};
        void* mapped = nullptr;
        check(retained_readback->Map(0, &read, &mapped), "map restored compute result");
        UINT actual = 0;
        std::memcpy(&actual, mapped, 4);
        retained_readback->Unmap(0, &none);
        if (actual != retained_value) {
            std::fprintf(stderr, "restored compute readback=%08x expected=%08x\n", actual, retained_value);
            return false;
        }
        std::printf("restored compute root and one uploaded SRV: GPU readback %08x\n", actual);
    }
    if (translated) {
        constexpr Words empty{};
        if (std::memcmp(arguments->address, empty.data(), sizeof(empty))) {
            std::fprintf(stderr, "%s: CPU argument backing changed\n", label);
            return false;
        }
    }

    Words observed{};
    if (arguments) {
        const D3D12_RANGE arg_range{0, sizeof(initial)};
        check(arg_readback->Map(0, &arg_range, &memory), "map argument readback");
        std::memcpy(observed.data(), memory, sizeof(observed));
        arg_readback->Unmap(0, &untouched);
        Words expected = initial_words;
        if (writer) {
            const UINT word = indexed_argument_offset / sizeof(std::uint32_t);
            expected[word] = refusal == Refusal::overflowing_count ? 0xffffffffu
                           : refusal == Refusal::rect_bad_count ? 4
                           : !translated && !indexed && draw_right ? 6 : 3;
            expected[word + 1] = 1;
            if (indexed) expected[word + 2] = draw_right && !translated_indexed ? 4 : 1;
            if (translated_indexed && draw_right) {
                expected[word + 3] = refusal == Refusal::indexed_base_overrun ? 5 : 3;
                expected[word + 4] = 0;
            }
            if (mesh) {
                expected[1] = draw_right ? 2 : 1;
                expected[3] = 1;
            }
        }
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (observed[i] == expected[i]) continue;
            std::fprintf(stderr, "%s: argument word %zu: got 0x%08x, expected 0x%08x\n", label, i, observed[i], expected[i]);
            return false;
        }
    }

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT64 bytes = 0;
    for (const auto& target : targets) {
        const auto desc = target->GetDesc();
        device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &bytes);
        const auto pixel_readback = make_buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        ComputeCommands copy(device, kept_direct_queue(device), nullptr);
        transition(copy.list.Get(), target.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION source{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION destination{pixel_readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        destination.PlacedFootprint = footprint;
        copy.list->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        copy.submit_and_wait(device);

        const D3D12_RANGE pixel_range{0, static_cast<SIZE_T>(bytes)};
        check(pixel_readback->Map(0, &pixel_range, &memory), "map pixel readback");
        UINT painted = 0;
        bool pixels_match = true;
        std::uint32_t first_depth = 0xffffu;
        for (UINT y = 0; y < height; ++y)
            for (UINT x = 0; x < width; ++x) {
                std::uint32_t actual = 0;
                const auto pixel_bytes = cached_depth_only ? 2u : sizeof(actual);
                std::memcpy(&actual, static_cast<char*>(memory) + y * footprint.Footprint.RowPitch + x * pixel_bytes,
                            pixel_bytes);
                if (cached_root_srv && !x && !y) first_depth = actual;
                const bool right_half = x >= width / 2;
                const bool covered = indexed_raw || (cached_depth_only && !cached_depth_pixel) ||
                    (indexed ? right_half == draw_right : translated || !right_half || draw_right);
                const bool drawn = writer && refusal == Refusal::none && covered;  // overflowing_count draws nothing
                const std::uint32_t background = cached_depth_only ? 0xffff : desc.Format == DXGI_FORMAT_R16G16_FLOAT ? 0 : black;
                // A D16_UNORM draw of 0.5 encodes the intermediate 32767.5 as either of the
                // adjacent words 0x7fff and 0x8000. Keep every other depth word exact.
                const auto depth_word = cached_root_srv ? 0x8000u : cached_depth_pixel ? 0x4000u : 0u;
                auto wanted = drawn ? (cached_depth_only ? depth_word :
                    translated ? (draw_right ? green : red) : (right_half ? green : red)) : background;
                if (fixed_mesh_pixels) {
                    const bool white = (fixed_mesh_pixels == 1 || fixed_mesh_pixels >= 3) && target.Get() == targets.front().Get() && x == 2 && y == 0;
                    if (target.Get() == targets.front().Get() && x == 2 && y == 0)
                        std::printf("%s: target zero (2,0) packed RGBA = 0x%08x\n", label, actual);
                    wanted = background;
                    if (white) {
                        const auto mask = fixed_profile->blend.RenderTarget[0].RenderTargetWriteMask;
                        const bool linked = !std::memcmp(fixed_profile->magic, "X2WM572", 8);
                        const bool heap = !std::memcmp(fixed_profile->magic, "X2WM575", 8) || !std::memcmp(fixed_profile->magic, "X2WM576", 8);
                        if (heap) wanted = 0; // This fixture writes all four channels, including alpha.
                        for (UINT channel=0; channel<4; ++channel)
                            if ((mask & (1u<<channel)) && !(linked && channel == 1))
                                wanted |= (heap ? (channel == 1 ? 62u : fixed_mesh_pixels == 5 ? 0u : fixed_mesh_pixels >= 3 ? 191u : 64u) :
                                           channel == 1 && !std::memcmp(fixed_profile->magic, "X2WM574", 8) ? 62u :
                                           channel == 1 && !std::memcmp(fixed_profile->magic, "X2WM573", 8) ?
                                           (fixed_mesh_pixels == 3 ? 0xbfu : 0x40u) : 0xffu) << (8*channel);
                        if (!std::memcmp(fixed_profile->magic,"X2WM576",8))
                            wanted = fixed_mesh_pixels==5 ? 0 : fixed_mesh_pixels==3 ? 0xff00ff00u : 0xff0000ffu;
                    }
                    if (material_waterfall && target.Get()==targets.front().Get() && fixed_mesh_pixels!=2) {
                        // floor(SV_Position.x) selects slot 32 on even pixels
                        // and 36 on odd ones. Variant 5 binds typed null at 32.
                        const bool fine=GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_FINE_LOD",nullptr,0)!=0;
                        wanted=!(x&1) && fixed_mesh_pixels==5 ? 0u :
                            fine ? 0xffff0000u : (x&1) ? 0xff00ff00u : 0xff0000ffu;
                        if (!y) std::printf("waterfall x=%u RGBA=%08x\n",x,actual);
                    }
                }
                if (leased) wanted = right_half ? leased->expected_right.value_or(leased->expected) : leased->expected;
                if (heap86 && drawn) wanted = heap86->expected;
                if (indexed_raw && drawn) wanted = green;
                if (rect) {
                    // NDC pixel centers are x=(-.75,-.25,.25,.75), y=(.5,-.5).
                    // UV follows the clipped original rectangle, not the viewport/scissor.
                    constexpr UINT u[]{80, 112, 143, 175}, v[]{96, 159};
                    wanted = writer && refusal == Refusal::none && (x == 1 || x == 2)
                        ? (0xff350000 | (v[y] << 8) | u[x]) : black;
                }
                if (actual != background) ++painted;
                const bool srv_depth_matches = cached_root_srv && drawn && (actual == 0x7fffu || actual == 0x8000u);
                if (actual == wanted || srv_depth_matches) continue;
                std::fprintf(stderr, "%s: pixel (%u,%u): got 0x%08x, expected 0x%08x\n", label, x, y, actual, wanted);
                pixels_match = false;
            }
        pixel_readback->Unmap(0, &untouched);
        std::printf("%s: %u/%u non-clear pixels%s\n", label, painted, width * height,
                    external_arguments ? "" : ", argument guards intact");
        if (cached_root_srv) std::printf("mesh86 SRV depth 0x%04x\n", first_depth);
        if (!pixels_match) {
            if (kind == DrawKind::rect) report_rect_conversion(device, observed, indexed_argument_offset / sizeof(std::uint32_t));
            return false;
        }
    }
    if (fixed_depth) {
        const UINT plane_count = fixed_stencil ? 2 : 1;
        const auto desc = fixed_depth->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT planes[2]{};
        UINT64 row_sizes[2]{};
        device->GetCopyableFootprints(&desc, 0, plane_count, 0, planes, nullptr, row_sizes, &bytes);
        const auto rb = make_buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        ComputeCommands copy(device, kept_direct_queue(device), nullptr);
        transition(copy.list.Get(), fixed_depth.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        for (UINT plane=0; plane<plane_count; ++plane) {
            D3D12_TEXTURE_COPY_LOCATION src{fixed_depth.Get(),D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,{}};
            src.SubresourceIndex=plane;
            D3D12_TEXTURE_COPY_LOCATION dst{rb.Get(),D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,{}};
            dst.PlacedFootprint=planes[plane];
            copy.list->CopyTextureRegion(&dst,0,0,0,&src,nullptr);
        }
        copy.submit_and_wait(device);
        const D3D12_RANGE range{0,static_cast<SIZE_T>(bytes)};
        check(rb->Map(0,&range,&memory),"map depth/stencil planes");
        bool match=true;
        for (UINT y=0;y<height;++y) for (UINT x=0;x<width;++x) {
            const auto texel=[&](UINT plane) {
                return static_cast<const unsigned char*>(memory)+planes[plane].Offset+
                    y*planes[plane].Footprint.RowPitch+x*row_sizes[plane]/width;
            };
            float z; std::memcpy(&z,texel(0),sizeof(z));
            const auto stencil = fixed_stencil ? *texel(1) : 0;
            const bool hit=fixed_mesh_pixels==1 && x==2 && y==0;
            if (z!=(hit?0.5f:0.25f) || (fixed_stencil && stencil!=(hit?7:3))) {
                std::fprintf(stderr,"%s: depth/stencil (%u,%u) got %.3f/%u, row sizes %llu/%llu\n",label,x,y,z,stencil,row_sizes[0],row_sizes[1]);
                match=false;
            }
        }
        rb->Unmap(0,&untouched);
        if (!match) return false;
        std::printf("%s: 8 texels matched across %u planes, selected depth %.2f\n",
            label, plane_count, fixed_mesh_pixels==1 ? 0.5 : 0.25);
    }
    return true;
}
// Calls refused before any argument is read: one per counted reason, and one with two commands, which is
// counted as other under its signature's kind. The list is closed and dropped.
void refuse_each_reason(ID3D12Device* guest, ID3D12CommandSignature* draw_indexed)
{
    D3D12_INDIRECT_ARGUMENT_DESC dispatch{};
    dispatch.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    const D3D12_COMMAND_SIGNATURE_DESC dispatch_desc{sizeof(D3D12_DISPATCH_ARGUMENTS), 1, &dispatch, 0};
    ComPtr<ID3D12CommandSignature> dispatch_signature;
    check(guest->CreateCommandSignature(&dispatch_desc, nullptr, IID_PPV_ARGS(&dispatch_signature)), "create guest dispatch signature");
    ComPtr<ID3D12CommandAllocator> allocator;
    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "create guest allocator");
    const auto list = begin_guest_list(guest, allocator.Get());
    using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);
    const auto execute = slot<Execute>(list.Get(), 61);
    execute(list.Get(), nullptr, 1, nullptr, 0, nullptr, 0);                    // placeholder signature
    execute(list.Get(), draw_indexed, 1, nullptr, 0, nullptr, 0);               // no desktop graphics pipeline bound
    execute(list.Get(), dispatch_signature.Get(), 1, nullptr, 0, nullptr, 0);   // no desktop compute pipeline bound
    execute(list.Get(), draw_indexed, 2, nullptr, 0, nullptr, 0);               // two commands
    check(slot<HRESULT (WINAPI*)(IUnknown*)>(list.Get(), 9)(list.Get()), "close refusal list");
}

// 300 empty console presents (queue slot 32) reach the render-totals heartbeat; nothing is shown.
std::string render_totals_line(ID3D12Device* guest, const std::wstring& log_path, const char* prefix)
{
    const D3D12_COMMAND_QUEUE_DESC desc{};
    ComPtr<IUnknown> queue;
    check(guest->CreateCommandQueue(&desc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(queue.GetAddressOf())),
          "create guest queue");
    using Present = HRESULT (WINAPI*)(IUnknown*, UINT, const void*, const void*);
    const std::array<unsigned char, 0x50> planes{};
    const std::array<unsigned char, 0x40> present{};
    for (int frame = 0; frame < 300; ++frame) slot<Present>(queue.Get(), 32)(queue.Get(), 0, planes.data(), present.data());
    std::ifstream file(log_path, std::ios::binary);
    std::string line, found;
    while (std::getline(file, line))
        if (line.rfind(prefix, 0) == 0) found = line;
    while (!found.empty() && (found.back() == '\r' || found.back() == '\n')) found.pop_back();
    return found;
}

bool check_translated_refusal_census(const std::wstring& log_path)
{
    const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
    std::string report(needed + 1, '\0');
    x2w_d3d12_census_report(report.data(), report.size());
    report.resize(std::strlen(report.c_str()));
    std::string summary;
    std::vector<std::string> entries;
    std::size_t pos = 0;
    while (pos < report.size()) {
        std::size_t end = report.find('\n', pos);
        if (end == std::string::npos) end = report.size();
        std::string line = report.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("x2w-d3d12 indirect-draw refusals:", 0) == 0) summary = line;
        else if (line.rfind("x2w-d3d12 indirect-draw refusal ", 0) == 0) entries.push_back(line);
        pos = end + 1;
    }
    const std::string expected =
        "x2w-d3d12 indirect-draw refusals: total 6; distinct keys 3, distinct pairs 4 (overflow calls 0)";
    if (summary != expected) {
        std::fprintf(stderr, "indirect-draw refusal census mismatch:\n  got      '%s'\n  expected '%s'\n",
                     summary.c_str(), expected.c_str());
        return false;
    }
    if (entries.size() != 4) {
        std::fprintf(stderr, "indirect-draw refusal census expected 4 detail lines, got %zu\n", entries.size());
        return false;
    }
    struct ParsedEntry {
        unsigned index = 0;
        std::string key;
        std::string reason;
        unsigned long long calls = 0;
    };
    std::vector<ParsedEntry> parsed;
    for (const auto& line : entries) {
        unsigned index = 0;
        char key[32]{};
        char reason[64]{};
        unsigned long long calls = 0;
        if (std::sscanf(line.c_str(), "x2w-d3d12 indirect-draw refusal %u: key=%16[0-9a-f] reason=%63s calls=%llu",
                        &index, key, reason, &calls) != 4 || std::strlen(key) != 16) {
            std::fprintf(stderr, "malformed indirect-draw refusal detail line: '%s'\n", line.c_str());
            return false;
        }
        parsed.push_back({index, key, reason, calls});
    }
    const bool entries_ok =
        parsed[0].index == 1 && parsed[0].reason == "missing_guest_root" && parsed[0].calls == 2 &&
        parsed[1].index == 2 && parsed[1].key == parsed[0].key &&
        parsed[1].reason == "sampled_texture_mismatch" && parsed[1].calls == 1 &&
        parsed[2].index == 3 && parsed[2].key != parsed[0].key &&
        parsed[2].reason == "unsupported_resource_or_entry" && parsed[2].calls == 1 &&
        parsed[3].index == 4 && parsed[3].key != parsed[0].key && parsed[3].key != parsed[2].key &&
        parsed[3].reason == "incomplete_table_buffer" && parsed[3].calls == 2;
    if (!entries_ok) {
        std::fprintf(stderr, "indirect-draw refusal census entries did not match expected per-(key, reason) rows:\n");
        for (const auto& line : entries) std::fprintf(stderr, "  %s\n", line.c_str());
        return false;
    }
    std::ifstream file(log_path, std::ios::binary);
    std::string log_line;
    bool saw_root_log = false, saw_tex_log = false;
    const std::string want_root = "x2w-render translated ExecuteIndirect Draw refused, shader " + parsed[0].key +
        ": translated draw requires the guest pipeline's root signature";
    const std::string want_tex = "x2w-render translated ExecuteIndirect Draw refused, shader " + parsed[0].key +
        ": translated draw requires a matching sampled texture distinct from the target";
    while (std::getline(file, log_line)) {
        if (!log_line.empty() && log_line.back() == '\r') log_line.pop_back();
        if (log_line == want_root) saw_root_log = true;
        if (log_line == want_tex) saw_tex_log = true;
    }
    if (!saw_root_log || !saw_tex_log) {
        std::fprintf(stderr, "indirect-draw refusal log lines missing for key %s (root=%d, texture=%d)\n",
                     parsed[0].key.c_str(), saw_root_log ? 1 : 0, saw_tex_log ? 1 : 0);
        return false;
    }
    std::printf("%s\n", summary.c_str());
    for (const auto& line : entries) std::printf("%s\n", line.c_str());
    return true;
}

bool check_translated_targets(ID3D12Device* device, ID3D12Device* guest, ID3D12RootSignature* writer_root,
                              ID3D12PipelineState* writer, ID3D12RootSignature* title_root, IUnknown* pso,
                              ID3D12CommandSignature* signature, const TranslatedDrawFixture& red_binding,
                              const std::filesystem::path& delayed_manifest = {}, bool fallback_enabled = false)
{
    const TranslatedDrawFixture alias_binding(guest, red, nullptr, false, false, false, true);
    enum class Mode { mrt_two, color_and_dsv, depth_only, no_attachments, alias_rtv1, direct_missing, direct_ready };
    const auto run_mode = [&](Mode mode, const char* label) -> bool {
        const bool direct = mode == Mode::direct_missing || mode == Mode::direct_ready;
        const auto& binding = mode == Mode::alias_rtv1 ? alias_binding : red_binding;
        PlacedBuffer arguments(device, guest, static_cast<UINT>(sizeof(initial)), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        Words initial_words = initial;
        initial_words[1 + command_stride(DrawKind::vertices) / sizeof(std::uint32_t)] = 0x3c3c3c3c;
        const auto upload = make_buffer(device, sizeof(initial_words), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* memory = nullptr;
        const D3D12_RANGE untouched{0, 0};
        check(upload->Map(0, &untouched, &memory), "map targets upload");
        std::memcpy(memory, initial_words.data(), sizeof(initial_words));
        upload->Unmap(0, nullptr);

        const D3D12_RESOURCE_DESC color_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, {1, 0},
            D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
        const D3D12_RESOURCE_DESC depth_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, DXGI_FORMAT_D16_UNORM, {1, 0},
            D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL};
        constexpr float clear[]{0, 0, 0, 1};
        D3D12_CLEAR_VALUE color_clear{format, {0, 0, 0, 1}};
        D3D12_CLEAR_VALUE depth_clear{DXGI_FORMAT_D16_UNORM, {0, 0, 0, 1}};
        depth_clear.DepthStencil = {1.0f, 0};

        const auto color0 = resource(device, color_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &color_clear);
        const auto color1 = resource(device, color_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &color_clear);
        const auto depth = resource(device, depth_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &depth_clear);

        const D3D12_DESCRIPTOR_HEAP_DESC rtv_heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
        ComPtr<ID3D12DescriptorHeap> rtv_heap;
        check(device->CreateDescriptorHeap(&rtv_heap_desc, IID_PPV_ARGS(&rtv_heap)), "create targets rtv heap");
        const UINT rtv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        D3D12_CPU_DESCRIPTOR_HANDLE rtvs[2]{
            rtv_heap->GetCPUDescriptorHandleForHeapStart(),
            {rtv_heap->GetCPUDescriptorHandleForHeapStart().ptr + rtv_inc}};
        guest->CreateRenderTargetView(color0.Get(), nullptr, rtvs[0]);
        ID3D12Resource* rtv1_res = mode == Mode::alias_rtv1 ? binding.sampled.Get() : color1.Get();
        guest->CreateRenderTargetView(rtv1_res, nullptr, rtvs[1]);

        const D3D12_DESCRIPTOR_HEAP_DESC dsv_heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
        ComPtr<ID3D12DescriptorHeap> dsv_heap;
        check(guest->CreateDescriptorHeap(&dsv_heap_desc, IID_PPV_ARGS(&dsv_heap)), "create targets dsv heap");
        using GetCpu = UINT64(WINAPI*)(IUnknown*, void*);
        D3D12_CPU_DESCRIPTOR_HANDLE guest_dsv{slot<GetCpu>(dsv_heap.Get(), 9)(dsv_heap.Get(), nullptr)};
        const D3D12_CPU_DESCRIPTOR_HANDLE native_dsv =
            native_object<ID3D12DescriptorHeap>(device, guest, dsv_heap.Get())->GetCPUDescriptorHandleForHeapStart();
        D3D12_DEPTH_STENCIL_VIEW_DESC dsv_desc{};
        dsv_desc.Format = DXGI_FORMAT_D16_UNORM;
        dsv_desc.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        guest->CreateDepthStencilView(depth.Get(), &dsv_desc, guest_dsv);

        ComPtr<ID3D12CommandAllocator> allocator;
        check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "create targets allocator");
        auto wrapped_list = begin_guest_list(guest, allocator.Get());
        auto* wrapped = wrapped_list.Get();
        const auto native_list = native_object<ID3D12GraphicsCommandList>(device, guest, wrapped);
        auto* list = native_list.Get();

        transition(list, arguments.native.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyBufferRegion(arguments.native.Get(), 0, upload.Get(), 0, sizeof(initial_words));
        transition(list, arguments.native.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->SetPipelineState(writer);
        list->SetComputeRootSignature(writer_root);
        list->SetComputeRootUnorderedAccessView(0, arguments.native->GetGPUVirtualAddress());
        list->Dispatch(1, 1, 1);
        transition(list, arguments.native.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);

        using Bind = void (WINAPI*)(IUnknown*, IUnknown*);
        using Clear = void (WINAPI*)(IUnknown*, SIZE_T, const float*, UINT, const D3D12_RECT*);
        using Targets = void (WINAPI*)(IUnknown*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL, const D3D12_CPU_DESCRIPTOR_HANDLE*);
        using Topology = void (WINAPI*)(IUnknown*, D3D12_PRIMITIVE_TOPOLOGY);
        using Viewport = void (WINAPI*)(IUnknown*, UINT, const D3D12_VIEWPORT*);
        using Scissor = void (WINAPI*)(IUnknown*, UINT, const D3D12_RECT*);
        using Heaps = void (WINAPI*)(IUnknown*, UINT, ID3D12DescriptorHeap* const*);
        using Table = void (WINAPI*)(IUnknown*, UINT, UINT64);
        using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);

        slot<Clear>(wrapped, 52)(wrapped, rtvs[0].ptr, clear, 0, nullptr);
        if (mode == Mode::mrt_two) slot<Clear>(wrapped, 52)(wrapped, rtvs[1].ptr, clear, 0, nullptr);
        if (mode == Mode::mrt_two || mode == Mode::alias_rtv1)
            slot<Targets>(wrapped, 50)(wrapped, 2, rtvs, FALSE, nullptr);
        else if (mode == Mode::color_and_dsv || direct) {
            slot<Targets>(wrapped, 50)(wrapped, 1, rtvs, FALSE, &guest_dsv);
            list->ClearDepthStencilView(native_dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        } else if (mode == Mode::depth_only) {
            slot<Targets>(wrapped, 50)(wrapped, 0, nullptr, FALSE, &guest_dsv);
            list->ClearDepthStencilView(native_dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
        } else {
            slot<Targets>(wrapped, 50)(wrapped, 0, nullptr, FALSE, nullptr);
        }

        ComPtr<ID3D12QueryHeap> query_heap;
        ComPtr<ID3D12Resource> query_readback;
        if (mode == Mode::depth_only) {
            const D3D12_QUERY_HEAP_DESC query_desc{D3D12_QUERY_HEAP_TYPE_OCCLUSION, 1, 0};
            check(device->CreateQueryHeap(&query_desc, IID_PPV_ARGS(&query_heap)), "create depth-only occlusion query heap");
            query_readback = make_buffer(device, sizeof(std::uint64_t), D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        }
        if (direct) {
            const D3D12_QUERY_HEAP_DESC query_desc{D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 1, 0};
            check(device->CreateQueryHeap(&query_desc, IID_PPV_ARGS(&query_heap)), "create direct draw query heap");
            query_readback = make_buffer(device, sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS),
                                         D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        }

        const D3D12_VIEWPORT viewport{0, 0, width, height, 0, 1};
        const D3D12_RECT scissor{0, 0, width, height};
        slot<Bind>(wrapped, 25)(wrapped, pso);
        slot<Bind>(wrapped, 34)(wrapped, title_root);
        ID3D12DescriptorHeap* heaps[]{binding.heap.Get()};
        slot<Heaps>(wrapped, 32)(wrapped, 1, heaps);
        slot<Table>(wrapped, 36)(wrapped, 0, binding.gpu);
        slot<Topology>(wrapped, 20)(wrapped, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        slot<Viewport>(wrapped, 21)(wrapped, 1, &viewport);
        slot<Scissor>(wrapped, 22)(wrapped, 1, &scissor);
        if (mode == Mode::depth_only) list->BeginQuery(query_heap.Get(), D3D12_QUERY_TYPE_OCCLUSION, 0);
        if (direct) {
            using Draw = void (WINAPI*)(IUnknown*, UINT, UINT, UINT, UINT);
            list->BeginQuery(query_heap.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
            slot<Draw>(wrapped, 12)(wrapped, 3, 1, 0, 0);
            list->EndQuery(query_heap.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0);
            list->ResolveQueryData(query_heap.Get(), D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, 1, query_readback.Get(), 0);
        } else {
            slot<Execute>(wrapped, 61)(wrapped, signature, 1, arguments.wrapped.Get(), argument_offset, nullptr, 0);
        }
        if (mode == Mode::depth_only) {
            list->EndQuery(query_heap.Get(), D3D12_QUERY_TYPE_OCCLUSION, 0);
            list->ResolveQueryData(query_heap.Get(), D3D12_QUERY_TYPE_OCCLUSION, 0, 1, query_readback.Get(), 0);
        }
        check(slot<HRESULT(WINAPI*)(IUnknown*)>(wrapped, 9)(wrapped), "close targets list");

        const D3D12_COMMAND_QUEUE_DESC queue_desc{};
        ComPtr<IUnknown> guest_queue;
        check(guest->CreateCommandQueue(&queue_desc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(guest_queue.GetAddressOf())),
              "create targets queue");
        IUnknown* lists[]{wrapped};
        slot<void (WINAPI*)(IUnknown*, UINT, IUnknown* const*)>(guest_queue.Get(), 10)(guest_queue.Get(), 1, lists);
        const auto native_queue = native_object<ID3D12CommandQueue>(device, guest, guest_queue.Get());
        ComPtr<ID3D12Fence> fence;
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "create targets fence");
        check(native_queue->Signal(fence.Get(), 1), "signal targets fence");
        HANDLE done = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        check(fence->SetEventOnCompletion(1, done), "set targets fence event");
        WaitForSingleObject(done, INFINITE);
        CloseHandle(done);

        if (mode == Mode::depth_only) {
            std::uint64_t samples = 0;
            const D3D12_RANGE query_range{0, sizeof(samples)};
            check(query_readback->Map(0, &query_range, &memory), "map depth-only occlusion query");
            std::memcpy(&samples, memory, sizeof(samples));
            query_readback->Unmap(0, &untouched);
            const auto expected_samples = static_cast<std::uint64_t>(width) * height;
            if (samples != expected_samples) {
                std::fprintf(stderr, "%s: expected %llu rasterized samples, got %llu\n",
                             label, static_cast<unsigned long long>(expected_samples),
                             static_cast<unsigned long long>(samples));
                return false;
            }
        }

        if (direct) {
            D3D12_QUERY_DATA_PIPELINE_STATISTICS stats{};
            const D3D12_RANGE range{0, sizeof(stats)};
            check(query_readback->Map(0, &range, &memory), "map direct draw query");
            std::memcpy(&stats, memory, sizeof(stats));
            query_readback->Unmap(0, &untouched);
            const UINT64 expected = mode == Mode::direct_ready || fallback_enabled ? 3 : 0;
            if (stats.IAVertices != expected) {
                std::fprintf(stderr, "%s: IA vertices %llu, expected %llu\n", label, stats.IAVertices, expected);
                return false;
            }
        }
        const auto read_pixels = [&](ID3D12Resource* target, std::uint32_t expected_pixel, const char* which) -> bool {
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
            UINT64 bytes = 0;
            const auto desc = target->GetDesc();
            device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &bytes);
            const auto readback = make_buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            ComputeCommands copy(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
            transition(copy.list.Get(), target, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION src{target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
            D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
            dst.PlacedFootprint = footprint;
            copy.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            copy.submit_and_wait(device);
            const D3D12_RANGE range{0, static_cast<SIZE_T>(bytes)};
            check(readback->Map(0, &range, &memory), "map targets readback");
            bool ok = true;
            for (UINT y = 0; y < height; ++y)
                for (UINT x = 0; x < width; ++x) {
                    std::uint32_t actual = 0;
                    const auto size = desc.Format == DXGI_FORMAT_D16_UNORM ? sizeof(std::uint16_t) : sizeof(actual);
                    std::memcpy(&actual, static_cast<char*>(memory) + y * footprint.Footprint.RowPitch + x * size, size);
                    if (actual != expected_pixel) {
                        std::fprintf(stderr, "%s (%s) pixel (%u,%u): got 0x%08x, expected 0x%08x\n",
                                     label, which, x, y, actual, expected_pixel);
                        ok = false;
                    }
                }
            readback->Unmap(0, &untouched);
            return ok;
        };
        const bool expect_draw = mode == Mode::mrt_two || mode == Mode::color_and_dsv || mode == Mode::direct_ready;
        if (!read_pixels(color0.Get(), expect_draw ? red : black, "rtv0")) return false;
        if (mode == Mode::mrt_two && !read_pixels(color1.Get(), black, "rtv1")) return false;
        if (mode == Mode::direct_missing && !read_pixels(depth.Get(), 0xffff, "dsv")) return false;
        std::printf("%s: OK\n", label);
        return true;
    };
    if (!delayed_manifest.empty()) {
        auto staged_manifest = delayed_manifest;
        staged_manifest += ".staged";
        std::filesystem::rename(delayed_manifest, staged_manifest);
        if (!run_mode(Mode::direct_missing, "missing translation")) return false;
        const auto request = delayed_manifest.parent_path() / ("req_" + delayed_manifest.stem().string() + ".a");
        if (!std::filesystem::exists(request)) {
            std::fprintf(stderr, "missing draw did not publish its shader request\n");
            return false;
        }
        std::filesystem::rename(staged_manifest, delayed_manifest);
        Sleep(1100);  // The runtime polls absent manifests at one-second intervals.
        return run_mode(Mode::direct_ready, "published translation");
    }
    const bool ok =
        run_mode(Mode::mrt_two, "translated indirect MRT (2 color targets)") &&
        run_mode(Mode::color_and_dsv, "translated indirect color + DSV") &&
        run_mode(Mode::depth_only, "translated indirect depth-only (0 RTV + DSV)") &&
        run_mode(Mode::no_attachments, "translated indirect refuses 0 RTV + no DSV") &&
        run_mode(Mode::alias_rtv1, "translated indirect refuses sampled texture aliasing RTV 1");
    if (!ok) return false;
    const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
    std::string report(needed + 1, '\0');
    x2w_d3d12_census_report(report.data(), report.size());
    if (report.find("reason=sampled_texture_mismatch calls=1") == std::string::npos) {
        std::fprintf(stderr, "expected sampled_texture_mismatch refusal for RTV 1 alias in census report:\n%s\n", report.c_str());
        return false;
    }
    return true;
}

bool check_indirect_other_refusal_census(const std::wstring& log_path)
{
    const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
    std::string report(needed + 1, '\0');
    x2w_d3d12_census_report(report.data(), report.size());
    report.resize(std::strlen(report.c_str()));
    std::string summary;
    std::vector<std::string> entries;
    bool saw_indirect_draw = false;
    std::size_t pos = 0;
    while (pos < report.size()) {
        std::size_t end = report.find('\n', pos);
        if (end == std::string::npos) end = report.size();
        std::string line = report.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("x2w-d3d12 indirect-other refusals:", 0) == 0) summary = line;
        else if (line.rfind("x2w-d3d12 indirect-other refusal ", 0) == 0) entries.push_back(line);
        else if (line.rfind("x2w-d3d12 indirect-draw refusal", 0) == 0) saw_indirect_draw = true;
        pos = end + 1;
    }
    if (saw_indirect_draw) {
        std::fprintf(stderr, "indirect-other refusal census saw unexpected indirect-draw refusal lines\n");
        return false;
    }
    const std::string expected =
        "x2w-d3d12 indirect-other refusals: total 4; distinct keys 2, distinct pairs 3 (overflow calls 0)";
    if (summary != expected) {
        std::fprintf(stderr, "indirect-other refusal census mismatch:\n  got      '%s'\n  expected '%s'\n",
                     summary.c_str(), expected.c_str());
        return false;
    }
    if (entries.size() != 3) {
        std::fprintf(stderr, "indirect-other refusal census expected 3 detail lines, got %zu\n", entries.size());
        return false;
    }
    struct ParsedEntry {
        unsigned index = 0;
        std::string key;
        std::string reason;
        unsigned long long calls = 0;
    };
    std::vector<ParsedEntry> parsed;
    for (const auto& line : entries) {
        unsigned index = 0;
        char key[32]{};
        char reason[64]{};
        unsigned long long calls = 0;
        if (std::sscanf(line.c_str(), "x2w-d3d12 indirect-other refusal %u: key=%16[0-9a-f] reason=%63s calls=%llu",
                        &index, key, reason, &calls) != 4 || std::strlen(key) != 16) {
            std::fprintf(stderr, "malformed indirect-other refusal detail line: '%s'\n", line.c_str());
            return false;
        }
        parsed.push_back({index, key, reason, calls});
    }
    const std::string zero_key = "0000000000000000";
    const bool entries_ok =
        parsed[0].index == 1 && parsed[0].key != zero_key &&
        parsed[0].reason == "missing_viewport_or_scissor" && parsed[0].calls == 2 &&
        parsed[1].index == 2 && parsed[1].key == parsed[0].key &&
        parsed[1].reason == "argument_outside_placed_buffer" && parsed[1].calls == 1 &&
        parsed[2].index == 3 && parsed[2].key == zero_key &&
        parsed[2].reason == "graphics_multi_command" && parsed[2].calls == 1;
    if (!entries_ok) {
        std::fprintf(stderr, "indirect-other refusal census entries did not match expected per-(key, reason) rows:\n");
        for (const auto& line : entries) std::fprintf(stderr, "  %s\n", line.c_str());
        return false;
    }
    std::ifstream file(log_path, std::ios::binary);
    std::string log_line;
    bool saw_vp_log = false, saw_arg_log = false, saw_multi_log = false;
    const std::string want_vp = "x2w-render ExecuteIndirect refused, key " + parsed[0].key +
        " [missing_viewport_or_scissor]: translated indirect draw requires bound target or depth view, viewport and scissor";
    const std::string want_arg = "x2w-render ExecuteIndirect refused, key " + parsed[0].key +
        " [argument_outside_placed_buffer]: argument record is outside a unique placed buffer";
    const std::string want_multi = "x2w-render ExecuteIndirect refused, key " + zero_key +
        " [graphics_multi_command]: indirect graphics requires one command and no count buffer";
    while (std::getline(file, log_line)) {
        if (!log_line.empty() && log_line.back() == '\r') log_line.pop_back();
        if (log_line == want_vp) saw_vp_log = true;
        if (log_line == want_arg) saw_arg_log = true;
        if (log_line == want_multi) saw_multi_log = true;
    }
    if (!saw_vp_log || !saw_arg_log || !saw_multi_log) {
        std::fprintf(stderr, "indirect-other refusal log lines missing (vp=%d, arg=%d, multi=%d)\n",
                     saw_vp_log ? 1 : 0, saw_arg_log ? 1 : 0, saw_multi_log ? 1 : 0);
        return false;
    }
    std::printf("%s\n", summary.c_str());
    for (const auto& line : entries) std::printf("%s\n", line.c_str());
    return true;
}

// #3899: the two snapshot draws must not be refused at all, and the three controls (opt-in unset,
// above the bound, unreadable) must be the only indirect-other refusals: one (key, reason) pair of
// index_no_desktop_range with calls 3.
bool check_index_snapshot_census()
{
    const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
    std::string report(needed + 1, '\0');
    x2w_d3d12_census_report(report.data(), report.size());
    report.resize(std::strlen(report.c_str()));
    std::string summary;
    unsigned rows = 0;
    unsigned long long bound_calls = 0;
    // Calls per pipeline key, so the assertion can name the two groups the fixture actually records.
    std::vector<unsigned long long> calls_per_key;
    std::size_t pos = 0;
    while (pos < report.size()) {
        std::size_t end = report.find('\n', pos);
        if (end == std::string::npos) end = report.size();
        std::string line = report.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("x2w-d3d12 indirect-other refusals:", 0) == 0) summary = line;
        else if (line.rfind("x2w-d3d12 indirect-other refusal ", 0) == 0) {
            ++rows;
            char reason[64]{};
            unsigned long long calls = 0;
            if (std::sscanf(line.c_str(), "x2w-d3d12 indirect-other refusal %*u: key=%*16[0-9a-f] reason=%63s calls=%llu",
                            reason, &calls) == 2 && std::strcmp(reason, "index_no_desktop_range") == 0) {
                bound_calls += calls;
                calls_per_key.push_back(calls);
            }
        }
        pos = end + 1;
    }
    // The fixture records two groups on purpose: the default-off control draws the left pipeline, so it is
    // refused alone on that key, while the above-bound and unreadable controls both run the right pipeline and
    // share its key.  Assert that shape and those counts, so a control that starts failing for a different
    // reason, or two controls drifting onto separate keys, still fails here.  (Named keys as measured on
    // Windows 11 + WARP: 14192ae7230ab757 for the default-off draw, dffa3f8eb5229d79 for both opt-in controls.)
    std::sort(calls_per_key.begin(), calls_per_key.end());
    const bool summary_ok = summary.find("total 3;") != std::string::npos;
    const bool shape_ok = rows == 2 && calls_per_key.size() == 2 && calls_per_key[0] == 1 && calls_per_key[1] == 2;
    if (!summary_ok || !shape_ok || bound_calls != 3) {
        std::fprintf(stderr, "index snapshot census mismatch:\n  got      '%s' (%u rows, %llu index-no-range calls)\n"
                             "  expected 'total 3' over two index_no_desktop_range groups of 1 and 2 calls\n",
                     summary.c_str(), rows, bound_calls);
        return false;
    }
    std::printf("%s\n", summary.c_str());
    return true;
}

// #3899b: one sample of the indirect-other census rows that carry the two argument snapshot reasons.
struct ArgumentSnapshotCensus {
    std::string summary;
    unsigned rows = 0;
    unsigned long long missing_calls = 0, outside_calls = 0;
    bool known_reason = true;
};

ArgumentSnapshotCensus sample_argument_snapshot_census()
{
    const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
    std::string report(needed + 1, '\0');
    x2w_d3d12_census_report(report.data(), report.size());
    report.resize(std::strlen(report.c_str()));
    ArgumentSnapshotCensus census;
    std::size_t pos = 0;
    while (pos < report.size()) {
        std::size_t end = report.find('\n', pos);
        if (end == std::string::npos) end = report.size();
        std::string line = report.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("x2w-d3d12 indirect-other refusals:", 0) == 0) census.summary = line;
        else if (line.rfind("x2w-d3d12 indirect-other refusal ", 0) == 0) {
            ++census.rows;
            char reason[64]{};
            unsigned long long calls = 0;
            if (std::sscanf(line.c_str(), "x2w-d3d12 indirect-other refusal %*u: key=%*16[0-9a-f] reason=%63s calls=%llu",
                            reason, &calls) == 2) {
                if (std::strcmp(reason, "missing_argument_resource") == 0) census.missing_calls += calls;
                else if (std::strcmp(reason, "argument_outside_placed_buffer") == 0) census.outside_calls += calls;
                else census.known_reason = false;
            } else census.known_reason = false;
        }
        pos = end + 1;
    }
    return census;
}

// #3899b: a refusal control only proves its shape if it is the row that appeared.  Comparing the totals at the
// end of the process would still pass if the outside-placement control refused as missing_argument_resource and
// the missing-resource control refused as argument_outside_placed_buffer: the totals are the same whichever
// control added which row.  Assert one new row on the reason the shape names, and update `before` for the next run.
bool expect_argument_snapshot_refusal(ArgumentSnapshotCensus& before, const char* reason, const char* label)
{
    const ArgumentSnapshotCensus after = sample_argument_snapshot_census();
    const bool missing_expected = std::strcmp(reason, "missing_argument_resource") == 0;
    const unsigned long long missing_added = after.missing_calls - before.missing_calls;
    const unsigned long long outside_added = after.outside_calls - before.outside_calls;
    const bool ok = after.known_reason && after.rows == before.rows + 1 &&
        missing_added == (missing_expected ? 1u : 0u) && outside_added == (missing_expected ? 0u : 1u);
    if (!ok) {
        std::fprintf(stderr, "argument snapshot census mismatch after '%s':\n"
                             "  got      '%s' (%u rows, +%u; %llu missing-resource calls, +%llu;"
                             " %llu outside-placement calls, +%llu; known %d)\n"
                             "  expected exactly one new row on %s\n",
                     label, after.summary.c_str(), after.rows, after.rows - before.rows,
                     after.missing_calls, missing_added, after.outside_calls, outside_added,
                     after.known_reason ? 1 : 0, reason);
    }
    before = after;
    return ok;
}

// #3899b: the two argument snapshot draws must not be refused at all, and the three controls must be the only
// indirect-other refusals on the two argument reasons of the census (#3899): a record whose buffer has no desktop
// resource (the opt-in unset, and a readable page decommitted), and a record outside a unique placed buffer (the
// opt-in unset). Every control records on the left pipeline, so each reason is one (key, reason) pair: assert the
// reasons and the calls, not the keys, which are the fixture's own plumbing.  The per-run check above attributes
// each row to its control; these end-of-process totals still catch an unexpected extra refusal.
bool check_argument_snapshot_census()
{
    const ArgumentSnapshotCensus census = sample_argument_snapshot_census();
    // Assert the reasons and their call counts, not how many (key, reason) pairs the fixture's own pipelines
    // happen to produce: the first Windows run recorded three pairs over two keys for the same three refusals
    // (2 missing-resource, 1 outside-placement), which is plumbing, not the behaviour under test.  A control
    // that starts failing for a different reason still fails this, through known_reason.
    const bool summary_ok = census.summary.find("total 3;") != std::string::npos;
    // R0Y00 measured this on f57e73d3 (WARP + RTX 4060, debug layer on): total 3 over two pipeline keys,
    // three distinct (key, reason) pairs, 2 missing and 1 outside.  Assert that number of pairs as well as
    // both reason totals, so a control that moved onto another key still fails here.
    const bool shape_ok = census.rows == 3 && census.missing_calls == 2 && census.outside_calls == 1;
    if (!summary_ok || !shape_ok || !census.known_reason) {
        std::fprintf(stderr, "argument snapshot census mismatch:\n  got      '%s' (%u rows, %llu missing-resource calls,"
                             " %llu outside-placement calls, known %d)\n"
                             "  expected 'total 3': two missing_argument_resource calls and one"
                             " argument_outside_placed_buffer call\n",
                     census.summary.c_str(), census.rows, census.missing_calls, census.outside_calls,
                     census.known_reason ? 1 : 0);
        return false;
    }
    std::printf("%s\n", census.summary.c_str());
    return true;
}

// One ExecuteIndirect that must record `reason`, or a control that must refuse some other way.
// The matching check's accept/refuse decision is what the control distinguishes.
int run_bucket_refusal_case(ID3D12Device* device, ID3D12Device* guest, const char* name, bool control)
{
    const bool mesh_stream = std::strcmp(name, "mesh-profile-86") == 0;
    const bool mesh_profile = mesh_stream || std::strcmp(name, "mesh-profile") == 0;
    const bool pipeline_kind = std::strcmp(name, "pipeline-kind") == 0;
    const bool non_direct = std::strcmp(name, "non-direct") == 0;
    const bool guest_root = std::strcmp(name, "guest-root") == 0;
    const bool draw_off = std::strcmp(name, "translated-draw-off") == 0;
    const bool no_translation = std::strcmp(name, "no-translation") == 0;
    const bool placeholder = std::strcmp(name, "placeholder") == 0;
    const bool compute = std::strcmp(name, "compute-pipeline") == 0;
    if (!(mesh_profile || pipeline_kind || non_direct || guest_root || draw_off || no_translation || placeholder || compute))
        return 2;
    if ((mesh_profile || pipeline_kind) && !supports_mesh(device)) {
        std::puts("indirect mesh capability skip: mesh shaders unavailable");
        return 77;
    }
    const bool opt_in = draw_off && control;
    check(SetEnvironmentVariableA("X2W_TRANSLATED_INDIRECT_DRAW", opt_in ? "1" : nullptr) || !opt_in ? S_OK : E_FAIL,
          "set translated indirect draw opt-in");
    if (!opt_in && GetEnvironmentVariableA("X2W_TRANSLATED_INDIRECT_DRAW", nullptr, 0)) return 1;

    const D3D12_ROOT_SIGNATURE_DESC root_desc{0, nullptr, 0, nullptr,
                                              D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    // Two empty signatures can share one desktop root, so the mismatch comparison sees them as equal.
    // The hit case binds a one-constant signature. The pipeline stays on the empty root.
    D3D12_ROOT_PARAMETER other_constant{};
    other_constant.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    other_constant.Constants.ShaderRegister = 0;
    other_constant.Constants.Num32BitValues = 1;
    other_constant.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    const D3D12_ROOT_SIGNATURE_DESC other_desc{1, &other_constant, 0, nullptr,
                                              D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    const auto root_a = create_root(guest, root_desc);
    const auto root_b = create_root(guest, (guest_root && !control) ? other_desc : root_desc);
    const bool desktop = guest_root || pipeline_kind || (no_translation && control);
    // The no-translation hit binds a slot 57 pipeline and no root, so the key comes from the
    // creation-time stream hash. Its control still binds a matching desktop pipeline.
    // mesh-profile-86 uses a slot 86 placeholder whose cache key stays 0, so the profile clause
    // depends on the recorded path being 86 as well as 57.
    const bool console = (mesh_profile && !mesh_stream && !control) || draw_off || (no_translation && !control);
    ComPtr<IUnknown> pipeline;
    if (desktop) {
        const auto vs = compile("vertex", "vs_5_0");
        const auto ps = compile("pixel", "ps_5_0");
        pipeline = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS>(
            guest, root_a.Get(), {vs->GetBufferPointer(), vs->GetBufferSize()}, {ps->GetBufferPointer(), ps->GetBufferSize()});
    } else if (mesh_stream) {
        alignas(8) unsigned char raw[8]{};
        D3D12_PIPELINE_STATE_STREAM_DESC stream;
        stream.SizeInBytes = sizeof(raw);
        stream.pPipelineStateSubobjectStream = raw;
        using Create = HRESULT (WINAPI*)(IUnknown*, const D3D12_PIPELINE_STATE_STREAM_DESC*, REFIID, void**);
        check(slot<Create>(guest, 86)(guest, &stream, __uuidof(ID3D12PipelineState),
                                       reinterpret_cast<void**>(pipeline.GetAddressOf())),
              "create slot 86 placeholder");
    } else if (console) {
        // Slot 57 copies a 0x300-byte descriptor. A shorter buffer would be read past its end.
        alignas(16) unsigned char raw[0x300]{};
        auto* words = reinterpret_cast<std::uint64_t*>(raw);
        words[0] = reinterpret_cast<std::uint64_t>(root_a.Get());
        using Create = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
        check(slot<Create>(guest, 57)(guest, raw, __uuidof(ID3D12PipelineState),
                                       reinterpret_cast<void**>(pipeline.GetAddressOf())),
              "create slot 57 pipeline");
    }

    const bool mesh_sig = (mesh_profile && !mesh_stream) || (mesh_stream && !control) || (pipeline_kind && !control);
    const bool dispatch_sig = compute && !control;
    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = mesh_sig ? D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH
                  : dispatch_sig ? D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH
                                 : D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
    const UINT stride = mesh_sig ? sizeof(D3D12_DISPATCH_MESH_ARGUMENTS)
                      : dispatch_sig ? sizeof(D3D12_DISPATCH_ARGUMENTS)
                                     : sizeof(D3D12_DRAW_ARGUMENTS);
    ComPtr<ID3D12CommandSignature> signature;
    if (!placeholder || control) {
        const D3D12_COMMAND_SIGNATURE_DESC desc{stride, 1, &argument, 0};
        const HRESULT created = guest->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&signature));
        if (mesh_sig && FAILED(created)) {
            std::puts("indirect mesh capability skip: dispatch-mesh signature unavailable");
            return 77;
        }
        check(created, "create bucket signature");
    }

    const auto list_type = non_direct && !control ? D3D12_COMMAND_LIST_TYPE_COMPUTE : D3D12_COMMAND_LIST_TYPE_DIRECT;
    ComPtr<ID3D12CommandAllocator> allocator;
    check(guest->CreateCommandAllocator(list_type, IID_PPV_ARGS(&allocator)), "create bucket allocator");
    const auto list = begin_guest_list(guest, allocator.Get(), list_type);
    using Bind = void (WINAPI*)(IUnknown*, IUnknown*);
    ID3D12RootSignature* bound_root = nullptr;
    if (guest_root) bound_root = control ? root_a.Get() : root_b.Get();
    else if (draw_off || (desktop && control) || (pipeline_kind && !control)) bound_root = root_a.Get();
    if (bound_root) slot<Bind>(list.Get(), 34)(list.Get(), bound_root);
    if (pipeline) slot<Bind>(list.Get(), 25)(list.Get(), pipeline.Get());
    // Hit: a target, viewport and scissor, and a root other than the pipeline's. The root clause
    // refuses that call. The control binds the pipeline root and no target, so it is refused as
    // no_render_target instead.
    ComPtr<ID3D12Resource> guest_root_target;
    ComPtr<ID3D12DescriptorHeap> guest_root_heap;
    if (guest_root && !control) {
        const D3D12_RESOURCE_DESC color_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, {1, 0},
            D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
        D3D12_CLEAR_VALUE color_clear{format, {0, 0, 0, 1}};
        guest_root_target = resource(device, color_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &color_clear);
        const D3D12_DESCRIPTOR_HEAP_DESC heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
        check(device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&guest_root_heap)), "create guest-root target heap");
        const D3D12_CPU_DESCRIPTOR_HANDLE rtv = guest_root_heap->GetCPUDescriptorHandleForHeapStart();
        guest->CreateRenderTargetView(guest_root_target.Get(), nullptr, rtv);
        using Targets = void (WINAPI*)(IUnknown*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL, const D3D12_CPU_DESCRIPTOR_HANDLE*);
        slot<Targets>(list.Get(), 50)(list.Get(), 1, &rtv, FALSE, nullptr);
        const D3D12_VIEWPORT viewport{0, 0, static_cast<float>(width), static_cast<float>(height), 0, 1};
        const D3D12_RECT scissor{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
        using Viewport = void (WINAPI*)(IUnknown*, UINT, const D3D12_VIEWPORT*);
        using Scissor = void (WINAPI*)(IUnknown*, UINT, const D3D12_RECT*);
        slot<Viewport>(list.Get(), 21)(list.Get(), 1, &viewport);
        slot<Scissor>(list.Get(), 22)(list.Get(), 1, &scissor);
    }
    using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);
    slot<Execute>(list.Get(), 61)(list.Get(), signature.Get(), 1, nullptr, 0, nullptr, 0);

    const char* expect = nullptr;
    const char* absent = nullptr;
    const bool other_target = control && (no_translation || draw_off || guest_root || pipeline_kind);
    if (!control) {
        if (no_translation) expect = "graphics/no_translation";
        else if (mesh_profile) expect = "graphics/mesh_profile_missing";
        else if (draw_off) expect = "graphics/translated_indirect_draw_off";
        else if (guest_root) expect = "graphics/guest_root_mismatch";
        else if (non_direct) expect = "graphics/non_direct_list";
        else if (pipeline_kind) expect = "graphics/pipeline_kind_mismatch";
        else if (placeholder) expect = "placeholder/placeholder_signature";
        else expect = "compute/no_compute_pipeline";
    } else if (mesh_stream) {
        expect = "graphics/no_translation";
        absent = "graphics/mesh_profile_missing";
    } else if (other_target) {
        absent = no_translation ? "graphics/no_translation"
               : draw_off ? "graphics/translated_indirect_draw_off"
               : guest_root ? "graphics/guest_root_mismatch"
                            : "graphics/pipeline_kind_mismatch";
    } else {
        // No pipeline was bound, so the matching refusal is named instead of ranked as key 0.
        expect = "graphics/no_pipeline_key";
        absent = mesh_profile ? "graphics/mesh_profile_missing"
               : non_direct ? "graphics/non_direct_list"
               : placeholder ? "placeholder/placeholder_signature"
                             : "compute/no_compute_pipeline";
    }

    const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
    std::string report(needed + 1, '\0');
    x2w_d3d12_census_report(report.data(), report.size());
    report.resize(std::strlen(report.c_str()));
    const auto has = [&](const char* reason) {
        return reason && report.find(std::string("reason=") + reason + " ") != std::string::npos;
    };
    if (expect && !has(expect)) {
        std::fprintf(stderr, "bucket %s%s missing %s\n%s\n", name, control ? " control" : "", expect, report.c_str());
        return 1;
    }
    if (absent && has(absent)) {
        std::fprintf(stderr, "bucket %s control recorded %s\n%s\n", name, absent, report.c_str());
        return 1;
    }
    if (other_target && report.find("reason=no_render_target ") == std::string::npos) {
        std::fprintf(stderr, "bucket %s control did not reach the target refusal\n%s\n", name, report.c_str());
        return 1;
    }
    if (expect && !control && report.find("x2w-d3d12 indirect-pipeline refusals: total 1;") == std::string::npos) {
        std::fprintf(stderr, "bucket %s census total was not 1\n%s\n", name, report.c_str());
        return 1;
    }
    if (expect && !control && report.find("reason=no_render_target ") != std::string::npos) {
        std::fprintf(stderr, "bucket %s reached the target refusal\n%s\n", name, report.c_str());
        return 1;
    }
    if ((!control && (guest_root || mesh_profile || no_translation)) || (mesh_stream && control)) {
        const auto at = report.find(std::string("reason=") + expect + " ");
        const auto key_at = at == std::string::npos ? std::string::npos : report.rfind("key=", at);
        if (key_at == std::string::npos || report.compare(key_at, 20, "key=0000000000000000") == 0) {
            std::fprintf(stderr, "bucket %s recorded no pipeline key\n%s\n", name, report.c_str());
            return 1;
        }
    }
    if (expect && std::strcmp(expect, "graphics/no_pipeline_key") == 0) {
        if (report.find("x2w-d3d12 indirect-pipeline no-pipeline-key: calls 1") == std::string::npos ||
            report.find("key-total") != std::string::npos) {
            std::fprintf(stderr, "bucket %s control ranked a missing pipeline\n%s\n", name, report.c_str());
            return 1;
        }
    }
    if (expect) {
        const char* count_kind = "draw";
        if (placeholder && !control) count_kind = "other";
        else if (dispatch_sig) count_kind = "dispatch";
        else if (mesh_sig) count_kind = "dispatchmesh";
        char count_line[160];
        std::snprintf(count_line, sizeof(count_line), "x2w-d3d12 indirect-pipeline count %s %s 1", count_kind, expect);
        if (report.find(count_line) == std::string::npos) {
            std::fprintf(stderr, "bucket %s missing per-kind count %s\n%s\n", name, count_line, report.c_str());
            return 1;
        }
        if (mesh_profile && !control &&
            report.find("count draw graphics/mesh_profile_missing ") != std::string::npos) {
            std::fprintf(stderr, "bucket %s mixed a mesh refusal into draw\n%s\n", name, report.c_str());
            return 1;
        }
    }
    for (std::size_t at = report.find("x2w-d3d12 indirect-pipeline"); at != std::string::npos;
         at = report.find("x2w-d3d12 indirect-pipeline", at)) {
        const std::size_t end = report.find('\n', at);
        std::printf("%.*s\n", static_cast<int>(end == std::string::npos ? report.size() - at : end - at),
                    report.c_str() + at);
        at = end == std::string::npos ? report.size() : end + 1;
    }
    std::printf("bucket %s%s: %s\n", name, control ? " control" : "", expect ? expect : absent);
    return 0;
}

// Two extended slot 57 descriptors that differ only by the relocations
// normalize_mesh57_descriptor removes must share one refusal key. A byte that helper keeps
// must not.
int run_mesh57_stream_key(ID3D12Device* device, ID3D12Device* guest)
{
    if (!supports_mesh(device)) {
        std::puts("indirect mesh capability skip: mesh shaders unavailable");
        return 77;
    }
    const auto put = [](std::vector<unsigned char>& bytes, size_t offset, auto value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    };
    const auto build = [&](uint64_t section, uint64_t allocation) {
        std::vector<unsigned char> bytes(0x300);
        constexpr size_t offsets[]{
            0x38, 0x78, 0x120, 0x128, 0x168, 0x178, 0x198, 0x1d8,
            0x280, 0x288, 0x2c8, 0x2d8, 0x2f8
        };
        for (size_t i = 0; i < std::size(offsets); ++i)
            put(bytes, offsets[i], section + i * 16);
        put(bytes, 0x78, section - 16);
        put(bytes, 0x110, static_cast<uint32_t>(section + 8 * 16));
        put(bytes, 0x270, static_cast<uint32_t>(section + 16));
        put(bytes, 0x30, uint64_t{512});
        put(bytes, 0x70, uint64_t{1024});
        put(bytes, 0x11c, uint32_t{0x04010000});
        put(bytes, 0x27c, uint32_t{0x04010000});
        put(bytes, 0x160, allocation);
        put(bytes, 0x2c0, allocation);
        return bytes;
    };
    const D3D12_ROOT_SIGNATURE_DESC root_desc{0, nullptr, 0, nullptr,
                                              D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    const auto root = create_root(guest, root_desc);
    const auto stamp_root = [&](std::vector<unsigned char>& bytes) {
        put(bytes, 0, reinterpret_cast<uint64_t>(root.Get()));
    };
    constexpr uint64_t section = 0x10020000;
    constexpr uint64_t allocation = 0x30030000;
    constexpr uint64_t shift = 0x3FE3000;
    auto first = build(section, allocation);
    auto relocated = build(section + shift, allocation + shift);
    auto changed = first;
    changed[0x207] = 1;
    stamp_root(first);
    stamp_root(relocated);
    stamp_root(changed);

    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
    const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &argument, 0};
    ComPtr<ID3D12CommandSignature> signature;
    const HRESULT created = guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature));
    if (FAILED(created)) {
        std::puts("indirect mesh capability skip: dispatch-mesh signature unavailable");
        return 77;
    }
    ComPtr<ID3D12CommandAllocator> allocator;
    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
          "create stream-key allocator");
    const auto list = begin_guest_list(guest, allocator.Get());
    using Create = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
    using Bind = void (WINAPI*)(IUnknown*, IUnknown*);
    using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);
    const auto refuse_one = [&](std::vector<unsigned char>& desc) {
        ComPtr<IUnknown> pipeline;
        check(slot<Create>(guest, 57)(guest, desc.data(), __uuidof(ID3D12PipelineState),
                                       reinterpret_cast<void**>(pipeline.GetAddressOf())),
              "create slot 57 stream-key pipeline");
        slot<Bind>(list.Get(), 25)(list.Get(), pipeline.Get());
        slot<Execute>(list.Get(), 61)(list.Get(), signature.Get(), 1, nullptr, 0, nullptr, 0);
        return pipeline;
    };
    const auto kept_first = refuse_one(first);
    const auto kept_relocated = refuse_one(relocated);
    const auto kept_changed = refuse_one(changed);
    (void)kept_first;
    (void)kept_relocated;
    (void)kept_changed;

    const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
    std::string report(needed + 1, '\0');
    x2w_d3d12_census_report(report.data(), report.size());
    report.resize(std::strlen(report.c_str()));
    const std::string tag = "reason=graphics/mesh_profile_missing calls=";
    struct Row { std::string key; unsigned long long calls; };
    std::vector<Row> rows;
    for (std::size_t at = 0; (at = report.find(tag, at)) != std::string::npos; at += tag.size()) {
        const auto key_at = report.rfind("key=", at);
        if (key_at == std::string::npos || at - key_at < 4 + 16) {
            std::fprintf(stderr, "mesh57 stream key line has no key\n%s\n", report.c_str());
            return 1;
        }
        unsigned long long calls = 0;
        if (std::sscanf(report.c_str() + at + tag.size(), "%llu", &calls) != 1) {
            std::fprintf(stderr, "mesh57 stream key line has no count\n%s\n", report.c_str());
            return 1;
        }
        rows.push_back(Row{report.substr(key_at + 4, 16), calls});
    }
    const auto shared = std::find_if(rows.begin(), rows.end(), [](const Row& row) { return row.calls == 2; });
    const auto other = std::find_if(rows.begin(), rows.end(), [](const Row& row) { return row.calls == 1; });
    if (rows.size() != 2 || shared == rows.end() || other == rows.end() || shared->key == other->key ||
        shared->key == "0000000000000000" || other->key == "0000000000000000") {
        std::fprintf(stderr, "mesh57 stream key did not collapse relocations\n%s\n", report.c_str());
        return 1;
    }
    std::printf("mesh57 stream key: shared %s, content %s\n", shared->key.c_str(), other->key.c_str());
    return 0;
}

bool mesh57_descriptor_relocations()
{
    using Bytes = std::vector<unsigned char>;
    const auto put = [](Bytes& bytes, size_t offset, auto value) {
        std::memcpy(bytes.data() + offset, &value, sizeof(value));
    };
    const auto build = [&](uint64_t section, uint64_t allocation) {
        Bytes bytes(0x300);
        constexpr size_t offsets[]{
            0x38, 0x78, 0x120, 0x128, 0x168, 0x178, 0x198, 0x1d8,
            0x280, 0x288, 0x2c8, 0x2d8, 0x2f8
        };
        for (size_t i = 0; i < std::size(offsets); ++i)
            put(bytes, offsets[i], section + i * 16);
        put(bytes, 0x78, section - 16);
        put(bytes, 0x110, static_cast<uint32_t>(section + 8 * 16));
        put(bytes, 0x270, static_cast<uint32_t>(section + 16));
        put(bytes, 0x30, uint64_t{512});
        put(bytes, 0x70, uint64_t{1024});
        put(bytes, 0x11c, uint32_t{0x04010000});
        put(bytes, 0x27c, uint32_t{0x04010000});
        put(bytes, 0x160, allocation);
        put(bytes, 0x2c0, allocation);
        return bytes;
    };
    constexpr uint64_t first_section = 0x10020000;
    const auto original = build(first_section, 0x30030000);
    const auto relocated = build(0x140050000, 0x260070000);
    const auto normalized = x2w_startup::normalize_mesh57_descriptor(original);
    if (normalized == original || normalized != x2w_startup::normalize_mesh57_descriptor(relocated) ||
        normalized != x2w_startup::normalize_mesh57_descriptor(normalized))
        return false;

    auto different_metadata = original;
    different_metadata[0x207] = 1;
    auto different_offset = original;
    put(different_offset, 0x1d8, first_section + 0x400);
    auto unknown_layout = original;
    put(unknown_layout, 0x11c, uint32_t{0x04020000});
    if (normalized == x2w_startup::normalize_mesh57_descriptor(different_metadata) ||
        normalized == x2w_startup::normalize_mesh57_descriptor(different_offset) ||
        unknown_layout != x2w_startup::normalize_mesh57_descriptor(unknown_layout))
        return false;

    // Captured records: the two allocation addresses need not be equal, and the +0x110 / +0x288 and
    // +0x270 / +0x120 placements are not tied to each other. Both still normalize like their relocation.
    const auto placed = [&](uint64_t section, uint64_t allocation, uint64_t second_allocation) {
        auto bytes = build(section, allocation);
        put(bytes, 0x2c0, second_allocation);
        put(bytes, 0x110, static_cast<uint32_t>(section + 0x1f00));
        put(bytes, 0x270, static_cast<uint32_t>(section + 0x2a40));
        return bytes;
    };
    const auto split = x2w_startup::normalize_mesh57_descriptor(placed(first_section, 0x30030000, 0x50070000));
    if (split == placed(first_section, 0x30030000, 0x50070000) ||
        split != x2w_startup::normalize_mesh57_descriptor(placed(0x140050000, 0x260070000, 0x1f0010000)))
        return false;

    // The 32-bit values before the record pointers share a second base: only their spacing is kept.
    const auto with_second_base = [&](uint64_t section, uint32_t base, uint32_t spacing) {
        auto bytes = build(section, 0x30030000);
        put(bytes, 0x188, uint64_t{base});
        put(bytes, 0x1c8, uint64_t{base + 0x700});
        put(bytes, 0x2e8, uint64_t{base + spacing});
        return bytes;
    };
    const auto based = x2w_startup::normalize_mesh57_descriptor(with_second_base(first_section, 0x86abaf00, 0x2f100));
    if (based != x2w_startup::normalize_mesh57_descriptor(with_second_base(0x140050000, 0x1a0baf00, 0x2f100)) ||
        based == x2w_startup::normalize_mesh57_descriptor(with_second_base(first_section, 0x86abaf00, 0x2f200)) ||
        based != x2w_startup::normalize_mesh57_descriptor(based))
        return false;

    // A small value in a second-base slot is metadata, not an address: it survives as it is.
    auto metadata_value = original;
    put(metadata_value, 0x188, uint64_t{0x40});
    auto other_metadata_value = original;
    put(other_metadata_value, 0x188, uint64_t{0x80});
    const auto metadata_normalized = x2w_startup::normalize_mesh57_descriptor(metadata_value);
    std::uint64_t kept = 0;
    std::memcpy(&kept, metadata_normalized.data() + 0x188, sizeof(kept));
    if (kept != 0x40 || metadata_normalized == x2w_startup::normalize_mesh57_descriptor(other_metadata_value))
        return false;
    // An optional pointer equal to the section base relocates to zero, the value of an absent one, and the
    // first second-base value relocates to zero wherever it sits: presence must still tell each pair apart.
    auto at_base = original;
    put(at_base, 0x198, first_section);
    auto absent = original;
    put(absent, 0x198, uint64_t{0});
    auto first_slot = original;
    put(first_slot, 0x188, uint64_t{0x86abaf00});
    auto second_slot = original;
    put(second_slot, 0x1a8, uint64_t{0x86abaf00});
    for (const auto& pair : {std::array{&at_base, &absent}, std::array{&first_slot, &second_slot}}) {
        const auto a = x2w_startup::normalize_mesh57_descriptor(*pair[0]);
        const auto b = x2w_startup::normalize_mesh57_descriptor(*pair[1]);
        if (a == b || a != x2w_startup::normalize_mesh57_descriptor(a) || b != x2w_startup::normalize_mesh57_descriptor(b))
            return false;
    }

    // Without a pixel stage, +0x30 and +0x38 are zero and the records keep their distances from +0x78
    // (layout 3). +0x110/+0x270 keep a constant high word. The distances exceed 0x10000, so a normalized
    // record whose offsets read as pointers must still be left as it is.
    const auto mesh_only = [&](uint64_t base, uint64_t allocation, uint32_t second) {
        Bytes bytes(0x300);
        constexpr size_t offsets[]{0x78, 0x120, 0x128, 0x168, 0x178, 0x1d8, 0x280, 0x288, 0x2c8, 0x2d8};
        for (size_t i = 0; i < std::size(offsets); ++i)
            put(bytes, offsets[i], base + i * 0x40000);
        put(bytes, 0x168, base - 0x21d60);
        put(bytes, 0x110, uint64_t{0x150} << 32 | static_cast<uint32_t>(base + 0x1c00000));
        put(bytes, 0x270, uint64_t{0x150} << 32 | static_cast<uint32_t>(base + 0x1c00160));
        put(bytes, 0x1c8, uint64_t{second});
        put(bytes, 0x70, uint64_t{1024});
        put(bytes, 0x11c, uint32_t{0x04010000});
        put(bytes, 0x27c, uint32_t{0x04010000});
        put(bytes, 0x160, allocation);
        put(bytes, 0x2c0, allocation + 0x1000);
        return bytes;
    };
    constexpr uint64_t mesh_base = 0x1f142476180;
    const auto mesh_raw = mesh_only(mesh_base, 0x1f13e31c000, 0x86da5700);
    const auto mesh_normalized = x2w_startup::normalize_mesh57_descriptor(mesh_raw);
    std::uint64_t mesh_presence = 0;
    std::memcpy(&mesh_presence, mesh_normalized.data() + 0x160, sizeof(mesh_presence));
    if (mesh_normalized == mesh_raw ||
        mesh_presence != (x2w_startup::mesh57_extended_mesh_only_normalization | 0x44) ||
        mesh_normalized != x2w_startup::normalize_mesh57_descriptor(mesh_only(0x2a1500a0040, 0x2a0f0010000, 0x1a0baf00)) ||
        mesh_normalized != x2w_startup::normalize_mesh57_descriptor(mesh_normalized))
        return false;
    // A changed distance changes the result. A zero +0x38 with a pixel stage, or a nonzero +0x38 without
    // one, is not a recognized layout and stays raw.
    auto mesh_moved = mesh_raw;
    put(mesh_moved, 0x1d8, mesh_base + 0x400);
    auto zero_section_pixel = mesh_raw;
    put(zero_section_pixel, 0x30, uint64_t{512});
    auto section_without_pixel = mesh_raw;
    put(section_without_pixel, 0x38, mesh_base - 0x100000);
    if (mesh_normalized == x2w_startup::normalize_mesh57_descriptor(mesh_moved) ||
        zero_section_pixel != x2w_startup::normalize_mesh57_descriptor(zero_section_pixel) ||
        section_without_pixel != x2w_startup::normalize_mesh57_descriptor(section_without_pixel))
        return false;
    // With a pixel stage and the section 0x100000 below +0x78, a layout 2 result holds offsets that read as
    // pointers from +0x78 on: it must not be normalized again as layout 3.
    auto far_section = section_without_pixel;
    put(far_section, 0x30, uint64_t{512});
    const auto far_normalized = x2w_startup::normalize_mesh57_descriptor(far_section);
    std::uint64_t far_presence = 0;
    std::memcpy(&far_presence, far_normalized.data() + 0x160, sizeof(far_presence));
    if (far_presence >> 32 != 2 || far_normalized != x2w_startup::normalize_mesh57_descriptor(far_normalized))
        return false;
    std::puts("extended Mesh57 layout normalizes relocations and preserves metadata, presence and relative offsets");
    return true;
}

bool fixed_mesh_create_contract(ID3D12Device* guest)
{
    if (!mesh57_descriptor_relocations()) return false;
    const D3D12_ROOT_SIGNATURE_DESC root_desc{};
    const auto root = create_root(guest, root_desc);
    const std::array<UINT, 7> ms{0xbfa00003, 0xbf900009, 0xf80008cf, 0x03020100, 0xf8000941, 0, 0xbf810000};
    const std::array<UINT, 4> ps{0xbfa00003, 0xf800080f, 0x03020100, 0xbf810000};
    using Fields = std::array<UINT64, 0x300 / sizeof(UINT64)>;
    Fields pair{};
    pair[0] = reinterpret_cast<UINT64>(root.Get());
    pair[5] = reinterpret_cast<UINT64>(ps.data());
    pair[6] = sizeof(ps);
    pair[13] = reinterpret_cast<UINT64>(ms.data());
    pair[14] = sizeof(ms);
    Fields mesh_only = pair;
    mesh_only[5] = mesh_only[6] = 0;
    Fields legacy = pair;
    legacy[9] = reinterpret_cast<UINT64>(ps.data());
    legacy[10] = sizeof(ps);
    legacy[13] = legacy[14] = 0;
    const auto pipeline_iid = __uuidof(ID3D12PipelineState);
    const auto wrong_iid = __uuidof(ID3D12Resource);
    using Create = HRESULT (WINAPI*)(IUnknown*, const void*, const GUID*, void**);
    const auto create = slot<Create>(guest, 57);
    const auto expect = [&](const char* label, const void* desc, const GUID& iid, HRESULT expected) {
        void* result = guest;
        const HRESULT hr = create(guest, desc, &iid, &result);
        const bool output_ok = expected == S_OK ? result && result != guest : !result;
        if (result && result != guest) static_cast<IUnknown*>(result)->Release();
        if (hr == expected && output_ok) return true;
        std::fprintf(stderr, "%s: got HRESULT 0x%08lx with %s output, expected 0x%08lx\n",
            label, static_cast<unsigned long>(hr), output_ok ? "expected" : "unexpected",
            static_cast<unsigned long>(expected));
        return false;
    };
    check(SetEnvironmentVariableA("X2W_REFUSE_FIXED_MESH", nullptr) ? S_OK : E_FAIL, "clear fixed mesh switch");
    if (!expect("default MS+PS", pair.data(), pipeline_iid, S_OK) ||
        !expect("default MS-only", mesh_only.data(), pipeline_iid, S_OK) ||
        !expect("default wrong IID", pair.data(), wrong_iid, E_NOINTERFACE)) return false;
    check(SetEnvironmentVariableA("X2W_REFUSE_FIXED_MESH", "1") ? S_OK : E_FAIL, "enable fixed mesh switch");
    if (!expect("opt-in MS+PS", pair.data(), pipeline_iid, E_NOTIMPL) ||
        !expect("opt-in MS-only", mesh_only.data(), pipeline_iid, E_NOTIMPL) ||
        !expect("opt-in wrong IID takes precedence", pair.data(), wrong_iid, E_NOINTERFACE) ||
        !expect("ordinary VS+PS", legacy.data(), pipeline_iid, S_OK) ||
        !expect("null description keeps legacy result", nullptr, pipeline_iid, S_OK) ||
        !expect("unreadable description keeps legacy result", reinterpret_cast<const void*>(1), pipeline_iid, S_OK))
        return false;
    const auto field = [&](const char* label, std::size_t index, UINT64 value) {
        auto invalid = pair;
        invalid[index] = value;
        return expect(label, invalid.data(), pipeline_iid, S_OK);
    };
    auto wrong_root = pair;
    wrong_root[0] = reinterpret_cast<UINT64>(guest);
    if (!expect("registered object with the wrong root kind", wrong_root.data(), pipeline_iid, S_OK) ||
        !field("missing root", 0, 0) ||
        !field("populated VS pointer", 9, pair[13]) ||
        !field("populated VS length", 10, sizeof(ms)) ||
        !field("missing MS pointer", 13, 0) ||
        !field("unreadable MS span", 13, 1) ||
        !field("oversized MS span", 14, 0x10001) ||
        !field("truncated MS span", 14, 15) ||
        !field("missing PS pointer", 5, 0) ||
        !field("missing PS length", 6, 0) ||
        !field("unreadable PS span", 5, 1) ||
        create(guest, pair.data(), &pipeline_iid, nullptr) != E_POINTER) return false;
    std::puts("slot 57 creation result and output matched all controls");
    return true;
}
#include "startup_indirect_mesh_lease.inl"
#include "startup_mesh57_runtime.inl"
}  // namespace

static int native_fixed_mesh_fixture(ID3D12Device* device, ID3D12Device* guest, ID3D12RootSignature* writer,
                                     const std::wstring& log_path, bool warp)
{
    const bool outcomes = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_OUTCOMES", nullptr, 0) != 0;
    const bool depth_only = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_DEPTH_ONLY", nullptr, 0) != 0;
    const bool mrt = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_MRT", nullptr, 0) != 0;
    char allocation_mode[16]{};
    const bool guarded_allocation = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_GUARDED_ALLOC",
                                                            allocation_mode, sizeof(allocation_mode)) != 0;
    const bool empty_allocation = std::strcmp(allocation_mode, "empty") == 0;
    const bool missing_position = std::strcmp(allocation_mode, "missing-pos") == 0;
    const bool waterfall=GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_WATERFALL",nullptr,0)!=0;
    const bool pixel_heap=waterfall || GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_PIXEL_HEAP",nullptr,0)!=0;
    const bool heap = pixel_heap || GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_UINT_HEAP",nullptr,0) != 0;
    // The CBV variants keep the buffers shape: the same MS reads the same dword through a table slot
    // that the root signature declares as a constant buffer (positive) or a UAV (negative control).
    const bool cbv_slot = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_CBV", nullptr, 0) != 0;
    const bool cbv_uav = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_CBV_UAV", nullptr, 0) != 0;
    const bool input_cases = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_INPUTS", nullptr, 0) != 0;
    const bool buffers = heap || cbv_slot || cbv_uav || input_cases || GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_BUFFERS", nullptr, 0) != 0;
    const bool constants = buffers || GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_CONSTANT", nullptr, 0) != 0;
    const bool compare_vcc = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_COMPARE_VCC", nullptr, 0) != 0;
    const bool varying = compare_vcc || constants || GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_VARYING", nullptr, 0) != 0;
    // Windows recycles process IDs. Retain failed runs for inspection without reading an old archive.
    const auto prefix = "mesh57-native-" + std::to_string(GetCurrentProcessId()) + "-";
    std::filesystem::path cache;
    for (unsigned attempt = 0; ; ++attempt) {
        cache = std::filesystem::current_path() / (prefix + std::to_string(attempt));
        if (std::filesystem::create_directory(cache)) break;
    }
    check(SetEnvironmentVariableW(L"X2W_SHADER_CACHE", cache.c_str()) ? S_OK : E_FAIL, "native mesh cache");
    DeleteFileW(log_path.c_str());
    check(SetEnvironmentVariableW(L"X2W_TRAP_LOG", log_path.c_str()) ? S_OK : E_FAIL, "native mesh log");
    // 2000 other cache files: the profile lookups below must not open a name the cache does not hold.
    for (UINT64 i = 0; i < 2000; ++i) {
        static const char* const others[]{"req_%016llx.c67", "%016llx.txt", "%016llx.cs.cso", "req_%016llx.ia"};
        char other[64];
        std::snprintf(other, sizeof(other), others[i % 4], (i + 1) * 0x9e3779b97f4a7c15ull);
        std::ofstream(cache / other, std::ios::binary) << "x";
    }
    ComPtr<ID3DBlob> blob;
    D3D12_ROOT_SIGNATURE_DESC empty{};
    D3D12_ROOT_PARAMETER params[5]{};
    D3D12_DESCRIPTOR_RANGE ranges[2]{};
    if (constants) {
        for (UINT i = 0; i < 5; ++i) {
            params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            params[i].Constants = {i + 1, 2, 1};
        }
        if (buffers) {
            for (UINT i = 0; i < 2; ++i) {
                ranges[i] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 128, 0, i, 0};
                params[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                params[i].DescriptorTable = {1, &ranges[i]};
            }
            // Slot 3 of table 1 holds the dword the MS reads at +4. A CBV range is read as its
            // memory; a UAV range stays refused.
            if (cbv_slot || cbv_uav)
                ranges[1] = {cbv_uav ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 4, 0, 1, 0};
            params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            params[3].Descriptor = {0, 3};
        }
        if (pixel_heap) params[2].ShaderVisibility=D3D12_SHADER_VISIBILITY_VERTEX;
        empty.NumParameters = 5;
        empty.pParameters = params;
        empty.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    }
    const auto root = create_root(guest, empty, &blob);
    // Guest ALU derives positions (0,0), (1,0), (0,1) from lane indices and exports triangle 0,1,2.
    std::vector<UINT> ms{0xbefc03ff, 0x1003,     0xbf900009, 0xd7650000, 0x100c1,    0x36020081,
                    0x2c040081, 0x7e020d01, 0x7e040d02, 0x7e0602f0, 0x7e0802f2, 0xf80008cf,
                    0x04030201, 0x7e0a02ff, 0x200400,   0xf8000941, 0x80808005, 0xbf810000};
    if (guarded_allocation) {
        const UINT counts[]{
            0x9396ff03, 0x40018, 0xd7650000, 0x100c1, 0xd7660000, 0x200c1,
            0xd7460000, 22 | (134 << 9) | (256 << 18), // flat thread index
            0xbe860383, 0xbe870381, 0xbe8c047e,
            empty_allocation ? 0xbf068016u : 0xbf068116u, 0x858e807e, // fallback from a wave comparison
            0xd5010018, 6 | (129 << 9) | (14 << 18), 0xd5010019, 7 | (129 << 9) | (14 << 18),
            0x7e0c0518, 0x7e0e0519, // both counts become one on the discarded path
            0x7da40080, 0xbf88000d, 0x8f078c07, 0x8aea0e7e, 0x88060607, 0xbefc0306,
            0xbf900009, 0xbf8c0000, 0xbf870006, 0xbf8a0000,
            0x7e147081, 0xf80008c0, 0, 0xf8000941, 10, // null position and culled primitive
            0xbf8cff0f, 0xbefe040c, 0xbf8a0000,
        };
        ms.erase(ms.begin(), ms.begin() + 5);
        const UINT output_range[]{
            missing_position ? 0xb0140002u : 0xb0140003u,
            0x7d880014, 0xbe8e246a, // flat thread < s20
            0xbf880000u | static_cast<UINT>(ms.size() - 1), // skip to ENDPGM
        };
        ms.insert(ms.begin(), std::begin(output_range), std::end(output_range));
        ms.insert(ms.begin(), std::begin(counts), std::end(counts));
    }
    std::vector<UINT> ps{0x7e0002f2, 0xf800180f, 0, 0xbf810000};
    if (varying) {
        // Export PARAM12.xy = (1,0). The PS reads p0.x and p0.y back as (x,y,x,x).
        ms.insert(ms.end()-1, {constants ? 0x7e0c020cu : 0x7e0c0280u, 0xf80002c3, heap ? 0x0000060au : 0x00000604u});
        ps = {0xc8023002, 0xc8063102, 0xf800180f, 0x00000100, 0xbf810000};
    }
    if (compare_vcc) {
        // Whole-quad tail: a uniform true compare mask AND VCC from SV_Position.x > 0,
        // copied as a pair, then selected. The covered pixel is white with green left clear.
        ps = {0xbe94047e, 0xbefe0a7e, 0xd4040004, 0x000100f2, 0x7e020280, 0x7e0402f2, 0x7e0602f2,
              0xbefe0414, 0xd404006a, 0x00010100, 0x87866a04, 0xbe880406, 0xd5010000, 0x0021e480,
              0xf800180f, 0x03020100, 0xbf810000};
    }
    if (buffers) {
        // s_load_dwordx4 table0+2848 and table1+32/+96; s_buffer_load_dword at +4 of each SRV.
        // Read root3+4 through its synthesized byte descriptor. Combine their disjoint bits with root4 in s12.
        ms.insert(ms.begin(), {0xbe910380, 0xbe930380, 0xf4080608, 0xfa000b20, 0xf4080709, 0xfa000060,
                               0xf420080c, 0xfa000004, 0xf420084e, 0xfa000004, 0xbe960390, 0xbe9703ff, 0x31016fac, 0xf420088a, 0xfa000004,
                               0xf4080a09, 0xfa000020, 0xf42008d4, 0xfa000004,
                               0x880c200c, 0x880c210c, 0x880c220c, 0x880c230c});
    }
    if (heap) {
        // Guest slot = root4[0] & 1023. Read typed element 1 into v10.
        ms.insert(ms.begin(), {0xbe9e032f,0xbe9f0380,0x872dff0c,1023,0x8f2d852d,
                               0xf408080f,0x5a000000,0x7e020281,0xe0002000,0x80080a01});
    }
    if (pixel_heap) {
        // ((root4 & 4) << 5) + 1024 selects slot 32 or 36. Both views begin at mip 1.
        ps={0xbe8f0380,0x8712840d,0x8f128512,0xf40c0507,0x24000400,
            0xbe9c0380,0xbe9d03ff,0x00fff000,0xbe9e03ff,0x04000000,0xbe9f0380,
            0x7e0002f0,0x7e0202f0,0xf09c0f08,0x00e50000,0xf800180f,0x03020100,0xbf810000};
    }
    if (waterfall) {
        // slot = 32 | ((uint(SV_Position.x) & 1) << 2). Each iteration
        // samples exactly the lanes with the first active lane's slot.
        // Preserve the incoming float position before converting v0 to a slot
        // selector. A unit texcoord gradient on a 2x2 view selects mip 1;
        // constant coordinates select the blue mip 0 with the same sampler.
        const bool fine=GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_FINE_LOD",nullptr,0)!=0;
        ps={fine ? 0x7e0a02f0u : 0x7e0a0300u,0xbe8f0380,0x7e000f00,0x362e0081,0x342e2e82,0x382e2ea0,
            0x7e0c02f0,0xbe9c0380,0xbe9d03ff,0x00fff000,0xbe9e03ff,0x04000000,0xbe9f0380,
            0xbebc047e,0xbeb4047e,
            0x7e240517,0x7d242e12,0x8f128512,0xf40c0507,0x24000000,
            0xf0800f08,0x00e50005,0xbeb43a34,0xbf85fff7,0xbefe043c,
            0xf800180f,0x03020100,0xbf810000};
    }
    if (depth_only) ps.clear();
    const auto ms_size = ms.size()*sizeof(UINT), ps_size = ps.size()*sizeof(UINT);
    const std::array<UINT, 2> expected_a{0x12345678, 0x9abcdef0};
    const bool masked = GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_MASK", nullptr, 0) != 0;
    const std::array<UINT, 1> expected_b{masked ? 0x55aa5501u : 0x55aa55aau};
    auto state_a = expected_a;
    auto state_b = expected_b;
    UINT64 fields[0x300 / sizeof(UINT64)]{};
    fields[2] = sizeof(state_a);
    fields[4] = sizeof(state_b);
    fields[6] = ps_size;
    fields[14] = ms_size;
    const auto fold = [](UINT64 key, const void* data, size_t n) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < n; ++i)
            key = (key ^ p[i]) * 1099511628211ull;
        return key;
    };
    const char revision[] = "x2w-startup-mesh-57-5";
    auto key = fold(1469598103934665603ull, revision, sizeof(revision) - 1);
    const auto extend = [&](UINT64 base, const void* data, UINT64 n) { return fold(fold(base, &n, sizeof(n)), data, n); };
    const auto part = [&](const void* data, UINT64 n) { key = extend(key,data,n); };
    part(ms.data(), ms_size);
    part(ps.data(), ps_size);
    part(blob->GetBufferPointer(), blob->GetBufferSize());
    // A native-translatable profile with a published pair beside it must still translate
    // natively. The pair is deliberately unusable, so choosing it fails the pipeline create.
    if (GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57_PUBLISHED_PAIR", nullptr, 0)) {
        char pair[64];
        for (const char* extension : {".ms57.cso", ".ps57.cso", ".ms57.txt"}) {
            std::snprintf(pair, sizeof(pair), "%016llx%s", key, extension);
            std::ofstream file(cache / pair, std::ios::binary);
            const char* contents = std::strcmp(extension, ".ms57.txt") ? "not a shader" : "x2w-manifest 1\nstage ms\n";
            file.write(contents, static_cast<std::streamsize>(std::strlen(contents)));
            if (!file) return 1;
        }
    }
    char name[64];
    const auto variant_of = [&](const void* desc) {
        return extend(extend(extend(key,desc,sizeof(fields)),state_a.data(),sizeof(state_a)),state_b.data(),sizeof(state_b));
    };
    const auto variant = [&] { return variant_of(fields); };
    std::snprintf(name, sizeof(name), "%016llx.mesh57-state", variant());
    x2w_startup::Mesh57Profile profile{};
    std::memcpy(profile.magic, pixel_heap ? "X2WM576" : heap ? "X2WM575" : buffers ? "X2WM574" : constants ? "X2WM573" : varying ? "X2WM572" : "X2WM571", 8);
    profile.lengths[0] = sizeof(fields);
    profile.lengths[3] = static_cast<UINT>(blob->GetBufferSize());
    profile.lengths[1] = sizeof(state_a);
    profile.lengths[2] = sizeof(state_b);
    profile.lengths[4] = static_cast<UINT>(ms_size);
    profile.lengths[5] = static_cast<UINT>(ps_size);
    profile.threads = guarded_allocation ? 128 : 64;
    profile.vertices = 3;
    profile.primitives = 1;
    profile.topology = 2;
    profile.group_stride = profile.threads;
    profile.wave_size = 64;
    profile.targets.NumRenderTargets = 1;
    profile.targets.RTFormats[0] = format;
    profile.samples.Count = 1;
    profile.sample_mask = UINT_MAX;
    profile.rasterizer.FillMode = D3D12_FILL_MODE_SOLID;
    profile.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
    profile.rasterizer.DepthClipEnable = TRUE;
    auto& blend = profile.blend.RenderTarget[0];
    blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
    blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_ZERO;
    blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    blend.LogicOp = D3D12_LOGIC_OP_NOOP;
    blend.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    profile.depth.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    if (mrt) {
        const DXGI_FORMAT formats[]{DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, format, format, format, DXGI_FORMAT_R16G16_FLOAT, format};
        profile.targets.NumRenderTargets = static_cast<UINT>(std::size(formats));
        std::copy(std::begin(formats), std::end(formats), profile.targets.RTFormats);
        profile.blend.IndependentBlendEnable = TRUE;
        for (UINT i=1; i<profile.targets.NumRenderTargets; ++i) profile.blend.RenderTarget[i]=blend;
        profile.blend.RenderTarget[4].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN;
        if (masked) profile.blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED;
        profile.rasterizer.CullMode = D3D12_CULL_MODE_BACK;
        profile.rasterizer.FrontCounterClockwise = TRUE;
        profile.depth_format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
        profile.depth.DepthEnable = TRUE;
        profile.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        profile.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        profile.depth.StencilEnable = TRUE;
        profile.depth.StencilReadMask = profile.depth.StencilWriteMask = 0xff;
        profile.depth.FrontFace = profile.depth.BackFace = {
            D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS};
    }
    if (depth_only) {
        profile.targets = {};
        profile.depth = {};
        profile.depth.DepthEnable = TRUE;
        profile.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        profile.depth.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        profile.depth_format = DXGI_FORMAT_D32_FLOAT;
    }
    {
        std::ofstream out(cache / name, std::ios::binary);
        const auto put = [&](const void* data, size_t n) { out.write(static_cast<const char*>(data), n); };
        put(&profile, sizeof(profile));
        if (varying) {
            const UINT position_x = (compare_vcc || waterfall) ? 1u<<8 : 0;
            const x2w_startup::Mesh57PixelEntry entry{position_x,position_x,depth_only ? 0u : 64u};
            put(&entry,sizeof(entry));
            if (constants) {
                const x2w_startup::Mesh57ConstantEntry mapping{12,4,1};
                put(&mapping,sizeof(mapping));
                if (buffers) {
                    const UINT count = 3;
                    const x2w_startup::Mesh57ViewEntry inputs[]{{16,0,0},{18,1,0},{20,3,1}};
                    put(&count,sizeof(count));
                    put(inputs,sizeof(inputs));
                    if (heap) { const UINT sgpr = 47; put(&sgpr,sizeof(sgpr)); }
                }
            }
        }
        put(fields, sizeof(fields));
        put(state_a.data(), sizeof(state_a));
        put(state_b.data(), sizeof(state_b));
        put(blob->GetBufferPointer(), blob->GetBufferSize());
        put(ms.data(), ms_size);
        if (ps_size) put(ps.data(), ps_size);
        if (!out)
            return 1;
    }
    fields[15]=1;
    char other_name[64];
    std::snprintf(other_name,sizeof(other_name),"%016llx.mesh57-state",variant());
    std::filesystem::copy_file(cache/name,cache/other_name,std::filesystem::copy_options::overwrite_existing);
    fields[15]=0;
    // Two extended-layout records with a second base that differ in one metadata byte. The first has only a
    // profile from the earlier normalization, which kept the second-base values raw and left +0x160 zero: its
    // name is not looked up. The second has a profile from the current normalization and loads.
    const auto extend_layout = [](UINT64* record, unsigned char metadata) {
        auto* bytes = reinterpret_cast<unsigned char*>(record);
        const auto put = [&](size_t offset, auto value) { std::memcpy(bytes + offset, &value, sizeof(value)); };
        constexpr UINT64 section = 0x10020000;
        constexpr size_t pointers[]{0x38, 0x78, 0x120, 0x128, 0x168, 0x178, 0x198, 0x1d8, 0x280, 0x288, 0x2c8, 0x2d8, 0x2f8};
        for (size_t i = 0; i < std::size(pointers); ++i) put(pointers[i], section + i * 16);
        put(0x78, section - 16);
        put(0x110, static_cast<UINT>(section + 8 * 16));
        put(0x270, static_cast<UINT>(section + 16));
        put(0x11c, UINT{0x04010000});
        put(0x27c, UINT{0x04010000});
        put(0x160, UINT64{0x30030000});
        put(0x2c0, UINT64{0x30030000});
        put(0x188, UINT64{0x86abaf00});
        put(0x1c8, UINT64{0x86abaf00 + 0x700});
        put(0x2e8, UINT64{0x86abaf00 + 0x2f100});
        bytes[0x207] = metadata;
    };
    if (outcomes && !depth_only) {
        std::vector<char> base(std::filesystem::file_size(cache / name));
        if (!std::ifstream(cache / name, std::ios::binary).read(base.data(), base.size()))
            return 1;
        const size_t desc_at = base.size() - (sizeof(fields) + sizeof(state_a) + sizeof(state_b) +
                                              blob->GetBufferSize() + ms_size + ps_size);
        for (const unsigned char metadata : {0, 1}) {
            UINT64 record[std::size(fields)];
            std::memcpy(record, fields, sizeof(record));
            extend_layout(record, metadata);
            const auto* first = reinterpret_cast<const unsigned char*>(record);
            auto desc = x2w_startup::normalize_mesh57_descriptor({first, first + sizeof(record)});
            UINT64 presence = 0;
            std::memcpy(&presence, desc.data() + 0x160, sizeof(presence));
            if (presence != (x2w_startup::mesh57_extended_normalization | 0xdd))
                return 1;
            // Without a +0x1b8 pointer the earlier normalization differs only in the second base and +0x160.
            if (!metadata) {
                std::memset(desc.data() + 0x160, 0, sizeof(presence));
                for (const size_t offset : {0x188, 0x1c8, 0x2e8})
                    std::memcpy(desc.data() + offset, first + offset, sizeof(UINT64));
            }
            std::memcpy(base.data() + desc_at, desc.data(), desc.size());
            char named[64];
            std::snprintf(named, sizeof(named), "%016llx.mesh57-state", variant_of(desc.data()));
            std::ofstream out(cache / named, std::ios::binary);
            out.write(base.data(), static_cast<std::streamsize>(base.size()));
            if (!out)
                return 1;
        }
    }
    fields[0] = reinterpret_cast<UINT64>(root.Get());
    fields[1] = reinterpret_cast<UINT64>(state_a.data());
    fields[3] = reinterpret_cast<UINT64>(state_b.data());
    fields[5] = ps_size ? reinterpret_cast<UINT64>(ps.data()) : 0;
    fields[13] = reinterpret_cast<UINT64>(ms.data());
    const auto create = [&] {
        ComPtr<IUnknown> pso;
        using Create = HRESULT(WINAPI*)(IUnknown*, const void*, REFIID, void**);
        check(slot<Create>(guest, 57)(guest, fields, __uuidof(ID3D12PipelineState),
                                      reinterpret_cast<void**>(pso.GetAddressOf())),
              "create native fixed mesh");
        return pso;
    };
    if (outcomes) {
        // The mesh-only creation reaches the profile lookup with an empty PS span.
        fields[5] = fields[6] = 0;
        create();
        fields[5] = reinterpret_cast<UINT64>(ps.data());
        fields[6] = ps_size;
    }
    const auto log_file = std::filesystem::path(log_path);
    const auto has_native_pso = [&](IUnknown* candidate) {
        return bool(native_object<ID3D12PipelineState>(device, guest, candidate, true));
    };
    const auto logged_refusal = [&](std::uintmax_t offset, const char* reason) {
        char expected[180];
        std::snprintf(expected, sizeof(expected), "x2w-render native slot57 mesh %016llx refused: %s", key, reason);
        std::ifstream log(log_file, std::ios::binary);
        log.seekg(static_cast<std::streamoff>(offset));
        std::string line;
        while (std::getline(log, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == expected) return true;
        }
        std::fprintf(stderr, "fixed mesh profile: missing appended log line '%s'\n", expected);
        return false;
    };
    const auto pso = create();
    const auto expect_log_line = [&](const char* text) {
        std::ifstream log{std::filesystem::path(log_path)};
        std::string line;
        while (std::getline(log, line) && line != text) {}
        if (!log) std::fprintf(stderr, "missing log line '%s'\n", text);
        return static_cast<bool>(log);
    };
    if (guarded_allocation) {
        char expected[128];
        std::snprintf(expected, sizeof(expected), "x2w-render native slot57 mesh %016llx ready", key);
        if (!expect_log_line(expected)) return 1;
    }
    if (cbv_slot || cbv_uav) {
        char expected[192];
        std::snprintf(expected, sizeof(expected),
                      cbv_slot ? "x2w-render native slot57 mesh %016llx ready"
                               : "x2w-render native slot57 mesh %016llx refused: MS buffer slot outside a verified SRV range",
                      key);
        if (!expect_log_line(expected)) return 1;
        if (cbv_uav) {
            // A slot inside a declared UAV range is not a buffer window; the creation must refuse it
            // before the draw path, unlike the CBV slot above that resolves to the same memory.
            std::printf("native fixed mesh CBV control: UAV table slot refused as a buffer window\n");
            DeleteFileW(log_path.c_str());
            std::filesystem::remove_all(cache);
            return 0;
        }
        std::printf("native fixed mesh CBV table slot: PSO created and read as a byte window\n");
    }
    if (compare_vcc)
        std::printf("native fixed mesh compare mask: reviewed stage pair linked and created a color PSO\n");
    fields[15] = 1; // Same stages and root, unreviewed fixed pipeline state.
    const auto mismatched = create();
    if (!logged_refusal(0, "profile input bytes differ: normalized descriptor content")) return 1;
    // Additional fixed states have no profile. Only the two profiles above may be opened.
    const UINT extra_limit = depth_only ? 3 : 66;
    const auto absent_profile_offset = std::filesystem::file_size(log_file);
    for (UINT64 extra = 2; extra < extra_limit; ++extra) {
        fields[15] = extra;
        const auto missing = create();
        if (depth_only && (has_native_pso(missing.Get()) || !logged_refusal(absent_profile_offset, "depth-only profile absent")))
            return 1;
    }
    // The two extended-layout records: the earlier-normalization profile is not looked up, the current one loads.
    const bool extended_records = outcomes && !depth_only;
    if (extended_records) {
        UINT64 saved[std::size(fields)];
        std::memcpy(saved, fields, sizeof(saved));
        for (const unsigned char metadata : {0, 1}) {
            extend_layout(fields, metadata);
            create();
            std::memcpy(fields, saved, sizeof(fields));
        }
    }
    if (outcomes || depth_only) {
        const auto expect_outcomes = [&](const char* label, int unsupported_count, int ps_uncaptured = 0) {
            const char* prefix = "x2w-render native slot57 preparation:";
            const auto line = render_totals_line(guest, log_path, prefix);
            const auto expected = std::string(prefix) +
                " disabled 0 ps_uncaptured " + std::to_string(ps_uncaptured) +
                " unsupported_stage_or_descriptor " + std::to_string(unsupported_count) +
                " missing_creation_root_or_state 0 profile_absent " + (depth_only ? "1" : extended_records ? "66" : "65") +
                " profile_open_failed 0 profile_rejected_header 0 profile_rejected_pixel_entry 0"
                " profile_rejected_version 0 profile_rejected_constants 0 profile_rejected_root_mapping 0"
                " profile_rejected_view_count 0 profile_rejected_view_entries 0 profile_rejected_view_mapping 0"
                " profile_rejected_heap_mapping 0 profile_rejected_input_length 0 profile_rejected_input_content 1"
                " profile_rejected_trailing_bytes 0 profile_rejected_attachment_state 0 profile_rejected_creation_root 0"
                " profile_rejected_exception 0" +
                (depth_only && warp      ? " lowering_reached 0 lowering_refused 0 pipeline_refused 1 ready 0"
                 : extended_records ? " lowering_reached 2 lowering_refused 0 pipeline_refused 0 ready 2"
                                    : " lowering_reached 1 lowering_refused 0 pipeline_refused 0 ready 1");
            if (line == expected) return true;
            std::fprintf(stderr, "%s: expected preparation totals:\n%s\nreceived:\n%s\n",
                         label, expected.c_str(), line.c_str());
            return false;
        };
        if (depth_only) {
            if (!expect_outcomes("depth-only creation", 0)) return 1;
        } else {
            fields[15] = 0;
            const auto ps_pointer = fields[5];
            // Retain the PS length and the rest of the reviewed descriptor.
            fields[5] = 0;
            create();
            if (!expect_outcomes("null PS pointer with nonzero length", 1)) return 1;
            fields[5] = 1; // Nonzero address in the unreadable low 64 KiB.
            create();
            if (!expect_outcomes("uncaptured PS with nonzero pointer and length", 2)) return 1;
            fields[5] = ps_pointer;
            fields[6] = 0;
            create();
            fields[6] = ps_size;
            if (!expect_outcomes("nonzero PS pointer with zero length", 2, 1)) return 1;
        }
    }
    fields[15] = 1;
    LONG lookups = -1, opens = -1;
    x2w_d3d12_mesh57_profile_stats(&lookups, &opens);
    std::printf("native fixed mesh profile lookups %ld, opens %ld (%d profiles, 2000 other cache files)\n", lookups, opens,
                extended_records ? 3 : 2);
    if (lookups != static_cast<LONG>(extra_limit) + (outcomes ? 1 : 0) + (extended_records ? 2 : 0) ||
        opens != (extended_records ? 3 : 2))
        return 1;
    // Reuse the indexed profile filename with the original descriptor after checking lookup counts.
    fields[15] = 0;
    const auto profile_path = cache / name;
    std::vector<char> original_profile(std::filesystem::file_size(profile_path));
    {
        std::ifstream file(profile_path, std::ios::binary);
        if (!file.read(original_profile.data(), original_profile.size()))
            return 1;
    }
    const auto write_profile = [&](const char* data, size_t size) {
        std::ofstream file(profile_path, std::ios::binary | std::ios::trunc);
        file.write(data, size);
        file.close();
        return static_cast<bool>(file);
    };
    const auto check_profile_refusal = [&](const char* data, size_t size, const char* reason) {
        const auto log_offset = std::filesystem::file_size(log_file);
        if (!write_profile(data, size)) {
            write_profile(original_profile.data(), original_profile.size());
            std::fprintf(stderr, "could not write malformed fixed mesh profile\n");
            return false;
        }
        const auto refused = create();
        if (!write_profile(original_profile.data(), original_profile.size())) {
            std::fprintf(stderr, "could not restore original fixed mesh profile\n");
            return false;
        }

        return logged_refusal(log_offset, reason) && (!depth_only || !has_native_pso(refused.Get()));
    };
    if (depth_only) {
        if (has_native_pso(pso.Get()) == warp || has_native_pso(mismatched.Get())) {
            std::fprintf(stderr, "depth-only fixture: unexpected native PSO availability\n");
            return 1;
        }
        const auto reject = [&](const x2w_startup::Mesh57Profile& state, const char* reason) {
            auto input = original_profile;
            std::memcpy(input.data(), &state, sizeof(state));
            return check_profile_refusal(input.data(), input.size(), reason);
        };
        auto color = profile;
        color.targets.NumRenderTargets = 1;
        color.targets.RTFormats[0] = format;
        auto read_only = profile;
        read_only.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        auto typeless = profile;
        typeless.depth_format = DXGI_FORMAT_R32_TYPELESS;
        if (!reject(color, "depth-only profile has color targets") ||
            !reject(read_only, "depth-only profile requires enabled depth writes") ||
            !reject(typeless, "depth-only profile requires a typed DSV format")) return 1;
        // A nonzero pointer with zero PS length is malformed, even with a reviewed depth profile.
        fields[5] = reinterpret_cast<UINT64>(ms.data());
        const auto malformed = create();
        fields[5] = 0;
        if (has_native_pso(malformed.Get())) return 1;
        if (warp) {
            if (!logged_refusal(0, "depth-only mesh requires a physical adapter")) return 1;
        } else {
            D3D12_INDIRECT_ARGUMENT_DESC arg{};
            arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
            D3D12_COMMAND_SIGNATURE_DESC desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &arg, 0};
            ComPtr<ID3D12CommandSignature> signature;
            check(guest->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&signature)), "depth-only mesh signature");
            const auto work = writer_pipeline(device, writer, "write_one_mesh_group");
            const auto verify = [&](IUnknown* pipeline, bool draws, const char* label) {
                return run(device, guest, writer, work.Get(), root.Get(), pipeline, signature.Get(), DrawKind::mesh,
                    false, draws ? Refusal::none : Refusal::mesh_pending, label, nullptr, false, nullptr,
                    false, false, 0, false, false, nullptr, nullptr, false, draws ? 1 : 2, &profile);
            };
            if (!verify(pso.Get(), true, "depth-only native fixed mesh") ||
                !verify(mismatched.Get(), false, "depth-only fixed mesh with changed state")) return 1;
        }
        DeleteFileW(log_path.c_str());
        std::filesystem::remove_all(cache);
        return 0;
    }
    if (!check_profile_refusal(original_profile.data(), sizeof(profile) - 1, "invalid profile header"))
        return 1;
    const bool constants_only = constants && !buffers;
    if (constants_only &&
        !check_profile_refusal(original_profile.data(), sizeof(profile), "truncated fixed pixel entry"))
        return 1;
    {
        auto unknown_version = original_profile;
        std::memcpy(unknown_version.data(), "X2WM579", 8);
        if (!check_profile_refusal(unknown_version.data(), unknown_version.size(), "unknown fixed profile version"))
            return 1;
    }
    if (constants_only) {
        auto empty_mapping = original_profile;
        const size_t mapping_offset = sizeof(profile) + sizeof(x2w_startup::Mesh57PixelEntry);
        x2w_startup::Mesh57ConstantEntry mapping;
        std::memcpy(&mapping, empty_mapping.data() + mapping_offset, sizeof(mapping));
        mapping.count = 0;
        std::memcpy(empty_mapping.data() + mapping_offset, &mapping, sizeof(mapping));
        if (!check_profile_refusal(empty_mapping.data(), empty_mapping.size(),
                                   "invalid MS constant mapping or guest root is not deferred"))
            return 1;
    }
    if (constants_only) {
        auto unmapped_version = original_profile;
        std::memcpy(unmapped_version.data(), "X2WM572", 8);
        if (!check_profile_refusal(unmapped_version.data(), unmapped_version.size(),
                                   "fixed mesh profile lacks guest root mapping"))
            return 1;
    }
    const auto expect_profile_refusal = [&](const char* reason) {
        char expected[160];
        std::snprintf(expected, sizeof(expected),
                      "x2w-render native slot57 mesh %016llx refused: profile input bytes differ: %s",
                      key, reason);
        std::ifstream log{std::filesystem::path(log_path)};
        std::string line;
        while (std::getline(log, line) && line != expected) {}
        if (log)
            return true;
        std::fprintf(stderr, "malformed fixed mesh profile: missing log line '%s'\n", expected);
        return false;
    };
    auto wrong_length = profile;
    ++wrong_length.lengths[0];
    {
        std::fstream file(profile_path, std::ios::binary | std::ios::in | std::ios::out);
        file.write(reinterpret_cast<const char*>(&wrong_length), sizeof(wrong_length));
        file.close();
        if (!file)
            return 1;
    }
    create();
    if (!expect_profile_refusal("normalized descriptor length 769 != 768"))
        return 1;
    {
        std::fstream file(profile_path, std::ios::binary | std::ios::in | std::ios::out);
        file.write(reinterpret_cast<const char*>(&profile), sizeof(profile));
        file.seekp(0, std::ios::end);
        file.put('\0');
        file.close();
        if (!file)
            return 1;
    }
    create();
    if (!expect_profile_refusal("trailing bytes after the pixel shader"))
        return 1;
    fields[15] = 1;
    state_a.fill(0);
    state_b.fill(0);
    check(SetEnvironmentVariableA("X2W_MESH57_CAPTURE_STATE", "1") ? S_OK : E_FAIL, "enable fixed-state archive");
    D3D12_INDIRECT_ARGUMENT_DESC arg{};
    arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
    D3D12_COMMAND_SIGNATURE_DESC desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &arg, 0};
    ComPtr<ID3D12CommandSignature> signature;
    check(guest->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&signature)), "mesh signature");
    const auto work = writer_pipeline(device, writer, "write_one_mesh_group");
    const char *reviewed = empty_allocation ? "native fixed mesh empty allocation" :
        missing_position ? "native fixed mesh missing vertex output" :
        guarded_allocation ? "native fixed mesh lane-zero allocation" :
        compare_vcc ? "native fixed mesh compare mask" : "native fixed mesh triangle";
    const bool ok = run(device, guest, writer, work.Get(), root.Get(), pso.Get(), signature.Get(), DrawKind::mesh, false,
                        Refusal::none, reviewed, nullptr, false, nullptr, false, false, 0, false, false,
                        nullptr, nullptr, false, empty_allocation || missing_position ? 2 : 1, &profile) &&
                    run(device, guest, writer, work.Get(), root.Get(), mismatched.Get(), signature.Get(), DrawKind::mesh,
                        false, Refusal::none, "unreviewed fixed mesh state", nullptr, false, nullptr, false, false, 0, false,
                        false, nullptr, nullptr, false, 2, &profile);
    if (ok && mrt && !run(device, guest, writer, work.Get(), root.Get(), pso.Get(), signature.Get(), DrawKind::mesh,
        false, Refusal::mesh_attachment_count, "native fixed mesh missing color attachment", nullptr, false, nullptr, false,
        false, 0, false, false, nullptr, nullptr, false, 2, &profile)) return 1;
    if (ok && constants && (!buffers || heap) && !run(device, guest, writer, work.Get(), root.Get(), pso.Get(), signature.Get(), DrawKind::mesh,
        false, Refusal::none, "native fixed mesh changed root4", nullptr, false, nullptr, false,
        false, 0, false, false, nullptr, nullptr, false, 3, &profile)) return 1;
    if (ok && pixel_heap && !run(device,guest,writer,work.Get(),root.Get(),pso.Get(),signature.Get(),DrawKind::mesh,false,
        Refusal::mesh_pixel_hole,"PS bounded range has an unregistered slot",nullptr,false,nullptr,false,false,0,false,false,
        nullptr,nullptr,false,2,&profile)) return 1;
    if (ok && pixel_heap && !run(device,guest,writer,work.Get(),root.Get(),pso.Get(),signature.Get(),DrawKind::mesh,false,
        Refusal::mesh_pixel_array,"PS Texture2DArray supplied to Texture2D",nullptr,false,nullptr,false,false,0,false,false,
        nullptr,nullptr,false,2,&profile)) return 1;
    if (ok && heap) {
        for (int variant : {4,5}) {
            if (!run(device,guest,writer,work.Get(),root.Get(),pso.Get(),signature.Get(),DrawKind::mesh,false,Refusal::none,
                     variant == 4 ? "heap slot 147 replaced view" : pixel_heap ? "PS explicit typed null" : "heap element beyond view",nullptr,false,nullptr,false,
                     false,0,false,false,nullptr,nullptr,false,variant,&profile)) return 1;
        }
        for (auto failure : {Refusal::mesh_wrong_heap_format,Refusal::mesh_empty_heap_slot,Refusal::mesh_outside_heap}) {
            const char* label = failure == Refusal::mesh_wrong_heap_format ? "heap R32_FLOAT" :
                                failure == Refusal::mesh_empty_heap_slot ? "heap empty slot" : "heap index out of range";
            if (!run(device,guest,writer,work.Get(),root.Get(),pso.Get(),signature.Get(),DrawKind::mesh,false,failure,
                     label,nullptr,false,nullptr,false,false,0,false,false,nullptr,nullptr,false,2,&profile)) return 1;
        }
    }
    if (ok && buffers) {
        for (auto failure : {Refusal::mesh_short_table, Refusal::mesh_bad_root_address})
            if (!run(device, guest, writer, work.Get(), root.Get(), pso.Get(), signature.Get(), DrawKind::mesh, false, failure,
                     failure == Refusal::mesh_short_table ? "short table1 SRV" : "unbacked root3 address", nullptr, false,
                     nullptr, false, false, 0, false, false, nullptr, nullptr, false, 2, &profile)) return 1;
    }
    if (ok && input_cases) {
        const struct { Mesh57Input input; const char* label; bool draws; } cases[]{
            {Mesh57Input::strided, "strided table V# (16 x 30 bytes)", true},
            {Mesh57Input::committed_token, "committed table SRV token", true},
            {Mesh57Input::committed_root, "committed root SRV", true},
            {Mesh57Input::swizzle, "table V# with SWIZZLE_ENABLE", false},
            {Mesh57Input::cache_swizzle, "table V# with CACHE_SWIZZLE", false},
            {Mesh57Input::add_tid, "table V# with ADD_TID_ENABLE", false},
            {Mesh57Input::short_strided, "strided table V# shorter than MS read", false},
            {Mesh57Input::oversized_strided, "strided table V# larger than 4 GiB", false},
            {Mesh57Input::uav_token, "committed table UAV token", false},
            {Mesh57Input::short_root, "committed root SRV shorter than MS read", false},
            {Mesh57Input::unaligned_root, "unaligned committed root SRV", false},
        };
        for (const auto& test : cases)
            if (!run(device, guest, writer, work.Get(), root.Get(), pso.Get(), signature.Get(), DrawKind::mesh, false,
                     test.draws ? Refusal::none : Refusal::mesh_bad_input, test.label, nullptr, false, nullptr, false,
                     false, 0, false, false, nullptr, nullptr, false, test.draws ? 1 : 2, &profile, nullptr, nullptr, test.input))
                return 1;
    }
    if (ok && constants && !run(device, guest, writer, work.Get(), root.Get(), pso.Get(), signature.Get(), DrawKind::mesh,
        false, Refusal::incomplete_mesh_constants, "native fixed mesh missing root4", nullptr, false, nullptr, false,
        false, 0, false, false, nullptr, nullptr, false, 2, &profile)) return 1;
    if (!ok)
        return 1;
    check(x2w_d3d12_fixture_wait_mesh57_targets(5000) ? S_OK : E_FAIL, "wait for fixed mesh targets");
    for (const auto i : {0, 1, 3, 5, 13})
        fields[i] = 0;
    const UINT sizes[]{sizeof(fields), sizeof(expected_a), sizeof(expected_b)};
    std::vector<char> expected;
    const auto append = [&](const void* p, size_t n) {
        const auto bytes = static_cast<const char*>(p);
        expected.insert(expected.end(), bytes, bytes + n);
    };
    append(&key, sizeof(key));
    append(sizes, sizeof(sizes));
    append(fields, sizeof(fields));
    append(expected_a.data(), sizeof(expected_a));
    append(expected_b.data(), sizeof(expected_b));
    auto valid = expected;
    std::fill_n(valid.begin() + sizeof(key) + sizeof(sizes) + 15 * sizeof(UINT64), sizeof(UINT64), 0);
    std::string expected_tuple = "targets " + std::to_string(profile.targets.NumRenderTargets);
    for (UINT i = 0; i < profile.targets.NumRenderTargets; ++i)
        expected_tuple += " " + std::to_string(static_cast<unsigned>(profile.targets.RTFormats[i]));
    const bool depth_writable = profile.depth_format != DXGI_FORMAT_UNKNOWN &&
        profile.depth.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ZERO;
    expected_tuple += " dsv " + std::to_string(static_cast<unsigned>(profile.depth_format)) +
        " writable " + std::to_string(depth_writable ? 1 : 0) + " samples 1 0\n";
    bool saw_valid = false, saw_other = false;
    for (const auto& f : std::filesystem::directory_iterator(cache))
        if (f.path().extension() == ".s57") {
            std::ifstream in(f.path(), std::ios::binary);
            const std::vector<char> persisted(std::istreambuf_iterator<char>(in), {});
            auto sidecar = f.path();
            sidecar.replace_extension(".t57");
            std::ifstream tin(sidecar, std::ios::binary);
            const std::string observed((std::istreambuf_iterator<char>(tin)), {});
            if (persisted == valid && !saw_valid) {
                saw_valid = true;
                if (observed.rfind(expected_tuple, 0) != 0) {
                    std::fprintf(stderr, "mesh57 real-pipeline sidecar mismatch:\nexpected prefix:\n%sactual:\n%s",
                                 expected_tuple.c_str(), observed.c_str());
                    return 1;
                }
            } else if (persisted == expected && !saw_other) {
                saw_other = true;
                if (observed != expected_tuple) {
                    std::fprintf(stderr, "mesh57 unreviewed sidecar mismatch:\nexpected:\n%sactual:\n%s",
                                 expected_tuple.c_str(), observed.c_str());
                    return 1;
                }
            } else {
                return 1;
            }
        }
    std::printf("fixed mesh state archives matching creation bytes: accepted=%d refused=%d\n", saw_valid, saw_other);
    if (!saw_valid || !saw_other) return 1;
    DeleteFileW(log_path.c_str());
    std::filesystem::remove_all(cache);
    return 0;
}

// Opt-in X2W_MESH57_DERIVE_STATE for a slot 57 mesh with captured stages and no reviewed profile.
// mesh-derived and mesh-derived-dxc forward one DispatchMesh and paint (2,0). The other modes
// must leave the clear color, including mesh-derived-undeclared (no declared wave or thread count)
// and mesh-derived-wave32 (the same bytes with wave32 declared). mesh-derived-dxc uses only X2W_MESH57_DXC_DIR and clears
// X2W_NATIVE_SHADERS before the call.
static int derived_mesh_fixture(ID3D12Device* device, ID3D12Device* guest, ID3D12RootSignature* writer, const char* mode)
{
    struct CacheCleanup {
        std::filesystem::path path;
        ~CacheCleanup()
        {
            std::error_code error;
            std::filesystem::remove_all(path, error);
        }
    };
    const bool enable = std::strcmp(mode, "mesh-derived-off") != 0;
    check(SetEnvironmentVariableA("X2W_MESH57_DERIVE_STATE", enable ? "1" : nullptr) ? S_OK : E_FAIL,
          "derived mesh switch");
    // The wave mode and the group size are declared, never read from the instruction bytes.
    // mesh-derived-undeclared declares neither. mesh-derived-wave32 declares wave32 for the very
    // bytes that mesh-derived runs as wave64: both must stay on the fallback path.
    const bool undeclared = std::strcmp(mode, "mesh-derived-undeclared") == 0;
    const bool declared_wave32 = std::strcmp(mode, "mesh-derived-wave32") == 0;
    check(SetEnvironmentVariableA("X2W_MESH57_DERIVE_WAVE_SIZE",
                                  undeclared ? nullptr : (declared_wave32 ? "32" : "64")) ? S_OK : E_FAIL,
          "derived mesh wave size");
    check(SetEnvironmentVariableA("X2W_MESH57_DERIVE_THREADS", undeclared ? nullptr : "64") ? S_OK : E_FAIL,
          "derived mesh thread count");
    const bool dxc_only = std::strcmp(mode, "mesh-derived-dxc") == 0 ||
        std::strcmp(mode, "mesh-derived-dxc-reviewed") == 0;
    if (dxc_only) {
        wchar_t dir[MAX_PATH];
        const DWORD length = GetEnvironmentVariableW(L"X2W_MESH57_DXC_DIR", dir, MAX_PATH);
        if (!length || length >= MAX_PATH)
            return 1;
        check(SetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", nullptr) ? S_OK : E_FAIL, "clear native shaders");
        if (GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", nullptr, 0) != 0)
            return 1;
    }
    const auto prefix = "mesh57-derived-" + std::to_string(GetCurrentProcessId()) + "-";
    CacheCleanup cache;
    for (unsigned attempt = 0;; ++attempt) {
        cache.path = std::filesystem::current_path() / (prefix + std::to_string(attempt));
        if (std::filesystem::create_directory(cache.path))
            break;
    }
    check(SetEnvironmentVariableW(L"X2W_SHADER_CACHE", cache.path.c_str()) ? S_OK : E_FAIL, "derived mesh cache");
    ComPtr<ID3DBlob> blob;
    D3D12_ROOT_SIGNATURE_DESC empty{};
    const bool constant_root = std::strcmp(mode, "mesh-derived-root") == 0 ||
        std::strcmp(mode, "mesh-derived-root-unset") == 0 ||
        std::strcmp(mode, "mesh-derived-root-zero") == 0 ||
        std::strcmp(mode, "mesh-derived-root-sgpr") == 0 ||
        std::strcmp(mode, "mesh-derived-root-heap") == 0;
    const bool five_root = std::strcmp(mode, "mesh-derived-root-five") == 0;
    const bool heap_root = std::strcmp(mode, "mesh-derived-root-heap") == 0;
    const bool sgpr_root = std::strcmp(mode, "mesh-derived-root-sgpr") == 0;
    const bool table_root = std::strcmp(mode, "mesh-derived-root-table") == 0;
    D3D12_ROOT_PARAMETER parameter{};
    D3D12_DESCRIPTOR_RANGE range{};
    D3D12_ROOT_PARAMETER five_parameters[5]{};
    D3D12_DESCRIPTOR_RANGE five_ranges[3]{};
    if (five_root) {
        // Three SRV tables, one root SRV, and one constant. Each SRV is t0 in its own space
        // so serialize does not see four claims on t0, space 0. The constant is b0.
        for (UINT i = 0; i < 3; ++i) {
            five_ranges[i].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            five_ranges[i].NumDescriptors = 1;
            five_ranges[i].BaseShaderRegister = 0;
            five_ranges[i].RegisterSpace = i;
            five_ranges[i].OffsetInDescriptorsFromTableStart = 0;
            five_parameters[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            five_parameters[i].DescriptorTable.NumDescriptorRanges = 1;
            five_parameters[i].DescriptorTable.pDescriptorRanges = &five_ranges[i];
        }
        five_parameters[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        five_parameters[3].Descriptor.ShaderRegister = 0;
        five_parameters[3].Descriptor.RegisterSpace = 3;
        five_parameters[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        five_parameters[4].Constants.ShaderRegister = 0;
        five_parameters[4].Constants.RegisterSpace = 0;
        five_parameters[4].Constants.Num32BitValues = 1;
        empty.NumParameters = 5;
        empty.pParameters = five_parameters;
        empty.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    } else if (constant_root) {
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameter.Constants.Num32BitValues = 1;
        empty.NumParameters = 1;
        empty.pParameters = &parameter;
        if (heap_root)
            empty.Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    } else if (table_root) {
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = 1;
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameter.DescriptorTable.NumDescriptorRanges = 1;
        parameter.DescriptorTable.pDescriptorRanges = &range;
        empty.NumParameters = 1;
        empty.pParameters = &parameter;
    }
    const auto root = create_root(guest, empty, &blob);
    // v_mbcnt_hi_u32_b32 v6, exec, 0 sits before s_endpgm. v0 stays the low-half lane id the
    // exports use. The high half is the wave64 proof and is not read.
    std::vector<UINT> ms{0xbefc03ffu, 0x1003u, 0xbf900009u, 0xd7650000u, 0x100c1u, 0x36020081u,
                         0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0602f0u, 0x7e0802f2u, 0xf80008cfu,
                         0x04030201u, 0x7e0a02ffu, 0x200400u, 0xf8000941u, 0x80808005u, 0xd7660006u,
                         0x000100c1u, 0xbf810000u};
    if (constant_root) {
        // v_mul_f32 of the bound user SGPR into the exported x and y. s8 is that block.
        // s12 is a different SGPR and must stay refused. 1.0 keeps coverage; 0 does not.
        const UINT scalar = sgpr_root ? 12u : 8u;
        const UINT mul_x = (8u << 25) | (1u << 17) | (1u << 9) | scalar;
        const UINT mul_y = (8u << 25) | (2u << 17) | (2u << 9) | scalar;
        ms.insert(ms.begin() + 9, mul_x);
        ms.insert(ms.begin() + 10, mul_y);
    }
    if (std::strcmp(mode, "mesh-derived-bad") == 0)
        ms.assign(1, 0xbf810000u);
    const std::vector<UINT> ps{0x7e0002f2u, 0xf800180fu, 0u, 0xbf810000u};
    const auto ms_size = ms.size() * sizeof(UINT);
    const auto ps_size = ps.size() * sizeof(UINT);
    // Long enough for the mesh-shifted blend words (+0x124) and depth words (+0x10C).
    constexpr std::size_t state_bytes = 0x144;
    std::vector<unsigned char> state_a(state_bytes, 0);
    const std::uint32_t mesh_layout = 6;
    std::memcpy(state_a.data() + 4, &mesh_layout, sizeof(mesh_layout));
    if (std::strcmp(mode, "mesh-derived-depth") == 0) {
        const std::uint32_t depth_on = 2;
        std::memcpy(state_a.data() + 0x10c, &depth_on, sizeof(depth_on));
    }
    if (std::strcmp(mode, "mesh-derived-slot55-isolate") == 0 ||
        std::strcmp(mode, "mesh-derived-slot55-base") == 0) {
        const std::uint32_t refused_blend = 0x72911433u;
        std::memcpy(state_a.data() + 0x124, &refused_blend, sizeof(refused_blend));
    }
    std::vector<unsigned char> state_b(4, 0);
    UINT64 fields[0x300 / sizeof(UINT64)]{};
    fields[2] = state_a.size();
    fields[4] = state_b.size();
    fields[6] = ps_size;
    fields[14] = ms_size;
    const auto fold = [](UINT64 key, const void* data, size_t n) {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < n; ++i)
            key = (key ^ bytes[i]) * 1099511628211ull;
        return key;
    };
    const char revision[] = "x2w-startup-mesh-57-3";
    UINT64 key = fold(1469598103934665603ull, revision, sizeof(revision) - 1);
    const auto extend = [&](UINT64 base, const void* data, UINT64 n) {
        return fold(fold(base, &n, sizeof(n)), data, static_cast<size_t>(n));
    };
    key = extend(key, ms.data(), ms_size);
    key = extend(key, ps.data(), ps_size);
    key = extend(key, blob->GetBufferPointer(), blob->GetBufferSize());
    const UINT64 variant = extend(extend(extend(key, fields, sizeof(fields)), state_a.data(), state_a.size()),
                                  state_b.data(), state_b.size());
    if (std::strcmp(mode, "mesh-derived-reviewed") == 0 || std::strcmp(mode, "mesh-derived-dxc-reviewed") == 0) {
        char name[64];
        std::snprintf(name, sizeof(name), "%016llx.mesh57-state", static_cast<unsigned long long>(variant));
        std::ofstream out(cache.path / name, std::ios::binary);
        const char marker = 'x';
        out.write(&marker, 1);
        if (!out)
            return 1;
    }
    fields[0] = reinterpret_cast<UINT64>(root.Get());
    fields[1] = reinterpret_cast<UINT64>(state_a.data());
    fields[3] = reinterpret_cast<UINT64>(state_b.data());
    // No captured stages: the switch must not invent a translation. The call stays refused.
    if (std::strcmp(mode, "mesh-derived-untranslated") == 0) {
        fields[6] = 0;
        fields[14] = 0;
    } else {
        fields[5] = reinterpret_cast<UINT64>(ps.data());
        fields[13] = reinterpret_cast<UINT64>(ms.data());
    }
    ComPtr<IUnknown> pso;
    using Create = HRESULT(WINAPI*)(IUnknown*, const void*, REFIID, void**);
    check(slot<Create>(guest, 57)(guest, fields, __uuidof(ID3D12PipelineState), reinterpret_cast<void**>(pso.GetAddressOf())),
          "create derived mesh");
    const bool slot55 = std::strcmp(mode, "mesh-derived-slot55") == 0 ||
        std::strcmp(mode, "mesh-derived-slot55-mask") == 0;
    ComPtr<IUnknown> derived;
    if (slot55) {
        std::vector<unsigned char> patch;
        const void* patch_bytes = nullptr;
        UINT patch_count = 0;
        if (std::strcmp(mode, "mesh-derived-slot55-mask") == 0) {
            D3D12_BLEND_DESC blend{};
            auto& target = blend.RenderTarget[0];
            target.SrcBlend = D3D12_BLEND_ONE;
            target.DestBlend = D3D12_BLEND_ZERO;
            target.BlendOp = D3D12_BLEND_OP_ADD;
            target.SrcBlendAlpha = D3D12_BLEND_ONE;
            target.DestBlendAlpha = D3D12_BLEND_ZERO;
            target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
            target.LogicOp = D3D12_LOGIC_OP_NOOP;
            target.RenderTargetWriteMask = 0;
            patch.resize(sizeof(std::uint32_t) + sizeof(blend));
            const std::uint32_t tag = 2;
            std::memcpy(patch.data(), &tag, sizeof(tag));
            std::memcpy(patch.data() + sizeof(tag), &blend, sizeof(blend));
            patch_bytes = patch.data();
            patch_count = 1;
        }
        using Derive = HRESULT (WINAPI*)(IUnknown*, void*, UINT, const void*, REFIID, void**);
        check(slot<Derive>(guest, 55)(guest, pso.Get(), patch_count, patch_bytes, __uuidof(ID3D12PipelineState),
                                       reinterpret_cast<void**>(derived.GetAddressOf())),
              "create slot 55 mesh");
    }
    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
    D3D12_COMMAND_SIGNATURE_DESC signature_desc;
    signature_desc.ByteStride = static_cast<UINT>(sizeof(D3D12_DISPATCH_MESH_ARGUMENTS));
    signature_desc.NumArgumentDescs = 1;
    signature_desc.pArgumentDescs = &argument;
    signature_desc.NodeMask = 0;
    ComPtr<ID3D12CommandSignature> signature;
    if (FAILED(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)))) {
        std::puts("indirect mesh capability skip: DispatchMesh signature unavailable");
        return 77;
    }
    const auto work = writer_pipeline(device, writer, "write_one_mesh_group");
    x2w_startup::Mesh57Profile profile{};
    std::memcpy(profile.magic, "X2WM571", 8);
    profile.targets.NumRenderTargets = 1;
    profile.targets.RTFormats[0] = format;
    profile.blend.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    if (std::strcmp(mode, "mesh-derived-slot55-base") == 0) {
        // The base is drawn first, so it remembers the blend refusal. The tag 2 child must
        // paint rather than stay on that reason.
        const bool base_clear = run(device, guest, writer, work.Get(), root.Get(), pso.Get(),
                                    signature.Get(), DrawKind::mesh,
                                    false, Refusal::none, mode, nullptr, false, nullptr, false, false, 0, false, false, nullptr,
                                    nullptr, false, 2, &profile);
        D3D12_BLEND_DESC replacement{};
        replacement.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        std::vector<unsigned char> patch(sizeof(std::uint32_t) + sizeof(replacement));
        const std::uint32_t tag = 2;
        std::memcpy(patch.data(), &tag, sizeof(tag));
        std::memcpy(patch.data() + sizeof(tag), &replacement, sizeof(replacement));
        ComPtr<IUnknown> replaced_child;
        using Derive = HRESULT (WINAPI*)(IUnknown*, void*, UINT, const void*, REFIID, void**);
        check(slot<Derive>(guest, 55)(guest, pso.Get(), 1, patch.data(), __uuidof(ID3D12PipelineState),
                                       reinterpret_cast<void**>(replaced_child.GetAddressOf())),
              "create base-then-child slot 55");
        const bool child_paint = run(device, guest, writer, work.Get(), root.Get(), replaced_child.Get(),
                                     signature.Get(), DrawKind::mesh,
                                     false, Refusal::none, mode, nullptr, false, nullptr, false, false, 0, false, false, nullptr,
                                     nullptr, false, 1, &profile);
        return base_clear && child_paint ? 0 : 1;
    }
    if (std::strcmp(mode, "mesh-derived-slot55-isolate") == 0) {
        using Derive = HRESULT (WINAPI*)(IUnknown*, void*, UINT, const void*, REFIID, void**);
        ComPtr<IUnknown> refused_child;
        check(slot<Derive>(guest, 55)(guest, pso.Get(), 0, nullptr, __uuidof(ID3D12PipelineState),
                                       reinterpret_cast<void**>(refused_child.GetAddressOf())),
              "create refused slot 55");
        D3D12_BLEND_DESC replacement{};
        replacement.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        std::vector<unsigned char> patch(sizeof(std::uint32_t) + sizeof(replacement));
        const std::uint32_t tag = 2;
        std::memcpy(patch.data(), &tag, sizeof(tag));
        std::memcpy(patch.data() + sizeof(tag), &replacement, sizeof(replacement));
        ComPtr<IUnknown> replaced_child;
        check(slot<Derive>(guest, 55)(guest, pso.Get(), 1, patch.data(), __uuidof(ID3D12PipelineState),
                                       reinterpret_cast<void**>(replaced_child.GetAddressOf())),
              "create replaced slot 55");
        const bool first_clear = run(device, guest, writer, work.Get(), root.Get(), refused_child.Get(),
                                     signature.Get(), DrawKind::mesh,
                                     false, Refusal::none, mode, nullptr, false, nullptr, false, false, 0, false, false, nullptr,
                                     nullptr, false, 2, &profile);
        const bool second_paint = run(device, guest, writer, work.Get(), root.Get(), replaced_child.Get(),
                                      signature.Get(), DrawKind::mesh,
                                      false, Refusal::none, mode, nullptr, false, nullptr, false, false, 0, false, false, nullptr,
                                      nullptr, false, 1, &profile);
        return first_clear && second_paint ? 0 : 1;
    }
    const int pixels = std::strcmp(mode, "mesh-derived") == 0 || std::strcmp(mode, "mesh-derived-dxc") == 0 ||
        std::strcmp(mode, "mesh-derived-root") == 0 || std::strcmp(mode, "mesh-derived-root-heap") == 0 ||
        std::strcmp(mode, "mesh-derived-slot55") == 0 ? 1 : 2;
    const bool painted = run(device, guest, writer, work.Get(), root.Get(), slot55 ? derived.Get() : pso.Get(),
                             signature.Get(), DrawKind::mesh,
                             false, Refusal::none, mode, nullptr, false, nullptr, false, false, 0, false, false, nullptr,
                             nullptr, false, pixels, &profile);
    return painted ? 0 : 1;
}

// Issue #3641: one selected slot 86 DrawMesh through the target and the presented frame.
//
// Fixed profile: 4 x 2 R8G8B8A8_UNORM with the three attachments the cached slot 86 pipeline declares, one
// DispatchMesh record with groups (1,1,1), and the pipeline published for X2W_MESH86_FIXTURE_DIR. Mesh group 0
// reports side 0, so the pixel stage paints the left half red and discards the right half. Each case records
// one guest list, closes it, submits it on a wrapped direct queue and reads the target back (the frame before
// composition); it then composites the target as plane 0 with the window's plane selection and compositor
// (present_planes.h, plane_compositor.h) and reads that frame back.
//   X2W_TEST_MESH86_PRESENT=draw     the draw is recorded
//   X2W_TEST_MESH86_PRESENT=skip     the same frame without its ExecuteIndirect call (skipped-draw control)
//   X2W_TEST_MESH86_PRESENT=refused  the sampled draw's root SRV shape, which the published profile refuses
// Without X2W_MESH86_FIXTURE_READY the fixture only creates the PSO, which publishes req_<key>.m86 for the
// driver to compile. X2W_TEST_MESH86_PRESENT_KEY names that key in the printed rows.
static int mesh86_present_fixture(ID3D12Device* device, ID3D12Device* guest, const wchar_t* directory)
{
    char mode[16]{};
    const DWORD mode_length = GetEnvironmentVariableA("X2W_TEST_MESH86_PRESENT", mode, sizeof(mode));
    if (!mode_length || mode_length >= sizeof(mode)) return 2;
    const bool skip = std::strcmp(mode, "skip") == 0;
    const bool refused = std::strcmp(mode, "refused") == 0;
    if (!skip && !refused && std::strcmp(mode, "draw") != 0) return 2;
    const bool ready = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_READY", nullptr, 0) != 0;
    char key_text[32]{};
    UINT64 key = 0;
    if (GetEnvironmentVariableA("X2W_TEST_MESH86_PRESENT_KEY", key_text, sizeof(key_text)) == 16)
        key = std::strtoull(key_text, nullptr, 16);

    const std::filesystem::path input{directory};
    const auto read_stage = [&](const char* name) {
        std::ifstream file(input / name, std::ios::binary);
        check(file ? S_OK : E_FAIL, name);
        return std::vector<char>(std::istreambuf_iterator<char>(file), {});
    };
    const auto ms_bytes = read_stage("source.ms.dxbc");
    const auto ps_bytes = read_stage("source.ps.dxbc");

    D3D12_ROOT_PARAMETER parameters[2]{};
    parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    parameters[0].Constants = {0, 0, 2};
    if (refused) {
        // The sampled draw's shape: a root SRV over a 128-byte window without a mapped desktop backing.
        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
        parameters[1].Descriptor = {0, 0};
    }
    const auto root = create_root(guest, {refused ? 2u : 1u, parameters, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE});
    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
    const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &argument, 0};
    ComPtr<ID3D12CommandSignature> signature;
    check(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)), "create present mesh signature");
    const D3D12_SHADER_BYTECODE ms_code{ms_bytes.data(), static_cast<UINT>(ms_bytes.size())};
    const D3D12_SHADER_BYTECODE ps_code{ps_bytes.data(), static_cast<UINT>(ps_bytes.size())};
    const auto pso = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, true>(
        guest, root.Get(), ms_code, ps_code, {}, 3, StreamDepth::none);
    const bool native = bool(native_object<ID3D12PipelineState>(device, guest, pso.Get(), true));
    // The refused profile's request carries the root SRV, so its key is not the published draw key.
    if (refused) std::printf("mesh86 present profile=refused native_pso=%d ready=%d\n", native ? 1 : 0, ready ? 1 : 0);
    else std::printf("mesh86 present profile=%s mesh86=%016llx native_pso=%d ready=%d\n", mode, key, native ? 1 : 0,
                     ready ? 1 : 0);
    // The slot 86 create publishes the request that the driver compiles and publishes; nothing is drawn yet.
    if (!ready) return refused || !native ? 0 : (std::puts("mesh86 present profile unexpectedly ready"), 1);

    const D3D12_RESOURCE_DESC target_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, {1, 0},
        D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
    const D3D12_CLEAR_VALUE clear_value{format, {0, 0, 0, 1}};
    std::vector<ComPtr<ID3D12Resource>> targets;
    const D3D12_DESCRIPTOR_HEAP_DESC target_heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 3,
                                                      D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ComPtr<ID3D12DescriptorHeap> target_heap;
    check(device->CreateDescriptorHeap(&target_heap_desc, IID_PPV_ARGS(&target_heap)), "create present target heap");
    std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> rtvs;
    auto rtv = target_heap->GetCPUDescriptorHandleForHeapStart();
    for (UINT i = 0; i < 3; ++i) {
        targets.push_back(resource(device, target_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &clear_value));
        guest->CreateRenderTargetView(targets.back().Get(), nullptr, rtv);
        rtvs.push_back(rtv);
        rtv.ptr += device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    }

    PlacedBuffer arguments(device, guest, sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    const D3D12_DISPATCH_MESH_ARGUMENTS record{1, 1, 1};
    const auto upload = make_buffer(device, sizeof(record), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    void* mapped = nullptr;
    const D3D12_RANGE untouched{0, 0};
    check(upload->Map(0, &untouched, &mapped), "map present arguments");
    std::memcpy(mapped, &record, sizeof(record));
    upload->Unmap(0, nullptr);
    // The title's copy of the record: the runtime executes the desktop stand-in the copy below fills, and the
    // opt-in correlation row reads the group counts from here, as it does for a title-written argument buffer.
    std::memcpy(arguments.address, &record, sizeof(record));

    ComPtr<ID3D12CommandAllocator> allocator;
    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "create present allocator");
    auto wrapped_list = begin_guest_list(guest, allocator.Get());
    auto* wrapped = wrapped_list.Get();
    const auto native_list = native_object<ID3D12GraphicsCommandList>(device, guest, wrapped);
    auto* list = native_list.Get();
    transition(list, arguments.native.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyBufferRegion(arguments.native.Get(), 0, upload.Get(), 0, sizeof(record));
    transition(list, arguments.native.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);

    using Bind = void (WINAPI*)(IUnknown*, IUnknown*);
    using Clear = void (WINAPI*)(IUnknown*, SIZE_T, const float*, UINT, const D3D12_RECT*);
    using Constants = void (WINAPI*)(IUnknown*, UINT, UINT, const UINT*, UINT);
    using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);
    using RootSrv = void (WINAPI*)(IUnknown*, UINT, UINT64);
    using Scissor = void (WINAPI*)(IUnknown*, UINT, const D3D12_RECT*);
    using Targets = void (WINAPI*)(IUnknown*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL, const D3D12_CPU_DESCRIPTOR_HANDLE*);
    using Viewport = void (WINAPI*)(IUnknown*, UINT, const D3D12_VIEWPORT*);
    constexpr float clear[]{0, 0, 0, 1};
    for (const auto view : rtvs) slot<Clear>(wrapped, 52)(wrapped, view.ptr, clear, 0, nullptr);
    slot<Targets>(wrapped, 50)(wrapped, 3, rtvs.data(), FALSE, nullptr);
    slot<Bind>(wrapped, 25)(wrapped, pso.Get());
    slot<Bind>(wrapped, 34)(wrapped, root.Get());
    const UINT constants[2]{0, 0};
    slot<Constants>(wrapped, 40)(wrapped, 0, 2, constants, 0);
    const D3D12_VIEWPORT viewport{0, 0, static_cast<float>(width), static_cast<float>(height), 0, 1};
    const D3D12_RECT scissor{0, 0, width, height};
    slot<Viewport>(wrapped, 21)(wrapped, 1, &viewport);
    slot<Scissor>(wrapped, 22)(wrapped, 1, &scissor);
    if (refused) {
        // CPU memory that the runtime cannot turn into a desktop SRV range.
        void* const unmapped = VirtualAlloc(nullptr, 128, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        check(unmapped ? S_OK : E_FAIL, "reserve the unmapped root SRV window");
        slot<RootSrv>(wrapped, 44)(wrapped, 1, reinterpret_cast<UINT64>(unmapped));
    }
    if (!skip) slot<Execute>(wrapped, 61)(wrapped, signature.Get(), 1, arguments.wrapped.Get(), 0, nullptr, 0);
    check(slot<HRESULT (WINAPI*)(IUnknown*)>(wrapped, 9)(wrapped), "close present list");

    const D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
    ComPtr<IUnknown> queue;
    check(guest->CreateCommandQueue(&queue_desc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(queue.GetAddressOf())),
          "create present queue");
    ComPtr<ID3D12Fence> completion;
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&completion)), "create present fence");
    submit_wrapped(queue.Get(), wrapped);
    check(native_object<ID3D12CommandQueue>(device, guest, queue.Get())->Signal(completion.Get(), 1),
          "signal present completion");
    check(mesh_fence_reached(completion.Get(), 5000) ? S_OK : E_FAIL, "wait for present submission");
    check(device->GetDeviceRemovedReason(), "present GPU completion");

    const auto read_target = [&](ID3D12Resource* texture) {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
        UINT64 bytes = 0;
        const auto desc = texture->GetDesc();
        device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, nullptr, nullptr, &bytes);
        const auto readback = make_buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        ComputeCommands copy(device, kept_direct_queue(device), nullptr);
        transition(copy.list.Get(), texture, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        const D3D12_TEXTURE_COPY_LOCATION source{texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
        D3D12_TEXTURE_COPY_LOCATION destination{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {}};
        destination.PlacedFootprint = footprint;
        copy.list->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
        copy.submit_and_wait(device);
        std::vector<std::uint32_t> pixels(width * height);
        void* memory = nullptr;
        const D3D12_RANGE range{0, static_cast<SIZE_T>(bytes)};
        check(readback->Map(0, &range, &memory), "map present readback");
        for (UINT y = 0; y < height; ++y)
            for (UINT x = 0; x < width; ++x)
                std::memcpy(&pixels[y * width + x],
                            static_cast<char*>(memory) + y * footprint.Footprint.RowPitch + x * sizeof(std::uint32_t),
                            sizeof(std::uint32_t));
        readback->Unmap(0, &untouched);
        return pixels;
    };
    const auto target_pixels = read_target(targets.front().Get());
    std::printf("x2w-mesh86-present target mode=%s mesh86=%016llx before-composition draw=%d pixel=%08x,%08x painted=%u\n",
                mode, key, skip ? 0 : 1, target_pixels[0], target_pixels[2],
                static_cast<unsigned>(std::count_if(target_pixels.begin(), target_pixels.end(),
                                                    [](std::uint32_t pixel) { return pixel != black; })));

    const auto presented = resource(device, target_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, &clear_value);
    const D3D12_DESCRIPTOR_HEAP_DESC presented_heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1,
                                                         D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ComPtr<ID3D12DescriptorHeap> presented_heap;
    check(device->CreateDescriptorHeap(&presented_heap_desc, IID_PPV_ARGS(&presented_heap)), "create presented target heap");
    const auto presented_rtv = presented_heap->GetCPUDescriptorHandleForHeapStart();
    device->CreateRenderTargetView(presented.Get(), nullptr, presented_rtv);
    x2w_startup::PlaneCompositor compositor;
    check(compositor.create(device, format, 1), "create plane compositor");
    const std::uint64_t resources[]{reinterpret_cast<std::uint64_t>(targets.front().Get())};
    x2w_startup::PlaneStep steps[1]{};
    const unsigned step_count = x2w_startup::composite_steps(resources, 1, steps, 1);
    ID3D12Resource* const surfaces[]{targets.front().Get()};
    {
        ComputeCommands composite(device, nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
        transition(composite.list.Get(), presented.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
        const UINT drawn = compositor.record(device, composite.list.Get(), presented_rtv, width, height, steps,
                                            step_count, surfaces);
        transition(composite.list.Get(), presented.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON);
        composite.submit_and_wait(device);
        check(drawn == 1 ? S_OK : E_FAIL, "composite the plane into the presented frame");
    }
    const auto presented_pixels = read_target(presented.Get());
    std::printf("x2w-mesh86-present presented mode=%s mesh86=%016llx draw=%d pixel=%08x,%08x painted=%u\n", mode, key,
                skip ? 0 : 1, presented_pixels[0], presented_pixels[2],
                static_cast<unsigned>(std::count_if(presented_pixels.begin(), presented_pixels.end(),
                                                    [](std::uint32_t pixel) { return pixel != black; })));

    // The selected draw paints the left half; the skipped-draw control and the refused profile leave the clear
    // colour in both frames. The right half stays clear in every case.
    const std::uint32_t left = skip || refused ? black : red;
    const std::uint32_t right = black;
    for (UINT y = 0; y < height; ++y) {
        for (UINT x = 0; x < width; ++x) {
            const auto wanted = x < width / 2 ? left : right;
            if (target_pixels[y * width + x] != wanted) {
                std::fprintf(stderr, "mesh86 present target (%u,%u): got %08x, expected %08x\n", x, y,
                             target_pixels[y * width + x], wanted);
                return 1;
            }
            if (presented_pixels[y * width + x] != wanted) {
                std::fprintf(stderr, "mesh86 present presented (%u,%u): got %08x, expected %08x\n", x, y,
                             presented_pixels[y * width + x], wanted);
                return 1;
            }
        }
    }
    std::printf("mesh86 present %s: target %08x presented %08x\n", mode, target_pixels[0], presented_pixels[0]);
    return 0;
}

bool mesh57_target_capture(ID3D12Device* device, ID3D12Device* guest, IUnknown* pipeline,
                           ID3D12RootSignature* root, ID3D12CommandSignature* signature,
                           const std::filesystem::path& cache, bool enabled)
{
    check(SetEnvironmentVariableA("X2W_MESH57_CAPTURE_STATE", enabled ? "1" : "0") ? S_OK : E_FAIL,
          "configure slot 57 state capture");
    const D3D12_RESOURCE_DESC color_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1,
        DXGI_FORMAT_R8G8B8A8_TYPELESS, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
    auto depth_desc = color_desc;
    depth_desc.Format = DXGI_FORMAT_R16_TYPELESS;
    depth_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    const auto color = resource(device, color_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    auto color_ms_desc = color_desc;
    color_ms_desc.SampleDesc = {4, 0};
    const auto color_ms = resource(device, color_ms_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    const auto depth = resource(device, depth_desc, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    const D3D12_DESCRIPTOR_HEAP_DESC rtv_heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4};
    const D3D12_DESCRIPTOR_HEAP_DESC dsv_heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2};
    ComPtr<ID3D12DescriptorHeap> rtv_heap, dsv_heap;
    check(guest->CreateDescriptorHeap(&rtv_heap_desc, IID_PPV_ARGS(&rtv_heap)), "create slot 57 RTV heap");
    check(guest->CreateDescriptorHeap(&dsv_heap_desc, IID_PPV_ARGS(&dsv_heap)), "create slot 57 DSV heap");
    using GetCpu = UINT64 (WINAPI*)(IUnknown*, void*);
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv0{slot<GetCpu>(rtv_heap.Get(), 9)(rtv_heap.Get(), nullptr)};
    const D3D12_CPU_DESCRIPTOR_HANDLE dsv0{slot<GetCpu>(dsv_heap.Get(), 9)(dsv_heap.Get(), nullptr)};
    const auto rtv_stride = device->GetDescriptorHandleIncrementSize(rtv_heap_desc.Type);
    const D3D12_CPU_DESCRIPTOR_HANDLE rtv1{rtv0.ptr + rtv_stride}, rtv2{rtv1.ptr + rtv_stride},
        rtv_ms{rtv2.ptr + rtv_stride};
    const D3D12_CPU_DESCRIPTOR_HANDLE dsv1{dsv0.ptr + device->GetDescriptorHandleIncrementSize(dsv_heap_desc.Type)};
    D3D12_RENDER_TARGET_VIEW_DESC rtv{};
    rtv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
    guest->CreateRenderTargetView(color.Get(), &rtv, rtv0);
    rtv.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    guest->CreateRenderTargetView(color.Get(), &rtv, rtv1);
    rtv.Format = DXGI_FORMAT_R8G8B8A8_UINT;
    guest->CreateRenderTargetView(color.Get(), &rtv, rtv2);
    D3D12_RENDER_TARGET_VIEW_DESC rtv_ms_desc{};
    rtv_ms_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtv_ms_desc.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
    guest->CreateRenderTargetView(color_ms.Get(), &rtv_ms_desc, rtv_ms);
    D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
    dsv.Format = DXGI_FORMAT_D16_UNORM;
    dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
    guest->CreateDepthStencilView(depth.Get(), &dsv, dsv0);
    dsv.Flags = D3D12_DSV_FLAG_READ_ONLY_DEPTH;
    guest->CreateDepthStencilView(depth.Get(), &dsv, dsv1);

    using Bind = void (WINAPI*)(IUnknown*, IUnknown*);
    using Targets = void (WINAPI*)(IUnknown*, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE*, BOOL,
                                  const D3D12_CPU_DESCRIPTOR_HANDLE*);
    using Execute = void (WINAPI*)(IUnknown*, IUnknown*, UINT, IUnknown*, UINT64, IUnknown*, UINT64);
    using Close = HRESULT (WINAPI*)(IUnknown*);
    PlacedBuffer arguments(device, guest, sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), D3D12_RESOURCE_FLAG_NONE);
    const auto observe_many = [&](IUnknown* list, UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* color_views,
                                  const D3D12_CPU_DESCRIPTOR_HANDLE* depth_view) {
        slot<Targets>(list, 50)(list, count, color_views, FALSE, depth_view);
        slot<Execute>(list, 61)(list, signature, 1, arguments.wrapped.Get(), 0, nullptr, 0);
    };
    const auto observe = [&](IUnknown* list, D3D12_CPU_DESCRIPTOR_HANDLE color_view,
                             const D3D12_CPU_DESCRIPTOR_HANDLE* depth_view) {
        observe_many(list, 1, &color_view, depth_view);
    };
    const auto compare = [&](const std::string& expected) {
        check(x2w_d3d12_fixture_wait_mesh57_targets(5000) ? S_OK : E_FAIL, "wait for slot 57 target sidecar");
        std::filesystem::path archive, sidecar;
        for (const auto& entry : std::filesystem::directory_iterator(cache)) {
            if (entry.path().extension() == ".s57") {
                if (!archive.empty()) return false;
                archive = entry.path();
            }
            if (entry.path().extension() == ".t57") {
                if (!sidecar.empty()) return false;
                sidecar = entry.path();
            }
        }
        if (!enabled) return archive.empty() && sidecar.empty();
        if (archive.empty() || archive.replace_extension(".t57") != sidecar) {
            std::fputs("slot 57 target sidecar does not match the creation archive\n", stderr);
            return false;
        }
        std::ifstream in(sidecar, std::ios::binary);
        const std::string found(std::istreambuf_iterator<char>(in), {});
        if (found == expected) return true;
        std::fprintf(stderr, "slot 57 target sidecar expected:\n%sactual:\n%s", expected.c_str(), found.c_str());
        return false;
    };
    ComPtr<ID3D12CommandAllocator> allocator, next_allocator;
    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
          "create slot 57 target allocator");
    auto list = begin_guest_list(guest, allocator.Get());
    slot<Bind>(list.Get(), 25)(list.Get(), pipeline);
    slot<Bind>(list.Get(), 34)(list.Get(), root);
    const std::string first = "targets 1 28 dsv 0 writable 0 samples 1 0\n";
    const std::string second = "targets 1 29 dsv 55 writable 1 samples 1 0\n";
    const std::string read_only = "targets 1 29 dsv 55 writable 0 samples 1 0\n";
    observe(list.Get(), rtv0, nullptr);
    observe(list.Get(), rtv0, nullptr);
    if (!compare(first)) return false;
    observe(list.Get(), rtv1, &dsv0);
    if (!compare(first + second)) return false;
    // Unresolved depth handle and sample-count mismatch must not record a tuple.
    const D3D12_CPU_DESCRIPTOR_HANDLE unresolved_dsv{0};
    observe(list.Get(), rtv2, &unresolved_dsv);
    observe(list.Get(), rtv_ms, &dsv0);
    if (!compare(first + second)) return false;
    // A derived slot-55 pipeline must not supply attachment tuples for the base slot-57 variant.
    using CreateDerived = HRESULT (WINAPI*)(IUnknown*, void*, UINT, const void*, const GUID*, void**);
    ComPtr<IUnknown> derived;
    check(slot<CreateDerived>(guest, 55)(guest, pipeline, 0, nullptr, &__uuidof(ID3D12PipelineState),
                                         reinterpret_cast<void**>(derived.GetAddressOf())),
          "create derived slot 55 pipeline");
    slot<Bind>(list.Get(), 25)(list.Get(), derived.Get());
    observe(list.Get(), rtv2, &dsv1);
    if (!compare(first + second)) return false;
    check(slot<Close>(list.Get(), 9)(list.Get()), "close first slot 57 target list");

    check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&next_allocator)),
          "create next slot 57 target allocator");
    auto next = begin_guest_list(guest, next_allocator.Get());
    slot<Bind>(next.Get(), 25)(next.Get(), pipeline);
    slot<Bind>(next.Get(), 34)(next.Get(), root);
    observe(next.Get(), rtv1, &dsv1);
    auto expected = first + second + read_only;
    if (!compare(expected)) return false;
    const D3D12_CPU_DESCRIPTOR_HANDLE pair_rtvs[]{rtv1, rtv0};
    observe_many(next.Get(), 2, pair_rtvs, nullptr);
    expected += "targets 2 29 28 dsv 0 writable 0 samples 1 0\n";
    if (!compare(expected)) return false;
    const struct {
        D3D12_CPU_DESCRIPTOR_HANDLE color;
        const D3D12_CPU_DESCRIPTOR_HANDLE* depth;
        const char* line;
    } remaining[]{
        {rtv0, &dsv0, "targets 1 28 dsv 55 writable 1 samples 1 0\n"},
        {rtv0, &dsv1, "targets 1 28 dsv 55 writable 0 samples 1 0\n"},
        {rtv2, nullptr, "targets 1 30 dsv 0 writable 0 samples 1 0\n"},
        {rtv2, &dsv0, "targets 1 30 dsv 55 writable 1 samples 1 0\n"},
    };
    for (const auto& extra : remaining) {
        observe(next.Get(), extra.color, extra.depth);
        expected += extra.line;
        if (!compare(expected)) return false;
    }
    observe(next.Get(), rtv2, &dsv1);
    if (!compare(expected + "overflow 1\n")) return false;
    observe(next.Get(), rtv0, nullptr);  // A retained tuple still deduplicates after saturation.
    observe(next.Get(), rtv2, &dsv1);   // The unretained bind adds another overflow observation.
    check(slot<Close>(next.Get(), 9)(next.Get()), "close second slot 57 target list");
    return compare(expected + "overflow 2\n");
}

int main(int argc, char** argv) try
{
    DrawKind kind = DrawKind::indexed;
    const bool lease_writer = argc == 3 && std::strcmp(argv[2], "mesh-lease-writer") == 0;
    const bool committed_root_probe = argc == 3 && std::strcmp(argv[2], "mesh86-committed-root-probe") == 0;
    const bool table_texture_probe = argc == 3 && std::strcmp(argv[2], "mesh86-table-texture-probe") == 0;
    const bool skip_argument_wait = argc == 3 && std::strcmp(argv[2], "mesh-xmem-arguments-skip-wait") == 0;
    const bool lease_arguments = skip_argument_wait || (argc == 3 && std::strcmp(argv[2], "mesh-xmem-arguments") == 0);
    if (lease_arguments) {
        check(SetEnvironmentVariableA("X2W_MESH_INDIRECT_XMEM", "1") ? S_OK : E_FAIL, "enable XMem mesh arguments");
        check(SetEnvironmentVariableA("X2W_TEST_MESH_XMEM_SKIP_WAIT", skip_argument_wait ? "1" : nullptr) ? S_OK : E_FAIL,
              "configure the XMem argument wait control");
    }
    wchar_t lease_xmem[MAX_PATH]{};
    const bool lease_fixture = GetEnvironmentVariableW(L"X2W_MESH86_FIXTURE_XMEM", lease_xmem, MAX_PATH) != 0;
    const bool dual_lease = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_DUAL", nullptr, 0) != 0;
    if (dual_lease) check(lease_fixture && !lease_arguments ? S_OK : E_FAIL, "configure combined mesh XMem fixture");
    const bool loose_root = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_LOOSE_ROOT", nullptr, 0) != 0;
    if (loose_root)
        check(lease_fixture && SetEnvironmentVariableA("X2W_MESH86_LOOSE_XMEM_SRV", "1") &&
            SetEnvironmentVariableA("X2W_MESH86_XMEM_SRV", nullptr) ? S_OK : E_FAIL, "enable loose XMem root SRV");
    else if (lease_fixture && !lease_arguments)
        check(SetEnvironmentVariableA("X2W_MESH86_XMEM_SRV", "1") ? S_OK : E_FAIL, "enable mesh XMem handoff");
    const bool derived_off = argc == 3 && std::strcmp(argv[2], "mesh-derived-off") == 0;
    const bool derived_bad = argc == 3 && std::strcmp(argv[2], "mesh-derived-bad") == 0;
    const bool derived_depth = argc == 3 && std::strcmp(argv[2], "mesh-derived-depth") == 0;
    const bool derived_reviewed = argc == 3 && std::strcmp(argv[2], "mesh-derived-reviewed") == 0;
    const bool derived_untranslated = argc == 3 && std::strcmp(argv[2], "mesh-derived-untranslated") == 0;
    const bool derived_dxc = argc == 3 && std::strcmp(argv[2], "mesh-derived-dxc") == 0;
    const bool derived_dxc_reviewed = argc == 3 && std::strcmp(argv[2], "mesh-derived-dxc-reviewed") == 0;
    const bool derived_root = argc == 3 && (std::strcmp(argv[2], "mesh-derived-root") == 0 ||
        std::strcmp(argv[2], "mesh-derived-root-unset") == 0 || std::strcmp(argv[2], "mesh-derived-root-table") == 0 ||
        std::strcmp(argv[2], "mesh-derived-root-zero") == 0 || std::strcmp(argv[2], "mesh-derived-root-sgpr") == 0 ||
        std::strcmp(argv[2], "mesh-derived-root-heap") == 0 || std::strcmp(argv[2], "mesh-derived-root-five") == 0);
    const bool derived_slot55 = argc == 3 && (std::strcmp(argv[2], "mesh-derived-slot55") == 0 ||
        std::strcmp(argv[2], "mesh-derived-slot55-mask") == 0 ||
        std::strcmp(argv[2], "mesh-derived-slot55-isolate") == 0 ||
        std::strcmp(argv[2], "mesh-derived-slot55-base") == 0);
    const bool derived_undeclared = argc == 3 && std::strcmp(argv[2], "mesh-derived-undeclared") == 0;
    const bool derived_wave32 = argc == 3 && std::strcmp(argv[2], "mesh-derived-wave32") == 0;
    const bool derived_mesh = derived_undeclared || derived_wave32 || derived_off || derived_bad || derived_depth || derived_reviewed || derived_untranslated ||
        derived_dxc || derived_dxc_reviewed || derived_root || derived_slot55 ||
        (argc == 3 && std::strcmp(argv[2], "mesh-derived") == 0);
    const bool console_mesh = argc == 3 && std::strcmp(argv[2], "mesh-console") == 0;
    const bool indexed_raw_mesh86 = argc == 4 && std::strcmp(argv[2], "mesh86-indexed-raw") == 0;
    const bool present_mesh = argc == 3 && std::strcmp(argv[2], "mesh86-present") == 0;
    const bool runtime_mesh57 = argc == 3 && std::strcmp(argv[2], "mesh57-runtime") == 0;
    const bool desktop_as = argc == 3 && std::strcmp(argv[2], "mesh-amplified") == 0;
    const bool copy_on = argc == 3 && std::strcmp(argv[2], "copy-provenance") == 0;
    const bool copy_off = argc == 3 && std::strcmp(argv[2], "copy-provenance-off") == 0;
    const bool refusal_census_control = argc == 3 && std::strcmp(argv[2], "translated-refusal-census-control") == 0;
    const bool refusal_census = refusal_census_control || (argc == 3 && std::strcmp(argv[2], "translated-refusal-census") == 0);
    const bool translated_targets = argc == 3 && std::strcmp(argv[2], "translated-targets") == 0;
    const bool fallback_enabled = argc == 3 && std::strcmp(argv[2], "missing-shader-fallback") == 0;
    const bool fallback_fixture = fallback_enabled ||
        (argc == 3 && std::strcmp(argv[2], "missing-shader-fallback-off") == 0);
    const bool other_refusal_census_control = argc == 3 && std::strcmp(argv[2], "indirect-other-refusal-census-control") == 0;
    const bool other_refusal_census = other_refusal_census_control || (argc == 3 && std::strcmp(argv[2], "indirect-other-refusal-census") == 0);
    const bool direct_draw_census = argc == 3 && std::strcmp(argv[2], "direct-draw-census") == 0;
    char bucket_name[64]{};
    bool bucket_control = false;
    const bool stream_key_case = argc == 3 && std::strcmp(argv[2], "mesh57-stream-key") == 0;
    const bool bucket_case = argc == 3 && std::strncmp(argv[2], "bucket-", 7) == 0;
    if (bucket_case) {
        const char* rest = argv[2] + 7;
        const std::size_t n = std::strlen(rest);
        constexpr std::size_t suffix_n = 8;
        if (n > suffix_n && std::memcmp(rest + n - suffix_n, "-control", suffix_n) == 0) {
            bucket_control = true;
            if (n - suffix_n >= sizeof(bucket_name)) return 2;
            std::memcpy(bucket_name, rest, n - suffix_n);
        } else {
            if (n >= sizeof(bucket_name)) return 2;
            std::memcpy(bucket_name, rest, n);
        }
    }
    const bool upload_index = argc == 3 && std::strcmp(argv[2], "translated-indexed-upload") == 0;
    const bool rect = argc == 3 && std::strcmp(argv[2], "translated-indexed-rect") == 0;
    const bool snapshot_index = argc == 3 && std::strcmp(argv[2], "translated-indexed-snapshot") == 0;
    const bool snapshot_argument = argc == 3 && std::strcmp(argv[2], "translated-argument-snapshot") == 0;
    const bool alias_disabled = argc == 3 && std::strcmp(argv[2], "translated-indexed-alias-off") == 0;
    const bool alias_index = alias_disabled || (argc == 3 && std::strcmp(argv[2], "translated-indexed-alias") == 0);
    const bool translated_indexed = alias_index || upload_index || snapshot_index || snapshot_argument || rect || (argc == 3 && std::strcmp(argv[2], "translated-indexed") == 0);
    const bool translated = copy_on || copy_off || refusal_census || other_refusal_census || translated_targets ||
        fallback_fixture || translated_indexed || (argc == 3 && std::strcmp(argv[2], "translated") == 0);
    // "count-control" is the negative control: it expects one forwarded call too many.
    const bool count_control = argc == 3 && std::strcmp(argv[2], "count-control") == 0;
    if ((translated && !translated_indexed) || (argc == 3 && std::strcmp(argv[2], "draw") == 0)) kind = DrawKind::vertices;
    else if (argc == 3 && std::strcmp(argv[2], "rect") == 0) kind = DrawKind::rect;
    else if (lease_arguments || console_mesh || present_mesh || desktop_as || runtime_mesh57 ||
             indexed_raw_mesh86 || derived_mesh ||
             (argc == 3 && std::strcmp(argv[2], "mesh") == 0))
        kind = DrawKind::mesh;
    else if (rect) kind = DrawKind::indexed_rect;
    else if (argc != 2 && !count_control && !translated_indexed && !lease_writer && !derived_mesh && !bucket_case && !stream_key_case &&
             !committed_root_probe && !table_texture_probe && !direct_draw_census)
        return 2;
    const bool indexed = kind == DrawKind::indexed || kind == DrawKind::indexed_rect;
    const bool mesh = kind == DrawKind::mesh;
    const bool fixed_create_fixture = mesh && GetEnvironmentVariableA("X2W_FIXED_MESH_CREATE_FIXTURE", nullptr, 0);
    const bool warp = std::strcmp(argv[1], "warp") == 0;
    if (!warp && std::strcmp(argv[1], "hardware") != 0) return 2;
    // #3899b: the missing-resource argument case needs a wrapper whose desktop object the retire switch released.
    // The shim caches that switch at its first read, so it is set here, before any device exists.
    if (snapshot_argument) check(SetEnvironmentVariableA("X2W_D3D12_RELEASE_RETIRED", "1") ? S_OK : E_FAIL,
        "enable the retire switch for the argument snapshot fixture");
    ComPtr<ID3D12Debug> debug;
    const HRESULT debug_hr = D3D12GetDebugInterface(IID_PPV_ARGS(&debug));
    if (debug_hr != DXGI_ERROR_SDK_COMPONENT_MISSING) check(debug_hr, "get debug layer");
    if (debug) debug->EnableDebugLayer();
    ComPtr<IDXGIFactory6> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "create DXGI factory");
    ComPtr<IDXGIAdapter1> adapter;
    if (warp) {
        check(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)), "find WARP");
    } else {
        for (UINT index = 0;; ++index) {
            const HRESULT hr = factory->EnumAdapters1(index, adapter.ReleaseAndGetAddressOf());
            if (hr == DXGI_ERROR_NOT_FOUND) {
                std::puts("indirect graphics capability skip: no compatible physical adapter");
                return 77;
            }
            check(hr, "enumerate physical adapters");
            DXGI_ADAPTER_DESC1 desc{};
            check(adapter->GetDesc1(&desc), "get physical adapter description");
            const bool basic_render_driver = desc.VendorId == 0x1414 && desc.DeviceId == 0x008c;
            if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || basic_render_driver) continue;
            ComPtr<ID3D12Device> probe;
            if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&probe))) &&
                (!mesh || fixed_create_fixture || supports_mesh(probe.Get()))) break;
        }
    }
    wchar_t directory[MAX_PATH];
    if (!GetTempPathW(MAX_PATH, directory)) return 4;
    const std::wstring log_path = std::wstring(directory) + L"x2w_indirect_counts_" + std::to_wstring(GetCurrentProcessId()) + L".log";
    if (indexed || lease_arguments || dual_lease || loose_root || refusal_census || other_refusal_census || runtime_mesh57) {
        DeleteFileW(log_path.c_str());
        SetEnvironmentVariableW(L"X2W_TRAP_LOG", log_path.c_str());
        SetEnvironmentVariableA("X2W_PRESENT_SIGNATURE_EVERY", "0");
    }
    DXGI_ADAPTER_DESC1 desc{};
    check(adapter->GetDesc1(&desc), "get selected adapter description");
    std::printf("adapter: %ls, debug layer %s\n", desc.Description, debug ? "enabled" : "unavailable");
    LARGE_INTEGER driver{};
    if (SUCCEEDED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver)))
        std::printf("driver: %u.%u.%u.%u\n", HIWORD(driver.HighPart), LOWORD(driver.HighPart),
                    HIWORD(driver.LowPart), LOWORD(driver.LowPart));

    ComPtr<ID3D12Device> device, guest;
    check(D3D12XboxCreateDevice(adapter.Get(), nullptr, IID_PPV_ARGS(&device)), "create desktop device through d3d12_xs");
    if (mesh && !fixed_create_fixture && !supports_mesh(device.Get())) {
        std::puts("indirect mesh capability skip: mesh shaders unavailable");
        return 77;
    }
    check(SetEnvironmentVariableA("X2W_D3D12_PERMISSIVE", "1") ? S_OK : HRESULT_FROM_WIN32(GetLastError()), "enable guest");
    check(SetEnvironmentVariableA("X2W_D3D12_LIST_NOOP", "1") ? S_OK : HRESULT_FROM_WIN32(GetLastError()), "enable guest list");
    check(SetEnvironmentVariableA("X2W_D3D12_RENDER", "1") ? S_OK : HRESULT_FROM_WIN32(GetLastError()), "enable recording");
    const std::array<unsigned char, 64> parameters{};
    check(D3D12XboxCreateDevice(adapter.Get(), parameters.data(), IID_PPV_ARGS(&guest)), "create guest device");
    if (direct_draw_census) {
        ComPtr<ID3D12CommandAllocator> allocator;
        check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
              "create direct-draw census allocator");
        ComPtr<IUnknown> list = begin_guest_list(guest.Get(), allocator.Get());
        using Draw = void (WINAPI*)(IUnknown*, UINT, UINT, UINT, UINT);
        slot<Draw>(list.Get(), 12)(list.Get(), 3, 1, 0, 0);

        const std::size_t needed = x2w_d3d12_census_report(nullptr, 0);
        std::string report(needed + 1, '\0');
        x2w_d3d12_census_report(report.data(), report.size());
        report.resize(std::strlen(report.c_str()));
        const char* wanted = "x2w-d3d12 direct-draw refusal 1: key=0000000000000000 "
                             "reason=no_pipeline_bound calls=1 first_seen_frame=0";
        if (report.find("x2w-d3d12 direct-draw refusals: total 1;") == std::string::npos ||
            report.find(wanted) == std::string::npos) {
            std::fprintf(stderr, "direct-draw census did not record its named refusal\n%s\n", report.c_str());
            return 1;
        }
        std::fputs(report.c_str(), stdout);
        std::fputc('\n', stdout);
        return 0;
    }
    if (bucket_case) return run_bucket_refusal_case(device.Get(), guest.Get(), bucket_name, bucket_control);
    if (stream_key_case) return run_mesh57_stream_key(device.Get(), guest.Get());
    if (fixed_create_fixture) return fixed_mesh_create_contract(guest.Get()) ? 0 : 1;
    if (table_texture_probe) {
        // A 2D table load in a guest mesh shader lowers to Texture2D<float4> and textureLoad.f32 (#3712). The
        // same table slot may hold a float or an integer view of one typeless texture; the slot 86 binder must
        // bind the UNORM record and refuse the UINT and SINT records before the draw. The stencil plane of a
        // depth-stencil texture is an integer view as well; its depth plane is a float view.
        using Probe = int (WINAPI*)(const unsigned*, const char**);
        const auto probe = reinterpret_cast<Probe>(GetProcAddress(GetModuleHandleW(L"d3d12_xs.dll"),
                                                                  "x2w_mesh86_table_texture_probe"));
        if (!probe) {
            std::puts("mesh86 table texture probe capability skip: built without X2W_NATIVE_SHADERS");
            return 77;
        }
        using Create = HRESULT (WINAPI*)(IUnknown*, const D3D12_HEAP_PROPERTIES*, UINT, const D3D12_RESOURCE_DESC*,
            UINT, const void*, void*, UINT, const void*, REFIID, void**);
        using View = void (WINAPI*)(IUnknown*, IUnknown*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, UINT64);
        using Handle = UINT64 (WINAPI*)(IUnknown*);
        const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT};
        const D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 2, 2, 1, 1, DXGI_FORMAT_R8G8B8A8_TYPELESS,
            {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
        ComPtr<ID3D12Resource> texture;
        check(slot<Create>(guest.Get(), 127)(guest.Get(), &props, 0, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, nullptr,
              0, nullptr, IID_PPV_ARGS(&texture)), "create typeless table texture");
        const auto depth_texture = [&](DXGI_FORMAT format, const char* label) {
            const D3D12_RESOURCE_DESC stencil_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 2, 2, 1, 1, format, {1, 0},
                D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL};
            ComPtr<ID3D12Resource> resource;
            check(slot<Create>(guest.Get(), 127)(guest.Get(), &props, 0, &stencil_desc, D3D12_RESOURCE_STATE_COMMON,
                  nullptr, nullptr, 0, nullptr, IID_PPV_ARGS(&resource)), label);
            return resource;
        };
        const auto depth24 = depth_texture(DXGI_FORMAT_R24G8_TYPELESS, "create D24S8 table texture");
        const auto depth32 = depth_texture(DXGI_FORMAT_R32G8X24_TYPELESS, "create D32S8 table texture");
        // Guest views written into a guest heap hold the 32-byte table records the title copies into its tables.
        const UINT step = guest->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        check(step >= 32 ? S_OK : E_FAIL, "guest descriptor step holds a 32-byte record");
        const D3D12_DESCRIPTOR_HEAP_DESC heap_desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        ComPtr<ID3D12DescriptorHeap> heap;
        check(guest->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)), "create guest table heap");
        const UINT64 base = slot<Handle>(heap.Get(), 9)(heap.Get());
        const auto record = [&](UINT index, DXGI_FORMAT format, D3D12_SRV_DIMENSION dimension,
                                ID3D12Resource* resource = nullptr, UINT plane = 0) {
            D3D12_SHADER_RESOURCE_VIEW_DESC view{format, dimension, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            view.Texture2D.MipLevels = 1;
            view.Texture2D.PlaneSlice = plane;
            if (dimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY) view.Texture2DArray.ArraySize = 1;
            slot<View>(guest.Get(), 18)(guest.Get(), resource ? resource : texture.Get(), &view, base + index * step);
            return reinterpret_cast<const unsigned*>(base + index * step);
        };
        const auto expect = [&](const unsigned* words, int bound, const char* reason, const char* label) {
            const char* why = nullptr;
            const int result = probe(words, &why);
            const bool ok = result == bound && (reason ? why && std::strcmp(why, reason) == 0 : !why);
            std::printf("%s: %s (%s)\n", label, result ? "bound" : "refused", why ? why : "no refusal");
            check(ok ? S_OK : E_FAIL, label);
        };
        const unsigned none[8]{};
        constexpr auto integer = "native Mesh86 material texture has an integer format";
        expect(record(0, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_SRV_DIMENSION_TEXTURE2D), 1, nullptr, "UNORM view is bound");
        expect(record(1, DXGI_FORMAT_R8G8B8A8_UINT, D3D12_SRV_DIMENSION_TEXTURE2D), 0, integer, "UINT view is refused");
        expect(record(2, DXGI_FORMAT_R8G8B8A8_SINT, D3D12_SRV_DIMENSION_TEXTURE2D), 0, integer, "SINT view is refused");
        expect(record(3, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_SRV_DIMENSION_TEXTURE2DARRAY), 0,
               "native Mesh86 material texture does not resolve to the expected SRV", "2D array view is refused");
        expect(record(4, DXGI_FORMAT_X24_TYPELESS_G8_UINT, D3D12_SRV_DIMENSION_TEXTURE2D, depth24.Get(), 1), 0, integer,
               "D24S8 stencil plane view is refused");
        expect(record(5, DXGI_FORMAT_X32_TYPELESS_G8X24_UINT, D3D12_SRV_DIMENSION_TEXTURE2D, depth32.Get(), 1), 0,
               integer, "D32S8 stencil plane view is refused");
        expect(record(6, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, D3D12_SRV_DIMENSION_TEXTURE2D, depth24.Get()), 1, nullptr,
               "D24S8 depth plane view is bound");
        expect(none, 1, nullptr, "empty record binds a typed null");
        return 0;
    }
    if (committed_root_probe) {
        ComPtr<ID3D12CommandAllocator> allocator;
        check(guest->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
              "create committed root probe allocator");
        ComPtr<IUnknown> list = begin_guest_list(guest.Get(), allocator.Get());
        PlacedBuffer buffer(device.Get(), guest.Get(), 256, D3D12_RESOURCE_FLAG_NONE);
        const UINT64 address = reinterpret_cast<UINT64>(buffer.address);
        using Probe = int (WINAPI*)(void*, unsigned long long, unsigned, void**, unsigned long long*);
        const auto probe = reinterpret_cast<Probe>(GetProcAddress(GetModuleHandleW(L"d3d12_xs.dll"),
                                                                  "x2w_mesh86_committed_root_probe"));
        check(probe ? S_OK : E_FAIL, "load committed root probe");
        void* resource = nullptr;
        unsigned long long offset = 0;
        check(probe(list.Get(), address, sizeof(UINT), &resource, &offset) == 1 ? S_OK : E_FAIL,
              "resolve committed root SRV");
        check(resource == buffer.native.Get() && offset == 0 ? S_OK : E_FAIL,
              "committed root SRV maps to its backing");
        check(probe(list.Get(), address + 2, sizeof(UINT), &resource, &offset) == 0 ? S_OK : E_FAIL,
              "reject misaligned committed root SRV");
        check(probe(list.Get(), address + 256, sizeof(UINT), &resource, &offset) == 0 ? S_OK : E_FAIL,
              "reject out-of-range committed root SRV");
        const std::unique_ptr<void, FreeMemory> unrelated(
            VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        check(unrelated && probe(list.Get(), reinterpret_cast<UINT64>(unrelated.get()), sizeof(UINT), &resource, &offset) == 0
              ? S_OK : E_FAIL, "reject untracked committed root SRV");
        return 0;
    }
    ComPtr<ID3D12InfoQueue> info;
    if (debug) check(device.As(&info), "get debug message queue");
    if ((lease_fixture || lease_arguments) && !supports_lease_heap(device.Get())) {
        std::puts("mesh XMem capability skip: existing heaps unavailable");
        return 77;
    }
    if (lease_writer) {
        if (!lease_fixture) return 2;
        MeshLeaseWriter source(device.Get(), guest.Get(), lease_xmem);
        source.start();
        source.finish();
        source.free_original();
        source.check_retirement("completed writer releases the first XMem slot");
        check_lease_debug(info.Get());
        return 0;
    }
    if (present_mesh) {
        wchar_t directory[MAX_PATH]{};
        const DWORD size = GetEnvironmentVariableW(L"X2W_MESH86_FIXTURE_DIR", directory, MAX_PATH);
        check(size && size < MAX_PATH ? S_OK : E_FAIL, "get mesh86 present fixture directory");
        return mesh86_present_fixture(device.Get(), guest.Get(), directory);
    }
    const D3D12_ROOT_PARAMETER uav{D3D12_ROOT_PARAMETER_TYPE_UAV, {}, D3D12_SHADER_VISIBILITY_ALL};
    const D3D12_ROOT_SIGNATURE_DESC writer_desc{1, &uav, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    const auto root_flags = mesh ? D3D12_ROOT_SIGNATURE_FLAG_NONE : D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    const D3D12_ROOT_SIGNATURE_DESC graphics_desc{0, nullptr, 0, nullptr, root_flags};
    const auto writer = create_root(device.Get(), writer_desc);
    if (runtime_mesh57) {
        wchar_t directory[MAX_PATH]{};
        const DWORD size = GetEnvironmentVariableW(L"X2W_TEST_MESH57_EXCHANGE", directory, MAX_PATH);
        check(size && size < MAX_PATH ? S_OK : E_FAIL, "get slot 57 fixture directory");
        const bool ok = run_mesh57_runtime(device.Get(), guest.Get(), writer.Get(), directory, log_path);
        check_lease_debug(info.Get(), "size doesn't match specified size");
        return ok ? 0 : 1;
    }
    if (mesh && GetEnvironmentVariableA("X2W_TEST_NATIVE_MESH57", nullptr, 0))
        return native_fixed_mesh_fixture(device.Get(), guest.Get(), writer.Get(), log_path, warp);
    if (derived_mesh)
        return derived_mesh_fixture(device.Get(), guest.Get(), writer.Get(), argv[2]);
    wchar_t mesh86_dir[MAX_PATH]{};
    if (mesh && GetEnvironmentVariableW(L"X2W_MESH86_FIXTURE_DIR", mesh86_dir, MAX_PATH)) {
        const bool depth_only = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_DEPTH", nullptr, 0) != 0;
        // The PS-less SRV fixture has no pixel stage and proves its root SRV from the mesh stage.
        const bool psless_srv = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_PSLESS_SRV", nullptr, 0) != 0;
        const bool no_pixel = depth_only || psless_srv;
        char depth_mode[16]{};
        const bool depth_pixel = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_DEPTH_PIXEL", depth_mode, sizeof(depth_mode)) != 0;
        auto depth = no_pixel ? StreamDepth::writable : StreamDepth::none;
        if (std::strcmp(depth_mode, "no-dsv") == 0) depth = StreamDepth::none;
        if (std::strcmp(depth_mode, "read-only") == 0) depth = StreamDepth::read_only;
        const auto input = std::filesystem::path(mesh86_dir);
        const auto read_stage = [&](const char* name) {
            std::ifstream file(input / name, std::ios::binary);
            check(file ? S_OK : E_FAIL, name);
            return std::vector<char>(std::istreambuf_iterator<char>(file), {});
        };
        const auto ms = read_stage("source.ms.dxbc");
        const auto ps = no_pixel && !depth_pixel ? std::vector<char>{} : read_stage("source.ps.dxbc");
        if (indexed_raw_mesh86) {
            const std::string_view scenario{argv[3]};
            Mesh86IndexedRawDraw table;
            table.native_descriptor = scenario == "native" || scenario == "unbacked";
            table.unbacked_pixel = scenario == "unbacked";
            if (scenario == "mesh-stride") table.mesh_stride = 24;
            else if (scenario == "pixel-stride") table.pixel_stride = 24;
            else if (scenario == "raw") table.pixel_stride = 0;
            else if (!table.native_descriptor && scenario != "token") return 2;
            const bool accepted = scenario == "native" || scenario == "token";
            const D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
            D3D12_ROOT_PARAMETER tables[2]{};
            for (auto& parameter : tables) {
                parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameter.DescriptorTable = {1, &range};
            }
            tables[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
            tables[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            const auto root = create_root(guest.Get(), {2, tables, 0, nullptr,
                D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED});
            const auto pipeline = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, true>(guest.Get(), root.Get(),
                {ms.data(), ms.size()}, {ps.data(), ps.size()});
            check(native_object<ID3D12PipelineState>(device.Get(), guest.Get(), pipeline.Get(), true) ? S_OK : E_FAIL,
                  "create native Mesh86 indexed raw pipeline");
            const D3D12_INDIRECT_ARGUMENT_DESC argument{D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH};
            const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &argument, 0};
            ComPtr<ID3D12CommandSignature> signature;
            check(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)),
                  "create indexed raw mesh signature");
            const auto work = writer_pipeline(device.Get(), writer.Get(), "write_one_mesh_group");
            const bool ok = run(device.Get(), guest.Get(), writer.Get(), work.Get(), root.Get(), pipeline.Get(), signature.Get(),
                DrawKind::mesh, false, accepted ? Refusal::none : Refusal::mesh_pending, argv[3], nullptr, false, nullptr,
                false, false, 1, false, false, nullptr, nullptr, false, 0, nullptr, nullptr, &table);
            check_lease_debug(info.Get());
            return ok ? 0 : 1;
        }
        D3D12_ROOT_PARAMETER parameter{};
        parameter.ParameterType = (lease_fixture || psless_srv) ? D3D12_ROOT_PARAMETER_TYPE_SRV :
                                                                 D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameter.ShaderVisibility = (lease_fixture || psless_srv) ? D3D12_SHADER_VISIBILITY_MESH : D3D12_SHADER_VISIBILITY_ALL;
        if (!lease_fixture && !psless_srv) parameter.Constants = {0, 0, 2};
        const bool heap_window = !lease_fixture && GetEnvironmentVariableA("X2W_MESH86_FIXTURE_HEAP", nullptr, 0) != 0;
        const bool texture_map = heap_window && GetEnvironmentVariableA("X2W_MESH86_FIXTURE_TEXTURE_MAP", nullptr, 0) != 0;
        // Extend the root with an SRV table and a root SRV that the published stages never reference.
        const bool heap_wide = heap_window && GetEnvironmentVariableA("X2W_MESH86_FIXTURE_HEAP_WIDE", nullptr, 0) != 0;
        const bool extra_parameters = heap_wide || (!lease_fixture &&
            GetEnvironmentVariableA("X2W_MESH86_FIXTURE_CONSTANTS_WIDE", nullptr, 0) != 0);
        const D3D12_DESCRIPTOR_RANGE unused_range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 1, 0};
        D3D12_ROOT_PARAMETER parameters[3]{parameter};
        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameters[1].DescriptorTable = {1, &unused_range};
        parameters[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[2].Descriptor = {4, 3};
        const auto heap_flags = heap_wide ? D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
                                                D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                                          : D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        const D3D12_ROOT_SIGNATURE_DESC root_desc{extra_parameters ? 3u : 1u, parameters, 0, nullptr,
            heap_window ? heap_flags : D3D12_ROOT_SIGNATURE_FLAG_NONE};
        const auto root = create_root(guest.Get(), root_desc);
        D3D12_INDIRECT_ARGUMENT_DESC argument{};
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
        const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &argument, 0};
        ComPtr<ID3D12CommandSignature> signature;
        check(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)), "create cached mesh signature");
        const D3D12_SHADER_BYTECODE ms_code{ms.data(), ms.size()};
        const D3D12_SHADER_BYTECODE ps_code{ps.empty() ? nullptr : ps.data(), ps.size()};
        const auto pso = lease_fixture
            ? guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS>(guest.Get(), root.Get(), ms_code, ps_code, {}, 1, depth)
            : guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, true>(guest.Get(), root.Get(), ms_code, ps_code, {},
                                                                         no_pixel ? 0 : 3, depth);
        if (GetEnvironmentVariableA("X2W_MESH86_FIXTURE_CREATE_ONLY", nullptr, 0)) {
            // The translation bridge test runs this fixture once before and once after its request is published.
            const bool native = bool(native_object<ID3D12PipelineState>(device.Get(), guest.Get(), pso.Get(), true));
            const bool ready = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_READY", nullptr, 0) != 0;
            if (native != ready) {
                std::fprintf(stderr, "slot 86 create-only: native PSO %d, expected %d\n", native, ready);
                return 1;
            }
            return 0;
        }
        if (dual_lease) {
            const bool init_only = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_INIT_ONLY", nullptr, 0) != 0;
            const auto initialize = writer_pipeline(device.Get(), writer.Get(), "initialize_mesh_record");
            ComPtr<ID3D12PipelineState> append;
            if (!init_only) append = writer_pipeline(device.Get(), writer.Get(), "append_mesh_groups");
            return check_mesh_dual_xmem(device.Get(), guest.Get(), lease_xmem, info.Get(), log_path,
                                        writer.Get(), initialize.Get(), append.Get(), root.Get(), pso.Get(), signature.Get()) ? 0 : 1;
        }
        const auto work = writer_pipeline(device.Get(), writer.Get(), "write_one_mesh_group");
        if (loose_root) {
            const bool ready = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_READY", nullptr, 0) != 0;
            MeshLeaseWriter source(device.Get(), guest.Get(), lease_xmem, nullptr, nullptr, nullptr, nullptr, true);
            const auto queue = source.create_queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
            const auto verify = [&](const MeshLeaseDraw& draw, const char* label) {
                return run(device.Get(), guest.Get(), writer.Get(), work.Get(), root.Get(), pso.Get(), signature.Get(),
                    DrawKind::mesh, false, Refusal::none, label, nullptr, false, nullptr, false, false, 1, false, false,
                    &draw);
            };
            if (!ready) {
                const bool ok = verify({source.address(), queue.Get(), black}, "loose mesh requires shader proof");
                source.free_original();
                return ok ? 0 : 1;
            }
            if (!verify({source.address(), queue.Get(), green}, "loose mesh reads ordinary XMem root SRV") ||
                !verify({source.address() + 4, queue.Get(), black}, "loose mesh refuses misaligned root") ||
                !verify({source.address() + 2 * MeshLeaseWriter::page, queue.Get(), black}, "loose mesh refuses unmapped page"))
                return 1;
            const std::unique_ptr<void, FreeMemory> unrelated(
                VirtualAlloc(nullptr, MeshLeaseWriter::page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            if (!unrelated || !verify({reinterpret_cast<UINT64>(unrelated.get()), queue.Get(), black},
                "loose mesh refuses readable untracked memory")) return 1;
            const auto registered_desc = D3D12_RESOURCE_DESC{D3D12_RESOURCE_DIMENSION_BUFFER, 0, MeshLeaseWriter::page,
                1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
            using Place = HRESULT (WINAPI*)(IUnknown*, void*, const D3D12_RESOURCE_DESC*, UINT, const void*, REFIID, void**);
            ComPtr<IUnknown> placed;
            check(slot<Place>(guest.Get(), 133)(guest.Get(), source.cpu, &registered_desc, D3D12_RESOURCE_STATE_COMMON,
                nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(placed.GetAddressOf())), "register overlapping buffer");
            if (!verify({source.address(), queue.Get(), black}, "loose mesh refuses registered resource without a publisher")) return 1;
            placed.Reset();

            MeshLeaseDraw late{source.address(), queue.Get(), red};
            late.before_submit = [&] { std::memcpy(source.cpu + source.record_offset, &red, sizeof(red)); };
            if (!verify(late, "loose mesh sees a CPU write after Close")) return 1;
            // The queue rejects the entire stale recording, so use already
            // initialized external DispatchMesh arguments for this control.
            PlacedBuffer args(device.Get(), guest.Get(), sizeof(MeshLeaseWriter::old_groups), D3D12_RESOURCE_FLAG_NONE);
            const auto upload = make_buffer(device.Get(), sizeof(MeshLeaseWriter::old_groups), D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ);
            const D3D12_RANGE empty{};
            void* memory{};
            check(upload->Map(0, &empty, &memory), "map loose-root dispatch arguments");
            std::memcpy(memory, MeshLeaseWriter::old_groups.data(), sizeof(MeshLeaseWriter::old_groups));
            upload->Unmap(0, nullptr);
            ComputeCommands seed(device.Get(), nullptr, D3D12_COMMAND_LIST_TYPE_DIRECT);
            seed.list->CopyBufferRegion(args.native.Get(), 0, upload.Get(), 0, sizeof(MeshLeaseWriter::old_groups));
            seed.submit_and_wait(device.Get());
            MeshLeaseDraw remap{source.address(), queue.Get(), black};
            remap.argument = args.wrapped.Get();
            remap.before_submit = [&] { source.replace_loose_page(); };
            if (!verify(remap, "loose mesh refuses a remapped page on submit") ||
                !verify({source.address(), queue.Get(), green}, "new loose mesh recording reads replacement page")) return 1;
            source.free_original();
            check_lease_debug(info.Get());

            std::ifstream log{std::filesystem::path(log_path)};
            const std::string lines{std::istreambuf_iterator<char>(log), {}};
            log.close();
            DeleteFileW(log_path.c_str());
            check(lines.find("mesh XMem loose root bind") != std::string::npos &&
                  lines.find("mesh XMem submit refused: writer or live page identity changed") != std::string::npos &&
                  lines.find("mesh XMem loose root SRV has no usable single-page lease") != std::string::npos &&
                  lines.find("mesh XMem read address is missing or misaligned") != std::string::npos ? S_OK : E_FAIL,
                  "observe loose binding, stale submission and invalid range refusals");
            return 0;
        }
        if (lease_fixture) {
            MeshLeaseWriter source(device.Get(), guest.Get(), lease_xmem);
            const auto queue = source.create_queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
            const auto verify = [&](const MeshLeaseDraw& draw, const char* label) {
                return run(device.Get(), guest.Get(), writer.Get(), work.Get(), root.Get(), pso.Get(), signature.Get(),
                           DrawKind::mesh, false, Refusal::none, label, nullptr, false, nullptr, false, false, 1, false, false,
                           &draw);
            };
            const MeshLeaseDraw no_writer{source.address(), queue.Get(), black};
            if (!verify(no_writer, "mesh lease missing writer or proof")) return 1;
            if (GetEnvironmentVariableA("X2W_MESH86_FIXTURE_REJECT_MARKER", nullptr, 0)) {
                source.start();
                source.finish();
                return verify(no_writer, "mesh lease rejects invalid marker even with a writer") ? 0 : 1;
            }
            if (!GetEnvironmentVariableA("X2W_MESH86_FIXTURE_READY", nullptr, 0)) return 0;
            source.start();
            const MeshLeaseDraw wrong_page{source.address() + MeshLeaseWriter::page, queue.Get(), black};
            if (!verify(wrong_page, "mesh lease different page refused")) return 1;
            const MeshLeaseDraw wrong_offset{source.address() + 16, queue.Get(), black};
            if (!verify(wrong_offset, "mesh lease same-page byte range refused")) return 1;
            const bool skip_wait = GetEnvironmentVariableA("X2W_TEST_MESH_XMEM_SKIP_WAIT", nullptr, 0) != 0;
            MeshLeaseDraw ordered{source.address(), queue.Get(), skip_wait ? green : red};
            if (!skip_wait) ordered.queued = [&](ID3D12Fence* done) { source.open_after_wait_probe(done); };
            if (!verify(ordered, skip_wait ? "mesh control reads stale bytes" : "mesh reads the published XMem write")) return 1;
            source.finish();
            if (!skip_wait) {
                const auto consumer_gate = source.create_fence();
                struct ReleaseGate {
                    ID3D12Fence* gate;
                    ~ReleaseGate() { gate->Signal(1); }
                } release{consumer_gate.Get()};
                auto native = native_object<ID3D12CommandQueue>(device.Get(), guest.Get(), queue.Get());
                check(native->Wait(consumer_gate.Get(), 1), "hold leased consumer before draw");
                MeshLeaseDraw pinned{source.address(), queue.Get(), red, true};
                pinned.queued = [&](ID3D12Fence*) {
                    source.free_original();
                    check(source.allocate_probe(2) != source.published_page ? S_OK : E_FAIL,
                          "in-flight mesh consumer pins the original slot");
                    check(consumer_gate->Signal(1), "release the mesh consumer");
                };
                if (!verify(pinned, "submitted mesh still reads the leased page after unmapping")) return 1;
                source.check_retirement("mesh completion returns the original slot to XMem");
            } else {
                source.free_original();
            }
            check_lease_debug(info.Get());
            return 0;
        }
        const auto verify = [&](Refusal control, const char* label) {
            return run(device.Get(), guest.Get(), writer.Get(), work.Get(), root.Get(), pso.Get(), signature.Get(),
                       DrawKind::mesh, false, control, label, nullptr, false, nullptr, false, false,
                       no_pixel ? 0 : 3, no_pixel, false, nullptr, nullptr, depth_pixel, 0, nullptr, nullptr,
                       nullptr, Mesh57Input::ordinary, false, psless_srv);
        };
        const bool ready = GetEnvironmentVariableA("X2W_MESH86_FIXTURE_READY", nullptr, 0) != 0;
        if (heap_window) {
            // Without a published heap-buffer marker the heap-indexed root keeps its creation refusal.
            if (!ready) return verify(Refusal::mesh_pending, "heap-indexed mesh without a heap-buffer window") ? 0 : 1;
            const auto draw = [&](Mesh86Heap variant, std::uint32_t expected, const char* label) {
                const Mesh86HeapDraw heap{variant, expected};
                return run(device.Get(), guest.Get(), writer.Get(), work.Get(), root.Get(), pso.Get(), signature.Get(),
                           DrawKind::mesh, false, Refusal::none, label, nullptr, false, nullptr, false, false, 3, false,
                           false, nullptr, nullptr, false, 0, nullptr, &heap);
            };
            if (texture_map) {
                if (!native_object<ID3D12PipelineState>(device.Get(), guest.Get(), pso.Get(), true)) {
                    std::fprintf(stderr, "Texture1D map did not create a desktop PSO\n");
                    return 1;
                }
                return draw(Mesh86Heap::texture1d, red, "Mesh86 Texture1D map reads the recorded SRV") &&
                    draw(Mesh86Heap::texture1d_address, red, "Mesh86 Texture1D map reads the address-backed SRV") &&
                    draw(Mesh86Heap::texture1d_empty, green, "Mesh86 Texture1D map reads typed null for an empty slot") ? 0 : 1;
            }
            constexpr std::uint32_t yellow = 0xff00ffff, blue = 0xffff0000;
            // startup_indirect_mesh_cache_check.py also checks the bound and null slot log rows.
            const bool ok = draw(Mesh86Heap::views, yellow, "heap window reads two GPU-selected typed buffers") &&
                draw(Mesh86Heap::swapped, blue, "heap window follows swapped descriptors") &&
                draw(Mesh86Heap::empty_second, red, "heap window binds an empty slot as null") &&
                draw(Mesh86Heap::raw_second, red, "heap window binds a raw buffer slot as null") &&
                draw(Mesh86Heap::uint_second, red, "heap window binds a uint view as null for an f32 window");
            return ok ? 0 : 1;
        }
        const bool invalid_depth_pixel = depth_pixel && depth != StreamDepth::writable;
        if (depth_pixel) {
            const bool native = bool(native_object<ID3D12PipelineState>(device.Get(), guest.Get(), pso.Get(), true));
            if (native != (ready && !invalid_depth_pixel)) {
                std::fprintf(stderr, "depth-only pixel mode %s: unexpected native PSO presence %d\n", depth_mode, native);
                return 1;
            }
        }
        const bool ok = psless_srv ? verify(Refusal::none, "PS-less root SRV") :
            !ready || invalid_depth_pixel
            ? verify(Refusal::mesh_pending, invalid_depth_pixel ? depth_mode : "unavailable cached mesh")
            : verify(Refusal::none, depth_pixel ? "cached mesh depth-only pixel stage" :
                depth_only ? "cached mesh depth-only" : "cached translated mesh with three attachments") &&
              verify(Refusal::incomplete_mesh_constants, "cached mesh incomplete root constants") &&
              verify(Refusal::mesh_attachment_count, "cached mesh missing attachment");
        if (depth_pixel) check_lease_debug(info.Get());
        return ok ? 0 : 1;
    }
    if (mesh && GetEnvironmentVariableA("X2W_MESH_REQUEST_FIXTURE", nullptr, 0)) {
        char target_mode[2]{};
        const bool target_fixture = GetEnvironmentVariableA("X2W_TEST_MESH57_TARGETS", target_mode, sizeof(target_mode)) == 1;
        wchar_t exchange[MAX_PATH]{};
        const DWORD exchange_size = GetEnvironmentVariableW(L"X2W_TEST_MESH57_EXCHANGE", exchange, MAX_PATH);
        if (exchange_size >= MAX_PATH) return 1;
        const auto cache = exchange_size ? std::filesystem::path(exchange) / "requests" :
            std::filesystem::current_path() / ("slot57-mesh-" + std::to_string(GetCurrentProcessId()) +
                (target_fixture ? "-targets-" + std::to_string(GetTickCount64()) : ""));
        const bool created_cache = std::filesystem::create_directory(cache);
        if (target_fixture && !created_cache) return 1;
        check(SetEnvironmentVariableW(L"X2W_SHADER_CACHE", cache.c_str()) ? S_OK : E_FAIL, "set mesh fixture cache");
        const D3D12_DESCRIPTOR_RANGE srv{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
        D3D12_ROOT_PARAMETER params[2]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 2};
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &srv};
        const D3D12_ROOT_SIGNATURE_DESC source_root{2, params, 0, nullptr,
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED};
        const auto& desc = exchange_size ? source_root : graphics_desc;
        ComPtr<ID3DBlob> root_blob;
        const auto root = create_root(guest.Get(), desc, &root_blob);
        const auto different_root = create_root(guest.Get(), desc);
        // Distinct, source-owned bounded spans. The request publisher must preserve their stage roles and lengths.
        const std::array<UINT, 4> default_ms{0xbfa00003, 0xbf900009, 0xbf810000, 0};
        const std::array<UINT, 2> default_ps{0xbfa00003, 0xbf810000};
        const auto read_stage = [&](const wchar_t* name) {
            std::ifstream file(std::filesystem::path(exchange) / name, std::ios::binary);
            return std::vector<char>(std::istreambuf_iterator<char>(file), {});
        };
        const auto source_ms = exchange_size ? read_stage(L"ms.bin") : std::vector<char>{};
        const auto source_ps = exchange_size ? read_stage(L"ps.bin") : std::vector<char>{};
        if (exchange_size && (source_ms.empty() || source_ps.empty())) return 1;
        const void* ms = exchange_size ? static_cast<const void*>(source_ms.data()) : default_ms.data();
        const void* ps = exchange_size ? static_cast<const void*>(source_ps.data()) : default_ps.data();
        const auto ms_size = exchange_size ? source_ms.size() : sizeof(default_ms);
        const auto ps_size = exchange_size ? source_ps.size() : sizeof(default_ps);
        const auto make_pso = [&](bool with_pixel, bool with_vertex, bool incomplete_pixel) {
            const auto* ms_begin = static_cast<const unsigned char*>(ms);
            const auto* ps_begin = static_cast<const unsigned char*>(ps);
            std::vector<unsigned char> caller_ms(ms_begin, ms_begin + ms_size);
            std::vector<unsigned char> caller_ps(ps_begin, ps_begin + ps_size);
            std::array<UINT64, 0x300 / sizeof(UINT64)> fields{};
            fields[0] = reinterpret_cast<UINT64>(root.Get());
            fields[5] = with_pixel ? reinterpret_cast<UINT64>(caller_ps.data()) : 0;
            fields[6] = with_pixel && !incomplete_pixel ? ps_size : 0;
            fields[9] = with_vertex ? reinterpret_cast<UINT64>(ps) : 0;
            fields[10] = with_vertex ? ps_size : 0;
            fields[13] = reinterpret_cast<UINT64>(caller_ms.data());
            fields[14] = ms_size;
            using Create = HRESULT (WINAPI*)(IUnknown*, const void*, REFIID, void**);
            ComPtr<IUnknown> pso;
            check(slot<Create>(guest.Get(), 57)(guest.Get(), fields.data(), __uuidof(ID3D12PipelineState),
                reinterpret_cast<void**>(pso.GetAddressOf())), "create fixed mesh placeholder");
            std::fill(caller_ms.begin(), caller_ms.end(), 0xcc);
            std::fill(caller_ps.begin(), caller_ps.end(), 0xcc);
            return pso;
        };
        D3D12_INDIRECT_ARGUMENT_DESC mesh_argument{};
        mesh_argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
        const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DISPATCH_MESH_ARGUMENTS), 1, &mesh_argument, 0};
        ComPtr<ID3D12CommandSignature> signature;
        check(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)), "create mesh request signature");
        const auto dispatch = [&](IUnknown* pso, ID3D12RootSignature* bound_root, const char* label) {
            return run(device.Get(), guest.Get(), writer.Get(), nullptr, bound_root, pso, signature.Get(),
                       DrawKind::mesh, false, Refusal::none, label);
        };
        const auto pair = make_pso(true, false, false);
        if (target_fixture) {
            if (!mesh57_target_capture(device.Get(), guest.Get(), pair.Get(), root.Get(), signature.Get(),
                                       cache, target_mode[0] == '1')) return 1;
            std::filesystem::remove_all(cache);
            std::puts("slot 57 target sidecar fixture passed");
            return 0;
        }
        const auto depth = make_pso(false, false, false);
        const auto aliased_vertex = make_pso(true, true, false);
        const auto incomplete = make_pso(true, false, true);
        if (!dispatch(pair.Get(), different_root.Get(), "mesh with a different root object") ||
            !dispatch(aliased_vertex.Get(), root.Get(), "mesh descriptor with a vertex slot") ||
            !dispatch(incomplete.Get(), root.Get(), "mesh descriptor with an incomplete PS span") ||
            !std::filesystem::is_empty(cache)) return 1;
        if (!dispatch(pair.Get(), root.Get(), "mesh with PS") ||
            !dispatch(depth.Get(), root.Get(), "mesh with no PS") ||
            !dispatch(pair.Get(), root.Get(), "repeat mesh with PS")) return 1;
        // Requests are written by the background publisher (request_publisher.h), .m57 last as the ready marker.
        // Wait, bounded, for both complete requests and no part still in its temporary name before the exact checks.
        const auto complete_requests = [&cache] {
            unsigned markers = 0;
            for (const auto& file : std::filesystem::directory_iterator(cache)) {
                if (file.path().extension() == ".tmp") return ~0u;
                if (file.path().extension() == ".m57") ++markers;
            }
            return markers;
        };
        const ULONGLONG wait_start = GetTickCount64();
        while (complete_requests() != 2 && GetTickCount64() - wait_start < 10000) Sleep(10);
        if (complete_requests() != 2) {
            std::puts("FAIL: the two slot 57 requests were not complete within 10 s");
            return 1;
        }
        unsigned requests = 0, with_ps = 0, files = 0;
        const auto matches = [](const std::filesystem::path& path, const void* bytes, std::size_t size) {
            std::ifstream stream(path, std::ios::binary);
            if (!stream || std::filesystem::file_size(path) != size) return false;
            std::vector<char> contents(size);
            return !size || (stream.read(contents.data(), size) && std::memcmp(contents.data(), bytes, size) == 0);
        };
        for (const auto& file : std::filesystem::directory_iterator(cache)) {
            auto path = file.path();
            if (path.filename() == "revision.txt") continue;  // the runtime's revisions, written with the first request
            ++files;
            if (path.extension() != ".m57") continue;
            ++requests;
            if (!matches(path, ms, ms_size) ||
                !matches(path.replace_extension(".root"), root_blob->GetBufferPointer(), root_blob->GetBufferSize())) return 1;
            if (matches(path.replace_extension(".ps57"), ps, ps_size)) ++with_ps;
            else if (!matches(path, nullptr, 0)) return 1;
        }
        if (requests != 2 || with_ps != 1 || files != 6) return 1;
        if (!exchange_size) std::filesystem::remove_all(cache);
        std::puts("slot 57 MS+PS and MS-only requests preserved stages and the matching root");
        return 0;
    }
    if (translated) {
        const auto cache = std::filesystem::current_path() / ("indirect-translated-" + std::to_string(GetCurrentProcessId()));
        std::filesystem::create_directory(cache);
        check(SetEnvironmentVariableW(L"X2W_SHADER_CACHE", cache.c_str()) ? S_OK : E_FAIL, "set fixture cache");
        if (alias_index || snapshot_index)
            check(SetEnvironmentVariableA("X2W_TRANSLATED_INDIRECT_ADDRESS_ALIAS", alias_disabled ? "0" : "1"),
                "set existing heap alias control");
        check(SetEnvironmentVariableA("X2W_TRANSLATED_INDIRECT_DRAW", "1") ? S_OK : E_FAIL, "enable fixture path");
        check(SetEnvironmentVariableA("X2W_TRANSLATED_INDIRECT_COPY_RANGES", copy_on ? "1" : "0") ? S_OK : E_FAIL,
              "set copy-range provenance control");
        const D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
        D3D12_ROOT_PARAMETER table{};
        table.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        table.DescriptorTable = {1, &range};
        const D3D12_ROOT_SIGNATURE_DESC title_desc{1, &table, 0, nullptr, root_flags};
        ComPtr<ID3DBlob> root_blob;
        const auto title_root = create_root(guest.Get(), title_desc, &root_blob);
        if (translated_indexed) {
            const auto pso = translated_pipeline(guest.Get(), title_root.Get(), root_blob.Get(), true, TableSample::texture, true, rect);
            const auto left = writer_pipeline(device.Get(), writer.Get(), "write_left");
            const auto right = writer_pipeline(device.Get(), writer.Get(), "write_indexed_base");
            const auto invalid = writer_pipeline(device.Get(), writer.Get(), "write_indexed_overrun");
            D3D12_INDIRECT_ARGUMENT_DESC argument{};
            argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
            const D3D12_COMMAND_SIGNATURE_DESC desc{sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), 1, &argument, 0};
            ComPtr<ID3D12CommandSignature> signature;
            check(guest->CreateCommandSignature(&desc, nullptr, IID_PPV_ARGS(&signature)), "create translated indexed signature");
            const TranslatedDrawFixture red_binding(guest.Get(), red), green_binding(guest.Get(), green);
            const auto verify = [&](ID3D12PipelineState* producer, bool green, Refusal refusal, const char* label,
                                    bool restore_compute = false, const ArgumentSnapshot* argument_snapshot = nullptr) {
                return run(device.Get(), guest.Get(), writer.Get(), producer, title_root.Get(), pso.Get(), signature.Get(),
                    kind, green, refusal, label, green ? &green_binding : &red_binding, false, nullptr,
                    upload_index, alias_index, 0, false, restore_compute, nullptr, nullptr, false, 0, nullptr,
                    nullptr, nullptr, Mesh57Input::ordinary, snapshot_index, false, argument_snapshot);
            };
            if (alias_index) {
                const bool ok = alias_disabled
                    ? verify(left.Get(), false, Refusal::alias_off, "unregistered spans refused when alias route is off")
                    : verify(left.Get(), false, Refusal::alias_no_heap, "unproven external heap refused") &&
                      verify(left.Get(), false, Refusal::alias_overlaps, "first page overlaps an existing GPU alias") &&
                      verify(left.Get(), false, Refusal::alias_cross_page, "raw index view crosses its imported page") &&
                      verify(left.Get(), false, Refusal::none, "R16 eight-byte index and VB0 from one unregistered GPU-aliased page") &&
                      verify(right.Get(), true, Refusal::none, "R32 with base 3 and both inputs on one GPU-aliased page");
                if (ok) std::filesystem::remove_all(cache);
                return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
            }
            if (snapshot_index) {
                const bool ok =
                    verify(left.Get(), false, Refusal::index_snapshot_off, "untracked index is refused while the snapshot opt-in is unset") &&
                    verify(left.Get(), false, Refusal::none, "R16 eight-byte untracked index draws from its record-time snapshot") &&
                    verify(right.Get(), true, Refusal::none, "R32 base 3 untracked index draws from its record-time snapshot") &&
                    verify(left.Get(), false, Refusal::index_snapshot_bound, "index view above the 64 KiB snapshot bound is refused") &&
                    verify(left.Get(), false, Refusal::index_snapshot_unreadable, "unreadable index memory is refused") &&
                    check_index_snapshot_census();
                if (ok) std::filesystem::remove_all(cache);
                return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
            }
            if (snapshot_argument) {
                // #3899b: two argument shapes without a proven desktop backing. The outside-placement one is a
                // placed buffer whose record range crosses the buffer's own width, so the placement index rejects
                // it although its title bytes are readable. The missing-resource one is a released title-memory
                // texture: buffers never leave the desktop, so a retired one is the only reachable wrapper that
                // still names title memory without a desktop object. Each run writes the record into the shape's
                // title page, slot 61 copies it, and the run corrupts it before Submit, so a draw that still paints
                // executed the copy and not a submit-time read of the record. The 64 KiB snapshot bound has no
                // control here: a translated graphics draw records one 16- or 20-byte command, so its span cannot
                // reach the bound.
                PlacedBuffer outside(device.Get(), guest.Get(), 64, D3D12_RESOURCE_FLAG_NONE);
                ArgumentSnapshot outside_argument{outside.wrapped.Get(), static_cast<char*>(outside.address), 48};
                RetiredTitleArgument missing;
                check(retire_title_argument(guest.Get(), missing) ? S_OK : E_FAIL,
                    "retire the title texture behind the missing-resource argument");
                ArgumentSnapshot missing_argument{missing.dead, static_cast<char*>(missing.title.get()), 0};
                // Attribute every refusal to the shape that made it first: totals alone would still pass if the
                // outside-placement control refused as missing_argument_resource and the missing-resource control
                // as argument_outside_placed_buffer.
                ArgumentSnapshotCensus census = sample_argument_snapshot_census();
                const bool shapes_ok =
                    verify(left.Get(), false, Refusal::argument_snapshot_off,
                           "unproven argument placement is refused while the snapshot opt-in is unset", false, &outside_argument) &&
                    expect_argument_snapshot_refusal(census, "argument_outside_placed_buffer",
                           "unproven argument placement is refused while the snapshot opt-in is unset") &&
                    verify(left.Get(), false, Refusal::argument_snapshot_off,
                           "argument with no desktop resource is refused while the snapshot opt-in is unset", false, &missing_argument) &&
                    expect_argument_snapshot_refusal(census, "missing_argument_resource",
                           "argument with no desktop resource is refused while the snapshot opt-in is unset") &&
                    verify(left.Get(), false, Refusal::none,
                           "argument outside a unique placed buffer draws from its record-time snapshot", false, &outside_argument) &&
                    verify(left.Get(), false, Refusal::none,
                           "argument with no desktop resource draws from its record-time snapshot", false, &missing_argument);
                // A non-indexed translated Draw reaches the same opt-in through a 16-byte D3D12_DRAW_ARGUMENTS
                // record and the title's own DRAW signature re-executed against the copy, the route that takes no
                // indexed-argument validation. Positive only: its two shapes refuse on the reasons the indexed
                // controls above already attribute, and one more refusal would break those totals.
                const auto draw_pso = translated_pipeline(guest.Get(), title_root.Get(), root_blob.Get(), false);
                const auto draw_writer = writer_pipeline(device.Get(), writer.Get(), "write_one_triangle");
                D3D12_INDIRECT_ARGUMENT_DESC draw_argument{};
                draw_argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
                const D3D12_COMMAND_SIGNATURE_DESC draw_signature_desc{sizeof(D3D12_DRAW_ARGUMENTS), 1, &draw_argument, 0};
                ComPtr<ID3D12CommandSignature> draw_signature;
                check(guest->CreateCommandSignature(&draw_signature_desc, nullptr, IID_PPV_ARGS(&draw_signature)),
                      "create translated draw signature");
                // 52 + 16 bytes crosses the 64-byte placed buffer, so the placement index rejects this record too.
                ArgumentSnapshot draw_argument_snapshot{outside.wrapped.Get(), static_cast<char*>(outside.address), 52};
                const auto verify_draw = [&](const ArgumentSnapshot* argument_snapshot) {
                    return run(device.Get(), guest.Get(), writer.Get(), draw_writer.Get(), title_root.Get(),
                               draw_pso.Get(), draw_signature.Get(), DrawKind::vertices, false, Refusal::none,
                               "non-indexed argument outside a unique placed buffer draws from its record-time snapshot",
                               &red_binding, false, nullptr, false, false, 0, false, false, nullptr, nullptr, false, 0,
                               nullptr, nullptr, nullptr, Mesh57Input::ordinary, false, false, argument_snapshot);
                };
                const bool draw_ok = verify_draw(&draw_argument_snapshot);
                // The readability probe is the last gate before the copy, so a page with no committing mapping keeps
                // the record refused even with the switch on: a copy would fault inside the recording.
                check(VirtualFree(missing.title.get(), 0, MEM_DECOMMIT) ? S_OK : E_FAIL,
                    "decommit the unreadable argument page");
                const bool ok = shapes_ok && draw_ok &&
                    verify(left.Get(), false, Refusal::argument_snapshot_unreadable,
                           "unreadable argument title memory is refused", false, &missing_argument) &&
                    expect_argument_snapshot_refusal(census, "missing_argument_resource",
                           "unreadable argument title memory is refused") &&
                    check_argument_snapshot_census();
                if (ok) std::filesystem::remove_all(cache);
                return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
            }
            if (upload_index) {
                const bool ok =
                    verify(left.Get(), false, Refusal::none, "R16 eight-byte current recording index span with late write") &&
                    verify(right.Get(), true, Refusal::none, "R32 current recording index span with offset and base") &&
                    verify(left.Get(), false, Refusal::index_upload_cross, "index view crosses logical upload span") &&
                    verify(left.Get(), false, Refusal::index_upload_foreign, "index view owned by a different list recording") &&
                    verify(left.Get(), false, Refusal::index_upload_unaligned, "R16 index upload starts at a half-word offset") &&
                    verify(left.Get(), false, Refusal::index_unregistered, "readable CPU memory without recording ownership refused");
                if (ok) std::filesystem::remove_all(cache);
                return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
            }
            if (rect) {
                const auto wrong_count = writer_pipeline(device.Get(), writer.Get(), "write_four_rectangle_indices");
                const bool ok =
                    verify(left.Get(), false, Refusal::none, "R16 rectangle with corner 1, permuted indices, FP16 UV, flat and scissor") &&
                    verify(right.Get(), true, Refusal::none, "R32 rectangle with corner 0, base 3 and clipping") &&
                    verify(left.Get(), false, Refusal::rect_bad_index, "refuse an out-of-range rectangle index") &&
                    verify(wrong_count.Get(), false, Refusal::rect_bad_count, "refuse four rectangle indices") &&
                    verify(left.Get(), false, Refusal::rect_bad_w, "refuse rectangle with differing clip-space w") &&
                    verify(left.Get(), false, Refusal::rect_bad_shape, "refuse an unmatched rectangle corner");
                if (ok) std::filesystem::remove_all(cache);
                return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
            }
            const bool ok = verify(left.Get(), false, Refusal::none, "translated indexed R16, base zero") &&
                verify(right.Get(), true, Refusal::none, "translated indexed R32, base 3, new argument and IB offsets") &&
                verify(invalid.Get(), true, Refusal::indexed_base_overrun, "GPU rejects vertex index past the bound stream") &&
                verify(right.Get(), true, Refusal::indexed_vertex_range, "refuse a vertex extent that crosses its allocation") &&
                verify(left.Get(), false, Refusal::invalid_index, "refuse an index view outside its placement") &&
                verify(left.Get(), false, Refusal::short_argument, "refuse a short argument record") &&
                verify(nullptr, false, Refusal::none, "omitted GPU writer leaves target clear") &&
                verify(left.Get(), false, Refusal::none, "draw and dispatch retain an uploaded compute SRV", true) &&
                verify(right.Get(), true, Refusal::none, "a guest root call without a desktop root retains native compute arguments", true);
            if (ok) std::filesystem::remove_all(cache);
            DeleteFileW(log_path.c_str());
            return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
        }
        const auto pso = translated_pipeline(guest.Get(), title_root.Get(), root_blob.Get(), false);
        if (fallback_fixture) {
            check(SetEnvironmentVariableW(L"X2W_DRAW_MISSING_SHADER", fallback_enabled ? L"1" : L"0") ? S_OK : E_FAIL,
                  "configure missing shader fallback");
            std::filesystem::path manifest;
            for (const auto& file : std::filesystem::directory_iterator(cache))
                if (file.path().extension() == ".txt") manifest = file.path();
            check(manifest.empty() ? E_FAIL : S_OK, "find fixture manifest");
            const auto producer = writer_pipeline(device.Get(), writer.Get(), "write_one_triangle");
            const TranslatedDrawFixture binding(guest.Get(), red);
            const bool ok = check_translated_targets(device.Get(), guest.Get(), writer.Get(), producer.Get(),
                                                     title_root.Get(), pso.Get(), nullptr, binding,
                                                     manifest, fallback_enabled);
            std::filesystem::remove_all(cache);
            return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
        }
        const auto start_pso = translated_pipeline(guest.Get(), title_root.Get(), root_blob.Get(), true);
        const auto buffer_pso = translated_pipeline(guest.Get(), title_root.Get(), root_blob.Get(), false, TableSample::buffer);
        const auto producer = writer_pipeline(device.Get(), writer.Get(), "write_one_triangle");
        const auto buffer_writer = writer_pipeline(device.Get(), writer.Get(), "write_buffer_colour");
        D3D12_INDIRECT_ARGUMENT_DESC argument{};
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
        const D3D12_COMMAND_SIGNATURE_DESC signature_desc{sizeof(D3D12_DRAW_ARGUMENTS), 1, &argument, 0};
        ComPtr<ID3D12CommandSignature> signature;
        check(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)), "create translated draw signature");
        const TranslatedDrawFixture red_binding(guest.Get(), red), green_binding(guest.Get(), green);
        TranslatedDrawFixture full_buffer(guest.Get(), 0, device.Get()), short_buffer(guest.Get(), 0, device.Get(), true),
            copied_buffer(guest.Get(), green, device.Get(), false, true);
        const TranslatedDrawFixture raw_upload(guest.Get(), 0);
        full_buffer.buffer_writer = short_buffer.buffer_writer = copied_buffer.buffer_writer = buffer_writer;
        const auto verify = [&](ID3D12PipelineState* gpu_writer, bool use_green, Refusal control, const char* label) {
            return run(device.Get(), guest.Get(), writer.Get(), gpu_writer, title_root.Get(),
                control == Refusal::start_vertex ? start_pso.Get() : pso.Get(), signature.Get(),
                DrawKind::vertices, use_green, control, label, use_green ? &green_binding : &red_binding);
        };
        if (refusal_census) {
            bool ok = verify(producer.Get(), false, Refusal::wrong_root, "census key1 missing_guest_root #1") &&
                verify(producer.Get(), false, refusal_census_control ? Refusal::none : Refusal::missing_texture,
                       refusal_census_control ? "census control valid draw replaces second reason" : "census key1 sampled_texture_mismatch") &&
                verify(producer.Get(), false, Refusal::wrong_root, "census key1 missing_guest_root #2") &&
                verify(producer.Get(), false, Refusal::start_vertex, "census key2 unsupported_resource_or_entry") &&
                run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                    DrawKind::vertices, false, Refusal::upload_range_crossing, "census key3 incomplete_table_buffer #1", &raw_upload, true) &&
                run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                    DrawKind::vertices, false, Refusal::copied_table_buffer, "census key3 incomplete_table_buffer #2", &copied_buffer) &&
                verify(producer.Get(), false, Refusal::none, "census valid draw does not increment refusals");
            if (ok) ok = check_translated_refusal_census(log_path);
            std::filesystem::remove_all(cache);
            DeleteFileW(log_path.c_str());
            return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
        }
        if (translated_targets) {
            const bool ok = check_translated_targets(device.Get(), guest.Get(), writer.Get(), producer.Get(),
                                                     title_root.Get(), pso.Get(), signature.Get(), red_binding);
            std::filesystem::remove_all(cache);
            bool debug_ok = true;
            if (info) {
                for (UINT64 i = 0; i < info->GetNumStoredMessages(); ++i) {
                    SIZE_T bytes = 0;
                    info->GetMessage(i, nullptr, &bytes);
                    std::vector<char> storage(bytes);
                    auto* msg = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
                    info->GetMessage(i, msg, &bytes);
                    // Message 679 (PS expects RTV0 with NumRenderTargets=0) is an expected benign warning when
                    // reusing the colour-writing pixel shader for the depth-only pass.
                    if (msg->Severity <= D3D12_MESSAGE_SEVERITY_ERROR ||
                        (msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING && msg->ID != 679)) {
                        std::fprintf(stderr, "D3D12 debug message %u (sev %d): %s\n",
                                     static_cast<unsigned>(msg->ID), static_cast<int>(msg->Severity), msg->pDescription);
                        debug_ok = false;
                    }
                }
            }
            return ok && debug_ok ? 0 : 1;
        }
        if (other_refusal_census) {
            bool ok = verify(producer.Get(), false, Refusal::none, "other census warm up translated pipeline key") &&
                verify(producer.Get(), false, Refusal::missing_viewport, "other census key1 missing_viewport_or_scissor #1") &&
                verify(producer.Get(), false, other_refusal_census_control ? Refusal::none : Refusal::short_argument,
                       other_refusal_census_control ? "other census control valid draw replaces second reason"
                                                    : "other census key1 argument_outside_placed_buffer") &&
                verify(producer.Get(), false, Refusal::missing_viewport, "other census key1 missing_viewport_or_scissor #2");
            if (ok) {
                refuse_each_reason(guest.Get(), signature.Get());
                ok = check_indirect_other_refusal_census(log_path);
            }
            std::filesystem::remove_all(cache);
            DeleteFileW(log_path.c_str());
            return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
        }
        bool ok = verify(producer.Get(), false, Refusal::none, "translated red texture") &&
            verify(producer.Get(), true, Refusal::none, "translated green texture") &&
            verify(nullptr, false, Refusal::none, "translated omitted GPU writer") &&
            verify(producer.Get(), false, Refusal::wrong_root, "translated wrong guest root") &&
            verify(producer.Get(), false, Refusal::short_argument, "translated short argument range") &&
            verify(producer.Get(), false, Refusal::missing_texture, "translated missing texture") &&
            verify(producer.Get(), false, Refusal::start_vertex, "translated uses start vertex") &&
            run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                DrawKind::vertices, false, Refusal::none, "translated GPU buffer range with nonzero offset and stride", &full_buffer) &&
            run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                DrawKind::vertices, false, Refusal::insufficient_table_range, "translated table exposes only its own range", &short_buffer) &&
            run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                DrawKind::vertices, false, Refusal::copied_table_buffer, "translated refuses copied GPU buffer and CPU shadow", &copied_buffer) &&
            run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                DrawKind::vertices, false, Refusal::none, "translated raw table uses its recording upload page", &raw_upload, true) &&
            run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                DrawKind::vertices, false, Refusal::upload_range_crossing, "translated raw table refuses crossing its upload allocation", &raw_upload, true);
        auto deferred_desc = title_desc;
        deferred_desc.Flags |= D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
        ComPtr<ID3DBlob> deferred_blob;
        ComPtr<ID3D12RootSignature> deferred_root;
        if (SUCCEEDED(D3D12SerializeRootSignature(&deferred_desc, D3D_ROOT_SIGNATURE_VERSION_1, &deferred_blob, nullptr)) &&
            SUCCEEDED(guest->CreateRootSignature(0, deferred_blob->GetBufferPointer(), deferred_blob->GetBufferSize(),
                                                 IID_PPV_ARGS(&deferred_root)))) {
            const auto deferred_pso = translated_pipeline(guest.Get(), deferred_root.Get(), deferred_blob.Get(), false, TableSample::buffer);
            if (ok) ok = run(device.Get(), guest.Get(), writer.Get(), producer.Get(), deferred_root.Get(), deferred_pso.Get(), signature.Get(),
                DrawKind::vertices, false, Refusal::none, "translated table with deferred guest root", &full_buffer);
        } else {
            std::puts("deferred guest root capability unavailable");
        }
        if (ok && !copy_on && !copy_off) {
            const auto tail_pso = translated_pipeline(guest.Get(), title_root.Get(), root_blob.Get(), false, TableSample::buffer_tail);
            const auto tail_writer = writer_pipeline(device.Get(), writer.Get(), "write_large_buffer_colour");
            // Both resources contain the sentinel. Only the full view includes the final DWORD.
            for (bool short_view : {false, true}) {
                TranslatedDrawFixture large(guest.Get(), 0, device.Get(), short_view, false, false, false, 0x1000020);
                large.buffer_writer = tail_writer;
                ok = run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), tail_pso.Get(), signature.Get(),
                    DrawKind::vertices, false, short_view ? Refusal::insufficient_table_range : Refusal::none,
                    short_view ? "large buffer tail outside view" : "large buffer tail inside view", &large);
                if (!ok) break;
            }
        }
        if (ok && (copy_on || copy_off)) {
            const TranslatedDrawFixture copied(guest.Get(), green, device.Get(), false, true, true);
            const auto source = make_gpu_table_buffer(guest.Get(), replay_copy_offset + replay_copy_bytes);
            const auto native = native_object<ID3D12Resource>(device.Get(), guest.Get(), source.Get());
            const auto replay_writer = writer_pipeline(device.Get(), writer.Get(), "write_replay_colour");
            const ReplayCopy complete{source.Get(), native.Get(), replay_writer.Get(), replay_copy_bytes};
            const ReplayCopy partial{source.Get(), native.Get(), replay_writer.Get(), replay_copy_bytes - 4};
            const ReplayCopy overwritten{source.Get(), native.Get(), replay_writer.Get(), replay_copy_bytes, true};
            const auto draw = [&](const ReplayCopy* copy, Refusal refusal, const char* label) {
                return run(device.Get(), guest.Get(), writer.Get(), producer.Get(), title_root.Get(), buffer_pso.Get(), signature.Get(),
                    DrawKind::vertices, false, refusal, label, &copied, false, copy);
            };
            ok = draw(&complete, copy_on ? Refusal::none : Refusal::unproven_copy, "complete 68-byte GPU copy") &&
                 draw(nullptr, Refusal::unproven_copy, "new recording cannot reuse the previous GPU copy proof") &&
                 draw(&partial, Refusal::unproven_copy, "64-byte copy cannot authorize the 68-byte view") &&
                 draw(&overwritten, Refusal::unproven_copy, "untracked overlap invalidates the prior copy range");
            std::uint32_t title_word = 0;
            std::memcpy(&title_word, static_cast<unsigned char*>(copied.backing.get()) + 20, sizeof(title_word));
            if (title_word != green) {
                std::fprintf(stderr, "title-side green sentinel changed to %08x\n", title_word);
                return 1;
            }
        }
        if (ok) std::filesystem::remove_all(cache);
        return ok && (!info || !info->GetNumStoredMessages()) ? 0 : 1;
    }
    const auto graphics = create_root(guest.Get(), graphics_desc);
    const char* left_entry = indexed ? "write_left" : "write_one_triangle";
    const char* right_entry = indexed ? "write_right" : "write_two_triangles";
    if (kind == DrawKind::rect) {
        left_entry = "write_one_rect";
        right_entry = "write_two_rects";
    }
    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = indexed ? D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED : D3D12_INDIRECT_ARGUMENT_TYPE_DRAW;
    ComPtr<IUnknown> pso;
    if (mesh) {
        left_entry = "write_one_mesh_group";
        right_entry = "write_two_mesh_groups";
        argument.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
        const D3D12_SHADER_BYTECODE ps{startup_indirect_mesh_pixel, sizeof(startup_indirect_mesh_pixel)};
        const D3D12_SHADER_BYTECODE ms{startup_indirect_mesh_mesh, sizeof(startup_indirect_mesh_mesh)};
        if (console_mesh) {
            // Xbox MS uses the same numeric tag as desktop AS.
            pso = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS>(guest.Get(), graphics.Get(), ms, ps);
        } else if (desktop_as) {
            pso = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS>(guest.Get(), graphics.Get(),
                {startup_indirect_mesh_amplified_mesh, sizeof(startup_indirect_mesh_amplified_mesh)}, ps,
                {startup_indirect_mesh_amplify, sizeof(startup_indirect_mesh_amplify)});
        } else {
            pso = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS>(guest.Get(), graphics.Get(), ms, ps);
        }
    } else {
        const auto vs = compile(kind == DrawKind::rect ? "vertex_rect" : "vertex", "vs_5_0");
        const auto ps = compile("pixel", "ps_5_0");
        pso = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS>(guest.Get(), graphics.Get(),
            {vs->GetBufferPointer(), vs->GetBufferSize()}, {ps->GetBufferPointer(), ps->GetBufferSize()});
    }
    const auto left = writer_pipeline(device.Get(), writer.Get(), left_entry);
    const auto right = writer_pipeline(device.Get(), writer.Get(), right_entry);
    const auto overflow = kind == DrawKind::rect ? writer_pipeline(device.Get(), writer.Get(), "write_overflowing_rects") : nullptr;
    const D3D12_COMMAND_SIGNATURE_DESC signature_desc{command_stride(kind), 1, &argument, 0};
    ComPtr<ID3D12CommandSignature> signature;
    check(guest->CreateCommandSignature(&signature_desc, nullptr, IID_PPV_ARGS(&signature)), "create guest draw signature");

    if (lease_arguments) {
        if (!lease_fixture) return 2;
        return check_mesh_indirect_xmem(device.Get(), guest.Get(), lease_xmem, info.Get(), log_path,
                                        writer.Get(), right.Get(), graphics.Get(), pso.Get(), signature.Get()) ? 0 : 1;
    }

    const auto verify = [&](ID3D12PipelineState* producer, bool draw_right, Refusal refusal, const char* label) {
        return run(device.Get(), guest.Get(), writer.Get(), producer, graphics.Get(), pso.Get(), signature.Get(),
                   kind, draw_right, refusal, label);
    };
    const char* left_label = indexed ? "left writer" : "one triangle";
    const char* right_label = indexed ? "right writer" : "two triangles";
    if (kind == DrawKind::rect) {
        left_label = "one rectangle";
        right_label = "two rectangles";
    }
    if (mesh) {
        left_label = "one mesh group";
        right_label = "two mesh groups";
    }
    if (!verify(left.Get(), false, Refusal::none, left_label) ||
        !verify(right.Get(), true, Refusal::none, right_label) ||
        !verify(nullptr, false, Refusal::none, "omitted writer") ||
        !verify(left.Get(), false, Refusal::short_argument, "short argument range")) return 1;
    if (indexed ? !verify(left.Get(), false, Refusal::invalid_index, "invalid index range")
                : !verify(left.Get(), false, Refusal::missing_viewport, "missing viewport")) return 1;
    if (console_mesh) {
        const D3D12_SHADER_BYTECODE ps{startup_indirect_mesh_pixel, sizeof(startup_indirect_mesh_pixel)};
        pso = guest_pipeline<D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS>(guest.Get(), graphics.Get(), ps, ps);
        if (!verify(left.Get(), false, Refusal::invalid_mesh_tag, "pixel DXIL under shared mesh tag")) return 1;
    }
    if (indexed) {
        // Forwarded: the three unrefused runs. Other reasons: the short argument range, the invalid index range and two commands.
        refuse_each_reason(guest.Get(), signature.Get());
        const std::string line = render_totals_line(guest.Get(), log_path, "x2w-render indirect:");
        DeleteFileW(log_path.c_str());
        const std::string expected = std::string("x2w-render indirect: forwarded: drawindexed ") + (count_control ? "4" : "3") +
            "; refused graphics-pipeline: drawindexed 1; compute-pipeline: dispatch 1; placeholder-signature: other 1; "
            "other: drawindexed 3";
        if (line != expected) {
            std::fprintf(stderr, "indirect line mismatch:\n  got      '%s'\n  expected '%s'\n", line.c_str(), expected.c_str());
            return 1;
        }
        std::printf("%s\n", line.c_str());
    }
    if (kind == DrawKind::rect &&
        !run(device.Get(), guest.Get(), writer.Get(), overflow.Get(), graphics.Get(), pso.Get(), signature.Get(), kind,
             false, Refusal::overflowing_count, "overflowing rectangle count")) return 1;
    if (kind == DrawKind::rect) {
        if (!run(device.Get(), guest.Get(), writer.Get(), left.Get(), graphics.Get(), pso.Get(), signature.Get(), kind,
                 false, Refusal::rect_live_compute, "rectangle with rebound compute root", nullptr, false, nullptr,
                 false, false, 0, false, true) ||
            !run(device.Get(), guest.Get(), writer.Get(), right.Get(), graphics.Get(), pso.Get(), signature.Get(), kind,
                 true, Refusal::rect_live_compute, "rectangle with retained desktop compute root", nullptr, false, nullptr,
                 false, false, 0, false, true)) return 1;
        // Check that the closed recordings own distinct scratch before releasing both submissions. Then each
        // queue must draw its own argument count even if the GPU overlaps the two conversions.
        std::atomic<bool> concurrent_ok{true};
        Gate gate;
        const auto worker = [&](ID3D12PipelineState* producer, bool draw_right, const char* label) {
            try {
                for (int round = 0; round < 24 && concurrent_ok; ++round)
                    if (!run(device.Get(), guest.Get(), writer.Get(), producer, graphics.Get(), pso.Get(), signature.Get(),
                             kind, draw_right, Refusal::none, label, nullptr, false, nullptr,
                             false, false, 0, false, false, nullptr, &gate)) concurrent_ok = false;
            } catch (...) {
                concurrent_ok = false;
            }
            if (!concurrent_ok) gate.abort();
        };
        std::thread one(worker, left.Get(), false, "concurrent one rectangle");
        std::thread two(worker, right.Get(), true, "concurrent two rectangles");
        one.join();
        two.join();
        if (!concurrent_ok) return 1;
    }
    if (info) {
        for (UINT64 i = 0; i < info->GetNumStoredMessages(); ++i) {
            SIZE_T bytes = 0;
            check(info->GetMessage(i, nullptr, &bytes), "get debug message size");
            std::vector<char> storage(bytes);
            auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
            check(info->GetMessage(i, message, &bytes), "get debug message");
            if (message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR) {
                std::fprintf(stderr, "D3D12 debug message %u: %s\n", static_cast<unsigned>(message->ID), message->pDescription);
                return 1;
            }
        }
    }
    return 0;
}
catch (const std::exception&) {
    return 3;
}
