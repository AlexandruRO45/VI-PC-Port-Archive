// Native compute fixture: GPU-selected heap textures read through view tokens (#3023 stage 3, PR 1).
//
// usage: native_heap_token_texture SDK CACHE REQ.c67 ADAPTER MODE
//   REQ.c67  a source-built compute request (tests/native_heap_token_texture_check.py) whose root has
//            CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED and one SRV+UAV table. The program reads the byte address of a token
//            from t0 (a raw buffer), loads the texture with s_load_dwordx8 from the resource heap at that address and
//            samples (2D) or loads (1D, 2D array) it at a fixed coordinate; lane L writes its texel to u0 at 16 * L.
//   MODE     tex2d | tex1d | tex2da   the dimension of the instruction under test
//            rawbuf | rawbuf_waterfall | sbuf   GPU-selected raw buffers (PR 1c): the program loads a raw buffer V#
//            with s_load_dwordx4 from the resource heap at the token's address (rawbuf: an SGPR offset;
//            rawbuf_waterfall: an address formed by s_add_u32), rewrites it to the byte window and lane L reads four
//            dwords at byte 16 * L with buffer_load_dwordx4 (sbuf: s_buffer_load_dwordx4 of the unrewritten words, the
//            same four dwords in every lane). The results are compared as dwords.
// The rig binds what the manifest names for the runtime-provided views: the token memory (a raw SRV over a buffer of
// eight 32-byte tokens), the dimension table (one uint per view id), the miss counter (a raw UAV) and the five words
// base1d, base2d, base2da, count, null. The shader indexes a host heap with one range per dimension, one slot per view id
// (ids 1 2D, 2 2D array, 3 1D; id 0 and every other slot are null views of the range's dimension).
// Cases (token at byte address 32 * case): a valid id, a wrong magic, an id equal to the count, the largest id, an id of
// another dimension, a content token (bit 31), id 0, an empty token. A valid token gives the texel of its view and no
// miss; every other case gives the null texel and one miss per wave (the dispatch is three groups of one wave).
// The raw modes bind baseraw and nullraw too. The host heap has raw views at baseraw + id: id 1 over a buffer of 64
// dwords (value 0xA0000000 + index), id 2 over 128 dwords (0xB0000000 + index); id 0 and id 3 are null raw views, and
// the
// dimension table names id 3 a 2D texture. Case 8 is a valid token for id 2. Lanes 16 to 31 read past the 64 dwords of
// id 1 and get 0. Every other case gives zeros and one miss per wave.
// Exit 0: every assertion held. 1: a result differs. 4: setup error. 77: capability skip.
#include "desktop_gpu.h"
#include "direct_compute_cache.h"
#include "native_compute_pipeline.h"
#include <dxgi1_4.h>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {
constexpr unsigned lanes = 32, groups = 3, count = 4;
constexpr unsigned base_1d = 8, base_2d = 16, base_2da = 24, null_slot = 0, table_start = 32;
constexpr std::uint32_t magic = 0x56573258u, sentinel = 0x69696969u;
using Texel = std::array<float, 4>;

enum class Dim { d1, d2, d2a, raw };
Texel texel_1d(int x) { return {1000.f + x, 2000.f + x, 3000.f + x, 4000.f}; }
Texel texel_2d(int x, int y) { return {10.f * x + 1, 10.f * y + 2, 100.f + x + 4 * y, 1000.f}; }
Texel texel_2da(int x, int y, int slice) { return {10.f * x + y + 100.f * slice, 500.f + slice, 600.f + x, 700.f + y}; }

struct Mode {
    Dim dim;
    unsigned valid_id, mismatch_id;
    Texel expected;
    unsigned first_active = 0;  // lanes below this are inactive in EXEC; `lanes` means no lane is active
    bool scalar = false;  // raw modes: every lane gets the first four dwords (s_buffer_load)
};
bool make_mode(const std::wstring &name, Mode &mode) {
    // tex2d_exechalf: the guest program sets EXEC to the upper 16 lanes (the first lane is inactive).
    // tex2d_execnone: it sets EXEC to 0 and still runs the token load and the sample.
    if (name == L"tex2d_exechalf") mode = {Dim::d2, 1, 2, texel_2d(1, 2), 16};
    else if (name == L"tex2d_execnone") mode = {Dim::d2, 1, 2, texel_2d(1, 2), lanes};
    else if (name == L"tex2d") mode = {Dim::d2, 1, 2, texel_2d(1, 2)};
    else if (name == L"tex1d") mode = {Dim::d1, 3, 1, texel_1d(1)};
    else if (name == L"tex2da") mode = {Dim::d2a, 2, 1, texel_2da(1, 2, 1)};
    else if (name == L"rawbuf" || name == L"rawbuf_waterfall") mode = {Dim::raw, 1, 3, {}};
    else if (name == L"sbuf") mode = {Dim::raw, 1, 3, {}, 0, true};
    else return false;
    return true;
}
// The raw views of the raw modes: dwords of id 1 and id 2.
constexpr unsigned raw_base = 8, raw_dims_code = 0x20, raw_words_1 = 64, raw_words_2 = 128;
std::uint32_t raw_word(unsigned id, unsigned index) {
    return (id == 1 ? 0xA0000000u : 0xB0000000u) + index;
}
// The four dwords lane `lane` gets for a valid token of raw view `id` (zero past the end of the view).
std::array<std::uint32_t, 4> raw_expected(unsigned id, unsigned lane, bool scalar) {
    const unsigned words = id == 1 ? raw_words_1 : raw_words_2, first = scalar ? 0 : lane * 4;
    std::array<std::uint32_t, 4> out{};
    for (unsigned k = 0; k < 4; ++k) out[k] = first + k < words ? raw_word(id, first + k) : 0;
    return out;
}

struct Gpu {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    UINT64 fence_value = 0;
    UINT increment = 0;
    ComPtr<ID3D12DescriptorHeap> views;
    ComPtr<ID3D12Resource> selector, tokens, dims, output, misses, readback, clear_output, clear_misses;
    ComPtr<ID3D12Resource> tex1d, tex2d, tex2da;

    ~Gpu() {
        if (event) CloseHandle(event);
    }
    int open(const std::wstring &adapter) {
        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter> chosen;
        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 77;
        if (adapter == L"warp") {
            if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&chosen)))) return 77;
        } else {
            for (UINT i = 0; i < 8; ++i) {
                ComPtr<IDXGIAdapter1> candidate;
                if (factory->EnumAdapters1(i, &candidate) == DXGI_ERROR_NOT_FOUND) break;
                DXGI_ADAPTER_DESC1 desc{};
                candidate->GetDesc1(&desc);
                if (!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                    chosen = candidate;
                    std::printf("adapter=%ls\n", desc.Description);
                    break;
                }
            }
            if (!chosen) { std::puts("no hardware adapter"); return 77; }
        }
        if (FAILED(D3D12CreateDevice(chosen.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)))) {
            std::puts("no device");
            return 77;
        }
        D3D12_FEATURE_DATA_SHADER_MODEL model{D3D_SHADER_MODEL_6_6};
        D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
        if (FAILED(check_feature(device.Get(), D3D12_FEATURE_SHADER_MODEL, &model, sizeof model)) ||
            model.HighestShaderModel < D3D_SHADER_MODEL_6_6 ||
            FAILED(check_feature(device.Get(), D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof options)) ||
            options.ResourceBindingTier < D3D12_RESOURCE_BINDING_TIER_3) {
            std::printf("adapter lacks shader model 6.6 or resource binding tier 3 (tier %d)\n",
                        int(options.ResourceBindingTier));
            return 77;
        }
        // The native module declares WaveSize=32 (the guest wave), so an adapter without 32-lane waves cannot run it.
        D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
        if (FAILED(check_feature(device.Get(), D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof waves)) || !waves.WaveOps ||
            waves.WaveLaneCountMin > 32 || waves.WaveLaneCountMax < 32) {
            std::printf("adapter has no 32-lane waves (%u..%u)\n", waves.WaveLaneCountMin, waves.WaveLaneCountMax);
            return 77;
        }
        {
            D3D12_ROOT_SIGNATURE_DESC probe{0, nullptr, 0, nullptr, static_cast<D3D12_ROOT_SIGNATURE_FLAGS>(0x400)};
            ComPtr<ID3DBlob> blob;
            ComPtr<ID3D12RootSignature> root;
            if (FAILED(D3D12SerializeRootSignature(&probe, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr)) ||
                FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                   IID_PPV_ARGS(&root)))) {
                std::puts("adapter refuses a root with the heap-indexing flag 0x400");
                return 77;
            }
        }
        D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
        check(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "queue");
        check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)), "allocator");
        check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&list)),
              "list");
        check(list->Close(), "close");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) throw std::runtime_error("event");
        increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        return 0;
    }
    void wait() {
        check(queue->Signal(fence.Get(), ++fence_value), "signal");
        check(fence->SetEventOnCompletion(fence_value, event), "fence event");
        if (WaitForSingleObject(event, 30000) != WAIT_OBJECT_0) throw std::runtime_error("fence wait timed out");
    }
    template<class Body> void run(Body body) {
        check(allocator->Reset(), "allocator reset");
        check(list->Reset(allocator.Get(), nullptr), "list reset");
        body(list.Get());
        check(list->Close(), "list close");
        ID3D12CommandList *lists[]{list.Get()};
        queue->ExecuteCommandLists(1, lists);
        wait();
        check(device->GetDeviceRemovedReason(), "device removed");
    }
    static D3D12_RESOURCE_BARRIER barrier(ID3D12Resource *resource, D3D12_RESOURCE_STATES before,
                                          D3D12_RESOURCE_STATES after) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition = {resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after};
        return b;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE cpu(unsigned slot) const {
        auto handle = views->GetCPUDescriptorHandleForHeapStart();
        handle.ptr += SIZE_T(slot) * increment;
        return handle;
    }
    ComPtr<ID3D12Resource> upload_buffer(const std::vector<std::uint32_t> &words) {
        auto buffer = make_buffer(device.Get(), words.size() * 4, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void *mapped = nullptr;
        check(buffer->Map(0, nullptr, &mapped), "upload map");
        std::memcpy(mapped, words.data(), words.size() * 4);
        buffer->Unmap(0, nullptr);
        return buffer;
    }
    void rewrite(ID3D12Resource *buffer, const std::vector<std::uint32_t> &words) {
        void *mapped = nullptr;
        check(buffer->Map(0, nullptr, &mapped), "rewrite map");
        std::memcpy(mapped, words.data(), words.size() * 4);
        buffer->Unmap(0, nullptr);
    }
    // A texture whose texel (x, y, slice) is f(x, y, slice), one mip.
    ComPtr<ID3D12Resource> texture(D3D12_RESOURCE_DIMENSION dimension, UINT width, UINT height, UINT slices,
                                   const std::function<Texel(int, int, int)> &f) {
        D3D12_RESOURCE_DESC td{};
        td.Dimension = dimension;
        td.Width = width;
        td.Height = height;
        td.DepthOrArraySize = static_cast<UINT16>(slices);
        td.MipLevels = 1;
        td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        td.SampleDesc.Count = 1;
        auto result = resource(device.Get(), td, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST);
        std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> footprints(slices);
        UINT64 total = 0;
        device->GetCopyableFootprints(&td, 0, slices, 0, footprints.data(), nullptr, nullptr, &total);
        auto upload = make_buffer(device.Get(), total, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        void *mapped = nullptr;
        check(upload->Map(0, nullptr, &mapped), "texture upload map");
        for (UINT s = 0; s < slices; ++s)
            for (UINT y = 0; y < height; ++y)
                for (UINT x = 0; x < width; ++x)
                    std::memcpy(static_cast<char *>(mapped) + footprints[s].Offset +
                                    y * footprints[s].Footprint.RowPitch + x * sizeof(Texel),
                                f(int(x), int(y), int(s)).data(), sizeof(Texel));
        upload->Unmap(0, nullptr);
        run([&](ID3D12GraphicsCommandList *l) {
            for (UINT s = 0; s < slices; ++s) {
                D3D12_TEXTURE_COPY_LOCATION src{upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT},
                    dst{result.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                src.PlacedFootprint = footprints[s];
                dst.SubresourceIndex = s;
                l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            }
            auto to_read = barrier(result.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            l->ResourceBarrier(1, &to_read);
        });
        return result;
    }
    void srv(unsigned slot, ID3D12Resource *resource_or_null, D3D12_SRV_DIMENSION dimension) {
        D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
        desc.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        desc.ViewDimension = dimension;
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        if (dimension == D3D12_SRV_DIMENSION_TEXTURE1D) desc.Texture1D.MipLevels = 1;
        else if (dimension == D3D12_SRV_DIMENSION_TEXTURE2D) desc.Texture2D.MipLevels = 1;
        else {
            desc.Texture2DArray.MipLevels = 1;
            desc.Texture2DArray.ArraySize = resource_or_null ? 2 : 1;
        }
        device->CreateShaderResourceView(resource_or_null, &desc, cpu(slot));
    }
    void raw_srv(unsigned slot, ID3D12Resource *buffer, UINT words) {
        D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        desc.Buffer.NumElements = words;
        desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
        device->CreateShaderResourceView(buffer, &desc, cpu(slot));
    }
    void raw_uav(unsigned slot, ID3D12Resource *buffer, UINT words) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        desc.Buffer.NumElements = words;
        desc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(buffer, nullptr, &desc, cpu(slot));
    }
};

// What the manifest says about the runtime-provided views and words.
struct Layout {
    int selector = -1, out = -1, tokens = -1, dims = -1, miss = -1;
    std::map<std::string, unsigned> words; // base1d ... null -> user data index
    unsigned srv_count = 0;
};
bool parse_manifest(const std::string &text, Layout &layout) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream words(line);
        std::vector<std::string> w;
        for (std::string token; words >> token;) w.push_back(token);
        if (w.size() >= 3 && w[0] == "srv") {
            ++layout.srv_count;
            const int n = std::stoi(w[1]);
            if (w[2] == "buf" && line == "srv " + w[1] + " buf table 0 0") layout.selector = n;
            if (w[2] == "heaptok" && w.size() == 3) layout.tokens = n;
            if (w[2] == "heaptokdims" && w.size() == 3) layout.dims = n;
        } else if (w.size() >= 3 && w[0] == "uav") {
            const int n = std::stoi(w[1]);
            if (w[2] == "heaptokmiss" && w.size() == 3) layout.miss = n;
            if (line == "uav " + w[1] + " table 0 32") layout.out = n;
        } else if (w.size() == 4 && w[0] == "udsrc" && w[2] == "heaptok")
            layout.words[w[3]] = static_cast<unsigned>(std::stoul(w[1]));
    }
    return layout.selector >= 0 && layout.out >= 0 && layout.tokens >= 0 && layout.dims >= 0 && layout.miss >= 0 &&
           (layout.words.size() == 5 || layout.words.size() == 7);
}

bool same_bits(const Texel &a, const Texel &b) { return std::memcmp(a.data(), b.data(), sizeof a) == 0; }

int run_mode(const std::wstring &sdk, const std::wstring &cache, const std::filesystem::path &marker, Gpu &gpu,
             const std::wstring &name, const std::wstring &) {
    Mode mode{};
    if (!make_mode(name, mode)) {
        std::puts("unknown mode");
        return 2;
    }
    const std::string label = std::string(name.begin(), name.end());
    bool hit = false;
    const auto program = x2w::prepare_direct_compute(marker, 0, false, cache, hit);
    std::string reason;
    const auto manifest = x2w::format_compute_runtime_manifest(program, &reason);
    Layout layout;
    const bool raw = mode.dim == Dim::raw;
    if (!manifest || !parse_manifest(*manifest, layout) || layout.words.size() != (raw ? 7u : 5u)) {
        std::printf("FAIL: the manifest does not name the token views and words (%s)\n%s\n", reason.c_str(),
                    manifest ? manifest->c_str() : "(none)");
        return 1;
    }
    std::printf("pass: %s the manifest names the token views and words\n", label.c_str());

    x2w::ShaderDxilCompiler compiler(sdk);
    auto pipeline = x2w::create_native_compute_pipeline(gpu.device.Get(), compiler, marker, 0, cache, true);
    if (pipeline.srv_count != layout.srv_count || pipeline.uav_count != 2) {
        std::printf("FAIL: pipeline srv=%u uav=%u, manifest srv=%u\n", pipeline.srv_count, pipeline.uav_count,
                    layout.srv_count);
        return 1;
    }

    // Resources. Descriptors below table_start are the host heap the shader indexes; the table follows.
    D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 128, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    check(gpu.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&gpu.views)), "view heap");
    gpu.tex1d = gpu.texture(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 4, 1, 1, [](int x, int, int) { return texel_1d(x); });
    gpu.tex2d = gpu.texture(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4, 4, 1, [](int x, int y, int) { return texel_2d(x, y); });
    gpu.tex2da = gpu.texture(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 4, 4, 2,
                             [](int x, int y, int s) { return texel_2da(x, y, s); });
    const auto dimension = mode.dim == Dim::d1 ? D3D12_SRV_DIMENSION_TEXTURE1D
                           : mode.dim == Dim::d2 ? D3D12_SRV_DIMENSION_TEXTURE2D : D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    std::vector<std::uint32_t> raw_1(raw_words_1), raw_2(raw_words_2);
    for (unsigned k = 0; k < raw_words_1; ++k) raw_1[k] = raw_word(1, k);
    for (unsigned k = 0; k < raw_words_2; ++k) raw_2[k] = raw_word(2, k);
    ComPtr<ID3D12Resource> raw_buffer_1, raw_buffer_2;
    if (raw) {
        // The raw views: slot raw_base + id; id 0 and 3 and the null slot are raw views without a resource.
        raw_buffer_1 = gpu.upload_buffer(raw_1);
        raw_buffer_2 = gpu.upload_buffer(raw_2);
        gpu.raw_srv(null_slot, nullptr, 1);
        for (unsigned id = 0; id < count; ++id)
            gpu.raw_srv(raw_base + id, id == 1 ? raw_buffer_1.Get() : id == 2 ? raw_buffer_2.Get() : nullptr,
                        id == 1 ? raw_words_1 : id == 2 ? raw_words_2 : 1);
    } else {
        gpu.srv(null_slot, nullptr, dimension);  // the null slot has the dimension of the instruction under test
        for (unsigned id = 0; id < count; ++id) {
            gpu.srv(base_1d + id, id == 3 ? gpu.tex1d.Get() : nullptr, D3D12_SRV_DIMENSION_TEXTURE1D);
            gpu.srv(base_2d + id, id == 1 ? gpu.tex2d.Get() : nullptr, D3D12_SRV_DIMENSION_TEXTURE2D);
            gpu.srv(base_2da + id, id == 2 ? gpu.tex2da.Get() : nullptr, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        }
    }
    gpu.selector = make_buffer(gpu.device.Get(), 16, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    const unsigned case_count = raw ? 9 : 8;
    std::vector<std::uint32_t> token_words(case_count * 8, 0xdeadbeefu);
    const std::uint32_t tokens[9][2] = {{magic, mode.valid_id}, {magic + 1, mode.valid_id}, {magic, count},
                                        {magic, 0xffffffffu},   {magic, mode.mismatch_id},
                                        {magic, 0x80000000u | mode.valid_id}, {magic, 0}, {0, 0}, {magic, 2}};
    for (unsigned c = 0; c < case_count; ++c) {
        token_words[c * 8] = tokens[c][0];
        token_words[c * 8 + 1] = tokens[c][1];
    }
    gpu.tokens = gpu.upload_buffer(token_words);
    // 1 + the SQ image dimension: 2D 2, 2D array 6, 1D 1; 0x20 a raw buffer view (ids 1 and 2), id 3 a 2D texture
    gpu.dims = gpu.upload_buffer(raw ? std::vector<std::uint32_t>{0, raw_dims_code, raw_dims_code, 2}
                                     : std::vector<std::uint32_t>{0, 2, 6, 1});
    gpu.output = make_buffer(gpu.device.Get(), lanes * sizeof(Texel), D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    gpu.misses = make_buffer(gpu.device.Get(), 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    gpu.readback = make_buffer(gpu.device.Get(), 1024, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    gpu.clear_output = gpu.upload_buffer(std::vector<std::uint32_t>(lanes * 4, sentinel));
    gpu.clear_misses = gpu.upload_buffer({0});
    // The table: t-registers first, then u-registers, as bind() lays it out.
    const unsigned uav_start = table_start + pipeline.srv_count;
    gpu.raw_srv(table_start + layout.selector, gpu.selector.Get(), 4);
    gpu.raw_srv(table_start + layout.tokens, gpu.tokens.Get(), static_cast<UINT>(token_words.size()));
    gpu.raw_srv(table_start + layout.dims, gpu.dims.Get(), 4);
    gpu.raw_uav(uav_start + layout.out, gpu.output.Get(), lanes * 4);
    gpu.raw_uav(uav_start + layout.miss, gpu.misses.Get(), 1);
    auto first = gpu.views->GetGPUDescriptorHandleForHeapStart();
    first.ptr += UINT64(table_start) * gpu.increment;
    const std::map<std::string, std::uint32_t> values{{"base1d", base_1d}, {"base2d", base_2d}, {"base2da", base_2da},
                                                      {"count", count}, {"null", null_slot}, {"baseraw", raw_base},
                                                      {"nullraw", null_slot}};

    auto dispatch = [&](unsigned address, std::vector<float> &out, std::uint32_t &missed) {
        gpu.rewrite(gpu.selector.Get(), {address, 0, 0, 0});
        gpu.run([&](ID3D12GraphicsCommandList *l) {
            D3D12_RESOURCE_BARRIER to_copy[2]{
                Gpu::barrier(gpu.output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
                Gpu::barrier(gpu.misses.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST)};
            l->ResourceBarrier(2, to_copy);
            l->CopyBufferRegion(gpu.output.Get(), 0, gpu.clear_output.Get(), 0, lanes * sizeof(Texel));
            l->CopyBufferRegion(gpu.misses.Get(), 0, gpu.clear_misses.Get(), 0, 4);
            D3D12_RESOURCE_BARRIER to_uav[2]{
                Gpu::barrier(gpu.output.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                Gpu::barrier(gpu.misses.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
            l->ResourceBarrier(2, to_uav);
            pipeline.bind(l, gpu.views.Get(), first, gpu.increment);
            // The b0 parameter follows the SRV and UAV tables; the token words are user data entries.
            for (const auto &[word, k] : layout.words) {
                const std::uint32_t value = values.at(word);
                l->SetComputeRoot32BitConstants(2, 1, &value, k);
            }
            l->Dispatch(groups, 1, 1);
            D3D12_RESOURCE_BARRIER to_source[2]{
                Gpu::barrier(gpu.output.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                Gpu::barrier(gpu.misses.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)};
            l->ResourceBarrier(2, to_source);
            l->CopyBufferRegion(gpu.readback.Get(), 0, gpu.output.Get(), 0, lanes * sizeof(Texel));
            l->CopyBufferRegion(gpu.readback.Get(), 512, gpu.misses.Get(), 0, 4);
            D3D12_RESOURCE_BARRIER back[2]{
                Gpu::barrier(gpu.output.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                Gpu::barrier(gpu.misses.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
            l->ResourceBarrier(2, back);
        });
        void *mapped = nullptr;
        D3D12_RANGE range{0, 1024};
        check(gpu.readback->Map(0, &range, &mapped), "readback map");
        out.resize(lanes * 4);
        std::memcpy(out.data(), mapped, lanes * sizeof(Texel));
        std::memcpy(&missed, static_cast<char *>(mapped) + 512, 4);
        D3D12_RANGE written{};
        gpu.readback->Unmap(0, &written);
    };

    const char *const cases[9] = {"valid", "wrong_magic", "id_at_count", "id_max", "dims_mismatch", "content_token",
                                  "id_zero", "no_token", "second_view"};
    for (unsigned c = 0; c < case_count; ++c) {
        std::vector<float> out;
        std::uint32_t missed = 0;
        dispatch(c * 32, out, missed);
        const bool valid_case = c == 0 || (raw && c == 8);
        for (unsigned lane = 0; raw && lane < lanes; ++lane) {
            // Results as dwords: the buffer data are not floats.
            const auto expected_words = valid_case ? raw_expected(c == 8 ? 2 : 1, lane, mode.scalar)
                                                   : std::array<std::uint32_t, 4>{};
            std::array<std::uint32_t, 4> got_words;
            std::memcpy(got_words.data(), &out[lane * 4], sizeof got_words);
            if (got_words != expected_words) {
                std::printf("FAIL: %s %s: lane %u is (%08x, %08x, %08x, %08x), expected (%08x, %08x, %08x, %08x)\n",
                            label.c_str(), cases[c], lane, got_words[0], got_words[1], got_words[2], got_words[3],
                            expected_words[0], expected_words[1], expected_words[2], expected_words[3]);
                return 1;
            }
        }
        Texel sentinel_texel;
        std::memcpy(sentinel_texel.data(), std::vector<std::uint32_t>(4, sentinel).data(), sizeof sentinel_texel);
        for (unsigned lane = 0; !raw && lane < lanes; ++lane) {
            // An inactive lane does not store: its output keeps the sentinel the dispatch started with.
            const Texel expected = lane < mode.first_active ? sentinel_texel
                                   : c == 0 ? mode.expected : Texel{0, 0, 0, 0};
            Texel got;
            std::memcpy(got.data(), &out[lane * 4], sizeof got);
            if (!same_bits(got, expected)) {
                std::printf("FAIL: %s %s: lane %u is (%g, %g, %g, %g), expected (%g, %g, %g, %g)\n", label.c_str(),
                            cases[c], lane, got[0], got[1], got[2], got[3], expected[0], expected[1], expected[2],
                            expected[3]);
                return 1;
            }
        }
        // One per wave with an active lane; a wave with EXEC = 0 counts nothing.
        const std::uint32_t expected_misses = valid_case || mode.first_active >= lanes ? 0 : groups;
        if (missed != expected_misses) {
            std::printf("FAIL: %s %s: %u misses, expected %u (one per wave with an active lane)\n", label.c_str(),
                        cases[c], missed, expected_misses);
            return 1;
        }
        std::printf("pass: %s %s: %s in all %u lanes, %u misses (%u waves)\n", label.c_str(), cases[c],
                    valid_case ? (raw ? "the dwords of the view" : "the texel of the view")
                               : (raw ? "zeros" : "the null texel"),
                    lanes, missed, groups);
    }
    return 0;
}
} // namespace

int wmain(int argc, wchar_t **argv) {
    if (argc != 6) {
        std::fputs("usage: native_heap_token_texture SDK CACHE REQ.c67 ADAPTER MODE\n", stderr);
        return 2;
    }
    Gpu gpu;
    try {
        if (int skip = gpu.open(argv[4])) return skip;
        return run_mode(argv[1], argv[2], argv[3], gpu, argv[5], argv[4]);
    } catch (const std::exception &error) {
        std::printf("setup error: %s\n", error.what());
        return 4;
    }
}
