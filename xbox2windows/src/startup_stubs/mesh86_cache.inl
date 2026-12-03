#include "mesh86_psless_null_pixel.h"

// Include after d3d12_draw.inl to reuse its cache and title-memory helpers.
namespace {
// A desktop Shader4ComponentMapping: the always-set bit, nothing above it, and each of the four 3-bit selectors
// naming a component (0-3), zero (4) or one (5).
bool mesh86_component_mapping(UINT mapping)
{
    if (mapping >> 13 || !(mapping & D3D12_SHADER_COMPONENT_MAPPING_ALWAYS_SET_BIT_AVOIDING_ZEROMEM_MISTAKES)) return false;
    for (UINT component = 0; component < 4; ++component)
        if (((mapping >> (3 * component)) & 7u) > D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1) return false;
    return true;
}
// How a shader reads a typed buffer view of this format: 'f' as float (FLOAT, UNORM and SNORM), 'u' as uint,
// 'i' as int; 0 for a format that is not a typed buffer format.
char mesh86_read_class(DXGI_FORMAT format)
{
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32_FLOAT: case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R16G16B16A16_SNORM: case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R11G11B10_FLOAT: case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_SNORM: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R16_SNORM: case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8_SNORM:
        return 'f';
    case DXGI_FORMAT_R32G32B32A32_UINT: case DXGI_FORMAT_R32G32B32_UINT: case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R32G32_UINT: case DXGI_FORMAT_R10G10B10A2_UINT: case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R16G16_UINT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R8G8_UINT: case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R8_UINT:
        return 'u';
    case DXGI_FORMAT_R32G32B32A32_SINT: case DXGI_FORMAT_R32G32B32_SINT: case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_SINT: case DXGI_FORMAT_R8G8B8A8_SINT: case DXGI_FORMAT_R16G16_SINT: case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8_SINT: case DXGI_FORMAT_R16_SINT: case DXGI_FORMAT_R8_SINT:
        return 'i';
    default:
        return 0;
    }
}
// The typed null bound for a slot whose view is unusable, in the window's read type.
DXGI_FORMAT mesh86_null_format(char read_class)
{
    return read_class == 'u' ? DXGI_FORMAT_R32G32B32A32_UINT : read_class == 'i' ? DXGI_FORMAT_R32G32B32A32_SINT
                                                                                 : DXGI_FORMAT_R32G32B32A32_FLOAT;
}
// A published heap-buffer window holds at most this many slots and ends below the slot limit (one private heap of
// first + count descriptors is created per distinct window and recording).
constexpr UINT mesh86_heap_window_max = 64;
constexpr UINT mesh86_heap_slot_limit = 1u << 16;

UINT mesh86_word(const unsigned char* data)
{
    UINT value;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

bool xbox_mesh86_container(const std::vector<unsigned char>& code, UINT expected_kind)
{
    const auto* data = code.data();
    const std::size_t bytes = code.size();
    if (bytes < 32 || std::memcmp(data, "DXBC", 4) || mesh86_word(data + 24) != bytes)
        return false;
    const std::size_t parts = mesh86_word(data + 28);
    if (parts > (bytes - 32) / 4) return false;
    bool native = false;
    for (std::size_t i = 0; i < parts; ++i) {
        const std::size_t part = mesh86_word(data + 32 + 4 * i);
        if (part < 32 + 4 * parts || part > bytes - 8) return false;
        const std::size_t size = mesh86_word(data + part + 4);
        if (size > bytes - part - 8) return false;
        if (std::memcmp(data + part, "DXIL", 4)) continue;
        if (native || size < 36) return false;
        const auto* program = data + part + 8;
        if (mesh86_word(program) >> 16 != expected_kind) return false;
        std::size_t table = 24;
        while (table <= size - 12 && std::memcmp(program + table, "XDAT", 4)) table += 4;
        if (table > size - 12) return false;
        const std::size_t count = mesh86_word(program + table + 4);
        if (count > (size - table - 12) / 12) return false;
        const std::size_t end = table + 12 + 12 * count;
        for (std::size_t entry = table + 12; entry < end; entry += 12) {
            if (mesh86_word(program + entry) != 13) continue;
            const std::size_t start = mesh86_word(program + entry + 4);
            const std::size_t length = mesh86_word(program + entry + 8);
            if (native || start < end || start > size || length < 24 || length > size - start ||
                std::memcmp(program + start, "XBCH", 4)) return false;
            native = true;
        }
        if (!native) return false;
    }
    return native;
}

struct Mesh86Request {
    const Wrapper* root{};
    std::size_t root_offset{}, ms_offset{}, ps_offset{};
    std::vector<unsigned char> ms, ps, stream;
};

bool mesh_software_adapter()
{
    x2w_startup::ComPtr<IDXGIFactory4> factory;
    x2w_startup::ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc{};
    const auto luid = device_of(the_device)->GetAdapterLuid();
    return SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()))) &&
        SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(adapter.GetAddressOf()))) &&
        SUCCEEDED(adapter->GetDesc1(&desc)) &&
        ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) || (desc.VendorId == 0x1414 && desc.DeviceId == 0x008c));
}

// Both mesh paths refuse a depth-only profile on a software adapter.
bool mesh_hardware_depth()
{
    x2w_startup::ComPtr<IDXGIFactory4> factory;
    x2w_startup::ComPtr<IDXGIAdapter1> adapter;
    DXGI_ADAPTER_DESC1 desc{};
    const auto luid = device_of(the_device)->GetAdapterLuid();
    return SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(factory.GetAddressOf()))) &&
        SUCCEEDED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(adapter.GetAddressOf()))) &&
        SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
        !(desc.VendorId == 0x1414 && desc.DeviceId == 0x008c);
}

void mesh86_clear_state_padding(unsigned char* record, UINT type, std::size_t size)
{
    constexpr std::size_t tag_size = sizeof(UINT);
    if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND) {
        constexpr auto targets = tag_size + offsetof(D3D12_BLEND_DESC, RenderTarget);
        constexpr auto stride = sizeof(D3D12_RENDER_TARGET_BLEND_DESC);
        constexpr auto fields = offsetof(D3D12_RENDER_TARGET_BLEND_DESC, RenderTargetWriteMask) + 1;
        static_assert(stride == 40 && fields == 37);
        for (UINT i = 0; i < 8; ++i)
            std::memset(record + targets + i * stride + fields, 0, stride - fields);
        constexpr auto used = tag_size + sizeof(D3D12_BLEND_DESC);
        std::memset(record + used, 0, size - used);
    } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL ||
               type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1) {
        constexpr auto masks = offsetof(D3D12_DEPTH_STENCIL_DESC, StencilWriteMask) + 1;
        constexpr auto faces = offsetof(D3D12_DEPTH_STENCIL_DESC, FrontFace);
        static_assert(masks == offsetof(D3D12_DEPTH_STENCIL_DESC1, StencilWriteMask) + 1 &&
                      faces == offsetof(D3D12_DEPTH_STENCIL_DESC1, FrontFace));
        std::memset(record + tag_size + masks, 0, faces - masks);
        const auto used = tag_size + (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL
            ? sizeof(D3D12_DEPTH_STENCIL_DESC) : sizeof(D3D12_DEPTH_STENCIL_DESC1));
        std::memset(record + used, 0, size - used);
    } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC) {
        constexpr auto used = tag_size + sizeof(DXGI_SAMPLE_DESC);
        std::memset(record + used, 0, size - used);
    }
}

// Parse the entire stream and keep a pointer-free copy. The shared tag is only
// recognized as Xbox MS when its shader container declares mesh and native code.
bool mesh86_request(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, Mesh86Request& result, bool& recognized)
{
    const auto bytes = desc.SizeInBytes;
    if (bytes < 16 || bytes > 0x2000 || bytes % 8 ||
        !x2w_local::readable(desc.pPipelineStateSubobjectStream, bytes)) return false;
    result.stream.resize(bytes);
    if (!copy_title_bytes(result.stream.data(), desc.pPipelineStateSubobjectStream, bytes)) return false;
    UINT seen = 0;
    for (std::size_t offset = 0; offset < bytes;) {
        auto* record = result.stream.data() + offset;
        const UINT type = mesh86_word(record);
        const bool mesh = type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS; // Xbox MS tag 24.
        const auto size = mesh ? 24 : type < std::size(stream_sizes) ? stream_sizes[type] : 0;
        if (!size || size > bytes - offset || (seen & (1u << type))) return false;
        seen |= 1u << type;
        auto* payload = record + 8;
        if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE) {
            const void* root;
            std::memcpy(&root, payload, sizeof(root));
            result.root = as_wrapper(root);
            result.root_offset = offset;
            std::memset(payload, 0, sizeof(root));
        } else if (mesh || type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS) {
            D3D12_SHADER_BYTECODE source;
            std::memcpy(&source, payload, sizeof(source));
            if (!source.BytecodeLength) {
                if (mesh || source.pShaderBytecode) return false;
                result.ps_offset = offset;
            } else {
                if (!readable_shader_container(source)) return false;
                auto& stage = mesh ? result.ms : result.ps;
                stage.resize(source.BytecodeLength);
                if (!copy_title_bytes(stage.data(), source.pShaderBytecode, stage.size()) ||
                    !xbox_mesh86_container(stage, mesh ? 13 : 0)) return false;
                if (mesh) {
                    result.ms_offset = offset;
                    recognized = true;
                } else {
                    result.ps_offset = offset;
                }
            }
            std::memset(payload, 0, sizeof(source));
        } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT ||
                   type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT ||
                   type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO) {
            auto* end = record + size;
            if (std::any_of(payload, end, [](unsigned char value) { return value != 0; }))
                return false;
        } else if (type >= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS &&
                   type <= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS) {
            if (std::any_of(payload, record + size, [](unsigned char value) { return value != 0; }))
                return false;
        } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING) {
            return false;
        }
        // Alignment padding following the tag is outside the key's ABI.
        if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE || mesh ||
            (type >= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS && type <= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS))
            std::memset(record + 4, 0, 4);
        mesh86_clear_state_padding(record, type, size);
        offset += size;
    }
    return recognized && result.root && result.root->own().kind == root_signature_kind;
}

x2w_startup::ComPtr<ID3D12RootSignature> mesh86_texture_root(
    ID3D12Device* device, const std::vector<unsigned char>& blob, UINT& map_parameter)
{
    x2w_startup::ComPtr<ID3D12VersionedRootSignatureDeserializer> parser;
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* source = nullptr;
    if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(blob.data(), blob.size(), IID_PPV_ARGS(&parser))) ||
        FAILED(parser->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &source)))
        return {};
    auto layout = source->Desc_1_1;
    std::vector<D3D12_ROOT_PARAMETER1> parameters;
    if (layout.NumParameters) parameters.assign(layout.pParameters, layout.pParameters + layout.NumParameters);
    const D3D12_DESCRIPTOR_RANGE1 range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 1,
                                       D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS, 0};
    D3D12_ROOT_PARAMETER1 map{};
    map.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    map.DescriptorTable = {1, &range};
    map.ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
    map_parameter = layout.NumParameters;
    parameters.push_back(map);
    layout.NumParameters = static_cast<UINT>(parameters.size());
    layout.pParameters = parameters.data();
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned{};
    versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    versioned.Desc_1_1 = layout;
    x2w_startup::ComPtr<ID3DBlob> serialized;
    if (FAILED(D3D12SerializeVersionedRootSignature(&versioned, &serialized, nullptr))) return {};
    x2w_startup::ComPtr<ID3D12RootSignature> root;
    if (FAILED(device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(),
                                           IID_PPV_ARGS(&root)))) return {};
    return root;
}

}  // namespace

#ifdef X2W_NATIVE_SHADERS
#include "startup_stubs/native_mesh86.inl"

namespace {
// Profile 6 stores the translator's binding plan below its marker.  The plan
// names only root parameters the guest signature already declares; the root
// and every SRV are rebuilt at draw time by bind_native_mesh86, which resolves
// each record and refuses an unusable view instead of binding garbage.
bool parse_published_mesh86_plan(const std::string& text, std::size_t at,
    const std::vector<RootParameter>& guest, std::shared_ptr<NativeMesh86Bindings>& plan_out,
    x2w_startup::ComPtr<ID3D12RootSignature>& root_out, char* why, std::size_t why_size)
{
    std::vector<x2w::ComputeConstants> constants;
    std::vector<x2w::ComputeViewBinding> views;
    while (at < text.size()) {
        const auto end = text.find('\n', at);
        if (end == std::string::npos) {
            std::snprintf(why, why_size, "profile-6 plan has no final newline");
            return false;
        }
        const std::string line = text.substr(at, end - at);
        at = end + 1;
        unsigned root = 0, count = 0, reg = 0, param = 0, offset = 0, bytes = 0, kind = 0, dim = 0;
        if (std::sscanf(line.c_str(), "constant %u %u", &root, &count) == 2) {
            if (root >= guest.size() || guest[root].type != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ||
                !count || count > 8 || guest[root].constants_count != count) {
                std::snprintf(why, why_size, "profile-6 constant block disagrees with the guest root");
                return false;
            }
            for (const auto& block : constants)
                if (block.root_parameter == root) {
                    std::snprintf(why, why_size, "profile-6 duplicates a constant block");
                    return false;
                }
            constants.push_back({root, 0, count});
        } else if (std::sscanf(line.c_str(), "srv %u %u %u %u %u %u", &reg, &param, &offset, &bytes, &kind, &dim) == 6) {
            if (reg != views.size() || views.size() >= 64 || param >= guest.size()) {
                std::snprintf(why, why_size, "profile-6 SRV plan is not a contiguous t0..tN-1 list");
                return false;
            }
            const auto& parameter = guest[param];
            if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
                if (offset % 32 || offset / 32 >= 1u << 20) {
                    std::snprintf(why, why_size, "profile-6 table record is outside the runtime bound");
                    return false;
                }
            } else if (parameter.type != D3D12_ROOT_PARAMETER_TYPE_SRV || offset) {
                std::snprintf(why, why_size, "profile-6 SRV names a non-SRV root parameter");
                return false;
            }
            if (!bytes || bytes > 1u << 20 || dim > 8 ||
                (kind != 0 && kind != 4 && kind != 10 && kind != 18 && kind != 26)) {
                std::snprintf(why, why_size, "profile-6 SRV has an unsupported extent, kind or dimension");
                return false;
            }
            x2w::ComputeViewBinding view{};
            view.kind = static_cast<x2w::ComputeViewKind>(kind);
            view.root_parameter = param;
            view.byte_offset = offset;
            view.shader_register = reg;
            view.required_bytes = bytes;
            view.array_count = 1;
            view.image_dimension = dim;
            views.push_back(view);
        } else {
            std::snprintf(why, why_size, "profile-6 marker has an unsupported plan line");
            return false;
        }
    }
    if (views.empty()) {
        std::snprintf(why, why_size, "profile-6 marker has no SRV binding");
        return false;
    }
    try {
        auto plan = std::make_shared<NativeMesh86Bindings>();
        plan->mesh.constants = constants;
        plan->mesh.views = views;
        x2w::NativeComputeShader mesh;
        mesh.constants = constants;
        mesh.bindings = views;
        x2w::NativeComputeShader pixel;
        root_out = make_native_mesh86_root(device_of(the_device), guest, mesh, pixel, *plan);
        plan_out = std::move(plan);
    } catch (const std::exception& error) {
        std::snprintf(why, why_size, "profile-6 root creation failed: %s", error.what());
        return false;
    }
    return true;
}
}  // namespace
#endif

namespace {
ID3D12PipelineState* try_cached_mesh86(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, char* why, std::size_t why_size,
                                      IndirectGraphicsPipeline& graphics, bool& recognized, u64& published_key)
{
    wchar_t path[MAX_PATH];
    if (!cache_path(path, L"req_", 0, L".m86")) return nullptr;
    Mesh86Request request;
    if (!mesh86_request(desc, request, recognized)) {
        if (recognized) std::snprintf(why, why_size, "slot86 mesh stream has unsupported subobjects, stages or root");
        return nullptr;
    }
    std::vector<unsigned char> root_blob;
    {
        AcquireSRWLockShared(&note_lock);
        if (const auto root = root_blobs().find(request.root); root != root_blobs().end()) root_blob = root->second;
        ReleaseSRWLockShared(&note_lock);
    }
    if (root_blob.empty()) {
        std::snprintf(why, why_size, "slot86 mesh creation root has no recorded blob");
        return nullptr;
    }
    constexpr char revision[] = "x2w-startup-mesh-86-1";
    auto key = fnv_bytes(revision, sizeof(revision) - 1);
    for (const auto* part : {&request.ms, &request.ps, &root_blob, &request.stream}) key = fnv_part(*part, key);
    static SRWLOCK lock = SRWLOCK_INIT;
    const unsigned char none = 0;
    const x2w_startup::RequestPublisher::Part parts[]{
        {L".ps86", request.ps.empty() ? &none : request.ps.data(), request.ps.size()},
        {L".root", root_blob.data(), root_blob.size()},
        {L".stream86", request.stream.data(), request.stream.size()},
        {L".m86", request.ms.data(), request.ms.size()},
    };
    if (sync_mesh_requests()) {
        // X2W_SYNC_MESH_REQUESTS=1: every creation writes its request under the lock, as before the publisher.
        x2w_startup::ExclusiveNoteLock guard(lock);
        for (const auto& part : parts)
            if (!publish_shader_request(key, part.extension, part.data, part.bytes)) {
                std::snprintf(why, why_size, "slot86 mesh request %016llx publication failed", key);
                return nullptr;
            }
    } else {
        // The request is written on the publisher's thread; until the translator answers it the creation below finds
        // no marker and reports it pending, the same answer a creation gave while its own write was in progress.
        publish_mesh_request(key, parts, std::size(parts));
    }
    x2w_startup::ExclusiveNoteLock guard(lock);
    published_key = key;
    const auto* params = root_info(request.root);
    // Only the resource heap can be indexed, and only through a published heap-buffer window (bind_mesh86_heap). The
    // window's publisher proves the stages never read the sampler heap, so a root may also allow sampler indexing.
    const UINT heap_flags = root_heap_flags(request.root);
    constexpr UINT resource_heap = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    if ((heap_flags & ~(resource_heap | UINT{D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED})) ||
        (heap_flags && !(heap_flags & resource_heap))) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: root heap indexing (0x%x) has no verified binding", key, heap_flags);
        return nullptr;
    }
    if (!params || !request.root->own().real || params->size() > 16) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: untracked root", key);
        return nullptr;
    }
#ifdef X2W_NATIVE_SHADERS
    if (heap_flags && !request.ps.empty() && x2w_local::env_on("X2W_NATIVE_MESH86")) {
        if (auto* native = create_native_mesh86(request, root_blob, *params, path, key, why, why_size, graphics))
            return native;
        if (*why) return nullptr;
    }
#endif
    WIN32_FILE_ATTRIBUTE_DATA marker{};
    if (!cache_path(path, L"", key, L".mesh86.txt") || !GetFileAttributesExW(path, GetFileExInfoStandard, &marker)) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx pending", key);
        return nullptr;
    }
    x2w_startup::ComPtr<ID3DBlob> ms, ps;
    const auto load_stage = [&](const wchar_t* ext, x2w_startup::ComPtr<ID3DBlob>& stage) {
        WIN32_FILE_ATTRIBUTE_DATA info{};
        return cache_path(path, L"", key, ext) && GetFileAttributesExW(path, GetFileExInfoStandard, &info) &&
            !info.nFileSizeHigh && info.nFileSizeLow <= 1u << 20 &&
            SUCCEEDED(D3DReadFileToBlob(path, stage.GetAddressOf()));
    };
    if (!load_stage(L".ms.cso", ms) || (!request.ps.empty() && !load_stage(L".ps.cso", ps))) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: incomplete bytecode", key);
        return nullptr;
    }
    const D3D12_SHADER_BYTECODE mesh{ms->GetBufferPointer(), ms->GetBufferSize()};
    D3D12_SHADER_BYTECODE pixel = ps ? D3D12_SHADER_BYTECODE{ps->GetBufferPointer(), ps->GetBufferSize()} :
        D3D12_SHADER_BYTECODE{};
    if (desktop_dxil_mesh_stage(mesh) != DxilMeshStage::mesh ||
        (ps && desktop_dxil_mesh_stage(pixel) != DxilMeshStage::pixel)) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: cache key, stage or bytecode mismatch", key);
        return nullptr;
    }
    std::string ready;
    if (!cache_path(path, L"", key, L".mesh86.txt") || marker.nFileSizeHigh || marker.nFileSizeLow > 64u << 10 ||
        !read_text(path, ready)) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx pending", key);
        return nullptr;
    }
    const bool psless_srv = ready.rfind("x2w-mesh86 6 ", 0) == 0;
    // In-box WARP removes the device when a mesh pipeline with no pixel stage dispatches into
    // depth. An empty pixel stage preserves the absence of color writes and completes depth.
    if (psless_srv && mesh_software_adapter()) {
        pixel = {mesh86_psless_null_pixel, sizeof(mesh86_psless_null_pixel)};
        static LONG fallback_logged;
        if (first_calls(fallback_logged, 1))
            log("x2w-render slot86 mesh: WARP depth-only profile uses the empty pixel-stage fallback");
    }
    if (pixel.pShaderBytecode && desktop_dxil_mesh_stage(pixel) != DxilMeshStage::pixel) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: invalid pixel-stage fallback", key);
        return nullptr;
    }
    constexpr std::string_view constants_marker = "x2w-mesh86 4 ";
    bool constants_only = false;
    bool texture_map = false;
    UINT srv_root = UINT_MAX;
    UINT heap_first = 0, heap_count = 0;
    char heap_type[4] = "";
    UINT map_parameter = UINT_MAX;
    x2w_startup::ComPtr<ID3D12RootSignature> mapped_root;
    x2w_startup::ComPtr<ID3D12RootSignature> published_root;
#ifdef X2W_NATIVE_SHADERS
    std::shared_ptr<NativeMesh86Bindings> published_plan;
#endif
    if (psless_srv) {
        if (!request.ps.empty()) {
            std::snprintf(why, why_size, "slot86 mesh request %016llx: PS-less profile has a pixel stage", key);
            return nullptr;
        }
        unsigned version = 0;
        unsigned long long marker_key = 0, marker_mesh = 0, marker_pixel = 0;
        int consumed = 0;
        if (std::sscanf(ready.c_str(), "x2w-mesh86 %u %llx %llx %llx%n", &version, &marker_key, &marker_mesh,
                        &marker_pixel, &consumed) != 4 || version != 6 || marker_key != key ||
            marker_mesh != fnv_bytes(mesh.pShaderBytecode, mesh.BytecodeLength) || marker_pixel ||
            consumed <= 0 || static_cast<std::size_t>(consumed) >= ready.size() || ready[consumed] != '\n') {
            std::snprintf(why, why_size, "slot86 mesh request %016llx: cache key, stage or bytecode mismatch", key);
            return nullptr;
        }
#ifdef X2W_NATIVE_SHADERS
        if (!parse_published_mesh86_plan(ready, static_cast<std::size_t>(consumed) + 1, *params, published_plan,
                                         published_root, why, why_size))
            return nullptr;
#else
        std::snprintf(why, why_size, "slot86 mesh request %016llx: profile 6 needs the native shader compiler", key);
        return nullptr;
#endif
    } else {
    constants_only = !heap_flags && ready.compare(0, constants_marker.size(), constants_marker) == 0;
    texture_map = heap_flags && ready.rfind("x2w-mesh86 5 ", 0) == 0;
    // A wide heap root has sampler indexing or parameters other than constants; it needs a constants-only marker.
    bool wide_heap_root = (heap_flags & D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED) != 0;
    for (UINT i = 0; i < params->size(); ++i) {
        const auto& parameter = (*params)[i];
        if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS &&
            parameter.constants_count && parameter.constants_count <= 8) continue;
        // The proof leaves unused descriptor tables and root descriptors unset.
        if ((heap_flags || constants_only) && parameter.type != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
            wide_heap_root = true;
            continue;
        }
        if (!heap_flags &&(mesh_xmem_handoff() || mesh_xmem_loose_srv()) && srv_root == UINT_MAX &&
            parameter.type == D3D12_ROOT_PARAMETER_TYPE_SRV &&
            parameter.shader_register == 0 && parameter.space == 0 && !request.ps.empty()) {
            srv_root = i;
            continue;
        }
        std::snprintf(why, why_size, "slot86 mesh request %016llx: root bindings outside supported profile", key);
        return nullptr;
    }
    // Profile 3 names the resource-heap slots [first, first + count) the desktop stages may index and the one type
    // (f32, u32 or i32) they read every slot as. A wide root needs a completed binding proof.
    constexpr std::string_view proof_suffix = " constants-only\n";
    const bool proven = ready.size() >= proof_suffix.size() &&
        ready.compare(ready.size() - proof_suffix.size(), proof_suffix.size(), proof_suffix) == 0;
    if (heap_flags && !texture_map && wide_heap_root && !proven) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: wide heap root requires a constants-only heap-buffer window", key);
        return nullptr;
    }
    if (heap_flags && !texture_map) {
        const auto at = ready.find(" heap-buffer ");
        if (at == std::string::npos ||
            std::sscanf(ready.c_str() + at, " heap-buffer %u %u %3s", &heap_first, &heap_count, heap_type) != 3 ||
            (std::strcmp(heap_type, "f32") && std::strcmp(heap_type, "u32") && std::strcmp(heap_type, "i32")) ||
            !heap_count || heap_count > mesh86_heap_window_max || heap_first > mesh86_heap_slot_limit - heap_count) {
            std::snprintf(why, why_size, "slot86 mesh request %016llx: heap-indexed root requires a published heap-buffer window", key);
            return nullptr;
        }
    }
    char suffix[64] = "";
    if (heap_flags && !texture_map)
        std::snprintf(suffix, sizeof(suffix), " heap-buffer %u %u %s%s", heap_first, heap_count, heap_type,
                      proven ? " constants-only" : "");
    else if (srv_root != UINT_MAX) std::snprintf(suffix, sizeof(suffix), " srv 0 0 4");
    char expected[128];
    std::snprintf(expected, sizeof(expected), "x2w-mesh86 %u %016llx %016llx %016llx%s\n",
        texture_map ? 5u : heap_flags ? 3u : constants_only ? 4u : srv_root == UINT_MAX ? 1u : 2u, key,
        fnv_bytes(mesh.pShaderBytecode, mesh.BytecodeLength),
        ps ? fnv_bytes(pixel.pShaderBytecode, pixel.BytecodeLength) : 0, suffix);
    if (ready != expected) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: cache key, stage or bytecode mismatch", key);
        return nullptr;
    }
    }
    if (!ps && !psless_srv && !mesh_hardware_depth()) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: depth-only requires a physical adapter", key);
        return nullptr;
    }
    const UINT tag = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS;
    std::memcpy(request.stream.data() + request.ms_offset, &tag, sizeof(tag));
    std::memcpy(request.stream.data() + request.ms_offset + 8, &mesh, sizeof(mesh));
    if (pixel.pShaderBytecode && !request.ps_offset) {
        std::snprintf(why, why_size, "slot86 mesh request %016llx: pixel-stage fallback has no stream slot", key);
        return nullptr;
    }
    if (pixel.pShaderBytecode)
        std::memcpy(request.stream.data() + request.ps_offset + 8, &pixel, sizeof(pixel));
    std::memcpy(request.stream.data() + request.root_offset + 8, &request.root, sizeof(request.root));
    const D3D12_PIPELINE_STATE_STREAM_DESC desktop{request.stream.size(), request.stream.data()};
    bool compute = false;
    ID3D12RootSignature* pipeline_root = nullptr;
    auto* original_root = static_cast<ID3D12RootSignature*>(request.root->own().real);
    if (texture_map) {
        x2w_startup::ComPtr<ID3D12Device> device;
        if (FAILED(original_root->GetDevice(IID_PPV_ARGS(&device))) ||
            !(mapped_root = mesh86_texture_root(device.Get(), root_blob, map_parameter))) {
            std::snprintf(why, why_size, "slot86 mesh request %016llx: cannot extend root for Texture1D slot map", key);
            return nullptr;
        }
    }
    ID3D12RootSignature* desktop_root = original_root;
    if (texture_map) desktop_root = mapped_root.Get();
#ifdef X2W_NATIVE_SHADERS
    if (psless_srv) desktop_root = published_root.Get();
#endif
    auto* result = build_stream_pipeline(&desktop, why, why_size, compute, graphics, pipeline_root,
        desktop_root);
    if (result) {
        graphics.cached_srv_root = srv_root;
        graphics.cached_heap_first = heap_first;
        graphics.cached_heap_count = heap_count;
        graphics.cached_heap_class = heap_type[0];
        graphics.texture_map_root = psless_srv ? std::move(published_root) : std::move(mapped_root);
        graphics.texture_map_guest_root = (texture_map || psless_srv) ? original_root : nullptr;
        graphics.texture_map_parameter = psless_srv ? UINT_MAX : map_parameter;
        graphics.synthetic_root = psless_srv;
#ifdef X2W_NATIVE_SHADERS
        graphics.native_mesh86 = published_plan;
#endif
    }
    static LONG loaded;
    if (result && first_calls(loaded, 24))
        log("x2w-render slot86 mesh %016llx: cached pipeline loaded, %u color targets, depth format %u, heap window %u+%u",
            key, graphics.cached_target_count, static_cast<UINT>(graphics.cached_depth), heap_first, heap_count);
    return result;
}
}  // namespace

// The slot 86 texture-map upload. bind_mesh86_texture_map uses it, and the budget fixture calls it
// through x2w_budget_mesh86_upload_for_test.
HRESULT create_mesh86_map_upload(ID3D12Device* device, UINT64 map_bytes, ID3D12Resource** out)
{
    if (out) *out = nullptr;
    if (!out || !device || !map_bytes) return E_INVALIDARG;
    const D3D12_HEAP_PROPERTIES upload{D3D12_HEAP_TYPE_UPLOAD};
    const D3D12_RESOURCE_DESC buffer{D3D12_RESOURCE_DIMENSION_BUFFER, 0, map_bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
                                    {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
    ID3D12Resource* created = nullptr;
    const HRESULT hr = device->CreateCommittedResource(&upload, D3D12_HEAP_FLAG_NONE, &buffer,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&created));
    if (FAILED(hr)) return hr;
    x2w_budget::committed(device, created, D3D12_HEAP_TYPE_UPLOAD, x2w_budget::upload_mesh86);
    *out = created;
    return S_OK;
}

const char* bind_mesh86_texture_map(Wrapper* self, Pass& pass, ID3D12GraphicsCommandList* list) try
{
    const auto& pso = pass.indirect_graphics;
    const UINT slots = pass.mesh_heap_slots;
    constexpr UINT max_logical_slots = 2u << 20; // Up to 32 MiB of 16-byte records.
    if (!pso.texture_map_root || pso.texture_map_parameter == UINT_MAX ||
        !slots || slots > max_logical_slots)
        return "slot86 Texture1D map needs a bounded shader-visible guest heap";
    const UINT64 view_bytes = UINT64{slots} * 32;
    const auto entries = pass.title_view_heap.record(0, view_bytes);
    if (!entries || !x2w_local::readable(reinterpret_cast<const void*>(entries), view_bytes))
        return "slot86 Texture1D map cannot read the guest descriptor span";
    auto* device = device_of(self->own().list_device);
    std::vector<std::array<UINT, 4>> records(slots + 1);
    std::vector<Mesh86HeapEntry> physical;
    std::unordered_set<ID3D12Resource*> address_uploads;
    for (UINT slot = 0; slot < slots; ++slot) {
        UINT words[8];
        std::memcpy(words, reinterpret_cast<const void*>(entries + UINT64{slot} * 32), sizeof(words));
        if (words[0] != view_token_magic) {
            if ((words[3] >> 28) == 8) return "slot86 Texture1D map has an unresolved hardware image descriptor";
            continue;
        }
        ViewRecord record{};
        if (!token_view(words, record) || record.slot != 18 ||
            record.desc_bytes < sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC))
            continue;
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        std::memcpy(&view, record.desc, sizeof(view));
        if (view.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE1D || !record.resource) continue;
        auto* owner = as_wrapper(reinterpret_cast<const void*>(record.resource));
        if (!owner || owner->own().kind != resource_kind ||
            (!owner->own().tiled_address_srv && !retire_hold(self, owner)))
            return "slot86 Texture1D map cannot retain a guest texture";
        auto* texture = sampled_address_texture(owner);
        if (!texture) return "slot86 Texture1D map cannot resolve the sampled resource";
        const auto resource = texture->GetDesc();
        view.Format = desktop_format(view.Format);
        const auto& mip = view.Texture1D;
        const bool float_view = mesh86_read_class(view.Format) == 'f' || view.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        if (resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D || resource.DepthOrArraySize != 1 ||
            resource.Format != view.Format || (resource.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
            !float_view || !mesh86_component_mapping(view.Shader4ComponentMapping) ||
            mip.MostDetailedMip >= resource.MipLevels || !mip.MipLevels ||
            (mip.MipLevels != UINT_MAX && mip.MipLevels > resource.MipLevels - mip.MostDetailedMip) ||
            std::find(pass.bound_targets, pass.bound_targets + pass.target_count, texture) != pass.bound_targets + pass.target_count)
            return "slot86 Texture1D map has an incompatible texture view";
        constexpr UINT reserved = 2;  // Typed null and the raw slot map.
        if (physical.size() >= D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_1 - reserved)
            return "slot86 Texture1D views exceed the physical heap limit";
        if (!retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(texture)))
            return "slot86 Texture1D view could not be retained";
        if (owner->own().tiled_address_srv && address_uploads.insert(texture).second) {
            x2w_startup::ExclusiveNoteLock guard(draw_lock);
            if (!upload_texture(self, owner, texture))
                return "slot86 Texture1D map could not upload the address-backed texture";
        }
        records[slot + 1][0] = reserved + static_cast<UINT>(physical.size());
        physical.push_back({texture, view});
    }
    const UINT64 map_bytes = UINT64{records.size()} * sizeof(records.front());
    ID3D12Resource* created = nullptr;
    if (FAILED(create_mesh86_map_upload(device, map_bytes, &created)))
        return "slot86 Texture1D slot map allocation failed";
    x2w_startup::ComPtr<ID3D12Resource> map;
    map.Attach(created);
    void* mapped = nullptr;
    const D3D12_RANGE empty{0, 0};
    if (FAILED(map->Map(0, &empty, &mapped))) return "slot86 Texture1D slot map upload failed";
    std::memcpy(mapped, records.data(), static_cast<std::size_t>(map_bytes));
    map->Unmap(0, nullptr);
    if (!retain_with_recording(self, map)) return "slot86 Texture1D slot map could not be retained";
    const D3D12_DESCRIPTOR_HEAP_DESC layout{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        static_cast<UINT>(physical.size()) + 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    DrawSamplerHeap heap;
    if (FAILED(device->CreateDescriptorHeap(&layout, IID_PPV_ARGS(&heap))))
        return "slot86 Texture1D physical heap allocation failed";
    {
        x2w_startup::ExclusiveNoteLock guard(allocator_lock);
        const auto recording = list_recordings.find(self);
        if (!self->own().list_open || recording == list_recordings.end() || !recording->second)
            return "slot86 Texture1D map requires an open recording";
        recording->second->mesh86_texture_pages.emplace_back(heap, pso.texture_map_root);
    }
    auto at = heap->GetCPUDescriptorHandleForHeapStart();
    const UINT step = device->GetDescriptorHandleIncrementSize(layout.Type);
    D3D12_SHADER_RESOURCE_VIEW_DESC null_view{DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_SRV_DIMENSION_TEXTURE1D,
                                             D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    null_view.Texture1D.MipLevels = 1;
    device->CreateShaderResourceView(nullptr, &null_view, at);
    at.ptr += step;
    D3D12_SHADER_RESOURCE_VIEW_DESC raw{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                       D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    raw.Buffer.NumElements = static_cast<UINT>(map_bytes / 4);
    raw.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    device->CreateShaderResourceView(map.Get(), &raw, at);
    for (const auto& entry : physical) {
        at.ptr += step;
        device->CreateShaderResourceView(entry.resource, &entry.view, at);
        require_state(self, entry.resource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    auto* page = heap.Get();
    list->SetDescriptorHeaps(1, &page);
    list->SetGraphicsRootSignature(pso.texture_map_root.Get());
    auto map_handle = heap->GetGPUDescriptorHandleForHeapStart();
    map_handle.ptr += step;
    list->SetGraphicsRootDescriptorTable(pso.texture_map_parameter, map_handle);
    pass.heap_set = false;
    return nullptr;
}
catch (const std::bad_alloc&) {
    return "slot86 Texture1D map bookkeeping allocation failed";
}

// Slot 86 heap-buffer profile. The title's heap is never bound on the desktop list, so the published window is
// rebuilt in a private shader-visible heap at the same absolute indices. Every slot in the window must hold a
// registered typed buffer SRV on a complete GPU-backed range whose format the shader reads as the window's type;
// any other slot (empty, stale, another view kind, a raw or structured buffer, another read type, an incomplete
// range) gets a null typed buffer view of the window's type, and every slot outside the window is null too, so a shader index inside the heap cannot reach an unrelated view. Indices past the window's end are
// outside the private heap: the publisher's window must bound them. Sets the heap and the deferred root signature.
const char* bind_mesh86_heap(Wrapper* self, Pass& pass, ID3D12GraphicsCommandList* list)
{
    const auto& pso = pass.indirect_graphics;
    const UINT first = pso.cached_heap_first, count = pso.cached_heap_count;
    if (!count || !pso.root) return "slot86 heap window is not published";
    if (!pass.mesh_heap_slots) return "slot86 heap window requires one bound shader-visible view heap";
    if (first >= pass.mesh_heap_slots || count > pass.mesh_heap_slots - first)
        return "slot86 heap window exceeds the bound heap's logical descriptor count";
    std::vector<Mesh86HeapEntry> entries(count);
    std::vector<bool> uploads(count);
    UINT nulled = 0;
    const char* first_null = nullptr;
    for (UINT i = 0; i < count; ++i) {
        auto& entry = entries[i];
        entry.view.Format = mesh86_null_format(pso.cached_heap_class);
        entry.view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        entry.view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        const char* why = nullptr;
        const auto at = pass.title_view_heap.record(UINT64{first + i} * 32, 32);
        UINT words[8]{};
        ViewRecord record{};
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        UINT element = 0;
        if (!at || !x2w_local::readable(reinterpret_cast<const void*>(at), sizeof(words))) {
            why = "slot is outside the bound heap";
        } else if (std::memcpy(words, reinterpret_cast<const void*>(at), sizeof(words)),
                   words[0] != view_token_magic || !token_view(words, record)) {
            why = "slot lacks a registered view";
        } else if (record.slot != 18 || record.desc_bytes < sizeof(view)) {
            why = "slot is not an SRV";
        } else if (std::memcpy(&view, record.desc, sizeof(view)),
                   view.ViewDimension != D3D12_SRV_DIMENSION_BUFFER || view.Buffer.Flags != D3D12_BUFFER_SRV_FLAG_NONE ||
                   view.Buffer.StructureByteStride || !view.Buffer.NumElements ||
                   !mesh86_component_mapping(view.Shader4ComponentMapping) ||
                   !(element = x2w_startup::typed_buffer_format_bytes(view.Format))) {
            why = "slot is not a typed buffer SRV";
        } else if (mesh86_read_class(view.Format) != pso.cached_heap_class) {
            why = "slot format does not match the window's read type";
        } else {
            const char* range_why = nullptr;
            const auto typed = indirect_table_buffer(self, words, false, &range_why,
                                                     u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP, 4);
            if (!typed.resource || typed.stride != element || typed.offset % element ||
                typed.bytes != UINT64{view.Buffer.NumElements} * element) {
                why = range_why ? range_why : "slot lacks its complete GPU-backed range";
            } else {
                entry.resource = typed.resource;
                entry.view = view;
                entry.view.Buffer.FirstElement = typed.offset / element;
                uploads[i] = typed.upload;
            }
        }
        if (why) {
            ++nulled;
            if (!first_null) first_null = why;
        }
    }
    for (UINT i = 0; i < count; ++i) {
        if (!entries[i].resource) continue;
        if (!retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(entries[i].resource)))
            return "slot86 heap window SRV could not be retained with its recording";
    }
    auto* device = device_of(self->own().list_device);
    const auto increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    DrawSamplerHeap heap;
    bool fill = false;
    {
        x2w_startup::ExclusiveNoteLock guard(allocator_lock);
        const auto recording = list_recordings.find(self);
        if (!self->own().list_open || recording == list_recordings.end() || !recording->second)
            return "slot86 heap window requires an open recording";
        auto& allocator = *recording->second;
        // Descriptors a recorded draw reads must not change before it executes, so an identical window reuses the
        // page and any other window gets a new one, retained until the allocator's last queue fence.
        if (allocator.mesh86_page && allocator.mesh86_first == first && allocator.mesh86_entries == entries) {
            heap = allocator.mesh86_page;
        } else {
            const D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, first + count,
                                                 D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
            if (FAILED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)))) return "slot86 heap window allocation failed";
            try {
                allocator.mesh_view_pages.push_back(heap);
                allocator.mesh86_entries = entries;
            } catch (const std::bad_alloc&) {
                allocator.mesh86_page.Reset();
                return "slot86 heap window could not be retained with its recording";
            }
            allocator.mesh86_page = heap;
            allocator.mesh86_first = first;
            fill = true;
        }
    }
    if (fill) {
        auto handle = heap->GetCPUDescriptorHandleForHeapStart();
        D3D12_SHADER_RESOURCE_VIEW_DESC null_view{mesh86_null_format(pso.cached_heap_class), D3D12_SRV_DIMENSION_BUFFER,
                                                  D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        for (UINT i = 0; i < first; ++i, handle.ptr += increment) device->CreateShaderResourceView(nullptr, &null_view, handle);
        for (const auto& entry : entries) {
            device->CreateShaderResourceView(entry.resource, &entry.view, handle);
            handle.ptr += increment;
        }
    }
    for (UINT i = 0; i < count; ++i)
        if (entries[i].resource && !uploads[i])
            require_state(self, entries[i].resource, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    static LONG bound, partial;
    if (nulled && (first_calls(partial, 8)))
        log("x2w-render slot86 heap window %u+%u: %u slot(s) bound as null, first: %s", first, count, nulled, first_null);
    else if (!nulled && first_calls(bound, 8))
        log("x2w-render slot86 heap window %u+%u bound", first, count);
    auto* page = heap.Get();
    list->SetDescriptorHeaps(1, &page);
    list->SetGraphicsRootSignature(pso.root);
    // The next translated draw binds its own heaps again.
    pass.heap_set = false;
    return nullptr;
}
