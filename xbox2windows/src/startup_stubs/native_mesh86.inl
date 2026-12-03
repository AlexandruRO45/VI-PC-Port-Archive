// Slot 86 uses one desktop root assembled from both C++ lowerers' bindings.
struct NativeMesh86Bindings {
    struct Stage {
        std::vector<x2w::ComputeConstants> constants;
        std::vector<x2w::ComputeViewBinding> views;
        std::vector<unsigned> strides;
        UINT constants_parameter = UINT_MAX, constants_words = 0;
        UINT table_parameter = UINT_MAX, table_start = 0, map_slot = UINT_MAX;
    };
    struct DescriptorWords {
        UINT guest, parameter, bytes;
        std::vector<unsigned> records;
    };
    Stage mesh, pixel;
    std::vector<DescriptorWords> pixel_words;
    std::vector<x2w::MeshHeapRead> mesh_heap;
    std::vector<x2w::PixelHeapSpan> pixel_heap;
    UINT heap_prefix = 0, view_count = 0, sampler_parameter = UINT_MAX;
    bool mesh_texture_heap_d16 = false;
};

namespace {
x2w_startup::ComPtr<ID3D12RootSignature> make_native_mesh86_root(
    ID3D12Device* device, const std::vector<RootParameter>& guest, const x2w::NativeComputeShader& ms,
    const x2w::NativeComputeShader& ps, NativeMesh86Bindings& plan)
{
    using Kind = x2w::ComputeViewKind;
    std::vector<D3D12_ROOT_PARAMETER1> parameters;
    std::array<std::array<D3D12_DESCRIPTOR_RANGE1, 2>, 2> ranges{};
    const auto require = [](bool condition, const char* message) {
        if (!condition) throw std::runtime_error(message);
    };
    require(ms.samplers.empty() && !ms.sampler_heap, "unexpected MS sampler binding");
    plan.mesh_heap = ms.mesh_heap_reads;
    plan.mesh_texture_heap_d16 = ms.mesh_texture_heap_d16;
    plan.pixel_heap = ps.pixel_heap_spans;
    for (const auto& read : plan.mesh_heap) {
        const auto last = UINT64{read.base} + read.mask;
        require(read.root_parameter < guest.size() && read.dword < guest[read.root_parameter].constants_count &&
                read.dword < 8 && read.shift < 32 && last < 1024, "unsupported MS typed heap selector");
        plan.heap_prefix = (std::max)(plan.heap_prefix, static_cast<UINT>(last) + 1);
    }
    plan.view_count = plan.heap_prefix;
    const auto stage = [&](NativeMesh86Bindings::Stage& target, const x2w::NativeComputeShader& shader, UINT stage_index) {
        const bool pixel = stage_index != 0;
        const auto visibility = pixel ? D3D12_SHADER_VISIBILITY_PIXEL : D3D12_SHADER_VISIBILITY_MESH;
        target.constants = shader.constants;
        target.views = shader.bindings;
        for (const auto& source : shader.stride_sources) {
            require(!source.writable, "unexpected Mesh86 writable stride source");
            target.strides.push_back(source.shader_register);
        }
        UINT words = static_cast<UINT>(target.strides.size());
        for (const auto& entry : target.constants) {
            require(entry.root_parameter < guest.size() && entry.count && entry.count <= 8 &&
                    guest[entry.root_parameter].type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS &&
                    entry.count <= guest[entry.root_parameter].constants_count, "invalid native Mesh86 root constants");
            words += entry.count;
        }
        if (words) {
            target.constants_words = (words + 3) & ~3u;
            require(target.constants_words <= 32, "too many native Mesh86 root constants");
            target.constants_parameter = static_cast<UINT>(parameters.size());
            D3D12_ROOT_PARAMETER1 parameter{};
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            parameter.ShaderVisibility = visibility;
            parameter.Constants = {0, 0, target.constants_words};
            parameters.push_back(parameter);
        }
        target.views.erase(std::remove_if(target.views.begin(), target.views.end(),
            [](const auto& view) { return view.kind == Kind::heap_sampler; }), target.views.end());
        for (UINT i = 0; i < target.views.size(); ++i) {
            const auto& view = target.views[i];
            const bool image = view.kind == Kind::texture_srv || view.kind == Kind::comparison_texture_srv ||
                (!pixel && view.kind == Kind::d16_load_srv);
            const bool indexed_raw = view.kind == Kind::indexed_raw_srv;
            const bool scalar = view.kind == Kind::buffer_srv || view.kind == Kind::raw_vector_srv ||
                view.kind == Kind::byte_window_srv || view.kind == Kind::root_buffer_srv || indexed_raw;
            // buffer_load_format_x from a V# in a descriptor table: one 32-bit component per element.
            const bool typed = view.kind == Kind::typed_buffer_srv && view.required_bytes == 4;
            require(view.shader_register == i && view.root_parameter < guest.size() && (image || scalar || typed) &&
                    (!image || view.image_dimension == 0 || view.image_dimension == 1 || view.image_dimension == 5),
                    "unsupported native Mesh86 SRV shape");
            const auto type = guest[view.root_parameter].type;
            const bool table = type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            require(table ? !(view.byte_offset & 31) :
                    !image && !indexed_raw && !typed && !view.byte_offset &&
                    (type == D3D12_ROOT_PARAMETER_TYPE_SRV || type == D3D12_ROOT_PARAMETER_TYPE_CBV),
                    "invalid native Mesh86 SRV source");
            require(!indexed_raw || (view.array_count == 1 && view.required_bytes &&
                    !(view.required_bytes % 4) && view.required_bytes <= 2048),
                    "invalid native Mesh86 indexed raw SRV record stride");
        }
        const UINT count = static_cast<UINT>(target.views.size());
        const bool map = pixel ? shader.pixel_texture_heap_slot_map : shader.mesh_texture_heap_slot_map;
        if (!count && !map) return;
        target.table_start = plan.view_count;
        UINT range_count = 0;
        const auto range = [&](UINT size, UINT reg, UINT space, UINT offset) {
            ranges[stage_index][range_count++] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, size, reg, space,
                D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS, offset};
        };
        if (count) range(count, 0, 0, 0);
        if (map) {
            range(1, stage_index, 1, count);
            target.map_slot = target.table_start + count;
        }
        plan.view_count += count + map;
        target.table_parameter = static_cast<UINT>(parameters.size());
        D3D12_ROOT_PARAMETER1 parameter{};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameter.ShaderVisibility = visibility;
        parameter.DescriptorTable = {range_count, ranges[stage_index].data()};
        parameters.push_back(parameter);
    };
    stage(plan.mesh, ms, 0);
    stage(plan.pixel, ps, 1);
    for (const auto& [guest_root, offset] : ps.pixel_descriptor_records) {
        require(guest_root < guest.size() && guest[guest_root].type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE &&
                offset < 2u << 20, "invalid native Mesh86 numeric descriptor span");
        auto entry = std::find_if(plan.pixel_words.begin(), plan.pixel_words.end(),
                                  [guest_root](const auto& value) { return value.guest == guest_root; });
        if (entry == plan.pixel_words.end()) {
            D3D12_ROOT_PARAMETER1 parameter{};
            parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
            parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
            parameter.Descriptor = {guest_root, 2, D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE};
            plan.pixel_words.push_back({guest_root, static_cast<UINT>(parameters.size()), 0, {}});
            parameters.push_back(parameter);
            entry = std::prev(plan.pixel_words.end());
        }
        entry->bytes = (std::max)(entry->bytes, offset + 32);
        entry->records.push_back(offset);
    }
    require(plan.pixel_words.size() == ps.pixel_descriptor_word_tables.size(), "missing numeric descriptor metadata");
    std::vector<D3D12_STATIC_SAMPLER_DESC> static_samplers;
    for (const auto& source : ps.samplers) {
        auto sampler = x2w_startup::decode_sampler(source.words, static_cast<UINT>(static_samplers.size()),
                                                    source.comparison, source.explicit_lod);
        sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        static_samplers.push_back(sampler);
    }
    const D3D12_DESCRIPTOR_RANGE1 sampler_range{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
        x2w_startup::translated_sampler_count, 0, 1, D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0};
    if (ps.sampler_heap) {
        plan.sampler_parameter = static_cast<UINT>(parameters.size());
        D3D12_ROOT_PARAMETER1 parameter{};
        parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        parameter.DescriptorTable = {1, &sampler_range};
        parameters.push_back(parameter);
    }
    const bool direct = plan.heap_prefix || plan.mesh.map_slot != UINT_MAX || plan.pixel.map_slot != UINT_MAX;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC source{};
    source.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    source.Desc_1_1 = {static_cast<UINT>(parameters.size()), parameters.data(),
        static_cast<UINT>(static_samplers.size()), static_samplers.data(),
        direct ? D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED : D3D12_ROOT_SIGNATURE_FLAG_NONE};
    x2w_startup::ComPtr<ID3DBlob> blob, error;
    if (FAILED(D3D12SerializeVersionedRootSignature(&source, &blob, &error)))
        throw std::runtime_error(error ? static_cast<const char*>(error->GetBufferPointer()) : "native Mesh86 root serialization");
    x2w_startup::ComPtr<ID3D12RootSignature> root;
    if (FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))))
        throw std::runtime_error("native Mesh86 desktop root creation failed");
    return root;
}

ID3D12PipelineState* create_native_mesh86(Mesh86Request& request, const std::vector<unsigned char>& root_blob,
    const std::vector<RootParameter>& guest, const wchar_t* cache_path, u64 key,
    char* why, std::size_t why_size, IndirectGraphicsPipeline& graphics)
{
    wchar_t sdk[MAX_PATH];
    const DWORD length = GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", sdk, MAX_PATH);
    if (!length || length >= MAX_PATH || request.ps.empty() || guest.size() > 16) return nullptr;
    const bool quad = x2w_local::env_on("X2W_NATIVE_MESH86_QUAD");
    static std::map<std::pair<u64, bool>, std::string> failures;
    const auto variant = std::make_pair(key, quad);
    if (const auto hit = failures.find(variant); hit != failures.end()) {
        std::snprintf(why, why_size, "%s", hit->second.c_str());
        return nullptr;
    }
    try {
        x2w_startup::ComPtr<ID3D12VersionedRootSignatureDeserializer> parser;
        const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* signature = nullptr;
        if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(root_blob.data(), root_blob.size(), IID_PPV_ARGS(&parser))) ||
            FAILED(parser->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &signature)))
            throw std::runtime_error("guest root could not be decoded");
        const auto& layout = signature->Desc_1_1;
        auto ms = x2w::translate_mesh_container({request.ms.begin(), request.ms.end()}, true, true);
        auto ps = x2w::translate_graphics_container({request.ps.begin(), request.ps.end()}, true, &layout, quad);
        x2w::validate_raster_link(ms, ps);
        auto plan = std::make_shared<NativeMesh86Bindings>();
        auto root = make_native_mesh86_root(device_of(the_device), guest, ms, ps, *plan);
        auto compiler = x2w::ShaderDxilCompiler::runtime_worker(sdk);
        const auto cache = std::filesystem::path(cache_path).parent_path();
        const auto mesh = compiler.compile(ms.dxil_ir, L"ms_6_6", cache, x2w::ShaderSourceFormat::dxil_ir);
        const auto pixel = compiler.compile(ps.dxil_ir, L"ps_6_6", cache, x2w::ShaderSourceFormat::dxil_ir);
        const D3D12_SHADER_BYTECODE mesh_code{mesh.dxil.data(), mesh.dxil.size()};
        const D3D12_SHADER_BYTECODE pixel_code{pixel.dxil.data(), pixel.dxil.size()};
        const UINT tag = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS;
        std::memcpy(request.stream.data() + request.ms_offset, &tag, sizeof(tag));
        std::memcpy(request.stream.data() + request.ms_offset + 8, &mesh_code, sizeof(mesh_code));
        std::memcpy(request.stream.data() + request.ps_offset + 8, &pixel_code, sizeof(pixel_code));
        std::memcpy(request.stream.data() + request.root_offset + 8, &request.root, sizeof(request.root));
        const D3D12_PIPELINE_STATE_STREAM_DESC desktop{request.stream.size(), request.stream.data()};
        bool compute = false;
        ID3D12RootSignature* pipeline_root = nullptr;
        auto* pso = build_stream_pipeline(&desktop, why, why_size, compute, graphics, pipeline_root, root.Get(), true);
        if (!pso) throw std::runtime_error(why);
        graphics.native_mesh86 = std::move(plan);
        graphics.texture_map_root = std::move(root);
        graphics.texture_map_guest_root = static_cast<ID3D12RootSignature*>(request.root->own().real);
        static LONG created;
        if (first_calls(created, 32))
            log("x2w-mesh86 native %016llx: PSO created, MS SRVs=%zu PS SRVs=%zu quad_vote=%d",
                key, ms.bindings.size(), ps.bindings.size(), ps.pixel_quad_coverage_branch);
        return pso;
    } catch (const std::exception& error) {
        std::snprintf(why, why_size, "slot86 native %016llx: %s", key, error.what());
        if (failures.size() < 4096) failures.try_emplace(variant, why);
        static LONG refused;
        if (first_calls(refused, 24)) log("x2w-mesh86 %s", why);
        return nullptr;
    }
}
} // namespace

namespace {
bool mesh86_read_record(const x2w_startup::ViewTable& table, u64 offset, UINT (&words)[8])
{
    const auto address = table.record(offset, sizeof(words));
    return address && copy_title_bytes(words, reinterpret_cast<const void*>(address), sizeof(words));
}

struct Mesh86Texture {
    Wrapper* owner = nullptr;
    ID3D12Resource* resource = nullptr;
    D3D12_SHADER_RESOURCE_VIEW_DESC view{};
};

bool mesh86_texture(const UINT (&words)[8], Mesh86Texture& texture)
{
    ViewRecord record{};
    if (words[0] != view_token_magic || !token_view(words, record) || record.slot != 18 ||
        record.desc_bytes < sizeof(texture.view)) return false;
    std::memcpy(&texture.view, record.desc, sizeof(texture.view));
    texture.view.Format = desktop_format(texture.view.Format);
    texture.owner = record.resource ? as_wrapper(reinterpret_cast<const void*>(record.resource)) : nullptr;
    return !record.resource || (texture.owner && texture.owner->own().kind == resource_kind);
}

// Typed views keep their logical extents and relative mip levels. The
// numerical descriptor reads in the lowerer use those fields independently
// of the D3D12 view handle. Addresses and formats do not enter the projection.
std::array<UINT, 3> mesh86_image_words(const Mesh86Texture& texture)
{
    if (!texture.resource) return {};
    const auto resource = texture.resource->GetDesc();
    const bool one = texture.view.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE1D;
    const UINT base = one ? texture.view.Texture1D.MostDetailedMip : texture.view.Texture2D.MostDetailedMip;
    const UINT levels = one ? texture.view.Texture1D.MipLevels : texture.view.Texture2D.MipLevels;
    const UINT width = static_cast<UINT>((std::max)(UINT64{1}, resource.Width >> base)) - 1;
    const UINT height = (std::max)(1u, resource.Height >> base) - 1;
    const UINT last = (std::min)(levels, UINT{resource.MipLevels} - base) - 1;
    return {(width & 3) << 30, (width >> 2) | (height << 14), (last & 15) << 16};
}

bool mesh86_realize_texture(Wrapper* self, const Pass& pass, Mesh86Texture& texture)
{
    if (!texture.owner) return true;
    if (!texture.owner->own().tiled_address_srv && !retire_hold(self, texture.owner)) return false;
    texture.resource = sampled_address_texture(texture.owner);
    if (!texture.resource || (texture.resource == pass.bound_depth && pass.depth_view_writable) ||
        std::find(pass.bound_targets, pass.bound_targets + pass.target_count, texture.resource) != pass.bound_targets + pass.target_count)
        return false;
    const auto resource = texture.resource->GetDesc();
    const auto& view = texture.view;
    const bool one = view.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE1D;
    const bool array = view.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    const UINT base = one ? view.Texture1D.MostDetailedMip : view.Texture2D.MostDetailedMip;
    const UINT levels = one ? view.Texture1D.MipLevels : view.Texture2D.MipLevels;
    if (resource.Dimension != (one ? D3D12_RESOURCE_DIMENSION_TEXTURE1D : D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
        resource.SampleDesc.Count != 1 || (resource.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
        !mesh86_component_mapping(view.Shader4ComponentMapping) || base >= resource.MipLevels || !levels ||
        (levels != UINT_MAX && levels > resource.MipLevels - base) ||
        (array ? (!view.Texture2DArray.ArraySize || view.Texture2DArray.FirstArraySlice >= resource.DepthOrArraySize ||
                  view.Texture2DArray.ArraySize > resource.DepthOrArraySize - view.Texture2DArray.FirstArraySlice)
               : resource.DepthOrArraySize != 1)) return false;
    return true;
}

D3D12_SHADER_RESOURCE_VIEW_DESC mesh86_null_texture(D3D12_SRV_DIMENSION dimension, bool compare = false)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC view{compare ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM,
        dimension, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    view.Texture1D.MipLevels = 1; // Shared mip fields for these three dimensions.
    if (dimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY) view.Texture2DArray.ArraySize = 1;
    return view;
}

// The 32-byte table record of one material texture, checked before anything is bound or uploaded. An all-zero
// record is a typed null. The frontend declares every table texture with a float result (Texture2D<float4> with
// textureLoad.f32 or a sample), so an integer view would bind an SRV the shader cannot read.
const char* mesh86_table_texture(const UINT (&words)[8], D3D12_SRV_DIMENSION dimension, bool compare,
                                 Mesh86Texture& texture, bool d16_load = false)
{
    if (std::all_of(std::begin(words), std::end(words), [](UINT word) { return !word; })) {
        texture.view = mesh86_null_texture(dimension, compare);
        return nullptr;
    }
    if (!mesh86_texture(words, texture) || texture.view.ViewDimension != dimension)
        return "native Mesh86 material texture does not resolve to the expected SRV";
    // The stencil plane of a depth-stencil texture is an integer view too.
    const auto format = texture.view.Format;
    if (integer_uav_format(format) || format == DXGI_FORMAT_X24_TYPELESS_G8_UINT ||
        format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT)
        return "native Mesh86 material texture has an integer format";
    if (d16_load && x2w_startup::d16_srv_mode(format) != x2w_startup::D16SrvMode::float_exact)
        return "native Mesh86 D16 table image requires a float-exact SRV format";
    return nullptr;
}

x2w_upload::Allocation mesh86_upload(Wrapper* list, UINT64 bytes)
{
    auto* data = list_allocate_upload(list, bytes, D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT);
    return data ? list_upload_range(list, reinterpret_cast<u64>(data), bytes) : x2w_upload::Allocation{};
}

IndirectBufferView mesh86_material_buffer(Wrapper* self, const Pass& pass, const x2w::ComputeViewBinding& view,
                                         const char*& reason, UINT (&words)[8])
{
    const auto kind = (*pass.root)[view.root_parameter].type;
    const auto minimum = (std::max)(4u, view.required_bytes);
    if (kind != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
        const auto address = pass.root_address[view.root_parameter];
        if (!address || address >> 48) {
            reason = "unbound or invalid root buffer address";
            return {};
        }
        if (auto allocation = list_upload_range(self, address, minimum, true); allocation.resource)
            return {allocation.resource, allocation.offset, allocation.bytes, 0, true};
        auto range = placed_buffer_range(self->own().list_device, address, minimum);
        if (!range.reject && range.owner && range.owner->own().real) {
            auto* backing = static_cast<ID3D12Resource*>(range.owner->own().real);
            const auto offset = address - reinterpret_cast<u64>(range.owner->own().title_memory);
            const auto width = backing->GetDesc().Width;
            if (offset < width && width - offset <= UINT_MAX) {
                const UINT placed_words[]{static_cast<UINT>(address), static_cast<UINT>(address >> 32),
                                          static_cast<UINT>(width - offset), 0};
                if (auto resolved = indirect_table_buffer(self, placed_words, false, &reason); resolved.resource) return resolved;
            }
        }
        // A committed buffer has title memory but is never in the placement index, so the two
        // lookups above see no owner. Resolve it through the live resource index instead of
        // copying unrelated bytes, and keep the view inside that resource's own range.
        ID3D12Resource* settled = nullptr;
        u64 settled_offset = 0;
        if (committed_root_srv(self, address, minimum, &settled, &settled_offset)) {
            reason = nullptr;
            return {settled, settled_offset, settled->GetDesc().Width - settled_offset, 0, false};
        }
        if (kind != D3D12_ROOT_PARAMETER_TYPE_CBV) {
            if (!reason) reason = range.reject ? "root SRV crosses the placed buffer end" : "root SRV has no mapped buffer";
            return {};
        }
        // Root CBVs in CPU-backed guest memory have no descriptor size.
        // Snapshot the known scalar load range from the translated stage.
        reason = nullptr;
        return {nullptr, 0, (minimum + 3) & ~3u, 0, true, 2, address};
    }
    const auto& table = pass.view_tables[view.root_parameter];
    const auto record = table.record(view.byte_offset, sizeof(words));
    if (!record || !copy_title_bytes(words, reinterpret_cast<const void*>(record), sizeof(words))) {
        reason = record ? "material buffer descriptor memory is unreadable" : "material buffer descriptor is outside its table";
        return {};
    }
    constexpr u64 raw_limit = u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    return indirect_table_buffer(self, words, false, &reason, raw_limit,
                                 D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, true, view.requires_identity_dst_sel,
                                 nullptr, nullptr, nullptr, InputBufferUse::mesh86_material);
}
} // namespace

const char* bind_native_mesh86(Wrapper* self, Pass& pass, ID3D12GraphicsCommandList* list, ID3D12Resource* arguments) try
{
    using Kind = x2w::ComputeViewKind;
    const auto& pipeline = pass.indirect_graphics;
    const auto& plan = *pipeline.native_mesh86;
    const auto no_index = UINT_MAX;
    auto* device = device_of(self->own().list_device);
    struct StageConstants { std::array<UINT, 32> words{}; UINT next = 0; };
    StageConstants constants[2];
    const NativeMesh86Bindings::Stage* stages[]{&plan.mesh, &plan.pixel};
    for (unsigned index = 0; index < 2; ++index) {
        for (const auto& block : stages[index]->constants) {
            const UINT mask = (1u << block.count) - 1;
            if ((pass.constant_words_bound[block.root_parameter] & mask) != mask)
                return "native Mesh86 root constants are incomplete";
            auto& dst = constants[index];
            std::copy_n(pass.constants[block.root_parameter], block.count, dst.words.data() + dst.next);
            dst.next += block.count;
        }
    }
    x2w_startup::ExclusiveNoteLock guard(draw_lock);
    std::vector<Mesh86HeapEntry> descriptors(plan.view_count);
    std::vector<std::pair<ID3D12Resource*, bool>> buffer_states;
    std::unordered_set<ID3D12Resource*> texture_states;
    const auto buffer = [&](UINT slot, IndirectBufferView view, bool typed = false) -> const char* {
        if (!view.resource && (view.source == 2 || view.source == 3)) {
            const auto data = mesh86_upload(self, view.bytes);
            if (!data.resource) return "material buffer snapshot allocation failed";
            auto* to = reinterpret_cast<void*>(data.cpu);
            if (view.source == 3) std::memset(to, 0, static_cast<size_t>(view.bytes));
            else if (!copy_title_bytes(to, reinterpret_cast<const void*>(view.snapshot_address),
                                       static_cast<size_t>(view.bytes))) return "material buffer snapshot source is unreadable";
            view.resource = data.resource;
            view.offset = data.offset;
        }
        if (!view.resource) return "material buffer has no desktop resource";
        if (view.resource == arguments) return "material buffer aliases the indirect argument buffer";
        if (!view.bytes || view.bytes % 4 || view.bytes > (u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP))
            return "material buffer size is invalid for a desktop SRV";
        if (view.offset % (typed ? 4 : D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT))
            return "material buffer offset is unaligned for a desktop SRV";
        if (!retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(view.resource)))
            return "material buffer could not be retained with the recording";
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{typed ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R32_TYPELESS,
            D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        srv.Buffer = {view.offset / 4, static_cast<UINT>(view.bytes / 4), 0,
                      typed ? D3D12_BUFFER_SRV_FLAG_NONE : D3D12_BUFFER_SRV_FLAG_RAW};
        descriptors[slot] = {view.resource, srv};
        buffer_states.emplace_back(view.resource, view.upload);
        return nullptr;
    };
    // A buffer_load_format_x source, from a heap slot or a table: an R32_UINT view of 4-byte elements.
    // A raw V# must address elements linearly, and a table V# must also name a 32-bit data format (see
    // mesh86_typed_vsharp.h), so the R32_UINT view returns the same dword the guest format load would.
    const auto typed_dword = [&](UINT slot, const UINT (&words)[8], bool table = false) -> const char* {
        Mesh86Texture typed;
        if (words[0] == view_token_magic &&
            (!mesh86_texture(words, typed) || typed.view.ViewDimension != D3D12_SRV_DIMENSION_BUFFER ||
             typed.view.Format != DXGI_FORMAT_R32_UINT || typed.view.Buffer.Flags || typed.view.Buffer.StructureByteStride))
            return "native Mesh86 typed buffer slot is not R32_UINT";
        if (words[0] != view_token_magic && !x2w_startup::mesh86_typed_identity_map(words[3]))
            return "native Mesh86 typed buffer descriptor uses another component map";
        if (words[0] != view_token_magic && !x2w_startup::mesh86_typed_linear(words[1], words[3]))
            return "native Mesh86 typed buffer descriptor is swizzled or adds the thread ID";
        if (table && words[0] != view_token_magic && !x2w_startup::mesh86_typed_dword_format(words[3]))
            return "native Mesh86 typed buffer descriptor is not a 32-bit format";
        const auto view = indirect_table_buffer(self, words, false, nullptr, 16u << 20, 4, true);
        if (view.stride != 4) return "native Mesh86 typed buffer view has the wrong stride";
        return buffer(slot, view, true);
    };
    const auto image = [&](Mesh86Texture& texture) {
        if (!mesh86_realize_texture(self, pass, texture)) return false;
        return !texture.resource || !texture_states.insert(texture.resource).second ||
            (retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(texture.resource)) &&
             upload_texture(self, texture.owner, texture.resource));
    };
    for (unsigned index = 0; index < 2; ++index) {
        const auto& stage = *stages[index];
        std::vector<UINT> strides(stage.views.size());
        for (const auto& source : stage.views) {
            const UINT slot = stage.table_start + source.shader_register;
            const bool d16_load = source.kind == Kind::d16_load_srv;
            if (source.kind == Kind::texture_srv || source.kind == Kind::comparison_texture_srv || d16_load) {
                UINT words[8];
                if (!mesh86_read_record(pass.view_tables[source.root_parameter], source.byte_offset, words))
                    return "native Mesh86 material texture descriptor is outside its table";
                Mesh86Texture texture;
                const auto dim = source.image_dimension == 0 ? D3D12_SRV_DIMENSION_TEXTURE1D :
                    source.image_dimension == 1 ? D3D12_SRV_DIMENSION_TEXTURE2D : D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                if (const char* reason = mesh86_table_texture(words, dim, source.kind == Kind::comparison_texture_srv,
                                                              texture, d16_load))
                    return reason;
                if (!image(texture)) return "native Mesh86 material texture does not resolve to the expected SRV";
                descriptors[slot] = {texture.resource, texture.view};
            } else if (source.kind == Kind::typed_buffer_srv) {
                UINT words[8];
                if (!mesh86_read_record(pass.view_tables[source.root_parameter], source.byte_offset, words))
                    return "native Mesh86 typed buffer descriptor is outside its table";
                if (const char* reason = typed_dword(slot, words, true)) return reason;
                strides[source.shader_register] = 4;
            } else {
                const char* reason = nullptr;
                UINT words[8]{};
                const auto view = mesh86_material_buffer(self, pass, source, reason, words);
                if (!reason && source.kind == Kind::indexed_raw_srv) {
                    if (view.stride != source.required_bytes)
                        reason = "indexed raw SRV record stride mismatch";
                    else if (view.bytes > UINT_MAX || view.bytes % source.required_bytes)
                        reason = "indexed raw SRV size is invalid for its record stride";
                }
                if (!reason && view.bytes < source.required_bytes) reason = "material buffer is smaller than the shader's minimum read";
                if (!reason) reason = buffer(slot, view);
                if (reason) {
                    static const bool trace = x2w_local::env_on("X2W_D3D12_TRACE_DIRECT_MESH");
                    if (trace) {
                        // This is the first failure of this binding attempt. Report its shape once under draw_lock.
                        using Failure = std::tuple<u64, unsigned, UINT, UINT, UINT, const char*>;
                        static std::vector<Failure> reported;
                        const u64 key = pass.pipeline->own().mesh86_key;
                        const Failure id{key, index, source.shader_register, source.root_parameter, source.byte_offset, reason};
                        if (reported.size() < 64 && std::find(reported.begin(), reported.end(), id) == reported.end()) {
                            reported.push_back(id);
                            ViewRecord token{};
                            D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
                            if (words[0] == view_token_magic && token_view(words, token) && token.slot == 18 &&
                                token.desc_bytes >= sizeof(srv))
                                std::memcpy(&srv, token.desc, sizeof(srv));
                            const D3D12_BUFFER_SRV window = srv.ViewDimension == D3D12_SRV_DIMENSION_BUFFER
                                ? srv.Buffer : D3D12_BUFFER_SRV{};
                            log("x2w-mesh86 material refused list=%p mesh86=%016llx stage=%s srv=t%u root=%u table_offset=0x%x "
                                "root_type=%u needed=%u size=%llu stride=%u descriptor=%08x,%08x,%08x,%08x "
                                "format=%u first=%llu elements=%u element_stride=%u flags=%u reason=%s",
                                self, key, index ? "pixel" : "mesh", source.shader_register, source.root_parameter, source.byte_offset,
                                static_cast<UINT>((*pass.root)[source.root_parameter].type), source.required_bytes, view.bytes,
                                view.stride, words[0], words[1], words[2], words[3], static_cast<UINT>(srv.Format),
                                window.FirstElement, window.NumElements, window.StructureByteStride,
                                static_cast<UINT>(window.Flags), reason);
                        }
                    }
                    return reason;
                }
                strides[source.shader_register] = view.stride;
            }
        }
        for (unsigned srv : stage.strides) {
            if (srv >= strides.size() || !strides[srv]) return "native Mesh86 material buffer stride is missing";
            auto& dst = constants[index];
            dst.words[dst.next++] = strides[srv];
        }
    }
    for (const auto& selector : plan.mesh_heap) {
        const UINT word = pass.constants[selector.root_parameter][selector.dword];
        const UINT slot = ((word >> selector.shift) & selector.mask) + selector.base;
        UINT words[8];
        if (slot >= pass.mesh_heap_slots || !mesh86_read_record(pass.title_view_heap, UINT64{slot} * 32, words))
            return "native Mesh86 typed buffer slot is outside the bound heap";
        if (const char* reason = typed_dword(slot, words)) return reason;
    }
    const auto add_image = [&](Mesh86Texture& texture) {
        if (descriptors.size() >= D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_1) return no_index;
        const auto slot = static_cast<UINT>(descriptors.size());
        descriptors.push_back({texture.resource, texture.view});
        return slot;
    };
    if (plan.mesh.map_slot != no_index || plan.pixel.map_slot != no_index) {
        if (!pass.mesh_heap_slots || pass.mesh_heap_slots > (2u << 20)) return "native Mesh86 requires a bounded logical heap";
        using Record1D = std::array<UINT, 4>;
        using Record2D = std::array<UINT, 2>;
        const bool mesh_map = plan.mesh.map_slot != no_index, pixel_map = plan.pixel.map_slot != no_index;
        UINT pixel_last = 0;
        for (const auto& span : plan.pixel_heap)
            pixel_last = (std::max)(pixel_last, (std::min)(span.last, pass.mesh_heap_slots - 1));
        const UINT slots = mesh_map ? pass.mesh_heap_slots : pixel_last + 1;
        std::array<UINT, 3> nulls{};
        constexpr D3D12_SRV_DIMENSION dims[]{D3D12_SRV_DIMENSION_TEXTURE1D, D3D12_SRV_DIMENSION_TEXTURE2D,
                                            D3D12_SRV_DIMENSION_TEXTURE2DARRAY};
        for (UINT kind = 0; kind < 3; ++kind) {
            Mesh86Texture texture{nullptr, nullptr, mesh86_null_texture(dims[kind])};
            nulls[kind] = add_image(texture);
            if (nulls[kind] == no_index) return "native Mesh86 physical descriptor heap is full";
        }
        const UINT64 mesh_bytes = UINT64{slots + 1} * sizeof(Record1D);
        const UINT64 pixel_bytes = UINT64{pixel_last + 2} * sizeof(Record2D);
        auto mesh = mesh_map ? mesh86_upload(self, mesh_bytes) : x2w_upload::Allocation{};
        auto pixel = pixel_map ? mesh86_upload(self, pixel_bytes) : x2w_upload::Allocation{};
        if ((mesh_map && !mesh.resource) || (pixel_map && !pixel.resource)) return "native Mesh86 cannot allocate slot maps";
        auto* mesh_records = reinterpret_cast<Record1D*>(mesh.cpu);
        auto* pixel_records = reinterpret_cast<Record2D*>(pixel.cpu);
        if (mesh_map) std::fill_n(mesh_records, slots + 1, Record1D{nulls[0], 0, 0, 0});
        if (pixel_map) std::fill_n(pixel_records, pixel_last + 2, Record2D{nulls[1], nulls[2]});
        for (UINT slot = 0; slot < slots; ++slot) {
            unsigned wanted = mesh_map ? 1 : 0;
            for (const auto& span : plan.pixel_heap) {
                if (slot >= span.first && slot <= span.last) wanted |= span.dimension == 1 ? 2 : 4;
            }
            if (!wanted) continue;
            UINT words[8];
            if (!mesh86_read_record(pass.title_view_heap, UINT64{slot} * 32, words))
                return "native Mesh86 logical heap record is unreadable";
            Mesh86Texture texture;
            if (!mesh86_texture(words, texture)) {
                const auto type = words[3] >> 28;
                const unsigned raw_kind = type == 8 ? 1 : type == 9 ? 2 : type == 13 ? 4 : 0;
                if ((wanted & raw_kind) && (words[0] || (words[1] & 255)))
                    return "native Mesh86 heap image has an unresolved hardware descriptor";
                continue;
            }
            const auto dim = texture.view.ViewDimension;
            const unsigned column = dim == dims[0] ? 0 : dim == dims[1] ? 1 : dim == dims[2] ? 2 : 3;
            if (column == 3 || !(wanted & (1u << column)) || !texture.owner) continue;
            if (column == 0 && plan.mesh_texture_heap_d16 &&
                x2w_startup::d16_srv_mode(texture.view.Format) != x2w_startup::D16SrvMode::float_exact)
                return "native Mesh86 D16 heap image requires a float-exact SRV format";
            if (!image(texture)) return "native Mesh86 heap image could not be materialized";
            const auto physical = add_image(texture);
            if (physical == no_index) return "native Mesh86 physical descriptor heap is full";
            if (column == 0) {
                const auto metadata = mesh86_image_words(texture);
                mesh_records[slot + 1] = {physical, metadata[0], metadata[1], metadata[2]};
            } else {
                pixel_records[slot + 1][column - 1] = physical;
            }
        }
        if (mesh_map)
            if (const char* reason = buffer(plan.mesh.map_slot, {mesh.resource, mesh.offset, mesh_bytes, 0, true}))
                return reason;
        if (pixel_map)
            if (const char* reason = buffer(plan.pixel.map_slot, {pixel.resource, pixel.offset, pixel_bytes, 0, true}))
                return reason;
    }
    std::vector<std::pair<UINT, UINT64>> metadata;
    for (const auto& table : plan.pixel_words) {
        const auto data = mesh86_upload(self, table.bytes);
        if (!data.resource) return "native Mesh86 could not allocate numeric descriptor table";
        auto* bytes = reinterpret_cast<unsigned char*>(data.cpu);
        std::memset(bytes, 0, table.bytes);
        for (const auto offset : table.records) {
            UINT words[8];
            if (!mesh86_read_record(pass.view_tables[table.guest], offset, words))
                return "native Mesh86 numeric descriptor is outside its table";
            if (words[0] == view_token_magic) {
                Mesh86Texture texture;
                if (!mesh86_texture(words, texture) || !image(texture)) return "native Mesh86 numeric image descriptor is invalid";
                const auto projected = mesh86_image_words(texture);
                std::memcpy(bytes + offset + 4, projected.data(), sizeof(projected));
            } else {
                std::memcpy(bytes + offset, words, sizeof(words));
            }
        }
        metadata.emplace_back(table.parameter, data.gpu);
    }
    const bool sampler = plan.sampler_parameter != no_index;
    if (sampler && !prepare_draw_sampler_heap(self, pass, list, true)) return "native Mesh86 sampler heap is unavailable";
    DrawSamplerHeap views;
    if (!descriptors.empty()) {
        const D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            static_cast<UINT>(descriptors.size()), D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
        if (FAILED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&views)))) return "native Mesh86 view heap allocation failed";
        auto cpu = views->GetCPUDescriptorHandleForHeapStart();
        const UINT step = device->GetDescriptorHandleIncrementSize(desc.Type);
        for (const auto& entry : descriptors) {
            if (entry.view.ViewDimension != D3D12_SRV_DIMENSION_UNKNOWN)
                device->CreateShaderResourceView(entry.resource, &entry.view, cpu);
            cpu.ptr += step;
        }
    }
    {
        x2w_startup::ExclusiveNoteLock keep(allocator_lock);
        const auto recorded = list_recordings.find(self);
        if (recorded == list_recordings.end() || !recorded->second) return "native Mesh86 list has no recording";
        recorded->second->mesh86_texture_pages.emplace_back(views, pipeline.texture_map_root);
    }
    for (const auto& entry : buffer_states)
        if (!entry.second) require_state(self, entry.first, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                                         D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    for (auto* resource : texture_states)
        require_state(self, resource, sampled_state(self, resource) | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    ID3D12DescriptorHeap* heaps[2]{};
    UINT heap_count = 0;
    if (views) heaps[heap_count++] = views.Get();
    if (sampler) heaps[heap_count++] = pass.sampler_heap.Get();
    if (heap_count) list->SetDescriptorHeaps(heap_count, heaps);
    list->SetGraphicsRootSignature(pipeline.texture_map_root.Get());
    for (unsigned index = 0; index < 2; ++index) {
        const auto& stage = *stages[index];
        if (stage.constants_parameter != no_index)
            list->SetGraphicsRoot32BitConstants(stage.constants_parameter, stage.constants_words, constants[index].words.data(), 0);
        if (stage.table_parameter != no_index) {
            auto gpu = views->GetGPUDescriptorHandleForHeapStart();
            gpu.ptr += UINT64{stage.table_start} * device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            list->SetGraphicsRootDescriptorTable(stage.table_parameter, gpu);
        }
    }
    for (const auto& [parameter, address] : metadata) list->SetGraphicsRootShaderResourceView(parameter, address);
    if (sampler) list->SetGraphicsRootDescriptorTable(plan.sampler_parameter, pass.sampler_heap->GetGPUDescriptorHandleForHeapStart());
    pass.heap_set = false;
    static LONG binds;
    if (first_calls(binds, 32))
        log("x2w-mesh86 native %016llx: bound live resources, physical_views=%zu sampler_heap=%d",
            pass.pipeline->own().mesh86_key, descriptors.size(), sampler);
    return nullptr;
} catch (const std::bad_alloc&) {
    return "native Mesh86 resource binding allocation failed";
}
