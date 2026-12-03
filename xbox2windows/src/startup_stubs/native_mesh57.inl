// Included after both the native graphics compiler and the desktop stream validator.
// Materialize the guest V# words a mesh stage reads numerically. A token names a desktop SRV: its
// captured description and resource supply the dimensional fields the guest reads. Raw title bytes
// are already a guest descriptor and enter the table unchanged.
bool mesh57_descriptor_entry(const UINT (&slot)[8], std::array<UINT,8>& words)
{
    words = {};
    if (slot[0] != view_token_magic) {
        std::memcpy(words.data(), slot, sizeof(slot));
        return true;
    }
    ViewRecord record{};
    if (!token_view(slot, record) || record.slot != 18 ||
        record.desc_bytes < sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC))
        return true; // not a texture SRV: the table entry stays zero
    D3D12_SHADER_RESOURCE_VIEW_DESC view{};
    std::memcpy(&view, record.desc, sizeof(view));
    const bool one = view.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE1D;
    const bool two = view.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D;
    const bool array = view.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    if (!one && !two && !array) return true;
    Wrapper* owner = record.resource ? as_wrapper(reinterpret_cast<const void*>(record.resource)) : nullptr;
    ID3D12Resource* resource = owner ? sampled_address_texture(owner) : nullptr;
    if (!resource) return true;
    const auto desc = resource->GetDesc();
    if (desc.Dimension != (one ? D3D12_RESOURCE_DIMENSION_TEXTURE1D : D3D12_RESOURCE_DIMENSION_TEXTURE2D))
        return true;
    const UINT base = one ? view.Texture1D.MostDetailedMip : array ? view.Texture2DArray.MostDetailedMip :
        view.Texture2D.MostDetailedMip;
    const UINT levels = one ? view.Texture1D.MipLevels : array ? view.Texture2DArray.MipLevels :
        view.Texture2D.MipLevels;
    if (base >= desc.MipLevels || !levels) return true;
    const UINT width = static_cast<UINT>((std::max)(UINT64{1}, desc.Width >> base)) - 1;
    const UINT height = (std::max)(1u, desc.Height >> base) - 1;
    const UINT last = (std::min)(levels, UINT{desc.MipLevels} - base) - 1;
    words[1] = (width & 3) << 30;
    words[2] = (width >> 2) | (height << 14);
    words[3] = (last & 15) << 16;
    // Guest base address words. The desktop resource is resolved through its title-memory address;
    // the numeric consumer only reads the dimensional words today, but the table keeps the pair so
    // a word-5 read observes the same nonzero descriptor the title wrote.
    const auto address = reinterpret_cast<u64>(owner->own().title_memory);
    words[4] = static_cast<UINT>(address);
    words[5] = static_cast<UINT>(address >> 32);
    return true;
}

// Resolve every SRV before recording barriers or a descriptor table. A guest root address
// has no descriptor length; use the remaining proven GPU allocation, including for indexed reads.
const char* bind_mesh57_buffers(Wrapper* self, Pass& pass, ID3D12GraphicsCommandList* list, ID3D12Resource* arguments)
{
    const auto* info = pipeline_info(pass.pipeline);
    if (!info) return "missing MS creation metadata";
    const auto& reads = info->mesh57_reads;
    const auto& spans = info->mesh57_pixel_spans;
    const bool descriptor_words = info->mesh57_descriptor_word_table != UINT_MAX;
    if (descriptor_words != (pass.indirect_graphics.mesh57_descriptor_word_parameter != UINT_MAX) ||
        (descriptor_words && pass.indirect_graphics.mesh57_descriptor_word_guest != info->mesh57_descriptor_word_table))
        return "MS descriptor word root binding is missing or stale";
    if (reads.empty() && spans.empty() && !descriptor_words) {
        list->SetGraphicsRootSignature(pass.indirect_graphics.root);
        return nullptr;
    }
    const UINT descriptor_word_parameter = pass.indirect_graphics.mesh57_descriptor_word_parameter;
    x2w_upload::Allocation word_range{};
    D3D12_SHADER_RESOURCE_VIEW_DESC word_srv{};
    D3D12_GPU_DESCRIPTOR_HANDLE word_gpu{};
    if (descriptor_words) {
        constexpr UINT entries = 1024, words_per_entry = 8;
        constexpr UINT bytes = entries * words_per_entry * sizeof(UINT);
        auto* data = static_cast<UINT*>(list_allocate_upload(self, bytes, D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT));
        if (!data) return "MS descriptor word table allocation failed";
        std::memset(data, 0, bytes);
        for (UINT slot_index = 0; slot_index < entries; ++slot_index) {
            const auto at = pass.title_view_heap.record(UINT64{slot_index} * 32, 32);
            if (!at || !x2w_local::readable(reinterpret_cast<const void*>(at), 32)) continue;
            UINT slot[8]{};
            if (!copy_title_bytes(slot, reinterpret_cast<const void*>(at), sizeof(slot)))
                return "MS descriptor word table slot is unreadable";
            std::array<UINT, words_per_entry> words{};
            if (!mesh57_descriptor_entry(slot, words)) return "MS descriptor word table slot is not a descriptor";
            std::memcpy(data + slot_index * words_per_entry, words.data(), sizeof(words));
        }
        word_range = list_upload_range(self, reinterpret_cast<u64>(data), bytes);
        if (!word_range.resource || !word_range.gpu)
            return "MS descriptor word table has no GPU-backed upload";
        word_srv.Format = DXGI_FORMAT_R32_UINT;
        word_srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        word_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        word_srv.Buffer = {word_range.offset / 4, entries * words_per_entry, 0, D3D12_BUFFER_SRV_FLAG_NONE};
    }
    std::array<IndirectBufferView,32> views{};
    if (reads.size() > views.size()) return "too many MS buffer reads";
    constexpr u64 raw_limit = u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    for (size_t i = 0; i < reads.size(); ++i) {
        const auto& read = reads[i];
        auto& view = views[i];
        if (read.root_address) {
            const auto address = pass.root_address[read.root_parameter];
            if (!address) return "missing MS root SRV address";
            if (auto range = list_upload_range(self, address, read.minimum_bytes, true); range.resource) {
                view = {range.resource, range.offset, range.bytes, 0, true};
            } else {
                const auto placed = placed_buffer_range(self->own().list_device, address, read.minimum_bytes);
                if (placed.reject)
                    return "MS root SRV lacks a complete GPU-backed range";
                if (placed.owner && placed.owner->own().real) {
                    auto* backing = static_cast<ID3D12Resource*>(placed.owner->own().real);
                    const auto offset = address - reinterpret_cast<u64>(placed.owner->own().title_memory);
                    const auto width = backing->GetDesc().Width;
                    if (address >> 48 || offset >= width || width - offset > raw_limit)
                        return "MS root SRV range outside raw buffer limits";
                    const UINT words[]{static_cast<UINT>(address), static_cast<UINT>(address >> 32),
                                       static_cast<UINT>(width - offset), 0};
                    view = indirect_table_buffer(self, words);
                } else if (committed_root_srv(self, address, read.minimum_bytes, &view.resource, &view.offset)) {
                    view.bytes = view.resource->GetDesc().Width - view.offset;
                } else {
                    return "MS root SRV lacks a complete GPU-backed range";
                }
            }
        } else {
            const auto entry = pass.view_tables[read.root_parameter].record(read.offset, 32);
            if (!entry || !x2w_local::readable(reinterpret_cast<const void*>(entry), 32))
                return "MS descriptor table slot is absent";
            UINT words[8]{};
            std::memcpy(words, reinterpret_cast<const void*>(entry), sizeof(words));
            if (words[0] == view_token_magic) {
                ViewRecord record{};
                if (!token_view(words, record) || (record.slot != 18 && record.slot != 17))
                    return "MS descriptor table slot is not an SRV or CBV";
                if (record.slot == 17 && record.desc_bytes < 12)
                    return "MS descriptor table CBV lacks its buffer location and size";
            } else {
                const UINT stride = (words[1] >> 16) & 0x3fffu;
                // Byte loads ignore FORMAT and DST_SEL. They still need linear buffer addressing.
                // V# word 1 has both swizzle bits; word 3 has TYPE, ADD_TID, INDEX_STRIDE and reserved bits.
                if ((words[1] & 0xc0000000u) || (words[3] & 0xcef80000u) || (!stride && words[3] != 0x31016facu))
                    return "unsupported MS native byte buffer descriptor";
            }
            view = indirect_table_buffer(self, words, false, nullptr, raw_limit,
                D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, false, false, nullptr, nullptr, nullptr, InputBufferUse::mesh_material);
        }
        if (!view.resource || view.resource == arguments || view.offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT ||
            view.bytes < read.minimum_bytes || view.bytes % 4 || view.bytes > raw_limit)
            return "MS buffer read exceeds its usable GPU-backed range";
    }
    UINT index = UINT_MAX;
    IndirectBufferView typed{};
    if (info->mesh57_heap_word != UINT_MAX) {
        if (!pass.mesh_heap_slots) return "MS direct read requires one bound shader-visible view heap";
        index = pass.constants[pass.indirect_graphics.constant_guest][info->mesh57_heap_word] & 1023u;
        if (index >= pass.mesh_heap_slots) return "selected MS heap index exceeds its logical descriptor count";
        const auto entry = pass.title_view_heap.record(UINT64{index} * 32, 32);
        if (!entry || !x2w_local::readable(reinterpret_cast<const void*>(entry), 32))
            return "selected MS heap slot is outside the bound shader-visible heap";
        UINT words[8]{};
        std::memcpy(words, reinterpret_cast<const void*>(entry), sizeof(words));
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        {
            ViewRecord record{};
            if (words[0] != view_token_magic || !token_view(words, record))
                return "selected MS heap slot lacks a registered SRV";
            if (record.slot != 18 || record.desc_bytes < sizeof(view)) return "selected MS heap slot is not an SRV";
            std::memcpy(&view,record.desc,sizeof(view));
        }
        if (view.Format != DXGI_FORMAT_R32_UINT || view.ViewDimension != D3D12_SRV_DIMENSION_BUFFER ||
            view.Buffer.Flags != D3D12_BUFFER_SRV_FLAG_NONE || view.Buffer.StructureByteStride ||
            !view.Buffer.NumElements || view.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
            return "selected MS heap SRV requires an R32_UINT buffer";
        typed = indirect_table_buffer(self, words, false, nullptr, u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP, 4);
        if (!typed.resource || typed.resource == arguments || typed.stride != 4 ||
            typed.bytes != UINT64{view.Buffer.NumElements} * 4)
            return "selected MS heap SRV lacks its complete GPU-backed range";
        if (!retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(typed.resource)))
            return "selected MS heap SRV could not be retained";
    }
    struct Sampled { Wrapper* owner; x2w_startup::ComPtr<ID3D12Resource> resource; D3D12_SHADER_RESOURCE_VIEW_DESC view; UINT slot; };
    std::vector<Sampled> textures;
    auto* device = device_of(self->own().list_device);
    for (const auto& span : spans) {
        if (span.last >= pass.mesh_heap_slots) return "PS texture index exceeds the bound guest heap";
        for (UINT slot=span.first; slot<=span.last; ++slot) {
            const auto at=pass.title_view_heap.record(UINT64{slot}*32,32);
            if (!at || !x2w_local::readable(reinterpret_cast<const void*>(at),32)) return "PS texture heap slot inaccessible";
            UINT token[2];
            std::memcpy(token,reinterpret_cast<const void*>(at),sizeof(token));
            ViewRecord record{};
            {
                x2w_startup::ExclusiveNoteLock guard(note_lock);
                if (token[0]!=view_token_magic || token[1]>=view_records().size()) return "PS heap slot lacks a registered SRV";
                record=view_records()[token[1]];
            }
            if (record.slot!=18 || record.desc_bytes<sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC)) return "PS texture heap requires an explicit SRV";
            Sampled sampled{};
            auto& srv=sampled.view;
            std::memcpy(&srv,record.desc,sizeof(srv));
            srv.Format=desktop_format(srv.Format);
            const bool array=span.dimension==5;
            if (srv.ViewDimension!=(array?D3D12_SRV_DIMENSION_TEXTURE2DARRAY:D3D12_SRV_DIMENSION_TEXTURE2D)) return "PS heap texture dimension mismatch";
            const auto family=[](DXGI_FORMAT f) {
                if (f>=DXGI_FORMAT_BC1_TYPELESS && f<=DXGI_FORMAT_BC1_UNORM_SRGB) return DXGI_FORMAT_BC1_TYPELESS;
                if (f>=DXGI_FORMAT_BC7_TYPELESS && f<=DXGI_FORMAT_BC7_UNORM_SRGB) return DXGI_FORMAT_BC7_TYPELESS;
                if (f>=DXGI_FORMAT_R8G8B8A8_TYPELESS && f<=DXGI_FORMAT_R8G8B8A8_SINT) return DXGI_FORMAT_R8G8B8A8_TYPELESS;
                return f;
            };
            if (!float_uav_format(srv.Format) && srv.Format!=DXGI_FORMAT_R8G8B8A8_UNORM_SRGB &&
                srv.Format!=DXGI_FORMAT_BC1_UNORM && srv.Format!=DXGI_FORMAT_BC1_UNORM_SRGB &&
                srv.Format!=DXGI_FORMAT_BC7_UNORM && srv.Format!=DXGI_FORMAT_BC7_UNORM_SRGB)
                return "PS heap texture requires a supported float or normalized SRV";
            if (record.resource) {
                sampled.owner=as_wrapper(reinterpret_cast<const void*>(record.resource));
                auto* tex=sampled_address_texture(sampled.owner);
                // Hold before the first use: the drain can free a retired texture that descriptors still name.
                if (tex && !sampled.owner->own().tiled_address_srv && !retire_hold(self,sampled.owner)) tex=nullptr;
                if (!tex || tex==arguments || std::find(pass.bound_targets,pass.bound_targets+pass.target_count,tex)!=pass.bound_targets+pass.target_count ||
                    (tex==pass.bound_depth && pass.depth_view_writable)) return "PS heap texture missing or aliased to a writable attachment";
                const auto d=tex->GetDesc();
                const UINT first=srv.Texture2D.MostDetailedMip, levels=srv.Texture2D.MipLevels;
                if (d.Dimension!=D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.SampleDesc.Count!=1 ||
                    (d.Format!=srv.Format && (d.Format!=family(d.Format) || family(srv.Format)!=d.Format)) ||
                    first>=d.MipLevels || !levels || (levels!=UINT_MAX && levels>d.MipLevels-first) ||
                    (array ? (!srv.Texture2DArray.ArraySize || srv.Texture2DArray.FirstArraySlice>=d.DepthOrArraySize ||
                        srv.Texture2DArray.ArraySize>d.DepthOrArraySize-srv.Texture2DArray.FirstArraySlice || srv.Texture2DArray.PlaneSlice)
                        : (d.DepthOrArraySize!=1 || srv.Texture2D.PlaneSlice))) return "PS texture SRV outside resource format, mip or array range";
                sampled.resource=tex;
                if (!retain_with_recording(self,sampled.resource)) return "PS texture lifetime retention failed";
            }
            sampled.slot=span.host_first+slot-span.first;
            textures.push_back(std::move(sampled));
        }
    }
    for (auto& texture : textures)
        if (texture.resource && !upload_texture(self,texture.owner,texture.resource.Get())) return "PS heap texture upload failed";
    const UINT prefix=spans.empty() ? (typed.resource ? index+1 : 0) :
        spans.back().host_first+(spans.back().last-spans.back().first+1);
    constexpr UINT capacity = 256;
    const auto increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    DrawSamplerHeap heap;
    UINT start = 0;
    {
        x2w_startup::ExclusiveNoteLock guard(allocator_lock);
        const auto recording = list_recordings.find(self);
        if (!self->own().list_open || recording == list_recordings.end() || !recording->second)
            return "MS descriptor table requires an open recording";
        auto& allocator = *recording->second;
        const bool need_heap = !reads.empty() || !spans.empty() || descriptor_words;
        const UINT required = static_cast<UINT>(reads.size()) + (descriptor_words ? 1u : 0u);
        const bool changed = index != allocator.mesh_heap_index ||
            (typed.resource && (allocator.mesh_heap_buffer != typed.resource || allocator.mesh_heap_begin != typed.offset ||
                                allocator.mesh_heap_size != typed.bytes));
        if (need_heap && (!spans.empty() || allocator.mesh_view_pages.empty() || changed || required > capacity - allocator.mesh_view_cursor)) {
            const D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, capacity + prefix,
                                                 D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
            if (FAILED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)))) return "MS descriptor heap allocation failed";
            try { allocator.mesh_view_pages.push_back(heap); }
            catch (const std::bad_alloc&) { return "MS descriptor heap could not be retained with its recording"; }
            allocator.mesh_view_cursor = 0;
            allocator.mesh_heap_index = index;
            allocator.mesh_heap_buffer = typed.resource;
            allocator.mesh_heap_begin = typed.offset;
            allocator.mesh_heap_size = typed.bytes;
            if (typed.resource) {
                D3D12_SHADER_RESOURCE_VIEW_DESC srv{DXGI_FORMAT_R32_UINT, D3D12_SRV_DIMENSION_BUFFER,
                                                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
                srv.Buffer.FirstElement = typed.offset / 4;
                srv.Buffer.NumElements = static_cast<UINT>(typed.bytes / 4);
                auto selected = heap->GetCPUDescriptorHandleForHeapStart();
                selected.ptr += SIZE_T{index} * increment;
                device->CreateShaderResourceView(typed.resource,&srv,selected);
            }
        } else if (need_heap) {
            heap = allocator.mesh_view_pages.back();
        }
        if (need_heap) {
            start = allocator.mesh_view_cursor + prefix;
            allocator.mesh_view_cursor = spans.empty() ? allocator.mesh_view_cursor + required : capacity;
        }
    }
    if (heap) for (auto& texture : textures) {
        auto dst=heap->GetCPUDescriptorHandleForHeapStart();
        dst.ptr+=SIZE_T{texture.slot}*increment;
        device->CreateShaderResourceView(texture.resource.Get(),&texture.view,dst);
        if (texture.resource) require_state(self, texture.resource.Get(), sampled_state(self, texture.resource.Get()));
    }
    auto handle = heap ? heap->GetCPUDescriptorHandleForHeapStart() : D3D12_CPU_DESCRIPTOR_HANDLE{};
    handle.ptr += SIZE_T{start} * increment;
    if (heap) for (size_t i = 0; i < reads.size(); ++i) {
        const auto& view = views[i];
        if (!retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(view.resource)))
            return "MS buffer could not be retained with its recording";
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER,
                                            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
        srv.Buffer = {view.offset / 4, static_cast<UINT>(view.bytes / 4), 0, D3D12_BUFFER_SRV_FLAG_RAW};
        device->CreateShaderResourceView(view.resource, &srv, handle);
        handle.ptr += increment;
    }
    if (descriptor_words) {
        if (!heap) return "MS descriptor word table has no shader-visible heap";
        auto word_cpu = heap->GetCPUDescriptorHandleForHeapStart();
        word_cpu.ptr += SIZE_T{start + reads.size()} * increment;
        device->CreateShaderResourceView(word_range.resource, &word_srv, word_cpu);
        word_gpu = heap->GetGPUDescriptorHandleForHeapStart();
        word_gpu.ptr += UINT64{start + reads.size()} * increment;
    }
    for (size_t i = 0; i < reads.size(); ++i)
        if (!views[i].upload) require_state(self, views[i].resource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (typed.resource && !typed.upload) require_state(self, typed.resource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    std::array<ID3D12DescriptorHeap*, 2> heaps{};
    UINT heap_count = 0;
    if (heap) heaps[heap_count++] = heap.Get();
    if (heap_count) list->SetDescriptorHeaps(heap_count, heaps.data());
    list->SetGraphicsRootSignature(pass.indirect_graphics.root);
    if (heap) {
        auto gpu = heap->GetGPUDescriptorHandleForHeapStart();
        gpu.ptr += UINT64{start} * increment;
        if (!reads.empty()) list->SetGraphicsRootDescriptorTable(1, gpu);
    }
    if (descriptor_word_parameter != UINT_MAX) {
        if (!word_gpu.ptr) return "MS descriptor word table has no GPU descriptor handle";
        list->SetGraphicsRootDescriptorTable(descriptor_word_parameter, word_gpu);
    }
    return nullptr;
}
// Slot-57 profile lookups that reached the cache, and the ones that opened the file (fixtures read both).
LONG mesh57_profile_lookups, mesh57_profile_opens;

extern "C" __declspec(dllexport) void x2w_d3d12_mesh57_profile_stats(LONG* lookups, LONG* opens)
{
    if (lookups) *lookups = mesh57_profile_lookups;
    if (opens) *opens = mesh57_profile_opens;
}

enum class Mesh57Outcome {
    disabled, ps_uncaptured, unsupported_stage_or_descriptor, missing_creation_root_or_state,
    profile_absent, profile_open_failed, profile_header, profile_pixel_entry, profile_version,
    profile_constants, profile_root_mapping, profile_view_count, profile_view_entries,
    profile_view_mapping, profile_heap_mapping, profile_input_length, profile_input_content,
    profile_trailing_bytes, profile_attachment_state, profile_creation_root, profile_exception,
    lowering_reached, lowering_refused, pipeline_refused, ready, count
};

volatile LONG64 mesh57_outcomes[static_cast<int>(Mesh57Outcome::count)];

void note_mesh57_outcome(Mesh57Outcome outcome)
{
    InterlockedIncrement64(&mesh57_outcomes[static_cast<int>(outcome)]);
}

void mesh57_outcome_line(char (&line)[1536])
{
    static constexpr const char* names[]{
        "disabled", "ps_uncaptured", "unsupported_stage_or_descriptor", "missing_creation_root_or_state",
        "profile_absent", "profile_open_failed", "profile_rejected_header", "profile_rejected_pixel_entry",
        "profile_rejected_version", "profile_rejected_constants", "profile_rejected_root_mapping",
        "profile_rejected_view_count", "profile_rejected_view_entries", "profile_rejected_view_mapping",
        "profile_rejected_heap_mapping", "profile_rejected_input_length", "profile_rejected_input_content",
        "profile_rejected_trailing_bytes", "profile_rejected_attachment_state", "profile_rejected_creation_root",
        "profile_rejected_exception", "lowering_reached", "lowering_refused", "pipeline_refused", "ready"
    };
    static_assert(std::size(names) == std::size(mesh57_outcomes));
    constexpr char prefix[] = "x2w-render native slot57 preparation:";
    std::memcpy(line, prefix, sizeof(prefix));
    int used = sizeof(prefix) - 1;
    for (int i = 0; i < static_cast<int>(Mesh57Outcome::count); ++i) {
        const auto count = InterlockedCompareExchange64(&mesh57_outcomes[i], 0, 0);
        const int remaining = static_cast<int>(sizeof(line)) - used;
        const int n = std::snprintf(line + used, remaining, " %s %lld", names[i], static_cast<long long>(count));
        if (n < 0 || n >= remaining)
            return;
        used += n;
    }
}

// The native mesh frontend refuses one fixed R1 group-index exchange shape. Do not hide any
// other translation refusal behind the publisher's pair. The refusal carries a code so a
// reworded message cannot silently disable the fallback.
bool is_mesh57_group_index_refusal(const x2w::UnsupportedComputeShader& error)
{
    return error.code && std::strcmp(error.code, "mesh57_group_index") == 0;
}

// The published pair is legacy input, so it needs its own opt-in. A default native-only
// run must keep the native refusal even when a pair is present on disk.
bool allow_published_mesh57_pair()
{
    return x2w_local::env_on("X2W_ALLOW_PUBLISHED_MESH57_PAIR");
}

// Version 4 is the publisher's slot 57 mesh manifest: stage ms, and every buffer SRV line
// carries the accessed byte span. The reads keep the translated register order and the table's
// own descriptor offset, instead of assuming the profile's view-entry order.
bool read_published_mesh57_manifest(u64 key, const D3D12_ROOT_SIGNATURE_DESC1& root,
                                    const std::vector<x2w_startup::Mesh57ViewEntry>& views,
                                    unsigned constant_parameter, unsigned constant_count,
                                    std::vector<x2w_startup::Mesh57BufferRead>& reads,
                                    std::string& why)
{
    wchar_t path[MAX_PATH];
    std::string text;
    reads.clear();
    if (!cache_path(path, L"", key, L".ms57.txt") || !read_text(path, text)) {
        why = "published MS57 manifest is absent";
        return false;
    }
    bool header = false, stage = false, ud = false;
    unsigned ud_count = 0;
    std::vector<bool> ud_ok;
    for (std::size_t at = 0; at < text.size();) {
        std::size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(at, end - at);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        at = end + 1;
        if (line.empty()) continue;
        if (line == "x2w-manifest 4") {
            if (header) {
                why = "published MS57 manifest repeats its header";
                return false;
            }
            header = true;
        } else if (line == "stage ms") {
            stage = true;
        } else if (line.compare(0, 3, "ud ") == 0) {
            unsigned count = 0;
            int used = 0;
            if (ud || std::sscanf(line.c_str(), "ud %u%n", &count, &used) != 1 ||
                used != static_cast<int>(line.size()) || count > constant_count || count > 64) {
                why = "published MS57 manifest constant layout differs from the profile: " + line;
                return false;
            }
            ud = true;
            ud_count = count;
            ud_ok.assign(count, false);
        } else if (line.compare(0, 6, "udsrc ") == 0) {
            unsigned index = 0, parameter = 0, word = 0;
            int used = 0;
            if (!ud || std::sscanf(line.c_str(), "udsrc %u rootconst %u %u%n", &index, &parameter, &word, &used) != 3 ||
                used != static_cast<int>(line.size()) || index >= ud_count || ud_ok[index] ||
                parameter != constant_parameter || word != index) {
                why = "published MS57 manifest constant layout differs from the profile: " + line;
                return false;
            }
            ud_ok[index] = true;
        } else if (line.compare(0, 4, "srv ") == 0) {
            unsigned index = 0, parameter = 0, offset = 0, bytes = 0;
            char kind[16] = "", source[16] = "";
            int used = 0;
            int fields = std::sscanf(line.c_str(), "srv %u %15s %15s %u %u bytes %u%n",
                                     &index, kind, source, &parameter, &offset, &bytes, &used);
            bool direct = false;
            if (fields == 6 && used == static_cast<int>(line.size())) {
                direct = false;
            } else {
                used = 0;
                fields = std::sscanf(line.c_str(), "srv %u %15s root %u bytes %u%n",
                                     &index, kind, &parameter, &bytes, &used);
                if (fields != 4 || used != static_cast<int>(line.size())) {
                    why = "invalid MS57 manifest srv line: " + line;
                    return false;
                }
                offset = 0;
                direct = true;
            }
            if (std::strcmp(kind, "buf") || index != reads.size() || index >= 32 || parameter >= 16 ||
                !bytes || bytes % 4 || bytes > (1u << 20) || (!direct && offset % 32)) {
                why = "unsupported MS57 manifest buffer read: " + line;
                return false;
            }
            if (!direct && std::strcmp(source, "table")) {
                why = "unsupported MS57 manifest read source: " + line;
                return false;
            }
            reads.push_back({parameter, offset, bytes, direct});
        } else if (line.compare(0, 4, "uav ") == 0) {
            why = "published MS57 pair writes a UAV, which the fallback does not bind";
            return false;
        }
    }
    if (!header || !stage) {
        why = "published MS57 manifest is not a version 4 mesh manifest";
        return false;
    }
    if (!ud || std::find(ud_ok.begin(), ud_ok.end(), false) != ud_ok.end()) {
        why = "published MS57 manifest constant layout differs from the profile";
        return false;
    }
    if (reads.empty()) {
        why = "published MS57 manifest names no mesh buffer read";
        return false;
    }
    for (const auto& read : reads) {
        const bool mapped = std::any_of(views.begin(), views.end(), [&](const auto& view) {
            return view.root_parameter == read.root_parameter &&
                   (view.root_address != 0) == read.root_address;
        });
        if (!mapped) {
            why = "published MS57 manifest read is not mapped by the profile";
            return false;
        }
        if (read.root_parameter >= root.NumParameters) {
            why = "published MS57 manifest read names no creation root parameter";
            return false;
        }
        const auto& parameter = root.pParameters[read.root_parameter];
        if (read.root_address ? parameter.ParameterType != D3D12_ROOT_PARAMETER_TYPE_SRV
                              : parameter.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
            why = "published MS57 manifest read disagrees with the creation root";
            return false;
        }
    }
    return true;
}

#ifdef X2W_NATIVE_SHADERS
void prepare_native_mesh57(Wrapper* pipeline)
{
    wchar_t sdk[MAX_PATH], path[MAX_PATH];
    const DWORD sdk_length = GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", sdk, MAX_PATH);
    if (!sdk_length || sdk_length >= MAX_PATH)
        return note_mesh57_outcome(Mesh57Outcome::disabled);
    const auto* info = pipeline_info(pipeline);
    const auto refuse = [](const char* reason) {
        static LONG refusals;
        if (first_calls(refusals, 12)) log("x2w-render native slot57 mesh refused: %s", reason);
    };
    if (!info || info->desc.size() != 0x300) {
        refuse("unsupported fixed descriptor");
        return note_mesh57_outcome(Mesh57Outcome::unsupported_stage_or_descriptor);
    }
    u64 fields[0x300 / sizeof(u64)];
    std::memcpy(fields, info->desc.data(), sizeof(fields));
    const bool depth_only = !fields[5] && !fields[6];
    if (!info->fixed_ms || (!depth_only && !info->fixed_ps)) {
        refuse("unsupported or uncaptured shader stages");
        // A nonzero PS pointer without any PS bytes fails capture and cannot use the depth-only path.
        if (fields[5] && !fields[6])
            return note_mesh57_outcome(Mesh57Outcome::ps_uncaptured);
        return note_mesh57_outcome(Mesh57Outcome::unsupported_stage_or_descriptor);
    }
    const auto& ms_bytes = *info->fixed_ms;
    const std::vector<unsigned char> empty;
    const auto& ps_bytes = depth_only ? empty : *info->fixed_ps;
    auto* root = as_wrapper(reinterpret_cast<const void*>(fields[0]));
    if (!root || root->own().kind != root_signature_kind || !root->own().real || !root_info(root) ||
        fields[2] != info->state_a.size() || fields[4] != info->state_b.size()) {
        if (depth_only) refuse("missing depth-only creation root or fixed state");
        return note_mesh57_outcome(Mesh57Outcome::missing_creation_root_or_state);
    }
    std::vector<unsigned char> root_blob;
    {
        x2w_startup::ExclusiveNoteLock guard(note_lock);
        const auto it = root_blobs().find(root);
        if (it == root_blobs().end()) {
            if (depth_only) refuse("missing depth-only creation root blob");
            return note_mesh57_outcome(Mesh57Outcome::missing_creation_root_or_state);
        }
        root_blob = it->second;
    }
    constexpr char revision[] = "x2w-startup-mesh-57-5";
    const u64 key = fnv_part(root_blob, fnv_part(ps_bytes, fnv_part(ms_bytes, fnv_bytes(revision, sizeof(revision) - 1))));
    const auto normalized = x2w_startup::normalize_mesh57_descriptor(info->desc);
    const auto variant = fnv_part(info->state_b, fnv_part(info->state_a, fnv_part(normalized, key)));
    if (!cache_path(path, L"", variant, L".mesh57-state")) {
        if (depth_only) refuse("depth-only profile cache unavailable");
        return note_mesh57_outcome(Mesh57Outcome::profile_absent);
    }
    InterlockedIncrement(&mesh57_profile_lookups);
    // Profiles are placed before the process starts and most creations have none: skip the open when the
    // cache listing has no such name. A profile written while the process runs is read by the next one.
    if (cache_lookup(L"", variant, L".mesh57-state") == x2w_startup::CacheLookup::absent) {
        if (depth_only) {
            static LONG missing;
            if (first_calls(missing, 12)) log("x2w-render native slot57 mesh %016llx refused: depth-only profile absent", key);
        }
        return note_mesh57_outcome(Mesh57Outcome::profile_absent);
    }
    InterlockedIncrement(&mesh57_profile_opens);
    std::ifstream file(std::filesystem::path(path), std::ios::binary);
    if (!file) {
        if (depth_only) refuse("depth-only profile could not be opened");
        return note_mesh57_outcome(Mesh57Outcome::profile_open_failed);
    }
    // A present profile keeps the reviewed gate even when its bytes do not match. The opt-in
    // derivation below must not replace a file a person already supplied.
    info->mesh57_reviewed_present = true;
    auto refusal = Mesh57Outcome::profile_exception;
    const auto profile_error = [&](Mesh57Outcome reason, const auto& message) {
        refusal = reason;
        return std::runtime_error(message);
    };
    try {
        x2w_startup::Mesh57Profile profile{};
        if (!file.read(reinterpret_cast<char*>(&profile), sizeof(profile)))
            throw profile_error(Mesh57Outcome::profile_header, "invalid profile header");
        const bool pixel_heap = !std::memcmp(profile.magic,"X2WM576",8);
        const bool direct_heap = pixel_heap || !std::memcmp(profile.magic, "X2WM575", 8);
        const bool buffers = direct_heap || !std::memcmp(profile.magic, "X2WM574", 8);
        const bool mapped = buffers || !std::memcmp(profile.magic, "X2WM573", 8);
        const bool varying_pixel = mapped || !std::memcmp(profile.magic, "X2WM572", 8);
        x2w_startup::Mesh57PixelEntry entry{};
        if (varying_pixel) {
            if (!file.read(reinterpret_cast<char*>(&entry), sizeof(entry)))
                throw profile_error(Mesh57Outcome::profile_pixel_entry, "truncated fixed pixel entry");
        } else if (std::memcmp(profile.magic, "X2WM571", 8)) {
            throw profile_error(Mesh57Outcome::profile_version, "unknown fixed profile version");
        }
        if (depth_only && (pixel_heap || entry.enable || entry.address || entry.wave_size))
            throw profile_error(Mesh57Outcome::profile_pixel_entry, "depth-only profile contains pixel entry metadata");
        x2w_startup::Mesh57ConstantEntry mapping{};
        if (mapped) {
            if (!file.read(reinterpret_cast<char*>(&mapping), sizeof(mapping)) || mapping.root_parameter >= 16 ||
                !mapping.count || mapping.count > 8 || !root_heap_flags(root))
                throw profile_error(Mesh57Outcome::profile_constants, "invalid MS constant mapping or guest root is not deferred");
        } else if (!root_info(root)->empty() || root_heap_flags(root)) {
            throw profile_error(Mesh57Outcome::profile_root_mapping, "fixed mesh profile lacks guest root mapping");
        }
        std::vector<x2w_startup::Mesh57ViewEntry> view_entries;
        if (buffers) {
            UINT count{};
            if (!file.read(reinterpret_cast<char*>(&count), sizeof(count)) || !count || count > 15)
                throw profile_error(Mesh57Outcome::profile_view_count, "invalid MS view entry count");
            view_entries.resize(count);
            if (!file.read(reinterpret_cast<char*>(view_entries.data()), count * sizeof(view_entries[0])))
                throw profile_error(Mesh57Outcome::profile_view_entries, "truncated MS view mappings");
            for (const auto& e : view_entries)
                if (e.root_address > 1) throw profile_error(Mesh57Outcome::profile_view_mapping, "invalid MS view mapping");
        }
        UINT heap_sgpr{};
        if (direct_heap && (!file.read(reinterpret_cast<char*>(&heap_sgpr), sizeof(heap_sgpr)) ||
                            !(root_heap_flags(root) & D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED)))
            throw profile_error(Mesh57Outcome::profile_heap_mapping, "missing MS resource heap mapping");
        const auto match = [&](UINT part, const char* name, const void* bytes, size_t size) {
            if (size != profile.lengths[part])
                throw profile_error(Mesh57Outcome::profile_input_length, std::string("profile input bytes differ: ") + name +
                                    " length " + std::to_string(profile.lengths[part]) + " != " + std::to_string(size));
            if (!size)
                return;
            std::string copy(size, 0);
            if (!file.read(copy.data(), size) || std::memcmp(copy.data(), bytes, size))
                throw profile_error(Mesh57Outcome::profile_input_content, std::string("profile input bytes differ: ") + name + " content");
        };
        match(0, "normalized descriptor", normalized.data(), normalized.size());
        match(1, "state_a", info->state_a.data(), info->state_a.size());
        match(2, "state_b", info->state_b.data(), info->state_b.size());
        match(3, "root blob", root_blob.data(), root_blob.size());
        match(4, "mesh shader", ms_bytes.data(), ms_bytes.size());
        match(5, "pixel shader", ps_bytes.data(), ps_bytes.size());
        if (file.peek() != EOF)
            throw profile_error(Mesh57Outcome::profile_trailing_bytes, "profile input bytes differ: trailing bytes after the pixel shader");
        if (depth_only) {
            if (profile.targets.NumRenderTargets)
                throw profile_error(Mesh57Outcome::profile_attachment_state, "depth-only profile has color targets");
            if (!profile.depth.DepthEnable || profile.depth.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ALL)
                throw profile_error(Mesh57Outcome::profile_attachment_state, "depth-only profile requires enabled depth writes");
            const auto format = profile.depth_format;
            if (format != DXGI_FORMAT_D16_UNORM && format != DXGI_FORMAT_D32_FLOAT &&
                format != DXGI_FORMAT_D24_UNORM_S8_UINT && format != DXGI_FORMAT_D32_FLOAT_S8X24_UINT)
                throw profile_error(Mesh57Outcome::profile_attachment_state, "depth-only profile requires a typed DSV format");
        }
        if ((!depth_only && !profile.targets.NumRenderTargets) || profile.targets.NumRenderTargets > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT ||
            ((profile.depth.DepthEnable || profile.depth.StencilEnable) && profile.depth_format == DXGI_FORMAT_UNKNOWN) ||
            profile.samples.Count != 1 ||
            profile.samples.Quality || profile.sample_mask != UINT_MAX ||
            (profile.wave_size != 32 && profile.wave_size != 64))
            throw profile_error(Mesh57Outcome::profile_attachment_state, "unsupported fixed attachment or sample state");
        if (depth_only && !mesh_hardware_depth())
            throw profile_error(Mesh57Outcome::pipeline_refused, "depth-only mesh requires a physical adapter");
        const std::string ms(ms_bytes.begin(), ms_bytes.end()), ps(ps_bytes.begin(), ps_bytes.end());
        x2w::MeshStageLayout mesh_layout{profile.threads, profile.vertices, profile.primitives,
                                         profile.topology, profile.group_stride, profile.wave_size == 32};
        mesh_layout.packed_parameters = varying_pixel;
        if (direct_heap) {
            mesh_layout.resource_heap_sgpr = heap_sgpr;
            mesh_layout.validate_uint_heap_reads = true;
        }
        x2w_startup::ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
        const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* guest_desc = nullptr;
        if (mapped) {
            if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(root_blob.data(), root_blob.size(), IID_PPV_ARGS(&deserializer))) ||
                FAILED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &guest_desc)))
                throw profile_error(Mesh57Outcome::profile_creation_root, "invalid MS creation root signature");
            mesh_layout.root_inputs.push_back({mapping.sgpr, mapping.root_parameter, mapping.count});
            for (const auto& e : view_entries)
                mesh_layout.root_inputs.push_back({e.sgpr, e.root_parameter, 0, e.root_address != 0});
        }
        // This milestone overlaps the terminal counts below.
        note_mesh57_outcome(Mesh57Outcome::lowering_reached);
        refusal = Mesh57Outcome::lowering_refused;
        std::vector<x2w_startup::Mesh57BufferRead> reads;
        std::vector<x2w::PixelHeapSpan> spans;
        std::vector<D3D12_STATIC_SAMPLER_DESC> samplers;
        UINT heap_word = UINT_MAX;
        UINT descriptor_word_table = UINT_MAX;
        std::vector<unsigned char> ms_code, ps_code;
        const auto prepare_native = [&] {
            auto native = mapped ? x2w::translate_mesh_program(ms, mesh_layout, guest_desc->Desc_1_1)
                                 : x2w::translate_mesh_program(ms, mesh_layout);
            descriptor_word_table = native.mesh_descriptor_word_table;
            const bool mapped_constants = mapped && native.constants.size() == 1 &&
                native.constants[0].root_parameter == mapping.root_parameter && native.constants[0].count == mapping.count &&
                native.constants[0].first_sgpr == mapping.sgpr;
            const bool descriptor_words = native.mesh_descriptor_word_table != ~0u;
            if (descriptor_words) {
                if (!mapped || !direct_heap)
                    throw std::runtime_error("MS descriptor words require a directly indexed reviewed heap");
                if (native.mesh_descriptor_word_table >= guest_desc->Desc_1_1.NumParameters ||
                    guest_desc->Desc_1_1.pParameters[native.mesh_descriptor_word_table].ParameterType !=
                        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
                    throw std::runtime_error("MS descriptor word table is not a guest descriptor table");
            }
            if ((mapped ? !mapped_constants : !native.constants.empty()) || (!buffers && !native.bindings.empty()) ||
                (buffers && native.bindings.empty() && !descriptor_words) || !native.samplers.empty() || native.sampler_heap ||
                (direct_heap ? native.mesh_heap_reads.empty() && !descriptor_words : !native.mesh_heap_reads.empty()))
                throw std::runtime_error("MS needs root or heap bindings");
            // MeshStageLayout::heap_tokens is off here: the token views and cbuffer b1 are not bound yet.
            if (native.mesh_heap_tokens)
                throw std::runtime_error("MS heap token reads are not bound yet");
            for (const auto& guard : native.mesh_heap_reads) {
                if (guard.root_parameter != mapping.root_parameter || guard.dword >= mapping.count || guard.mask != 1023 ||
                    guard.shift || guard.base || (heap_word != UINT_MAX && heap_word != guard.dword))
                    throw std::runtime_error("unsupported MS resource heap index contract");
                heap_word = guard.dword;
            }
            if (buffers && !native.bindings.empty()) {
                if (native.bindings.empty() || native.bindings.size() > 32)
                    throw std::runtime_error("unsupported MS buffer binding count");
                for (auto b : native.bindings) {
                    if (b.shader_register != reads.size() || b.root_parameter >= guest_desc->Desc_1_1.NumParameters ||
                        b.root_parameter >= 16 || !b.required_bytes || b.array_count != 1 || b.array_position)
                        throw std::runtime_error("unsupported MS buffer register or span");
                    const bool direct = b.kind == x2w::ComputeViewKind::root_buffer_srv;
                    const auto& param = guest_desc->Desc_1_1.pParameters[b.root_parameter];
                    if (direct) {
                        if (param.ParameterType != D3D12_ROOT_PARAMETER_TYPE_SRV || b.byte_offset)
                            throw std::runtime_error("MS root buffer requires a root SRV");
                    } else {
                        if ((b.kind != x2w::ComputeViewKind::buffer_srv && b.kind != x2w::ComputeViewKind::byte_window_srv &&
                             b.kind != x2w::ComputeViewKind::heap_buffer_srv) ||
                            param.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
                            throw std::runtime_error("MS table read requires a scalar SRV");
                        // Validate this creation root's range even when reflection already classified the slot.
                        using Table = x2w::ComputeViewBinding::ScalarTable;
                        if (b.scalar_table != Table::unknown && b.scalar_table != Table::srv)
                            throw std::runtime_error("MS table binding is not an SRV");
                        b.scalar_table = Table::unknown;
                        x2w::apply_scalar_table_layout(b, param.DescriptorTable);
                        // A CBV range is read here through its memory as raw dwords, exactly like a
                        // byte-window SRV: s_buffer_load has no format, filtering or typed element.
                        // The console also reads descriptors past the last declared range (a table is
                        // just a heap region); those stay unclassified here and the submission resolves
                        // the slot's token, refusing anything that is not a buffer SRV or a CBV.
                        using ScalarTable = x2w::ComputeViewBinding::ScalarTable;
                        uint64_t declared_slots = 0;
                        for (UINT r = 0; r < param.DescriptorTable.NumDescriptorRanges; ++r) {
                            const auto& range = param.DescriptorTable.pDescriptorRanges[r];
                            const uint64_t first = range.OffsetInDescriptorsFromTableStart == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND
                                                       ? declared_slots : range.OffsetInDescriptorsFromTableStart;
                            declared_slots = (std::max)(declared_slots, first + range.NumDescriptors);
                        }
                        const bool past_table = b.scalar_table == ScalarTable::unknown && b.byte_offset / 32 >= declared_slots;
                        if ((b.scalar_table != ScalarTable::srv && b.scalar_table != ScalarTable::declared_cbv &&
                             !past_table) || b.byte_offset % 32)
                            throw std::runtime_error("MS buffer slot outside a verified SRV range");
                    }
                    reads.push_back({b.root_parameter, b.byte_offset, b.required_bytes, direct});
                }
            }
            std::string ps_ir;
            if (!depth_only && varying_pixel) {
                auto pixel = x2w::translate_mesh_pixel_program(ps, entry.enable, entry.address, entry.wave_size, pixel_heap ? &guest_desc->Desc_1_1 : nullptr);
                if (pixel_heap) {
                    if (pixel.pixel_heap_spans.empty()) throw std::runtime_error("missing PS texture heap reads");
                    spans=std::move(pixel.pixel_heap_spans);
                    for (const auto& c:pixel.constants)
                        if (c.root_parameter!=mapping.root_parameter || c.count!=mapping.count)
                            throw std::runtime_error("PS constants differ from the bound MS constant block");
                    for (const auto& s:pixel.samplers)
                        samplers.push_back(x2w_startup::decode_sampler(s.words,static_cast<UINT>(samplers.size()),s.comparison,s.explicit_lod));
                }
                if ((!pixel_heap && (!pixel.constants.empty() || !pixel.samplers.empty())) || !pixel.bindings.empty() || pixel.sampler_heap)
                    throw std::runtime_error("PS needs root or heap bindings");
                x2w::validate_raster_link(native, pixel);
                ps_ir = std::move(pixel.dxil_ir);
            } else if (!depth_only) {
                ps_ir = x2w::direct_gfx1013_constant_pixel(ps);
            }
            refusal = Mesh57Outcome::pipeline_refused;
            auto compiler = x2w::ShaderDxilCompiler::runtime_worker(sdk);
            const auto cache = std::filesystem::path(path).parent_path();
            const auto ms_output = compiler.compile(native.dxil_ir, L"ms_6_6", cache, x2w::ShaderSourceFormat::dxil_ir);
            ms_code.assign(ms_output.dxil.begin(), ms_output.dxil.end());
            if (!depth_only) {
                const auto ps_output = compiler.compile(ps_ir, L"ps_6_6", cache, x2w::ShaderSourceFormat::dxil_ir);
                ps_code.assign(ps_output.dxil.begin(), ps_output.dxil.end());
            }
        };
        bool published = false;
        std::string native_refusal;
        try {
            prepare_native();
        } catch (const x2w::UnsupportedComputeShader& error) {
            if (depth_only || !is_mesh57_group_index_refusal(error) || !allow_published_mesh57_pair()) throw;
            if (!buffers || direct_heap || descriptor_word_table != UINT_MAX)
                throw std::runtime_error("published MS57 pair does not describe this profile");
            native_refusal = error.what();
            published = true;
        }
        if (published) {
            // The native mesh frontend does not cover every fixed group-index exchange. The
            // publisher compiled the same source pair; use it with the reviewed profile state
            // and the manifest's register order, table offsets and accessed spans.
            refusal = Mesh57Outcome::pipeline_refused;
            std::string reason;
            if (!read_published_mesh57_manifest(key, guest_desc->Desc_1_1, view_entries, mapping.root_parameter,
                                                mapping.count, reads, reason)) {
                if (reason == "published MS57 manifest is absent") {
                    // With no published pair the native refusal is the result, as before.
                    refusal = Mesh57Outcome::lowering_refused;
                    throw x2w::UnsupportedComputeShader(native_refusal);
                }
                throw std::runtime_error(reason);
            }
            const auto read_cso = [&](const wchar_t* extension, std::vector<unsigned char>& out) {
                wchar_t cso[MAX_PATH];
                if (!cache_path(cso, L"", key, extension)) return false;
                std::ifstream file(std::filesystem::path(cso), std::ios::binary);
                if (!file) return false;
                out.assign(std::istreambuf_iterator<char>(file), {});
                return !out.empty();
            };
            if (!read_cso(L".ms57.cso", ms_code) || !read_cso(L".ps57.cso", ps_code))
                throw std::runtime_error("published MS57 pair is incomplete");
        }
        x2w::meshlet::MeshOnlyPipelineStream stream{};
        stream.root_signature.value = reinterpret_cast<ID3D12RootSignature*>(root);
        stream.ms.value = {ms_code.data(), ms_code.size()};
        if (!depth_only) stream.ps.value = {ps_code.data(), ps_code.size()};
        stream.blend.value = profile.blend;
        stream.sample_mask.value = profile.sample_mask;
        stream.rasterizer.value = profile.rasterizer;
        stream.depth_stencil.value = profile.depth;
        stream.rtv_formats.value = profile.targets;
        stream.dsv_format.value = profile.depth_format;
        stream.sample_desc.value = profile.samples;
        stream.topology.value = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        const D3D12_PIPELINE_STATE_STREAM_DESC desc{sizeof(stream), &stream};
        bool compute = false;
        char why[256]{};
        auto& state = pipeline->own();
        x2w_startup::ComPtr<ID3D12RootSignature> host;
        UINT descriptor_word_parameter = UINT_MAX;
        if (mapped) {
            D3D12_ROOT_PARAMETER1 params[3]{};
            auto& block = params[0];
            block.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            block.Constants = {0, 0, (mapping.count + 3) & ~3u};
            D3D12_DESCRIPTOR_RANGE1 range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, static_cast<UINT>(reads.size()), 0, 0,
                D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_STATIC_KEEPING_BUFFER_BOUNDS_CHECKS, 0};
            D3D12_DESCRIPTOR_RANGE1 word_range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 2,
                D3D12_DESCRIPTOR_RANGE_FLAG_NONE, 0};
            UINT count = 1;
            if (!reads.empty()) {
                params[count].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                params[count].ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
                params[count++].DescriptorTable = {1, &range};
            }
            if (descriptor_word_table != ~0u) {
                params[count].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                params[count].ShaderVisibility = D3D12_SHADER_VISIBILITY_MESH;
                params[count].DescriptorTable = {1, &word_range};
                descriptor_word_parameter = count;
                ++count;
            }
            D3D12_VERSIONED_ROOT_SIGNATURE_DESC host_desc{};
            host_desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
            // A descriptor-word-only stage reads the table through its descriptor table; the
            // resource-heap flag would then be declared but unused and DXIL validation refuses it.
            const bool host_heap = direct_heap && (heap_word != UINT_MAX || descriptor_word_table == UINT_MAX);
            host_desc.Desc_1_1 = {count, params, static_cast<UINT>(samplers.size()), samplers.data(),
                host_heap ? D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED :
                            D3D12_ROOT_SIGNATURE_FLAG_NONE};
            x2w_startup::ComPtr<ID3DBlob> blob;
            if (FAILED(D3D12SerializeVersionedRootSignature(&host_desc, &blob, nullptr)) || !blob ||
                FAILED(device_of(the_device)->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                                   IID_PPV_ARGS(&host))))
                throw std::runtime_error("failed to create MS b0 constant root");
        }
        state.real = build_stream_pipeline(&desc, why, sizeof(why), compute, state.indirect_graphics, state.pipeline_root,
                                          host ? host.Get() : static_cast<ID3D12RootSignature*>(root->own().real), true);
        if (!state.real)
            throw std::runtime_error(why);
        if (mapped) {
            static constexpr GUID lifetime{0xf74c6928,0xb063,0x4a00,{0xa5,0xf0,0x79,0xe3,0x60,0xa4,0xf1,0x09}};
            auto* desktop = static_cast<ID3D12PipelineState*>(state.real);
            if (FAILED(desktop->SetPrivateDataInterface(lifetime, host.Get()))) {
                desktop->Release();
                state.real = nullptr;
                state.indirect_graphics = {};
                throw std::runtime_error("could not retain MS constant root");
            }
            state.indirect_graphics.constant_guest = mapping.root_parameter;
            state.indirect_graphics.mesh57_descriptor_word_parameter = descriptor_word_parameter;
            state.indirect_graphics.mesh57_descriptor_word_guest = descriptor_word_table;
            info->mesh57_pixel_spans = std::move(spans);
            info->mesh57_reads = std::move(reads);
            info->mesh57_heap_word = heap_word;
            info->mesh57_descriptor_word_table = descriptor_word_table;
        }
        note_mesh57_outcome(Mesh57Outcome::ready);
        log("x2w-render native slot57 mesh %016llx ready", key);
    } catch (const std::exception& e) {
        note_mesh57_outcome(refusal);
        log("x2w-render native slot57 mesh %016llx refused: %s", key, e.what());
    }
}

// The directory of dxcompiler.dll and dxil.dll for this path alone. X2W_MESH57_DXC_DIR does not
// turn on native translation for other programs. X2W_NATIVE_SHADERS remains a fallback so a run
// that already set it can still compile this one pipeline.
bool mesh57_derive_compiler_dir(wchar_t* sdk, DWORD capacity)
{
    DWORD length = GetEnvironmentVariableW(L"X2W_MESH57_DXC_DIR", sdk, capacity);
    if (!length || length >= capacity)
        length = GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", sdk, capacity);
    return length && length < capacity;
}

// The wave mode and thread-group size for the derived mesh. The captured stage bytes do not say
// either one: v_mbcnt_hi_u32_b32 and the 64-bit EXEC forms are valid in wave32 and assemble to the
// same bytes in both modes. The operator declares them, as a reviewed profile does, with
// X2W_MESH57_DERIVE_WAVE_SIZE and X2W_MESH57_DERIVE_THREADS. A missing or unparsable value is
// zero, and the layout reader then refuses the derived path.
x2w_startup::MeshDeclaredGroup mesh57_derive_declared_group()
{
    const auto number = [](const char* name) -> unsigned {
        char text[16];
        const DWORD length = GetEnvironmentVariableA(name, text, sizeof(text));
        if (!length || length >= sizeof(text))
            return 0;
        unsigned value = 0;
        for (DWORD i = 0; i < length; ++i) {
            if (text[i] < '0' || text[i] > '9')
                return 0;
            value = value * 10 + static_cast<unsigned>(text[i] - '0');
            if (value > 4096)
                return 0;
        }
        return value;
    };
    return {number("X2W_MESH57_DERIVE_WAVE_SIZE"), number("X2W_MESH57_DERIVE_THREADS")};
}

// Same variant name prepare_native_mesh57 opens. Used when that function did not run because
// X2W_NATIVE_SHADERS is unset. A present file keeps the reviewed gate; this path does not parse it.
bool mesh57_reviewed_file_present(const PipelineInfo* info)
{
    if (!info || info->path != 57 || !info->fixed_ms || !info->fixed_ps || info->desc.size() != 0x300)
        return false;
    u64 fields[0x300 / sizeof(u64)];
    std::memcpy(fields, info->desc.data(), sizeof(fields));
    auto* root = as_wrapper(reinterpret_cast<const void*>(fields[0]));
    if (!root || root->own().kind != root_signature_kind || fields[2] != info->state_a.size() ||
        fields[4] != info->state_b.size())
        return false;
    std::vector<unsigned char> root_blob;
    {
        x2w_startup::ExclusiveNoteLock guard(note_lock);
        const auto it = root_blobs().find(root);
        if (it == root_blobs().end())
            return false;
        root_blob = it->second;
    }
    constexpr char revision[] = "x2w-startup-mesh-57-3";
    const u64 key = fnv_part(root_blob, fnv_part(*info->fixed_ps, fnv_part(*info->fixed_ms,
        fnv_bytes(revision, sizeof(revision) - 1))));
    const auto normalized = x2w_startup::normalize_mesh57_descriptor(info->desc);
    const auto variant = fnv_part(info->state_b, fnv_part(info->state_a, fnv_part(normalized, key)));
    wchar_t path[MAX_PATH];
    if (!cache_path(path, L"", variant, L".mesh57-state"))
        return false;
    std::ifstream file(std::filesystem::path(path), std::ios::binary);
    return static_cast<bool>(file);
}

x2w_startup::Mesh57DeriveCensus mesh57_derive_census;
SRWLOCK mesh57_derive_census_lock = SRWLOCK_INIT;

std::uint32_t mesh57_derive_u32(std::size_t value)
{
    return value > 0xffffffffu ? 0xffffffffu : static_cast<std::uint32_t>(value);
}

x2w_startup::Mesh57DeriveSample mesh57_derive_sample(Wrapper* pipeline, const PipelineInfo* info, int list_type)
{
    x2w_startup::Mesh57DeriveSample sample;
    sample.list_type = list_type;
    if (!pipeline)
        return sample;
    sample.real = pipeline->own().real ? 1 : 0;
    sample.mesh86 = pipeline->own().mesh86_key ? 1 : 0;
    sample.key = known_pipeline_key(pipeline);
    const PipelineInfo* base = info;
    for (int depth = 0; base && base->path == 55 && base->base && depth < 8; ++depth)
        base = pipeline_info(base->base);
    if (base && base != info)
        sample.base_path = base->path;
    if (!info)
        return sample;
    sample.path = info->path;
    sample.desc_bytes = mesh57_derive_u32(info->desc.size());
    sample.mesh_bytes = info->fixed_ms ? mesh57_derive_u32(info->fixed_ms->size()) : 0;
    sample.pixel_bytes = info->fixed_ps ? mesh57_derive_u32(info->fixed_ps->size()) : 0;
    sample.state_a = mesh57_derive_u32(info->state_a.size());
    sample.state_b = mesh57_derive_u32(info->state_b.size());
    if (info->desc.size() >= 15 * sizeof(u64)) {
        u64 words[15];
        std::memcpy(words, info->desc.data(), sizeof(words));
        sample.vertex_bytes = mesh57_derive_u32(static_cast<std::size_t>(words[10]));
        sample.pixel_length = mesh57_derive_u32(static_cast<std::size_t>(words[6]));
        sample.mesh_length = mesh57_derive_u32(static_cast<std::size_t>(words[14]));
    }
    if (info->path == 55) {
        x2w_startup::Mesh57PatchNote notes[x2w_startup::Mesh57DeriveSample::patch_slots];
        const auto scan = x2w_startup::mesh57_scan_slot55_patches(
            info->desc.data(), info->desc.size(), notes, x2w_startup::Mesh57DeriveSample::patch_slots);
        sample.patch_n = scan.notes;
        for (int i = 0; i < scan.notes; ++i) {
            sample.patch_tag[i] = notes[i].tag;
            sample.patch_size[i] = notes[i].bytes;
        }
    }
    const PipelineInfo* root_source = info;
    for (int depth = 0; root_source && root_source->path == 55 && root_source->base && depth < 8; ++depth)
        root_source = pipeline_info(root_source->base);
    if (root_source && root_source->desc.size() >= sizeof(u64)) {
        u64 root_bits = 0;
        std::memcpy(&root_bits, root_source->desc.data(), sizeof(root_bits));
        auto* root = as_wrapper(reinterpret_cast<const void*>(root_bits));
        if (root && root->own().kind == root_signature_kind) {
            sample.root_heap = root_heap_flags(root);
            if (const auto* params = root_info(root)) {
                sample.root_parameters = mesh57_derive_u32(params->size());
                for (const auto& parameter : *params) {
                    unsigned code = 255;
                    if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
                        code = 0;
                    else if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
                        code = 1;
                    else if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_CBV)
                        code = 2;
                    else if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_SRV)
                        code = 3;
                    else if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_UAV)
                        code = 4;
                    if (sample.root_param_n < x2w_startup::Mesh57DeriveSample::root_param_slots) {
                        sample.root_param_type[sample.root_param_n] = static_cast<std::uint8_t>(code);
                        sample.root_param_count[sample.root_param_n] = parameter.constants_count;
                        sample.root_param_n += 1;
                    }
                    if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
                        if (sample.root_constant_dwords <= ~std::uint32_t{0} - parameter.constants_count)
                            sample.root_constant_dwords += parameter.constants_count;
                        else
                            sample.root_constant_dwords = ~std::uint32_t{0};
                    } else if (sample.root_other != ~std::uint32_t{0}) {
                        sample.root_other += 1;
                    }
                }
            }
        }
    }
    const PipelineInfo* raster_source = root_source ? root_source : info;
    if (raster_source && raster_source->has_stream_rasterizer) {
        sample.raster = x2w_startup::same_pso_rasterizer(
                            raster_source->stream_rasterizer, x2w_startup::default_pso_rasterizer())
                            ? 1
                            : 2;
    }
    return sample;
}

void record_mesh57_derive(const char* reason, Wrapper* pipeline, const PipelineInfo* info, int list_type)
{
    const x2w_startup::Mesh57DeriveSample sample = mesh57_derive_sample(pipeline, info, list_type);
    bool first = false;
    AcquireSRWLockExclusive(&mesh57_derive_census_lock);
    first = mesh57_derive_census.note(reason, sample);
    ReleaseSRWLockExclusive(&mesh57_derive_census_lock);
    if (!first)
        return;
    char line[1024];
    if (x2w_startup::mesh57_derive_sample_line(reason, sample, line, sizeof(line)))
        log("%s", line);
}

void log_mesh57_derive_census()
{
    if (!x2w_local::env_on("X2W_MESH57_DERIVE_STATE"))
        return;
    x2w_startup::Mesh57DeriveCensus copy;
    AcquireSRWLockShared(&mesh57_derive_census_lock);
    copy = mesh57_derive_census;
    ReleaseSRWLockShared(&mesh57_derive_census_lock);
    char line[2048];
    if (x2w_startup::mesh57_derive_summary_line(copy, line, sizeof(line)))
        log("%s", line);
    if (x2w_startup::mesh57_derive_forwards_line(copy, line, sizeof(line)))
        log("%s", line);
}

// The census and the pipeline keep the first reason pointer. A formatted tag reason lives in
// this table so that pointer outlives both. Matching is by the characters, not the address.
const char* mesh57_stable_text(const char* text)
{
    static SRWLOCK lock = SRWLOCK_INIT;
    struct Kept { char text[80]; };
    static Kept kept[24];
    static int used = 0;
    if (!text || !text[0])
        return "slot 55 patch tag is not applied";
    AcquireSRWLockExclusive(&lock);
    for (int i = 0; i < used; ++i) {
        if (std::strcmp(kept[i].text, text) == 0) {
            const char* found = kept[i].text;
            ReleaseSRWLockExclusive(&lock);
            return found;
        }
    }
    if (used >= 24) {
        ReleaseSRWLockExclusive(&lock);
        return "slot 55 patch tag is not applied";
    }
    std::snprintf(kept[used].text, sizeof(kept[used].text), "%s", text);
    const char* stored = kept[used].text;
    used += 1;
    ReleaseSRWLockExclusive(&lock);
    return stored;
}

const char* derive_slot55_mesh(Wrapper* pipeline, Pass& pass)
{
    if (!pipeline || pipeline->own().real)
        return nullptr;
    const auto* info = pipeline_info(pipeline);
    if (!info)
        return "derived mesh has no captured pipeline";
    if (info->mesh57_derive_reason)
        return info->mesh57_derive_reason;
    Wrapper* base = info->base;
    const PipelineInfo* base_info = nullptr;
    for (int depth = 0; base && depth < 8; ++depth) {
        base_info = pipeline_info(base);
        if (!base_info || base_info->path != 55)
            break;
        base = base_info->base;
        base_info = nullptr;
    }
    if (!base_info || base_info->path != 57)
        return "pipeline is a derived slot 55";
    const auto patches = x2w_startup::mesh57_scan_slot55_patches(info->desc.data(), info->desc.size(), nullptr, 0);
    if (patches.decision == x2w_startup::Mesh57PatchDecision::unaligned) {
        info->mesh57_derive_reason = "slot 55 patches are not applied";
        return info->mesh57_derive_reason;
    }
    if (patches.decision == x2w_startup::Mesh57PatchDecision::other_tag) {
        char named[80];
        x2w_startup::mesh57_slot55_tag_reason(patches.other_tag, named, sizeof(named));
        info->mesh57_derive_reason = mesh57_stable_text(named);
        return info->mesh57_derive_reason;
    }
    D3D12_BLEND_DESC blend{};
    std::size_t where = 0;
    const bool has_blend = x2w_derived_blend::last_blend(info->desc.data(), info->desc.size(), blend, where);
    return derive_slot57_mesh(pipeline, pass, has_blend ? &blend : nullptr, base_info);
}

// Builds one desktop mesh PSO for a direct DispatchMesh when X2W_MESH57_DERIVE_STATE=1 and no
// reviewed profile was opened. Returns nullptr after publishing the PSO, or a stable reason.
// A reason that depends on the command list (attachments, the bound root) is not remembered.
const char* derive_slot57_mesh(Wrapper* pipeline, Pass& pass, const D3D12_BLEND_DESC* blend_override,
                                const PipelineInfo* source)
{
    if (!pipeline || pipeline->own().real)
        return nullptr;
    // `shaders` is the slot 57 program. `stored` is the pipeline this call is deriving.
    // A slot 55 failure is remembered on the slot 55 info. A reason the base already
    // has is returned and is not copied, except a blend or desktop pipeline reason when
    // this call has a blend override. This call does not write the base.
    const auto* shaders = source ? source : pipeline_info(pipeline);
    const auto* stored = pipeline_info(pipeline);
    if (!shaders || !stored)
        return "derived mesh has no captured pipeline";
    if (stored->mesh57_derive_reason)
        return stored->mesh57_derive_reason;
    if (shaders != stored && shaders->mesh57_derive_reason &&
        !(blend_override && x2w_startup::mesh57_blend_override_replaces(shaders->mesh57_derive_reason)))
        return shaders->mesh57_derive_reason;
    auto remember = [&](const char* why) {
        stored->mesh57_derive_reason = why;
        return why;
    };
    const auto* info = shaders;
    wchar_t sdk[MAX_PATH];
    if (!mesh57_derive_compiler_dir(sdk, MAX_PATH))
        return "derived mesh needs the native shader compiler";
    wchar_t cache[MAX_PATH];
    const DWORD cache_length = GetEnvironmentVariableW(L"X2W_SHADER_CACHE", cache, MAX_PATH);
    if (!cache_length || cache_length >= MAX_PATH)
        return "derived mesh needs a shader cache";
    x2w_startup::Mesh57PairRecord pair;
    pair.desc_bytes = info->desc.size();
    pair.mesh_captured = static_cast<bool>(info->fixed_ms);
    pair.pixel_captured = static_cast<bool>(info->fixed_ps);
    if (info->desc.size() >= 15 * sizeof(u64)) {
        u64 words[15];
        std::memcpy(words, info->desc.data(), sizeof(words));
        pair.vertex_pointer = words[9];
        pair.vertex_bytes = words[10];
        pair.pixel_length = words[6];
        pair.mesh_length = words[14];
    }
    if (const char* pair_why = x2w_startup::mesh57_fixed_pair_reason(pair))
        return remember(pair_why);
    if (shaders->mesh57_reviewed_present || mesh57_reviewed_file_present(shaders)) {
        if (shaders == stored)
            stored->mesh57_reviewed_present = true;
        return remember("a reviewed mesh profile is present");
    }
    u64 fields[0x300 / sizeof(u64)]{};
    std::memcpy(fields, info->desc.data(), sizeof(fields));
    auto* root = as_wrapper(reinterpret_cast<const void*>(fields[0]));
    if (!root || root->own().kind != root_signature_kind || !root->own().real || !root_info(root) ||
        fields[2] != info->state_a.size() || fields[4] != info->state_b.size())
        return remember("derived mesh root or state lengths do not match");
    const auto* guest_parameters = root_info(root);
    x2w_startup::Mesh57RootParameterView root_views[16];
    unsigned root_view_count = 0;
    if (guest_parameters && guest_parameters->size() <= 16) {
        root_view_count = static_cast<unsigned>(guest_parameters->size());
        for (unsigned i = 0; i < root_view_count; ++i) {
            const auto& parameter = (*guest_parameters)[i];
            root_views[i].type = parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ? 0u : 1u;
            root_views[i].constants = parameter.constants_count;
        }
    }
    const auto root_contract = x2w_startup::mesh57_root_contract(
        root_view_count ? root_views : nullptr, root_view_count, root_heap_flags(root));
    if (guest_parameters && guest_parameters->size() > 16)
        return remember("derived mesh guest root constants do not fit one user block");
    if (const char* root_why = x2w_startup::mesh57_root_bind_reason(root_contract))
        return remember(root_why);
    if (root_contract.bind_constants) {
        const auto mask = static_cast<unsigned char>((1u << root_views[0].constants) - 1u);
        if ((pass.constant_words_bound[0] & mask) != mask)
            return "derived mesh root constants are incomplete";
    }
    if (info->state_a.size() < x2w_pipeline_state::a_layout + 4)
        return remember("derived mesh state block is short");
    std::uint32_t layout_word = 0;
    std::memcpy(&layout_word, info->state_a.data() + x2w_pipeline_state::a_layout, sizeof(layout_word));
    if (layout_word != x2w_pipeline_state::a_layout_mesh)
        return remember("derived mesh requires the mesh layout word");
    const std::size_t shift = x2w_pipeline_state::a_mesh_shift;
    if (info->state_a.size() < shift)
        return remember("derived mesh state block is short");
    D3D12_BLEND_DESC blend{};
    const char* blend_why = nullptr;
    // Blend words sit at +0xD0 in the vertex layout and +0x124 in the mesh layout. The blend
    // reader applies that shift from the layout word at +0x004. A slot 55 blend patch replaces it.
    if (blend_override)
        blend = *blend_override;
    else if (!x2w_startup::state_block_blend(info->state_a.data(), info->state_a.size(), false, &blend, &blend_why))
        return remember(blend_why ? blend_why : "derived mesh blend was refused");
    x2w_pipeline_state::DepthStencilWords depth_words;
    if (!x2w_pipeline_state::read_depth_stencil_words(info->state_a.data(), info->state_a.size(), depth_words))
        return remember("derived mesh state block is short for depth");
    const x2w_pipeline_state::DepthStencil depth = x2w_pipeline_state::decode_depth_stencil(
        depth_words.depth, depth_words.stencil, depth_words.refmask, depth_words.refmask_bf);
    if (!depth.ok)
        return remember(depth.reason ? depth.reason : "derived mesh depth state was refused");
    if (depth.desc.DepthEnable || depth.desc.StencilEnable)
        return remember("derived mesh keeps depth and stencil disabled");
    auto* desktop = static_cast<ID3D12RootSignature*>(root->own().real);
    if (!pass.targets_bound || !pass.viewport_set || !pass.scissor_set || !pass.targets_single_sample ||
        pass.target_count != 1 || !pass.target0 || pass.dsv_format != DXGI_FORMAT_UNKNOWN ||
        pass.target_formats[0] == DXGI_FORMAT_UNKNOWN)
        return "derived mesh needs one single-sample color target, a viewport and a scissor";
    ID3D12RootSignature* bound_root = pass.root_heap_flags ? pass.deferred_root : pass.graphics_root;
    if (!bound_root || bound_root != desktop || pass.root != root_info(root) ||
        (pass.root_heap_flags && !root_contract.bind_constants))
        return "derived mesh root is not the bound desktop root";
    const std::string ms(info->fixed_ms->begin(), info->fixed_ms->end());
    const auto read = x2w_startup::mesh57_read_layout(ms, mesh57_derive_declared_group());
    if (!read.layout)
        return remember(read.reason ? read.reason : "derived mesh needs one immediate allocation");
    const auto layout = *read.layout;
    if (layout.threads != 64 || layout.wave_size != 64 || layout.topology != 2 || layout.group_stride != 0)
        return remember("derived mesh layout is not the bound group");
    try {
        x2w::MeshStageLayout mesh_layout;
        mesh_layout.threads = layout.threads;
        mesh_layout.max_vertices = layout.vertices;
        mesh_layout.max_primitives = layout.primitives;
        mesh_layout.topology = layout.topology;
        mesh_layout.group_stride = layout.group_stride;
        mesh_layout.wave32 = layout.wave_size == 32;
        D3D12_ROOT_PARAMETER1 constant_parameter{};
        D3D12_ROOT_SIGNATURE_DESC1 constant_root{};
        if (root_contract.bind_constants) {
            if (root_contract.sgpr != 8)
                return remember("derived mesh constant is not at user SGPR s8");
            mesh_layout.root_inputs.push_back({root_contract.sgpr, 0u, root_views[0].constants});
            constant_parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            constant_parameter.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            constant_parameter.Constants.Num32BitValues = root_views[0].constants;
            constant_root.NumParameters = 1;
            constant_root.pParameters = &constant_parameter;
        }
        auto native = root_contract.bind_constants
            ? x2w::translate_mesh_program(ms, mesh_layout, constant_root)
            : x2w::translate_mesh_program(ms, mesh_layout);
        const bool constants_match = !root_contract.bind_constants ||
            (native.constants.size() == 1 && native.constants[0].root_parameter == 0 &&
             native.constants[0].first_sgpr == root_contract.sgpr &&
             native.constants[0].count == root_views[0].constants);
        if (root_contract.bind_constants && !constants_match)
            return remember("derived mesh constant is not at user SGPR s8");
        if ((root_contract.bind_constants ? false : !native.constants.empty()) ||
            !native.bindings.empty() || !native.samplers.empty() || native.sampler_heap ||
            !native.mesh_heap_reads.empty())
            return remember("derived mesh program needs root or heap bindings");
        const std::string ps(info->fixed_ps->begin(), info->fixed_ps->end());
        const std::string ps_ir = x2w::direct_gfx1013_constant_pixel(ps);
        auto compiler = x2w::ShaderDxilCompiler::runtime_worker(sdk);
        const auto cache_dir = std::filesystem::path(cache);
        const auto ms_output = compiler.compile(native.dxil_ir, L"ms_6_6", cache_dir, x2w::ShaderSourceFormat::dxil_ir);
        const auto ps_output = compiler.compile(ps_ir, L"ps_6_6", cache_dir, x2w::ShaderSourceFormat::dxil_ir);
        x2w::meshlet::MeshOnlyPipelineStream stream{};
        stream.root_signature.value = reinterpret_cast<ID3D12RootSignature*>(root);
        stream.ms.value.pShaderBytecode = ms_output.dxil.data();
        stream.ms.value.BytecodeLength = ms_output.dxil.size();
        stream.ps.value.pShaderBytecode = ps_output.dxil.data();
        stream.ps.value.BytecodeLength = ps_output.dxil.size();
        stream.blend.value = blend;
        stream.sample_mask.value = UINT_MAX;
        const D3D12_RASTERIZER_DESC bound_raster = x2w_startup::default_pso_rasterizer();
        // A captured stream rasterizer must be the state this path binds. Slot 57 does not
        // carry a reviewed PA_SU_SC_MODE_CNTL location, so an absent word is not read and is
        // not guessed. The sample records raster=0 in that case.
        if (shaders->has_stream_rasterizer &&
            !x2w_startup::same_pso_rasterizer(shaders->stream_rasterizer, bound_raster))
            return remember("derived mesh rasterizer does not match the bound state");
        stream.rasterizer.value = bound_raster;
        stream.depth_stencil.value = depth.desc;
        D3D12_RT_FORMAT_ARRAY targets{};
        targets.NumRenderTargets = 1;
        targets.RTFormats[0] = pass.target_formats[0];
        stream.rtv_formats.value = targets;
        stream.dsv_format.value = DXGI_FORMAT_UNKNOWN;
        DXGI_SAMPLE_DESC samples;
        samples.Count = 1;
        samples.Quality = 0;
        stream.sample_desc.value = samples;
        stream.topology.value = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        D3D12_PIPELINE_STATE_STREAM_DESC desc;
        desc.SizeInBytes = sizeof(stream);
        desc.pPipelineStateSubobjectStream = &stream;
        bool compute = false;
        char why[256]{};
        x2w_startup::ComPtr<ID3D12RootSignature> host;
        if (root_contract.bind_constants) {
            D3D12_ROOT_PARAMETER host_parameter{};
            host_parameter.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            host_parameter.Constants.Num32BitValues = (root_views[0].constants + 3u) & ~3u;
            D3D12_ROOT_SIGNATURE_DESC host_desc;
            host_desc.NumParameters = 1;
            host_desc.pParameters = &host_parameter;
            host_desc.NumStaticSamplers = 0;
            host_desc.pStaticSamplers = nullptr;
            host_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
            x2w_startup::ComPtr<ID3DBlob> host_blob;
            if (FAILED(D3D12SerializeRootSignature(&host_desc, D3D_ROOT_SIGNATURE_VERSION_1, &host_blob, nullptr)) ||
                FAILED(device_of(the_device)->CreateRootSignature(0, host_blob->GetBufferPointer(), host_blob->GetBufferSize(),
                                                                   IID_PPV_ARGS(&host))))
                return remember("derived mesh constant root was refused");
        }
        IndirectGraphicsPipeline graphics;
        ID3D12RootSignature* pipeline_root = nullptr;
        auto* created = build_stream_pipeline(&desc, why, sizeof(why), compute, graphics, pipeline_root,
                                              host ? host.Get() : desktop, true);
        if (!created) {
            log("x2w-render derived slot57 mesh desktop pipeline refused: %s", why);
            if (pipeline->own().real)
                return nullptr;
            return remember("derived mesh desktop pipeline was refused");
        }
        auto* pso = static_cast<ID3D12PipelineState*>(created);
        if (root_contract.bind_constants) {
            static constexpr GUID lifetime{0xf74c6928, 0xb063, 0x4a00, {0xa5, 0xf0, 0x79, 0xe3, 0x60, 0xa4, 0xf1, 0x09}};
            if (FAILED(pso->SetPrivateDataInterface(lifetime, host.Get()))) {
                pso->Release();
                return remember("derived mesh constant root was refused");
            }
            graphics.constant_guest = 0;
            graphics.plain_constants = root_heap_flags(root) == 0;
        }
        AcquireSRWLockExclusive(&note_lock);
        if (pipeline->own().real) {
            ReleaseSRWLockExclusive(&note_lock);
            pso->Release();
            return nullptr;
        }
        pipeline->own().indirect_graphics = graphics;
        if (pipeline_root)
            pipeline->own().pipeline_root = pipeline_root;
        pipeline->own().real = pso;
        ReleaseSRWLockExclusive(&note_lock);
        log("x2w-render derived slot57 mesh ready");
        return nullptr;
    } catch (const std::exception& e) {
        log("x2w-render derived slot57 mesh refused: %s", e.what());
        if (pipeline->own().real)
            return nullptr;
        const std::string text = e.what();
        if (root_contract.bind_constants && text.find("unproven mesh entry register") != std::string::npos)
            return remember("derived mesh constant is not at user SGPR s8");
        return remember("derived mesh translation was refused");
    }
}
#endif
