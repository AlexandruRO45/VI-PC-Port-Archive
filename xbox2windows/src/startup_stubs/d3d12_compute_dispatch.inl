// Translated compute programs at Dispatch (list slot 14). A device slot 67 pipeline is a placeholder that keeps
// the key of its published request; gfx2hlsl.py --pending answers the request with <key>.txt (`stage cs`) and
// <key>.cs.cso. Bound from compute tables (slot 35), root SRVs (slot 43) and root UAVs (slot 45): raw
// buffers (`srv <i> buf table <param> <byte>` and `srv <i> buf root <param>` inputs, `uav <i> table <param> <byte>`
// or `uav <i> root <param>` outputs, `uav <i> bufhalf table <param> <byte> bytes <stride>` for typed half stores, or
// `uav <i> packed_d16_x table <param> <byte>` for a one-component packed D16 store; `srv <i> typed table
// <param> <byte> bytes <n>` inputs and `uav <i> typed table <param> <byte> bytes <n>` outputs use a UINT view of
// 32-bit components)
// named by hardware buffer descriptors or 64-bit root SRV addresses, and textures
// (`srv <i> tex1d|tex2d|tex2da|tex3d|texcubearr table <param> <byte>` inputs, `uav <i> tex1d/tex2d/tex2da/tex3d float table <param> <byte> channels <n>` outputs) named
// by the token of a view the title created (device slots 18 and 19). An indexed buffer atomic
// (`uav <i> atomic table <param> <byte>`) is bound only from a slot-19 token view: the view's {stride, count}
// are bound as root constants at b(u + 1), matching the native compute pipeline. `smp`, `smpl` and `smpc` lines become static samplers. Entry
// values come from the compute root constants of slots 37 and 39, or from the descriptor a buffer input or output is
// bound from: its stride and word 3 (`stride`, `descword3`), and word 3, the upper half of word 1 and the record
// count of an output (`uav_descword3`, `uav_stride`, `uav_numrecords`). Any other manifest line makes the translation
// unavailable; a dispatch that cannot be bound completely is refused with one reason and records no Dispatch and
// binds nothing (the upload of an input texture the title filled in memory may already be recorded: it only
// syncs content).

const char* volume_uav_range_error(const D3D12_RESOURCE_DESC& resource, const D3D12_TEX3D_UAV& view)
{
    if (view.MipSlice >= resource.MipLevels) return "an output 3D texture mip is outside the resource";
    const UINT depth = (std::max)(1u, UINT{resource.DepthOrArraySize} >> (std::min)(view.MipSlice, 15u));
    if (view.FirstWSlice >= depth || !view.WSize || (view.WSize != ~0u && view.WSize > depth - view.FirstWSlice))
        return "an output 3D texture W range is outside the mip";
    return nullptr;
}

struct ComputeTranslation {
    // Root parameter and byte offset (views), or parameter and word (entry values). A heap view names the root
    // constant (parameter and word) that indexes its 32-byte record in the list's view heap, or, with word_param
    // set, the table buffer (word_param, word_byte) whose word at byte at + root constant (a, b) * times (a < 0:
    // at alone) is the index. An entry value that is not a root constant names input or output a by its source.
    // input_image_width is width - 1 and input_image_base the most detailed mip of the input texture's view.
    enum Source { root_constant, input_stride, input_word3, input_image_width, input_image_base, output_word3, output_stride,
                  output_records };
    struct Slot {
        int a, b;
        bool texture, heap;
        int word_param = -1, word_byte = 0;
        std::uint32_t at = 0, times = 0;
        Source source = root_constant;
        D3D12_UAV_DIMENSION uav_dimension = D3D12_UAV_DIMENSION_UNKNOWN;
        bool requires_identity_dst_sel = false;
        bool root = false;
        bool array = false;
        unsigned half_typed_bytes = 0;
        bool packed_d16_x = false;
        unsigned scalar_window = 0;
        bool atomic_uint_texture = false;
        bool atomic = false;  // an indexed atomic UAV: {stride, count} root constants at b(u + 1)
        unsigned channels = 4;
        D3D12_SRV_DIMENSION srv_dimension = D3D12_SRV_DIMENSION_UNKNOWN;
        unsigned half_buffer_bytes = 0;
        unsigned typed_bytes = 0;  // `srv <i> typed`: the widest formatted load, 4 bytes per component
    };
    u64 key = 0;
    int state = 0;                    // 0 not loaded, 1 ready, 2 unavailable
    bool native_attempted = false, native_in_progress = false;
    bool published_in_progress = false;
    x2w_startup::ManifestRetry manifest_retry;  // absent and stale manifests can become ready later
    u64 manifest_mark = 0;                // the cache change mark taken before the last miss's look (cache_change_mark)
    const char* manifest_miss = nullptr;  // what that miss returned
    std::vector<Slot> uds, srvs, uavs;
    UINT heap_srvs = 0;
    UINT sampler_heap_bytes = 0;  // `smpidx`: the program reads the title's sampler heap (directly indexed) up to this byte
    x2w_startup::TranslatedSamplers samplers;  // static ones only
    x2w_startup::ComPtr<ID3D12RootSignature> root;
    x2w_startup::ComPtr<ID3D12PipelineState> pipeline;
    // A recording can still refer to the published PSO and root after the cache switches to native.
    x2w_startup::ComPtr<ID3D12RootSignature> superseded_root;
    x2w_startup::ComPtr<ID3D12PipelineState> superseded_pipeline;
    const char* unmodelled = nullptr;      // why a manifest that exists cannot be used
    bool logged_token_output = false, logged_bound_token_output = false;
    u64 dispatches = 0, translated = 0;    // census: Dispatch calls with this key bound, and those recorded
    const char* first_refusal = nullptr;   // reason of the first refused call
    bool input_path_logged = false;        // the first time a placed input came from a GPU copy or a title snapshot
    std::uint32_t refusal_words[4] = {};   // the table descriptor that reason was about, if any; a view token's
                                           // last word is replaced by its view format | dimension << 16
    ~ComputeTranslation()
    {
        // The per-process cache is destroyed during DLL detach. A driver may already have shut
        // down when the process is terminating. Explicit unload still releases both references.
        if (x2w_startup::d3d12_process_terminating) {
            pipeline.Detach();
            root.Detach();
            superseded_pipeline.Detach();
            superseded_root.Detach();
        }
    }
};

// Component counts of the float and normalized formats accepted for typed outputs.
unsigned float_output_channels(DXGI_FORMAT format)
{
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_SNORM: case DXGI_FORMAT_R10G10B10A2_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_B8G8R8A8_UNORM:
        return 4;
    case DXGI_FORMAT_R11G11B10_FLOAT:
        return 3;
    case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_SNORM: case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_SNORM:
        return 2;
    case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16_SNORM: case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8_SNORM:
        return 1;
    default:
        return 0;
    }
}

// Published `packed_d16_x` stores one low halfword. native_buffer_store_view accepts R16_FLOAT and
// R16_UINT (both rewritten to R16_UINT) and R32_UINT (stride widened to 4). A descriptor that is
// none of those keeps the half-buffer refusal the one-channel fixture already checks.
const char* packed_d16_x_view_refusal(const std::uint32_t* words, UINT64 offset, UINT64 resource_bytes,
                                      D3D12_UNORDERED_ACCESS_VIEW_DESC& out)
{
    D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
    view.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    const unsigned stride_field = words[1] >> 16;
    const unsigned stride = stride_field & 0x3fffu;
    const unsigned word3 = words[3];
    const unsigned format = (word3 >> 12) & 127u;
    const bool unified = (word3 & 0x01000000u) != 0;
    unsigned element = 0;
    if (unified && format == 13) {
        view.Format = DXGI_FORMAT_R16_FLOAT;
        element = 2;
    } else if (unified && format == 11) {
        view.Format = DXGI_FORMAT_R16_UINT;
        element = 2;
    } else if (unified && format == 20) {
        view.Format = DXGI_FORMAT_R32_UINT;
        element = 4;
    }
    // TYPE, reserved, ADD_TID_ENABLE and INDEX_STRIDE, plus SWIZZLE_ENABLE / CACHE_SWIZZLE and OOB_SELECT.
    constexpr unsigned word3_flags = 0xcef80000u;
    const bool flags = (stride_field & 0xc000u) != 0 || (word3 & word3_flags) != 0 || ((word3 >> 28) & 3u) != 0;
    if (flags)
        view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    if (!element || (word3 & 7u) != 4u || stride != element)
        view.Format = DXGI_FORMAT_UNKNOWN;
    const unsigned step = element ? element : 1u;
    if (offset % step)
        return "an output packed D16 buffer is not element-aligned in its resource";
    view.Buffer.FirstElement = static_cast<UINT>(offset / step);
    view.Buffer.NumElements = words[2] ? words[2] : 1u;
    const x2w::ComputeViewBinding binding{x2w::ComputeViewKind::packed_d16_x_uav, 0, 0, 0, 2};
    if (!x2w::native_buffer_store_view(binding, view, resource_bytes))
        return "a half buffer store requires matching format, stride and structured bounds";
    out = view;
    return nullptr;
}

bool half_buffer_descriptor_matches(const std::uint32_t* words, unsigned bytes)
{
    // gfx10 V# with identity selectors for each stored component and structured
    // bounds (OOB_SELECT=0). Swizzled or padded records need a different view.
    const unsigned format = bytes == 2 ? 13 : bytes == 4 ? 29 : 71;
    const unsigned selectors = (1u << (3 * (bytes / 2))) - 1;
    return (words[1] >> 16) == bytes && (words[3] & (0xfffff000u | selectors)) ==
        (0x01000000u | (format << 12) | (0xfacu & selectors));
}
// Channels of a gfx10 unified buffer FORMAT with 32-bit components (UINT, SINT or FLOAT; tools/startup/gfx2hlsl.py
// names the codes): a UINT view of that width reads the bits buffer_load_format returns. 0 for any other FORMAT.
unsigned typed_dword_format_channels(std::uint32_t code)
{
    switch (code) {
    case 20: case 21: case 22: return 1;
    case 62: case 63: case 64: return 2;
    case 72: case 73: case 74: return 3;
    case 75: case 76: case 77: return 4;
    default: return 0;
    }
}

// A hardware descriptor read (`srv <i> typed`) or written (`uav <i> typed`) through a UINT view of 32-bit
// components: FORMAT, stride, the selects of the components used and the bounds mode. Sets channels; returns the
// refusal or null.
const char* typed_dword_descriptor(const std::uint32_t* words, unsigned components, bool output, UINT& channels)
{
    static const char* const reasons[2][4] = {
        {"a typed input FORMAT is not 32 bits per channel", "a typed input stride is not its element size",
         "a typed input DST_SEL is not the identity", "a typed input descriptor is swizzled or not bounds-checked by record"},
        {"a typed output FORMAT is not 32 bits per channel", "a typed output stride is not its element size",
         "a typed output DST_SEL is not the identity", "a typed output descriptor is swizzled or not bounds-checked by record"}};
    const auto& reason = reasons[output];
    channels = typed_dword_format_channels(x2w_startup::formatted_buffer_code(words[3]));
    if (!channels) return reason[0];
    if (((words[1] >> 16) & 0x3fff) != channels * 4) return reason[1];
    for (unsigned c = 0; c < components; ++c)
        if (((words[3] >> (3 * c)) & 7) != 4 + c) return reason[2];
    // Unified FORMAT (RESOURCE_LEVEL 1), structured bounds (OOB_SELECT 0), no swizzle, index stride or ADD_TID.
    if ((words[1] >> 30) || (words[3] & 0xfff80000u) != 0x01000000u) return reason[3];
    return nullptr;
}

// Whether the device stores through a typed buffer UAV of this format (R32G32B32 has no typed UAV, for one).
bool typed_buffer_store_supported(DXGI_FORMAT format)
{
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
    constexpr UINT required = D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
    return SUCCEEDED(device_of(the_device)->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) &&
           (support.Support1 & required) == required && (support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE);
}

// The view a translated buffer_load_format_* reads (`srv <i> typed`, a Buffer<uint4>): the title's descriptor
// resolved as a buffer range, retyped to the UINT format of its 32-bit components. Returns the refusal or null.
const char* typed_dword_input_view(Wrapper* self, const std::uint32_t* words, unsigned typed_bytes,
                                   IndirectBufferView& range, D3D12_SHADER_RESOURCE_VIEW_DESC& view)
{
    UINT channels = 0;
    if (words[0] == view_token_magic) {
        ViewRecord record{};
        const bool known = token_view(words, record);
        D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
        if (known && record.slot == 18 && record.desc_bytes >= ViewRecord::srv_desc_bytes)
            std::memcpy(&desc, record.desc, ViewRecord::srv_desc_bytes);
        if (desc.Format) desc.Format = desktop_format(desc.Format);
        channels = x2w_startup::typed_dword_channels(desc);
        if (!channels) return "a typed input token is not a typed buffer view with 32-bit channels";
    } else if (words[0] || words[1] || words[2] || words[3]) {
        // An all-zero descriptor is a null buffer: indirect_table_buffer gives it zeros, read as the program's width.
        if (const char* reason = typed_dword_descriptor(words, typed_bytes / 4, false, channels)) return reason;
    } else {
        channels = 4;  // the 16 zero bytes indirect_table_buffer gives a null buffer, one element
    }
    if (channels * 4 < typed_bytes) return "a typed input has fewer channels than the program reads";
    const char* reason = nullptr;
    range = indirect_table_buffer(self, words, false, &reason, 16u << 20, 4, true);
    if (reason) return reason;
    const UINT element = channels * 4;
    // A pending snapshot has offset zero. Its final offset is checked when it is copied.
    if (range.offset % element || range.bytes < element) return "a typed input range does not start at a whole element";
    view = {};
    view.Format = x2w_startup::typed_dword_uint_format(channels);
    view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    view.Buffer.FirstElement = range.offset / element;
    view.Buffer.NumElements = static_cast<UINT>(range.bytes / element);
    return nullptr;
}

std::unordered_map<u64, ComputeTranslation>& compute_translations() { static std::unordered_map<u64, ComputeTranslation> m; return m; }
CONDITION_VARIABLE compute_publication_changed = CONDITION_VARIABLE_INIT;
LONG compute_dispatches_translated, compute_dispatches_refused, compute_dispatches_untranslated, compute_dispatches_unmodelled;
LONG compute_inputs_gpu_copied, compute_inputs_snapshot, compute_inputs_snapshot_kib;  // inputs by path: this list's GPU copy, a title snapshot

// Whether the adapter runs 32-lane waves: 1 yes, 0 no, -1 the capability query failed.
int adapter_32_lane_waves(ID3D12Device* device)
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves))))
        return -1;
    return waves.WaveOps && waves.WaveLaneCountMin <= 32 && waves.WaveLaneCountMax >= 32;
}

bool adapter_reports_shader_model_below_6_6(ID3D12Device* device)
{
    D3D12_FEATURE_DATA_SHADER_MODEL model{D3D_SHADER_MODEL_6_6};
    return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &model, sizeof(model))) &&
           model.HighestShaderModel < D3D_SHADER_MODEL_6_6;
}

// The directly indexed sampler heap needs shader model 6.6 and resource binding tier 3 (tests/native_sampler_heap.cpp).
// A query that fails does not count as lacking: the capability text is only given on a reported shortfall.
bool adapter_lacks_directly_indexed_sampler_heap(ID3D12Device* device)
{
    D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
    return adapter_reports_shader_model_below_6_6(device) ||
           (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options))) &&
            options.ResourceBindingTier < D3D12_RESOURCE_BINDING_TIER_3);
}

// The root signature and pipeline of a translation whose entry values and views are filled in. Returns why it is
// unavailable, or null when it is ready.
const char* create_compute_pipeline(ComputeTranslation& tr, ID3D12Device* device, const void* code, std::size_t bytes)
{
    // Parameter 0 keeps one constant for a program without entry values: a constants parameter cannot be empty.
    // One 32-bit-constants parameter per indexed atomic UAV follows the view table, in UAV order.
    std::vector<UINT> atomic_registers;
    for (UINT i = 0; i < tr.uavs.size(); ++i)
        if (tr.uavs[i].atomic) atomic_registers.push_back(i);
    bool serialized = false;
    if (FAILED(x2w_startup::create_translated_root(device, static_cast<UINT>(tr.uds.empty() ? 1 : tr.uds.size()),
            static_cast<UINT>(tr.srvs.size()), tr.samplers, &tr.root, static_cast<UINT>(tr.uavs.size()), false, tr.heap_srvs,
            static_cast<UINT>(atomic_registers.size()), atomic_registers.data(),
            tr.sampler_heap_bytes ? D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED : D3D12_ROOT_SIGNATURE_FLAG_NONE,
            &serialized)))
        return x2w_startup::compute_root_refusal(tr.sampler_heap_bytes != 0, serialized,
                                                 tr.sampler_heap_bytes != 0 && serialized &&
                                                     adapter_lacks_directly_indexed_sampler_heap(device));
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = tr.root.Get();
    desc.CS = {code, bytes};
    if (FAILED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&tr.pipeline))))
        return "pipeline creation failed";  // exact text: the caller adds the adapter capability to it
    tr.state = 1;
    return nullptr;
}

// Startup stream fixtures control the loader and worker with process-local test events.
HANDLE open_compute_test_event(const wchar_t* variable, DWORD access)
{
    wchar_t name[MAX_PATH];
    const DWORD length = GetEnvironmentVariableW(variable, name, MAX_PATH);
    return length && length < MAX_PATH ? OpenEventW(access, FALSE, name) : nullptr;
}

void signal_compute_test_event(const wchar_t* variable)
{
    if (HANDLE event = open_compute_test_event(variable, EVENT_MODIFY_STATE)) {
        SetEvent(event);
        CloseHandle(event);
    }
}

// The candidate and device are private to the caller. Returns the reason the translation is unavailable, or null
// when it is ready or still absent.
const char* load_compute_translation(ComputeTranslation& tr, ID3D12Device* device)
{
    tr.state = 2;
    if (HANDLE gate = open_compute_test_event(L"X2W_TEST_PUBLISHED_COMPUTE_GATE", SYNCHRONIZE)) {
        signal_compute_test_event(L"X2W_TEST_PUBLISHED_COMPUTE_ENTERED");
        const DWORD status = WaitForSingleObject(gate, 30000);
        CloseHandle(gate);
        if (status != WAIT_OBJECT_0) return "published compute fixture gate timed out";
    }
    // A retry while no <key>.* name has a change record since the last miss's mark repeats that miss without I/O.
    if (tr.manifest_mark && !cache_key_changed(tr.key, tr.manifest_mark)) {
        tr.manifest_retry.missed(GetTickCount64());
        return tr.manifest_miss;
    }
    // Marked before the first look on disk, so a change that races the looks below sends the next retry to disk.
    const u64 mark = cache_change_mark(tr.manifest_mark != 0);
    const auto miss = [&](const char* reason) {
        tr.manifest_retry.missed(GetTickCount64());
        tr.manifest_mark = mark;
        tr.manifest_miss = reason;
        return reason;
    };
    wchar_t path[MAX_PATH];
    std::string manifest;
    if (!cache_path(path, L"", tr.key, L".txt") || cache_absent(probe_compute_manifest, L"", tr.key, L".txt", true) ||
        !read_text(path, manifest))
        return miss(nullptr);
    // A native manifest from another compiler revision, or an unmarked one without the Python translator's
    // <key>.cs.hlsl, is stale: it is looked for again on the same schedule as an absent one.
    const auto output = x2w::native_compute_output(manifest);
    if (output == x2w::NativeComputeOutput::incompatible)
        return miss("native translation from another compiler revision; rebuild it");
    if (output == x2w::NativeComputeOutput::unmarked) {
        const DWORD attributes = cache_path(path, L"", tr.key, L".cs.hlsl") &&
            !cache_absent(probe_compute_hlsl, L"", tr.key, L".cs.hlsl", true)
            ? GetFileAttributesW(path) : INVALID_FILE_ATTRIBUTES;
        if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY))
            return miss("native translation without a revision; rebuild it");
    }
    tr.manifest_retry.found();
    tr.manifest_mark = 0;
    unsigned declared_uds = 0, line_number = 0;
    for (std::size_t at = 0; at < manifest.size(); ++line_number) {
        std::size_t end = manifest.find('\n', at);
        if (end == std::string::npos) end = manifest.size();
        std::string line = manifest.substr(at, end - at);
        at = end + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line_number == 0) {
            if (line != "x2w-manifest 2") return "manifest version";
            continue;
        }
        if (line_number == 1) {
            if (line != "stage cs") return "not a compute manifest";
            continue;
        }
        if (line.compare(0, 7, "native ") == 0) continue;
        unsigned i = 0, x = 0, y = 0, z = 0, w = 0;
        int a = 0, b = 0, c = 0, d = 0, used = 0;
        char name[16] = "";
        const auto whole = [&] { return used == static_cast<int>(line.size()); };
        // The manifest names of the Source values after root_constant, in their order.
        const auto source = [&] {
            static const char* const names[] = {"stride", "descword3", "imgwidth", "imgbase", "uav_descword3", "uav_stride",
                                                "uav_numrecords"};
            for (int s = 0; s < 7; ++s)
                if (!std::strcmp(name, names[s])) return static_cast<ComputeTranslation::Source>(s + 1);
            return ComputeTranslation::root_constant;
        };
        const auto uav_dimension = [&] {
            if (!std::strcmp(name, "tex1d")) return D3D12_UAV_DIMENSION_TEXTURE1D;
            if (!std::strcmp(name, "tex2d")) return D3D12_UAV_DIMENSION_TEXTURE2D;
            if (!std::strcmp(name, "tex2da")) return D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            if (!std::strcmp(name, "tex3d")) return D3D12_UAV_DIMENSION_TEXTURE3D;
            return D3D12_UAV_DIMENSION_UNKNOWN;
        };
        const auto srv_dimension = [&] {
            if (!std::strcmp(name, "tex1d")) return D3D12_SRV_DIMENSION_TEXTURE1D;
            if (!std::strcmp(name, "tex2d")) return D3D12_SRV_DIMENSION_TEXTURE2D;
            if (!std::strcmp(name, "tex2da")) return D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            if (!std::strcmp(name, "tex3d")) return D3D12_SRV_DIMENSION_TEXTURE3D;
            // The program declares a TextureCubeArray; the title's TEXTURECUBE view is bound as a one-cube array.
            if (!std::strcmp(name, "texcubearr")) return D3D12_SRV_DIMENSION_TEXTURECUBE;
            return D3D12_SRV_DIMENSION_UNKNOWN;
        };
        if (line.empty() || (std::sscanf(line.c_str(), "group %u %u %u%n", &x, &y, &z, &used) == 3 && whole())) continue;
        if (std::sscanf(line.c_str(), "ud %u%n", &declared_uds, &used) == 1 && whole()) continue;
        // GPU-selected heap textures and raw buffers (view tokens): published by the translator, not bound by this
        // runtime
        // yet. The reader knows the seven word names (baseraw and nullraw belong to raw buffers); every such line is
        // refused here until a runtime fills the views and words.
        const auto token_word = [&] {
            for (const char *known : {"base1d", "base2d", "base2da", "count", "null", "baseraw", "nullraw"})
                if (!std::strcmp(name, known)) return true;
            return false;
        };
        if ((std::sscanf(line.c_str(), "srv %u heaptok%n", &i, &used) == 1 && whole()) ||
            (std::sscanf(line.c_str(), "srv %u heaptokdims%n", &i, &used) == 1 && whole()) ||
            (std::sscanf(line.c_str(), "uav %u heaptokmiss%n", &i, &used) == 1 && whole()) ||
            (std::sscanf(line.c_str(), "udsrc %u heaptok %15s%n", &i, name, &used) == 2 && whole() && token_word()))
            return "heap token textures are not bound yet";
        if (std::sscanf(line.c_str(), "udsrc %u rootconst %d %d%n", &i, &a, &b, &used) == 3 && whole() && i == tr.uds.size())
            tr.uds.push_back({a, b});
        else if (std::sscanf(line.c_str(), "udsrc %u %15s %d%n", &i, name, &a, &used) == 3 && whole() && i == tr.uds.size() &&
                 source() != ComputeTranslation::root_constant)
            tr.uds.push_back({a, 0, false, false, -1, 0, 0, 0, source()});
        else if (std::sscanf(line.c_str(), "srv %u buf table %d %d%n", &i, &a, &b, &used) == 3 && whole() && i == tr.srvs.size())
            tr.srvs.push_back({a, b});
        else if (std::sscanf(line.c_str(), "srv %u buf table %d %d identity_dst_sel%n", &i, &a, &b, &used) == 3 && whole() &&
                 i == tr.srvs.size()) {
            tr.srvs.push_back({a, b});
            tr.srvs.back().requires_identity_dst_sel = true;
        }
        else if (std::sscanf(line.c_str(), "srv %u typed table %d %d bytes %u%n", &i, &a, &b, &x, &used) == 4 && whole() &&
                 i == tr.srvs.size() && x2w::typed_dword_view_bytes(x)) {
            tr.srvs.push_back({a, b});
            tr.srvs.back().typed_bytes = x;
        }
        else if (std::sscanf(line.c_str(), "srv %u buf root %d%n", &i, &a, &used) == 2 && whole() && a >= 0 &&
                 i == tr.srvs.size()) {
            tr.srvs.push_back({a, 0});
            tr.srvs.back().root = true;
        }
        else if (std::sscanf(line.c_str(), "srv %u buf heap rootconst %d %d%n", &i, &a, &b, &used) == 3 && whole() &&
                 i == tr.srvs.size())
            tr.srvs.push_back({a, b, false, true});
        else if (std::sscanf(line.c_str(), "srv %u buf heap word table %d %d at %u%n", &i, &a, &b, &x, &used) == 4 && whole() &&
                 i == tr.srvs.size())
            tr.srvs.push_back({-1, 0, false, true, a, b, x});
        else if (std::sscanf(line.c_str(), "srv %u buf heap word table %d %d at %u rootconst %d %d times %u%n", &i, &a, &b, &x,
                     &c, &d, &y, &used) == 7 && whole() && i == tr.srvs.size())
            tr.srvs.push_back({c, d, false, true, a, b, x, y});
        else if (std::sscanf(line.c_str(), "uav %u table %d %d%n", &i, &a, &b, &used) == 3 && whole() && i == tr.uavs.size())
            tr.uavs.push_back({a, b});
        else if (std::sscanf(line.c_str(), "uav %2u root %2d%n", &i, &a, &used) == 2 && whole() &&
                 i == tr.uavs.size() && a >= 0 && a < 16) {
            tr.uavs.push_back({a, 0});
            tr.uavs.back().root = true;
        }
        else if (std::sscanf(line.c_str(), "uav %u atomic table %d %d%n", &i, &a, &b, &used) == 3 && whole() &&
                 i == tr.uavs.size()) {
            tr.uavs.push_back({a, b});
            tr.uavs.back().atomic = true;
        }
        else if (std::sscanf(line.c_str(), "uav %u typed table %d %d bytes %u%n", &i, &a, &b, &x, &used) == 4 && whole() &&
                 i == tr.uavs.size() && x2w::typed_dword_view_bytes(x)) {
            tr.uavs.push_back({a, b});
            tr.uavs.back().typed_bytes = x;
        }
        else if (std::sscanf(line.c_str(), "uav %u bufhalf table %d %d bytes %u%n", &i, &a, &b, &x, &used) == 4 &&
                 whole() && i == tr.uavs.size() && x2w::native_half_buffer_format(x) != DXGI_FORMAT_UNKNOWN) {
            tr.uavs.push_back({a, b});
            tr.uavs.back().half_buffer_bytes = x;
        }
        else if (std::sscanf(line.c_str(), "uav %u packed_d16_x table %d %d%n", &i, &a, &b, &used) == 3 &&
                 whole() && i == tr.uavs.size()) {
            tr.uavs.push_back({a, b});
            tr.uavs.back().packed_d16_x = true;
        }
        else if (std::sscanf(line.c_str(), "uav %u %15s uint table %d %d channels 1%n", &i, name, &a, &b, &used) == 4 &&
                 whole() && i == tr.uavs.size() && (uav_dimension() == D3D12_UAV_DIMENSION_TEXTURE2D ||
                                                   uav_dimension() == D3D12_UAV_DIMENSION_TEXTURE3D)) {
            tr.uavs.push_back({a, b, true});
            tr.uavs.back().uav_dimension = uav_dimension();
            tr.uavs.back().atomic_uint_texture = true;
        }
        else if (std::sscanf(line.c_str(), "uav %u %15s float table %d %d channels %u%n", &i, name, &a, &b, &x, &used) == 5 &&
                 whole() && i == tr.uavs.size() && x >= 1 && x <= 4 && uav_dimension() != D3D12_UAV_DIMENSION_UNKNOWN &&
                 (x == 4 || uav_dimension() != D3D12_UAV_DIMENSION_TEXTURE1D)) {
            tr.uavs.push_back({a, b, true});
            tr.uavs.back().uav_dimension = uav_dimension();
            tr.uavs.back().channels = x;
        }
        else if (std::sscanf(line.c_str(), "srv %u %15s table %d %d%n", &i, name, &a, &b, &used) == 4 && whole() &&
                 i == tr.srvs.size() && srv_dimension() != D3D12_SRV_DIMENSION_UNKNOWN) {
            tr.srvs.push_back({a, b, true});
            tr.srvs.back().srv_dimension = srv_dimension();
        }
        else if (std::sscanf(line.c_str(), "resheap %u %u%n", &x, &y, &used) == 2 && whole()) {
            if (tr.heap_srvs || !x || x > x2w_startup::max_translated_resheap || y != x2w_startup::translated_resheap_space)
                return "a resource heap range outside the supported layout";
            tr.heap_srvs = x;
        }
        // The directly indexed sampler heap (#3076): the span in bytes the program reads, whole 16-byte title entries
        // below the fallback entry (2047) that the translator never reads. Accepted once.
        else if (std::sscanf(line.c_str(), "smpidx %u%n", &x, &used) == 1 && whole()) {
            if (tr.sampler_heap_bytes || !x || x % x2w_startup::title_sampler_stride ||
                x > x2w_startup::title_sampler_stride * x2w_startup::translated_sampler_fallback)
                return "a sampler heap span that is not 16-byte entries below the fallback";
            tr.sampler_heap_bytes = x;
        }
        // A static sampler, decoded as the draw path does: plain (smp), with the descriptor's LOD clamp (smpl) or a
        // comparison one (smpc). Not modelled here: the run-time sampler heap table (smpheap).
        else if (line.rfind("smpheap", 0) == 0) return "a sampler from the sampler heap";
        else if ((std::sscanf(line.c_str(), "smp %u %x %x %x %x%n", &i, &x, &y, &z, &w, &used) == 5 ||
                  std::sscanf(line.c_str(), "smpl %u %x %x %x %x%n", &i, &x, &y, &z, &w, &used) == 5 ||
                  std::sscanf(line.c_str(), "smpc %u %x %x %x %x%n", &i, &x, &y, &z, &w, &used) == 5) && whole() &&
                 i == tr.samplers.statics.size())
            tr.samplers.read_manifest_line(line.c_str());
        else return line.rfind("srv", 0) == 0 ? "a resource that is not a raw table buffer or a 1D/2D/2D-array/3D/cube texture"
                  : line.rfind("uav", 0) == 0 ? "an unsupported compute output view"
                  : line.rfind("udsrc", 0) == 0 ? "an entry value that is not a root constant or a buffer descriptor word"
                  : line.rfind("smp", 0) == 0 ? "a sampler that is not a plain static one" : "an unknown manifest line";
    }
    if (tr.uds.size() != declared_uds || tr.uds.size() > 32 || tr.srvs.size() > 32 || tr.uavs.size() > 16)
        return "entry value, input or output count";
    UINT atomic_uavs = 0;
    for (const auto& u : tr.uavs) atomic_uavs += u.atomic ? 1u : 0u;
    if (x2w_startup::compute_root_dwords(static_cast<UINT>(tr.uds.size()),
            static_cast<UINT>(tr.srvs.size() + tr.uavs.size() + tr.heap_srvs),
            atomic_uavs, tr.samplers.heap) > x2w_startup::max_translated_root_dwords)
        return "root signature exceeds 64 DWORDs";
    for (const ComputeTranslation::Slot& ud : tr.uds) {
        const auto& slots = ud.source >= ComputeTranslation::output_word3 ? tr.uavs : tr.srvs;
        const bool image_field = ud.source == ComputeTranslation::input_image_width ||
                                 ud.source == ComputeTranslation::input_image_base;
        if (ud.source != ComputeTranslation::root_constant &&
            (ud.a < 0 || static_cast<std::size_t>(ud.a) >= slots.size() || slots[ud.a].root ||
             (image_field ? !slots[ud.a].texture : slots[ud.a].texture)))
            return image_field ? "an image field entry value names a view that is not a texture input"
                               : "an entry value names a descriptor that is not a buffer input or output";
    }
    x2w_startup::ComPtr<ID3DBlob> code;
    if (!cache_path(path, L"", tr.key, L".cs.cso") || FAILED(D3DReadFileToBlob(path, &code))) return "no compiled program";
    if (const char* failure = create_compute_pipeline(tr, device, code->GetBufferPointer(), code->GetBufferSize())) {
        // The manifest does not declare a wave size. Report the adapter capability alongside the PSO failure.
        if (!std::strcmp(failure, "pipeline creation failed")) {
            const int waves = adapter_32_lane_waves(device);
            if (waves < 0) return "pipeline creation failed (adapter wave capability query failed)";
            if (!waves) return "pipeline creation failed (adapter has no 32-lane waves)";
            if (adapter_reports_shader_model_below_6_6(device))
                return "pipeline creation failed (adapter shader model below 6.6)";
        }
        return failure;
    }
    return nullptr;
}

// draw_lock held. The dispatch census belongs to the entry and survives either publication.
void install_compute_translation(ComputeTranslation& tr, ComputeTranslation& candidate)
{
    tr.uds = std::move(candidate.uds);
    tr.srvs = std::move(candidate.srvs);
    tr.uavs = std::move(candidate.uavs);
    tr.heap_srvs = candidate.heap_srvs;
    tr.sampler_heap_bytes = candidate.sampler_heap_bytes;
    tr.samplers = std::move(candidate.samplers);
    tr.root = std::move(candidate.root);
    tr.pipeline = std::move(candidate.pipeline);
    tr.state = candidate.state;
}

// X2W_NATIVE_SHADERS=<directory of dxcompiler.dll and dxil.dll>: the first Dispatch of a slot 67 request translates
// it in this process with the C++ compiler (src/gfx1013_compute_native.cpp), without an offline translator running.
// The dispatch path below binds root constants and supported table views.
// The constant sampler words the compiler resolved become static samplers.
// A refusal is logged and leaves the key to the published translations. Runs on the worker below, without draw_lock:
// it reads only tr, the frozen requests and the pack (both locked or read-only) and the device, and DXC has its own
// lock. Returns whether tr is ready.
bool translate_compute_natively(ComputeTranslation& tr, ID3D12Device* device)
{
#ifdef X2W_NATIVE_SHADERS
    wchar_t sdk[MAX_PATH], path[MAX_PATH];
    const DWORD length = GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", sdk, MAX_PATH);
    if (!length || length >= MAX_PATH) return false;
    NativeShaderTimer native_work(native_compute_totals);
    if (!cache_path(path, L"req_", tr.key, L".c67")) return false;
    auto refuse_native = [&](const char* reason) {
        tr.uds.clear();
        tr.srvs.clear();
        tr.uavs.clear();
        tr.samplers = {};  // a published manifest read next numbers its sampler lines from 0
        tr.sampler_heap_bytes = 0;
        tr.root.Reset();
        tr.pipeline.Reset();
        count_native_compute_refusal(reason);
        static LONG logged;
        if (first_calls(logged, 16))
            log("x2w-draw compute pipeline %016llx not translated natively: %s", tr.key, reason);
        return false;
    };
    try {
        // The request as this runtime published it. The reader checks the six parts against the key in the name.
        // Entry 0: a source-built program starts there, and the frontend reads a capture's v_nop prefix as code.
        auto frozen = frozen_compute_requests().take(tr.key);
        if (frozen) x2w::validate_compute_request_shape(*frozen);
        else frozen.emplace(x2w::read_compute_request(path));
        x2w::NativeComputeShader program;
        auto result = x2w::ComputePackResult::miss;
        if (const auto* pack = runtime_compute_pack()) {
            std::string diagnostic;
            result = pack->lookup(*frozen, 0, program, diagnostic);
            if (result == x2w::ComputePackResult::unsupported) {
                InterlockedIncrement(&compute_pack_refused);
                return refuse_native(diagnostic.c_str());
            }
            InterlockedIncrement(result == x2w::ComputePackResult::prepared ? &compute_pack_prepared : &compute_pack_misses);
        }
        if (result == x2w::ComputePackResult::miss)
            program = x2w::translate_compute(*frozen, 0, true);
        // The same refusal text as the manifest reader gives for the token lines, so triage reads one reason on both routes.
        if (program.heap_token_word_count != 0)
            throw std::runtime_error("heap token textures are not bound yet");
        for (const auto& block : program.constants)
            for (unsigned word = 0; word < block.count; ++word)
                tr.uds.push_back({static_cast<int>(block.root_parameter), static_cast<int>(word)});
        for (const auto& source : program.stride_sources) {
            const auto kind = source.writable ? x2w::ComputeViewKind::raw_buffer_uav : x2w::ComputeViewKind::raw_vector_srv;
            const bool present = std::any_of(program.bindings.begin(), program.bindings.end(), [&](const auto& view) {
                return view.kind == kind && view.shader_register == source.shader_register && view.array_count == 1;
            });
            if (!present) throw std::runtime_error("descriptor stride source has no matching fixed raw buffer view");
            ComputeTranslation::Slot slot{};
            slot.a = static_cast<int>(source.shader_register);
            slot.source = source.writable ? ComputeTranslation::output_stride : ComputeTranslation::input_stride;
            tr.uds.push_back(slot);
        }
        for (const auto& [srv, field] : program.image_fields) {
            const bool present = std::any_of(program.bindings.begin(), program.bindings.end(), [srv = srv](const auto& view) {
                return view.kind == x2w::ComputeViewKind::texture_srv && view.shader_register == srv &&
                       view.image_dimension == 1 && view.array_count == 1;
            });
            if (!present) throw std::runtime_error("image field source is not a bound texture SRV");
            ComputeTranslation::Slot slot{};
            slot.a = static_cast<int>(srv);
            slot.source = field ? ComputeTranslation::input_image_base : ComputeTranslation::input_image_width;
            tr.uds.push_back(slot);
        }
        if (tr.uds.size() > 32) throw std::runtime_error("more than 32 entry values");
        // Directly indexed sampler heap (#3076): one heap_sampler binding records the span in bytes
        // the program reads (whole 16-byte title entries below the fallback entry 2047) and is not a
        // view register. Extract it before sorting and checking SRV/UAV registers.
        for (auto at = program.bindings.begin(); at != program.bindings.end();) {
            if (at->kind != x2w::ComputeViewKind::heap_sampler) {
                ++at;
                continue;
            }
            if (tr.sampler_heap_bytes || at->root_parameter != x2w::compute_sampler_heap ||
                at->shader_register != 0 || at->array_count != 1 || !at->required_bytes ||
                at->required_bytes % x2w_startup::title_sampler_stride ||
                at->required_bytes > x2w_startup::title_sampler_stride * x2w_startup::translated_sampler_fallback)
                throw std::runtime_error("a sampler heap span that is not 16-byte entries below the fallback");
            tr.sampler_heap_bytes = at->required_bytes;
            at = program.bindings.erase(at);
        }
        std::sort(program.bindings.begin(), program.bindings.end(),
                  [](const auto& a, const auto& b) { return a.shader_register < b.shader_register; });
        for (const auto& view : program.bindings) {
            if (view.kind == x2w::ComputeViewKind::root_buffer_uav) {
                if (!x2w::runtime_root_buffer_uav(view) || view.root_parameter >= 16 || view.shader_register != tr.uavs.size())
                    throw std::runtime_error("root buffer UAV shape is not bound for a natively translated program");
                tr.uavs.push_back({static_cast<int>(view.root_parameter), 0});
                tr.uavs.back().root = true;
                continue;
            }
            using Kind = x2w::ComputeViewKind;
            const unsigned channels = x2w::exact_texture_uav_channels(view.kind);
            const bool four_channel = view.kind == Kind::texture_uav || view.kind == Kind::half4_texture_uav;
            const bool uint_texture_output = view.kind == Kind::uint_texture_uav;
            const bool texture_output = four_channel || channels || uint_texture_output;
            const bool packed_x = view.kind == Kind::packed_d16_x_uav;
            const bool half_typed = packed_x || view.kind == Kind::half_buffer_uav;
            // Bind the same texture SRV dimensions that format_compute_runtime_manifest publishes
            // (1D/2D/2D-array/3D, 2D/2D-array comparison, D16 sample, and cube as TextureCubeArray).
            auto srv_dimension = D3D12_SRV_DIMENSION_UNKNOWN;
            if (view.kind == Kind::texture_srv || view.kind == Kind::d16_sample_srv) {
                switch (view.image_dimension) {
                case 0: srv_dimension = D3D12_SRV_DIMENSION_TEXTURE1D; break;
                case 1: srv_dimension = D3D12_SRV_DIMENSION_TEXTURE2D; break;
                case 2: srv_dimension = D3D12_SRV_DIMENSION_TEXTURE3D; break;
                case 5: srv_dimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY; break;
                }
            } else if (view.kind == Kind::comparison_texture_srv) {
                if (view.image_dimension == 1) srv_dimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                else if (view.image_dimension == 5) srv_dimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            } else if (view.kind == Kind::cube_sample_srv && view.image_dimension == 3) {
                srv_dimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
            }
            const bool texture_input = srv_dimension != D3D12_SRV_DIMENSION_UNKNOWN;
            const bool atomic = view.kind == Kind::indexed_atomic_uav;
            // buffer_load_format_* / buffer_store_format_*: a UINT view of 32-bit components, as `srv/uav <i> typed`.
            const bool typed = (view.kind == Kind::typed_buffer_srv || view.kind == Kind::typed_buffer_uav) &&
                               x2w::typed_dword_view_bytes(view.required_bytes);
            // One root SRV descriptor read from the start, as `srv <i> buf root <param>`; root CBVs stay refused.
            const bool root_srv = view.kind == Kind::root_buffer_srv && view.byte_offset == 0 &&
                                  !view.requires_identity_dst_sel &&
                                  view.scalar_table != x2w::ComputeViewBinding::ScalarTable::declared_cbv &&
                                  view.scalar_table != x2w::ComputeViewBinding::ScalarTable::reflected_cbv;
            const bool output = texture_output || view.kind == Kind::raw_buffer_uav || half_typed || atomic ||
                                view.kind == Kind::typed_buffer_uav;
            auto dimension = D3D12_UAV_DIMENSION_UNKNOWN;
            if (texture_output) {
                switch (view.image_dimension) {
                case 0: if (four_channel) dimension = D3D12_UAV_DIMENSION_TEXTURE1D; break;
                case 1: dimension = D3D12_UAV_DIMENSION_TEXTURE2D; break;
                case 2: dimension = D3D12_UAV_DIMENSION_TEXTURE3D; break;
                case 5: if (!uint_texture_output) dimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY; break;
                }
            }
            auto& slots = output ? tr.uavs : tr.srvs;
            const bool supported = view.kind == Kind::raw_buffer_uav || half_typed || view.kind == Kind::raw_vector_srv ||
                                   x2w::accepts_cbv_window(view.kind) || texture_input || atomic || typed || root_srv ||
                                   dimension != D3D12_UAV_DIMENSION_UNKNOWN;
            if (!supported || view.array_count != 1 ||
                view.root_parameter >= 16 || view.shader_register != slots.size())
                throw std::runtime_error("view kind " + std::to_string(static_cast<unsigned>(view.kind)) +
                                         " is not bound for a natively translated program");
            slots.push_back({static_cast<int>(view.root_parameter), static_cast<int>(view.byte_offset),
                             texture_input || texture_output});
            auto& slot = slots.back();
            slot.root = root_srv;
            slot.uav_dimension = dimension;
            if (texture_input) slot.srv_dimension = srv_dimension;
            if (channels)
                slot.channels = channels;
            slot.half_typed_bytes = half_typed ? view.required_bytes : 0;
            slot.typed_bytes = typed ? view.required_bytes : 0;
            slot.packed_d16_x = packed_x;
            slot.atomic = atomic;
            slot.atomic_uint_texture = uint_texture_output;
            // An MTBUF byte window needs identity channel order, as on the published route (identity_dst_sel).
            slot.requires_identity_dst_sel = view.requires_identity_dst_sel;
            if (x2w::accepts_cbv_window(view.kind))
                slot.scalar_window = view.required_bytes;
        }
        // Static samplers in register order, flagged as the manifest writer names them: smpc, else smpl, else smp.
        // The compiler has already refused sampler words that are not constants (a sampler read from memory).
        for (const auto& sampler : program.samplers) {
            tr.samplers.statics.push_back(sampler.words);
            tr.samplers.comparison.push_back(sampler.comparison);
            tr.samplers.lod_limits.push_back(sampler.explicit_lod && !sampler.comparison);
        }
        if (tr.uds.size() > 32 || tr.srvs.size() > 32 || tr.uavs.size() > 16)
            throw std::runtime_error("more entry values, inputs or outputs than the dispatch path binds");
        UINT atomic_uavs = 0;
        for (const auto& u : tr.uavs) atomic_uavs += u.atomic ? 1u : 0u;
        if (x2w_startup::compute_root_dwords(static_cast<UINT>(tr.uds.size()),
                static_cast<UINT>(tr.srvs.size() + tr.uavs.size() + tr.heap_srvs),
                atomic_uavs, tr.samplers.heap) > x2w_startup::max_translated_root_dwords)
            throw std::runtime_error("root signature exceeds 64 DWORDs");
        // Direct modules use shader model 6.6 with WaveSize(32).
        if (adapter_32_lane_waves(device) != 1)
            throw std::runtime_error("the adapter has no 32-lane waves");
        if (adapter_reports_shader_model_below_6_6(device))
            throw std::runtime_error("the adapter reports shader model below 6.6");
        // Never released: a static destructor would release DXC after its module may have detached.
        static x2w::ShaderDxilCompiler* const compiler =
            new x2w::ShaderDxilCompiler(x2w::ShaderDxilCompiler::runtime_worker(sdk));
        // Callers run without draw_lock, so two keys can be translated at once; the shared DXC instance is not.
        static SRWLOCK compile_lock = SRWLOCK_INIT;
        AcquireSRWLockExclusive(&compile_lock);
        const auto shader = [&] {
            struct Unlock { ~Unlock() { ReleaseSRWLockExclusive(&compile_lock); } } unlock;
            return compile_native_shader(native_compute_totals, *compiler, program.dxil_ir, L"cs_6_6",
                                         std::filesystem::path(path).parent_path() / L"native");
        }();
        if (const char* failure = create_compute_pipeline(tr, device, shader.dxil.data(), shader.dxil.size()))
            throw std::runtime_error(failure);
        log("x2w-draw compute pipeline %016llx translated natively: %zu entry values, %zu inputs, %zu outputs (frontend %s)", tr.key,
            tr.uds.size(), tr.srvs.size(), tr.uavs.size(),
            result == x2w::ComputePackResult::prepared ? "prepared" : "live");
        return true;
    } catch (const std::exception& error) {
        return refuse_native(error.what());
    }
#else
    (void)tr;
    (void)device;
    return false;
#endif
}

// A thread-pool work item: translates one key in process without draw_lock, so no title thread waits for it, then
// stores the result in the key's entry under draw_lock. A published translation is usable until a native result
// replaces it, and stays usable if native compilation is refused.
// Each queued item holds a reference on this module, released when its callback returns, so a FreeLibrary while
// items are queued or running unloads the module only after the last one (no wait in DllMain, no unmapped code).
struct NativeComputeWork {
    u64 key;
    x2w_startup::ComPtr<ID3D12Device> device;
    HMODULE module = nullptr;
};

void CALLBACK translate_compute_natively_work(PTP_CALLBACK_INSTANCE instance, void* context, PTP_WORK work)
{
    const std::unique_ptr<NativeComputeWork> job(static_cast<NativeComputeWork*>(context));
    const u64 key = job->key;
    // X2W_TEST_NATIVE_COMPUTE_DELAY_MS=<n>: a slow translation, for the fixture that checks no Dispatch waits for it.
    static const DWORD delay_ms = [] {
        char value[16]{};
        const DWORD length = GetEnvironmentVariableA("X2W_TEST_NATIVE_COMPUTE_DELAY_MS", value, sizeof(value));
        return length && length < sizeof(value) ? static_cast<DWORD>(std::strtoul(value, nullptr, 10)) : DWORD{0};
    }();
    if (delay_ms) Sleep(delay_ms);
    if (HANDLE gate = open_compute_test_event(L"X2W_TEST_NATIVE_COMPUTE_GATE", SYNCHRONIZE)) {
        WaitForSingleObject(gate, 30000);
        CloseHandle(gate);
    }
    ComputeTranslation candidate;
    candidate.key = key;
    const bool ready = translate_compute_natively(candidate, job->device.Get());
    AcquireSRWLockExclusive(&draw_lock);
    auto found = compute_translations().find(key);
    if (found != compute_translations().end()) {
        ComputeTranslation& tr = found->second;
        tr.native_in_progress = false;
        if (ready) {
            tr.superseded_root = std::move(tr.root);
            tr.superseded_pipeline = std::move(tr.pipeline);
            install_compute_translation(tr, candidate);
            tr.manifest_retry.found();
            tr.unmodelled = nullptr;
            if (tr.published_in_progress) WakeAllConditionVariable(&compute_publication_changed);
        }
    }
    ReleaseSRWLockExclusive(&draw_lock);
    signal_compute_test_event(L"X2W_TEST_NATIVE_COMPUTE_DONE");
    FreeLibraryWhenCallbackReturns(instance, job->module);
    CloseThreadpoolWork(work);
}

// Whether X2W_NATIVE_SHADERS names a compiler directory (read once).
bool native_compute_enabled()
{
#ifdef X2W_NATIVE_SHADERS
    static const bool enabled = [] {
        wchar_t sdk[MAX_PATH];
        const DWORD length = GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", sdk, MAX_PATH);
        return length && length < MAX_PATH;
    }();
    return enabled;
#else
    return false;
#endif
}

// One worker thread: translations queue behind each other instead of taking cores from the title.
bool submit_native_compute(u64 key, ID3D12Device* device)
{
    static TP_CALLBACK_ENVIRON environment;
    static const bool ready = [] {
        PTP_POOL pool = CreateThreadpool(nullptr);
        if (!pool) return false;
        SetThreadpoolThreadMaximum(pool, 1);
        if (!SetThreadpoolThreadMinimum(pool, 1)) return false;
        InitializeThreadpoolEnvironment(&environment);
        SetThreadpoolCallbackPool(&environment, pool);
        return true;  // the pool lives as long as the process
    }();
    if (!ready) return false;
    // The callback owns this job and both references once the work is submitted.
    auto job = std::unique_ptr<NativeComputeWork>(new (std::nothrow) NativeComputeWork{
        key, x2w_startup::ComPtr<ID3D12Device>{device}});
    if (!job) return false;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&submit_native_compute),
                            &job->module))
        return false;
    PTP_WORK work = CreateThreadpoolWork(translate_compute_natively_work, job.get(), &environment);
    if (!work) {
        FreeLibrary(job->module);
        return false;
    }
    job.release();
    SubmitThreadpoolWork(work);
    return true;
}

// Enter and return with draw_lock held. At most one Dispatch loads a published candidate for a key.
// Cache entries are never erased, so their addresses stay valid when other threads insert keys.
// draw_lock is released while this Dispatch waits for another one's load and while it loads, so the caller,
// record_translated_dispatch, gives up the lock between its pre-checks and its recording. That is safe because
// nothing it computed before the call depends on state another thread can change meanwhile: the list type, group
// counts and compute root belong to this list, which only the recording thread uses; draw_heap is never replaced
// once created; tr is a stable reference; and the device is held below. After the lock is reacquired, tr.state is
// read again, so a native result that arrived meanwhile wins, and the caller reads tr's slots, root and pipeline
// only after this returns.
void ensure_published_compute(ComputeTranslation& tr, ID3D12Device* device)
{
    while (tr.published_in_progress && tr.state != 1) {
        if (!SleepConditionVariableSRW(&compute_publication_changed, &draw_lock, INFINITE, 0)) return;
    }
    if (tr.state && !tr.manifest_retry.due(GetTickCount64())) return;
    if (native_shaders_only()) {
        tr.state = 2;
        tr.manifest_retry.found();
        return;
    }

    tr.published_in_progress = true;
    {
        ComputeTranslation candidate;
        candidate.key = tr.key;
        candidate.manifest_retry = tr.manifest_retry;
        const x2w_startup::ComPtr<ID3D12Device> device_hold{device};
        ReleaseSRWLockExclusive(&draw_lock);
        try {
            candidate.unmodelled = load_compute_translation(candidate, device_hold.Get());
        } catch (...) {
            // Any exception: the key must not stay marked as loading, or its next Dispatch would wait forever.
            candidate.state = 2;
            candidate.manifest_retry.missed(GetTickCount64());
            candidate.unmodelled = "published compute translation load failed";
        }
        const auto entries = candidate.uds.size(), inputs = candidate.srvs.size(), outputs = candidate.uavs.size();
        AcquireSRWLockExclusive(&draw_lock);
        const bool publish = tr.state != 1;  // a native result may have arrived while this candidate was loading
        if (publish) {
            tr.state = candidate.state;
            tr.manifest_retry = candidate.manifest_retry;
            tr.unmodelled = candidate.unmodelled;
            if (candidate.state == 1) install_compute_translation(tr, candidate);
        }
        tr.published_in_progress = false;
        WakeAllConditionVariable(&compute_publication_changed);
        ReleaseSRWLockExclusive(&draw_lock);
        if (publish && candidate.state == 1)
            log("x2w-draw compute pipeline %016llx translated: %zu entry values, %zu inputs, %zu outputs",
                candidate.key, entries, inputs, outputs);
        if (publish && candidate.unmodelled)
            log("x2w-draw compute pipeline %016llx not translated: %s", candidate.key, candidate.unmodelled);
        // Release failed or superseded candidates and the device outside draw_lock as well.
    }
    AcquireSRWLockExclusive(&draw_lock);
}

// Resolve a compute root SRV (`srv <i> buf root <param>`) from the guest address recorded by slot 43 for <param>
// to the end of its backing upload allocation or aliased placed buffer (up to the 16 MiB compute raw buffer limit).
IndirectBufferView compute_root_srv_buffer(Wrapper* self, const Pass& pass, int param, std::uint32_t (&words)[8],
                                           const char** why)
{
    const auto refuse = [why](const char* reason) {
        if (why) *why = reason;
        return IndirectBufferView{};
    };
    if (why) *why = nullptr;
    const auto* root_params = pass.compute_root_wrapper ? root_info(pass.compute_root_wrapper) : nullptr;
    if (!root_params || param < 0 || static_cast<std::size_t>(param) >= root_params->size() ||
        static_cast<std::size_t>(param) >= pass.compute_root_srvs.size() ||
        (*root_params)[param].type != D3D12_ROOT_PARAMETER_TYPE_SRV)
        return refuse("a compute root input is not a shader resource view parameter");
    if (!(pass.compute_root_srv_set & (u64{1} << param)))
        return refuse("a compute root SRV was not set since the compute root");
    const u64 address = pass.compute_root_srvs[param];
    words[0] = static_cast<std::uint32_t>(address);
    words[1] = static_cast<std::uint32_t>(address >> 32);
    if (!address) return refuse("a compute root SRV has a null address");
    if (address % 4) return refuse("a compute root SRV address is not 4-byte aligned");
    constexpr u64 limit = 16u << 20;
    if (const auto allocation = list_upload_tail(self, address); allocation.resource) {
        if (allocation.offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT)
            return refuse("a compute root SRV range is not 16-byte aligned in its resource");
        const u64 bytes = (std::min)(allocation.bytes, limit) & ~u64{3};
        if (bytes < 4)
            return refuse("a compute root SRV has fewer than 4 aligned bytes in its upload allocation");
        words[2] = static_cast<std::uint32_t>(bytes);
        return {allocation.resource, allocation.offset, bytes, 0, true};
    }
    Wrapper* device = self->own().list_device;
    const auto first = placed_buffer_range(device, address, 4);
    if (first.reject) return refuse("a compute root SRV crosses the end of a placed buffer");
    if (!first.owner) return refuse("a compute root SRV is in title memory outside any placed buffer");
    if (!InterlockedCompareExchange(&first.owner->own().refs, 0, 0))
        return refuse("a compute root SRV's resource is released");
    const auto* info = resource_info(first.owner);
    if (!info || info->initial_state != D3D12_RESOURCE_STATE_COMMON)
        return refuse("a compute root SRV's resource was not created in the common state");
    const u64 base = reinterpret_cast<u64>(first.owner->own().title_memory);
    if (!base || address < base || address - base >= info->bytes)
        return refuse("a compute root SRV range is outside its desktop buffer");
    const u64 offset = address - base;
    if (offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT)
        return refuse("a compute root SRV range is not 16-byte aligned in its resource");
    const u64 bytes = (std::min)(info->bytes - offset, limit) & ~u64{3};
    if (bytes < 4)
        return refuse("a compute root SRV has fewer than 4 aligned bytes in its placed buffer");
    const auto placed = placed_buffer_range(device, address, bytes);
    if (placed.reject || placed.owner != first.owner)
        return refuse("a compute root SRV crosses the end of a placed buffer");
    auto* native = static_cast<ID3D12Resource*>(placed.owner->own().real);
    if (!placed.alias && (!native || !list_copied_gpu_range(self, native, offset, bytes))) {
        if (!x2w_coherent_placed::refresh_enabled())
            return refuse("a compute root SRV is in a placed buffer that does not alias title memory");
        if (native && x2w_coherent_placed::is_gpu_written(native))
            return refuse("a compute root SRV is in a placed buffer with mixed GPU and CPU writes");
        if (native && base && readable_window(address, static_cast<std::size_t>(bytes)) >= bytes) {
            D3D12_HEAP_PROPERTIES props{};
            D3D12_HEAP_FLAGS hflags{};
            const u64 width = native->GetDesc().Width;
            auto* cmd_list = static_cast<ID3D12GraphicsCommandList*>(self->own().real);
            if (cmd_list && offset <= width && bytes <= width - offset &&
                SUCCEEDED(native->GetHeapProperties(&props, &hflags)) && props.Type == D3D12_HEAP_TYPE_DEFAULT) {
                std::vector<x2w_startup::ComPtr<ID3D12Resource>> local_keepalive;
                if (x2w_coherent_placed::refresh_range(device_of(device), cmd_list, native, base, width,
                                                       offset, bytes, nullptr, local_keepalive)) {
                } else {
                    return refuse("a compute root SRV is in a placed buffer that does not alias title memory");
                }
            } else {
                return refuse("a compute root SRV is in a placed buffer that does not alias title memory");
            }
        } else {
            return refuse("a compute root SRV is in a placed buffer that does not alias title memory");
        }
    }
    x2w_startup::ComPtr<ID3D12Device> native_device;
    if (!native || FAILED(native->GetDevice(IID_PPV_ARGS(native_device.GetAddressOf()))) ||
        native_device.Get() != device_of(device))
        return refuse("a compute root SRV's resource is on another device");
    const auto desc = native->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
        offset > desc.Width || bytes > desc.Width - offset)
        return refuse("a compute root SRV range is outside its desktop buffer");
    words[2] = static_cast<std::uint32_t>(bytes);
    return {native, offset, bytes, 0, false};
}

// A guest root UAV supplies only an address. Use the uniquely aliased resource tail as the bounded raw view.
const char* compute_root_uav_buffer(Wrapper* self, const Pass& pass, int param, IndirectBufferView& view)
{
    const auto* params = pass.compute_root_wrapper ? root_info(pass.compute_root_wrapper) : nullptr;
    if (!params || param < 0 || static_cast<std::size_t>(param) >= params->size() ||
        static_cast<std::size_t>(param) >= pass.compute_root_uavs.size() ||
        (*params)[param].type != D3D12_ROOT_PARAMETER_TYPE_UAV)
        return "a compute root output is not an unordered access view parameter";
    if (!(pass.compute_root_uav_set & (u64{1} << param)))
        return "a compute root UAV was not set since the compute root";
    const u64 address = pass.compute_root_uavs[param];
    if (!address) return "a compute root UAV has a null address";
    constexpr u64 alignment = D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT;
    if (address % alignment) return "a compute root UAV address is not 16-byte aligned";
    auto* device = self->own().list_device;
    const auto first = placed_buffer_range(device, address, 4);
    if (first.reject) return "a compute root UAV range overlaps or crosses active placements";
    if (!first.owner) return "a compute root UAV is outside any placed buffer";
    if (!first.alias) return "a compute root UAV is in a placed buffer that does not alias title memory";
    if (!InterlockedCompareExchange(&first.owner->own().refs, 0, 0))
        return "a compute root UAV's resource is released";
    const auto* info = resource_info(first.owner);
    if (!info || info->initial_state != D3D12_RESOURCE_STATE_COMMON)
        return "a compute root UAV's resource was not created in the common state";
    const u64 base = reinterpret_cast<u64>(first.owner->own().title_memory);
    if (!base || address < base || address - base >= info->bytes)
        return "a compute root UAV range is outside its placement";
    const u64 offset = address - base;
    if (offset % alignment) return "a compute root UAV range is not 16-byte aligned in its resource";
    const u64 bytes = info->bytes - offset;
    if (!bytes || bytes % 4) return "a compute root UAV range is not whole dwords";
    if (bytes / 4 > (u64{1} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP))
        return "a compute root UAV range exceeds the D3D12 buffer view element limit";
    const auto placed = placed_buffer_range(device, address, bytes);
    if (placed.reject || placed.owner != first.owner || placed.alias != first.alias)
        return "a compute root UAV range overlaps or crosses active placements";
    const auto desc = placed.alias->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset >= desc.Width || bytes > desc.Width - offset)
        return "a compute root UAV range is outside its desktop buffer";
    if (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
        return "a compute root UAV buffer has no unordered access";
    bool writable = false;
    x2w_local::outside_run_breaks([&] {
        writable = x2w_local::committed_writable(reinterpret_cast<const void*>(address), static_cast<std::size_t>(bytes));
    });
    if (!writable) return "a compute root UAV range is not writable title memory";
    view = {placed.alias, offset, bytes, 0, false};
    return nullptr;
}

// A slot-19 token identifies a view, not a four-dword gfx1013 buffer descriptor.
struct ComputeTokenOutput {
    ID3D12Resource* resource{};
    u64 offset{}, bytes{};
    D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
    D3D12_RESOURCE_DESC backing{};
    Placement placement{};
    bool created{};
    u64 guest_base{}, guest_resource{}, counter{}, desktop_gpuva{};
    UINT description_bytes{};
};

const char* compute_token_output(Wrapper* list, const std::uint32_t* words, ComputeTokenOutput& output)
{
    ViewRecord record{};
    AcquireSRWLockShared(&note_lock);
    if (words[1] < view_records().size()) {
        record = view_records()[words[1]];
        output.created = view_materialized()[words[1]] != 0;
    }
    ReleaseSRWLockShared(&note_lock);
    if (words[2] != 19 || words[3] || record.slot != 19)
        return "an output token does not identify a slot-19 UAV";
    output.guest_resource = record.resource;
    output.description_bytes = record.desc_bytes;
    output.counter = record.counter;
    // The guest record is ViewRecord::uav_desc_bytes wide whatever the desktop struct is: the Agility
    // SDK 1.620.2 header makes D3D12_UNORDERED_ACCESS_VIEW_DESC 48 bytes where the in-box header and
    // the record use 40. Zero-initialised view{} keeps the tail defined, and the static_asserts below
    // hold the desktop struct to at least the record width.
    if (record.desc_bytes >= ViewRecord::uav_desc_bytes)
        std::memcpy(&output.view, record.desc, ViewRecord::uav_desc_bytes);
    auto* owner = as_wrapper(reinterpret_cast<void*>(record.resource));
    auto* resource = owner && owner->own().kind == resource_kind ? static_cast<ID3D12Resource*>(owner->own().real) : nullptr;
    const ResourceInfo* info = owner && owner->own().kind == resource_kind ? resource_info(owner) : nullptr;
    if (info) {
        output.placement = info->placement;
        output.guest_base = reinterpret_cast<u64>(owner->own().title_memory);
        output.backing = info->console;
    }
    if (!output.created || !record.resource || record.counter || record.desc_bytes < ViewRecord::uav_desc_bytes)
        return "an output token lacks a materialized explicit counterless UAV";
    if (output.view.ViewDimension != D3D12_UAV_DIMENSION_BUFFER || !info ||
        info->console.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
        return "a raw buffer writer was bound to a non-buffer UAV";
    if (!resource) return "an output token has no desktop resource";
    output.backing = resource->GetDesc();
    if (output.backing.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
        return "a raw buffer writer was bound to a non-buffer backing";
    if (!(output.backing.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ||
        info->initial_state != D3D12_RESOURCE_STATE_COMMON)
        return "an output token's backing lacks tracked UAV access";
    if (trace_compute_outputs()) output.desktop_gpuva = resource->GetGPUVirtualAddress();
    const auto& view = output.view.Buffer;
    const bool raw = view.Flags == D3D12_BUFFER_UAV_FLAG_RAW && output.view.Format == DXGI_FORMAT_R32_TYPELESS &&
                     !view.StructureByteStride;
    const bool structured = view.Flags == D3D12_BUFFER_UAV_FLAG_NONE && output.view.Format == DXGI_FORMAT_UNKNOWN &&
                            view.StructureByteStride;
    const bool typed = view.Flags == D3D12_BUFFER_UAV_FLAG_NONE && !view.StructureByteStride;
    const UINT element = raw ? 4 : structured ? view.StructureByteStride :
                         typed ? x2w_startup::typed_buffer_format_bytes(desktop_format(output.view.Format)) : 0;
    if (!element || view.CounterOffsetInBytes || view.FirstElement > UINT64_MAX / element)
        return "an output UAV has no supported byte interval";
    output.offset = view.FirstElement * element;
    output.bytes = u64{view.NumElements} * element;
    // Each refused interval has its own reason. The width test comes first: the end test subtracts the offset.
    if (!output.bytes) return "an output UAV interval is empty";
    if (output.bytes % 4) return "an output UAV interval is not whole dwords";
    // The token's buffer is bound in place (no copy), so the limit is the D3D12 buffer view element count, as for the
    // input views of #2477: for the title's own view, and for the R32 raw UAV of bytes / 4 elements made from it.
    constexpr u64 max_elements = u64{1} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP;
    if (view.NumElements > max_elements || output.bytes / 4 > max_elements)
        return "an output UAV interval exceeds the D3D12 buffer view element limit";
    if (output.offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT) return "an output UAV interval is not 16-byte aligned in its buffer";
    if (output.offset > output.backing.Width) return "an output UAV interval starts past its buffer";
    if (output.bytes > output.backing.Width - output.offset) return "an output UAV interval crosses the end of its buffer";
    const auto base = reinterpret_cast<u64>(owner->own().title_memory);
    if (base) {
        if (output.offset > UINT64_MAX - base) return "an output UAV placement address overflows";
        const auto placed = placed_buffer_range(list->own().list_device, base + output.offset, output.bytes);
        if (placed.reject) return "an output UAV range overlaps or crosses active placements";
        if (placed.owner != owner) return "an output UAV range no longer resolves to its token owner";
        // A slot-19 token identifies an object. For a complete view its committed
        // backing is the host buffer used by subsequent object-based GPU commands.
        // This mode does not imply CPU aliasing or make a partial view authoritative.
        static const bool copied_views = x2w_local::env_on("X2W_COPIED_OBJECT_UAV");
        if (placed.alias != resource) {
            if (info->placement != Placement::copied_buffer)
                return "an output token's backing does not uniquely alias its guest byte interval";
            if (output.offset || output.bytes != info->bytes || output.bytes != output.backing.Width)
                return "an output UAV covers only part of a copied placement";
            if (!copied_views)
                return "a whole copied output UAV requires X2W_COPIED_OBJECT_UAV";
        }
    } else {
        D3D12_HEAP_PROPERTIES heap{};
        D3D12_HEAP_FLAGS flags{};
        if (FAILED(resource->GetHeapProperties(&heap, &flags)) || heap.Type != D3D12_HEAP_TYPE_DEFAULT)
            return "an output UAV without guest shadow is not on the default heap";
    }
    x2w_startup::ComPtr<ID3D12Device> device;
    if (FAILED(resource->GetDevice(IID_PPV_ARGS(device.GetAddressOf()))) || device.Get() != device_of(list->own().list_device))
        return "an output UAV belongs to a different device";
    output.resource = resource;
    return nullptr;
}

// Both callers have an open list and a slot 67 request. The indirect caller has checked the signature and argument range.
const char* record_translated_dispatch(Wrapper* self, const TranslatedDispatch& dispatch)
{
    auto* list = recording(self);
    Pass& pass = pass_of(self);
    const u64 key = pass.pipeline->own().compute_request_key;
    const auto [x, y, z] = dispatch.groups;
    const char* reason = nullptr;
    LONG* counter = &compute_dispatches_refused;
    struct View {
        ID3D12Resource* resource;
        u64 offset, bytes;
        bool transition, texture, described;
        union {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv;
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav;
        } desc;  // a described desktop texture or typed buffer view
        Wrapper* wrapper;
        std::uint32_t words[8];  // a buffer's descriptor words as it was bound from (a content token is 8), and its stride
        UINT stride;
        // An indexed atomic UAV: the {stride, count} root constants bound at parameter 2 + its UAV index.
        UINT atomic_stride = 0, atomic_count = 0;
        bool atomic = false;
        DXGI_FORMAT title_format = DXGI_FORMAT_UNKNOWN;  // an input texture: the view's format as the title recorded it
        int input_source = 0;
        u64 snapshot_address = 0, input_entry = 0;
    };
    static_assert(sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC) >= ViewRecord::srv_desc_bytes);
    static_assert(sizeof(D3D12_UNORDERED_ACCESS_VIEW_DESC) >= ViewRecord::uav_desc_bytes);
    const auto type = list->GetType();
    AcquireSRWLockExclusive(&draw_lock);
    ComputeTranslation* const tr = &compute_translations()[key];
    tr->key = key;
    ++tr->dispatches;
    std::uint32_t words[8] = {};
    // A content token is 8 words (view_content_token.h); a view keeps them whole for token_view.
    static_assert(sizeof(View::words) == sizeof(words));
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE) reason = "the list type has no Dispatch";
    else if (x > x2w_startup::max_dispatch_groups || y > x2w_startup::max_dispatch_groups || z > x2w_startup::max_dispatch_groups)
        reason = "a group count is over the limit";
    else if (pass.compute_root_wrapper != pass.pipeline->own().compute_request_root)
        reason = "the compute root set is not the one the pipeline was created with";
    else if (!ensure_draw_heap(self->own().list_device)) reason = "no descriptor heap on this device";
    else {
        ID3D12Device* const device = device_of(self->own().list_device);
        if (!tr->native_attempted && native_compute_enabled()) {
            tr->native_attempted = true;
            tr->native_in_progress = submit_native_compute(key, device);
            // A single-dispatch fixture can wait for native compilation before trying the published route.
            static const bool wait = x2w_local::env_on("X2W_TEST_NATIVE_COMPUTE_WAIT");
            while (wait && tr->native_in_progress) {
                ReleaseSRWLockExclusive(&draw_lock);
                Sleep(1);
                AcquireSRWLockExclusive(&draw_lock);
            }
        }
        // This can release and reacquire draw_lock (see ensure_published_compute). The checks above stay valid
        // across it, and tr's state, slots and pipeline are read only below.
        ensure_published_compute(*tr, device);
        if (tr->state != 1) {
            // A manifest the runtime cannot bind is the dispatch side's work; an absent one is the translator's.
            reason = tr->unmodelled ? tr->unmodelled : "no translation";
            counter = tr->unmodelled ? &compute_dispatches_unmodelled : &compute_dispatches_untranslated;
        }
    }
    // A word no slot 37 or 39 call wrote since the compute root was set has no value to pass (it is not 0).
    for (std::size_t i = 0; !reason && i < tr->uds.size(); ++i)
        if (tr->uds[i].source == ComputeTranslation::root_constant && !pass.compute_constants.is_bound(tr->uds[i].a, tr->uds[i].b, 1))
            reason = "an entry value was not set since the compute root";
    const std::size_t inputs = reason ? 0 : tr->srvs.size(), count = reason ? 0 : inputs + tr->uavs.size();
    std::vector<View> views(reason ? 0 : count + tr->heap_srvs);
    if (!reason && dispatch.signature && tr->heap_srvs)
        reason = "translated indirect Dispatch requires fixed-table raw buffers";
    for (std::size_t i = 0; i < count && !reason; ++i) {
        const bool output = i >= inputs;
        const ComputeTranslation::Slot slot = output ? tr->uavs[i - inputs] : tr->srvs[i];
        if (dispatch.signature && (slot.heap || slot.texture || slot.root || slot.typed_bytes)) {
            reason = "translated indirect Dispatch requires fixed-table raw buffers";
            break;
        }
        std::uint32_t index = slot.a < 0 || slot.b < 0 ? 0 : pass.compute_constants.word(slot.a, slot.b);
        std::memset(words, 0, sizeof(words));
        if (!output && slot.root) {
            const IndirectBufferView view = compute_root_srv_buffer(self, pass, slot.a, words, &reason);
            if (reason && !tr->first_refusal)
                log("x2w-draw compute %016llx first refused input %zu (root %d), address 0x%llx", key, i, slot.a,
                    u64{words[0]} | (u64{words[1]} << 32));
            views[i] = {view.resource, view.offset, view.bytes, !view.upload};
            views[i].stride = view.stride;
            std::memcpy(views[i].words, words, sizeof(views[i].words));
            continue;
        }
        if (output && slot.root) {
            IndirectBufferView view{};
            reason = compute_root_uav_buffer(self, pass, slot.a, view);
            for (const auto& ud : tr->uds)
                if (ud.source >= ComputeTranslation::output_word3 && ud.a == static_cast<int>(i - inputs) && !reason)
                    reason = "a compute root UAV has no original ISA descriptor words for entry constants";
            for (std::size_t input = 0; input < inputs && !reason; ++input)
                if (views[input].resource == view.resource) reason = "an output buffer is also an input";
            if (!reason && !retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(view.resource)))
                reason = "a compute root UAV's resource could not be retained with the recording";
            views[i] = {view.resource, view.offset, view.bytes, true};
            continue;
        }
        if (slot.word_param >= 0) {
            // The index word is read now from the recording's upload memory, where the title wrote it (no GPU command
            // writes there), at the dword-aligned 32-bit byte offset the program reads it at.
            const u64 table_entry = pass.compute_tables.table(slot.word_param).record(static_cast<u64>(slot.word_byte), 16);
            if (!table_entry || !x2w_local::readable(reinterpret_cast<const void*>(table_entry), 16)) {
                reason = "a table descriptor is not bound";
                break;
            }
            std::memcpy(words, reinterpret_cast<const void*>(table_entry), 16);
            const std::uint32_t at = slot.at + index * slot.times;
            const u64 address = words[0] | (u64{words[1] & 0xffff} << 32);
            const UINT stride = (words[1] >> 16) & 0x3fff;
            if (words[0] == view_token_magic || !list_upload_range(self, address + at, 4).resource) {
                reason = "a heap index word is not in the list's upload memory";
                break;
            }
            if (u64{at} + 4 > u64{stride ? stride : 1} * words[2]) {
                reason = "a heap index word is outside its table buffer";
                break;
            }
            std::memcpy(&index, reinterpret_cast<const void*>(address + at), 4);
        }
        // A heap record sits at the 32-bit byte offset the program computes, the index shifted left by 5, in the
        // title memory of the list's view heap: a literal byte offset, as a table's is.
        const u64 entry = slot.heap ? ((slot.word_param >= 0 || slot.a >= 0) && index < pass.title_view_heap_entries
                                         ? pass.title_view_heap.record(std::uint32_t{index << 5}, 16) : 0)
            : slot.a < 0 || slot.b < 0 ? 0 : pass.compute_tables.table(slot.a).record(static_cast<u64>(slot.b), slot.texture ? 32 : 16);
        const std::size_t entry_bytes = slot.texture ? 32 : 16;
        if (!entry || !x2w_local::readable(reinterpret_cast<const void*>(entry), entry_bytes)) {
            reason = slot.heap ? "a heap record is outside the list's view heap" : "a table descriptor is not bound";
            break;
        }
        if (slot.texture) {
            std::memcpy(words, reinterpret_cast<const void*>(entry), entry_bytes);
        } else if (!read_buffer_words(entry, words)) {
            reason = "a content view token is not readable";
            break;
        }
        if (slot.texture) {
            // The title's descriptor memory carries the id of the view it created there. Nothing else is bound:
            // a null view would read zeros or drop the program's stores without a trace.
            ViewRecord record{};
            bool known = false, created = false;
            if (words[0] == view_token_magic) known = token_view(words, record, &created);
            Wrapper* const wrapper = known ? as_wrapper(reinterpret_cast<const void*>(record.resource)) : nullptr;
            ID3D12Resource* texture = !wrapper || wrapper->own().kind != resource_kind ? nullptr
                : output ? static_cast<ID3D12Resource*>(wrapper->own().real) : sampled_address_texture(wrapper);
            // Hold before the first use: the drain can free a retired texture that descriptors still name. An output
            // is the wrapper's own object; an input of a tiled address SRV is a separate texture outside the class.
            if (texture && (output || !wrapper->own().tiled_address_srv) && !retire_hold(self, wrapper)) texture = nullptr;
            const D3D12_RESOURCE_DESC resource = texture ? texture->GetDesc() : D3D12_RESOURCE_DESC{};
            if (!output) {
                D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
                const bool described = record.desc_bytes >= ViewRecord::srv_desc_bytes;
                if (described) std::memcpy(&desc, record.desc, ViewRecord::srv_desc_bytes);
                const DXGI_FORMAT title_format = desc.Format ? desc.Format : resource.Format;
                if (desc.Format) desc.Format = desktop_format(desc.Format);
                words[3] = static_cast<std::uint32_t>(desc.Format ? desc.Format : resource.Format) | static_cast<std::uint32_t>(desc.ViewDimension) << 16;
                if (!known || record.slot != 18) reason = "an input texture entry is not the token of a shader resource view";
                else if (!texture || (resource.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
                    reason = "an input texture has no desktop texture to sample";
                else if (slot.srv_dimension != D3D12_SRV_DIMENSION_TEXTURE2D) {
                    // 1D, 2D array, 3D and cube: only the title's own described view of that dimension, inside its texture.
                    const bool one = slot.srv_dimension == D3D12_SRV_DIMENSION_TEXTURE1D;
                    const bool array = slot.srv_dimension == D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
                    const bool cube = slot.srv_dimension == D3D12_SRV_DIMENSION_TEXTURECUBE;
                    if (!described)
                        reason = one ? "an input 1D texture has no recorded view description"
                            : array ? "an input 2D array texture has no recorded view description"
                            : cube ? "an input cube texture has no recorded view description"
                            : "an input 3D texture has no recorded view description";
                    else if (desc.ViewDimension != slot.srv_dimension)
                        reason = one ? "an input texture view is not 1D" : array ? "an input texture view is not 2D array"
                            : cube ? "an input texture view is not cube" : "an input texture view is not 3D";
                    else if (!x2w_startup::address_view_fits(resource, desc))
                        reason = "an input texture view does not fit its texture";
                    else if (x2w_startup::packed_target_format(desc.Format)) reason = "an input texture view has a packed format";
                    else if (cube) {
                        // The program declares a TextureCubeArray (manifest `texcubearr`), and a view must match the declared
                        // dimension: the title's cube becomes a one-cube array of the same mips and format. The fit check
                        // above ran on the title's view, which only a TEXTURECUBE of exactly six slices passes.
                        // The two views share a union: the mips are read before the rewrite, and First2DArrayFace takes the
                        // place of TextureCube.ResourceMinLODClamp, which the fit check already required to be 0.
                        const UINT most_detailed = desc.TextureCube.MostDetailedMip, levels = desc.TextureCube.MipLevels;
                        desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
                        desc.TextureCubeArray.MostDetailedMip = most_detailed;
                        desc.TextureCubeArray.MipLevels = levels;
                        desc.TextureCubeArray.First2DArrayFace = 0;
                        desc.TextureCubeArray.NumCubes = 1;
                        desc.TextureCubeArray.ResourceMinLODClamp = 0.0f;
                    }
                }
                else if (described ? desc.ViewDimension != D3D12_SRV_DIMENSION_TEXTURE2D
                                   : resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || resource.DepthOrArraySize != 1)
                    reason = "an input texture view is not 2D";
                // shortcut: a packed format needs the stand-in rules of the draw path; add them with its first user.
                else if (x2w_startup::packed_target_format(desc.Format)) reason = "an input texture view has a packed format";
                views[i] = {texture, 0, 0, true, true, described};
                views[i].desc.srv = desc;
                views[i].wrapper = wrapper;
                views[i].title_format = title_format;
                continue;
            }
            D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
            const bool described = record.desc_bytes >= ViewRecord::uav_desc_bytes;
            if (described) std::memcpy(&desc, record.desc, ViewRecord::uav_desc_bytes);
            if (desc.Format) desc.Format = desktop_format(desc.Format);
            const DXGI_FORMAT format = desc.Format ? desc.Format : resource.Format;
            words[3] = static_cast<std::uint32_t>(format) | static_cast<std::uint32_t>(desc.ViewDimension) << 16;
            if (!known || record.slot != 19) reason = "an output texture entry is not the token of an unordered access view";
            else if (slot.uav_dimension == D3D12_UAV_DIMENSION_TEXTURE3D &&
                     texture && (resource.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
                const auto& view = desc.Texture3D;
                if (!described || desc.ViewDimension != slot.uav_dimension || resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
                    reason = "an output texture view or resource is not 3D";
                else {
                    // Slot 19 can retain a rejected range as an unmaterialized view.
                    reason = volume_uav_range_error(resource, view);
                    if (!reason && !created) reason = "an output texture view was not created on the desktop";
                }
            } else if (slot.uav_dimension == D3D12_UAV_DIMENSION_TEXTURE1D &&
                       texture && (resource.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
                // Checked before `created`, as for 3D: slot 19 records a 1D view with an out-of-range mip as refused.
                if (!described || desc.ViewDimension != slot.uav_dimension || resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D)
                    reason = "an output texture view or resource is not 1D";
                else if (desc.Texture1D.MipSlice >= resource.MipLevels)
                    reason = "an output 1D texture mip is outside the resource";
                else if (!created)
                    reason = "an output texture view was not created on the desktop";
            } else if (!created || !texture || !(resource.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
                reason = "an output texture view was not created on the desktop";
            else if (slot.uav_dimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY) {
                // The layer in HLSL is relative to FirstArraySlice: retain the caller's complete view.
                const auto& a = desc.Texture2DArray;
                if (!described || desc.ViewDimension != D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
                    reason = "an output texture view is not a 2D array";
                else if (resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || resource.SampleDesc.Count != 1 ||
                         a.PlaneSlice || a.MipSlice >= resource.MipLevels || a.FirstArraySlice >= resource.DepthOrArraySize ||
                         !a.ArraySize || a.ArraySize > resource.DepthOrArraySize - a.FirstArraySlice)
                    reason = "an output texture array view is outside the resource";
            } else if (described ? desc.ViewDimension != D3D12_UAV_DIMENSION_TEXTURE2D || desc.Texture2D.PlaneSlice
                               : resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || resource.DepthOrArraySize != 1)
                reason = "an output texture view is not 2D";
            if (!reason && x2w_startup::packed_target_format(format)) reason = "an output texture view has a packed format";
            if (!reason && slot.atomic_uint_texture && format != DXGI_FORMAT_R32_UINT)
                reason = "an image atomic requires an R32_UINT UAV";
            if (!reason && slot.channels < 4) {
                if (float_output_channels(format) != slot.channels || float_output_channels(resource.Format) != slot.channels)
                    reason = "an exact-width image store requires a matching output texture channel count";
                else {
                    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{resource.Format};
                    if (FAILED(device_of(the_device)->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support,
                                                                         sizeof(support))) ||
                        !(support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
                        reason = "an exact-width image store requires typed UAV store support";
                    desc.Format = resource.Format;
                }
            }
            if (!reason && !slot.atomic_uint_texture && !float_output_channels(format))
                reason = "an output texture format is not a float or normalized one";
            // One state per resource here: a texture read and written by the same call is refused. Two outputs
            // of one texture (two mips) share the unordered access state.
            for (std::size_t input = 0; input < inputs && !reason; ++input)
                if (views[input].wrapper == wrapper) reason = "an output texture is also an input of the dispatch";
            views[i] = {texture, 0, 0, true, true, described};
            views[i].desc.uav = desc;
            views[i].wrapper = wrapper;
            continue;
        }
        if (!output && slot.typed_bytes) {
            IndirectBufferView range{};
            D3D12_SHADER_RESOURCE_VIEW_DESC typed{};
            reason = typed_dword_input_view(self, words, slot.typed_bytes, range, typed);
            views[i] = {range.resource, range.offset, range.bytes, !range.upload, false, true};
            views[i].desc.srv = typed;
            views[i].stride = range.stride;
            views[i].input_source = range.source;
            views[i].snapshot_address = range.snapshot_address;
            std::memcpy(views[i].words, words, sizeof(views[i].words));
            continue;
        }
        if (!output) {
            // Each condition of a complete GPU-backed buffer range has its own reason.
            auto view = indirect_table_buffer(self, words, false, &reason, 16u << 20, D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, true,
                                              slot.requires_identity_dst_sel);
            if (reason && slot.scalar_window && words[0] != view_token_magic &&
                !std::strcmp(reason, "an input is in title memory outside any placed buffer")) {
                const u64 address = words[0] | (u64{words[1] & 0xffff} << 32);
                const UINT stride = (words[1] >> 16) & 0x3fff;
                const u64 extent = u64{stride ? stride : 1} * words[2];
                const u64 bytes = extent;
                u64 start{};
                ID3D12Resource* chunk{};
                if (bytes >= slot.scalar_window && bytes <= 65536 && bytes % 4 == 0 &&
                    readable_window(address, bytes) >= bytes && frame_copy(self, address, bytes, &start, &chunk) && chunk) {
                    view = {chunk, start, bytes, stride, true, 2};
                    reason = nullptr;
                }
            }
            if (view.source == 1) InterlockedIncrement(&compute_inputs_gpu_copied);
            if (view.resource && view.offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT) reason = "an input buffer range is not 16-byte aligned in its resource";
            if (reason && !tr->first_refusal)  // once per key: which input, and where its descriptor was read
                log("x2w-draw compute %016llx first refused input %zu (%s %d %d), descriptor at 0x%llx", key, i,
                    slot.heap ? "heap" : "table", slot.a, slot.b, entry);
            views[i] = {view.resource, view.offset, view.bytes, !view.upload};
            views[i].stride = view.stride;
            views[i].input_source = view.source;
            views[i].snapshot_address = view.snapshot_address;
            views[i].input_entry = entry;
            std::memcpy(views[i].words, words, sizeof(views[i].words));
            continue;
        }
        if (words[0] == view_token_magic) {
            ComputeTokenOutput token{};
            reason = compute_token_output(self, words, token);
#ifdef X2W_NATIVE_SHADERS
            if (!reason && slot.half_typed_bytes) {
                const auto kind = slot.packed_d16_x ? x2w::ComputeViewKind::packed_d16_x_uav : x2w::ComputeViewKind::half_buffer_uav;
                const x2w::ComputeViewBinding binding{kind, 0, 0, 0, slot.half_typed_bytes};
                token.view.Format = desktop_format(token.view.Format);
                if (!x2w::native_buffer_store_view(binding, token.view, token.backing.Width))
                    reason = "formatted D16 write has an incompatible typed buffer UAV";
            }
#endif
            if (!reason && slot.packed_d16_x && !slot.half_typed_bytes) {
                token.view.Format = desktop_format(token.view.Format);
                const x2w::ComputeViewBinding binding{x2w::ComputeViewKind::packed_d16_x_uav, 0, 0, 0, 2};
                if (!x2w::native_buffer_store_view(binding, token.view, token.backing.Width))
                    reason = "formatted D16 write has an incompatible typed buffer UAV";
            }
            if (!reason && slot.typed_bytes) {  // the native route's view contract for a typed store
                const x2w::ComputeViewBinding binding{x2w::ComputeViewKind::typed_buffer_uav, 0, 0, 0, slot.typed_bytes};
                token.view.Format = desktop_format(token.view.Format);
                if (!x2w::native_buffer_store_view(binding, token.view, token.backing.Width))
                    reason = "a typed output token is not a typed buffer UAV of the stored width";
                else if (!typed_buffer_store_supported(token.view.Format))
                    reason = "an output typed buffer format does not support typed UAV stores";
            }
            if (reason && token.placement == Placement::copied_buffer &&
                trace_copied_compute_output(key, token.guest_resource, token.guest_base, token.offset, token.bytes)) {
                log("x2w-compute-output-watch key=%016llx groups=%u,%u,%u indirect=%u owner=0x%llx gpuva=0x%llx",
                    key, x, y, z, dispatch.signature != nullptr, token.guest_resource, token.desktop_gpuva);
                for (const auto& ud : tr->uds)
                    if (ud.source == ComputeTranslation::root_constant)
                        log("x2w-compute-output-constant key=%016llx root=%d word=%d value=0x%08x", key, ud.a, ud.b,
                            pass.compute_constants.word(ud.a, ud.b));
            }
            for (const auto& ud : tr->uds)
                if (ud.source >= ComputeTranslation::output_word3 && ud.a == static_cast<int>(i - inputs) && !reason)
                    reason = "an output token has no original ISA descriptor words for entry constants";
            for (std::size_t input = 0; input < inputs && !reason; ++input)
                if (views[input].resource == token.resource) reason = "an output buffer is also an input";
            if (!reason && !retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(token.resource)))
                reason = "an output token's backing could not be retained with the recording";
            // An indexed atomic UAV reads its {stride, count} from root constants at b(u + 1). The shared
            // store-view check derives them from the token's view and rewrites it to the raw R32 view the
            // atomic operates on; any other shape is refused by that check's name.
            x2w::IndexedAtomicView atomic_shape{};
            D3D12_UNORDERED_ACCESS_VIEW_DESC atomic_view{};
            if (!reason && slot.atomic) {
                const x2w::ComputeViewBinding binding{x2w::ComputeViewKind::indexed_atomic_uav, 0, 0, 0, 4};
                atomic_view = token.view;
                if (!x2w::native_buffer_store_view(binding, atomic_view, token.backing.Width, &atomic_shape))
                    reason = "an indexed atomic output view has an unsupported stride or range";
            }
            if (!tr->logged_token_output || (!reason && !tr->logged_bound_token_output)) {
                tr->logged_token_output = true;
                if (!reason) tr->logged_bound_token_output = true;
                log("x2w-draw compute UAV %016llx table=%d+%d entry=0x%llx token=%u created=%u dim=%u fmt=%u "
                    "first=%llu elements=%u stride=%u flags=%u backing-dim=%u backing-bytes=%llu backing-flags=%u "
                    "placement=%u owner=0x%llx guest-base=0x%llx counter=0x%llx desc-bytes=%u offset=%llu bytes=%llu result=%s",
                    key, slot.a, slot.b, entry, words[1], token.created, token.view.ViewDimension, token.view.Format,
                    token.view.Buffer.FirstElement, token.view.Buffer.NumElements, token.view.Buffer.StructureByteStride,
                    token.view.Buffer.Flags, token.backing.Dimension, token.backing.Width, token.backing.Flags,
                    static_cast<unsigned>(token.placement), token.guest_resource, token.guest_base, token.counter,
                    token.description_bytes, token.offset, token.bytes, reason ? reason : "bound");
            }
            views[i] = {token.resource, token.offset, token.bytes, true};
            if (!reason && (slot.half_typed_bytes || slot.packed_d16_x || slot.typed_bytes)) {
                views[i].described = true;
                views[i].desc.uav = token.view;
            }
            if (!reason && slot.atomic) {
                views[i].described = true;
                views[i].desc.uav = atomic_view;
                views[i].atomic = true;
                views[i].atomic_stride = atomic_shape.stride;
                views[i].atomic_count = atomic_shape.count;
            }
            continue;
        }
        if (slot.atomic) {
            reason = "an indexed atomic output needs a slot-19 token view";
            break;
        }
        if (slot.half_typed_bytes) {
            reason = "formatted D16 write needs the original typed buffer view";
            break;
        }
        // Hardware descriptors address guest memory directly and must name a unique writable alias.
        const u64 address = words[0] | (u64{words[1] & 0xffff} << 32);
        const UINT stride = (words[1] >> 16) & 0x3fff;
        const unsigned half_bytes = slot.half_buffer_bytes;
        const unsigned typed_bytes = slot.typed_bytes;  // `uav <i> typed`: 4 bytes per stored component
        const unsigned element = half_bytes ? half_bytes : typed_bytes;
        const bool packed = slot.packed_d16_x && !slot.half_typed_bytes;
        const unsigned alignment = element ? element : (packed ? 2u : D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT);
        const u64 bytes = u64{stride ? stride : 1} * words[2];
        const bool sized = words[0] != view_token_magic && bytes && (element || packed || bytes % 4 == 0) && bytes <= (16u << 20);
        const auto placed = sized ? placed_buffer_range(self->own().list_device, address, bytes) : PlacedVertexView{};
        const ResourceInfo* info = placed.alias ? resource_info(placed.owner) : nullptr;
        const u64 offset = placed.alias ? address - reinterpret_cast<u64>(placed.owner->own().title_memory) : 0;
        UINT channels = 0;
        const char* typed_refusal = typed_bytes ? typed_dword_descriptor(words, typed_bytes / 4, true, channels) : nullptr;
        if (words[0] == view_token_magic) reason = "an output buffer descriptor is a view token";
        else if (half_bytes && !half_buffer_descriptor_matches(words, half_bytes))
            reason = "a half buffer store requires matching format, stride and structured bounds";
        else if (typed_refusal) reason = typed_refusal;
        else if (typed_bytes && channels * 4 != typed_bytes)
            reason = "a typed output FORMAT has another width than the stored components";
        else if (!bytes) reason = "an output buffer descriptor has zero records";
        else if (!sized) reason = half_bytes ? "an output half buffer range is over 16 MiB"
                                : typed_bytes ? "an output typed buffer range is over 16 MiB"
                                : packed ? "an output packed D16 buffer range is over 16 MiB"
                                         : "an output buffer range is over 16 MiB or not whole dwords";
        else if (placed.reject) reason = "an output range crosses the end of a placed buffer";
        else if (!placed.owner) reason = "an output is in title memory outside any placed buffer";
        else if (!placed.alias) reason = "an output is in a placed buffer that does not alias title memory";
        else if (!info || info->initial_state != D3D12_RESOURCE_STATE_COMMON)
            reason = "an output buffer's resource was not created in the common state";
        else if (offset % alignment) reason = half_bytes ? "an output half buffer is not element-aligned in its resource"
                                            : typed_bytes ? "an output typed buffer is not element-aligned in its resource"
                                            : packed ? "an output packed D16 buffer is not element-aligned in its resource"
                                                     : "an output buffer range is not 16-byte aligned in its resource";
        else if (!(placed.alias->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            reason = "an output buffer has no unordered access";
        for (std::size_t input = 0; input < inputs && !reason; ++input)
            if (views[input].resource == placed.alias) reason = "an output buffer is also an input";
        D3D12_UNORDERED_ACCESS_VIEW_DESC packed_desc{};
        if (!reason && packed)
            reason = packed_d16_x_view_refusal(words, offset, placed.alias->GetDesc().Width, packed_desc);
        if (reason && !tr->first_refusal)
            log("x2w-draw compute raw UAV %016llx table=%d+%d entry=0x%llx words=%08x/%08x/%08x/%08x "
                "stride=%u bytes=%llu result=%s", key, slot.a, slot.b, entry, words[0], words[1], words[2], words[3],
                stride, bytes, reason);
        views[i] = {placed.alias, offset, bytes, true};
        if (!reason && element) {
            const auto format = half_bytes ? x2w::native_half_buffer_format(half_bytes)
                                           : x2w_startup::typed_dword_uint_format(channels);
            if (!typed_buffer_store_supported(format)) {
                reason = half_bytes ? "an output half buffer format does not support typed UAV stores"
                                    : "an output typed buffer format does not support typed UAV stores";
            } else {
                views[i].described = true;
                D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
                desc.Format = format;
                desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
                desc.Buffer.FirstElement = offset / element;
                desc.Buffer.NumElements = words[2];
                views[i].desc.uav = desc;
            }
        }
        if (!reason && packed) {
            if (!typed_buffer_store_supported(packed_desc.Format)) {
                reason = "an output packed D16 buffer format does not support typed UAV stores";
            } else {
                views[i].described = true;
                views[i].desc.uav = packed_desc;
            }
        }
        std::memcpy(views[i].words, words, sizeof(views[i].words));
    }
    for (UINT r = 0; r < tr->heap_srvs && !reason; ++r) {
        std::memset(words, 0, sizeof(words));
        const u64 entry = r < pass.title_view_heap_entries ? pass.title_view_heap.record(u64{r} << 5, 16) : 0;
        if (!entry || !x2w_local::readable(reinterpret_cast<const void*>(entry), 16)) {
            reason = "a heap record is outside the list's view heap";
            break;
        }
        if (!read_buffer_words(entry, words)) {
            reason = "a content view token is not readable";
            break;
        }
        const IndirectBufferView view = indirect_table_buffer(self, words, false, &reason, 16u << 20);
        if (view.resource && view.offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT)
            reason = "an input buffer range is not 16-byte aligned in its resource";
        if (reason && !tr->first_refusal)
            log("x2w-draw compute %016llx first refused heap record %u, descriptor at 0x%llx", key, r, entry);
        for (std::size_t output = inputs; output < count && !reason; ++output)
            if (views[output].resource == view.resource) reason = "an output buffer is also an input";
        views[count + r] = {view.resource, view.offset, view.bytes, !view.upload};
        views[count + r].stride = view.stride;
        std::memcpy(views[count + r].words, words, sizeof(views[count + r].words));
    }
    if (dispatch.argument)
        for (std::size_t i = 0; i < count && !reason; ++i)
            if (views[i].resource == dispatch.argument) reason = "the indirect argument buffer is also a bound shader resource";
    // The pool's private upload buffers cannot be a title UAV or indirect argument. Its snapshots and null
    // inputs can wait until the output checks (including aliases with heap SRVs) have passed.
    for (std::size_t i = 0; i < inputs && !reason; ++i) {
        auto& view = views[i];
        const auto& slot = tr->srvs[i];
        if (!view.resource && view.input_source == 2) {
            const auto bytes = static_cast<std::size_t>(view.bytes);
            if (readable_window(view.snapshot_address, bytes) < bytes)
                reason = "an input range in title memory is not readable";
            else if (!ring_copy(self, view.snapshot_address, bytes, &view.offset, &view.resource, true) || !view.resource)
                reason = "an input range could not be copied from title memory";
        } else if (!view.resource && view.input_source == 3) {
            auto* zeros = reserve_upload_ring(self, 16, &view.offset, &view.resource, true);
            if (!zeros || !view.resource) reason = "a null input could not get its zero bytes";
            else std::memset(zeros, 0, 16);
        } else if (!view.input_source) {
            continue;
        }
        if (!reason && view.described && (view.input_source == 2 || view.input_source == 3)) {
            // The descriptor's size was checked earlier. Its element offset depends on the actual pool slice.
            const UINT element = x2w_startup::typed_buffer_format_bytes(view.desc.srv.Format);
            // Pool slices are 512-byte aligned, so 12-byte elements need an offset divisible by 1536.
            if (view.offset % element) reason = "a typed input range does not start at a whole element";
            else view.desc.srv.Buffer.FirstElement = view.offset / element;
        } else if (!reason && !view.described && view.offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT) {
            reason = "an input buffer range is not 16-byte aligned in its resource";
        }
        if (reason) {
            std::memcpy(words, view.words, sizeof(words));
            if (!view.described && !tr->first_refusal)
                log("x2w-draw compute %016llx first refused input %zu (%s %d %d), descriptor at 0x%llx", key, i,
                    slot.heap ? "heap" : "table", slot.a, slot.b, view.input_entry);
        } else if (!view.described && !tr->input_path_logged) {
            tr->input_path_logged = true;
            const char* source = view.input_source == 1 ? "a GPU copy this list made"
                               : view.input_source == 3 ? "zeros for a null descriptor" : "a snapshot of title memory";
            log("x2w-draw compute %016llx input %zu (%s %d %d) comes from %s (%llu bytes)", key, i,
                slot.heap ? "heap" : "table", slot.a, slot.b, source, view.bytes);
        }
    }
    // An entry value from a descriptor comes from the words its view was bound from in the loop above.
    std::uint32_t values[32] = {};
    for (std::size_t i = 0; !reason && i < tr->uds.size(); ++i) {
        const ComputeTranslation::Slot& ud = tr->uds[i];
        const View& view = views[ud.source >= ComputeTranslation::output_word3 ? inputs + ud.a : ud.a];
        std::uint32_t format = 0, word[8];
        switch (ud.source) {
        case ComputeTranslation::root_constant: values[i] = pass.compute_constants.word(ud.a, ud.b); break;
        case ComputeTranslation::input_stride: values[i] = view.stride; break;
        case ComputeTranslation::input_word3:
            std::memcpy(word, view.words, sizeof(word));
            if (formatted_buffer_word3(word, format)) {
                reason = "a formatted input has no word 3 the program decodes";
                std::memcpy(words, view.words, sizeof(view.words));
            }
            values[i] = word[3];
            break;
        case ComputeTranslation::input_image_width:
        case ComputeTranslation::input_image_base: {
            // The descriptor holds the image extent of mip 0 in texels and the view's first mip (AMD PAL, public).
            // 96-bit and block-compressed formats program another extent, and a padded view cannot be seen here.
            const auto fmt = static_cast<UINT>(view.title_format);
            if (!view.texture || !view.resource || tr->srvs[ud.a].srv_dimension != D3D12_SRV_DIMENSION_TEXTURE2D)
                reason = "an image field source is not an input texture";
            else if ((fmt >= 5 && fmt <= 8) || (fmt >= 70 && fmt <= 84) || (fmt >= 94 && fmt <= 99))
                reason = "an image field source has a format whose descriptor extent is not its width";
            else if (ud.source == ComputeTranslation::input_image_width)
                values[i] = static_cast<std::uint32_t>(view.resource->GetDesc().Width - 1);
            else
                values[i] = view.described ? view.desc.srv.Texture2D.MostDetailedMip : 0;
            break;
        }
        case ComputeTranslation::output_word3: values[i] = view.words[3]; break;
        case ComputeTranslation::output_stride: values[i] = view.words[1] >> 16; break;  // unmasked: the program checks the swizzle bits
        case ComputeTranslation::output_records: values[i] = view.words[2]; break;
        default: reason = "an entry value source is unknown"; break;
        }
    }
    // A texture the title filled in memory is brought up to date first. An upload recorded before a later one
    // fails only syncs content, as a draw sampling that texture would.
    for (std::size_t i = 0; i < inputs && !reason; ++i)
        if (views[i].texture && !upload_texture(self, views[i].wrapper, views[i].resource)) {
            reason = "an input texture could not be uploaded";
            std::memset(words, 0, sizeof(words));
        }
    // A program that reads the directly indexed sampler heap (#3076) runs with the sampler heap the title set on the
    // list, entry n at title byte 16 * n. Each refusal here comes before the view descriptors are taken. The heap is the
    // draw path's snapshot (an unreadable entry or an unresolvable token is its border sampler, counted in the
    // "x2w-draw sampler heap" line); entry 2047 is never read by the program, so a snapshot with or without the reserved
    // fallback serves, and the list's existing one is kept to avoid rebuilding the heap between draws and dispatches.
    if (!reason && tr->sampler_heap_bytes) {
        if (!pass.title_samplers.address && !pass.sampler_heap_wrapper)
            reason = "no sampler heap is set on the list";
        else if (!prepare_draw_sampler_heap(self, pass, list, pass.sampler_snapshot ? pass.sampler_snapshot->reserved_fallback : true))
            reason = "the sampler heap could not be created";
        else if (!pass.sampler_snapshot->count)  // a wrapper without a readable shadow heap gives no entries
            reason = "the sampler heap has no readable entries";
        else if (u64{pass.sampler_snapshot->count} * x2w_startup::title_sampler_stride < tr->sampler_heap_bytes)
            reason = "the sampler heap is smaller than the program reads";
    }
    if (reason) {
        if (!tr->first_refusal) {
            tr->first_refusal = reason;
            std::memcpy(tr->refusal_words, words, sizeof(tr->refusal_words));
        }
        ReleaseSRWLockExclusive(&draw_lock);
        InterlockedIncrement(counter);
        // Dispatches that arrive before the offline translation must not use up the lines for bind refusals.
        static LONG untranslated, refusals;
        if (!dispatch.signature && first_calls(counter == &compute_dispatches_refused ? refusals : untranslated, 16))
            log("x2w-draw compute %016llx Dispatch(%u, %u, %u) refused: %s", key, x, y, z, reason);
        return reason;
    }
    const UINT n = static_cast<UINT>(count + tr->heap_srvs);
    UINT first = static_cast<UINT>(InterlockedExchangeAdd(&draw_heap_cursor, static_cast<LONG>(n))) % draw_heap_size;
    if (first + n > draw_heap_size) {
        first = 0;
        InterlockedExchange(&draw_heap_cursor, static_cast<LONG>(n));
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dest{draw_heap->GetCPUDescriptorHandleForHeapStart().ptr + std::size_t{first} * draw_heap_increment};
    for (std::size_t i = 0; i < n; ++i, dest.ptr += draw_heap_increment) {
        const View& view = views[i];
        if (i < inputs && view.texture) {
            // A compute list accepts no pixel-shader or depth state in a transition.
            require_state(self, view.resource, type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                : sampled_state(self, view.resource) | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            device_of(the_device)->CreateShaderResourceView(view.resource,
                view.described ? &view.desc.srv : nullptr, dest);
            if (view.wrapper && !view.wrapper->own().tiled_address_srv) retire_hold(self, view.wrapper);
            continue;
        }
        if (i < inputs && view.described) {  // a typed buffer input
            if (view.transition) require_state(self, view.resource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            device_of(the_device)->CreateShaderResourceView(view.resource, &view.desc.srv, dest);
            continue;
        }
        if (i < inputs || i >= count) {
            if (view.transition) require_state(self, view.resource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            buffer_view(dest, view.resource, view.offset, static_cast<std::size_t>(view.bytes));
            continue;
        }
        note_linear_gpu_write_resource(self, view.resource);
        require_state(self, view.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (view.texture || view.described) {
            device_of(the_device)->CreateUnorderedAccessView(view.resource, nullptr,
                view.described ? &view.desc.uav : nullptr, dest);
            continue;
        }
        D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        desc.Buffer.FirstElement = view.offset / 4;
        desc.Buffer.NumElements = static_cast<UINT>(view.bytes / 4);
        desc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device_of(the_device)->CreateUnorderedAccessView(view.resource, nullptr, &desc, dest);
    }
    // A directly indexed root needs its sampler heap set before the root signature; another program keeps whatever
    // sampler heap is bound.
    ID3D12DescriptorHeap* const samplers = tr->sampler_heap_bytes ? pass.sampler_heap.Get() : nullptr;
    if (!pass.heap_set || (samplers && pass.bound_sampler_heap != samplers)) {
        x2w_startup::bind_translated_heaps(list, draw_heap, samplers);
        pass.heap_set = true;
        pass.bound_sampler_heap = samplers;
    }
    list->SetPipelineState(tr->pipeline.Get());
    list->SetComputeRootSignature(tr->root.Get());
    if (!tr->uds.empty()) list->SetComputeRoot32BitConstants(0, static_cast<UINT>(tr->uds.size()), values, 0);
    if (n) list->SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE{draw_heap->GetGPUDescriptorHandleForHeapStart().ptr + u64{first} * draw_heap_increment});
    // Indexed atomic UAVs: one {stride, count} pair per atomic output, at parameter 2 + its UAV index,
    // matching the root signature create_compute_pipeline built.
    UINT atomic_parameter = 2;
    for (std::size_t i = inputs; i < count; ++i) {
        if (!views[i].atomic) continue;
        const UINT pair[2] = {views[i].atomic_stride, views[i].atomic_count};
        list->SetComputeRoot32BitConstants(atomic_parameter++, 2, pair, 0);
    }
    if (dispatch.signature) {
        require_state(self, dispatch.argument, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
        dred_marker(list, "ei-cs-xlat", key);
        list->ExecuteIndirect(dispatch.signature, 1, dispatch.argument, dispatch.offset, nullptr, 0);
    } else {
        dred_marker(list, "cs-xlat", key);
        list->Dispatch(x, y, z);
    }
    for (std::size_t i = 0; i < inputs; ++i) {
        const auto& view = views[i];
        if (view.input_source == 2 && !view.described) {
            InterlockedIncrement(&compute_inputs_snapshot);
            InterlockedExchangeAdd(&compute_inputs_snapshot_kib, static_cast<LONG>((view.bytes + 1023) / 1024));
        }
    }
    for (std::size_t i = inputs; i < count; ++i) {  // a later dispatch on this list reads what this one wrote
        if (views[i].resource && !views[i].texture) diag_placed_touch(views[i].resource, false);
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = views[i].resource;
        list->ResourceBarrier(1, &barrier);
    }
    // The translated root replaced the desktop compute root of the title and its arguments.
    if (pass.desktop_compute_root) {
        list->SetComputeRootSignature(pass.desktop_compute_root.Get());
        for (UINT parameter = 0; parameter < pass.desktop_compute_upload_srvs.size(); ++parameter)
            if (const auto address = pass.desktop_compute_upload_srvs[parameter]) list->SetComputeRootShaderResourceView(parameter, address);
    }
    ++tr->translated;
    ReleaseSRWLockExclusive(&draw_lock);
    static LONG checks;  // as translated draws do: the queue's execute drains the rest
    if ((InterlockedIncrement(&checks) & 63) == 1) check_device("translated dispatch", dispatch.signature ? 61 : 14);
    InterlockedIncrement(&compute_dispatches_translated);
    static LONG logged;
    if (!dispatch.signature && first_calls(logged, 8))
        log("x2w-draw compute %016llx Dispatch(%u, %u, %u) translated: entry [%x %x %x %x], %zu inputs, %zu outputs", key, x, y, z,
            values[0], values[1], values[2], values[3], inputs, count - inputs);
    return nullptr;
}

// With the periodic totals: refused dispatches by the first refusal reason of their key, then every key by
// dispatch count. The per-call log lines above share one small budget, so they cannot rank keys.
void log_compute_census()
{
    struct Reason { const char* text; u64 keys, dispatches; };
    std::vector<Reason> reasons;
    std::vector<ComputeTranslation> keys;
    AcquireSRWLockShared(&draw_lock);
    for (const auto& item : compute_translations()) {
        const ComputeTranslation& tr = item.second;
        ComputeTranslation copy;
        copy.key = tr.key;
        copy.dispatches = tr.dispatches;
        copy.translated = tr.translated;
        copy.first_refusal = tr.first_refusal;
        std::memcpy(copy.refusal_words, tr.refusal_words, sizeof(copy.refusal_words));
        keys.push_back(copy);
        if (!tr.first_refusal) continue;
        auto found = std::find_if(reasons.begin(), reasons.end(), [&](const Reason& r) { return !std::strcmp(r.text, tr.first_refusal); });
        if (found == reasons.end()) found = reasons.insert(reasons.end(), Reason{tr.first_refusal, 0, 0});
        ++found->keys;
        found->dispatches += tr.dispatches - tr.translated;
    }
    ReleaseSRWLockShared(&draw_lock);
    if (keys.empty()) return;
    std::sort(reasons.begin(), reasons.end(), [](const Reason& a, const Reason& b) { return a.dispatches > b.dispatches; });
    std::sort(keys.begin(), keys.end(), [](const ComputeTranslation& a, const ComputeTranslation& b) { return a.dispatches > b.dispatches; });
    log("x2w-render compute census: %zu keys dispatched", keys.size());
    for (const Reason& r : reasons)
        log("x2w-render compute census reason \"%s\": %llu keys, %llu dispatches", r.text, r.keys, r.dispatches);
    for (std::size_t i = 0; i < keys.size(); ++i)
        log("x2w-render compute census key %016llx: %llu dispatches, %llu translated, first refusal: %s [%08x %08x %08x %08x]",
            keys[i].key, keys[i].dispatches, keys[i].translated, keys[i].first_refusal ? keys[i].first_refusal : "none",
            keys[i].refusal_words[0], keys[i].refusal_words[1], keys[i].refusal_words[2], keys[i].refusal_words[3]);
}

// Fixtures: the census without waiting for the frame that logs it.
extern "C" __declspec(dllexport) void x2w_d3d12_compute_census() { log_compute_census(); }

void scene_argument_probe(Wrapper* self, unsigned event, void* argument, u64 offset, const char* refused) {
    static const bool enabled = GetEnvironmentVariableW(L"X2W_SCENE_ARGUMENT_PROBE",nullptr,0) != 0;
    if (!enabled || !recording(self) || !draw_dump_frame() || frame_number != draw_dump_frame()) return;
    auto& pass = pass_of(self);
    if (!pass.pipeline) return;
    const u64 key = pass.pipeline->own().compute_request_key;
    static const u64 input_key = probe_key("X2W_ARGUMENT_INPUT_KEY");
    static const u64 output_key = probe_key("X2W_ARGUMENT_OUTPUT_KEY");
    static const u64 indirect_key = probe_key("X2W_ARGUMENT_INDIRECT_KEY");
    if (!key || (event == 17 && key != input_key) || (event == 22 && key != output_key) ||
        (event == 27 && key != indirect_key)) return;
    static volatile LONG seen[28]{};
    LONG previous = seen[event];
    if (previous == frame_number || InterlockedCompareExchange(&seen[event],frame_number,previous)!=previous) return;
    ID3D12Resource* resource{}; bool upload = false;
    u64 entry = 0; std::uint32_t words[8]{}; UINT bytes = event == 17 ? 4 : 12;
    if (event != 27) {
        entry = pass.compute_tables.table(1).record(event == 17 ? 64 : 32,16);
        if (!entry || !x2w_local::readable(reinterpret_cast<void*>(entry),16)) return;
        if (!read_buffer_words(entry, words)) return;
        if (event == 17) {
            const char* why{};
            auto v = indirect_table_buffer(self,words,false,&why);
            const u64 guest = words[0] | (u64{words[1]&0xffff}<<32);
            UINT scalar = 0; SIZE_T got = 0;
            if (words[0]!=view_token_magic)
                ReadProcessMemory(GetCurrentProcess(),reinterpret_cast<void*>(guest+36),&scalar,4,&got);
            log("x2w-argument-probe input frame=%ld guest=%llx cpuBytes=%zu cpu=%08x resolve=%s",frame_number,guest,got,scalar,why?why:"bound");
            if (v.bytes < 40) return;
            resource=v.resource; offset=v.offset+36; upload=v.upload;
        } else {
            ComputeTokenOutput token{};
            const char* why = words[0]==view_token_magic ? compute_token_output(self,words,token) : "no token";
            log("x2w-argument-probe after frame=%ld token=%u owner=%llx dispatch=%s view=%s",frame_number,words[1],token.guest_resource,refused?refused:"recorded",why?why:"bound");
            if (token.view.Buffer.FirstElement != 0 || token.backing.Dimension!=D3D12_RESOURCE_DIMENSION_BUFFER) return;
            auto* w=as_wrapper(reinterpret_cast<void*>(token.guest_resource));
            if (!w || w->own().kind != resource_kind) return;
            resource=static_cast<ID3D12Resource*>(w->own().real);
        }
    } else {
        auto* w=as_wrapper(argument);
        if (!w || w->own().kind != resource_kind) return;
        resource=static_cast<ID3D12Resource*>(w->own().real);
    }
    if (!resource || draw_dumps().full()) return;
    auto desc=resource->GetDesc();
    if (desc.Dimension!=D3D12_RESOURCE_DIMENSION_BUFFER || offset>desc.Width || bytes>desc.Width-offset) return;
    D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd{}; rd.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width=bytes; rd.Height=1; rd.DepthOrArraySize=1; rd.MipLevels=1; rd.SampleDesc.Count=1; rd.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    DrawDump dump{};
    if(FAILED(device_of(the_device)->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&rd,D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(dump.buffer.GetAddressOf())))) return;
    auto* dst=dump.buffer.Get(); dump.frame=frame_number; dump.count=event; dump.key=key;
    auto* list=recording(self);
    if (!retain_with_recording(self,x2w_startup::ComPtr<ID3D12Resource>(resource)) || !draw_dumps().record(list,std::move(dump))) return;
    auto state=D3D12_RESOURCE_STATE_COMMON;
    if (const auto known = pass.states.find(resource); known != pass.states.end()) state = known->second;
    if (!upload) require_state(self,resource,D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->CopyBufferRegion(dst,0,resource,offset,bytes);
    if (!upload) require_state(self,resource,state);
    log("x2w-argument-probe copied frame=%ld event=%u owner=%p gpu=%llx offset=%llu bytes=%u",frame_number,event,argument,resource->GetGPUVirtualAddress(),offset,bytes);
}
