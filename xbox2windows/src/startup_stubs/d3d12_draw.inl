// Experimental (docs/startup-runtime.md): draws through translated pipelines.
// Included inside d3d12_xs_device.cpp's anonymous namespace, after the Pass helpers.
//
// A machine-code pipeline is looked up by the hash of its two code blobs and its root signature in
// X2W_SHADER_CACHE: <key>.txt (manifest), <key>.vs.cso and <key>.ps.cso, produced offline by
// out/gamerun/gfx2hlsl.py. A miss writes req_<key>.{a,b,root} there for the next offline pass.
// The translated shaders use their own root signature: [0] 32-bit constants ("entry" values such
// as the base vertex), an optional SRV table and an optional sampler table. Each draw copies what the title bound (vertex streams,
// buffers named by the hardware descriptors in its tables, textures behind view tokens) into an
// upload ring / a private descriptor heap.

#include "startup_stubs/typed_uav_load.h"
#include "startup_stubs/input_view_token.h"

static_assert(D3D12_SRV_DIMENSION_BUFFER == 1, "input view token facts use 1 for a buffer SRV");
static_assert(static_cast<unsigned>(Placement::none) == 0, "input view token facts use 0 for no placement");
static_assert(static_cast<unsigned>(Placement::aliased_buffer) == 1, "input view token facts use 1 for an aliased buffer");
static_assert(static_cast<unsigned>(Placement::copied_buffer) == 2, "input view token facts use 2 for a copied buffer");

// A pixel-stage image store (#1996 item F, #2742): tools/startup/gfx2hlsl.py writes 'uav N tex2d|tex2da table P O'
// for the RWTexture2D<float4> or RWTexture2DArray<float4> at u<N>, whose descriptor is at byte O of the title's
// root table P. The native compiler also emits raw table views; a view qualifier or a 'channels' field, as in the compute line, is refused.
// A trailing 'typedload' means the binding must also support a typed UAV load. The translator does not emit it
// for a component store, which does not read the texel.
struct PixelUav {
    unsigned index = 0, parameter = 0, offset = 0;
    bool array = false;
    bool raw = false;
    bool needs_typed_load = false;
};
constexpr unsigned pixel_uav_limit = 8;

// Returns nullptr and fills out, or the reason the line is refused.
const char* read_pixel_uav_line(const std::string& line, PixelUav& out)
{
    std::vector<std::string> w;
    for (std::size_t at = line.find_first_not_of(' '); at != std::string::npos; at = line.find_first_not_of(' ', at)) {
        const std::size_t end = line.find(' ', at);
        w.push_back(line.substr(at, end == std::string::npos ? std::string::npos : end - at));
        at = end == std::string::npos ? line.size() : end;
    }
    const auto number = [](const std::string& text, unsigned& value) {
        if (text.empty() || text.size() > 9 || text.find_first_not_of("0123456789") != std::string::npos) return false;
        value = static_cast<unsigned>(std::strtoul(text.c_str(), nullptr, 10));
        return true;
    };
    if (w.size() < 2 || w[0] != "uav" || !number(w[1], out.index)) return "malformed view index";
    if (w.size() < 3) return "missing view kind";
    if (w[2] == "table") return "legacy untyped buffer view is not bound";
    if (w[2] != "tex2d" && w[2] != "tex2da" && w[2] != "raw") return "only tex2d, tex2da and raw views are bound";
    out.array = w[2] == "tex2da";
    out.raw = w[2] == "raw";
    if (w.size() > 3 && (w[3] == "float" || w[3] == "uint" || w[3] == "sint")) return "a view qualifier is not read for pixel stores";
    if (w.size() < 4 || w[3] != "table") return "view source is not a table";
    if (w.size() < 6) return "missing table parameter or offset";
    if (w.size() > 7 || (w.size() == 7 && w[6] != "typedload")) return "unexpected field after the table offset";
    if (!number(w[4], out.parameter) || out.parameter >= 16) return "table parameter out of range";
    if (!number(w[5], out.offset)) return "malformed table offset";
    out.needs_typed_load = w.size() == 7;
    if (out.raw && (out.needs_typed_load || out.offset % 32)) return "raw view requires an aligned table record without typedload";
    return nullptr;
}

// Formats a RWTexture2D<float4> store converts to: float, UNORM and SNORM colour formats.
bool float_uav_format(DXGI_FORMAT format)
{
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32_FLOAT: case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R16G16B16A16_SNORM: case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R11G11B10_FLOAT: case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16_SNORM: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R16_SNORM: case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8_SNORM: case DXGI_FORMAT_A8_UNORM: case DXGI_FORMAT_B5G6R5_UNORM: case DXGI_FORMAT_B5G5R5A1_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B4G4R4A4_UNORM:
        return true;
    default:
        return false;
    }
}

bool integer_uav_format(DXGI_FORMAT format)
{
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_UINT: case DXGI_FORMAT_R32G32B32A32_SINT: case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT: case DXGI_FORMAT_R16G16B16A16_UINT: case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_UINT: case DXGI_FORMAT_R32G32_SINT: case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT: case DXGI_FORMAT_R8G8B8A8_SINT: case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16_SINT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT: case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8_SINT: case DXGI_FORMAT_R16_UINT: case DXGI_FORMAT_R16_SINT: case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8_SINT:
        return true;
    default:
        return false;
    }
}

bool srgb_uav_format(DXGI_FORMAT format)
{
    return format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || format == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
           format == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
}

// The view of mip 0 of a 2D or 2D-array texture for a pixel UAV. resource is the desktop description, title_view
// the title's own view (nullptr when it passed none) with console format values already mapped, and array is true
// for a manifest 'tex2da' view. Returns nullptr and fills out, or the reason the binding is refused.
const char* pixel_uav_view(ID3D12Device* device, const D3D12_RESOURCE_DESC& resource,
                           const D3D12_UNORDERED_ACCESS_VIEW_DESC* title_view, bool array,
                           D3D12_UNORDERED_ACCESS_VIEW_DESC& out, bool needs_typed_load = false)
{
    if (resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) return "resource is not a 2D texture";
    if (!array && resource.DepthOrArraySize != 1) return "resource is a texture array";
    if (resource.SampleDesc.Count != 1) return "resource is multisampled";
    if (!(resource.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) return "resource lacks ALLOW_UNORDERED_ACCESS";
    DXGI_FORMAT format = resource.Format;
    if (array) {
        if (!title_view || title_view->ViewDimension != D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
            return "view is not a 2D array texture view";
        const auto& a = title_view->Texture2DArray;
        if (a.MipSlice != 0) return "view names a mip other than 0";
        if (a.PlaneSlice != 0) return "view names a plane other than 0";
        if (a.FirstArraySlice >= resource.DepthOrArraySize || !a.ArraySize ||
            a.ArraySize > resource.DepthOrArraySize - a.FirstArraySlice)
            return "array view slice range is outside the resource";
        if (title_view->Format != DXGI_FORMAT_UNKNOWN) format = title_view->Format;
    } else if (title_view) {
        if (title_view->ViewDimension != D3D12_UAV_DIMENSION_TEXTURE2D) return "view is not a 2D texture view";
        if (title_view->Texture2D.MipSlice != 0) return "view names a mip other than 0";
        if (title_view->Texture2D.PlaneSlice != 0) return "view names a plane other than 0";
        if (title_view->Format != DXGI_FORMAT_UNKNOWN) format = title_view->Format;
    }
    if (integer_uav_format(format)) return "integer format for a float view";
    if (srgb_uav_format(format)) return "sRGB format";
    if (!float_uav_format(format)) return "format is not a float colour format";
    D3D12_FEATURE_DATA_FORMAT_SUPPORT support{format};
    if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof(support))) ||
        !(support.Support2 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE))
        return "format has no typed UAV store on this device";
    // Before the view is filled, and therefore before the draw. A component store does not set
    // needs_typed_load: it never reads the texel. A binding that does is refused when this device
    // cannot load the format.
    if (needs_typed_load) {
        D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
        const bool additional = SUCCEEDED(device->CheckFeatureSupport(
                                    D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof(options))) &&
                                options.TypedUAVLoadAdditionalFormats;
        if (const char* load = typed_uav_load_refusal(format, support.Support2, additional))
            return load;
    }
    out = {};
    out.Format = format;
    if (array) {
        out.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        out.Texture2DArray = title_view->Texture2DArray;
    } else {
        out.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    }
    return nullptr;
}

struct Translation {
    // kind 0 buffer, 1 2D texture, 2 2D array, 3 3D texture, 4 1D texture, 5 cube.
    // source 0 table (param a, byte b), 1 vertex stream a, 2 root parameter a.
    struct Srv {
        int kind, source, a, b;
        UINT expected_stride{};
        std::optional<UINT> physical_span; // Required CBV bytes, or zero for a texture SRV.
    };
    enum UdKind { rect, base_vertex, start_instance, root_constant, stride, mrt_bits, d16_unorm16, desc_word3 };
    struct Ud { int kind, a, b; };
    int state = 0;                           // 1 ready, 2 unavailable
#ifdef X2W_NATIVE_SHADERS
    bool native_graphics_attempted = false;
    std::string native_refusal;              // why try_native_graphics last refused this key (X2W_PIPELINE_COLOUR log)
#endif
    x2w_startup::ManifestRetry manifest_retry;  // Only an absent manifest can become ready on a later draw.
    std::vector<Srv> srvs;
    bool physical_tables = false;
    std::vector<PixelUav> uavs;              // manifest 'uav N tex2d table P O' (#1996 F): u0.. after the SRVs
    std::vector<Ud> uds;
    std::vector<D3D12_INPUT_ELEMENT_DESC> fixed_stream;
    x2w_startup::TranslatedSamplers samplers;
    x2w_startup::ExportWriteMasks write_masks;  // manifest 'wmask': channels each export leaves unwritten (#1674)
    x2w_startup::D16ImageSrvs d16_srvs;         // manifest 'd16srv': texture views that must match proven D16 formats (#2023)
    ID3DBlob* vs = nullptr;
    ID3DBlob* ps = nullptr;
    ID3D12RootSignature* root = nullptr;
    std::optional<bool> independent_indirect_entry;
    std::optional<bool> indexed_indirect_entry;
    bool indexed_rect_geometry_attempted = false;
    std::string fixed_rectangle_ir;
    bool fixed_rectangle_on_disk = false;
    x2w_startup::ComPtr<ID3DBlob> indexed_rect_geometry;
    int indirect_base_word = -1;
    x2w_startup::ComPtr<ID3D12CommandSignature> indexed_signature;
    std::unordered_map<u64, ID3D12PipelineState*> pipelines;  // by target formats
    std::vector<x2w_startup::PsoRecipe> pso_recipes;  // opt-in X2W_PSO_RECIPE_DIR records for this key
    u64 key = 0;
    bool native_candidate = false;  // shaders and manifest were prepared in-process; a published disk pair may also exist
    bool candidate_pipeline_failed = false;     // the native candidate's PSO failed; only the published pair can draw
    x2w_startup::ManifestRetry candidate_retry;  // when to look again for that published pair
    u64 revision = 0;               // bumped when a disk pair replaces the native shaders, invalidating created PSOs
    std::string rtv_request;        // the RTV variant text this translation was prepared for, else empty
    LONG logged_draws = 0, logged_bindings = 0, logged_large = 0;  // diagnostics budget per translation
};

// Per title pipeline: its translation and the blend state found in its state block (if any).
struct BoundPipeline {
    Translation* translation = nullptr;
    const std::vector<RootParameter>* guest_root = nullptr;
    bool has_blend = false;
    D3D12_BLEND_DESC blend{};
    bool has_depth_stencil = false;
    D3D12_DEPTH_STENCIL_DESC depth_stencil{};
    bool depth_from_registers = false;  // X2W_DEPTH_STATE: depth_stencil was decoded from state block A (slot 57)
    bool has_stencil_ref = false;       // ... and its stencil test is on: stencil_ref goes on the list with each draw
    std::uint8_t stencil_ref = 0;
    bool has_rasterizer = false;
    D3D12_RASTERIZER_DESC rasterizer{};
    DXGI_FORMAT dsv_format = DXGI_FORMAT_UNKNOWN;
    std::unordered_map<u64, ID3D12PipelineState*> pipelines;  // by target formats
    std::unordered_set<u64> pso_recipe_targets_tried;  // target/dsv signatures already replayed
};

// Looks for a desktop-layout D3D12_BLEND_DESC inside a state block: two flags, then eight render
// target entries whose fields are all inside their enumerations.
bool find_blend(const std::vector<unsigned char>& block, D3D12_BLEND_DESC* out, std::size_t* where)
{
    for (std::size_t at = 0; at + sizeof(D3D12_BLEND_DESC) <= block.size(); at += 4) {
        D3D12_BLEND_DESC d;
        std::memcpy(&d, block.data() + at, sizeof(d));
        bool ok = (d.AlphaToCoverageEnable == 0 || d.AlphaToCoverageEnable == 1) && (d.IndependentBlendEnable == 0 || d.IndependentBlendEnable == 1);
        for (int i = 0; ok && i < 8; ++i) {
            const auto& t = d.RenderTarget[i];
            ok = (t.BlendEnable == 0 || t.BlendEnable == 1) && (t.LogicOpEnable == 0 || t.LogicOpEnable == 1) && t.SrcBlend >= 1 &&
                 t.SrcBlend <= 19 && t.DestBlend >= 1 && t.DestBlend <= 19 && t.BlendOp >= 1 && t.BlendOp <= 5 && t.SrcBlendAlpha >= 1 &&
                 t.SrcBlendAlpha <= 19 && t.DestBlendAlpha >= 1 && t.DestBlendAlpha <= 19 && t.BlendOpAlpha >= 1 && t.BlendOpAlpha <= 5 &&
                 static_cast<unsigned>(t.LogicOp) <= 15 && t.RenderTargetWriteMask <= 15;
        }
        if (ok) {
            *out = d;
            *where = at;
            return true;
        }
    }
    return false;
}

SRWLOCK draw_lock = SRWLOCK_INIT;
std::unordered_map<const Wrapper*, BoundPipeline*>& translation_by_pipeline() { static std::unordered_map<const Wrapper*, BoundPipeline*> m; return m; }
std::unordered_map<u64, Translation*>& translation_by_key() { static std::unordered_map<u64, Translation*> m; return m; }
LONG translated_draws, untranslated_draws, translation_ready, translation_missing, null_bindings;
LONG formatted_draws_refused;  // draws whose formatted buffer load had no resolved descriptor word 3 (also untranslated)
LONG null_by_cause[x2w_local::null_cause_count];  // null_bindings split by cause; the parts add up to it
LONG pso_recipes_loaded, pso_recipes_precreated, pso_recipe_mismatches, pso_recipe_fallbacks;

void count_null_binding(x2w_local::NullCause cause)
{
    if (cause == x2w_local::NullCause::none) return;
    InterlockedIncrement(&null_bindings);
    InterlockedIncrement(&null_by_cause[static_cast<int>(cause)]);
}
LONG frame_number;

u64 fnv_bytes(const void* data, std::size_t bytes, u64 hash = 1469598103934665603ull)
{
    for (std::size_t i = 0; i < bytes; ++i) hash = (hash ^ static_cast<const unsigned char*>(data)[i]) * 1099511628211ull;
    return hash;
}

bool cache_path(wchar_t* out, const wchar_t* prefix, u64 key, const wchar_t* extension, bool require_fit = false)
{
    wchar_t dir[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(L"X2W_SHADER_CACHE", dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return false;
    const int written = swprintf(out, MAX_PATH, L"%s\\%s%016llx%s", dir, prefix, key, extension);
    return !require_fit || (written > 0 && written < MAX_PATH);
}

// X2W_SHADER_CACHE's top-level names (src/startup_stubs/cache_index.h). The first use starts the change feed, whose
// thread then lists the directory. The index is never destroyed: the feed thread reads until the process exits.
x2w_startup::CacheDirectoryIndex& cache_index()
{
    static x2w_startup::CacheDirectoryIndex& index = []() -> x2w_startup::CacheDirectoryIndex& {
        auto* made = new x2w_startup::CacheDirectoryIndex;
        wchar_t dir[MAX_PATH];
        const DWORD n = GetEnvironmentVariableW(L"X2W_SHADER_CACHE", dir, MAX_PATH);
        if (n && n < MAX_PATH) made->watch(dir);
        return *made;
    }();
    return index;
}

const char* cache_feed_state_name(LONG state)
{
    static const char* const names[] = {"off", "starting", "reading", "failed", "dropped a batch", "stopped"};
    return state >= 0 && state < static_cast<LONG>(std::size(names)) ? names[state] : "?";
}

// The listing's one log line, once it is finished, from whichever lookup sees that first.
void log_cache_listing(const x2w_startup::CacheDirectoryIndex& index)
{
    static LONG logged;
    if (!index.listing_finished() || InterlockedCompareExchange(&logged, 1, 0)) return;
    if (index.ready())
        log("x2w-draw cache index: %zu names in %llu ms; change feed %s%s", index.names(), index.listing_ms(),
            cache_feed_state_name(index.feed_state()),
            index.listed_while_reading() ? "" : " (not reading when the listing began: translator files use the disk)");
    else
        log("x2w-draw cache index: listing failed with error %lu after %llu ms; lookups use the disk",
            static_cast<unsigned long>(index.listing_error()), index.listing_ms());
}

// Whether the file cache_path would name exists, by the listing: absent needs no file-system call, and unknown
// (no usable listing) means look on disk.
x2w_startup::CacheLookup cache_lookup(const wchar_t* prefix, u64 key, const wchar_t* extension)
{
    wchar_t dir[MAX_PATH], name[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(L"X2W_SHADER_CACHE", dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return x2w_startup::CacheLookup::unknown;
    swprintf(name, MAX_PATH, L"%s%016llx%s", prefix, key, extension);
    auto& index = cache_index();
    const auto result = index.lookup(dir, name);
    log_cache_listing(index);
    return result;
}

// The existence probes of the draw and Dispatch paths that the index answers (cache_absent). The request parts and
// the compute request marker are req_ names, which only runtimes write; the rest are the translator's files. The
// compute retry count is of manifest retries repeated without I/O (cache_key_changed) or looked for on disk.
enum CacheProbe { probe_request_part, probe_base_manifest, probe_graphics_manifest, probe_compute_manifest,
                  probe_compute_hlsl, probe_compute_marker, probe_compute_retry, cache_probe_count };
volatile LONG cache_probes_skipped[cache_probe_count], cache_probes_on_disk[cache_probe_count];

// Every 10 s while the probes run (so also after presents stop): each probe's skipped and on-disk counts, and how
// the change feed keeps the index current for files that appear after the listing.
void report_cache_probes(const x2w_startup::CacheDirectoryIndex& index)
{
    static volatile LONG64 next_report;
    static volatile LONG64 reported_total;
    const auto now = static_cast<LONG64>(GetTickCount64());
    const LONG64 due = InterlockedCompareExchange64(&next_report, 0, 0);
    if (now < due || InterlockedCompareExchange64(&next_report, now + 10000, due) != due) return;
    LONG64 total = 0;
    LONG skipped[cache_probe_count], on_disk[cache_probe_count];
    for (int i = 0; i < cache_probe_count; ++i) {
        skipped[i] = InterlockedCompareExchange(&cache_probes_skipped[i], 0, 0);
        on_disk[i] = InterlockedCompareExchange(&cache_probes_on_disk[i], 0, 0);
        total += skipped[i] + on_disk[i];
    }
    if (InterlockedExchange64(&reported_total, total) == total) return;
    log("x2w-draw cache probes (skipped as absent/on disk): request part %ld/%ld, slot 57 base manifest %ld/%ld, "
        "graphics manifest %ld/%ld, compute manifest %ld/%ld, compute .cs.hlsl %ld/%ld, compute marker %ld/%ld, "
        "compute retry unchanged %ld/%ld; "
        "change feed %s (error %lu), %lld records, %lld names added, %lld lookups found a name added after the listing; "
        "%ld contradictions",
        skipped[0], on_disk[0], skipped[1], on_disk[1], skipped[2], on_disk[2], skipped[3], on_disk[3], skipped[4],
        on_disk[4], skipped[5], on_disk[5], skipped[6], on_disk[6], cache_feed_state_name(index.feed_state()),
        static_cast<unsigned long>(index.feed_error()), static_cast<long long>(index.feed_records()),
        static_cast<long long>(index.feed_added()), static_cast<long long>(index.later_present()),
        index.contradictions());
}

// Whether the index says <prefix><key><extension> is absent from X2W_SHADER_CACHE, so that the caller skips its
// file-system call and takes its missing-file path. fresh is for a name the translator writes: absent then also
// needs the change feed (CacheDirectoryIndex::peek). present and unknown leave the probe to the disk. Never lists
// or waits for the listing, so a caller holding draw_lock does not wait for it.
bool cache_absent(CacheProbe probe, const wchar_t* prefix, u64 key, const wchar_t* extension, bool fresh)
{
    wchar_t dir[MAX_PATH], name[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(L"X2W_SHADER_CACHE", dir, MAX_PATH);
    auto& index = cache_index();
    bool absent = false;
    if (n && n < MAX_PATH) {
        swprintf(name, MAX_PATH, L"%s%016llx%s", prefix, key, extension);
        absent = index.peek(dir, name, fresh) == x2w_startup::CacheLookup::absent;
    }
    InterlockedIncrement(absent ? &cache_probes_skipped[probe] : &cache_probes_on_disk[probe]);
    log_cache_listing(index);
    report_cache_probes(index);
    return absent;
}

// The change mark a retry takes before it looks on disk (CacheDirectoryIndex::change_mark); 0 when the feed cannot
// say. retry counts it as a compute retry that went to disk.
u64 cache_change_mark(bool retry)
{
    auto& index = cache_index();
    if (retry) {
        InterlockedIncrement(&cache_probes_on_disk[probe_compute_retry]);
        report_cache_probes(index);
    }
    return index.change_mark();
}

// Whether any <key>.* name may have changed since mark; false lets a retry repeat its miss without I/O.
bool cache_key_changed(u64 key, u64 mark)
{
    auto& index = cache_index();
    const bool changed = index.key_changed(key, mark);
    if (!changed) InterlockedIncrement(&cache_probes_skipped[probe_compute_retry]);
    report_cache_probes(index);
    return changed;
}

// A request part this process published (publish_shader_request), for the index.
void note_cache_write(const wchar_t* prefix, u64 key, const wchar_t* extension)
{
    wchar_t name[MAX_PATH];
    swprintf(name, MAX_PATH, L"%s%016llx%s", prefix, key, extension);
    cache_index().add(name);
}

bool read_text(const wchar_t* path, std::string& out)
{
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    char buffer[8192];
    DWORD got = 0;
    while (ReadFile(file, buffer, sizeof(buffer), &got, nullptr) && got) out.append(buffer, got);
    CloseHandle(file);
    return true;
}

bool pso_recipe_path(wchar_t* out, u64 translation_key)
{
    wchar_t dir[MAX_PATH];
    const DWORD saved = GetLastError();
    const DWORD length = GetEnvironmentVariableW(L"X2W_PSO_RECIPE_DIR", dir, MAX_PATH);
    SetLastError(saved);
    if (!length || length >= MAX_PATH) return false;
    const wchar_t separator = dir[length - 1] == L'\\' || dir[length - 1] == L'/' ? L'\0' : L'\\';
    const int written = separator
        ? swprintf(out, MAX_PATH, L"%s\\pso_%016llx.txt", dir, static_cast<unsigned long long>(translation_key))
        : swprintf(out, MAX_PATH, L"%spso_%016llx.txt", dir, static_cast<unsigned long long>(translation_key));
    return written > 0 && written < MAX_PATH;
}

bool read_pso_recipe_text(const wchar_t* path, std::string& out, bool& too_large)
{
    too_large = false;
    // Deny writers for the whole read: a concurrent append holds the file exclusively, and this
    // reader either sees the previous complete file or no file at all.
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file, &size) || size.QuadPart < 0 || size.QuadPart > static_cast<LONGLONG>(x2w_startup::pso_recipe_file_limit)) {
        too_large = true;
        CloseHandle(file);
        return false;
    }
    out.resize(static_cast<std::size_t>(size.QuadPart));
    std::size_t done = 0;
    while (done < out.size()) {
        DWORD got = 0;
        const DWORD wanted = static_cast<DWORD>(std::min<std::size_t>(out.size() - done, 1u << 20));
        if (!ReadFile(file, out.data() + done, wanted, &got, nullptr) || !got) break;
        done += got;
    }
    CloseHandle(file);
    if (done != out.size()) out.clear();
    return done == size.QuadPart;
}

// Called once a translation is ready. A missing directory or file is not an error; the runtime then
// follows the unchanged creation path.
void load_pso_recipes(Translation& tr)
{
    wchar_t path[MAX_PATH];
    if (!pso_recipe_path(path, tr.key)) return;
    std::string text;
    bool too_large = false;
    if (!read_pso_recipe_text(path, text, too_large)) {
        if (too_large) {
            InterlockedIncrement(&pso_recipe_mismatches);
            static LONG logged;
            if (first_calls(logged, 16)) log("x2w-draw pso recipe file for %016llx is above the size limit; ignored", tr.key);
        }
        return;
    }
    auto parsed = x2w_startup::parse_pso_recipe_file(text);
    unsigned rejected = parsed.rejected;
    parsed.recipes.erase(std::remove_if(parsed.recipes.begin(), parsed.recipes.end(), [&](const x2w_startup::PsoRecipe& recipe) {
        if (recipe.translation_key == tr.key) return false;
        ++rejected;
        return true;
    }), parsed.recipes.end());
    if (rejected) InterlockedAdd(&pso_recipe_mismatches, static_cast<LONG>(rejected));
    if (!parsed.recipes.empty()) {
        const std::size_t count = parsed.recipes.size();
        InterlockedAdd(&pso_recipes_loaded, static_cast<LONG>(std::min<std::size_t>(count, LONG_MAX)));
        tr.pso_recipes = std::move(parsed.recipes);
    }
    if (rejected || !tr.pso_recipes.empty()) {
        log("x2w-draw pso recipes %016llx: %zu loaded, %u rejected%s%s", tr.key, tr.pso_recipes.size(), rejected,
            parsed.error.empty() ? "" : "; first error: ", parsed.error.c_str());
    }
}

bool append_pso_recipe(const wchar_t* path, const x2w_startup::PsoRecipe& recipe)
{
    const std::string record = x2w_startup::serialize_pso_recipe(recipe);
    if (record.size() > x2w_startup::pso_recipe_file_limit) return false;
    // One writer owns the file for the whole count/size check and append. A second process that
    // reaches this path at the same time fails to open it and keeps the PSO it already created;
    // that draw simply does not add a record. Readers also deny writers, so neither side observes
    // a half-written record.
    HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER size{};
    bool ok = GetFileSizeEx(file, &size) && size.QuadPart >= 0 &&
              static_cast<std::uint64_t>(size.QuadPart) <= x2w_startup::pso_recipe_file_limit;
    std::string existing;
    if (ok) {
        existing.resize(static_cast<std::size_t>(size.QuadPart));
        LARGE_INTEGER begin{};
        ok = SetFilePointerEx(file, begin, nullptr, FILE_BEGIN) != 0;
        std::size_t read = 0;
        while (ok && read < existing.size()) {
            DWORD got = 0;
            const DWORD wanted = static_cast<DWORD>(std::min<std::size_t>(existing.size() - read, 1u << 20));
            ok = ReadFile(file, existing.data() + read, wanted, &got, nullptr) != 0 && got != 0;
            read += got;
        }
        ok = ok && read == existing.size();
    }
    ok = ok && x2w_startup::pso_recipe_append_allowed(existing, record);
    LARGE_INTEGER at{};
    at.QuadPart = size.QuadPart;
    if (ok) ok = SetFilePointerEx(file, at, nullptr, FILE_BEGIN) != 0;
    std::size_t done = 0;
    while (ok && done < record.size()) {
        DWORD written = 0;
        const DWORD wanted = static_cast<DWORD>(std::min<std::size_t>(record.size() - done, 1u << 20));
        ok = WriteFile(file, record.data() + done, wanted, &written, nullptr) != 0 && written == wanted;
        done += written;
    }
    CloseHandle(file);
    return ok && done == record.size();
}

// The revisions every request key starts with. tools/startup/gfx2hlsl.py hashes the same bytes, without a
// trailing NUL (pipeline_key, compute_key, mesh57_key); a change of either side makes every cached request a miss.
namespace shader_cache {
constexpr char revision[] = "x2w-startup-shader-29";
constexpr char compute_revision[] = "x2w-startup-shader-29cs";  // tools/startup/gfx2hlsl.py compute_key
constexpr char mesh57_revision[] = "x2w-startup-mesh-57-5";
}  // namespace shader_cache

// Once per process, before its first request: <X2W_SHADER_CACHE>\revision.txt names this runtime's revisions, so
// that the launchers (tools/startup/shader_cache_revision.py) can warn before they start a translator of another
// revision. A file that already says the same is left as it is.
void write_cache_revision()
{
    static LONG written;
    if (InterlockedCompareExchange(&written, 1, 0)) return;
    wchar_t dir[MAX_PATH], path[MAX_PATH], temporary[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(L"X2W_SHADER_CACHE", dir, MAX_PATH);
    if (!n || n >= MAX_PATH) return;
    swprintf(path, MAX_PATH, L"%s\\revision.txt", dir);
    swprintf(temporary, MAX_PATH, L"%s\\revision.txt.%lu.tmp", dir, GetCurrentProcessId());
    const std::string text = std::string("graphics ") + shader_cache::revision + "\ncompute " + shader_cache::compute_revision +
                             "\nmesh57 " + shader_cache::mesh57_revision + "\n";
    std::string old;
    if (read_text(path, old) && old == text) return;
    HANDLE file = CreateFileW(temporary, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return;
    DWORD done = 0;
    const bool complete = WriteFile(file, text.data(), static_cast<DWORD>(text.size()), &done, nullptr) && done == text.size();
    CloseHandle(file);
    if (!complete || !MoveFileExW(temporary, path, MOVEFILE_REPLACE_EXISTING)) DeleteFileW(temporary);
}

bool publish_request_file(const wchar_t* path, const wchar_t* temporary, const void* data, std::size_t bytes,
                          DWORD move_flags, bool* already_existed = nullptr)
{
    HANDLE file = CreateFileW(temporary, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const bool complete = WriteFile(file, data, static_cast<DWORD>(bytes), &written, nullptr) && written == bytes;
    CloseHandle(file);
    if (complete && MoveFileExW(temporary, path, move_flags)) return true;
    DeleteFileW(temporary);
    const bool exists = !move_flags && GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
    if (already_existed) *already_existed = exists;
    return exists;
}

// Publish each input atomically. The callers write the request's ready marker last.
bool publish_shader_request(u64 key, const wchar_t* ext, const void* data, std::size_t bytes)
{
    wchar_t path[MAX_PATH], temporary[MAX_PATH], suffix[32];
    write_cache_revision();
    if (!cache_path(path, L"req_", key, ext)) return false;
    // Only runtimes write req_ names, so the listing and this process's own writes answer absent (cache_absent).
    const bool absent = cache_absent(probe_request_part, L"req_", key, ext, false);
    if (!absent && GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) return true;
    swprintf(suffix, std::size(suffix), L"%s.%lu.tmp", ext, GetCurrentProcessId());
    if (!cache_path(temporary, L"req_", key, suffix)) return false;
    bool already_existed = false;
    if (!publish_request_file(path, temporary, data, bytes, 0, &already_existed)) return false;
    // Another writer published the part after the listing; the index reported it absent.
    if (already_existed && absent) cache_index().count_contradiction();
    note_cache_write(L"req_", key, ext);
    return true;
}

// Mesh pipeline requests (slot 57 and slot 86) are written on one background thread (request_publisher.h), so a title
// that creates thousands of mesh pipelines does not wait on a probe, a temporary file and a rename per request part,
// one creation at a time. At most mesh_request_publish_limit bytes of copied parts wait; a request past that is
// dropped and counted, and the title asks for it again in a later run. X2W_SYNC_MESH_REQUESTS=1 (negative control)
// writes them on the creating thread, as before.
constexpr std::size_t mesh_request_publish_limit = std::size_t{64} << 20;

bool sync_mesh_requests()
{
    static const bool on = x2w_local::env_on("X2W_SYNC_MESH_REQUESTS");
    return on;
}

bool write_mesh_request_part(void*, u64 key, const wchar_t* extension, const void* data, std::size_t bytes)
{
    return publish_shader_request(key, extension, data, bytes);
}

// The cache directory, read once when the publisher is made, so the unload writer reads no environment variable.
wchar_t mesh_request_dir[MAX_PATH];

// Made on first use and never destroyed: the drain below runs at module unload, after function-local statics are gone.
x2w_startup::RequestPublisher* volatile mesh_request_instance;

x2w_startup::RequestPublisher& mesh_request_publisher()
{
    static auto* publisher = [] {
        const DWORD n = GetEnvironmentVariableW(L"X2W_SHADER_CACHE", mesh_request_dir, MAX_PATH);
        if (!n || n >= MAX_PATH) mesh_request_dir[0] = 0;
        auto* made = new x2w_startup::RequestPublisher(write_mesh_request_part, nullptr, mesh_request_publish_limit);
        mesh_request_instance = made;
        return made;
    }();
    return *publisher;
}

// The unload writer: a temporary file of its own and a rename, without the cache index (whose lock a terminated
// thread may hold) or anything else that locks. A part already on disk is left as it is.
bool write_mesh_request_part_at_exit(void*, u64 key, const wchar_t* extension, const void* data, std::size_t bytes)
{
    if (!mesh_request_dir[0]) return false;
    wchar_t path[MAX_PATH], temporary[MAX_PATH];
    if (swprintf(path, MAX_PATH, L"%s\\req_%016llx%s", mesh_request_dir, key, extension) < 0 ||
        swprintf(temporary, MAX_PATH, L"%s.%lu.exit.tmp", path, GetCurrentProcessId()) < 0)
        return false;
    if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) return true;
    HANDLE file = CreateFileW(temporary, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    const bool complete = WriteFile(file, data, static_cast<DWORD>(bytes), &written, nullptr) && written == bytes;
    CloseHandle(file);
    if (complete && MoveFileExW(temporary, path, 0)) return true;
    DeleteFileW(temporary);
    return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}

// At module unload, write what is still queued, for at most two seconds, so a short run (a fixture) leaves its
// requests on disk. Nothing is made here when no request was queued.
struct MeshRequestDrain {
    ~MeshRequestDrain()
    {
        auto* publisher = mesh_request_instance;
        if (!publisher) return;
        if (x2w_startup::d3d12_process_terminating)
            publisher->drain_at_process_exit(2000, write_mesh_request_part_at_exit);
        else
            publisher->drain(2000, write_mesh_request_part_at_exit);
    }
} mesh_request_drain;

// Publishes the parts of one request in order: queued, or written now under X2W_SYNC_MESH_REQUESTS=1. False when the
// request was dropped (queued) or a part could not be written (sync).
bool publish_mesh_request(u64 key, const x2w_startup::RequestPublisher::Part* parts, std::size_t count)
{
    if (!sync_mesh_requests()) return mesh_request_publisher().enqueue(key, parts, count);
    for (std::size_t i = 0; i < count; ++i)
        if (!publish_shader_request(key, parts[i].extension, parts[i].data, parts[i].bytes)) return false;
    return true;
}

void mesh_request_publisher_line(char (&line)[256])
{
    line[0] = 0;
    auto* publisher = mesh_request_instance;
    if (!publisher) return;
    const auto s = publisher->stats();
    if (!s.queued && !s.dropped) return;
    std::snprintf(line, sizeof(line),
        "x2w-render mesh request publisher: queued %lld repeated %lld written %lld failed %lld dropped %lld pending %zu (%zu KiB, high water %zu KiB)",
        s.queued, s.repeated, s.written, s.failed, s.dropped, s.pending, s.pending_bytes >> 10, s.high_water_bytes >> 10);
}

bool native_shaders_only()
{
    static const bool enabled = [] {
        char value[2]{};
        return GetEnvironmentVariableA("X2W_NATIVE_SHADERS_ONLY", value, sizeof(value)) == 1 && value[0] == '1';
    }();
    return enabled;
}

// count=false: a reload that does not count as a missing translation. use_absent_cache=false: read the disk even
// when the cache index still lists the manifest absent (its change feed may not have seen a pair just published).
void load_translation(Translation& tr, const std::string& rtv_request = {}, std::string manifest = {}, bool count = true,
                      bool use_absent_cache = true)
{
    tr.state = 2;
    if (manifest.empty() && native_shaders_only()) {
        tr.manifest_retry.found();
        return;
    }
    wchar_t path[MAX_PATH];
    const bool provided = !manifest.empty();
    if (!cache_path(path, L"", tr.key, L".txt")) return;
    if (!provided && ((use_absent_cache && cache_absent(probe_graphics_manifest, L"", tr.key, L".txt", true)) ||
                      !read_text(path, manifest))) {
        if (count && !tr.manifest_retry.pending()) {
            InterlockedIncrement(&translation_missing);
            static LONG missing;
            if (rtv_request.empty() && first_calls(missing, 12))
                log("x2w-draw no translation for pipeline %016llx", tr.key);
        }
        tr.manifest_retry.missed(GetTickCount64());
        return;
    }
    // The writer publishes this marker last. A malformed published result stays rejected.
    const bool previously_missing = tr.manifest_retry.pending();
    tr.manifest_retry.found();
    bool matched_rtv = false;
    bool fixed_manifest = false;
    bool physical_manifest = false;
    for (std::size_t at = 0; at < manifest.size();) {
        std::size_t end = manifest.find('\n', at);
        if (end == std::string::npos) end = manifest.size();
        std::string line = manifest.substr(at, end - at);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        at = end + 1;
        int i = 0, x = 0, y = 0;
        char kind[16] = "", source[16] = "";
        if (line.compare(0, 5, "rtv1 ") == 0) {
            if (matched_rtv || line != rtv_request) {
                log("x2w-draw RTV manifest mismatch for %016llx", tr.key);
                return;
            }
            matched_rtv = true;
        } else if (line == "x2w-manifest 3") {
            fixed_manifest = true;
        } else if (line == "x2w-manifest 4") {
            physical_manifest = true;
        } else if (line == "fixedrectgs") {
            if (!fixed_manifest) return;
            tr.fixed_rectangle_on_disk = true;
        } else if (line.compare(0, 8, "fixedvb ") == 0) {
            unsigned offset, format;
            char extra;
            if ((!fixed_manifest && !physical_manifest) ||
                std::sscanf(line.c_str(), "fixedvb %u %u %c", &offset, &format, &extra) != 2 ||
                offset >= 2048 || tr.fixed_stream.size() >= 32 ||
                (format != DXGI_FORMAT_R8_UNORM && format != DXGI_FORMAT_R8G8_UNORM && format != DXGI_FORMAT_R8G8B8A8_UNORM &&
                 format != DXGI_FORMAT_R32G32_UINT && format != DXGI_FORMAT_R32G32B32_UINT &&
                 format != DXGI_FORMAT_R32G32B32A32_UINT && format != DXGI_FORMAT_R8_UINT) ||
                std::any_of(tr.fixed_stream.begin(), tr.fixed_stream.end(), [offset](const auto& e){return e.SemanticIndex == offset;}))
                return;
            tr.fixed_stream.push_back({"X2W_RAW_VERTEX", offset, static_cast<DXGI_FORMAT>(format), 0, offset,
                                       D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0});
            fixed_manifest = true;
        } else if (line.compare(0, 13, "x2w-manifest ") == 0 && line != "x2w-manifest 1" && line != "x2w-manifest 2") {
            // Version 2 adds `uav` lines. Each one is bound (a pixel-stage tex2d store) or refused by name below,
            // so a translation whose stores would be silently skipped is never drawn (#1723).
            log("x2w-draw unsupported manifest version for %016llx", tr.key);
            return;
        } else if (std::sscanf(line.c_str(), "udsrc %d %15s %d %d", &i, source, &x, &y) >= 2) {
            Translation::Ud ud{-1, x, y};
            if (!std::strcmp(source, "rect")) ud.kind = Translation::rect;
            else if (!std::strcmp(source, "basevertex")) ud.kind = Translation::base_vertex;
            else if (!std::strcmp(source, "startinstance")) ud.kind = Translation::start_instance;
            else if (!std::strcmp(source, "rootconst")) ud.kind = Translation::root_constant;
            else if (!std::strcmp(source, "stride")) ud.kind = Translation::stride;
            else if (!std::strcmp(source, "d16unorm16") && x >= 0 && x < 32) ud.kind = Translation::d16_unorm16;
            else if (!std::strcmp(source, "descword3")) ud.kind = Translation::desc_word3;
            else if (!std::strcmp(source, "mrtbits") && !rtv_request.empty()) ud.kind = Translation::mrt_bits;
            if (static_cast<std::size_t>(i) == tr.uds.size() && ud.kind >= 0) tr.uds.push_back(ud);
        } else if (std::sscanf(line.c_str(), "srv %d %15s %15s %d %d", &i, kind, source, &x, &y) >= 4) {
            const int texture_kind = !std::strcmp(kind, "tex2d") ? 1 : !std::strcmp(kind, "tex2da") ? 2 :
                                     !std::strcmp(kind, "tex3d") ? 3 : !std::strcmp(kind, "tex1d") ? 4 :
                                     !std::strcmp(kind, "texcube") ? 5 : 0;
            Translation::Srv srv{texture_kind, !std::strcmp(source, "vb") ? 1 : !std::strcmp(source, "root") ? 2 : 0, x, y};
            if (!std::strcmp(kind, "idxbuf")) {
                char tail;
                if (std::sscanf(line.c_str(), "srv %d idxbuf table %d %d %u %c", &i, &x, &y,
                                &srv.expected_stride, &tail) != 4 || x < 0 || x >= 16 || y < 0 || y % 32 ||
                    !srv.expected_stride || srv.expected_stride % 4 || srv.expected_stride > 2048) return;
            }
            if (static_cast<std::size_t>(i) == tr.srvs.size()) tr.srvs.push_back(srv);
        } else if (line.compare(0, 11, "tablecheck ") == 0) {
            unsigned index, span;
            char extra;
            if (!physical_manifest || std::sscanf(line.c_str(), "tablecheck %u %u %c", &index, &span, &extra) != 2 ||
                index >= tr.srvs.size())
                return;
            auto& srv = tr.srvs[index];
            if (srv.physical_span || srv.source != 0 || srv.a < 0 || srv.a >= 16 || srv.b < 0 || srv.b % 32 ||
                srv.expected_stride || (srv.kind == 0 ? !span || span % 4 || span > (16u << 20) : span || srv.kind > 4))
                return;
            srv.physical_span = span;
            tr.physical_tables = true;
        } else if (line.compare(0, 6, "wmask ") == 0) {
            if (!tr.write_masks.read_manifest_line(line)) {
                log("x2w-draw invalid write mask manifest line for %016llx: %s", tr.key, line.c_str());
                return;
            }
        } else if (line.compare(0, 7, "d16srv ") == 0) {
            if (!tr.d16_srvs.read_manifest_line(line)) {
                log("x2w-draw invalid d16srv manifest line for %016llx: %s", tr.key, line.c_str());
                return;
            }
        } else if (line.compare(0, 4, "uav ") == 0) {
            // A pixel-stage image_store: the view is made at draw time from the title's unordered-access view at
            // that table entry (resolve_pixel_uavs).
            PixelUav uav;
            const char* refusal = read_pixel_uav_line(line, uav);
            if (!refusal && uav.index != tr.uavs.size()) refusal = "view index out of order";
            if (!refusal && tr.uavs.size() >= pixel_uav_limit) refusal = "too many views";
            if (refusal) {
                log("x2w-draw pipeline %016llx uav line refused (%s): %s; translation not used", tr.key, refusal, line.c_str());
                return;
            }
            tr.uavs.push_back(uav);
        } else if (!tr.samplers.read_manifest_line(line.c_str())) {
            log("x2w-draw invalid sampler heap manifest for %016llx", tr.key);
            return;
        }
    }
    if (fixed_manifest != !tr.fixed_stream.empty() || physical_manifest != tr.physical_tables) return;
    if (matched_rtv != !rtv_request.empty()) {
        log("x2w-draw RTV manifest missing for %016llx", tr.key);
        return;
    }
    if (tr.uds.empty() || tr.uds.size() > 32 || tr.srvs.size() > 32 || !tr.d16_srvs.valid_for_srvs(tr.srvs)) return;
    for (const Translation::Ud& ud : tr.uds) {
        if (ud.kind == Translation::d16_unorm16 &&
            (ud.a < 0 || static_cast<std::size_t>(ud.a) >= tr.srvs.size() || !tr.d16_srvs.requires_exact(static_cast<unsigned>(ud.a))))
            return;
    }
    if (!provided && (!cache_path(path, L"", tr.key, L".vs.cso") || FAILED(D3DReadFileToBlob(path, &tr.vs)))) return;
    if (!provided && (!cache_path(path, L"", tr.key, L".ps.cso") || FAILED(D3DReadFileToBlob(path, &tr.ps)))) return;
    const HRESULT hr = provided && x2w_local::env_on("X2W_TEST_NATIVE_GRAPHICS_ROOT_FAILURE") ? E_FAIL :
        x2w_startup::create_translated_root(device_of(the_device), static_cast<UINT>(tr.uds.size()),
        static_cast<UINT>(tr.srvs.size()), tr.samplers, &tr.root, static_cast<UINT>(tr.uavs.size()), fixed_manifest);
    if (FAILED(hr)) {
        log("x2w-draw root signature for %016llx failed 0x%08lx", tr.key, static_cast<unsigned long>(hr));
        return;
    }
    tr.state = 1;
    load_pso_recipes(tr);
    if (count && previously_missing) InterlockedDecrement(&translation_missing);
    if (count) InterlockedIncrement(&translation_ready);
    log("x2w-draw pipeline %016llx translated: %zu entry values, %zu resources, %zu writable views, %zu static samplers, sampler_heap=%u",
        tr.key, tr.uds.size(), tr.srvs.size(), tr.uavs.size(), tr.samplers.statics.size(), tr.samplers.heap ? 1u : 0u);
}

#ifdef X2W_NATIVE_SHADERS
static bool try_native_graphics(Translation& tr, bool variant = false)
{
    wchar_t sdk[MAX_PATH], path[MAX_PATH];
    const auto length = GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", sdk, MAX_PATH);
    if (!length || length >= MAX_PATH) return false;
    NativeShaderTimer native_work(native_graphics_totals);
    if (!cache_path(path, L"req_", tr.key, variant ? L".rtv" : L".a")) return false;
    try {
        const auto request = x2w::read_graphics_request(path);
        const auto cache = std::filesystem::path(path).parent_path();
        bool frontend_hit = false;
        const auto pair = x2w::prepare_direct_graphics(request.a, request.b, cache, frontend_hit,
            request.root, request.input_layout, request.pixel_entry, true, request.rtv_formats);
        auto manifest = x2w::format_graphics_runtime_manifest(pair, request.rtv_request);
        if (!manifest) throw std::runtime_error("unsupported graphics binding layout");
        auto compiler = x2w::ShaderDxilCompiler::runtime_worker(sdk);
        auto stage = [&](const std::string& ir, const wchar_t* profile, bool& hit) {
            const auto output = compile_native_shader(native_graphics_totals, compiler, ir, profile, cache);
            hit = output.cache_hit;
            x2w_startup::ComPtr<ID3DBlob> blob;
            if (FAILED(D3DCreateBlob(output.dxil.size(), &blob))) throw std::bad_alloc();
            std::memcpy(blob->GetBufferPointer(), output.dxil.data(), output.dxil.size());
            return blob;
        };
        bool vs_hit, ps_hit;
        auto vs = stage(pair.vertex.dxil_ir, L"vs_6_6", vs_hit);
        auto ps = stage(pair.pixel.dxil_ir, L"ps_6_6", ps_hit);
        Translation candidate;
        candidate.key = tr.key;
        candidate.rtv_request = request.rtv_request;
        candidate.manifest_retry = tr.manifest_retry;
        candidate.native_graphics_attempted = true;
        if (!pair.input_layout.empty()) {
            try { candidate.fixed_rectangle_ir = x2w::native_rectangle_geometry(pair.vertex.outputs, pair.pixel.inputs); }
            catch (const x2w::UnsupportedComputeShader&) {} // Triangle lists and strips still use the original pair.
        }
        candidate.vs = vs.Get();
        candidate.ps = ps.Get();
        if (x2w_local::env_on("X2W_TEST_NATIVE_GRAPHICS_MANIFEST_FAILURE"))
            manifest->append("\nx2w-manifest 999\n");
        load_translation(candidate, request.rtv_request, std::move(*manifest));
        if (candidate.state != 1) {
            if (candidate.root) candidate.root->Release();
            throw std::runtime_error("native graphics manifest or root signature refused");
        }
        candidate.vs = vs.Detach();
        candidate.ps = ps.Detach();
        candidate.native_candidate = true;
        tr = std::move(candidate);
        log("x2w-draw native graphics %016llx ready=%u cache(frontend,vs,ps)=%u,%u,%u",
            tr.key, tr.state == 1, frontend_hit, vs_hit, ps_hit);
        return true;
    } catch (const std::exception& error) {
        log("x2w-draw native graphics %016llx refused: %s", tr.key, error.what());
        tr.native_refusal = error.what();
        return false;
    }
}
#endif

// draw_lock held. Both pipeline forms use the same request writer and shader cache.
Translation* cached_translation(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes,
                                const std::vector<unsigned char>& root_blob, const std::string& layout = {},
                                const std::string& slot57_entry = {})
{
    // Keep pre-fix desktop bytecode and manifests out of this ABI's cache (shader_cache::revision).
    const u64 seed = fnv_bytes(shader_cache::revision, sizeof(shader_cache::revision) - 1);
    u64 key = fnv_bytes(root_blob.data(), root_blob.size(), fnv_bytes(b, b_bytes, fnv_bytes(a, a_bytes, seed)));
    // A stream's input layout (stream_input_layout) feeds the vertex fetch, so it is part of the key.
    if (!layout.empty()) key = fnv_bytes(layout.data(), layout.size(), key);
    std::string pixel_entry = slot57_entry;
    if (!pixel_entry.empty()) {
        // #3385: with X2W_NATIVE_SHADERS set, the fixed pixel entry used to join every slot 57 key, so a
        // translation already cached under the plain key never hit and the Python fallback refused the
        // suffixed request (it never read .ps57in). Reuse the cached plain-key translation when one is
        // already published: the pipeline already ran with it, and the native path can still try the plain
        // request. Only a cold pipeline keeps the entry in its key. In native-shaders-only mode .txt
        // manifests are ignored, so a leftover Python manifest must not strip the entry from the request
        // the native path receives: the reuse is skipped there and the entry stays in the key.
        // A plain-key manifest the cache index lists as absent cannot be reused (cache_absent), so that pipeline
        // is cold and keeps the entry without the disk probe below.
        wchar_t base_path[MAX_PATH];
        if (!native_shaders_only() && cache_path(base_path, L"", key, L".txt") &&
            cache_absent(probe_base_manifest, L"", key, L".txt", true)) {
            key = fnv_bytes(pixel_entry.data(), pixel_entry.size(), key);
        } else {
            const bool base_cached = !native_shaders_only() && cache_path(base_path, L"", key, L".txt") &&
                GetFileAttributesW(base_path) != INVALID_FILE_ATTRIBUTES;
            if (base_cached) pixel_entry.clear();
            else key = fnv_bytes(pixel_entry.data(), pixel_entry.size(), key);
        }
    }
    auto& entry = translation_by_key()[key];
    if (!entry) {
        entry = new Translation;
        entry->key = key;
        // A legacy cache hit still needs source blobs for late RTV specialization.
        if (publish_shader_request(key, L".b", b, b_bytes) &&
            publish_shader_request(key, L".root", root_blob.data(), root_blob.size()) &&
            (layout.empty() || publish_shader_request(key, L".ia", layout.data(), layout.size())) &&
            (pixel_entry.empty() || publish_shader_request(key, L".ps57in", pixel_entry.data(), pixel_entry.size())))
            publish_shader_request(key, L".a", a, a_bytes);
        load_translation(*entry);
    }
    return entry;
}

LONG compute_requests_published, compute_requests_present, compute_requests_failed, compute_blob_pointer_words;

// Device slot 67 (console compute program), 12 64-bit words: 0 (root signature), 1-2 and 3-4 (two state
// blocks and sizes, a size of 0 meaning absent), 5-6 (program code and size), 7-8 (a second blob and size),
// 9 and 10 (pointers whose targets are not decoded) and 11 (a value). The request carries .desc (the 12
// words with the seven pointer words always zeroed, so no process address reaches a cache file or the key),
// .sa, .sb, .data and .root, then .c67 (the code) last as the ready marker, for an offline compute stage
// (tools/startup/gfx2hlsl.py). Any declared part that cannot be read refuses the whole request before a
// file is written. The pipeline stays
// a placeholder. Like the graphics path, a key is published once per cache whether or not a result exists.
constexpr u64 compute_code_limit = 1u << 20, compute_data_limit = 1u << 20, compute_state_limit = 0x1000;

// The key frames every part with its length, so moving bytes from one part to the next changes it.
u64 fnv_part(const std::vector<unsigned char>& part, u64 key)
{
    const u64 bytes = part.size();
    return fnv_bytes(part.data(), part.size(), fnv_bytes(&bytes, sizeof(bytes), key));
}

// A fault-safe copy of title memory: the parts are read once, then hashed, scanned and written from the copy,
// so a title write in between cannot leave a file that does not match its key.
bool copy_title_bytes(void* to, const void* from, std::size_t bytes) noexcept
{
    return x2w_local::guarded_memcpy(to, from, bytes, true);
}

// Aligned qwords of a published blob that name committed memory of this process (one VirtualQuery each, so
// no fault is taken): such a value makes the key run-dependent. They are counted and published, not refused
// (shortcut: hash-like values can name memory by chance; refuse once a decoder names the pointer fields).
LONG pointer_like_qwords(const std::vector<unsigned char>& blob)
{
    LONG found = 0;
    for (std::size_t at = 0; at + 8 <= blob.size(); at += 8) {
        u64 value;
        std::memcpy(&value, blob.data() + at, sizeof(value));
        MEMORY_BASIC_INFORMATION info{};
        if (value >= 0x10000 && value < 0x800000000000ull &&
            VirtualQuery(reinterpret_cast<const void*>(value), &info, sizeof(info)) == sizeof(info) && info.State == MEM_COMMIT)
            ++found;
    }
    return found;
}

SRWLOCK compute_request_lock = SRWLOCK_INIT;
std::unordered_set<u64>& compute_keys_seen() { static std::unordered_set<u64> s; return s; }
#ifdef X2W_NATIVE_SHADERS
LONG compute_pack_prepared, compute_pack_refused, compute_pack_misses;
const x2w::ComputeFrontendPack* runtime_compute_pack() {
    static const auto pack = []() -> std::optional<x2w::ComputeFrontendPack> {
        wchar_t path[32768];
        const DWORD length = GetEnvironmentVariableW(L"X2W_NATIVE_COMPUTE_PACK", path, 32768);
        if (!length || length >= 32768) return {};
        try {
            auto loaded = x2w::ComputeFrontendPack::load(path, 0);
            log("x2w-draw loaded %zu compute frontend pack records", loaded.size());
            return loaded;
        } catch (const std::exception& error) {
            log("x2w-draw compute frontend pack unavailable: %s", error.what());
            return {};
        }
    }();
    return pack ? &*pack : nullptr;
}
x2w::FrozenComputeRequests& frozen_compute_requests() {
    static x2w::FrozenComputeRequests requests([]() -> size_t {
        char setting[16]{};
        auto n = GetEnvironmentVariableA("X2W_NATIVE_COMPUTE_REQUEST_CACHE_MIB", setting, sizeof(setting));
        if (!n || n >= sizeof(setting)) return 32u << 20;
        unsigned mib = 0;
        for (unsigned i = 0; i < n; ++i) {
            if (setting[i] < '0' || setting[i] > '9') return 32u << 20;
            mib = mib * 10 + unsigned(setting[i] - '0');
            if (mib > 256) return 32u << 20;
        }
        return size_t(mib) << 20;
    }());
    return requests;
}
#endif

// Returns the request key, or 0 when publishing is disabled or the description is refused.
u64 publish_compute_request(const void* desc)
{
    wchar_t marker[MAX_PATH];
    if (!render_mode() || !cache_path(marker, L"req_", 0, L".c67")) return 0;  // publishing disabled
    static LONG logged;
    const char* refusal = nullptr;
    u64 words[12]{};
    std::vector<unsigned char> root_blob;
    if (!desc || !x2w_local::readable(desc, sizeof(words)) || !copy_title_bytes(words, desc, sizeof(words)))
        refusal = "description unreadable";
    else {
        if (Wrapper* root = as_wrapper(reinterpret_cast<const void*>(words[0]))) {
            AcquireSRWLockShared(&note_lock);
            const auto found = root_blobs().find(root);
            if (found != root_blobs().end()) root_blob = found->second;
            ReleaseSRWLockShared(&note_lock);
        }
        if (root_blob.empty()) refusal = "no root signature blob";
    }
    struct Part { int pointer; u64 limit; bool required; const char *zero, *over, *unreadable; };
    static constexpr Part parts[4] = {
        {5, compute_code_limit, true, "code size 0", "code size over 1 MiB", "code unreadable"},
        {7, compute_data_limit, true, "data size 0", "data size over 1 MiB", "data unreadable"},
        {1, compute_state_limit, false, nullptr, "state block A size over 4 KiB", "state block A unreadable"},
        {3, compute_state_limit, false, nullptr, "state block B size over 4 KiB", "state block B unreadable"},
    };
    std::vector<unsigned char> copies[4];  // code, data, state A, state B
    for (int i = 0; i < 4 && !refusal; ++i) {
        const Part& p = parts[i];
        const u64 bytes = words[p.pointer + 1];
        const auto* at = reinterpret_cast<const void*>(words[p.pointer]);
        if (!bytes) refusal = p.required ? p.zero : nullptr;
        else if (bytes > p.limit) refusal = p.over;
        else {
            copies[i].resize(static_cast<std::size_t>(bytes));
            if (!x2w_local::readable(at, copies[i].size()) || !copy_title_bytes(copies[i].data(), at, copies[i].size()))
                refusal = p.unreadable;
        }
    }
    if (refusal) {
        InterlockedIncrement(&compute_requests_failed);
        if (first_calls(logged, 12)) log("x2w-draw compute request not written: %s", refusal);
        return 0;
    }
    const auto& [code, data, state_a, state_b] = copies;
    // Pointer words never reach .desc or the key; 9 and 10 are not followed (shortcut: two descriptions that
    // differ only in what they point to share a key; publish those targets once they are decoded).
    std::vector<unsigned char> fields(sizeof(words));
    words[0] = words[1] = words[3] = words[5] = words[7] = words[9] = words[10] = 0;
    std::memcpy(fields.data(), words, sizeof(words));
    u64 key = fnv_bytes(shader_cache::compute_revision, sizeof(shader_cache::compute_revision) - 1);
    const std::vector<unsigned char>* order[] = {&code, &data, &root_blob, &fields, &state_a, &state_b};
    for (const auto* part : order) key = fnv_part(*part, key);
    // A dedicated lock and an in-memory set: a key seen in this process costs no file access, and draws
    // under draw_lock are not held up by request writes.
    const auto write = [key](const wchar_t* ext, const std::vector<unsigned char>& part) {
        static const unsigned char none = 0;  // a valid buffer for a 0-byte part
        return publish_shader_request(key, ext, part.empty() ? &none : part.data(), part.size());
    };
    AcquireSRWLockExclusive(&compute_request_lock);
    const bool already_seen = compute_keys_seen().count(key) != 0;
    bool present = already_seen;
    bool written = present;
    if (!present) {
        present = cache_path(marker, L"req_", key, L".c67") && !cache_absent(probe_compute_marker, L"req_", key, L".c67", false) &&
                  GetFileAttributesW(marker) != INVALID_FILE_ATTRIBUTES;
        // Parts left by an interrupted earlier write are kept; the marker comes last, so the request completes here.
        written = present || (write(L".desc", fields) && write(L".sa", state_a) && write(L".sb", state_b) &&
                              write(L".data", data) && write(L".root", root_blob) && write(L".c67", code));
        if (written) compute_keys_seen().insert(key);
    }
    ReleaseSRWLockExclusive(&compute_request_lock);
#ifdef X2W_NATIVE_SHADERS
    if (written && !already_seen && GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", nullptr, 0)) {
        runtime_compute_pack(); // Read once at pipeline creation, outside the render lock.
        try {
            if (frozen_compute_requests().enabled()) {
                auto bytes = [](const std::vector<unsigned char>& part) {
                    return part.empty() ? std::string{} : std::string(reinterpret_cast<const char*>(part.data()), part.size());
                };
                frozen_compute_requests().put({bytes(code), bytes(data), bytes(root_blob), bytes(fields),
                                               bytes(state_a), bytes(state_b), key});
            }
        } catch (const std::bad_alloc&) {
            // The ready marker and all immutable parts remain available on disk.
        }
    }
#endif
    const LONG pointers = written && !present ? pointer_like_qwords(data) + pointer_like_qwords(state_a) + pointer_like_qwords(state_b) : 0;
    if (pointers) InterlockedAdd(&compute_blob_pointer_words, pointers);
    InterlockedIncrement(present ? &compute_requests_present : written ? &compute_requests_published : &compute_requests_failed);
    if (first_calls(logged, 12))
        log("x2w-draw compute request %016llx %s (code %llu bytes, data %llu bytes, state blocks %llu + %llu bytes, "
            "pointer-like blob qwords %ld)", key, present ? "already present" : written ? "published" : "not written",
            words[6], words[8], words[2], words[4], pointers);
    return key;
}

constexpr unsigned mesh57_target_limit = 8;
LONG mesh57_target_writes_pending;

struct Mesh57TargetWrite {
    u64 variant;
    HMODULE module = nullptr;
    wchar_t path[MAX_PATH], temporary[MAX_PATH];
    UINT count;
    DXGI_FORMAT rtvs[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT];
    DXGI_FORMAT dsv;
    bool writable;
    DXGI_SAMPLE_DESC samples;
};

bool write_mesh57_targets(const Mesh57TargetWrite& write)
{
    std::string tuple = "targets " + std::to_string(write.count);
    for (UINT i = 0; i < write.count; ++i)
        tuple += " " + std::to_string(static_cast<unsigned>(write.rtvs[i]));
    tuple += " dsv " + std::to_string(static_cast<unsigned>(write.dsv)) +
             " writable " + (write.writable ? "1" : "0") +
             " samples " + std::to_string(write.samples.Count) + " " + std::to_string(write.samples.Quality);

    // Read the previous complete file, including observations from earlier runs in this cache.
    // Refuse oversized or malformed files so a failed diagnostic never discards earlier evidence.
    char buffer[2048];
    DWORD size = 0;
    HANDLE file = CreateFileW(write.path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file != INVALID_HANDLE_VALUE) {
        const bool complete = ReadFile(file, buffer, sizeof(buffer), &size, nullptr) && size < sizeof(buffer);
        CloseHandle(file);
        if (!complete) return false;
    } else if (GetLastError() != ERROR_FILE_NOT_FOUND) {
        return false;
    }
    const std::string_view old(buffer, size);
    constexpr std::string_view overflow_prefix = "overflow ";
    u64 overflow = 0;
    unsigned count = 0;
    std::size_t records_end = 0;
    while (records_end < old.size()) {
        const auto end = old.find('\n', records_end);
        if (end == std::string_view::npos) return false;
        const auto line = old.substr(records_end, end - records_end);
        if (line.substr(0, overflow_prefix.size()) == overflow_prefix) {
            if (count != mesh57_target_limit || end + 1 != old.size()) return false;
            const auto* last = line.data() + line.size();
            const auto parsed = std::from_chars(line.data() + overflow_prefix.size(), last, overflow);
            if (parsed.ec != std::errc{} || parsed.ptr != last) return false;
            break;
        }
        if (line.substr(0, 8) != "targets " || ++count > mesh57_target_limit) return false;
        if (line == tuple) return true;
        records_end = end + 1;
    }
    std::string updated(old.substr(0, records_end));
    if (count < mesh57_target_limit) {
        updated += tuple + '\n';
    } else {
        if (overflow == ~u64{0}) return true;
        updated += std::string(overflow_prefix) + std::to_string(overflow + 1) + '\n';
    }
    return publish_request_file(write.path, write.temporary, updated.data(), updated.size(), MOVEFILE_REPLACE_EXISTING);
}

void CALLBACK mesh57_targets_written(PTP_CALLBACK_INSTANCE instance, void* context)
{
    std::unique_ptr<Mesh57TargetWrite> write(static_cast<Mesh57TargetWrite*>(context));
    FreeLibraryWhenCallbackReturns(instance, write->module);
    // Serialize read/modify/replace for this variant, including other writers in this session.
    // Only background workers wait on the mutex.
    bool ok = false;
    wchar_t name[64];
    swprintf(name, std::size(name), L"Local\\X2WMesh57Targets%016llx", write->variant);
    if (const HANDLE mutex = CreateMutexW(nullptr, FALSE, name)) {
        const DWORD wait = WaitForSingleObject(mutex, 5000);
        if (wait == WAIT_OBJECT_0 || wait == WAIT_ABANDONED) {
            try {
                ok = write_mesh57_targets(*write);
            } catch (const std::bad_alloc&) {
            }
            ReleaseMutex(mutex);
        }
        CloseHandle(mutex);
    }
    static LONG failures;
    if (!ok && first_calls(failures, 12))
        log("x2w-draw fixed mesh targets %016llx could not be published", write->variant);
    InterlockedDecrement(&mesh57_target_writes_pending);
}

void capture_slot57_targets(Pass& pass)
{
    if (!pass.requested_mesh_variant || !pass.mesh57_targets_pending || !pass.targets_bound || pass.depth_unresolved) return;
    struct RestoreLastError {
        DWORD saved = GetLastError();
        ~RestoreLastError() { SetLastError(saved); }
    } restore_last_error;
    DXGI_SAMPLE_DESC samples{};
    const auto collect_samples = [&samples](ID3D12Resource* resource) {
        const auto desc = resource->GetDesc().SampleDesc;
        if (!samples.Count) samples = desc;
        return desc.Count && desc.Count == samples.Count && desc.Quality == samples.Quality;
    };
    const auto typed = [](DXGI_FORMAT format) {
        return format != DXGI_FORMAT_UNKNOWN && !x2w_view_dimension::typeless(static_cast<unsigned>(format));
    };
    for (UINT i = 0; i < pass.target_count; ++i)
        if (!typed(pass.target_formats[i]) || !collect_samples(pass.bound_targets[i])) return;
    if (pass.bound_depth && (!typed(pass.dsv_format) || !collect_samples(pass.bound_depth))) return;
    if (!samples.Count) return;

    // Bound the outstanding diagnostics. A later draw of this recording can retry a declined submission.
    constexpr LONG pending_limit = 256;
    if (InterlockedIncrement(&mesh57_target_writes_pending) > pending_limit) {
        InterlockedDecrement(&mesh57_target_writes_pending);
        return;
    }
    auto* write = new (std::nothrow) Mesh57TargetWrite{};
    if (write) {
        write->variant = *pass.requested_mesh_variant;
        write->count = pass.target_count;
        std::copy_n(pass.target_formats, pass.target_count, write->rtvs);
        write->dsv = pass.dsv_format;
        write->writable = pass.depth_view_writable;
        write->samples = samples;
        wchar_t suffix[32];
        swprintf(suffix, std::size(suffix), L".t57.%lu.tmp", GetCurrentProcessId());
        if (cache_path(write->path, L"req_", write->variant, L".t57", true) &&
            cache_path(write->temporary, L"req_", write->variant, suffix, true) &&
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                               reinterpret_cast<LPCWSTR>(&mesh57_target_writes_pending), &write->module) &&
            TrySubmitThreadpoolCallback(mesh57_targets_written, write, nullptr)) {
            pass.mesh57_targets_pending = false;
            return;
        }
        if (write->module) FreeLibrary(write->module);
        delete write;
    }
    InterlockedDecrement(&mesh57_target_writes_pending);
}

// Slot 57 fixed descriptors consumed by a decoded DispatchMesh signature.
// The vertex span must be absent. A null/zero PS span is valid for depth-only work.
std::optional<u64> request_slot57_mesh(Wrapper* pipeline, const std::vector<RootParameter>* bound_root, bool capture_state)
{
    wchar_t marker[MAX_PATH];
    if (!bound_root || !cache_path(marker, L"req_", 0, L".m57")) return {};
    const PipelineInfo* info = pipeline_info(pipeline);
    const bool direct = info && info->path == 57;
    for (int depth = 0; info && info->path == 55 && info->base && depth < 8; ++depth)
        info = pipeline_info(info->base);
    constexpr std::size_t fields = 15;  // through the MS length at +0x70
    if (!info || info->path != 57 || info->desc.size() < fields * sizeof(u64)) return {};
    u64 words[fields];
    std::memcpy(words, info->desc.data(), sizeof(words));
    if (words[9] || words[10]) return {};  // VS at +0x48
    const Wrapper* root = as_wrapper(reinterpret_cast<const void*>(words[0]));
    if (!root || root_info(root) != bound_root) return {};
    std::vector<unsigned char> root_blob;
    {
        AcquireSRWLockShared(&note_lock);
        if (const auto found = root_blobs().find(root); found != root_blobs().end()) root_blob = found->second;
        ReleaseSRWLockShared(&note_lock);
    }
    if (root_blob.empty()) return {};
    static SRWLOCK request_lock = SRWLOCK_INIT;
    static std::unordered_set<u64> written;
    x2w_startup::ExclusiveNoteLock guard(request_lock);
    // A derived slot-55 pipeline can publish the base creation bytes, but its effective attachment
    // signature is not evidence for the base variant.
    const auto captured_variant = [&] {
        return capture_state && direct ? info->fixed_mesh_capture_variant : std::optional<u64>{};
    };
    if (!info->fixed_ms) return captured_variant();
    const auto& mesh = *info->fixed_ms;
    const std::vector<unsigned char> empty;
    const auto& pixel = info->fixed_ps ? *info->fixed_ps : empty;
    const u64 key = fnv_part(root_blob, fnv_part(pixel, fnv_part(mesh, fnv_bytes(shader_cache::mesh57_revision,
                                                                                 sizeof(shader_cache::mesh57_revision) - 1))));
    if (capture_state && !info->fixed_mesh_capture_variant &&
        words[2] == info->state_a.size() && words[4] == info->state_b.size()) {
        // Payload: request key, three uint32 lengths, normalized descriptor, state A, state B.
        const auto desc = x2w_startup::normalize_mesh57_descriptor(info->desc);
        const auto variant = fnv_part(info->state_b, fnv_part(info->state_a, fnv_part(desc, key)));
        std::vector<unsigned char> packed(sizeof(key) + 3 * sizeof(UINT));
        const UINT lengths[]{static_cast<UINT>(desc.size()), static_cast<UINT>(info->state_a.size()),
                             static_cast<UINT>(info->state_b.size())};
        std::memcpy(packed.data(), &key, sizeof(key));
        std::memcpy(packed.data() + sizeof(key), lengths, sizeof(lengths));
        for (const auto* bytes : {&desc, &info->state_a, &info->state_b})
            packed.insert(packed.end(), bytes->begin(), bytes->end());
        const x2w_startup::RequestPublisher::Part state{L".s57", packed.data(), packed.size()};
        if (publish_mesh_request(variant, &state, 1))
            info->fixed_mesh_capture_variant = variant;
        else
            log("x2w-draw fixed mesh state %016llx could not be published", variant);
    }
    const unsigned char none = 0;
    // The parts are copied into the publisher's queue (or written now with X2W_SYNC_MESH_REQUESTS=1); a dropped
    // request keeps its stages, so a later call queues it again.
    const x2w_startup::RequestPublisher::Part parts[]{
        {L".ps57", pixel.empty() ? &none : pixel.data(), pixel.size()},
        {L".root", root_blob.data(), root_blob.size()},
        {L".m57", mesh.data(), mesh.size()},
    };
    if (written.count(key) || publish_mesh_request(key, parts, std::size(parts))) {
        const bool first = written.insert(key).second;
        static LONG logged;
        if (first && first_calls(logged, 12))
            log("x2w-draw mesh request %016llx: slot57, MS %zu bytes, PS %zu bytes",
                key, mesh.size(), pixel.size());
        // The opt-in derivation reads these bytes on a later ExecuteIndirect. A retryable refusal
        // (attachments, the bound root) must not become a permanent missing-stage refusal.
        if (!x2w_local::env_on("X2W_MESH57_DERIVE_STATE")) {
            info->fixed_ms.reset();
            info->fixed_ps.reset();
        }
    }
    return captured_variant();
}

// The INPUT_LAYOUT subobject as the request text tools/startup/gfx2hlsl.py reads: "ia1 <count>", then one
// "<semantic> <index> <format> <slot> <offset> <class> <step>" line per element. False when it cannot be read.
bool stream_input_layout(const unsigned char* subobject, std::string& text)
{
    D3D12_INPUT_LAYOUT_DESC layout;
    std::memcpy(&layout, subobject + 8, sizeof(layout));
    if (!layout.NumElements) {
        // Declared without elements. The value of a fetched input here is unverified, so the zero-fill translation
        // is an experimental opt-in (X2W_STREAM_ZERO_FILL=1); by default nothing is published and the fetch is refused.
        const char* zero_fill = std::getenv("X2W_STREAM_ZERO_FILL");
        if (zero_fill && zero_fill[0] == '1') text = "ia1 0\n";
        return true;
    }
    if (layout.NumElements > D3D12_IA_VERTEX_INPUT_STRUCTURE_ELEMENT_COUNT ||
        !x2w_local::readable(layout.pInputElementDescs, sizeof(D3D12_INPUT_ELEMENT_DESC) * layout.NumElements)) return false;
    text = "ia1 " + std::to_string(layout.NumElements) + "\n";
    std::string shown;
    for (UINT i = 0; i < layout.NumElements; ++i) {
        const D3D12_INPUT_ELEMENT_DESC& e = layout.pInputElementDescs[i];
        std::size_t length = 0;
        while (length < 64 && x2w_local::readable(e.SemanticName + length, 1) && e.SemanticName[length]) {
            const char c = e.SemanticName[length];
            if (!(std::isalpha(static_cast<unsigned char>(c)) || c == '_' || (length && std::isdigit(static_cast<unsigned char>(c))))) return false;
            ++length;
        }
        if (!length || length == 64) return false;
        char line[160];
        std::snprintf(line, sizeof(line), "%.*s %u %u %u %u %u %u\n", static_cast<int>(length), e.SemanticName, e.SemanticIndex,
                      static_cast<unsigned>(e.Format), e.InputSlot, e.AlignedByteOffset, static_cast<unsigned>(e.InputSlotClass),
                      e.InstanceDataStepRate);
        text += line;
        std::snprintf(line, sizeof(line), "%s%u/%u/%u/%u", i ? " " : "", static_cast<unsigned>(e.Format), e.InputSlot,
                      e.AlignedByteOffset, static_cast<unsigned>(e.InputSlotClass));
        shown += line;
    }
    static LONG logged;
    if (first_calls(logged, 24))
        log("x2w-draw stream input layout: %u elements (format/slot/offset/class) %s", layout.NumElements, shown.c_str());
    return true;
}

// RASTERIZER1 stores DepthBias as a float. The desktop PSO takes an int, so only an integral value
// in the int range is representable.
bool integral_depth_bias(float bias, INT& out)
{
    if (!(bias == bias)) return false;
    const double value = static_cast<double>(bias);
    if (value < -2147483648.0 || value > 2147483647.0) return false;
    const INT integral = static_cast<INT>(value);
    if (static_cast<double>(integral) != value) return false;
    out = integral;
    return true;
}

// Resolve the shader pointers and wrapped root while the caller still owns the stream.
Translation* stream_translation(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, D3D12_BLEND_DESC& blend, bool& has_blend,
                                D3D12_DEPTH_STENCIL_DESC& depth_stencil, bool& has_depth_stencil, DXGI_FORMAT& dsv_format,
                                D3D12_RASTERIZER_DESC& rasterizer, bool& has_rasterizer)
{
    // RASTERIZER1 (type 27) is the same width as RASTERIZER. The width comes from the table.
    static_assert(stream_sizes[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER] == sizeof(unsigned) + sizeof(D3D12_RASTERIZER_DESC));
    const auto* stream = static_cast<const unsigned char*>(desc.pPipelineStateSubobjectStream);
    if (!desc.SizeInBytes || desc.SizeInBytes > 0x2000 || desc.SizeInBytes % 8 ||
        !x2w_local::readable(stream, desc.SizeInBytes)) return nullptr;

    const Wrapper* root = nullptr;
    D3D12_SHADER_BYTECODE stages[2]{};
    std::string layout;
    unsigned seen = 0;
    for (std::size_t at = 0; at < desc.SizeInBytes;) {
        unsigned type;
        std::memcpy(&type, stream + at, sizeof(type));
        // Type 27 is RASTERIZER1. It is outside the table; its width is the RASTERIZER entry.
        const bool rasterizer1 = type == 27;
        if (!rasterizer1 && type >= std::size(stream_sizes)) return nullptr;
        if (type >= 32) return nullptr;
        const std::size_t size = rasterizer1 ? stream_sizes[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER] : stream_sizes[type];
        if (size > desc.SizeInBytes - at || (seen & (1u << type))) return nullptr;
        seen |= 1u << type;
        if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE) {
            std::memcpy(&root, stream + at + 8, sizeof(root));
        } else if (type >= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS && type <= D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS) {
            D3D12_SHADER_BYTECODE shader;
            std::memcpy(&shader, stream + at + 8, sizeof(shader));
            if (shader.pShaderBytecode || shader.BytecodeLength) {
                if (type > D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS || shader.BytecodeLength < 32 ||
                    shader.BytecodeLength > (1u << 20) || !x2w_local::readable(shader.pShaderBytecode, shader.BytecodeLength) ||
                    std::memcmp(shader.pShaderBytecode, "DXBC", 4)) return nullptr;
                stages[type - D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS] = shader;
            }
        } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND) {
            std::memcpy(&blend, stream + at + sizeof(type), sizeof(blend));
            has_blend = true;
        } else if (type == 11 || type == 21) {  // DEPTH_STENCIL (56B) / DEPTH_STENCIL1 (64B)
            std::memcpy(&depth_stencil, stream + at + sizeof(type), sizeof(depth_stencil));
            has_depth_stencil = true;
            if (type == 21) {  // DEPTH_STENCIL1 appends DepthBoundsTestEnable; it has no translated equivalent
                BOOL bounds = FALSE;
                std::memcpy(&bounds, stream + at + sizeof(type) + sizeof(depth_stencil), sizeof(bounds));
                if (bounds) return nullptr;
            }
        } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT) {
            // Unreadable: translate without it; gfx2hlsl refuses a vertex shader that needs it.
            if (!stream_input_layout(stream + at, layout)) {
                layout.clear();
                log("x2w-draw stream input layout unreadable; requesting the translation without it");
            }
        } else if (type == 16) {  // DEPTH_STENCIL_FORMAT (8B)
            DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
            std::memcpy(&fmt, stream + at + sizeof(type), sizeof(fmt));
            dsv_format = desktop_format(fmt);
        } else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER || type == 27) {
            // Both encodings describe the same rasterizer state.
            if (has_rasterizer) return nullptr;
            // RASTERIZER (48B from stream_sizes) / RASTERIZER1 (same width, float depth bias).
            D3D12_RASTERIZER_DESC parsed{};
            if (sizeof(type) + sizeof(parsed) > size) return nullptr;
            std::memcpy(&parsed, stream + at + sizeof(type), sizeof(parsed));
            if (type == 27) {
                float bias = 0;
                std::memcpy(&bias, &parsed.DepthBias, sizeof(bias));
                INT integral = 0;
                if (!integral_depth_bias(bias, integral)) return nullptr;
                parsed.DepthBias = integral;
            }
            rasterizer = parsed;
            has_rasterizer = true;
        }
        at += size;
    }
    if (!root || !stages[0].pShaderBytecode || !stages[1].pShaderBytecode) return nullptr;
    std::vector<unsigned char> root_blob;
    AcquireSRWLockShared(&note_lock);
    const auto found = root_blobs().find(root);
    if (found != root_blobs().end()) root_blob = found->second;
    ReleaseSRWLockShared(&note_lock);
    if (root_blob.empty()) return nullptr;
    AcquireSRWLockExclusive(&draw_lock);
    auto* result = cached_translation(stages[0].pShaderBytecode, stages[0].BytecodeLength,
                                      stages[1].pShaderBytecode, stages[1].BytecodeLength, root_blob, layout);
    ReleaseSRWLockExclusive(&draw_lock);
    return result;
}

// draw_lock held.
BoundPipeline* translation_for(Wrapper* pipeline)
{
    auto& by_pipeline = translation_by_pipeline();
    const auto known = by_pipeline.find(pipeline);
    if (known != by_pipeline.end()) return known->second;
    auto* bound = new BoundPipeline;
    Translation*& result = bound->translation;
    const PipelineInfo* info = pipeline_info(pipeline);
    const PipelineInfo* own = info;
    {
        // The pipeline's own description first (a derived pipeline overrides state), then its base's state block.
        std::size_t where = 0;
        const char* from = "none";
        const char* refusal = nullptr;
        unsigned refused_targets = 0;
        for (int depth = 0; info && info->path == 55 && info->base && depth < 8; ++depth) {
            if (!bound->has_blend && x2w_derived_blend::last_blend(info->desc.data(), info->desc.size(), bound->blend, where)) {
                from = "derived blend patch";
                bound->has_blend = true;
            }
            info = pipeline_info(info->base);
        }
        if (!bound->has_blend && info && info->has_stream_blend) {
            from = "stream blend subobject";
            bound->blend = info->stream_blend;
        } else if (!bound->has_blend && info && info->path == 57 &&
                   x2w_startup::state_block_blend(info->state_a.data(), info->state_a.size(), false, &bound->blend, &refusal, &refused_targets,
                                                 &where)) {
            // The colour-blend register words of a slot 57 pipeline (state_block_blend.h, #1216).
            from = "colour-blend registers";
        } else if (!bound->has_blend && info && find_blend(info->state_a, &bound->blend, &where)) from = "state block A";
        else if (!bound->has_blend && info && find_blend(info->state_b, &bound->blend, &where)) from = "state block B";
        bound->has_blend = from[0] != 'n';
        static LONG logged;
        if (first_calls(logged, 24)) {
            const auto& t = bound->blend.RenderTarget[0];
            log("x2w-draw pipeline %p (creation slot %d, base slot %d): blend from %s at +0x%zx: enable %d src %d dest %d op %d / alpha %d %d %d "
                "mask 0x%x; blocks %zu + %zu bytes", static_cast<void*>(pipeline), own ? own->path : 0, info ? info->path : 0, from, where,
                t.BlendEnable, t.SrcBlend, t.DestBlend, t.BlendOp, t.SrcBlendAlpha, t.DestBlendAlpha, t.BlendOpAlpha, t.RenderTargetWriteMask,
                info ? info->state_a.size() : 0, info ? info->state_b.size() : 0);
            if (refusal || refused_targets)
                log("x2w-draw   colour-blend registers not used: %s; refused targets 0x%x", refusal ? refusal : "refused", refused_targets);
            if (info && !bound->has_blend) {
                char hex[3 * 0x1a0 + 1];
                hex_text(info->state_a.data(), info->state_a.size() < 0x1a0 ? info->state_a.size() : 0x1a0, hex, sizeof(hex));
                log("x2w-draw   state A: %s", hex);
                hex_text(info->state_b.data(), info->state_b.size() < 0x1a0 ? info->state_b.size() : 0x1a0, hex, sizeof(hex));
                log("x2w-draw   state B: %s", hex);
                if (own != info && own) {
                    hex_text(own->desc.data(), own->desc.size() < 0x100 ? own->desc.size() : 0x100, hex, sizeof(hex));
                    log("x2w-draw   derived: %s", hex);
                }
            }
        }
    }
    if (info && info->path == 86) {
        result = info->stream_translation;
        if (info->has_stream_depth_stencil) {
            bound->depth_stencil = info->stream_depth_stencil;
            bound->has_depth_stencil = true;
        }
        if (info->has_stream_rasterizer) {
            bound->rasterizer = info->stream_rasterizer;
            bound->has_rasterizer = true;
        }
        bound->dsv_format = info->stream_dsv_format;
    }
    // X2W_DEPTH_STATE=1 (#1999, item A): the depth-stencil registers of a slot 57 pipeline's state block A. A slot 57
    // pipeline has no desktop DEPTH_STENCIL subobject, so has_depth_stencil can only be set here; the test keeps any
    // desktop state that was found first. A block the decoder refuses leaves the desktop default (depth and stencil off).
    if (info && info->path == 57 && !bound->has_depth_stencil && x2w_local::env_on("X2W_DEPTH_STATE")) {
        const auto chosen = x2w_pipeline_state::select_depth_stencil(true, info->state_a.data(), info->state_a.size());
        static LONG logged_applied, logged_refused;
        if (chosen.applied) {
            bound->depth_stencil = chosen.desc;
            bound->has_depth_stencil = bound->depth_from_registers = true;
            bound->has_stencil_ref = chosen.has_stencil_ref;
            bound->stencil_ref = chosen.stencil_ref;
        }
        if (first_calls(chosen.applied ? logged_applied : logged_refused, 24)) {
            if (chosen.applied)
                log("x2w-draw pipeline %p: depth-stencil from state block A: depth %d func %d write %d, stencil %d reference 0x%x%s%s",
                    static_cast<void*>(pipeline), chosen.desc.DepthEnable, chosen.desc.DepthFunc, chosen.desc.DepthWriteMask,
                    chosen.desc.StencilEnable, chosen.stencil_ref, chosen.depth_bounds ? "; depth bounds not applied" : "",
                    chosen.masks_differ ? "; back-face masks or reference differ, front used" : "");
            else
                log("x2w-draw pipeline %p: depth-stencil registers not used (%s); keeping the desktop state", static_cast<void*>(pipeline),
                    chosen.reason);
        }
    }
    if (info && info->path == 57 && info->desc.size() >= 0x60) {
        u64 words[12];
        std::memcpy(words, info->desc.data(), sizeof(words));
        Wrapper* root = as_wrapper(reinterpret_cast<const void*>(words[0]));
        bound->guest_root = root ? root_info(root) : nullptr;
        std::vector<unsigned char> root_blob;
        if (root) {
            AcquireSRWLockShared(&note_lock);
            const auto found = root_blobs().find(root);
            if (found != root_blobs().end()) root_blob = found->second;
            ReleaseSRWLockShared(&note_lock);
        }
        const auto* a = reinterpret_cast<const void*>(words[5]);
        const auto* b = reinterpret_cast<const void*>(words[9]);
        const std::size_t a_bytes = static_cast<std::size_t>(words[6]), b_bytes = static_cast<std::size_t>(words[10]);
        if (!root_blob.empty() && a_bytes && b_bytes && a_bytes <= (1u << 20) && b_bytes <= (1u << 20) && x2w_local::readable(a, a_bytes) &&
            x2w_local::readable(b, b_bytes)) {
            std::string slot57_entry;
#ifdef X2W_NATIVE_SHADERS
            if (GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", nullptr, 0) &&
                info->state_a.size() >= 0x60 && a_bytes >= 4 && b_bytes >= 4 &&
                std::memcmp(a, "DXBC", 4) && std::memcmp(b, "DXBC", 4)) {
                // The fixed graphics state has SPI_PS_INPUT_ADDR and SPI_PS_IN_CONTROL
                // in adjacent dwords. Capture both intact, including control flags.
                slot57_entry = "PSI1";
                slot57_entry.append(reinterpret_cast<const char*>(info->state_a.data() + 0x58), 8);
            }
#endif
            result = cached_translation(a, a_bytes, b, b_bytes, root_blob, {}, slot57_entry);
        }
    }
    by_pipeline[pipeline] = bound;
    return bound;
}

// The request translation_for writes on a direct draw, for a pipeline that slot 61 refuses. Only direct draws poll
// for the manifest afterwards. Count first lookups separately from published request files.
LONG indirect_first_lookups;
void request_translation(Wrapper* pipeline)
{
    AcquireSRWLockExclusive(&draw_lock);
    const bool known = translation_by_pipeline().count(pipeline) != 0;
    translation_for(pipeline);
    ReleaseSRWLockExclusive(&draw_lock);
    if (!known) InterlockedIncrement(&indirect_first_lookups);
    static LONG lookups;
    if (first_calls(lookups, 16))
        log("x2w-render ExecuteIndirect looks up translation for pipeline %p (%s)", static_cast<void*>(pipeline),
            known ? "already known" : "new");
}

// Side-effect-free pipeline key lookup for ExecuteIndirect refusal attribution: never writes
// translation request files and returns 0 when the pipeline has no recorded guest stream.
// Order: mesh cache key, compute request key, opt-in compute trace, a console translation,
// a slot 86 stream-translation key, then the guest stream hash recorded at creation.
u64 known_pipeline_key(Wrapper* pipeline)
{
    if (!pipeline) return 0;
    if (pipeline->own().mesh86_key) return pipeline->own().mesh86_key;
    if (pipeline->own().compute_request_key) return pipeline->own().compute_request_key;
    if (pipeline->own().compute_trace_key) return pipeline->own().compute_trace_key;
    u64 key = 0;
    if (!pipeline->own().real) {
        AcquireSRWLockShared(&draw_lock);
        const auto& by_pipeline = translation_by_pipeline();
        const auto known = by_pipeline.find(pipeline);
        key = known != by_pipeline.end() && known->second && known->second->translation
            ? known->second->translation->key : 0;
        ReleaseSRWLockShared(&draw_lock);
    }
    if (!key) {
        const PipelineInfo* info = pipeline_info(pipeline);
        if (info && info->path == 86 && info->stream_translation) key = info->stream_translation->key;
        if (!key && info) key = info->guest_stream_key;
    }
    return key;
}

bool needs_rtv_variant(DXGI_FORMAT format)
{
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_UINT: case DXGI_FORMAT_R32G32B32A32_SINT:
    case DXGI_FORMAT_R32G32B32_UINT: case DXGI_FORMAT_R32G32B32_SINT:
    case DXGI_FORMAT_R16G16B16A16_UINT: case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_UINT: case DXGI_FORMAT_R32G32_SINT:
    case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT: case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_R16G16_UINT: case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8_UINT: case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R16_UINT: case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R8_UINT: case DXGI_FORMAT_R8_SINT:
        return true;
    default:
        return false;
    }
}

Translation* translation_for_targets(Translation* base, const Pass& pass)
{
    if (!base) return nullptr;
    if (std::none_of(pass.target_formats, pass.target_formats + pass.target_count, needs_rtv_variant)) {
        if (base->manifest_retry.due(GetTickCount64()))
            load_translation(*base);
#ifdef X2W_NATIVE_SHADERS
        if ((base->manifest_retry.pending() || native_shaders_only()) && !base->native_graphics_attempted) {
            base->native_graphics_attempted = true;
            try_native_graphics(*base);
        }
#endif
        return base;
    }
    std::string request = "rtv1 " + std::to_string(base->key);
    for (UINT i = 0; i < pass.target_count; ++i)
        request += " " + std::to_string(static_cast<unsigned>(pass.target_formats[i]));
    const u64 key = fnv_bytes(request.data(), request.size());
    auto& entry = translation_by_key()[key];
    if (!entry) {
        entry = new Translation;
        entry->key = key;
        entry->rtv_request = request;
        load_translation(*entry, request);
        if (entry->state != 1) {
            const bool published = publish_shader_request(key, L".rtv", request.data(), request.size());
#ifdef X2W_NATIVE_SHADERS
            if (published && (entry->manifest_retry.pending() || native_shaders_only()) &&
                try_native_graphics(*entry, true)) return entry;
#endif
            log("x2w-draw no RTV translation for %016llx (%s)", key, request.c_str());
        }
    } else if (entry->manifest_retry.due(GetTickCount64())) {
        load_translation(*entry, request);
    }
    return entry;
}

// The depth format a translated draw uses: the pass's own view, else the one the pipeline was created with.
inline DXGI_FORMAT pass_dsv_format(const BoundPipeline& bound, const Pass& pass)
{
    return pass.dsv_format != DXGI_FORMAT_UNKNOWN ? pass.dsv_format : bound.dsv_format;
}

// Called under draw_lock. The fallback uses only the bound attachments and
// never binds a descriptor heap or reads a guest buffer.
bool draw_missing_translation(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Pass& pass,
                              UINT count, UINT instances, UINT start, UINT start_instance)
{
    static const bool enabled = [] {
        wchar_t value[2]{};
        return GetEnvironmentVariableW(L"X2W_DRAW_MISSING_SHADER", value, 2) == 1 && value[0] == L'1';
    }();
    if (!enabled || list->GetType() != D3D12_COMMAND_LIST_TYPE_DIRECT ||
        pass.topology != D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST || !pass.targets_single_sample ||
        !pass.viewport_set || !pass.scissor_set) return false;

    struct Pipeline {
        x2w_startup::ComPtr<ID3D12RootSignature> root;
        x2w_startup::ComPtr<ID3D12PipelineState> state;
    };
    static std::unordered_map<u64, Pipeline> pipelines;
    u64 key = fnv_bytes(&device, sizeof(device));
    key = fnv_bytes(&pass.graphics_root, sizeof(pass.graphics_root), key);
    key = fnv_bytes(&pass.dsv_format, sizeof(pass.dsv_format), key);
    key = fnv_bytes(pass.target_formats, pass.target_count * sizeof(DXGI_FORMAT), key);
    auto [entry, inserted] = pipelines.try_emplace(key);
    auto& pipeline = entry->second;
    if (inserted) {
        pipeline.root = pass.graphics_root;
        HRESULT hr = S_OK;
        if (!pipeline.root) {
            const D3D12_ROOT_SIGNATURE_DESC empty{};
            x2w_startup::ComPtr<ID3DBlob> signature;
            hr = D3D12SerializeRootSignature(&empty, D3D_ROOT_SIGNATURE_VERSION_1, &signature, nullptr);
            if (SUCCEEDED(hr))
                hr = device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(),
                                                 IID_PPV_ARGS(&pipeline.root));
        }
        constexpr char source[] =
            "float4 vertex() : SV_Position { return float4(2, 0, 0, 1); }\n"
            "void pixel() { clip(-1); }\n";
        x2w_startup::ComPtr<ID3DBlob> vs, ps;
        if (SUCCEEDED(hr))
            hr = D3DCompile(source, sizeof(source) - 1, nullptr, nullptr, nullptr, "vertex", "vs_5_0", 0, 0, &vs, nullptr);
        if (SUCCEEDED(hr))
            hr = D3DCompile(source, sizeof(source) - 1, nullptr, nullptr, nullptr, "pixel", "ps_5_0", 0, 0, &ps, nullptr);
        if (SUCCEEDED(hr)) {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
            desc.pRootSignature = pipeline.root.Get();
            desc.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
            desc.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
            desc.SampleMask = ~0u;
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            desc.RasterizerState.DepthClipEnable = TRUE;
            desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            desc.NumRenderTargets = pass.target_count;
            std::copy_n(pass.target_formats, pass.target_count, desc.RTVFormats);
            desc.DSVFormat = pass.dsv_format;
            desc.SampleDesc.Count = 1;
            hr = device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pipeline.state));
        }
        if (FAILED(hr))
            log("x2w-draw missing shader fallback setup failed 0x%08lx", static_cast<unsigned long>(hr));
    }
    if (!pipeline.state) return false;
    list->SetPipelineState(pipeline.state.Get());
    list->SetGraphicsRootSignature(pipeline.root.Get());
    list->DrawInstanced(count, instances, start, start_instance);
    return true;
}

bool effective_blend_state(const BoundPipeline& bound, const Translation& tr, UINT target_count, D3D12_BLEND_DESC& blend)
{
    blend = x2w_startup::default_pso_blend();
    if (bound.has_blend) blend = bound.blend;
    return x2w_startup::apply_export_write_masks(blend, tr.write_masks, target_count);
}

bool prepare_translated_pso_desc(Translation& tr, bool indexed_rect, D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc)
{
    desc.pRootSignature = tr.root;
    desc.InputLayout = {tr.fixed_stream.data(), static_cast<UINT>(tr.fixed_stream.size())};
    desc.VS = {tr.vs->GetBufferPointer(), tr.vs->GetBufferSize()};
    desc.PS = {tr.ps->GetBufferPointer(), tr.ps->GetBufferSize()};
    if (!indexed_rect) return true;
    if (!tr.indexed_rect_geometry_attempted) {
        tr.indexed_rect_geometry_attempted = true;
        x2w_startup::ComPtr<ID3DBlob> errors;
        HRESULT hr = E_NOTIMPL;
        if (tr.fixed_stream.empty())
            hr = x2w_startup::compile_indexed_rect_geometry(tr.vs, tr.ps, &tr.indexed_rect_geometry, &errors);
        else if (tr.fixed_rectangle_on_disk) {
            wchar_t path[MAX_PATH];
            if (cache_path(path, L"", tr.key, L".gs.cso"))
                hr = D3DReadFileToBlob(path, &tr.indexed_rect_geometry);
        }
#ifdef X2W_NATIVE_SHADERS
        else if (!tr.fixed_rectangle_ir.empty()) {
            wchar_t sdk[MAX_PATH], path[MAX_PATH];
            const auto n = GetEnvironmentVariableW(L"X2W_NATIVE_SHADERS", sdk, MAX_PATH);
            if (n && n < MAX_PATH && cache_path(path, L"", tr.key, L".gs.cso")) {
                try {
                    auto compiler = x2w::ShaderDxilCompiler::runtime_worker(sdk);
                    const auto result = compiler.compile(tr.fixed_rectangle_ir, L"gs_6_6",
                        std::filesystem::path(path).parent_path(), x2w::ShaderSourceFormat::dxil_ir);
                    hr = D3DCreateBlob(result.dxil.size(), &tr.indexed_rect_geometry);
                    if (SUCCEEDED(hr)) std::memcpy(tr.indexed_rect_geometry->GetBufferPointer(),
                        result.dxil.data(), result.dxil.size());
                } catch (const std::exception& e) {
                    log("x2w-draw %016llx native rectangle stage: %s", tr.key, e.what());
                }
            }
        }
#endif
        if (FAILED(hr))
            log("x2w-draw %016llx: indexed rectangle geometry unavailable (0x%08lx) %s", tr.key,
                static_cast<unsigned long>(hr), errors ? static_cast<const char*>(errors->GetBufferPointer()) : "");
    }
    if (!tr.indexed_rect_geometry) return false;
    desc.GS = {tr.indexed_rect_geometry->GetBufferPointer(), tr.indexed_rect_geometry->GetBufferSize()};
    return true;
}

// A recipe can only be used when its draw state and the pass match the recipe's key. Other records
// in the same translation file stay on disk for a later pass and are ignored here.
bool replay_pso_recipes(BoundPipeline& bound, Translation& tr, const Pass& pass, DXGI_FORMAT dsv_format,
                        bool use_depth_stencil, const D3D12_BLEND_DESC& effective_blend)
{
    unsigned precreated = 0, mismatched = 0, failed = 0;
    const D3D12_RASTERIZER_DESC bound_rasterizer = bound.has_rasterizer ? bound.rasterizer : x2w_startup::default_pso_rasterizer();
    for (const x2w_startup::PsoRecipe& recipe : tr.pso_recipes) {
        if (recipe.translation_key != tr.key || !x2w_startup::pso_recipe_targets_match(recipe, pass.target_count,
                                                                                       pass.target_formats, dsv_format))
            continue;
        if (recipe.use_depth_stencil != use_depth_stencil ||
            (use_depth_stencil && !x2w_startup::same_pso_depth(recipe.depth_stencil, bound.depth_stencil)) ||
            recipe.has_rasterizer != bound.has_rasterizer ||
            !x2w_startup::same_pso_rasterizer(recipe.rasterizer, bound_rasterizer) ||
            !x2w_startup::same_pso_blend(recipe.blend, effective_blend) || recipe.sample_count != 1 ||
            recipe.sample_mask != ~0u || recipe.topology != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE) {
            ++mismatched;
            continue;
        }
        const u64 key = x2w_startup::pso_state_key(pass.target_count, pass.target_formats, dsv_format,
                                                   use_depth_stencil, bound.depth_stencil, bound.has_rasterizer,
                                                   bound.rasterizer, recipe.indexed_rect);
        if (key != recipe.state_key) {
            ++mismatched;
            continue;
        }
        if (bound.pipelines.count(key)) continue;
        D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
        if (!prepare_translated_pso_desc(tr, recipe.indexed_rect, desc)) {
            ++failed;
            continue;
        }
        x2w_startup::apply_pso_recipe(recipe, desc);
        ID3D12PipelineState* pipeline = nullptr;
        X2W_ZONE("desktop pipeline creation from recipe");
        const HRESULT hr = device_of(the_device)->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pipeline));
        check_device("translated CreateGraphicsPipelineState from recipe", 0);
        if (FAILED(hr) || !pipeline) {
            if (pipeline) pipeline->Release();
            ++failed;
            continue;
        }
        bound.pipelines[key] = pipeline;
        ++precreated;
    }
    if (precreated || mismatched || failed) {
        log("x2w-draw pso recipes %016llx: precreated %u, mismatched %u, failed %u", tr.key, precreated, mismatched, failed);
        InterlockedAdd(&pso_recipes_precreated, static_cast<LONG>(precreated));
        InterlockedAdd(&pso_recipe_mismatches, static_cast<LONG>(mismatched));
    }
    return precreated || mismatched || failed;
}

// A pipeline that carries no depth-stencil state declares DSVFormat UNKNOWN (see pipeline_for), but the guest may
// still have a depth view bound: a console pipeline without depth ignores it. D3D12 compares the bound DSV with
// the pipeline's DSVFormat at the draw (message 615) and a mismatch is undefined, so a driver may drop the draw.
// Such a draw is recorded with the same render targets and no depth view, and depth_target_rebind puts the
// guest's bind back after it. A bind with no render target keeps its depth view: the draw has nothing else.
// Both binds use the copies list_targets took of the guest's views (copy_bound_views), not the guest's
// descriptors, which the guest may have overwritten since its bind.
bool depth_target_unbind(ID3D12GraphicsCommandList* list, const BoundPipeline& bound, const Pass& pass, u64 key)
{
    if (!pass.bound_depth || !pass.desktop_depth.ptr || !pass.target_count) return false;
    // The DSVFormat pipeline_for declares: the view's format when the pipeline uses a depth-stencil state, else UNKNOWN.
    const DXGI_FORMAT dsv_format = pass_dsv_format(bound, pass);
    const bool use_depth_stencil = bound.has_depth_stencil && (!bound.depth_from_registers || dsv_format != DXGI_FORMAT_UNKNOWN);
    if (use_depth_stencil && dsv_format != DXGI_FORMAT_UNKNOWN) return false;
    list->OMSetRenderTargets(pass.target_count, pass.desktop_targets, FALSE, nullptr);
    static LONG logged;
    if (first_calls(logged, 8))
        log("x2w-draw %016llx: pipeline declares no depth-stencil state; drawn without the bound depth view (format %d)",
            key, static_cast<int>(pass.dsv_format));
    return true;
}

void depth_target_rebind(ID3D12GraphicsCommandList* list, const Pass& pass)
{
    list->OMSetRenderTargets(pass.target_count, pass.desktop_targets, FALSE, &pass.desktop_depth);
}

ID3D12PipelineState* pipeline_for(BoundPipeline& bound, Translation& tr, const Pass& pass, bool rect, bool indexed_rect);

// Called under draw_lock after a native candidate's PSO failed: load the published pair for the same key and RTV
// variant and create its PSO instead. A missing manifest is looked for again after the manifest retry delay, so a
// pair published later in the same process still recovers the draw. A refused manifest ends the retries.
ID3D12PipelineState* recover_published_pair(BoundPipeline& bound, Translation& tr, const Pass& pass, bool rect, bool indexed_rect)
{
    Translation fallback;
    fallback.key = tr.key;
    fallback.rtv_request = tr.rtv_request;
    fallback.manifest_retry = tr.candidate_retry;
    // Read the disk directly: a pair published just before the candidate failed may still be listed absent until
    // the change feed drains. This process does not publish the pair, so there is no write to note in the index.
    load_translation(fallback, tr.rtv_request, {}, false, false);
    if (fallback.state != 1) {
        tr.candidate_retry = fallback.manifest_retry;
        log("x2w-draw native graphics %016llx no valid published disk pair%s", tr.key,
            tr.candidate_retry.pending() ? " (looking again later)" : "");
        return nullptr;
    }
    fallback.revision = tr.revision + 1;
    if (tr.vs) tr.vs->Release();
    if (tr.ps) tr.ps->Release();
    // The candidate's root signature is kept: a recorded list that drew with it may not have run yet. So is its
    // indexed command signature, created against that root. Bound pipelines that share this translation create
    // their own PSOs, so the candidate can draw (and record ExecuteIndirect with this signature) under one state
    // key and fail under another.
    tr.indexed_signature.Detach();
    tr = std::move(fallback);
    log("x2w-draw native graphics %016llx published disk pair recovered", tr.key);
    ID3D12PipelineState* recovered = pipeline_for(bound, tr, pass, rect, indexed_rect);
    if (!recovered)
        log("x2w-draw native graphics %016llx published disk pair pipeline failed", tr.key);
    return recovered;
}

ID3D12PipelineState* pipeline_for(BoundPipeline& bound, Translation& tr, const Pass& pass, bool rect, bool indexed_rect)
{
    // Once its PSO failed, a native candidate draws nothing until the published pair replaces it.
    if (tr.native_candidate && tr.candidate_pipeline_failed)
        return tr.candidate_retry.due(GetTickCount64()) ? recover_published_pair(bound, tr, pass, rect, indexed_rect) : nullptr;
    // A direct rectangle needs the geometry stage only while the translation keeps a
    // fixed vertex stream. A disk fallback may drop that stream, so derive the flag
    // from the translation the caller now holds rather than the pre-fallback one.
    const bool geometry_rect = indexed_rect || (rect && !tr.fixed_stream.empty());
    const DXGI_FORMAT dsv_format = pass_dsv_format(bound, pass);
    // A state decoded from registers needs a depth view to act on; with none bound the pass keeps the desktop default.
    const bool use_depth_stencil = bound.has_depth_stencil && (!bound.depth_from_registers || dsv_format != DXGI_FORMAT_UNKNOWN);
    // DSVFormat is declared only when the pass carries a depth-stencil state: the stream PSO's DEPTH_STENCIL
    // subobject, or registers with a bound view. A pass with neither declares UNKNOWN, which is the depth-only
    // indirect case: declaring the bound view's format there is message 1477, "The DSV format is (D16_UNORM)
    // but the graphics pipeline state does not use ..."; the draw then leaves the bound view off (depth_target_unbind)
    // when it has render targets. Narrowing further on DepthEnable/StencilEnable is not
    // valid, because the runtime compares the bound DSV with the pipeline's DSVFormat when the draw is issued
    // (message 615), so a state that disables depth must still declare the format. The pipeline cache keys
    // follow the state actually built, so two passes that differ only in an unused DSV format share a pipeline.
    const DXGI_FORMAT pso_dsv_format = use_depth_stencil ? dsv_format : DXGI_FORMAT_UNKNOWN;
    const u64 state_key = x2w_startup::pso_state_key(pass.target_count, pass.target_formats, pso_dsv_format, use_depth_stencil,
                                                     bound.depth_stencil, bound.has_rasterizer, bound.rasterizer, geometry_rect);
    u64 key = state_key;
    if (tr.revision) key = x2w_startup::pso_recipe_hash(&tr.revision, sizeof(tr.revision), key);
    const auto found = bound.pipelines.find(key);
    if (found != bound.pipelines.end()) return found->second;
    D3D12_BLEND_DESC blend{};
    if (!effective_blend_state(bound, tr, pass.target_count, blend)) {
        log("x2w-draw export write masks incompatible with shared logic op for %016llx", tr.key);
        bound.pipelines[key] = nullptr;
        return nullptr;
    }
    const u64 targets_key = x2w_startup::pso_targets_key(pass.target_count, pass.target_formats, pso_dsv_format);
    if (!tr.revision && !tr.pso_recipes.empty() && bound.pso_recipe_targets_tried.insert(targets_key).second) {
        const bool attempted = replay_pso_recipes(bound, tr, pass, pso_dsv_format, use_depth_stencil, blend);
        const auto replayed = bound.pipelines.find(key);
        if (replayed != bound.pipelines.end()) return replayed->second;
        if (attempted) InterlockedIncrement(&pso_recipe_fallbacks);
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    if (!prepare_translated_pso_desc(tr, geometry_rect, desc)) return nullptr;
    // Blend state as found in the pipeline's state block, else opaque. Depth-stencil state and
    // DSVFormat come from the stream PSO (or bound DSV), else disabled. Raster state comes from
    // the stream RASTERIZER / RASTERIZER1 subobject, else solid fill, no culling, depth clip on.
    desc.BlendState = blend;
    if (use_depth_stencil) desc.DepthStencilState = bound.depth_stencil;
    desc.SampleMask = ~0u;
    desc.RasterizerState = bound.has_rasterizer ? bound.rasterizer : x2w_startup::default_pso_rasterizer();
    desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.NumRenderTargets = pass.target_count;
    for (UINT i = 0; i < pass.target_count; ++i) desc.RTVFormats[i] = pass.target_formats[i];
    desc.DSVFormat = pso_dsv_format;
    desc.SampleDesc.Count = 1;
    ID3D12PipelineState* pipeline = nullptr;
    X2W_ZONE("desktop pipeline creation");
    HRESULT hr = E_FAIL;
    const bool injected = tr.native_candidate && x2w_local::env_on("X2W_TEST_NATIVE_GRAPHICS_PSO_FAILURE");
    if (!injected) {
        hr = device_of(the_device)->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pipeline));
        log("x2w-draw desktop pipeline for %016llx, %u targets (format %d) -> 0x%08lx (dsv %d, depth %d)", tr.key,
            pass.target_count, pass.target_count ? pass.target_formats[0] : 0, static_cast<unsigned long>(hr),
            static_cast<int>(pso_dsv_format), desc.DepthStencilState.DepthEnable ? 1 : 0);
        check_device("translated CreateGraphicsPipelineState", 0);
    }
    if (FAILED(hr) && pipeline) {
        pipeline->Release();
        pipeline = nullptr;
    }
    if (FAILED(hr) && tr.native_candidate) {
        // A native candidate whose shaders this device cannot turn into a PSO keeps the published pair usable.
        log("x2w-draw native graphics %016llx candidate pipeline failed 0x%08lx%s", tr.key,
            static_cast<unsigned long>(hr), injected ? " (injected)" : "");
        tr.candidate_pipeline_failed = true;
        if (!native_shaders_only()) return recover_published_pair(bound, tr, pass, rect, indexed_rect);
        log("x2w-draw native graphics %016llx no published disk pair in native-only mode", tr.key);
        return nullptr;
    }
    bound.pipelines[key] = pipeline;
    if (pipeline && !tr.revision) {
        wchar_t path[MAX_PATH];
        if (pso_recipe_path(path, tr.key)) {
            const x2w_startup::PsoRecipe recipe = x2w_startup::make_pso_recipe(
                tr.key, state_key, geometry_rect, use_depth_stencil, bound.has_rasterizer, desc);
            if (!append_pso_recipe(path, recipe)) {
                static LONG logged;
                if (first_calls(logged, 16)) log("x2w-draw pso recipe for %016llx was not written (directory, size limit or I/O)", tr.key);
            }
        }
    }
    return pipeline;
}

// Private shader-visible heap for the translated draws' tables, used as a ring.
constexpr UINT draw_heap_size = 1u << 18;
ID3D12DescriptorHeap* draw_heap;
Wrapper* draw_heap_device;
UINT draw_heap_increment;
volatile LONG draw_heap_cursor;

bool ensure_draw_heap(Wrapper* device)
{
    // The translated pipeline and upload ring are scoped to the current
    // startup render device. A list from another device cannot use this heap.
    if (!device || device != the_device) return false;
    if (draw_heap) return device == draw_heap_device;
    const D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, draw_heap_size, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    if (FAILED(device_of(the_device)->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&draw_heap)))) return false;
    draw_heap_device = device;
    draw_heap_increment = device_of(the_device)->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return true;
}

using DrawSamplerHeap = x2w_startup::ComPtr<ID3D12DescriptorHeap>;

struct TextureUpload {
    u64 hash = 0, generation = ~0ull;
    LONG checked_frame = -1000;
    bool done = false, tiled = false;
    ID3D12CommandList* pending_list = nullptr;
    u64 revision = 0;
    bool staged = false;       // the last upload attempt put the title memory into the desktop texture
    bool gpu_written = false;  // a list copy or resolve wrote the texture; its title memory is stale and must not be uploaded
};
std::unordered_map<ID3D12Resource*, TextureUpload>& texture_uploads() { static std::unordered_map<ID3D12Resource*, TextureUpload> m; return m; }
u64 address_upload_revision;

// A texture published in a newly supported console layout is not filled through the shared upload ring.
// The bounded ring can fill while a queue waits on a fence. Each such upload owns
// its upload buffer instead. The buffer and the texture it fills stay referenced by the recording,
// and by every submit of that recording until the queue it went to has completed the submit, as
// for the sampler heaps above.
struct AddressUpload {
    x2w_startup::ComPtr<ID3D12Resource> buffer, texture;
    u64 revision;
    bool pinned = false;
};
std::unordered_map<ID3D12CommandList*, std::vector<AddressUpload>> recorded_address_uploads;
struct SubmittedAddressUploads {
    x2w_startup::ComPtr<ID3D12Fence> fence;
    std::vector<AddressUpload> uploads;
};
std::vector<SubmittedAddressUploads> submitted_address_uploads;

// X2W_TEST_ADDRESS_UPLOAD_RING=1 (fixtures only): fill by-address textures from the shared upload ring,
// without the buffers above. The control of startup_address_console_gate runs with it.
bool address_uploads_from_ring()
{
    static const bool on = GetEnvironmentVariableW(L"X2W_TEST_ADDRESS_UPLOAD_RING", nullptr, 0) != 0;
    return on;
}

void discard_address_uploads(ID3D12CommandList* list)
{
    AcquireSRWLockExclusive(&draw_lock);
    const auto recorded = recorded_address_uploads.find(list);
    if (recorded != recorded_address_uploads.end()) {
        for (const auto& upload : recorded->second) {
            const auto state = texture_uploads().find(upload.texture.Get());
            if (state != texture_uploads().end() && state->second.pending_list == list) {
                state->second.done = false;
                state->second.pending_list = nullptr;
            }
        }
        recorded_address_uploads.erase(recorded);
    }
    ReleaseSRWLockExclusive(&draw_lock);
}

// draw_lock held. The lists have already been executed on this queue. Each submit takes its own
// references; they are dropped by a later call, once the fence signalled behind the submit has
// completed. A submit whose fence could not be made or signalled keeps its references.
void retire_address_uploads(ID3D12CommandQueue* queue, const std::vector<ID3D12CommandList*>& lists)
{
    static std::size_t peak, released;
    const std::size_t before = submitted_address_uploads.size();
    submitted_address_uploads.erase(std::remove_if(submitted_address_uploads.begin(),
        submitted_address_uploads.end(), [](const SubmittedAddressUploads& batch) {
            return batch.fence && batch.fence->GetCompletedValue() != 0;
        }), submitted_address_uploads.end());
    if (const std::size_t gone = before - submitted_address_uploads.size()) {
        released += gone;
        static LONG reports;
        if (first_calls(reports, 12))
            log("x2w-draw by-address uploads: %zu submits completed and released (%zu so far, %zu still pending, at most %zu pending)",
                gone, released, submitted_address_uploads.size(), peak);
    }
    for (auto* list : lists) {
        const auto it = recorded_address_uploads.find(list);
        if (it == recorded_address_uploads.end()) continue;
        for (const auto& upload : it->second) {
            const auto state = texture_uploads().find(upload.texture.Get());
            if (state == texture_uploads().end()) continue;
            // A recording that writes an older revision may be submitted again. When the
            // last write in a batch differs from the cache, make the next draw restage it.
            auto& cached = state->second;
            cached.done = cached.revision == upload.revision;
            if (cached.pending_list == list) cached.pending_list = nullptr;
        }
    }
    try {
        SubmittedAddressUploads batch;
        for (auto* list : lists) {
            const auto it = recorded_address_uploads.find(list);
            if (it == recorded_address_uploads.end()) continue;
            for (const auto& upload : it->second)
                if (!upload.pinned) batch.uploads.push_back(upload);
        }
        if (batch.uploads.empty()) return;
        x2w_startup::ComPtr<ID3D12Device> device;
        HRESULT hr = queue->GetDevice(IID_PPV_ARGS(&device));
        if (SUCCEEDED(hr)) hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&batch.fence));
        if (SUCCEEDED(hr)) hr = queue->Signal(batch.fence.Get(), 1);
        if (FAILED(hr)) {
            batch.fence.Reset();
            log("x2w-draw by-address upload retirement fence failed 0x%08lx", static_cast<unsigned long>(hr));
        }
        submitted_address_uploads.push_back(std::move(batch));
        peak = (std::max)(peak, submitted_address_uploads.size());
    } catch (const std::bad_alloc&) {
        // Execution already happened. Pin each affected resource once if bookkeeping fails.
        for (auto* list : lists) {
            const auto it = recorded_address_uploads.find(list);
            if (it == recorded_address_uploads.end()) continue;
            for (auto& upload : it->second) {
                if (upload.pinned) continue;
                upload.buffer->AddRef();
                upload.texture->AddRef();
                upload.pinned = true;
            }
        }
        log("x2w-draw by-address upload retirement storage exhausted; uploads pinned");
    }
}

bool resolve_draw_sampler(const x2w_startup::SamplerWords& words, D3D12_SAMPLER_DESC& sampler)
{
    if (words[0] != view_token_magic) {
        sampler = x2w_startup::dynamic_sampler(words);
        return true;
    }
    AcquireSRWLockShared(&note_lock);
    const auto& records = view_records();
    const bool valid = words[2] == 22 && words[1] < records.size() && records[words[1]].slot == 22 &&
                       records[words[1]].desc_bytes == sizeof(sampler);
    if (valid) std::memcpy(&sampler, records[words[1]].desc, sizeof(sampler));
    ReleaseSRWLockShared(&note_lock);
    return valid;
}

// draw_lock held.
bool prepare_draw_sampler_heap(Wrapper* self, Pass& pass, ID3D12GraphicsCommandList* list, bool reserved_fallback)
{
    auto snapshot = x2w_startup::snapshot_samplers(pass.title_samplers, reserved_fallback);
    if (!pass.title_samplers.address && pass.sampler_heap_wrapper) {
        AcquireSRWLockShared(&note_lock);
        for (const auto& heap : heap_infos()) {
            if (heap.wrapper != pass.sampler_heap_wrapper || !heap.shadow) continue;
            const UINT capacity = reserved_fallback ? x2w_startup::translated_sampler_fallback : x2w_startup::translated_sampler_count;
            snapshot.count = (std::min)(heap.count, capacity);
            for (UINT i = 0; i < snapshot.count; ++i) {
                if (!heap.shadow[i]) continue;
                snapshot.words[i] = {view_token_magic, heap.shadow[i] - 1, 22, 0};
                snapshot.readable.set(i);
            }
            break;
        }
        ReleaseSRWLockShared(&note_lock);
    }
    if (pass.sampler_snapshot && *pass.sampler_snapshot == snapshot) return true;
    x2w_startup::NullSamplerCounts counts;
    DrawSamplerHeap heap;
    const HRESULT hr = x2w_startup::create_sampler_snapshot_heap(device_of(the_device), snapshot,
        resolve_draw_sampler, heap.GetAddressOf(), counts);
    if (FAILED(hr)) {
        log("x2w-draw sampler heap creation failed 0x%08lx", static_cast<unsigned long>(hr));
        return false;
    }
    std::unique_ptr<x2w_startup::SamplerSnapshot> cached;
    try {
        cached = std::make_unique<x2w_startup::SamplerSnapshot>(std::move(snapshot));
        x2w_startup::ExclusiveNoteLock lock(allocator_lock);
        const auto recording = list_recordings.find(self);
        if (!self->own().list_open || self->own().real != list ||
            recording == list_recordings.end() || !recording->second)
            return false;
        recording->second->sampler_snapshots.push_back(heap);
    } catch (const std::bad_alloc&) {
        return false;
    }
    static LONG reports;
    if (first_calls(reports, 12))
        log("x2w-draw sampler heap: null_sampler_unbound=%u null_sampler_out_of_range=%u "
            "null_sampler_unreadable=%u null_sampler_invalid_token=%u",
            counts.unbound, counts.out_of_range, counts.unreadable, counts.invalid_token);
    pass.sampler_heap = std::move(heap);
    pass.sampler_snapshot = std::move(cached);
    return true;
}

// Fixture entry records a default sampler table through the translated draw path.
extern "C" __declspec(dllexport) BOOL x2w_d3d12_record_sampler_snapshot(void* guest_list)
{
    Wrapper* self = as_wrapper(guest_list);
    if (!self || self->own().kind != list_kind || !self->own().real || !the_device) return FALSE;
    x2w_startup::ExclusiveNoteLock lock(draw_lock);
    auto* list = static_cast<ID3D12GraphicsCommandList*>(self->own().real);
    Pass pass;
    if (!prepare_draw_sampler_heap(self, pass, list, false)) return FALSE;
    ID3D12DescriptorHeap* heaps[] = {pass.sampler_heap.Get()};
    list->SetDescriptorHeaps(1, heaps);
    return TRUE;
}

// Copies of title memory made for the current frame, found by (address, bytes). A title may rewrite the same
// address between two draws of one frame (a dynamic constant buffer, a reused vertex or index range), so an
// entry keeps the bytes it was made from and is reused only while the title's memory still matches them. The
// upload ring is write-combined memory that is slow to read, so the comparison is against this copy, not the ring.
struct FrameCopy {
    u64 address = 0;
    UploadReservation slice;
    std::vector<unsigned char> content;
};
std::unordered_map<u64, FrameCopy>& frame_copies() { static std::unordered_map<u64, FrameCopy> m; return m; }
LONG frame_copies_frame = -1;

// Callers have just probed that [address, address + bytes) is readable (readable_window), and draw_lock is held.
bool frame_copy(Wrapper* self, u64 address, std::size_t bytes, u64* offset, ID3D12Resource** resource)
{
    if (frame_copies_frame != frame_number) {
        frame_copies().clear();
        frame_copies_frame = frame_number;
    }
    const u64 key = address * 1099511628211ull ^ bytes;
    const auto* title = reinterpret_cast<const unsigned char*>(address);
    const auto found = frame_copies().find(key);
    const bool known = found != frame_copies().end() && found->second.address == address && found->second.content.size() == bytes;
    if (known && std::memcmp(found->second.content.data(), title, bytes) == 0) {
        const auto& slice = found->second.slice;
        AcquireSRWLockExclusive(&allocator_lock);
        for (unsigned i = 0; i < upload_chunks.size(); ++i) {
            auto& chunk = upload_chunks[i];
            if (chunk.resource == slice.resource && chunk.generation == slice.generation) {
                chunk.hold(self->own().upload_chunks, i);
                ReleaseSRWLockExclusive(&allocator_lock);
                *offset = slice.offset;
                if (resource) *resource = slice.resource;
                return true;
            }
        }
        ReleaseSRWLockExclusive(&allocator_lock);
    }
    const auto slice = reserve_upload_ring(self, bytes);
    if (!slice.mapped) return false;
    // Cache insertion and snapshot allocation are optional. Fill the ring directly if they fail.
    const unsigned char* source = title;
    try {
        std::vector<unsigned char> content(title, title + bytes);
        // Use the stored snapshot to fill the ring so the GPU bytes and subsequent comparisons agree.
        auto entry = frame_copies().insert_or_assign(key, FrameCopy{address, slice, std::move(content)});
        source = entry.first->second.content.data();
    } catch (const std::bad_alloc&) {
        // The ring slice is already reserved. The draw can proceed without another CPU allocation.
    }
    std::memcpy(slice.mapped, source, bytes);
    if (known) {
        static LONG refreshed;
        if (first_calls(refreshed, 4))
            log("x2w-draw frame copy of 0x%llx (%zu bytes) refreshed: the title changed it since an earlier draw of this frame", address, bytes);
    }
    *offset = slice.offset;
    if (resource) *resource = slice.resource;
    return true;
}

void buffer_view(D3D12_CPU_DESCRIPTOR_HANDLE dest, ID3D12Resource* buffer, u64 offset, std::size_t bytes)
{
    D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
    desc.Format = DXGI_FORMAT_R32_TYPELESS;
    desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    desc.Buffer.FirstElement = buffer ? offset / 4 : 0;
    desc.Buffer.NumElements = buffer ? static_cast<UINT>((bytes + 3) / 4) : 1;
    desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    device_of(the_device)->CreateShaderResourceView(buffer, &desc, dest);
}

// Texture contents. Linear backing uses desktop copyable footprints; an announced BC7 4 KiB
// surface must be detiled into the footprint first. A texture is uploaded on its first bind and
// again when its memory changed: XG copies announce themselves (x2w_d3d12_texture_written), and
// CPU-backed textures up to 32 MiB are also re-hashed for writes the title makes on its own.
// Recheck single-mip R8 and A8 planes on their first bind each frame and other textures every 15 frames.
// Targets and UAVs are GPU-written and never uploaded.
LONG textures_uploaded, texture_bytes_uploaded, textures_unreadable;
u64 hash_memory(const unsigned char* data, std::size_t bytes)
{
    u64 h = 0xcbf29ce484222325ull;
    const std::size_t words = bytes / 8;
    const u64* w = reinterpret_cast<const u64*>(data);
    for (std::size_t i = 0; i < words; ++i) h = (h ^ w[i]) * 0x100000001b3ull;
    for (std::size_t i = words * 8; i < bytes; ++i) h = (h ^ data[i]) * 0x100000001b3ull;
    return h;
}
bool list_wrote(Wrapper* list, ID3D12Resource* resource);  // list_copy.inl
bool upload_texture(Wrapper* self, Wrapper* resource, ID3D12Resource* texture)
{
    auto* const memory = static_cast<const unsigned char*>(resource->own().title_memory);
    auto* list = recording(self);
    const D3D12_RESOURCE_DESC desc = texture->GetDesc();
    const auto* original = resource_info(resource);
    const bool tiled_address = resource->own().tiled_address_srv;
    const bool console = tiled_address && original && console_layout_srv(original->console);
    const bool dedicated = console && !address_uploads_from_ring();
    // An address-only single-element texture (2D or 3D) uploads its one texel through the footprint path.
    const bool single = resource->own().tiled_address_srv && x2w_startup::single_element_bytes(desc) != 0;
    const bool uploadable = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
        desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || single ||
        (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && desc.DepthOrArraySize == 1 && desc.Height == 1);
    {
        static LONG reasons;
        if ((!memory || (desc.Flags & 0x7) || !uploadable) && !texture_uploads().count(texture) &&
            first_calls(reasons, 12)) {
            texture_uploads()[texture].done = true;
            log("x2w-draw texture not uploaded %p: %llux%u format %d flags 0x%x dim %d title memory %p", static_cast<void*>(texture),
                desc.Width, desc.Height, desc.Format, desc.Flags, desc.Dimension, static_cast<const void*>(memory));
        }
    }
    if (!memory || !list || !uploadable) return !console;
    if (list_wrote(self, texture)) return !console;  // this recording's own copy; not yet submitted
    if (const auto written_by_gpu = texture_uploads().find(texture); written_by_gpu != texture_uploads().end() && written_by_gpu->second.gpu_written) return !console;
    if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) return !console;
    const UINT mips = desc.MipLevels ? desc.MipLevels : 1;
    // For Texture3D, depth slices are carried in Footprint.Depth and spanned by SliceFootprints::bytes().
    const UINT slices = (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || !desc.DepthOrArraySize) ? 1 : desc.DepthOrArraySize;
    if (mips > 15) return !console;
    const x2w_startup::SliceFootprints plan(device_of(the_device), desc, mips);
    const UINT64 slice_total = plan.size;
    if (slice_total == ~0ull || !slice_total) return !console;
    const u64 stride = (slice_total + 0xFFFF) & ~u64{0xFFFF};
    TextureUpload* cached;
    try {
        cached = &texture_uploads()[texture];
    } catch (const std::bad_alloc&) {
        if (!console) throw;
        return false;
    }
    TextureUpload& state = *cached;
    TextureWrite written;
    AcquireSRWLockShared(&written_lock);
    if (const auto found = written_textures().find(reinterpret_cast<u64>(memory)); found != written_textures().end())
        written = found->second;
    ReleaseSRWLockShared(&written_lock);
    const bool tiled_chain = original && x2w_startup::bc64::supports(original->console);
    // Any other texture slot 70 publishes holds its texels in the console layout its description names
    // (gfx10_layout.h, address_texture.h).
    const bool tiled_bc7 = !tiled_chain && !tiled_address && written.bc7_width != 0;
    // Placed sampled BC7 surfaces can carry the same 64 KiB display layout as an address-only SRV.
    // GPU-authored resources have already returned above; only detile the CPU backing on upload.
    const bool placed_display_bc7 = !tiled_address && original && desc.MipLevels == 1 &&
        desc.DepthOrArraySize == 1 && desc.Format == DXGI_FORMAT_BC7_UNORM &&
        x2w_startup::gfx10::swizzle_mode(original->console) == 10 && console_layout_srv(original->console);
    const bool detile_console = console || placed_display_bc7;
    const bool tiled = tiled_bc7 || tiled_address || tiled_chain || placed_display_bc7;
    std::optional<x2w_startup::gfx10::Layout> console_layout;
    if (detile_console) console_layout.emplace(original->console);
    const auto generation = written.generation;
    const x2w_startup::Bc16Surface surface(tiled_bc7 ? written.bc7_width : static_cast<UINT>(desc.Width),
                                         tiled_bc7 ? written.bc7_height : desc.Height);
    if (tiled_bc7 && !placed_display_bc7) {
        if (!original || !x2w_startup::supports_bc7_4k_s(original->console) ||
            original->console.Width != written.bc7_width || original->console.Height != written.bc7_height ||
            desc.Format != DXGI_FORMAT_BC7_UNORM || desc.Width != surface.columns * surface.block_texels ||
            desc.Height != surface.rows * surface.block_texels) return true;
    }
    if (tiled && !tiled_chain && !single && !detile_console && (plan.count != 1 || plan.rows[0] != surface.rows ||
                  plan.row_bytes[0] != u64{surface.columns} * surface.block_bytes)) return true;
    if (detile_console) {
        // The desktop footprints must hold exactly the elements the console layout addresses.
        if (console_layout->mips != mips || console_layout->slices != slices || plan.count != mips) return false;
        for (UINT i = 0; i < mips; ++i)
            if (!plan.bytes(i) || plan.rows[i] != console_layout->rows(i) ||
                plan.placed[i].Footprint.Depth != console_layout->layers(i) ||
                plan.row_bytes[i] != u64{console_layout->columns(i)} * console_layout->bytes_per_element) return false;
    }
    // A texture given the 4 KiB allocation answer is read in the compact plan XG describes and writes for it
    // (small_texture_4k.h); its rows must be the footprint's rows, level by level. Address-only textures
    // (single-element, or a console layout named in Layout) are tiled and keep their own paths.
    x2w_startup::SmallTexturePlan compact;
    const bool is_compact = original && !tiled && x2w_startup::small_texture_4k_plan(original->console, compact);
    if (is_compact) {
        bool rows_match = compact.levels == plan.count;
        for (UINT i = 0; rows_match && i < plan.count; ++i)
            rows_match = compact.level[i].rows == plan.rows[i] && compact.level[i].row_bytes == plan.row_bytes[i];
        if (!rows_match) return true;
    }
    const u64 total = tiled_chain ? x2w_startup::bc64::Chain(original->console).bytes() : detile_console ? console_layout->bytes()
        : tiled && !single ? surface.size() : is_compact ? compact.bytes : stride * (slices - 1) + slice_total;
    const bool announced = state.generation != generation;
    const UINT elapsed = static_cast<UINT>(frame_number) - static_cast<UINT>(state.checked_frame);
    // A single texel (at most 16 bytes) is rehashed on every bind, so a write between two draws is seen.
    const bool recheck = single || ((tiled_address || tiled_chain) ? elapsed != 0
        : x2w_startup::recheck_cpu_texture(desc, total, elapsed));
    const bool reusable = state.done && (!state.pending_list || state.pending_list == list);
    if (reusable && !announced && !recheck) return true;
    if (readable_window(reinterpret_cast<u64>(memory), static_cast<std::size_t>(total)) < total) {
        if (!state.done) InterlockedIncrement(&textures_unreadable);
        if (console) return false;
        state.done = true;
        state.staged = false;
        state.generation = generation;
        return true;
    }
    if (!console) state.checked_frame = frame_number;
    const u64 hash = hash_memory(memory, static_cast<std::size_t>(total));
    if (reusable && hash == state.hash && state.tiled == tiled) {
        state.checked_frame = frame_number;
        state.generation = generation;
        return true;
    }
    constexpr u64 placement = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    x2w_upload::Page owned;
    if (dedicated) {
        u64 bytes = 0;
        for (UINT i = 0; i < mips; ++i) bytes += (plan.bytes(i) + placement - 1) & ~(placement - 1);
        bytes *= slices;
        if (FAILED(x2w_upload::make_page(device_of(the_device), bytes, owned))) return false;
        // Store the owning reference before issuing any D3D12 commands that name the buffer.
        try {
            recorded_address_uploads[list].push_back({owned.resource, texture, ++address_upload_revision});
        } catch (const std::bad_alloc&) {
            return false;
        }
        std::memset(owned.cpu, 0, static_cast<std::size_t>(bytes));
    }
    state.staged = false;
    require_state(self, texture, D3D12_RESOURCE_STATE_COPY_DEST);
    if (detile_console) {
        for (UINT slice = 0; slice < slices; ++slice) {
            for (UINT i = 0; i < mips; ++i) {
                const u64 bytes = plan.bytes(i);
                u64 offset = owned.cursor;
                ID3D12Resource* chunk = nullptr;
                unsigned char* rows = owned.cpu ? owned.cpu + offset : nullptr;
                if (owned.cpu) {
                    owned.cursor += (bytes + placement - 1) & ~(placement - 1);
                } else {
                    rows = reserve_upload_ring(self, static_cast<std::size_t>(bytes), &offset, &chunk);
                    if (!rows || !chunk) {
                        state.done = false;
                        return false;
                    }
                    std::memset(rows, 0, static_cast<std::size_t>(bytes));
                }
                // The depth layers of a volume follow one another, rows[i] rows apart.
                console_layout->detile(i, slice, memory, rows, plan.placed[i].Footprint.RowPitch,
                                       std::size_t{plan.placed[i].Footprint.RowPitch} * plan.rows[i]);
                plan.upload(list, texture, owned.cpu ? owned.resource.Get() : chunk, mips, slices, slice, i, offset);
            }
        }
        if (dedicated) {
            state.pending_list = list;
            state.revision = address_upload_revision;
        }
    } else if (tiled_chain) {
        const x2w_startup::bc64::Chain chain(original->console);
        for (UINT slice = 0; slice < slices; ++slice) {
            for (UINT i = 0; i < mips; ++i) {
                const u64 bytes = plan.bytes(i);
                u64 offset = 0;
                ID3D12Resource* chunk = nullptr;
                auto* rows = reserve_upload_ring(self, static_cast<std::size_t>(bytes), &offset, &chunk);
                if (!rows || !chunk) {
                    state.done = false;
                    return true;
                }
                std::memset(rows, 0, static_cast<std::size_t>(bytes));
                chain.copy<false>(i, slice, rows, memory, plan.placed[i].Footprint.RowPitch);
                plan.upload(list, texture, chunk, mips, slices, slice, i, offset);
            }
        }
    } else if (tiled && !single) {
        u64 offset = 0;
        const auto bytes = plan.bytes(0);
        ID3D12Resource* chunk = nullptr;
        auto* rows = reserve_upload_ring(self, static_cast<std::size_t>(bytes), &offset, &chunk);
        if (!rows || !chunk) {
            state.done = false;
            return true;
        }
        std::memset(rows, 0, static_cast<std::size_t>(bytes));
        surface.detile(memory, rows, plan.placed[0].Footprint.RowPitch);
        plan.upload(list, texture, chunk, 1, 1, 0, 0, offset);
    } else {
        for (UINT s = 0; s < slices; ++s)
            for (UINT i = 0; i < plan.count; ++i) {
                const auto& fp = plan.placed[i];
                const u64 bytes = plan.bytes(i);
                u64 offset = 0;
                ID3D12Resource* chunk = nullptr;
                if (is_compact) {
                    auto* const rows = reserve_upload_ring(self, static_cast<std::size_t>(bytes), &offset, &chunk);
                    if (!rows || !chunk) {
                        state.done = false;
                        return true;
                    }
                    const auto& level = compact.level[i];
                    for (u64 y = 0; y < level.rows; ++y)
                        std::memcpy(rows + y * fp.Footprint.RowPitch, memory + level.offset + y * level.row_bytes,
                                    static_cast<std::size_t>(level.row_bytes));
                } else if (!ring_copy(self, reinterpret_cast<u64>(memory) + stride * s + fp.Offset, static_cast<std::size_t>(bytes), &offset, &chunk) || !chunk) {
                    state.done = false;
                    return true;
                }
                plan.upload(list, texture, chunk, mips, slices, s, i, offset);
            }
    }
    state.hash = hash;
    state.generation = generation;
    state.checked_frame = frame_number;
    state.tiled = tiled;
    state.done = true;
    state.staged = true;
    InterlockedIncrement(&textures_uploaded);
    InterlockedExchangeAdd(&texture_bytes_uploaded, static_cast<LONG>(total >> 10));
    static LONG shown;
    if (first_calls(shown, 12))
        log("x2w-draw texture upload %p %llux%u x%u mips %u format %d from %p (%llu KiB)%s%s", static_cast<void*>(texture), desc.Width,
            desc.Height, slices, mips, desc.Format, static_cast<const void*>(memory), total >> 10, announced ? " (announced write)" : "",
            is_compact ? " (compact plan of the 4 KiB allocation answer)" : "");
    return true;
}

// Per-draw dumps (X2W_DRAW_DUMP_FRAME=<frame>, X2W_DRAW_DUMP_DIR=<folder>): during that frame, render
// target 0 is copied to a readback buffer after each translated draw (at most 48).
// Poll the fence of the queue that actually executed the recording before writing its image.
using x2w_startup::DrawDump;
LONG draw_dump_frame()
{
    static const LONG frame = [] {
        char value[16]{};
        return GetEnvironmentVariableA("X2W_DRAW_DUMP_FRAME", value, sizeof(value)) ? std::atol(value) : 0L;
    }();
    return frame;
}
struct DrawDumpPixel {
    bool enabled{};
    UINT x{}, y{};
};
// X2W_DRAW_DUMP_PIXEL=<x>,<y>: keep one texel after each translated draw of the dumped frame
// instead of the whole target. The report names the draw ordinal, the manifest key and the value.
DrawDumpPixel draw_dump_pixel()
{
    static const DrawDumpPixel pixel = [] {
        DrawDumpPixel value{};
        char text[64]{};
        if (!GetEnvironmentVariableA("X2W_DRAW_DUMP_PIXEL", text, sizeof(text))) return value;
        unsigned x = 0, y = 0;
        char trailing = 0;
        if (std::sscanf(text, "%u,%u%c", &x, &y, &trailing) != 2) return value;
        value.enabled = true;
        value.x = x;
        value.y = y;
        return value;
    }();
    return pixel;
}
void draw_dump_after(Wrapper* self, ID3D12GraphicsCommandList* list, u64 key, UINT count)
{
    Pass& pass = pass_of(self);
    const LONG wanted = draw_dump_frame();
    const DrawDumpPixel pixel = draw_dump_pixel();
    if (!wanted || !pass.target0 || draw_dumps().full()) return;
    if (frame_number < wanted || frame_number > wanted + 1) {
        static const u64 sample_key = probe_key("X2W_DRAW_DUMP_SAMPLE_KEY");
        static LONG last{};
        if (!sample_key || key != sample_key || !pixel.enabled || frame_number < wanted ||
            frame_number % 24 || InterlockedExchange(&last, frame_number) == frame_number) return;
    }
    const D3D12_RESOURCE_DESC desc = pass.target0->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1 ||
        (!x2w_draw_bmp::supported(desc.Format) && !(pixel.enabled && x2w_startup::pixel_history_supported(desc.Format)))) return;
    if (pixel.enabled && (pixel.x >= desc.Width || pixel.y >= desc.Height)) return;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT rows = 0;
    UINT64 row_bytes = 0, total = 0;
    if (pixel.enabled) {
        footprint.Footprint = {desc.Format, 1, 1, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
        rows = 1;
        total = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
    } else {
        device_of(the_device)->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, &rows, &row_bytes, &total);
    }
    const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC buffer{};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Width = total;
    buffer.Height = 1;
    buffer.DepthOrArraySize = 1;
    buffer.MipLevels = 1;
    buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* readback = nullptr;
    if (FAILED(device_of(the_device)->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                              IID_PPV_ARGS(&readback)))) return;
    x2w_budget::committed(device_of(the_device), readback, D3D12_HEAP_TYPE_READBACK);
    DrawDump dump{};
    dump.buffer.Attach(readback);
    dump.footprint = footprint;
    dump.rows = rows;
    dump.key = key;
    dump.count = count;
    dump.format = desc.Format;
    dump.frame = frame_number;
    dump.pixel = pixel.enabled;
    dump.pixel_x = pixel.x;
    dump.pixel_y = pixel.y;
    if (!draw_dumps().record(list, std::move(dump))) return;
    require_state(self, pass.target0, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION target{readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    target.PlacedFootprint = footprint;
    D3D12_TEXTURE_COPY_LOCATION source{pass.target0, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    source.SubresourceIndex = 0;
    if (pixel.enabled) {
        const D3D12_BOX box{pixel.x, pixel.y, 0, pixel.x + 1, pixel.y + 1, 1};
        list->CopyTextureRegion(&target, 0, 0, 0, &source, &box);
    } else {
        list->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
    }
    require_state(self, pass.target0, D3D12_RESOURCE_STATE_RENDER_TARGET);
}
void draw_dump_flush()
{
    if (!draw_dump_frame()) return;
    auto completed = draw_dumps().take_completed();
    completed.erase(std::remove_if(completed.begin(), completed.end(), [](const DrawDump& d) {
        if (d.rows || d.format != DXGI_FORMAT_UNKNOWN) return false;
        void* data{};
        if (SUCCEEDED(d.buffer->Map(0, nullptr, &data))) {
            const auto* w = static_cast<const UINT*>(data);
            log("x2w-argument-probe gpu frame=%ld event=%u key=%016llx data=%08x,%08x,%08x", d.frame, d.count, d.key,
                w[0], d.count == 17 ? 0 : w[1], d.count == 17 ? 0 : w[2]);
            D3D12_RANGE empty{}; d.buffer->Unmap(0,&empty);
        }
        return true;
    }),completed.end());
    if (completed.empty()) return;
    char folder[MAX_PATH] = ".";
    GetEnvironmentVariableA("X2W_DRAW_DUMP_DIR", folder, sizeof(folder));
    if (draw_dump_pixel().enabled) {
        static std::vector<x2w_startup::PixelHistorySample> samples;
        std::sort(completed.begin(), completed.end(), [](const DrawDump& a, const DrawDump& b) { return a.index < b.index; });
        for (const DrawDump& dump : completed) {
            void* mapped = nullptr;
            if (FAILED(dump.buffer->Map(0, nullptr, &mapped))) continue;
            x2w_startup::PixelHistorySample sample{};
            sample.draw = dump.index;
            sample.frame = dump.frame;
            sample.x = dump.pixel_x;
            sample.y = dump.pixel_y;
            sample.key = dump.key;
            sample.count = dump.count;
            sample.format = dump.format;
            x2w_startup::pixel_history_decode(sample, static_cast<const unsigned char*>(mapped) + dump.footprint.Offset);
            const D3D12_RANGE no_writes{};
            dump.buffer->Unmap(0, &no_writes);
            samples.push_back(sample);
        }
        std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) { return a.draw < b.draw; });
        const bool written = x2w_startup::pixel_history_write(folder, samples.data(), samples.size());
        log("x2w-draw pixel history: %s %zu samples at %s", written ? "wrote" : "could not write", samples.size(), folder);
        return;
    }
    int written = 0;
    for (const DrawDump& dump : completed) {
        const int index = static_cast<int>(dump.index);
        void* mapped = nullptr;
        if (FAILED(dump.buffer->Map(0, nullptr, &mapped))) continue;
        char path[MAX_PATH + 64];
        std::snprintf(path, sizeof(path), "%s\\draw_%02d_%016llx_%u.bmp", folder, index, dump.key, dump.count);
        if (FILE* file = std::fopen(path, "wb")) {
            const auto& fp = dump.footprint.Footprint;
            const auto* pixels = static_cast<const unsigned char*>(mapped) + dump.footprint.Offset;
            const bool complete = x2w_draw_bmp::write(file, pixels, fp.Width, dump.rows, fp.RowPitch, dump.format);
            if (std::fclose(file) == 0 && complete) ++written;
            else std::remove(path);
        }
        const D3D12_RANGE no_writes{};
        dump.buffer->Unmap(0, &no_writes);
    }
    log("x2w-draw per-draw dump: %d of %zu completed target copies written to %s", written, completed.size(), folder);
}

// The view dimension a manifest texture kind declares (Translation::Srv::kind 1 to 5).
D3D12_SRV_DIMENSION translated_view_dimension(int kind)
{
    return kind == 1 ? D3D12_SRV_DIMENSION_TEXTURE2D : kind == 2 ? D3D12_SRV_DIMENSION_TEXTURE2DARRAY :
           kind == 4 ? D3D12_SRV_DIMENSION_TEXTURE1D : kind == 5 ? D3D12_SRV_DIMENSION_TEXTURECUBE :
                       D3D12_SRV_DIMENSION_TEXTURE3D;
}

bool d16_srvs_ready(const Translation& tr, const Pass& pass, std::uint32_t (&d16_unorm16)[32])
{
    if (!tr.d16_srvs.any()) return true;
    const auto refuse = [&](UINT slot, const char* reason, int detail) {
        static LONG refused;
        if (first_calls(refused, 6))
            log("x2w-draw %016llx srv %u: d16 exact refused (%s %d)", tr.key, slot, reason, detail);
        return false;
    };
    for (UINT i = 0; i < tr.srvs.size(); ++i) {
        if (!tr.d16_srvs.requires_exact(i)) continue;
        const Translation::Srv& srv = tr.srvs[i];
        if (srv.kind < 1 || srv.kind > 4 || srv.source != 0 || srv.a < 0 || srv.a >= 16 || srv.b < 0)
            return refuse(i, "non-table texture binding", srv.kind);
        const auto dimension = translated_view_dimension(srv.kind);
        const u64 entry = pass.view_tables[srv.a].record(static_cast<u64>(srv.b), 32);
        std::uint32_t words[8] = {};
        if (!entry || !x2w_local::readable(reinterpret_cast<const void*>(entry), 32))
            return refuse(i, "unreadable table entry", srv.a);
        std::memcpy(words, reinterpret_cast<const void*>(entry), 32);
        if (words[0] != view_token_magic) return refuse(i, "missing view token", 0);
        ViewRecord record{};
        const bool known = token_view(words, record);
        if (!known || record.slot != 18) return refuse(i, "view slot", static_cast<int>(record.slot));
        Wrapper* resource = as_wrapper(reinterpret_cast<const void*>(record.resource));
        ID3D12Resource* texture = sampled_address_texture(resource);
        if (!texture) return refuse(i, "missing texture resource", 0);
        if (x2w_startup::packed_stand_in_of(texture) != DXGI_FORMAT_UNKNOWN)
            return refuse(i, "packed stand-in resource", static_cast<int>(x2w_startup::packed_stand_in_of(texture)));
        const D3D12_RESOURCE_DESC tex_desc = texture->GetDesc();
        if (srv.kind == 4 && (tex_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D || tex_desc.DepthOrArraySize != 1))
            return refuse(i, "1D resource mismatch", static_cast<int>(tex_desc.Dimension));
        const auto* original = resource_info(resource);
        DXGI_FORMAT effective = original ? original->console.Format : tex_desc.Format;
        if (record.desc_bytes >= 40) {
            D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
            std::memcpy(&desc, record.desc, 40);
            if (desc.ViewDimension != dimension)
                return refuse(i, "view dimension", static_cast<int>(desc.ViewDimension));
            if (desc.Format != DXGI_FORMAT_UNKNOWN) effective = desc.Format;
        } else if (record.desc_bytes == 0) {
            const bool dim_ok =
                (srv.kind == 1 && tex_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && tex_desc.DepthOrArraySize == 1) ||
                (srv.kind == 2 && tex_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D) ||
                (srv.kind == 3 && tex_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) ||
                (srv.kind == 4 && tex_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && tex_desc.DepthOrArraySize == 1);
            if (!dim_ok) return refuse(i, "default view dimension", static_cast<int>(tex_desc.Dimension));
        } else {
            return refuse(i, "truncated view desc", static_cast<int>(record.desc_bytes));
        }
        const auto mode = x2w_startup::d16_srv_mode(effective);
        if (mode == x2w_startup::D16SrvMode::refused)
            return refuse(i, "format", static_cast<int>(effective));
        d16_unorm16[i] = mode == x2w_startup::D16SrvMode::unorm16 ? 1u : 0u;
    }
    return true;
}

// FXC keeps unused entry declarations in reflection. Check actual uses so a
// generated shader which reads the draw's start vertex or instance is refused.
bool indirect_shader_entry(ID3DBlob* blob, const Translation& translation, bool indexed = false)
{
    x2w_startup::ComPtr<ID3D12ShaderReflection> shader;
    if (!blob || FAILED(D3DReflect(blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(shader.GetAddressOf())))) return false;
    D3D12_SHADER_DESC desc{};
    if (FAILED(shader->GetDesc(&desc)) || ((desc.Version >> 4) & 0xf) != 5) return false;
    for (UINT binding = 0; binding < desc.BoundResources; ++binding) {
        D3D12_SHADER_INPUT_BIND_DESC input{};
        if (FAILED(shader->GetResourceBindingDesc(binding, &input))) return false;
        if (input.Type != D3D_SIT_CBUFFER) continue;
        if (!input.Name || std::strcmp(input.Name, "entry") || input.Space || input.BindPoint || input.BindCount != 1) return false;
        auto* buffer = shader->GetConstantBufferByName(input.Name);
        D3D12_SHADER_BUFFER_DESC cb{};
        if (!buffer || FAILED(buffer->GetDesc(&cb))) return false;
        for (UINT i = 0; i < cb.Variables; ++i) {
            D3D12_SHADER_VARIABLE_DESC var{};
            if (FAILED(buffer->GetVariableByIndex(i)->GetDesc(&var))) return false;
            if (!(var.uFlags & D3D_SVF_USED)) continue;
            const auto word = var.StartOffset / sizeof(UINT);
            char name[16];
            std::snprintf(name, sizeof(name), "ud%u", static_cast<unsigned>(word));
            if (var.StartOffset % sizeof(UINT) || var.Size != sizeof(UINT) || word >= translation.uds.size() ||
                !var.Name || std::strcmp(var.Name, name)) return false;
            const auto& ud = translation.uds[word];
            if (indexed && ud.kind == Translation::base_vertex) continue;
            if (ud.kind == Translation::stride && ud.a >= 0 && static_cast<std::size_t>(ud.a) < translation.srvs.size() &&
                (translation.srvs[ud.a].source == 0 || (indexed && translation.srvs[ud.a].source == 1)) &&
                translation.srvs[ud.a].kind == 0) continue;
            if (ud.kind != Translation::root_constant && ud.kind != Translation::rect && ud.kind != Translation::d16_unorm16 && ud.kind != Translation::desc_word3)
                return false;
        }
    }
    return true;
}

namespace indirect_refusal_code {
constexpr const char* pipeline_or_target_unavailable = "pipeline_or_target_unavailable";
constexpr const char* translation_not_ready = "translation_not_ready";
constexpr const char* d16_srv_not_ready = "d16_srv_not_ready";
constexpr const char* formatted_buffer_not_ready = "formatted_buffer_not_ready";
constexpr const char* missing_guest_root = "missing_guest_root";
constexpr const char* live_compute_pipeline = "live_compute_pipeline";
constexpr const char* unsupported_resource_or_entry = "unsupported_resource_or_entry";
constexpr const char* indexed_rect_unavailable = "indexed_rect_unavailable";
constexpr const char* pipeline_unavailable = "pipeline_unavailable";
constexpr const char* sampler_heap_unavailable = "sampler_heap_unavailable";
constexpr const char* sampled_texture_mismatch = "sampled_texture_mismatch";
constexpr const char* sampled_texture_unbindable = "sampled_texture_unbindable";
constexpr const char* incomplete_vertex_stream = "incomplete_vertex_stream";
constexpr const char* incomplete_table_buffer = "incomplete_table_buffer";
constexpr const char* indexed_validation_failed = "indexed_validation_failed";
constexpr const char* read_only_depth_write = "read_only_depth_write";
}  // namespace indirect_refusal_code

struct TranslatedIndirectDraw {
    ID3D12CommandSignature* signature;
    ID3D12Resource* argument;
    u64 offset;
    IndirectIndexView indices;
    u64 shader_key = 0;
    // The text until a gate calls set_refusal (a gate that only sets refusal_code keeps it).
    static constexpr const char* unnamed_refusal = "translated pipeline or target unavailable";
    const char* refusal = unnamed_refusal;
    const char* refusal_code = indirect_refusal_code::pipeline_or_target_unavailable;

    // Keep prose refusal text and census code updated together.
    void set_refusal(const char* message, const char* code)
    {
        refusal = message;
        refusal_code = code;
    }
};

struct IndexedValidationPipeline {
    x2w_startup::ComPtr<ID3D12Device> device;
    x2w_startup::ComPtr<ID3D12RootSignature> root;
    x2w_startup::ComPtr<ID3D12PipelineState> pipeline;

    // Lifetime boundary: this record owns the device it was built for, its root signature and its
    // pipeline, from the first validation that asked for them until the module that holds it is
    // unloaded. It is a function-local static in indexed_validation_pipeline() below, so it is destroyed
    // during that module's CRT teardown (startup_stubs/d3d12_teardown.h). On process exit the display
    // driver may already be stopped and releasing a pipeline state then fails inside it (amdxc64, #2572),
    // so the three references are detached and nothing reaches the driver. FreeLibrary keeps the process
    // and the driver alive: no flag, and the members above release their objects normally.
    ~IndexedValidationPipeline()
    {
        if (!x2w_startup::d3d12_process_terminating) return;
        device.Detach();
        root.Detach();
        pipeline.Detach();
    }
};

IndexedValidationPipeline& indexed_validation_pipeline(ID3D12Device* device)
{
    // Hold the compute pipeline for the life of the shim and keep incompatible devices out of the route.
    static IndexedValidationPipeline validation = [device] {
        IndexedValidationPipeline result;
        result.device = device;
        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.Num32BitValues = 8;
        params[1].ParameterType = params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].Descriptor.ShaderRegister = 1;
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        const D3D12_ROOT_SIGNATURE_DESC desc{4, params};
        x2w_startup::ComPtr<ID3DBlob> signature, code;
        HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &signature, nullptr);
        if (SUCCEEDED(hr)) hr = device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(),
                                                            IID_PPV_ARGS(&result.root));
        if (SUCCEEDED(hr)) hr = D3DCompile(x2w_startup::indexed_indirect_guard, sizeof(x2w_startup::indexed_indirect_guard) - 1,
                                           "indexed indirect validation", nullptr, nullptr, "guard", "cs_5_0", 0, 0, &code, nullptr);
        if (SUCCEEDED(hr)) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline{};
            pipeline.pRootSignature = result.root.Get();
            pipeline.CS = {code->GetBufferPointer(), code->GetBufferSize()};
            hr = device->CreateComputePipelineState(&pipeline, IID_PPV_ARGS(&result.pipeline));
        }
        if (FAILED(hr)) log("x2w-render translated indexed argument validation setup failed 0x%08lx", static_cast<unsigned long>(hr));
        return result;
    }();
    return validation;
}

ID3D12Resource* validate_indexed_arguments(Wrapper* self, ID3D12GraphicsCommandList* list, Translation& translation,
                                         const TranslatedIndirectDraw& draw, UINT vertices)
{
    auto* device = device_of(self->own().list_device);
    auto& compute = indexed_validation_pipeline(device);
    if (compute.device.Get() != device || !compute.pipeline) return nullptr;
    if (!translation.indexed_signature) {
        D3D12_INDIRECT_ARGUMENT_DESC fields[2]{};
        fields[0].Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
        fields[0].Constant = {0, static_cast<UINT>(translation.indirect_base_word), 1};
        fields[1].Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
        const D3D12_COMMAND_SIGNATURE_DESC signature{24, 2, fields, 0};
        if (FAILED(device->CreateCommandSignature(&signature, translation.root, IID_PPV_ARGS(&translation.indexed_signature))))
            return nullptr;
    }
    const auto argument_desc = draw.argument->GetDesc();
    const auto index_desc = draw.indices.resource->GetDesc();
    if (argument_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || index_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
        (index_desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) || (argument_desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
        argument_desc.Width > UINT_MAX || index_desc.Width > UINT_MAX || draw.offset > UINT_MAX || draw.indices.offset > UINT_MAX)
        return nullptr;

    const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC buffer{};
    buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    buffer.Width = 28;
    buffer.Height = buffer.DepthOrArraySize = buffer.MipLevels = buffer.SampleDesc.Count = 1;
    buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    buffer.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    x2w_startup::ComPtr<ID3D12Resource> scratch;
    if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                               IID_PPV_ARGS(&scratch)))) return nullptr;
    const auto keep = [&] {
        AcquireSRWLockExclusive(&allocator_lock);
        const auto found = list_recordings.find(self);
        bool retained = false;
        if (found != list_recordings.end() && found->second) {
            try {
                found->second->indexed_validation.push_back(scratch);
                retained = true;
            } catch (const std::bad_alloc&) {
            }
        }
        ReleaseSRWLockExclusive(&allocator_lock);
        return retained;
    };
    if (!keep()) return nullptr;

    auto* indices = draw.indices.resource;
    const auto before = [&](ID3D12Resource* resource) {
        for (const auto& state : pass_of(self).states)
            if (state.first == resource) return state.second;
        return D3D12_RESOURCE_STATE_COMMON;
    };
    const auto argument_previous = before(draw.argument);
    const auto index_previous = before(indices);
    require_state(self, draw.argument, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (indices != draw.argument && !draw.indices.upload)
        require_state(self, indices, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    require_state(self, scratch.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    const UINT bounds[]{static_cast<UINT>(draw.offset), static_cast<UINT>(argument_desc.Width), static_cast<UINT>(draw.indices.offset),
        draw.indices.view.SizeInBytes, static_cast<UINT>(index_desc.Width), draw.indices.view.Format == DXGI_FORMAT_R16_UINT ? 2u : 4u,
        vertices, 0};
    list->SetPipelineState(compute.pipeline.Get());
    list->SetComputeRootSignature(compute.root.Get());
    list->SetComputeRoot32BitConstants(0, 8, bounds, 0);
    list->SetComputeRootShaderResourceView(1, draw.argument->GetGPUVirtualAddress());
    list->SetComputeRootShaderResourceView(2, indices->GetGPUVirtualAddress());
    list->SetComputeRootUnorderedAccessView(3, scratch->GetGPUVirtualAddress());
    dred_marker(list, "validate", translation.key);
    list->Dispatch(1, 1, 1);
    require_state(self, scratch.Get(), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    if (draw.argument != indices && argument_previous != D3D12_RESOURCE_STATE_COMMON)
        require_state(self, draw.argument, argument_previous);
    constexpr auto shader_reads = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    if (!draw.indices.upload)
        require_state(self, indices, (index_previous & shader_reads) | D3D12_RESOURCE_STATE_INDEX_BUFFER);

    // The clamp changes the native compute root and invalidates its arguments.
    // In render mode slot 43 is the forwarded compute parameter setter.
    restore_compute_root(pass_of(self), list);
    return scratch.Get();
}

struct IndirectBufferView {
    ID3D12Resource* resource = nullptr;
    u64 offset = 0, bytes = 0;
    UINT stride = 0;
    bool upload = false;
    int source = 0;  // 0 aliased or any other backing, 1 a GPU copy this list made (X2W_TRANSLATED_INDIRECT_COPY_RANGES) or a GPU-written backing, 2 a snapshot of title memory, 3 zeros for a null descriptor, 4 a placed material backing refreshed from title memory at submit
    u64 snapshot_address = 0;  // title address for a pending snapshot (source 2 with no resource)
};

struct PlacedInputContext { u64 key; unsigned index; int source, slot; };
void diag_placed_refusal(Wrapper* self, ID3D12Resource* resource,
                         u64 offset, u64 bytes, const PlacedInputContext* context)
{
    if (!diag_placed_input_on() || !context || !resource) return;
    static std::map<std::pair<u64, unsigned>, unsigned> counts;
    unsigned uav = 0, clear = 0;
    {
        std::lock_guard<std::mutex> guard(placed_input_diag_lock);
        auto key = std::make_pair(context->key, context->index);
        auto it = counts.find(key);
        if (it == counts.end()) {
            if (counts.size() >= 4096) return;
            it = counts.emplace(key, 0).first;
        }
        if (it->second >= 4) return;
        ++it->second;
        auto touch = placed_input_touches.find(resource);
        if (touch != placed_input_touches.end()) { uav = touch->second.uav; clear = touch->second.clear; }
    }
    unsigned same = 0, copies = 0;
    std::string bounds;
    for (const auto& range : pass_of(self).copied_gpu_ranges) {
        if (range.resource == resource) {
            if (same < 8) {
                char part[80];
                std::snprintf(part, sizeof(part), "[0x%llx,0x%llx)", range.offset, range.offset + range.bytes);
                if (!bounds.empty()) bounds += ",";
                bounds += part;
            } else if (same == 8) {
                bounds += ", ...";
            }
            ++same;
        }
    }
    {
        std::lock_guard<std::mutex> guard(placed_input_diag_lock);
        auto found = placed_input_copies.find(resource);
        if (found != placed_input_copies.end()) copies = found->second;
    }
    log("x2w-diag placed-input %016llx srv %u source %d slot %d resource %p width %llu offset %llu bytes %llu same-list-tracking %d same-list %u recorded-copies %u uav-bindings %u clears %u ranges %s",
        context->key, context->index, context->source, context->slot, static_cast<void*>(resource),
        resource->GetDesc().Width, offset, bytes, indirect_copy_ranges(),
        same, copies, uav, clear, bounds.empty() ? "none" : bounds.c_str());
}

// X2W_TRANSLATED_TITLE_INPUT_SNAPSHOT=1: a translated compute input in a placed buffer that does not alias title memory
// (a committed default buffer that holds zeros) is read from title memory, snapshotted into its own recycled pool.
bool title_input_snapshot_enabled()
{
    static const bool enabled = x2w_local::env_on("X2W_TRANSLATED_TITLE_INPUT_SNAPSHOT");
    return enabled;
}

// For indirect draws, bind the complete descriptor range on a known GPU backing. There is no
// fallback to copying an unrelated or stale title allocation into the draw upload ring.
// why, when given, receives the condition an empty result failed on.
// Resolve a mesh root SRV backed by a committed buffer: the address is a title address, the
// committed resource is indexed by the live resource index, and the returned span stays inside it.
bool committed_root_srv(Wrapper* self, u64 address, UINT minimum, ID3D12Resource** resource, u64* offset)
{
    if (!resource || !offset) return false;
    *resource = nullptr;
    *offset = 0;
    if (!address || address >> 48) return false;
    Wrapper* buffer = existing_memory_buffer(self->own().list_device, address, minimum);
    auto* backing = buffer ? static_cast<ID3D12Resource*>(buffer->own().real) : nullptr;
    const auto base = buffer ? reinterpret_cast<u64>(buffer->own().title_memory) : 0;
    const auto width = backing ? backing->GetDesc().Width : 0;
    if (!backing || !base || address < base || address - base >= width) return false;
    const u64 delta = address - base;
    if (delta % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT || minimum > width - delta || width - delta > UINT_MAX) return false;
    *resource = backing;
    *offset = delta;
    return true;
}

enum class InputBufferUse { ordinary, mesh_material, mesh86_material };

IndirectBufferView indirect_table_buffer(Wrapper* self, const std::uint32_t* words, bool allow_address_alias = false,
                                         const char** why = nullptr,
                                         u64 limit = u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP,
                                         UINT alignment = D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT,
                                         bool allow_title_snapshot = false, bool requires_identity_dst_sel = false,
                                         const PlacedInputContext* placed_context = nullptr,
                                         u64* decoded_address = nullptr, u64* decoded_bytes = nullptr,
                                         InputBufferUse use = InputBufferUse::ordinary)
{
    const auto refuse = [why](const char* reason) {
        if (why) *why = reason;
        return IndirectBufferView{};
    };
    u64 local_address = 0, local_bytes = 0, offset = 0;
    u64& address = decoded_address ? *decoded_address : local_address;
    u64& bytes = decoded_bytes ? *decoded_bytes : local_bytes;
    address = bytes = 0;
    UINT stride = 0;
    const Wrapper* owner = nullptr;
    bool own_memory = false;
    if (why) *why = nullptr;
    if (words[0] == view_token_magic) {
        ViewRecord record{};
        const bool known = token_view(words, record);
        D3D12_SHADER_RESOURCE_VIEW_DESC view{};
        const bool described = known && record.slot == 18 && record.desc_bytes >= 40;
        if (described) std::memcpy(&view, record.desc, 40);
        Wrapper* const token_owner = described ? as_wrapper(reinterpret_cast<const void*>(record.resource)) : nullptr;
        const bool token_resource = token_owner && token_owner->own().kind == resource_kind;
        const ResourceInfo* token_info = token_resource ? resource_info(token_owner) : nullptr;
        InputViewTokenSource source;
        source.known = known;
        source.slot = record.slot;
        source.desc_bytes = record.desc_bytes;
        source.view_dimension = described ? static_cast<std::uint32_t>(view.ViewDimension) : 0;
        source.resource_pointer = record.resource != 0;
        source.owner_is_wrapper = token_owner != nullptr;
        source.owner_is_resource = token_resource;
        source.desktop = token_resource && token_owner->own().real != nullptr;
        source.placement = token_info ? static_cast<std::uint32_t>(token_info->placement) : 0;
        const InputViewTokenFacts facts = input_view_token_facts(source);
        // A byte-window load asks for identity mapping before the token's shape is named. The flag is
        // off for every other caller, so the token table is unchanged for them.
        if (described && requires_identity_dst_sel &&
            view.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
            return refuse("an MTBUF byte window requires identity component mapping");
        if (const char* token_reason = input_view_token_refusal(facts)) return refuse(token_reason);
        if (record.slot == 17 && record.desc_bytes >= 12) {
            if (requires_identity_dst_sel) return refuse("an MTBUF byte window requires a buffer SRV");
            UINT size = 0;
            std::memcpy(&address, record.desc, 8);
            std::memcpy(&size, record.desc + 8, 4);
            bytes = size;
        } else if (record.slot == 18 && record.desc_bytes >= 40 && view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
            owner = token_owner;
            const bool raw = view.Buffer.Flags == D3D12_BUFFER_SRV_FLAG_RAW && !view.Buffer.StructureByteStride &&
                view.Format == DXGI_FORMAT_R32_TYPELESS;
            const bool structured = view.Buffer.Flags == D3D12_BUFFER_SRV_FLAG_NONE && view.Buffer.StructureByteStride &&
                view.Format == DXGI_FORMAT_UNKNOWN;
            const bool typed = view.Buffer.Flags == D3D12_BUFFER_SRV_FLAG_NONE && !view.Buffer.StructureByteStride;
            const UINT element = raw ? 4 : structured ? view.Buffer.StructureByteStride :
                typed ? x2w_startup::typed_buffer_format_bytes(view.Format) : 0;
            if (!element || view.Buffer.FirstElement > UINT64_MAX / element) return refuse("an input buffer view has no element size or overflows");
            offset = view.Buffer.FirstElement * element;
            bytes = u64{view.Buffer.NumElements} * element;
            stride = raw ? 0 : element;
            if (const auto base = reinterpret_cast<u64>(owner->own().title_memory)) {
                // A buffer on a custom heap outside the placement index (the memory view path places it in the title's
                // own heap) is that memory: the view offset is bound in the token's own desktop resource.
                const auto* info = resource_info(owner);
                D3D12_HEAP_PROPERTIES props{};
                D3D12_HEAP_FLAGS flags{};
                own_memory = info && info->placement == Placement::none &&
                    SUCCEEDED(static_cast<ID3D12Resource*>(owner->own().real)->GetHeapProperties(&props, &flags)) &&
                    props.Type == D3D12_HEAP_TYPE_CUSTOM;
                if (offset > UINT64_MAX - base) return refuse("an input buffer view has no element size or overflows");
                if (!own_memory) address = base + offset;
            }
        } else {
            return refuse("an input view token has an unrecognized slot");
        }
    } else {
        if (requires_identity_dst_sel && (words[3] & 0xfffu) != 0xfacu)
            return refuse("an MTBUF byte window requires identity DST_SEL");
        address = words[0] | (u64{words[1] & 0xffff} << 32);
        stride = (words[1] >> 16) & 0x3fff;
        bytes = u64{stride ? stride : 1} * words[2];
    }
    // A compute input whose four descriptor words are all zero is an unbound (null) buffer: the hardware reads zeros from
    // it, so the dispatch gets 16 bytes of zeros instead of being refused. Any other empty range is still refused.
    if (!bytes && allow_title_snapshot && !words[0] && !words[1] && !words[2] && !words[3])
        return {nullptr, 0, 16, 0, true, 3};
    if (!bytes) return refuse("an input buffer descriptor has zero records");
    if (use == InputBufferUse::mesh86_material) {
        if (bytes > limit) return refuse("material buffer size exceeds the D3D12 raw SRV limit");
        bytes &= ~u64{3};
        if (!bytes) return refuse("material buffer range has no whole dwords");
    } else if (use == InputBufferUse::mesh_material) {
        if (bytes > limit) return refuse("material buffer size exceeds the D3D12 raw SRV limit");
        if (bytes % 4) return refuse("material buffer size is not a whole number of dwords");
    } else if (bytes > limit || bytes % 4) {
        return refuse(limit == (16u << 20)
            ? "an input buffer range is over 16 MiB or not whole dwords"
            : "an input buffer range exceeds the D3D12 raw SRV limit or is not whole dwords");
    }
    ID3D12Resource* native = nullptr;
    bool upload = false;
    bool reject_heap = false;
    int input_source = 0;
    Wrapper* device = self->own().list_device;
    // A material SRV token has an explicit resource identity. A committed
    // buffer can have a guest address without participating in the placement index.
    const auto* owner_info = (use == InputBufferUse::mesh_material || use == InputBufferUse::mesh86_material) && owner
        ? resource_info(owner) : nullptr;
    const bool committed_view = owner_info && owner_info->placement == Placement::none && !owner_info->placement_device;
    if (address && !committed_view) {
        if (const auto allocation = list_upload_range(self, address, bytes); allocation.resource) {
            if (!owner) return {allocation.resource, allocation.offset, bytes, stride, true};
            return refuse("an input buffer view token names the list's upload memory");
        }
        const auto placed = placed_buffer_range(device, address, bytes);
        if (placed.reject) return refuse("an input range crosses the end of a placed buffer");
        if (owner && owner != placed.owner) {
            // A committed buffer has title memory but is never in the placement index (only a placed buffer records
            // its device there), so the lookup at its address finds no owner.
            // The index only holds placements of the list's device. A resource without a record keeps the old text.
            const auto* info = resource_info(owner);
            if (!placed.owner && info && !info->placement_device)
                return refuse("an input buffer view token names a committed buffer");
            if (!placed.owner && info && info->placement_device != device)
                return refuse("an input buffer view token's buffer is placed on another device");
            if (!placed.owner && info)
                return refuse("an input buffer view token's placed buffer is not indexed at its range");
            return refuse("an input buffer view token's resource does not hold its range");
        }
        if (!placed.owner) {
            const bool in_upload = list_upload_range(self, address, 1).resource != nullptr;
            const auto alias = allow_address_alias && !in_upload && bytes <= (16u << 20) ? indirect_address_alias(device, address, bytes) : IndirectAddressAlias{};
            if (!alias.resource)
                return refuse(in_upload ? "an input range crosses the end of its upload allocation"
                                        : "an input is in title memory outside any placed buffer");
            return {alias.resource, alias.offset, bytes, stride};
        }
        owner = placed.owner;
        native = static_cast<ID3D12Resource*>(owner->own().real);
        offset = address - reinterpret_cast<u64>(owner->own().title_memory);
        if (!placed.alias) {
            if (native && indirect_table_copied_gpu_range(self, native, offset, bytes)) {
                input_source = 1;  // a GPU copy of this list filled the range: the GPU buffer is the truth
            } else if (use == InputBufferUse::mesh86_material && native && linear_buffers().written_by_gpu(native)) {
                input_source = 1;  // a submitted GPU write filled the backing: the desktop bytes are the truth
            } else if (use == InputBufferUse::mesh86_material && native) {
                // The placed backing exists but does not alias title memory. Adopt that same resource: the
                // linear-buffer path refreshes it from the title bytes before the recording executes, copies
                // only the changed span after the first refresh, and orders the consumer behind its fence. No
                // second default-heap buffer is allocated.
                X2wLinearBufferInfo info{};
                if (SUCCEEDED(linear_buffers().adopt(device_of(device), native, owner->own().title_memory,
                                                     native->GetDesc().Width, &info)))
                    input_source = 4;
                else {
                    diag_placed_refusal(self, native, offset, bytes, placed_context);
                    return refuse("a placed material buffer has no coherent desktop backing");
                }
            } else if (allow_title_snapshot && title_input_snapshot_enabled() && bytes <= (u64{16} << 20)) {
                // The desktop buffer does not alias title memory. Resolve the title range here and let the
                // dispatch copy it after its outputs have been validated.
                if (readable_window(address, static_cast<std::size_t>(bytes)) < bytes)
                    return refuse("an input range in title memory is not readable");
                return {nullptr, 0, bytes, stride, true, 2, address};
            } else if (native && owner->own().title_memory && x2w_coherent_placed::refresh_enabled()) {
                if (x2w_coherent_placed::is_gpu_written(native))
                    return refuse("an input is in a placed buffer with mixed GPU and CPU writes");
                const u64 width = native->GetDesc().Width;
                if (offset > width || bytes > width - offset)
                    return refuse("an input range is outside its placed buffer");
                if (readable_window(address, static_cast<std::size_t>(bytes)) < bytes)
                    return refuse("an input range in title memory is not readable");
                D3D12_HEAP_PROPERTIES props{};
                D3D12_HEAP_FLAGS hflags{};
                if (SUCCEEDED(native->GetHeapProperties(&props, &hflags)) && props.Type == D3D12_HEAP_TYPE_DEFAULT) {
                    std::vector<x2w_startup::ComPtr<ID3D12Resource>> local_keepalive;
                    auto* cmd_list = static_cast<ID3D12GraphicsCommandList*>(self->own().real);
                    if (cmd_list && x2w_coherent_placed::refresh_range(
                            device_of(device), cmd_list, native,
                            reinterpret_cast<u64>(owner->own().title_memory), width,
                            offset, bytes, nullptr, local_keepalive)) {
                        input_source = 1;
                    } else {
                        diag_placed_refusal(self, native, offset, bytes, placed_context);
                        return refuse("an input is in a placed buffer that does not alias title memory");
                    }
                } else {
                    diag_placed_refusal(self, native, offset, bytes, placed_context);
                    return refuse("an input is in a placed buffer that does not alias title memory");
                }
            } else {
                diag_placed_refusal(self, native, offset, bytes, placed_context);
                return refuse("an input is in a placed buffer that does not alias title memory");
            }
        }
    } else if (own_memory) {
        native = static_cast<ID3D12Resource*>(owner->own().real);
    } else if (owner && (committed_view || !owner->own().title_memory)) {
        native = static_cast<ID3D12Resource*>(owner->own().real);
        D3D12_HEAP_PROPERTIES props{};
        D3D12_HEAP_FLAGS flags{};
        if (FAILED(native->GetHeapProperties(&props, &flags)) ||
            (props.Type != D3D12_HEAP_TYPE_DEFAULT && props.Type != D3D12_HEAP_TYPE_UPLOAD))
            reject_heap = true;  // after the desktop range check: a range past the resource wins
        else
            upload = props.Type == D3D12_HEAP_TYPE_UPLOAD;
    }
    if (!native) return refuse("an input buffer descriptor has a null address");
    if (offset % alignment) return refuse(alignment == 4 ? "typed input range is not dword aligned" :
                                        "an input buffer range is not 16-byte aligned in its resource");
    if (!InterlockedCompareExchange(&owner->own().refs, 0, 0)) return refuse("an input buffer's resource is released");
    const auto* info = resource_info(owner);
    if (!info || info->initial_state != D3D12_RESOURCE_STATE_COMMON)
        return refuse("an input buffer's resource was not created in the common state");
    x2w_startup::ComPtr<ID3D12Device> native_device;
    if (FAILED(native->GetDevice(IID_PPV_ARGS(native_device.GetAddressOf()))) || native_device.Get() != device_of(device))
        return refuse("an input buffer's resource is on another device");
    const auto desc = native->GetDesc();
    // A view recorded without a desktop descriptor still names this resource. Its byte range is decided
    // before the heap type, so a range past the end is not reported as the wrong kind of heap.
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && !(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) &&
        (offset > desc.Width || bytes > desc.Width - offset))
        return refuse("an input range is outside its desktop buffer");
    if (reject_heap) return refuse("an input buffer view token's resource is not on a default or upload heap");
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
        offset > desc.Width || bytes > desc.Width - offset) return refuse("an input range is outside its desktop buffer");
    trace_compute_output_use(self, OutputUse::shader_gpu_read, "raw-SRV-range-resolved", owner, 0, offset, bytes);
    return {native, offset, bytes, stride, upload, input_source};
}

struct FormattedBufferDescriptor {
    u64 entry = 0;
    std::uint32_t words[8] = {};
};

struct FormattedViewDetails {
    bool present = false;
    UINT format = 0;
    UINT mapping = 0;
    UINT dimension = 0;
    UINT flags = 0;
    UINT stride = 0;
};

// Word 3 of a buffer descriptor as a formatted load decodes it (words[3]): the title's hardware word, or for a typed
// buffer view the title created (words[0] its token) the word the driver builds from its format and component
// mapping. Returns the refusal, with an unsupported FORMAT in format. Draws and compute Dispatch share it.
const char* formatted_buffer_word3(std::uint32_t* words, std::uint32_t& format, FormattedViewDetails* details = nullptr)
{
    if (words[0] == view_token_magic) {
        ViewRecord record{};
        const bool known = token_view(words, record);
        if (!known || record.slot != 18 || record.desc_bytes < sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC))
            return "missing hardware descriptor";
        D3D12_SHADER_RESOURCE_VIEW_DESC view;
        std::memcpy(&view, record.desc, sizeof(view));
        if (details) {
            *details = {true, static_cast<UINT>(view.Format), view.Shader4ComponentMapping,
                        static_cast<UINT>(view.ViewDimension), 0, 0};
            if (view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
                details->flags = static_cast<UINT>(view.Buffer.Flags);
                details->stride = view.Buffer.StructureByteStride;
            }
        }
        if (view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && view.Format == DXGI_FORMAT_UNKNOWN &&
            view.Buffer.Flags == D3D12_BUFFER_SRV_FLAG_NONE && view.Buffer.StructureByteStride) {
            D3D12_SHADER_RESOURCE_VIEW_DESC synth{};
            switch (view.Buffer.StructureByteStride) {
            case 4: synth.Format = DXGI_FORMAT_R32_FLOAT; break;
            case 8: synth.Format = DXGI_FORMAT_R32G32_FLOAT; break;
            case 12: synth.Format = DXGI_FORMAT_R32G32B32_FLOAT; break;
            case 16: synth.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; break;
            default: return "unsupported structured buffer stride";
            }
            synth.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            synth.Shader4ComponentMapping = view.Shader4ComponentMapping;
            return x2w_startup::view_word3(synth, words[3]);
        }
        if (view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && view.Format == DXGI_FORMAT_R32_TYPELESS &&
            (view.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW)) {
            D3D12_SHADER_RESOURCE_VIEW_DESC synth{};
            synth.Format = DXGI_FORMAT_R32_FLOAT;
            synth.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            synth.Shader4ComponentMapping = (view.Shader4ComponentMapping >> 12) == 1
                ? view.Shader4ComponentMapping : D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            return x2w_startup::view_word3(synth, words[3]);
        }
        return x2w_startup::view_word3(view, words[3]);
    }
    if (const auto code = x2w_startup::formatted_buffer_code(words[3]); !x2w_startup::formatted_buffer_supported(code)) {
        format = code;
        return "unsupported FORMAT";
    }
    return x2w_startup::descriptor_word3_refusal(words[3]);
}

bool formatted_buffers_ready(const Translation& tr, const Pass& pass, FormattedBufferDescriptor (&descriptors)[32])
{
    const auto refuse = [&](int slot, const char* reason, std::uint32_t detail = 0,
                            const FormattedViewDetails& view = {}) {
        InterlockedIncrement(&formatted_draws_refused);
        static LONG refused;
        if (first_calls(refused, 6)) {
            if (view.present)
                log("x2w-draw %016llx srv %d: formatted buffer refused (%s DXGI format %u mapping 0x%x dimension %u flags 0x%x stride %u)",
                    tr.key, slot, reason, view.format, view.mapping, view.dimension, view.flags, view.stride);
            else
                log("x2w-draw %016llx srv %d: formatted buffer refused (%s %u)", tr.key, slot, reason, detail);
        }
        return false;
    };
    for (const auto& ud : tr.uds) {
        if (ud.kind != Translation::desc_word3) continue;
        if (ud.a < 0 || ud.a >= 32 || static_cast<std::size_t>(ud.a) >= tr.srvs.size())
            return refuse(ud.a, "invalid SRV index");
        auto& descriptor = descriptors[ud.a];
        if (descriptor.entry) continue;
        const auto& srv = tr.srvs[ud.a];
        if (srv.kind != 0 || srv.source != 0 || srv.a < 0 || srv.a >= 16 || srv.b < 0)
            return refuse(ud.a, "missing hardware descriptor");
        const u64 entry = pass.view_tables[srv.a].record(static_cast<u64>(srv.b), sizeof(descriptor.words));
        if (!entry || !x2w_local::readable(reinterpret_cast<const void*>(entry), sizeof(descriptor.words)))
            return refuse(ud.a, "missing hardware descriptor");
        std::memcpy(descriptor.words, reinterpret_cast<const void*>(entry), sizeof(descriptor.words));
        std::uint32_t format = 0;
        FormattedViewDetails view{};
        if (const char* reason = formatted_buffer_word3(descriptor.words, format, &view))
            return refuse(ud.a, reason, format, view);
        descriptor.entry = entry;
    }
    return true;
}

struct PixelUavBinding {
    ID3D12Resource* resource = nullptr;
    D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
};

// draw_lock held. The writable views of tr (#1996 F), from the unordered-access views the title created at
// their table entries (pixel_uav_view). False, with the reason logged, when one cannot be bound as the program
// expects: the draw is then not translated, and no other view is bound in its place.
bool resolve_pixel_uavs(const Translation& tr, const Pass& pass, PixelUavBinding* out)
{
    const auto refuse = [&](std::size_t i, const char* reason, unsigned long long detail) {
        static LONG refused;
        if (first_calls(refused, 16))
            log("x2w-draw %016llx uav %zu refused: %s (0x%llx); draw not translated", tr.key, i, reason, detail);
        return false;
    };
    for (std::size_t i = 0; i < tr.uavs.size(); ++i) {
        const PixelUav& uav = tr.uavs[i];
        if (uav.raw) {
            const UINT stride = device_of(the_device)->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            if (stride < 32 || uav.offset % stride)
                return refuse(i, "raw UAV offset is not a descriptor boundary", uav.offset);
        }
        const x2w_startup::ViewTable& table = pass.view_tables[uav.parameter];
        if (!table.address) return refuse(i, "no descriptor table at the parameter", uav.parameter);
        const u64 entry = table.record(uav.offset, 32);
        if (!entry) return refuse(i, "table entry outside the bound table", uav.offset);
        std::uint32_t words[8] = {};
        if (!x2w_local::readable(reinterpret_cast<const void*>(entry), 32)) return refuse(i, "table entry unreadable", entry);
        std::memcpy(words, reinterpret_cast<const void*>(entry), 32);
        if (words[0] != view_token_magic) return refuse(i, "table entry holds no view", words[0]);
        ViewRecord record{};
        const bool known = token_view(words, record);
        if (!known) return refuse(i, "unknown view token", words[1]);
        if (record.slot != 19) return refuse(i, "table entry is not an unordered-access view", record.slot);
        Wrapper* resource = as_wrapper(reinterpret_cast<const void*>(record.resource));
        if (!resource || resource->own().kind != resource_kind || !resource->own().real) return refuse(i, "view has no resource", record.resource);
        if (resource->own().tiled_address_srv) return refuse(i, "resource is a texture by title address", record.resource);
        auto* texture = static_cast<ID3D12Resource*>(resource->own().real);
        D3D12_UNORDERED_ACCESS_VIEW_DESC title_view{};
        // The guest record is ViewRecord::uav_desc_bytes wide whatever the desktop struct is. Ordering this
        // by sizeof(title_view) refuses every described view when the Agility header makes that struct 48
        // bytes, because the record still carries 40 and the view reads as truncated.
        constexpr std::size_t record_bytes = ViewRecord::uav_desc_bytes;
        static_assert(sizeof(title_view) >= record_bytes);
        const bool described = record.desc_bytes >= record_bytes;
        if (record.desc_bytes && !described) return refuse(i, "truncated view description", record.desc_bytes);
        if (described) {
            std::memcpy(&title_view, record.desc, record_bytes);
            title_view.Format = desktop_format(title_view.Format);
        }
        const D3D12_RESOURCE_DESC desc = texture->GetDesc();
        const char* reason = nullptr;
        if (uav.raw) {
            const auto* info = resource_info(resource);
            if (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
                return refuse(i, "resource lacks ALLOW_UNORDERED_ACCESS", record.resource);
            const x2w::ComputeViewBinding binding{x2w::ComputeViewKind::raw_buffer_uav, uav.parameter, uav.offset, uav.index, 4};
            if (!described || record.counter || !info || info->initial_state != D3D12_RESOURCE_STATE_COMMON ||
                desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
                !x2w::native_buffer_store_view(binding, title_view, desc.Width))
                return refuse(i, "incompatible raw buffer UAV", record.resource);
            out[i].view = title_view;
        } else {
            reason = pixel_uav_view(device_of(the_device), desc, described ? &title_view : nullptr,
                                    uav.array, out[i].view, uav.needs_typed_load);
        }
        if (reason) {
            static LONG refused_view;
            if (first_calls(refused_view, 16))
                log("x2w-draw %016llx uav %zu refused: %s (view %s dimension %d mip %u format %d; resource dimension %d array %u "
                    "flags 0x%x format %d); draw not translated", tr.key, i, reason, described ? "described" : "default",
                    title_view.ViewDimension, title_view.Texture2D.MipSlice, title_view.Format, desc.Dimension,
                    static_cast<unsigned>(desc.DepthOrArraySize), static_cast<unsigned>(desc.Flags), desc.Format);
            return false;
        }
        // A texture the draw also renders to or reads cannot be bound for writing. Checked here, before the
        // draw records any view or state change.
        const bool target = std::find(pass.bound_targets, pass.bound_targets + pass.target_count, texture) !=
                            pass.bound_targets + pass.target_count;
        if (target || (pass.bound_depth && pass.bound_depth == texture))
            return refuse(i, "the texture is also a render or depth target of this draw", reinterpret_cast<u64>(texture));
        for (std::size_t s = 0; s < tr.srvs.size(); ++s) {
            const Translation::Srv& srv = tr.srvs[s];
            if (srv.kind < 1 || srv.kind > 5 || srv.source != 0 || srv.a < 0 || srv.a >= 16 || srv.b < 0) continue;
            const u64 srv_entry = pass.view_tables[srv.a].record(static_cast<u64>(srv.b), 32);
            std::uint32_t srv_words[8] = {};
            if (!srv_entry || !x2w_local::readable(reinterpret_cast<const void*>(srv_entry), 32)) continue;
            std::memcpy(srv_words, reinterpret_cast<const void*>(srv_entry), 32);
            if (srv_words[0] != view_token_magic) continue;
            ViewRecord srv_record{};
            const u64 srv_resource = token_view(srv_words, srv_record) ? srv_record.resource : 0;
            if (srv_resource && srv_resource == record.resource) return refuse(i, "the texture is also an SRV of this draw", s);
        }
        out[i].resource = texture;
    }
    return true;
}

// Keep the slot-zero view origin: the desktop input assembler applies StartVertex
// or the signed BaseVertex after reading the index, just as the fixed fetch prefix does.
bool fixed_vertex_view(Wrapper* self, const Pass& pass, const Translation& tr, bool indexed, UINT start, UINT count,
                       D3D12_VERTEX_BUFFER_VIEW& view, ID3D12Resource*& transition_resource)
{
    view = pass.vb[0];
    const u64 address = view.BufferLocation;
    if (!indexed && count) {
        unsigned attribute_end = 0;
        for (const auto& e : tr.fixed_stream) {
            const auto bytes = x2w_startup::typed_buffer_format_bytes(e.Format);
            attribute_end = (std::max)(attribute_end, e.AlignedByteOffset + bytes);
        }
        if (view.StrideInBytes > D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES) return false;
        const u64 end = (u64{start} + count - 1) * view.StrideInBytes + attribute_end;
        view.SizeInBytes = static_cast<UINT>((std::min)(u64{view.SizeInBytes}, end));
    }
    const UINT bytes = view.SizeInBytes;
    if (!address || !bytes || bytes > UINT64_MAX - address ||
        view.StrideInBytes > D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES) return false;
    if (const auto allocation = list_upload_range(self, address, bytes); allocation.resource) {
        view.BufferLocation = allocation.gpu;
        return view.BufferLocation != 0;
    }
    if (list_upload_range(self, address, 1).resource) return false;
    const auto placed = placed_buffer_range(self->own().list_device, address, bytes);
    if (placed.reject) return false;
    ID3D12Resource* resource = nullptr;
    u64 offset = 0;
    if (placed.owner) {
        const auto* info = resource_info(placed.owner);
        if (!info || !InterlockedCompareExchange(&placed.owner->own().refs, 0, 0)) return false;
        resource = static_cast<ID3D12Resource*>(placed.owner->own().real);
        offset = address - reinterpret_cast<u64>(placed.owner->own().title_memory);
        if (!resource) return false;
        if (!placed.alias && !list_copied_gpu_range(self, resource, offset, bytes)) {
            // A non-aliased placement keeps the CPU stream in guest memory. Use the same
            // recording-time snapshot as a shader-pulled VB. A partly copied GPU range
            // cannot be represented by either single view without merging its sources.
            for (const auto& range : pass.copied_gpu_ranges)
                if (range.resource == resource && offset < range.offset + range.bytes && range.offset < offset + bytes)
                    return false;
            resource = nullptr;
        } else if (info->initial_state != D3D12_RESOURCE_STATE_COMMON) return false;
    } else {
        const auto alias = indirect_address_alias(self->own().list_device, address, bytes);
        resource = alias.resource;
        offset = alias.offset;
    }
    if (!resource) {
        ID3D12Resource* chunk = nullptr;
        if (bytes > (16u << 20) || readable_window(address, bytes) < bytes ||
            !frame_copy(self, address, bytes, &offset, &chunk) || !chunk) return false;
        view.BufferLocation = chunk->GetGPUVirtualAddress() + offset;
        return true;
    }
    if (!resource->GetGPUVirtualAddress() || offset > UINT64_MAX - resource->GetGPUVirtualAddress() ||
        !retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(resource))) return false;
    view.BufferLocation = resource->GetGPUVirtualAddress() + offset;
    transition_resource = resource;
    return true;
}

// X2W_PIPELINE_COLOUR=1 (pipeline_colour.h), a debug switch read once. last_draw_refusal: why the last
// draw_translated on this thread drew nothing, and its pipeline key (0 when the draw stopped before a translation
// was found). The prose is only written while the switch is on.
bool pipeline_colour_enabled()
{
    static const bool enabled = x2w_local::env_on("X2W_PIPELINE_COLOUR");
    return enabled;
}

struct DrawRefusal {
    u64 key = 0;
    const char* code = nullptr;
    char why[192] = "";
};
thread_local DrawRefusal last_draw_refusal;

void note_draw_refusal(u64 key, const char* code, const char* why, const char* detail = nullptr)
{
    last_draw_refusal.key = key;
    last_draw_refusal.code = code;
    if (!pipeline_colour_enabled()) return;
    if (detail) std::snprintf(last_draw_refusal.why, sizeof(last_draw_refusal.why), "%s: %s", why, detail);
    else std::snprintf(last_draw_refusal.why, sizeof(last_draw_refusal.why), "%s", why);
}

bool integer_target_format(DXGI_FORMAT f)
{
    switch (f) {
    case DXGI_FORMAT_R32G32B32A32_UINT: case DXGI_FORMAT_R32G32B32A32_SINT: case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT: case DXGI_FORMAT_R16G16B16A16_UINT: case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32G32_UINT: case DXGI_FORMAT_R32G32_SINT: case DXGI_FORMAT_R10G10B10A2_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT: case DXGI_FORMAT_R8G8B8A8_SINT: case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16_SINT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT: case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8_SINT: case DXGI_FORMAT_R16_UINT: case DXGI_FORMAT_R16_SINT: case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8_SINT: return true;
    default: return false;
    }
}

LONG pipeline_colour_draws, pipeline_colour_keys;

// X2W_PIPELINE_COLOUR=1, debug only: called after a draw drew nothing. Draws one flat marker tile in the colour of
// its pipeline key (pipeline_colour.h) into render target 0 only (other targets are write-masked, depth and stencil
// are off) and logs each key once with the reason. It reads no guest data: its own vertex and pixel shaders, the
// title's root signature (else an empty one, as draw_missing_translation), no descriptor heap, no vertex or index
// buffer. It is not a fallback for the refused draw: the mesh itself is not drawn, since the tile has its own
// vertex stage (docs/experiments/pipeline-colour-fallback.md).
void draw_pipeline_colour(Wrapper* self, u64 key, const char* why)
{
    namespace pc = ::x2w_startup::pipeline_colour;
    auto* list = recording(self);
    if (!list) return;
    Pass& pass = pass_of(self);
    // No key (the draw stopped before a translation was found): the reason text picks the colour and the tile.
    const char* reason = why && *why ? why : "refused";
    const u64 colour_key = key ? key : fnv_bytes(reason, std::strlen(reason));
    const std::uint32_t rgb = pc::colour(colour_key);
    const bool drawable = list->GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT && pass.targets_bound && pass.target_count &&
                          pass.targets_single_sample && (pass.viewport_set || pass.default_viewport_w) &&
                          (pass.scissor_set || pass.default_scissor_w);
    AcquireSRWLockExclusive(&draw_lock);
    static std::unordered_map<u64, std::uint32_t> slots;  // colour key -> tile, in first-seen order
    const auto [slot, fresh] = slots.try_emplace(colour_key, static_cast<std::uint32_t>(slots.size()));
    if (fresh) {
        const LONG keys = InterlockedIncrement(&pipeline_colour_keys);
        if (keys <= 4096)
            log("x2w-draw colour #%06x for %016llx %s (tile %u, targets %u, format0 %d%s)", rgb, key, reason,
                slot->second % pc::tile_slots, pass.target_count, static_cast<int>(pass.target_formats[0]),
                drawable ? "" : ", not drawable");
    }
    if (!drawable) {
        ReleaseSRWLockExclusive(&draw_lock);
        return;
    }
    struct Pipeline {
        x2w_startup::ComPtr<ID3D12RootSignature> root;
        x2w_startup::ComPtr<ID3D12PipelineState> state;
    };
    static std::unordered_map<u64, Pipeline> pipelines;
    static x2w_startup::ComPtr<ID3DBlob> vs, ps;
    static HRESULT compiled = E_PENDING;
    if (compiled == E_PENDING) {
        compiled = D3DCompile(pc::shader_source, sizeof(pc::shader_source) - 1, nullptr, nullptr, nullptr, "vertex", "vs_5_0", 0, 0,
                              &vs, nullptr);
        if (SUCCEEDED(compiled))
            compiled = D3DCompile(pc::shader_source, sizeof(pc::shader_source) - 1, nullptr, nullptr, nullptr, "pixel", "ps_5_0", 0, 0,
                                  &ps, nullptr);
        if (FAILED(compiled)) log("x2w-draw colour fallback shaders failed to compile 0x%08lx", static_cast<unsigned long>(compiled));
    }
    ID3D12Device* device = device_of(self->own().list_device);
    u64 pso_key = fnv_bytes(&device, sizeof(device));
    pso_key = fnv_bytes(&pass.graphics_root, sizeof(pass.graphics_root), pso_key);
    pso_key = fnv_bytes(&pass.dsv_format, sizeof(pass.dsv_format), pso_key);
    pso_key = fnv_bytes(pass.target_formats, pass.target_count * sizeof(DXGI_FORMAT), pso_key);
    auto [entry, inserted] = pipelines.try_emplace(pso_key);
    auto& pipeline = entry->second;
    if (inserted && SUCCEEDED(compiled)) {
        pipeline.root = pass.graphics_root;
        HRESULT hr = S_OK;
        if (!pipeline.root) {
            const D3D12_ROOT_SIGNATURE_DESC empty{};
            x2w_startup::ComPtr<ID3DBlob> signature;
            hr = D3D12SerializeRootSignature(&empty, D3D_ROOT_SIGNATURE_VERSION_1, &signature, nullptr);
            if (SUCCEEDED(hr))
                hr = device->CreateRootSignature(0, signature->GetBufferPointer(), signature->GetBufferSize(),
                                                 IID_PPV_ARGS(&pipeline.root));
        }
        if (SUCCEEDED(hr)) {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
            desc.pRootSignature = pipeline.root.Get();
            desc.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
            desc.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
            desc.BlendState.IndependentBlendEnable = TRUE;
            for (UINT i = 0; i < 8; ++i) {
                auto& target = desc.BlendState.RenderTarget[i];
                target.SrcBlend = target.SrcBlendAlpha = D3D12_BLEND_ONE;
                target.DestBlend = target.DestBlendAlpha = D3D12_BLEND_ZERO;
                target.BlendOp = target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
                target.LogicOp = D3D12_LOGIC_OP_NOOP;
                target.RenderTargetWriteMask = static_cast<UINT8>(
                    i == 0 && !integer_target_format(pass.target_formats[0]) ? D3D12_COLOR_WRITE_ENABLE_ALL : 0);
            }
            desc.SampleMask = ~0u;
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            desc.RasterizerState.DepthClipEnable = TRUE;
            desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            desc.NumRenderTargets = pass.target_count;
            std::copy_n(pass.target_formats, pass.target_count, desc.RTVFormats);
            desc.DSVFormat = pass.dsv_format;
            desc.SampleDesc.Count = 1;
            hr = device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&pipeline.state));
        }
        if (FAILED(hr))
            log("x2w-draw colour fallback pipeline failed 0x%08lx (targets %u, format0 %d, depth %d)", static_cast<unsigned long>(hr),
                pass.target_count, static_cast<int>(pass.target_formats[0]), static_cast<int>(pass.dsv_format));
    }
    if (pipeline.state) {
        list->SetPipelineState(pipeline.state.Get());
        list->SetGraphicsRootSignature(pipeline.root.Get());
        list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list->DrawInstanced(6, 1, pc::first_vertex(rgb, slot->second), 0);
        // The title's topology and desktop pipeline, as list slots 20 and 25 forward them.
        if (pass.topology_ok) list->IASetPrimitiveTopology(static_cast<D3D12_PRIMITIVE_TOPOLOGY>(pass.topology));
        if (pass.pipeline_real && pass.pipeline) list->SetPipelineState(static_cast<ID3D12PipelineState*>(pass.pipeline->own().real));
        const LONG n = InterlockedIncrement(&pipeline_colour_draws);
        if ((n & (n - 1)) == 0) log("x2w-draw colour fallback: %ld tiles drawn, %ld keys", n, pipeline_colour_keys);
    }
    ReleaseSRWLockExclusive(&draw_lock);
}

// Called with draw_lock held; heap metadata uses the table read lock.
static void log_sampled_table(u64 key, UINT srv, const x2w_startup::ViewTable& table, int root, u64 offset)
{
    UINT increment = 0, logical_count = 0;
    {
        TableReadLock tables;
        for (const auto& heap : heap_infos()) {
            const u64 extent = u64{heap.logical_count} * heap.increment;
            if (heap.type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && heap.title_cpu &&
                table.address >= heap.title_cpu && table.address - heap.title_cpu < extent &&
                table.bytes == extent - (table.address - heap.title_cpu)) {
                increment = heap.increment;
                logical_count = heap.logical_count;
                break;
            }
        }
    }
    const auto readable = [](const void* address, std::size_t size) { return x2w_local::readable(address, size); };
    const auto prev = x2w_startup::sampled_table_neighbor(table, offset, increment, false, readable);
    const auto next = x2w_startup::sampled_table_neighbor(table, offset, increment, true, readable);
    log("x2w-draw %016llx srv %u table: root_param=%d byte_offset=%llu table_base=0x%llx "
        "heap_increment=%u logical_count=%u prev=%d:%08x,%08x,%08x next=%d:%08x,%08x,%08x",
        key, srv, root, offset, table.address, increment, logical_count,
        prev.present, prev.words[0], prev.words[1], prev.words[2],
        next.present, next.words[0], next.words[1], next.words[2]);
}

// Called with draw_lock held. The manifest records no sample type.
static void log_sampled_mismatch(u64 key, UINT srv, int kind, int expected_dimension,
                                 const D3D12_SHADER_RESOURCE_VIEW_DESC* view,
                                 const D3D12_RESOURCE_DESC* resource, UINT slot, const char* why,
                                 const std::uint32_t* words = nullptr, const x2w_startup::ViewTable* table = nullptr,
                                 int root = -1, u64 offset = 0)
{
    static std::unordered_map<u64, unsigned> counts;
    auto it = counts.find(key);
    if (it == counts.end()) {
        if (counts.size() >= 4096) return;
        it = counts.emplace(key, 0).first;
    }
    if (it->second >= 6) return;
    const bool first = it->second++ == 0;
    if (first && table) log_sampled_table(key, srv, *table, root, offset);
    log("x2w-draw %016llx srv %u sampled mismatch: %s; shader kind=%d dimension=%d sample_type=unknown "
        "slot=%u view_present=%d view_dimension=%d view_format=%d resource_present=%d "
        "resource_dimension=%d width=%llu height=%u depth_or_array=%u mips=%u samples=%u resource_format=%d "
        "words_present=%d words=0x%08x 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x 0x%08x",
        key, srv, why, kind, expected_dimension, slot, view != nullptr,
        view ? static_cast<int>(view->ViewDimension) : -1, view ? static_cast<int>(view->Format) : -1,
        resource != nullptr, resource ? static_cast<int>(resource->Dimension) : -1,
        resource ? static_cast<unsigned long long>(resource->Width) : 0ULL,
        resource ? resource->Height : 0, resource ? resource->DepthOrArraySize : 0,
        resource ? resource->MipLevels : 0, resource ? resource->SampleDesc.Count : 0,
        resource ? static_cast<int>(resource->Format) : -1, words != nullptr,
        words ? words[0] : 0, words ? words[1] : 0, words ? words[2] : 0, words ? words[3] : 0,
        words ? words[4] : 0, words ? words[5] : 0, words ? words[6] : 0, words ? words[7] : 0);
}

// Called with draw_lock held. Keep the per-key census bounded.
static bool log_incomplete_buffer(u64 key, UINT srv, int source, int slot, u64 address,
                                  std::size_t bytes, const char* why)
{
    static std::unordered_map<u64, unsigned> counts;
    auto it = counts.find(key);
    if (it == counts.end()) {
        if (counts.size() >= 4096) return false;
        it = counts.emplace(key, 0).first;
    }
    if (it->second >= 6) return false;
    ++it->second;
    log("x2w-draw %016llx srv %u source %d slot %d address 0x%llx bytes %zu: %.256s",
        key, srv, source, slot, address, bytes, why ? why : "unknown buffer refusal");
    return true;
}

static void diagnose_root_srv(Wrapper* self, u64 address)
{
    static LONG root_diag;
    if (!x2w_local::env_on("X2W_DIAG_ROOT_SRV") || !first_calls(root_diag, 8)) return;
    MEMORY_BASIC_INFORMATION info{};
    const auto queried = VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info));
    log("x2w-draw root SRV VirtualQuery 0x%llx: result %zu state 0x%lx type 0x%lx protect 0x%lx allocation %p region %zu",
        address, queried, info.State, info.Type, info.Protect, info.AllocationBase, info.RegionSize);
    DiagnosticSpan native, placed, committed, upload;
    {
        TableReadLock tables;
        for (const auto& [owner, record] : resource_infos()) {
            if (!owner || owner->own().kind != resource_kind || !owner->own().real ||
                record.console.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
                InterlockedCompareExchange(&const_cast<Wrapper*>(owner)->own().refs, 0, 0) <= 0) continue;
            auto* resource = static_cast<ID3D12Resource*>(owner->own().real);
            const auto desc = resource->GetDesc();
            if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) continue;
            native.consider(address, resource->GetGPUVirtualAddress(), desc.Width);
            auto& span = record.placement == Placement::none ? committed : placed;
            span.consider(address, reinterpret_cast<u64>(owner->own().title_memory), record.bytes);
        }
    }
    AcquireSRWLockShared(&allocator_lock);
    const auto& state = self->own();
    if (state.list_open && state.list_uploads)
        for (const auto& allocation : state.list_uploads->allocations) {
            upload.consider(address, allocation.cpu, allocation.bytes);
            upload.consider(address, allocation.gpu, allocation.bytes);
        }
    ReleaseSRWLockShared(&allocator_lock);
    const auto report = [](const char* name, const DiagnosticSpan& span) {
        if (span.size) log("x2w-draw root SRV nearby %s base 0x%llx size %llu distance %llu", name, span.base, span.size, span.distance);
        else log("x2w-draw root SRV nearby %s: none within 64 MiB", name);
    };
    report("native GPU", native); report("placed title", placed);
    report("committed title", committed); report("list upload", upload);
}

// draw_lock held. Physical table reads need a direct draw with the guest pipeline's root signature: true (after
// recording the refusal) when tr reads them and this draw is not one.
bool physical_tables_refused(const Translation& tr, const BoundPipeline& bound, const Pass& pass,
                             TranslatedIndirectDraw* indirect)
{
    if (!tr.physical_tables || (!indirect && bound.guest_root && bound.guest_root == pass.root)) return false;
    const char* reason = indirect ? "physical table reads require a direct draw"
                                  : "physical table reads require the guest pipeline's root signature";
    if (indirect) indirect->set_refusal(reason, indirect_refusal_code::unsupported_resource_or_entry);
    note_draw_refusal(tr.key, "physical_table_root_refused", reason);
    return true;
}

// X2W_TEST_BUMP_TRANSLATION_REVISION=1 (test only) bumps the revision on every translated draw. Read once: draws
// are the hot path and env_on reads the environment on each call.
bool bump_translation_revision()
{
    static const bool on = x2w_local::env_on("X2W_TEST_BUMP_TRANSLATION_REVISION");
    return on;
}

bool draw_translated(Wrapper* self, bool indexed, UINT count, UINT instances, UINT start, INT base_vertex, UINT start_instance,
                     TranslatedIndirectDraw* indirect, bool* used_fallback = nullptr)
{
    last_draw_refusal.code = nullptr;
    if (pipeline_colour_enabled()) last_draw_refusal = {};
    auto* list = recording(self);
    Pass& pass = pass_of(self);
    const bool rect = pass.topology == 0x11;
    const bool indexed_rect = rect && indexed && indirect;
    if (!list || !pass.pipeline || !pass.targets_bound || !(rect || pass.topology == 4 || pass.topology == 5) ||
        (rect && indexed && !indexed_rect)) {
        note_draw_refusal(0, !list ? "no_recording_list" : !pass.pipeline ? "no_pipeline_bound"
                             : !pass.targets_bound ? "render_targets_not_bound" : "topology_not_translated",
                             !list ? "no recording list" : !pass.pipeline ? "no pipeline bound"
                             : !pass.targets_bound ? "render targets not bound" : "topology not translated");
        return false;
    }
    AcquireSRWLockExclusive(&draw_lock);
    BoundPipeline* bound = translation_for(pass.pipeline);
    Translation* tr = bound ? translation_for_targets(bound->translation, pass) : nullptr;
    if (!tr) note_draw_refusal(0, bound ? "no_target_translation" : "pipeline_not_decoded",
                               bound ? "no translation for the bound targets" : "pipeline description not decoded");
    if (used_fallback && tr && tr->manifest_retry.pending() &&
        draw_missing_translation(device_of(self->own().list_device), list, pass, count, instances, start, start_instance)) {
        *used_fallback = true;
        ReleaseSRWLockExclusive(&draw_lock);
        return true;
    }
    if (indirect && tr) indirect->shader_key = tr->key;
    if (!tr || tr->state != 1) {
        if (indirect && tr) indirect->refusal_code = indirect_refusal_code::translation_not_ready;
        if (tr) {
            const char* native = nullptr;
#ifdef X2W_NATIVE_SHADERS
            if (!tr->native_refusal.empty()) native = tr->native_refusal.c_str();
#endif
            note_draw_refusal(tr->key, native ? "native_graphics_refused"
                                       : tr->manifest_retry.pending() ? "manifest_absent" : "manifest_refused",
                              native ? "native graphics refused"
                              : tr->manifest_retry.pending() ? "no translation (manifest absent)"
                                                             : "translation unusable (manifest refused)",
                              native);
        }
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    if (physical_tables_refused(*tr, *bound, pass, indirect)) {
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    if (bump_translation_revision())
        ++tr->revision;
    // pipeline_for may replace the native candidate with the published disk translation.
    // Create the PSO first, then derive every binding from the translation it leaves in tr.
    const u64 revision = tr->revision;
    ID3D12PipelineState* pipeline = ensure_draw_heap(self->own().list_device) ? pipeline_for(*bound, *tr, pass, rect, indexed_rect) : nullptr;
    // A recovered published pair (new revision) may read physical tables that the candidate did not.
    if (tr->revision != revision && physical_tables_refused(*tr, *bound, pass, indirect)) {
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    const bool fixed_stream = !tr->fixed_stream.empty();
    const bool geometry_rect = indexed_rect || (rect && fixed_stream);
    if (indirect && indexed_rect && !pipeline) {
        indirect->set_refusal("translated indexed rectangle geometry unavailable",
                              indirect_refusal_code::indexed_rect_unavailable);
    }
    if (!pipeline || (tr->samplers.heap && !prepare_draw_sampler_heap(self, pass, list, tr->samplers.reserved_fallback))) {
        if (indirect && !(indexed_rect && !pipeline))
            indirect->refusal_code = !pipeline ? indirect_refusal_code::pipeline_unavailable
                                               : indirect_refusal_code::sampler_heap_unavailable;
        note_draw_refusal(tr->key, !pipeline ? "pipeline_state_unavailable" : "sampler_heap_unavailable",
                          !pipeline ? "pipeline state unavailable" : "sampler heap unavailable");
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    std::uint32_t d16_unorm16[32] = {};
    FormattedBufferDescriptor formatted_buffers[32] = {};
    const bool d16_ok = d16_srvs_ready(*tr, pass, d16_unorm16);
    const bool formatted_ok = d16_ok && formatted_buffers_ready(*tr, pass, formatted_buffers);
    if (!formatted_ok) {
        if (indirect)
            indirect->refusal_code = !d16_ok ? indirect_refusal_code::d16_srv_not_ready
                                             : indirect_refusal_code::formatted_buffer_not_ready;
        note_draw_refusal(tr->key, !d16_ok ? "d16_view_not_ready" : "formatted_buffer_not_ready",
                          !d16_ok ? "d16 texture view not ready" : "formatted buffer not ready");
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    D3D12_VERTEX_BUFFER_VIEW fixed_view{};
    ID3D12Resource* fixed_resource = nullptr;
    if (fixed_stream && (indirect || !fixed_vertex_view(self, pass, *tr, indexed, start, count, fixed_view, fixed_resource))) {
        if (indirect) indirect->set_refusal("fixed vertex stream indirect arguments are unsupported",
                                            indirect_refusal_code::unsupported_resource_or_entry);
        note_draw_refusal(tr->key, "fixed_vertex_stream_refused", "fixed vertex stream refused");
        static LONG refused;
        if (first_calls(refused, 16))
            log("x2w-draw %016llx fixed vertex stream refused: rect=%u indirect=%u vb=%llx bytes=%u",
                tr->key, rect, indirect != nullptr, pass.vb[0].BufferLocation, pass.vb[0].SizeInBytes);
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    if (indirect) {
        if (!bound->guest_root || bound->guest_root != pass.root) {
            indirect->set_refusal("translated draw requires the guest pipeline's root signature",
                                  indirect_refusal_code::missing_guest_root);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
        if (indexed && pass.compute_pipeline) {
            indirect->set_refusal("indexed validation cannot replace a live guest compute pipeline",
                                  indirect_refusal_code::live_compute_pipeline);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
        if (!tr->uavs.empty()) {
            indirect->set_refusal("translated draw with a writable texture is not bound for indirect draws",
                                  indirect_refusal_code::unsupported_resource_or_entry);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
        auto& entry = indexed ? tr->indexed_indirect_entry : tr->independent_indirect_entry;
        if (!entry.has_value()) {
            bool found_base = !indexed;
            if (indexed) {
                for (std::size_t i = 0; i < tr->uds.size(); ++i) {
                    if (tr->uds[i].kind != Translation::base_vertex) continue;
                    if (found_base) { found_base = false; break; }
                    found_base = true;
                    tr->indirect_base_word = static_cast<int>(i);
                }
            }
            entry = found_base && indirect_shader_entry(tr->vs, *tr, indexed) && indirect_shader_entry(tr->ps, *tr, indexed) &&
                std::all_of(tr->srvs.begin(), tr->srvs.end(), [indexed](const Translation::Srv& srv) {
                    return srv.source == 0 || (indexed && srv.kind == 0 && srv.source == 1 && srv.a == 0);
                });
        }
        if (!*entry || tr->samplers.heap) {
            indirect->set_refusal("translated draw uses an unsupported resource or draw-dependent entry value",
                                  indirect_refusal_code::unsupported_resource_or_entry);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
        if (bound->has_depth_stencil && pass.dsv_format != DXGI_FORMAT_UNKNOWN && !pass.depth_view_writable &&
            ((bound->depth_stencil.DepthEnable && bound->depth_stencil.DepthWriteMask != D3D12_DEPTH_WRITE_MASK_ZERO) ||
             (bound->depth_stencil.StencilEnable && bound->depth_stencil.StencilWriteMask != 0))) {
            indirect->set_refusal("translated draw writes depth or stencil to a read-only depth view",
                                  indirect_refusal_code::read_only_depth_write);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
    }
    const bool raw_uav = std::any_of(tr->uavs.begin(), tr->uavs.end(), [](const PixelUav& uav) { return uav.raw; });
    // ponytail: prove direct draws with one writable buffer first. SRVs and indexed
    // draws can alias it through guest addresses, so do not guess their independence.
    if (raw_uav && (indexed || indirect || tr->uavs.size() != 1 || !tr->srvs.empty())) {
        log("x2w-draw %016llx raw UAV requires one writable view and a direct non-indexed draw without SRVs", tr->key);
        note_draw_refusal(tr->key, "raw_uav_shape_unsupported", "raw UAV draw shape unsupported");
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    // Every later refusal (views, buffer copies, index data, default scissor) shares one reason.
    note_draw_refusal(tr->key, "resource_binding_refused", "resource binding refused after the pipeline was created");
    PixelUavBinding uav_bindings[pixel_uav_limit];
    if (!resolve_pixel_uavs(*tr, pass, uav_bindings) ||
        (raw_uav && !retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(uav_bindings[0].resource)))) {
        ReleaseSRWLockExclusive(&draw_lock);
        return false;
    }
    const UINT n = static_cast<UINT>(tr->srvs.size());
    const UINT views = n + static_cast<UINT>(tr->uavs.size());  // the SRVs, then the UAVs, in one table
    UINT first = static_cast<UINT>(InterlockedExchangeAdd(&draw_heap_cursor, static_cast<LONG>(views))) % draw_heap_size;
    if (first + views > draw_heap_size) {
        first = 0;
        InterlockedExchange(&draw_heap_cursor, static_cast<LONG>(views));
    }
    std::uint32_t strides[32] = {};
    // Only the vertices this draw can reference are copied: [vertex_first, vertex_first + vertex_count).
    // The shader adds the "base vertex" entry value to the vertex index, so that value is biased by
    // -vertex_first and each stream's view starts at vertex_first.
    const UINT index_bytes = pass.ib.Format == DXGI_FORMAT_R16_UINT ? 2 : 4;
    const u64 index_start = u64{start} * index_bytes;
    const u64 index_address = pass.ib.BufferLocation + index_start;
    const std::size_t index_total = std::size_t{count} * index_bytes;
    const bool indices_ok = indexed && !indirect && pass.ib.BufferLocation && readable_window(index_address, index_total) >= index_total;
    D3D12_INDEX_BUFFER_VIEW live_indices{};
    ID3D12Resource* live_index_resource = nullptr;
    bool index_read_as_table = false;  // live_index_resource is also bound as a table SRV (X2W_D3D12_TABLE_ALIAS)
    const auto stream_needs_slicing = [&](const Translation::Srv& srv) {
        if (srv.source != 1) return false;
        if (srv.a < 0 || srv.a >= 8) return true;
        const auto bytes = pass.vb[srv.a].SizeInBytes;
        if (!bytes) return false;
        const auto& placed = pass.placed_vb[srv.a];
        const u64 address = pass.vb[srv.a].BufferLocation;
        if (!placed.alias || placed.reject || !placed.owner) return true;
        if (!InterlockedCompareExchange(&placed.owner->own().refs, 0, 0)) return true;
        if (address % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT != 0 || bytes % 4 != 0) return true;
        return false;
    };
    // A vertex-stream SRV uses the recording-time index scan to size and rebase its view.
    // For other draws, a live alias lets IA observe legal CPU writes made before submission.
    if (indices_ok && index_total && index_address >= pass.ib.BufferLocation &&
        (pass.ib.Format == DXGI_FORMAT_R16_UINT || pass.ib.Format == DXGI_FORMAT_R32_UINT) &&
        index_address % index_bytes == 0 && index_start <= pass.ib.SizeInBytes &&
        index_total <= pass.ib.SizeInBytes - index_start &&
        std::none_of(tr->srvs.begin(), tr->srvs.end(), stream_needs_slicing)) {
        const auto placed = placed_buffer_range(self->own().list_device, index_address, index_total);
        if (!placed.reject && placed.alias && InterlockedCompareExchange(&placed.owner->own().refs, 0, 0)) {
            const auto base = reinterpret_cast<u64>(placed.owner->own().title_memory);
            const auto offset = index_address - base;
            const auto gpu = placed.alias->GetGPUVirtualAddress();
            if (gpu && offset <= ~u64{} - gpu && (gpu + offset) % index_bytes == 0 &&
                retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(placed.alias))) {
                live_indices = {gpu + offset, static_cast<UINT>(index_total), pass.ib.Format};
                live_index_resource = placed.alias;
            }
        }
    }
    INT vertex_first = indexed ? 0 : static_cast<INT>(start);
    UINT vertex_count = indexed ? 0 : count;
    if (indices_ok && !live_index_resource && !fixed_stream) {
        std::uint32_t low = ~0u, high = 0;
        for (UINT k = 0; k < count; ++k) {
            const std::uint32_t value = index_bytes == 2 ? reinterpret_cast<const std::uint16_t*>(index_address)[k]
                                                         : reinterpret_cast<const std::uint32_t*>(index_address)[k];
            if (value < low) low = value;
            if (value > high) high = value;
        }
        if (low <= high) {
            vertex_first = base_vertex + static_cast<INT>(low);
            vertex_count = high - low + 1;
        }
    }
    if (vertex_first < 0) vertex_first = 0;
    UINT indexed_vertices = UINT_MAX;
    for (UINT i = 0; i < n; ++i) {
        const Translation::Srv& srv = tr->srvs[i];
        const auto refuse_physical = [&](const char* reason) {
            note_draw_refusal(tr->key, "physical_table_view_refused", reason);
            static LONG refused;
            if (first_calls(refused, 32))
                log("x2w-draw %016llx srv %u physical table %d byte %d refused: %s", tr->key, i, srv.a, srv.b, reason);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        };
        if (srv.physical_span && (static_cast<std::size_t>(srv.a) >= pass.root->size() ||
            (*pass.root)[srv.a].type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE))
            return refuse_physical("parameter is not a descriptor table");
        const D3D12_CPU_DESCRIPTOR_HANDLE dest{draw_heap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T{first + i} * draw_heap_increment};
        u64 address = 0, offset = 0;
        std::size_t bytes = 0;
        PlacedVertexView placed{};
        if (srv.source == 1 && srv.a >= 0 && srv.a < 8) {
            placed = pass.placed_vb[srv.a];
            address = pass.vb[srv.a].BufferLocation;
            bytes = pass.vb[srv.a].SizeInBytes;
            strides[i] = pass.vb[srv.a].StrideInBytes;
            const u64 skip = u64{static_cast<UINT>(vertex_first)} * strides[i];
            if (strides[i] && vertex_count && skip < bytes) {
                const u64 wanted = u64{vertex_count} * strides[i];
                address += skip;
                bytes = static_cast<std::size_t>(wanted < bytes - skip ? wanted : bytes - skip);
            }
            if (live_index_resource && placed.alias) {
                retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(placed.alias));
            }
        } else if (srv.source == 2 && srv.a < 16) {
            address = pass.root_address[srv.a];
            bytes = readable_window(address, 0x10000);
        }
        const auto& formatted = formatted_buffers[i];
        const u64 entry = formatted.entry ? formatted.entry :
            (srv.source == 0 && srv.a >= 0 && srv.a < 16 && srv.b >= 0 ?
                pass.view_tables[srv.a].record(static_cast<u64>(srv.b), 32) : 0);
        std::uint32_t words[8] = {};
        const bool entry_ok = formatted.entry ||
            (entry && x2w_local::readable(reinterpret_cast<const void*>(entry), 32));
        if (entry_ok) std::memcpy(words, formatted.entry ? formatted.words : reinterpret_cast<const void*>(entry), 32);
        bool buffer_token_known = false;
        if (srv.kind >= 1 && srv.kind <= 5) {
            const auto dimension = translated_view_dimension(srv.kind);
            // A texture: the title's descriptor memory carries the id of the view it created there.
            ViewRecord record{};
            bool materialized = false;
            bool known = false;
            if (words[0] == view_token_magic) known = token_view(words, record, srv.physical_span ? &materialized : nullptr);
            if (srv.physical_span && (!known || !materialized || record.slot != 18 ||
                record.desc_bytes < ViewRecord::srv_desc_bytes))
                return refuse_physical("missing typed texture SRV record");
            Wrapper* resource = known ? as_wrapper(reinterpret_cast<const void*>(record.resource)) : nullptr;
            D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
            desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.ViewDimension = dimension;
            desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            desc.Texture2D.MipLevels = 1;  // shared MostDetailedMip and MipLevels in all supported texture views
            if (srv.kind == 2) desc.Texture2DArray.ArraySize = 1;
            ID3D12Resource* texture = sampled_address_texture(resource);
            const char* mismatch_reason = "sampled_address_texture returned null";
            // Hold before the first use: the drain can free a retired texture that descriptors still name.
            if (texture && !resource->own().tiled_address_srv && !retire_hold(self, resource)) {
                mismatch_reason = "retire_hold failed";
                texture = nullptr;
            }
            D3D12_RESOURCE_DESC mismatch_resource{};
            const bool mismatch_resource_present = texture != nullptr;
            if (texture) mismatch_resource = texture->GetDesc();
            if (texture && record.desc_bytes >= 40) {
                std::memcpy(&desc, record.desc, 40);
                desc.Format = desktop_format(desc.Format);
            }
            if (texture && x2w_startup::packed_target_format(desc.Format)) {
                // The view recorded from the title names a packed format: follow a stand-in texture,
                // and bind nothing for a texture the view does not fit (packed_target_format.h).
                const auto actual = texture->GetDesc().Format;
                const auto verdict = x2w_startup::packed_view(desc.Format, actual, x2w_startup::packed_stand_in_of(texture));
                if (verdict == x2w_startup::PackedView::stand_in) desc.Format = actual;
                if (verdict == x2w_startup::PackedView::refused) {
                    mismatch_reason = "packed_view refused";
                    static LONG refused;
                    if (first_calls(refused, 6))
                        log("x2w-draw   %016llx srv %u: packed format %d on a texture of format %d that does not stand in for it; binding null",
                            tr->key, i, desc.Format, actual);
                    texture = nullptr;
                    desc = {};
                    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                    desc.ViewDimension = dimension;
                    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                    desc.Texture2D.MipLevels = 1;
                    if (srv.kind == 2) desc.Texture2DArray.ArraySize = 1;
                }
            }
            const auto aliases_writable_target = [&](ID3D12Resource* tex) {
                if (!tex) return false;
                for (UINT t = 0; t < pass.target_count; ++t)
                    if (pass.bound_targets[t] == tex) return true;
                return pass.bound_depth == tex && pass.depth_view_writable;
            };
            if (srv.physical_span && (!texture || desc.ViewDimension != dimension ||
                !x2w_view_dimension::fits(18, desc.ViewDimension, mismatch_resource.Dimension) ||
                mismatch_resource.SampleDesc.Count != 1 || desc.Format == DXGI_FORMAT_UNKNOWN ||
                x2w_view_dimension::typeless(desc.Format) || x2w_view_dimension::depth_format(desc.Format) ||
                integer_target_format(desc.Format) || aliases_writable_target(texture)))
                return refuse_physical("texture SRV does not match the shader or overlaps a written target");
            if (indirect && (!texture || record.slot != 18 || aliases_writable_target(texture))) {
                D3D12_SHADER_RESOURCE_VIEW_DESC title_view{};
                const bool described = record.desc_bytes >= 40;
                if (described) {
                    std::memcpy(&title_view, record.desc, 40);
                    title_view.Format = desktop_format(title_view.Format);
                }
                log_sampled_mismatch(tr->key, i, srv.kind, static_cast<int>(dimension),
                                     described ? (texture ? &desc : &title_view) : nullptr,
                                     mismatch_resource_present ? &mismatch_resource : nullptr, record.slot,
                                     !texture ? mismatch_reason : record.slot != 18 ? "record.slot != 18 (not an SRV)"
                                                                                   : "input overlaps a written target", entry_ok ? words : nullptr,
                                     srv.source == 0 && srv.a >= 0 && srv.a < 16 && srv.b >= 0 ? &pass.view_tables[srv.a] : nullptr,
                                     srv.a, srv.b >= 0 ? static_cast<u64>(srv.b) : 0);
                indirect->set_refusal("translated draw requires a matching sampled texture distinct from the target",
                                      indirect_refusal_code::sampled_texture_mismatch);
                ReleaseSRWLockExclusive(&draw_lock);
                return false;
            }
            if (texture && !upload_texture(self, resource, texture)) texture = nullptr;
            if (texture) require_state(self, texture, sampled_state(self, texture));
            const bool had_texture = texture != nullptr;
            bool mismatched = false;
            static LONG shown;
            if (first_calls(shown, 6))
                log("x2w-draw   %016llx srv %u texture: table entry 0x%llx words %08x %08x -> view %s, resource %p, desc %u bytes format %d",
                    tr->key, i, entry, words[0], words[1], known ? "known" : "UNKNOWN", static_cast<void*>(texture), record.desc_bytes, desc.Format);
            const bool wrong_1d_resource = texture && srv.kind == 4 &&
                (texture->GetDesc().Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D || texture->GetDesc().DepthOrArraySize != 1);
            if (texture && ((record.desc_bytes >= 40 && desc.ViewDimension != dimension) || wrong_1d_resource)) {
                static LONG mismatch;
                if (first_calls(mismatch, 6)) log("x2w-draw   %016llx srv %u: view dimension %d does not match the shader; binding null", tr->key, i, desc.ViewDimension);
                texture = nullptr;
                mismatched = true;
                desc.ViewDimension = dimension;
                desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                desc.Texture2DArray = {};
                desc.Texture2D.MipLevels = 1;
                if (srv.kind == 2) desc.Texture2DArray.ArraySize = 1;
            }
            if (indirect && !texture) {
                indirect->set_refusal("translated draw could not bind its sampled texture",
                                      indirect_refusal_code::sampled_texture_unbindable);
                ReleaseSRWLockExclusive(&draw_lock);
                return false;
            }
            if (srv.physical_span && !texture) return refuse_physical(mismatch_reason);
            x2w_local::BindingFacts facts;
            facts.texture = facts.from_table = true;
            facts.entry_readable = entry_ok;
            facts.token_magic = words[0] == view_token_magic;
            facts.token_known = known;
            facts.resource_wrapper = had_texture;
            facts.dimension_matches = !mismatched;
            const auto cause = x2w_local::classify_null_binding(facts);
            count_null_binding(cause);
            if (cause == x2w_local::NullCause::unknown_token && token_null_census.note(tr->key)) {
                char line[256];
                x2w_startup::report_token_entry(line, sizeof(line), tr->key, i, entry, words);
                log("%s", line);
            }
            device_of(the_device)->CreateShaderResourceView(texture, texture && record.desc_bytes < 40 ? nullptr : &desc, dest);
            continue;
        }
        if (indirect || srv.expected_stride) {
            IndirectBufferView view{};
            const PlacedInputContext placed_context{tr->key, i, srv.source, srv.a};
            if (srv.source == 1 && indexed) {
                const auto& vb = pass.vb[0];
                if (vb.StrideInBytes && vb.StrideInBytes <= 0x3fff && vb.SizeInBytes % vb.StrideInBytes == 0 &&
                    vb.BufferLocation <= 0xffffffffffffull) {
                    const std::uint32_t stream[]{static_cast<UINT>(vb.BufferLocation),
                        static_cast<UINT>(vb.BufferLocation >> 32) | vb.StrideInBytes << 16, vb.SizeInBytes / vb.StrideInBytes, 0};
                    view = indirect_table_buffer(self, stream, true, nullptr,
                        u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP,
                        D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, false, false, &placed_context);
                    indexed_vertices = vb.SizeInBytes / vb.StrideInBytes;
                }
            } else if (entry_ok) {
                u64 decoded_address = 0, decoded_bytes = 0;
                view = indirect_table_buffer(self, words, false, nullptr,
                    u64{4} << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP,
                    D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, false, false, &placed_context,
                    &decoded_address, &decoded_bytes);
                if (srv.source == 0) {
                    address = decoded_address;
                    bytes = static_cast<std::size_t>(decoded_bytes);
                }
            }
            if (srv.expected_stride && (view.stride != srv.expected_stride || view.bytes > UINT_MAX ||
                                       view.bytes % srv.expected_stride)) {
                if (indirect) indirect->set_refusal("indexed raw SRV record stride mismatch",
                                                    indirect_refusal_code::incomplete_table_buffer);
                log_incomplete_buffer(tr->key, i, srv.source, srv.a, address, bytes, "indexed raw SRV stride mismatch");
                log("x2w-draw indexed raw SRV %u needs stride %u, got %u", i, srv.expected_stride, view.stride);
                ReleaseSRWLockExclusive(&draw_lock);
                return false;
            }
            if (!view.resource || (indirect && view.resource == indirect->argument) || view.offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT) {
                if (indirect) indirect->set_refusal(
                    srv.source == 1 ? "translated indexed draw requires a complete GPU-backed vertex stream"
                                    : "translated draw requires a complete GPU-backed table buffer range",
                    srv.source == 1 ? indirect_refusal_code::incomplete_vertex_stream
                                    : indirect_refusal_code::incomplete_table_buffer);
                log_incomplete_buffer(tr->key, i, srv.source, srv.a, address, bytes, "incomplete GPU-backed buffer range");
                if (srv.source == 2) diagnose_root_srv(self, address);
                ReleaseSRWLockExclusive(&draw_lock);
                return false;
            }
            if (!view.upload)
                require_state(self, view.resource, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            strides[i] = view.stride;
            buffer_view(dest, view.resource, view.offset, static_cast<std::size_t>(view.bytes));
            continue;
        }
        if (srv.source == 0 && words[0] == view_token_magic && entry) {
            // A view the title created: a constant buffer view names its memory directly; a buffer
            // shader-resource view names a range of its resource's title memory.
            ViewRecord record{};
            buffer_token_known = token_view(words, record);
            if (record.slot == 17 && record.desc_bytes >= 12) {
                std::uint32_t size = 0;
                std::memcpy(&address, record.desc, 8);
                std::memcpy(&size, record.desc + 8, 4);
                bytes = size;
            } else if (!srv.physical_span && record.slot == 18 && record.desc_bytes >= 40) {
                D3D12_SHADER_RESOURCE_VIEW_DESC view;
                std::memcpy(&view, record.desc, 40);
                Wrapper* resource = as_wrapper(reinterpret_cast<const void*>(record.resource));
                if (view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && resource && resource->own().title_memory) {
                    const bool typed_view = !view.Buffer.StructureByteStride && view.Format != DXGI_FORMAT_R32_TYPELESS;
                    const UINT element = view.Buffer.StructureByteStride ? view.Buffer.StructureByteStride
                                         : typed_view ? x2w_startup::typed_buffer_format_bytes(view.Format) : 4;
                    address = reinterpret_cast<u64>(resource->own().title_memory) + view.Buffer.FirstElement * element;
                    bytes = std::size_t{view.Buffer.NumElements} * element;
                    strides[i] = view.Buffer.StructureByteStride ? view.Buffer.StructureByteStride : element;
                }
            }
        }
        if (srv.physical_span) {
            if (!buffer_token_known || !address || bytes < *srv.physical_span)
                return refuse_physical("missing CBV record or insufficient CBV span");
            bytes = *srv.physical_span;
        }
        if (srv.source == 0 && words[0] != view_token_magic && entry) {
            // A hardware buffer descriptor the title wrote itself: base address, stride and record count.
            address = words[0] | (static_cast<u64>(words[1] & 0xffff) << 32);
            strides[i] = (words[1] >> 16) & 0x3fff;
            bytes = static_cast<std::size_t>(strides[i] ? strides[i] : 1) * words[2];
        }
        const std::size_t view_bytes = bytes;  // before the 16 MiB copy cap
        if (bytes > (16u << 20)) {
            bytes = 16u << 20;
            // Formatted loads past the copy would read zeros on the desktop; refuse the draw instead.
            if (formatted.entry) {
                InterlockedIncrement(&formatted_draws_refused);
                static LONG refused;
                if (first_calls(refused, 6))
                    log("x2w-draw %016llx srv %u: formatted buffer refused (buffer larger than the 16 MiB draw copy)", tr->key, i);
                ReleaseSRWLockExclusive(&draw_lock);
                return false;
            }
        }
        // A buffer binding that ends up without a readable range counts as a null binding with its cause.
        const auto count_buffer = [&](bool bound) {
            x2w_local::BindingFacts buffer_facts;
            buffer_facts.from_table = srv.source == 0;
            buffer_facts.entry_readable = entry_ok;
            buffer_facts.token_magic = entry_ok && words[0] == view_token_magic;
            buffer_facts.token_known = buffer_token_known;
            buffer_facts.bound = bound;
            count_null_binding(x2w_local::classify_null_binding(buffer_facts));
        };
        // X2W_D3D12_TABLE_ALIAS=1: a table buffer whose whole range lies in a placed buffer that aliases title memory
        // binds that alias, as vertex streams do, instead of a frame copy. The GPU then reads the bytes at execution,
        // not as they were when the draw was recorded, and the range is not cut at 16 MiB.
        static const bool table_alias = x2w_local::env_on("X2W_D3D12_TABLE_ALIAS");
        // The raw view covers whole DWORDs, so the alias must hold the rounded range.
        const std::size_t raw_bytes = (view_bytes + 3) & ~std::size_t{3};
        if (table_alias && srv.source == 0 && !formatted.entry && address && view_bytes && raw_bytes <= (512u << 20)) {
            const auto table_placed = placed_buffer_range(self->own().list_device, address, raw_bytes);
            if (!table_placed.reject && table_placed.alias && table_placed.owner &&
                InterlockedCompareExchange(&table_placed.owner->own().refs, 0, 0)) {
                const u64 view_offset = address - reinterpret_cast<u64>(table_placed.owner->own().title_memory);
                if (view_offset % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT == 0 &&
                    retain_with_recording(self, x2w_startup::ComPtr<ID3D12Resource>(table_placed.alias))) {
                    // The same alias can also be this draw's live index buffer; it then keeps both read states.
                    const bool shared_index = table_placed.alias == live_index_resource;
                    index_read_as_table |= shared_index;
                    require_state(self, table_placed.alias, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                  D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE |
                                  (shared_index ? D3D12_RESOURCE_STATE_INDEX_BUFFER : D3D12_RESOURCE_STATE_COMMON));
                    buffer_view(dest, table_placed.alias, view_offset, raw_bytes);
                    count_buffer(true);
                    continue;
                }
            }
        }
        if (placed.reject || (placed.owner && !InterlockedCompareExchange(&placed.owner->own().refs, 0, 0))) {
            buffer_view(dest, nullptr, 0, 0);
            count_buffer(false);
            continue;
        }
        if (placed.owner && bytes % 4 != 0) {
            // Preserve tight byte-sized streams. The desktop raw view is rounded
            // to a DWORD, so initialise its final padding without reading the guest.
            const auto padded = (bytes + 3) & ~std::size_t{3};
            ID3D12Resource* chunk = nullptr;
            const bool readable_range = readable_window(address, bytes) >= bytes;
            auto* target = readable_range ? reserve_upload_ring(self, padded, &offset, &chunk) : nullptr;
            if (readable_range && !target) {
                // The guest memory is there; only the copy failed. A null binding would read zeros as if the title had bound nothing.
                static LONG copy_refused;
                if (first_calls(copy_refused, 6))
                    log("x2w-draw %016llx srv %u: buffer copy failed (upload ring), draw refused", tr->key, i);
                count_null_binding(x2w_local::NullCause::ring_full);
                ReleaseSRWLockExclusive(&draw_lock);
                return false;
            }
            if (target) {
                std::memcpy(target, reinterpret_cast<const void*>(address), bytes);
                std::memset(target + bytes, 0, padded - bytes);
            }
            buffer_view(dest, target ? chunk : nullptr, offset, padded);
            count_buffer(target != nullptr);
            continue;
        }
        if (placed.alias && address % D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT == 0 && bytes) {
            require_state(self, placed.alias, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            buffer_view(dest, placed.alias, address - reinterpret_cast<u64>(placed.owner->own().title_memory), bytes);
            continue;
        }
        ID3D12Resource* chunk = nullptr;
        const bool readable_range = address && bytes && readable_window(address, bytes) >= bytes;
        bool have = readable_range && frame_copy(self, address, bytes, &offset, &chunk);
        if (srv.physical_span && !have) return refuse_physical("CBV range could not be copied");
        if (have) trace_compute_output_use(self, OutputUse::shader_guest_read, "graphics-guest-upload-copied", nullptr,
                                           address, 0, bytes, tr->key);
        // Experiment (X2W_DRAW_NULL_IDENTITY=1): an empty buffer slot reads as repeated identity
        // matrices instead of zeros. The start-up screen's last pass takes its world matrix from a
        // slot the title leaves empty here; why is not known yet.
        static const bool identity_for_null = x2w_local::env_on("X2W_DRAW_NULL_IDENTITY");
        if (!have && formatted.entry) {
            // A readable range whose copy failed (upload ring full) is a ring_full refusal, not an unresolved buffer.
            log_incomplete_buffer(tr->key, i, srv.source, srv.a, address, bytes, "formatted buffer unresolved");
            if (srv.source == 2) diagnose_root_srv(self, address);
            if (readable_range) count_null_binding(x2w_local::NullCause::ring_full);
            InterlockedIncrement(&formatted_draws_refused);
            static LONG refused;
            if (first_calls(refused, 6))
                log("x2w-draw %016llx srv %u: formatted buffer refused (unresolved buffer)", tr->key, i);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
        if (readable_range && !have) {
            // The guest memory is readable and only the frame copy failed (upload ring full): refuse the draw instead of
            // binding null, which would read zeros as if the title had bound nothing.
            static LONG copy_refused;
            if (first_calls(copy_refused, 6))
                log("x2w-draw %016llx srv %u: buffer copy failed (upload ring), draw refused", tr->key, i);
            log_incomplete_buffer(tr->key, i, srv.source, srv.a, address, bytes, "buffer copy failed");
            count_null_binding(x2w_local::NullCause::ring_full);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
        if (!have && identity_for_null) {
            static float identity[64];
            for (int k = 0; k < 64; ++k) identity[k] = (k % 16) % 5 == 0 ? 1.0f : 0.0f;
            address = reinterpret_cast<u64>(identity);
            bytes = sizeof(identity);
            have = frame_copy(self, address, bytes, &offset, &chunk);
        }
        buffer_view(dest, have ? chunk : nullptr, offset, bytes);
        count_buffer(have);
        if (first_calls(tr->logged_bindings, 8)) {
            char head[3 * 48 + 1] = "";
            if (have) hex_text(reinterpret_cast<const void*>(address), bytes < 48 ? bytes : 48, head, sizeof(head));
            log("x2w-draw   %016llx srv %u buffer source %d(%d,%d): entry 0x%llx words %08x %08x %08x %08x -> address 0x%llx, %zu bytes, stride %u: %s [%s]",
                tr->key, i, srv.source, srv.a, srv.b, entry, words[0], words[1], words[2], words[3], address, bytes, strides[i],
                have ? "bound" : "NULL", head);
        }
    }
    for (UINT j = 0; j < tr->uavs.size(); ++j) {
        const D3D12_CPU_DESCRIPTOR_HANDLE dest{draw_heap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T{first + n + j} * draw_heap_increment};
        note_linear_gpu_write_resource(self, uav_bindings[j].resource);
        require_state(self, uav_bindings[j].resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        if (tr->uavs[j].raw) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            barrier.UAV.pResource = uav_bindings[j].resource;
            list->ResourceBarrier(1, &barrier);
        }
        diag_placed_touch(uav_bindings[j].resource, false);
        device_of(the_device)->CreateUnorderedAccessView(uav_bindings[j].resource, nullptr, &uav_bindings[j].view, dest);
        static LONG shown;
        if (first_calls(shown, 6)) {
            if (uav_bindings[j].view.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
                log("x2w-draw   %016llx uav %u: resource %p format %d array [%u..%u) mip 0", tr->key, j,
                    static_cast<void*>(uav_bindings[j].resource), uav_bindings[j].view.Format,
                    uav_bindings[j].view.Texture2DArray.FirstArraySlice,
                    uav_bindings[j].view.Texture2DArray.FirstArraySlice + uav_bindings[j].view.Texture2DArray.ArraySize);
            else
                log("x2w-draw   %016llx uav %u: resource %p format %d mip 0", tr->key, j,
                    static_cast<void*>(uav_bindings[j].resource), uav_bindings[j].view.Format);
        }
    }
    static LONG checks;
    if ((InterlockedIncrement(&checks) & 63) == 1) check_device("translated draw views", 0);
    std::uint32_t values[32] = {};
    for (std::size_t i = 0; i < tr->uds.size(); ++i) {
        const Translation::Ud& ud = tr->uds[i];
        values[i] = ud.kind == Translation::rect ? (rect && !indexed_rect ? 1u : 0u)
            : ud.kind == Translation::base_vertex ? static_cast<std::uint32_t>((indexed ? base_vertex : static_cast<INT>(start)) - vertex_first)
            : ud.kind == Translation::start_instance ? start_instance
            : ud.kind == Translation::root_constant ? ((ud.a >= 0 && ud.a < 16 && ud.b >= 0 && ud.b < 8) ? pass.constants[ud.a][ud.b] : 0)
            : ud.kind == Translation::stride && ud.a >= 0 && ud.a < 32 ? strides[ud.a]
            : ud.kind == Translation::d16_unorm16 && ud.a >= 0 && ud.a < 32 ? d16_unorm16[ud.a]
            : ud.kind == Translation::desc_word3 ? formatted_buffers[ud.a].words[3] : 0;
    }
    // A desktop list with no viewport or scissor draws nothing: cover the first render target unless the title set its own.
    if (pass.target0 && (!pass.viewport_set || !pass.scissor_set)) {
        const D3D12_RESOURCE_DESC target = pass.target0->GetDesc();
        // Only the title's own calls set the flags; an automatic default is regenerated when render target 0 changes size.
        if (!pass.viewport_set && (pass.default_viewport_w != target.Width || pass.default_viewport_h != target.Height)) {
            const D3D12_VIEWPORT full{0.0f, 0.0f, static_cast<float>(target.Width), static_cast<float>(target.Height), 0.0f, 1.0f};
            list->RSSetViewports(1, &full);
            pass.default_viewport_w = target.Width;
            pass.default_viewport_h = target.Height;
        }
        if (!pass.scissor_set && (pass.default_scissor_w != target.Width || pass.default_scissor_h != target.Height)) {
            const D3D12_RECT full{0, 0, static_cast<LONG>(target.Width), static_cast<LONG>(target.Height)};
            list->RSSetScissorRects(1, &full);
            pass.default_scissor_w = target.Width;
            pass.default_scissor_h = target.Height;
        }
    }
    ID3D12Resource* validated = nullptr;
    if (indirect && indexed) {
        validated = validate_indexed_arguments(self, list, *tr, *indirect, indexed_vertices);
        if (!validated) {
            indirect->set_refusal("translated indexed argument validation could not be recorded",
                                  indirect_refusal_code::indexed_validation_failed);
            ReleaseSRWLockExclusive(&draw_lock);
            return false;
        }
    }
    list->SetPipelineState(pipeline);
    const bool depth_unbound = depth_target_unbind(list, *bound, pass, tr->key);
    if (fixed_stream) {
        if (fixed_resource) require_state(self, fixed_resource, D3D12_RESOURCE_STATE_GENERIC_READ);
        list->IASetVertexBuffers(0, 1, &fixed_view);
    }
    // X2W_DEPTH_STATE: the reference of the decoded stencil test is list state in D3D12. It replaces the one a
    // preceding OMSetStencilRef set, for draws of this pipeline only when a depth view is bound.
    const bool scoped_stencil_ref = bound->depth_from_registers && bound->has_stencil_ref &&
                                    pass_dsv_format(*bound, pass) != DXGI_FORMAT_UNKNOWN &&
                                    bound->stencil_ref != pass.stencil_reference;
    if (scoped_stencil_ref) list->OMSetStencilRef(bound->stencil_ref);
    list->SetGraphicsRootSignature(tr->root);
    ID3D12DescriptorHeap* samplers = tr->samplers.heap ? pass.sampler_heap.Get() : nullptr;
    if (!pass.heap_set || pass.bound_sampler_heap != samplers) {
        x2w_startup::bind_translated_heaps(list, draw_heap, samplers);
        pass.heap_set = true;
        pass.bound_sampler_heap = samplers;
    }
    list->SetGraphicsRoot32BitConstants(0, static_cast<UINT>(tr->uds.size()), values, 0);
    if (views) list->SetGraphicsRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE{draw_heap->GetGPUDescriptorHandleForHeapStart().ptr + u64{first} * draw_heap_increment});
    if (samplers) list->SetGraphicsRootDescriptorTable(x2w_startup::sampler_root_parameter(views), samplers->GetGPUDescriptorHandleForHeapStart());
    list->IASetPrimitiveTopology(pass.topology == 5 ? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    bool drawn = false;
    if (indirect) {
        if (validated) {
            list->IASetIndexBuffer(&indirect->indices.view);
            dred_marker(list, "ei-idx-xlat", tr->key);
            list->ExecuteIndirect(tr->indexed_signature.Get(), 1, validated, 4, validated, 0);
        } else {
            require_state(self, indirect->argument, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            dred_marker(list, "ei-draw-xlat", tr->key);
            list->ExecuteIndirect(indirect->signature, 1, indirect->argument, indirect->offset, nullptr, 0);
        }
        // The translated root invalidated the desktop arguments of the tracked guest root.
        if (pass.graphics_root) list->SetGraphicsRootSignature(pass.graphics_root);
        pass.srv_bound = 0;
        drawn = true;
    } else if (indexed) {
        u64 offset = 0;
        ID3D12Resource* index_chunk = nullptr;
        auto view = live_indices;
        if (live_index_resource) {
            if (live_index_resource != fixed_resource)
                require_state(self, live_index_resource, D3D12_RESOURCE_STATE_INDEX_BUFFER |
                              (index_read_as_table ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE |
                                                         D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                                                   : D3D12_RESOURCE_STATE_COMMON));
        } else if (indices_ok && frame_copy(self, index_address, index_total, &offset, &index_chunk) && index_chunk) {
            view = {index_chunk->GetGPUVirtualAddress() + offset, static_cast<UINT>(index_total),
                    index_bytes == 2 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
        }
        if (view.BufferLocation) {
            list->IASetIndexBuffer(&view);
            const auto red_samples = red_producer_draw_before(self, list, "translated-draw", tr->key);
            list->DrawIndexedInstanced(count, instances ? instances : 1, 0, fixed_stream ? base_vertex : 0, start_instance);
            red_producer_draw_after(self, red_samples);
            drawn = true;
        }
    } else {
        const auto red_samples = red_producer_draw_before(self, list, "translated-draw", tr->key);
        list->DrawInstanced(rect && !geometry_rect ? count / 3 * 6 : count, instances ? instances : 1,
                            fixed_stream ? start : 0, start_instance);
        red_producer_draw_after(self, red_samples);
        drawn = true;
    }
    if (depth_unbound) depth_target_rebind(list, pass);
    if (scoped_stencil_ref) list->OMSetStencilRef(pass.stencil_reference);
    if (drawn && !indirect) draw_dump_after(self, list, tr->key, count);
    ReleaseSRWLockExclusive(&draw_lock);
    if (indirect) return drawn;
    if (first_calls(tr->logged_draws, 10) || (count > 100 && first_calls(tr->logged_large, 12))) {
        char indices[3 * 24 + 1] = "";
        if (indexed && pass.ib.BufferLocation) hex_text(reinterpret_cast<const void*>(pass.ib.BufferLocation + u64{start} * 2), 24, indices, sizeof(indices));
        log("x2w-draw %s(%u, %u, start %u, base %d) pipeline %016llx topology 0x%x -> %s; entry [%x %x %x %x %x %x]; ib 0x%llx+%u fmt %d [%s]; "
            "vb 0x%llx %u/%u; targets %u", indexed ? "indexed" : "draw", count, instances, start, base_vertex, tr->key, pass.topology,
            drawn ? "drawn" : "skipped (index data)", values[0], values[1], values[2], values[3], values[4], values[5], pass.ib.BufferLocation,
            pass.ib.SizeInBytes, pass.ib.Format, indices, pass.vb[0].BufferLocation, pass.vb[0].SizeInBytes, pass.vb[0].StrideInBytes,
            pass.target_count);
    }
    return drawn;
}

bool draw_translated(Wrapper* self, bool indexed, UINT count, UINT instances, UINT start, INT base_vertex, UINT start_instance)
{
    return draw_translated(self, indexed, count, instances, start, base_vertex, start_instance, nullptr);
}

LONG missing_shader_fallback_draws;

void count_direct_draw(Wrapper* self, bool drawn)
{
    InterlockedIncrement(drawn ? &translated_draws : &untranslated_draws);
    if (drawn) return;
    const auto& refusal = last_draw_refusal;
    const u64 key = refusal.code && refusal.key ? refusal.key : known_pipeline_key(pass_of(self).pipeline);
    direct_draw_refusal_census.note(key, refusal.code, InterlockedCompareExchange(&frame_number, 0, 0));
    if (pipeline_colour_enabled()) draw_pipeline_colour(self, refusal.key, refusal.why);
}

void draw_startup_direct(Wrapper* self, UINT count, UINT instances, UINT start, UINT start_instance)
{
    bool used_fallback = false;
    const bool drawn = draw_translated(self, false, count, instances, start, 0, start_instance, nullptr, &used_fallback);
    if (used_fallback) {
        const LONG n = InterlockedIncrement(&missing_shader_fallback_draws);
        if (n == 1) log("x2w-draw recorded first missing shader fallback");
    } else {
        count_direct_draw(self, drawn);
    }
}

const char* draw_translated_indirect(Wrapper* self, ID3D12CommandSignature* signature, ID3D12Resource* argument, u64 offset,
                                     const IndirectIndexView& indices)
{
    TranslatedIndirectDraw draw{signature, argument, offset, indices};
    if (!draw_translated(self, indices.resource != nullptr, 0, 0, 0, 0, 0, &draw)) {
        // An indirect gate that called set_refusal names the cause in draw.refusal, and that text is kept: from
        // "resource binding refused after the pipeline was created" on, the thread's note is generic. Otherwise
        // the shared gates' note on this thread is the more specific one (a gate that set only refusal_code).
        if (pipeline_colour_enabled()) {
            const bool named = draw.refusal != TranslatedIndirectDraw::unnamed_refusal;
            draw_pipeline_colour(self, draw.shader_key ? draw.shader_key : last_draw_refusal.key,
                                 named || !last_draw_refusal.why[0] ? draw.refusal : last_draw_refusal.why);
        }
        static LONG refused;
        if (draw.shader_key) {
            const bool first_pair = indirect_draw_refusal_census.note(draw.shader_key, draw.refusal_code);
            if (first_pair || first_calls(refused, 32))
                log("x2w-render translated ExecuteIndirect Draw refused, shader %016llx: %s", draw.shader_key, draw.refusal);
        }
        return draw.refusal;
    }
    InterlockedIncrement(&translated_draws);
    static LONG reported;
    if (first_calls(reported, 16))
        log("x2w-render translated ExecuteIndirect %s recorded, shader %016llx, offset 0x%llx",
            indices.resource ? "DrawIndexed" : "Draw", draw.shader_key, offset);
    return nullptr;
}

// List slot 32, SetDescriptorHeaps. Track the title's shader-visible sampler
// source while translated draws use their own physical descriptor heaps, and the
// title memory of the view heap for a program that indexes the heap itself.
void __stdcall list_set_descriptor_heaps(Wrapper* self, UINT count, void* const* heaps)
{
    x2w_startup::SamplerSource source;
    u64 sampler_wrapper = 0;
    x2w_startup::ViewTable heap_records;
    UINT heap_entries = 0;
    x2w_startup::ViewHeapSelection view_heaps;
    UINT bound_view_heaps = 0, visible_view_count = 0;
    if (count && count <= 4 && x2w_local::readable(heaps, std::size_t{count} * sizeof(*heaps))) {
        AcquireSRWLockShared(&note_lock);
        for (UINT i = 0; i < count; ++i) {
            for (const HeapInfo& heap : heap_infos()) {
                if (heap.wrapper == reinterpret_cast<u64>(heaps[i]) &&
                    heap.type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    view_heaps.note(heap.wrapper, heap.desktop_gpu != 0, heap.logical_count, heap.count);
                if (heap.wrapper == reinterpret_cast<u64>(heaps[i]) &&
                    heap.type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                {
                    ++bound_view_heaps;
                    visible_view_count = heap.desktop_gpu ? heap.logical_count : 0;
                    heap_records = x2w_startup::resolve_view_table(heap.desktop_gpu, heap.title_cpu, heap.logical_count,
                                                                   heap.increment, heap.desktop_gpu);
                    if (heap_records.address) heap_entries = heap.logical_count;
                }
                if (heap.wrapper == reinterpret_cast<u64>(heaps[i]) &&
                    heap.type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER && heap.desktop_gpu) {
                    sampler_wrapper = heap.wrapper;
                    source = {static_cast<std::uintptr_t>(heap.title_sampler_cpu), heap.count};
                }
            }
        }
        ReleaseSRWLockShared(&note_lock);
    }
    auto& pass = pass_of(self);
    if (pass.source_view_heap != view_heaps.graphics) {
        for (auto& table : pass.view_tables) table = {};
    }
    pass.compute_tables.set_view_heap(view_heaps.compute);
    pass.source_view_heap = view_heaps.graphics;
    pass.title_samplers = source;
    pass.sampler_heap_wrapper = sampler_wrapper;
    pass.title_view_heap = heap_records;
    pass.mesh_heap_slots = bound_view_heaps == 1 && heap_records.address ? visible_view_count : 0;
    pass.title_view_heap_entries = heap_entries;
}

// The table at a title GPU handle, looked up in the title's view heap (the one set by slot 32 when known).
x2w_startup::ViewTable resolve_title_table(const Pass& pass, u64 gpu_handle)
{
    x2w_startup::ViewTable table;
    TableReadLock tables;
    for (const HeapInfo& heap : heap_infos()) {
        if (heap.type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) continue;
        if (pass.source_view_heap && heap.wrapper != pass.source_view_heap) continue;
        if (!pass.source_view_heap && heap.logical_count > heap.count) continue;
        table = x2w_startup::resolve_view_table(heap.desktop_gpu, heap.title_cpu, heap.logical_count, heap.increment, gpu_handle);
        if (table.address) break;
    }
    return table;
}

// List slot 36 (desktop 32 + 4), SetGraphicsRootDescriptorTable(parameter, GPU handle): the table's
// address in the title's descriptor memory is kept for the draw.
void __stdcall list_table(Wrapper* self, UINT parameter, u64 gpu_handle)
{
    if (parameter >= 16) return;
    auto& pass = pass_of(self);
    pass.view_tables[parameter] = resolve_title_table(pass, gpu_handle);
}
// List slot 35 (desktop 31 + 4), SetComputeRootDescriptorTable(parameter, GPU handle). Recorded only for a later
// Dispatch; slot 33 keeps the desktop compute root bind.
void __stdcall list_compute_table(Wrapper* self, UINT parameter, u64 gpu_handle)
{
    static LONG dropped;
    if (!self->own().list_open) return;
    auto& pass = pass_of(self);
    if (!pass.compute_tables.set_table(parameter, resolve_title_table(pass, gpu_handle)) && first_calls(dropped, 4))
        log("x2w-render compute descriptor table dropped: parameter %u (%u parameters are kept)", parameter,
            x2w_startup::ComputeTables::max_parameters);
}
// Keeps the words of a root constants call; a call outside the 16 x 8 words kept is logged and cut or dropped.
static void store_root_constants(x2w_root_constants::Store& store, const char* kind, UINT parameter, UINT count,
                                 const std::uint32_t* data, UINT offset)
{
    if (!count || !x2w_local::readable(data, std::size_t{count} * 4)) return;
    const auto result = store.set(parameter, count, data, offset);
    static LONG refused;
    if (result != x2w_root_constants::Result::stored && first_calls(refused, 4))
        log("x2w-render %s root constants %s: parameter %u, offset %u, count %u (16 parameters of 8 words are kept)", kind,
            result == x2w_root_constants::Result::dropped ? "dropped" : "truncated", parameter, offset, count);
}
// List slot 40 (desktop 36 + 4), SetGraphicsRoot32BitConstants(parameter, count, data, offset).
void __stdcall list_root_constants(Wrapper* self, UINT parameter, UINT count, const std::uint32_t* data, UINT offset)
{
    static LONG dropped;
    if (count && (parameter >= 16 || offset >= 8 || count > 8 - offset) && first_calls(dropped, 4))
        log("x2w-render root constants %s: parameter %u, offset %u, count %u (16 parameters of 8 words are kept)",
            parameter >= 16 || offset >= 8 ? "dropped" : "truncated", parameter, offset, count);
    if (parameter >= 16 || offset >= 8 || !count || !x2w_local::readable(data, std::size_t{count} * 4)) return;
    Pass& pass = pass_of(self);
    for (UINT i = 0; i < count && offset + i < 8; ++i) pass.constants[parameter][offset + i] = data[i];
    if (pass.root && parameter < pass.root->size() &&
        (*pass.root)[parameter].type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS &&
        count <= 8 - offset && offset + count <= (*pass.root)[parameter].constants_count)
        pass.constant_words_bound[parameter] |= static_cast<unsigned char>(((1u << count) - 1) << offset);
}
// List slot 37 (desktop 33 + 4), SetComputeRoot32BitConstant(parameter, value, offset).
void __stdcall list_compute_constant(Wrapper* self, UINT parameter, UINT value, UINT offset)
{
    store_root_constants(pass_of(self).compute_constants, "compute", parameter, 1, &value, offset);
}
// List slot 39 (desktop 35 + 4), SetComputeRoot32BitConstants(parameter, count, data, offset).
void __stdcall list_compute_constants(Wrapper* self, UINT parameter, UINT count, const std::uint32_t* data, UINT offset)
{
    store_root_constants(pass_of(self).compute_constants, "compute", parameter, count, data, offset);
}
// List slot 47 (desktop 43 + 4), IASetIndexBuffer(view).
void __stdcall list_index_buffer(Wrapper* self, const D3D12_INDEX_BUFFER_VIEW* view)
{
    pass_of(self).ib = view && x2w_local::readable(view, sizeof(*view)) ? *view : D3D12_INDEX_BUFFER_VIEW{};
}
// List slot 48 (desktop 44 + 4), IASetVertexBuffers(start, count, views).
void __stdcall list_vertex_buffers(Wrapper* self, UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views)
{
    if (!views || !x2w_local::readable(views, std::size_t{count} * sizeof(*views))) return;
    if (start >= 8) return;
    Pass& pass = pass_of(self);
    for (UINT i = 0; i < count && i < 8 - start; ++i) {
        pass.vb[start + i] = views[i];
        pass.placed_vb[start + i] = placed_buffer_range(self->own().list_device, views[i].BufferLocation, views[i].SizeInBytes);
    }
}
// List slot 13, DrawIndexedInstanced(index count, instances, start index, base vertex, start instance).
void __stdcall list_draw_indexed(Wrapper* self, UINT count, UINT instances, UINT start, INT base_vertex, UINT start_instance)
{
    const bool drawn = draw_translated(self, true, count, instances, start, base_vertex, start_instance);
    count_direct_draw(self, drawn);
}
