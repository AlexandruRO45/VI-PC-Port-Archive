#pragma once
#include "mesh_pixel_heap.h"
#include "shader_compute_request.h"
#include "shader_translation_error.h"
#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct D3D12_ROOT_SIGNATURE_DESC1;
struct D3D12_ROOT_DESCRIPTOR_TABLE1;
namespace x2w {
enum class GpuStage;
struct GuestShaderStage;
enum class ComputeViewKind {
    buffer_srv,
    typed_buffer_srv,
    texture_srv,
    texture_uav,
    raw_vector_srv,
    half_scalar_uav,
    heap_stride_srv,
    raw_buffer_uav,
    typed_buffer_uav,
    half_buffer_uav,
    root_buffer_srv,
    comparison_texture_srv,
    half2_texture_uav,
    half4_texture_uav,
    cube_sample_srv,
    cube_comparison_srv,
    indexed_atomic_uav,
    d16_sample_srv,
    byte_window_srv,
    heap_buffer_srv, // A raw buffer read through ResourceDescriptorHeap[slot]; the slot is a GPU value.
    // The directly indexed sampler heap; entry n = title byte offset 16 * n (index parity); the runtime fills entries with
    // dynamic_sampler() (LOD clamp applied, valid for the explicit-LOD forms translated here); entry 2047 is the runtime
    // fallback and never read.
    heap_sampler,
    uint_texture_uav,
    float_texture_uav,
    float2_texture_uav,
    float3_texture_uav,
    packed_d16_x_uav, // Single low-halfword payload; desktop buffer view determines the element size.
    indexed_raw_srv, // Fixed-stride record read. required_bytes is one complete record and its checked stride.
    heap_typed_srv,  // A one-channel 32-bit typed buffer read the same way (HeapViewContract::typed_dword).
    // A raw buffer bound as a root UAV. The guest address is the root pointer plus a VGPR offset.
    root_buffer_uav,
    // Runtime-provided bindings of GPU-selected heap textures (view tokens). heap_token_srv: raw view over the title view-heap
    // memory (32-byte tokens); heap_token_dims_srv: one uint per view id (0 none, 0x20 a raw buffer view, else 1 +
    // image
    // dimension; the runtime that fills the table names the raw buffer views); the miss UAV
    // is one raw dword counting the waves that read the null slot.
    heap_token_srv,
    heap_token_dims_srv,
    heap_token_miss_uav,
    d16_load_srv // Float-exact D16 image loads require a format-aware runtime binding.
};
inline unsigned exact_texture_uav_channels(ComputeViewKind kind) {
    switch (kind) {
    case ComputeViewKind::float_texture_uav: return 1;
    case ComputeViewKind::float2_texture_uav: return 2;
    case ComputeViewKind::float3_texture_uav: return 3;
    default: return 0;
    }
}
inline bool accepts_cbv_window(ComputeViewKind kind) {
    return kind == ComputeViewKind::buffer_srv || kind == ComputeViewKind::byte_window_srv;
}
inline constexpr unsigned compute_resource_heap = ~0u;
// the directly indexed sampler heap; entry n is title byte offset 16 * n
inline constexpr unsigned compute_sampler_heap = ~0u - 1;
// The root parameter of the runtime-provided heap token bindings (not title tables).
inline constexpr unsigned compute_heap_token = ~0u - 2;
// A binding of the whole descriptor heap: it has no table register and no root parameter.
inline bool compute_heap_binding(ComputeViewKind kind) {
    return kind == ComputeViewKind::heap_buffer_srv || kind == ComputeViewKind::heap_typed_srv;
}
inline bool compute_buffer_uav(ComputeViewKind kind) {
    return kind == ComputeViewKind::raw_buffer_uav || kind == ComputeViewKind::typed_buffer_uav ||
           kind == ComputeViewKind::half_buffer_uav || kind == ComputeViewKind::packed_d16_x_uav ||
           kind == ComputeViewKind::indexed_atomic_uav;
}
// The widths of a typed buffer view (`srv/uav <i> typed`) in bytes: one to four 32-bit components.
inline bool typed_dword_view_bytes(unsigned bytes) { return bytes && bytes <= 16 && bytes % 4 == 0; }
struct IndexedAtomicView {
    unsigned stride = 0, count = 0; // Bytes per guest index and number of valid indices.
};
inline bool compute_uav(ComputeViewKind kind) {
    return kind == ComputeViewKind::texture_uav || kind == ComputeViewKind::half_scalar_uav ||
           kind == ComputeViewKind::half2_texture_uav || kind == ComputeViewKind::half4_texture_uav ||
           kind == ComputeViewKind::uint_texture_uav || kind == ComputeViewKind::root_buffer_uav ||
           kind == ComputeViewKind::heap_token_miss_uav ||
           exact_texture_uav_channels(kind) || compute_buffer_uav(kind);
}
struct ComputeViewBinding {
    ComputeViewKind kind = ComputeViewKind::buffer_srv;
    unsigned root_parameter = 0;
    unsigned byte_offset = 0;
    unsigned shader_register = 0;
    unsigned required_bytes = 0;
    unsigned array_count = 1, array_position = 0;
    unsigned image_dimension = 1; // ISA dimension field; 1 denotes Texture2D.
    enum class ScalarTable { unknown, reflected_cbv, declared_cbv, srv };
    ScalarTable scalar_table = ScalarTable::unknown;
    bool requires_identity_dst_sel = false;
    // A graphics scalar buffer load with an SGPR offset has no fixed byte bound.
    bool dynamic_scalar_load = false;
};
inline bool runtime_root_buffer_uav(const ComputeViewBinding &binding) {
    return binding.kind == ComputeViewKind::root_buffer_uav && binding.byte_offset == 0 &&
           binding.array_count == 1 && binding.array_position == 0 && !binding.requires_identity_dst_sel &&
           binding.scalar_table == ComputeViewBinding::ScalarTable::unknown;
}
bool apply_reflected_table_use(ComputeViewBinding &binding, const GuestShaderStage &stage,
                               std::optional<unsigned> packed_sgpr = {});
void apply_scalar_table_layout(ComputeViewBinding &binding, const D3D12_ROOT_DESCRIPTOR_TABLE1 &table);
struct ComputeSampler {
    std::array<unsigned, 4> words{};
    bool explicit_lod = false;
    bool comparison = false;
};
struct ComputeConstants {
    unsigned root_parameter;
    unsigned first_sgpr;
    unsigned count;
};
// Both graphics stages read a single desktop b0. Pack each guest root once,
// in parameter order, irrespective of the SGPR order in either stage.
struct GraphicsConstantLayout {
    std::array<unsigned, 16> counts{};
    unsigned offset(unsigned parameter) const {
        unsigned position = 0;
        for (unsigned r = 0; r < parameter; ++r)
            position += counts.at(r);
        return position;
    }
    void include(unsigned parameter, unsigned count) {
        if (parameter >= counts.size() || !count || count > 32)
            throw UnsupportedComputeShader("invalid graphics root constant range");
        if (counts[parameter] < count)
            counts[parameter] = count;
        if (offset(static_cast<unsigned>(counts.size())) > 32)
            throw UnsupportedComputeShader("linked graphics root exceeds 32 words");
    }
};
struct GraphicsLinkage {
    std::string name{};
    unsigned index = 0, row = 0, first = 0, width = 0;
    unsigned component = 0, used = 0, kind = 0, interpolation = 0;
};
struct MeshHeapRead {
    unsigned root_parameter, dword, mask;
    unsigned shift{}, base{}; // R32_UINT SRV at ((root constant >> shift) & mask) + base.
};
// Formatted mesh reads of heap buffers chosen by GPU data, checked through view tokens (MeshStageLayout::heap_tokens).
// The title keeps a 32-byte view token at the descriptor address of a registered view: word 0 heap_token_magic,
// word 1 the view id. Per read the shader loads those words from token_srv at the guest byte address, looks up the
// view kind of the id in kinds_srv (one uint per view id) and reads ResourceDescriptorHeap[base + id] when the magic
// matches, id < count and the kind has the heap_token_r32_uint_buffer bit; otherwise it reads the null slot and the first lane
// of the wave adds one to the uint at byte 0 of miss_uav. base, count and null are words 0-2 of cbuffer b1.
inline constexpr unsigned heap_token_magic = 0x56573258u;
inline constexpr unsigned heap_token_r32_uint_buffer = 16;
struct MeshHeapTokens {
    unsigned token_srv, kinds_srv, miss_uav, reads;
};
struct ComputeStrideSource {
    unsigned shader_register;
    bool writable;
};

struct TranslationOptions {
    bool mesh_partial_zero = false;
};
// First-use process snapshot shared by the frontend cache and lowering.
const TranslationOptions &translation_options();
struct NativeComputeShader {
    std::vector<PixelHeapSpan> pixel_heap_spans;
    std::vector<MeshHeapRead> mesh_heap_reads;
    bool mesh_texture_heap_slot_map = false;
    bool mesh_texture_heap_d16 = false;
    bool pixel_texture_heap_slot_map = false;
    bool pixel_quad_coverage_branch = false;
    std::vector<unsigned> pixel_descriptor_word_tables;
    // Pair of guest root parameter and byte offset of a numerically read image descriptor.
    std::vector<std::pair<unsigned, unsigned>> pixel_descriptor_records;
    // A mesh stage reads guest V# words numerically. The runtime binds a 1024-entry table of eight-dword
    // descriptors as a root SRV at this guest root parameter's register number in space 2.
    unsigned mesh_descriptor_word_table = ~0u;
    std::optional<MeshHeapTokens> mesh_heap_tokens;
    std::vector<GraphicsLinkage> inputs, outputs;
    std::vector<ComputeConstants> constants;
    // Additional b0 words, after root constants, read from these bound buffer views.
    std::vector<ComputeStrideSource> stride_sources;
    // After the stride words: {SRV register, field} of the sampled 2D texture whose descriptor dimension field is
    // read. Field 0 is width - 1, field 1 the most detailed mip of the view.
    std::vector<std::pair<unsigned, unsigned>> image_fields;
    // More b0 words after the stride and image field words, 0, 5 or 7: base1d, base2d, base2da, count, null (heap
    // token textures), then baseraw, nullraw when a GPU-selected raw buffer is read through its view token.
    unsigned heap_token_word_count = 0;
    std::string hlsl, dxil_ir;
    std::vector<ComputeViewBinding> bindings;
    std::vector<ComputeSampler> samplers;
    bool sampler_heap = false;
    unsigned instruction_count{};
    std::array<unsigned, 3> group{};
    bool vertex_fetch = false;
    std::array<unsigned, 8> pixel_writes{};
};
bool operator==(const NativeComputeShader &left, const NativeComputeShader &right);
// The view class a GPU-selected descriptor heap slot is read as. none: the slot and its view type are not known, so a
// heap read is refused. raw_buffer: the capture says the selected slot is a raw buffer SRV. other: the capture names a
// view type that is not translated (refused when the shader reads the heap).
// Under raw_buffer the direct path also reads the byte-address rewrite of the selected descriptor (stride read,
// max(stride, 1), byte count, stride cleared, raw out-of-bounds mode) as the same raw view. The caller guarantees that
// every slot the program can select is a raw view whose size is the guest range num_records * max(stride, 1); the
// translator does not check that, nor the swizzle bits (word 1 bits 31:30) or the other word 3 fields.
// typed_dword: only typed loads (buffer_load_format_x, an idxen element index or none, no offsets) read the heap; raw
// loads and byte windows are refused. The caller guarantees that every slot the program can select is a typed buffer SRV
// of R32_UINT, R32_SINT or R32_FLOAT (default mapping, no flags, no structure stride), bound as R32_UINT over the same
// resource and element range, and that the guest descriptor it stands for has stride 4, a 32-bit UINT/SINT/FLOAT data
// format, identity dst_sel_x, swizzle and add_tid disabled, and the out-of-bounds rule "index >= num_records reads 0",
// with num_records equal to the view's element count. The translator checks none of these values.
// raw_and_typed_dword: a program reads some heap slots raw (raw loads and byte windows, all raw_buffer rules) and others
// with typed loads (all typed_dword rules). Each heap load is emitted by its own kind: buffer_load_format_* (kind
// typed_buffer_srv, any channel count) takes the typed path, where more than one channel is refused as under
// typed_dword; every other kind, tbuffer_load_format_* through a plain or rewritten heap descriptor included, takes the
// raw path. The caller guarantees the raw_buffer conditions for every slot a raw load or byte window can select and
// the typed_dword conditions for every slot a typed load can select. The
// translator cannot tell which heap index feeds which load, does not limit the number of heap loads, and checks none of
// these conditions. Under every contract, a program whose heap loads use more selectors than were captured is outside
// what the capture proves.
enum class HeapViewContract : unsigned { none, raw_buffer, typed_dword, raw_and_typed_dword, other };
NativeComputeShader translate_compute(const ComputeRequest &request, unsigned entry_byte_offset,
                                      bool direct_dxil = false);
NativeComputeShader translate_compute_container(ComputeContainer container,
                                                HeapViewContract heap_view = HeapViewContract::none);
struct NativeVertexElement {
    std::string semantic;
    unsigned index, format, slot, offset, classification, step_rate;
    bool used = false;
};
struct DirectGraphicsPair {
    NativeComputeShader vertex, pixel;
    std::vector<NativeVertexElement> input_layout;
    // GuestShaderStage::target_components of the pixel stage: the target types an RTV variant asked for.
    std::array<unsigned char, 8> target_components{};
    std::uint32_t physical_table_srvs = 0;
    GraphicsConstantLayout constant_layout() const {
        GraphicsConstantLayout layout;
        for (auto *stage : {&vertex, &pixel})
            for (const auto &block : stage->constants)
                layout.include(block.root_parameter, block.count);
        return layout;
    }
};
DirectGraphicsPair translate_graphics_pair(std::string_view a, std::string_view b,
                                          const D3D12_ROOT_SIGNATURE_DESC1 &layout, std::string_view pixel_entry = {},
                                          std::optional<GpuStage> first_stage = {},
                                          const std::array<unsigned char, 8> &target_components = {},
                                          std::optional<std::array<bool,2>> stage_wave32 = {},
                                          bool extended_fixed_params = false);
DirectGraphicsPair translate_graphics_pair(std::string_view a, std::string_view b);
void validate_raster_link(const NativeComputeShader &producer, const NativeComputeShader &pixel);
DirectGraphicsPair translate_reflected_graphics(GuestShaderStage &vs, GuestShaderStage &ps,
                                                const D3D12_ROOT_SIGNATURE_DESC1 &layout);
std::string native_rectangle_geometry(const std::vector<GraphicsLinkage>& vertex_outputs,
                                      const std::vector<GraphicsLinkage>& pixel_inputs);
NativeComputeShader translate_graphics_container(const std::string &bytes, bool pixel,
                                                 const D3D12_ROOT_SIGNATURE_DESC1 *root = nullptr,
                                                 bool quad_coverage_branch = false);
struct MeshRootInput {
    unsigned sgpr, root_parameter, constant_count; // Zero words denotes a table unless root_address is set.
    bool root_address{};
};
struct MeshRootMapping {
    std::vector<MeshRootInput> inputs;
    std::optional<unsigned> resource_heap_sgpr;
};
MeshRootMapping derive_mesh_root_mapping(const D3D12_ROOT_SIGNATURE_DESC1 &root);
struct MeshStageLayout {
    unsigned threads = 0, max_vertices = 0, max_primitives = 0, topology = 0, group_stride = 0;
    bool wave32 = false;
    std::vector<MeshRootInput> root_inputs{};
    std::optional<unsigned> resource_heap_sgpr{};
    bool validate_uint_heap_reads{};
    // With validate_uint_heap_reads: a heap descriptor at a GPU-computed byte offset (a proven multiple of 32) is
    // read through its view token (MeshHeapTokens); the runtime then provides the token views and cbuffer b1.
    bool heap_tokens{};
    bool packed_parameters{};
    bool texture_heap_slot_map{};
};
NativeComputeShader translate_mesh_pixel_program(std::string_view code, unsigned enable, unsigned address,
                                                 unsigned wave_size, const D3D12_ROOT_SIGNATURE_DESC1 *root = nullptr);
NativeComputeShader translate_mesh_program(const std::string &code, const MeshStageLayout &layout);
NativeComputeShader translate_mesh_program(const std::string &code, const MeshStageLayout &layout,
                                           const D3D12_ROOT_SIGNATURE_DESC1 &root);
NativeComputeShader translate_mesh_container(const std::string &container, bool validate_uint_heap_reads = false,
                                              bool texture_heap_slot_map = false);
} // namespace x2w
