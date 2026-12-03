// Opt-in slot 57 mesh layout for X2W_MESH57_DERIVE_STATE.
//
// A reviewed .mesh57-state profile still owns the MS entry layout. This reader accepts only the
// smallest program the mesh lowerer already runs: one s_mov_b32 of an integer immediate into m0
// immediately before the only s_sendmsg GS_ALLOC_REQ (0xbf900009). The immediate is
// (primitives << 12) | vertices. Anything else, including the group-memory count exchange, stays
// refused so a captured program cannot invent threads, a wave size, or a group stride.
//
// The wave mode and the thread-group size are never read from the instruction bytes. The same
// bytes assemble in wave32 and in wave64 (v_mbcnt_hi_u32_b32 is defined in wave32 and copies S1),
// so no opcode proves either one. The caller passes the declared group from trusted metadata;
// a program with no declared group is refused, and instructions that contradict the declared
// wave64 (a 32-bit EXEC write) are refused too.
#pragma once

#include "gfx1013_isa.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string_view>

namespace x2w_startup {

// The wave mode and thread-group size a derivation may rely on. Zero means unavailable.
struct MeshDeclaredGroup {
    unsigned wave_size = 0;
    unsigned threads = 0;
};

struct MeshDerivedLayout {
    unsigned threads = 0;
    unsigned vertices = 0;
    unsigned primitives = 0;
    unsigned topology = 0;
    unsigned group_stride = 0;
    unsigned wave_size = 0;
};

// What this path binds, and why a program that does not match is refused.
// group_stride stays 0: a program that reads the group id is not this layout.
// Returns an empty layout and a stable reason when the program is not the single immediate
// allocation, writes exec with a 32-bit instruction, does not prove a 64-thread lane id,
// does not export triangle indices, or has no declared wave64 group of 64 threads.
struct MeshLayoutRead {
    std::optional<MeshDerivedLayout> layout;
    const char* reason = nullptr;
};

// SOP1/SOP2/SOPK width, from the opcode name. A trailing _b64/_i64/_u64 writes a pair,
// except names that contain _i32_ (s_bcnt0_i32_b64, s_flbit_i32_i64): those write one
// 32-bit result. s_bitreplicate_b64_b32 writes a pair. The scalar transfer uses this split.
inline bool mesh57_name_ends(std::string_view name, std::string_view suffix) noexcept
{
    return name.size() >= suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline bool mesh57_name_starts(std::string_view name, std::string_view prefix) noexcept
{
    return name.size() >= prefix.size() && name.compare(0, prefix.size(), prefix) == 0;
}

inline bool mesh57_scalar_result_is_64(std::string_view name) noexcept
{
    if (name == "s_bitreplicate_b64_b32")
        return true;
    if (name.find("_i32_") != std::string_view::npos)
        return false;
    return mesh57_name_ends(name, "_b64") || mesh57_name_ends(name, "_i64") ||
        mesh57_name_ends(name, "_u64");
}

// The SDST field is not a data destination for these names. Compares write SCC.
// s_setpc_b64, s_swappc_b64 and s_rfe_b64 read the register as a PC.
// s_setreg writes a hardware register. Wait and subvector encodings pack a control word.
inline bool mesh57_scalar_sdst_is_not_data(std::string_view name) noexcept
{
    return name == "s_setpc_b64" || name == "s_swappc_b64" || name == "s_rfe_b64" ||
        name == "s_version" || mesh57_name_starts(name, "s_cmp") ||
        mesh57_name_starts(name, "s_setreg") || mesh57_name_starts(name, "s_waitcnt") ||
        mesh57_name_starts(name, "s_subvector");
}

inline MeshLayoutRead mesh57_read_layout(std::string_view code, MeshDeclaredGroup declared = {}) noexcept
{
    MeshLayoutRead out;
    out.reason = "derived mesh needs one immediate allocation";
    if (code.empty() || code.size() % 4 != 0)
        return out;
    try {
        bool previous_immediate = false;
        std::uint32_t previous_word = 0;
        unsigned allocations = 0;
        unsigned vertices = 0;
        unsigned primitives = 0;
        bool wave32 = false;
        bool exchange = false;
        bool lane_id = false;
        bool triangle_export = false;
        for (unsigned pc = 0; pc < code.size();) {
            std::uint32_t raw = 0;
            std::memcpy(&raw, code.data() + pc, sizeof(raw));
            const auto inst = x2w::gfx1013::instruction(code, pc);
            if (inst.size == 0 || pc + inst.size > code.size())
                return out;
            if (raw == 0xbf8a0000u)
                exchange = true;
            if (inst.name == "v_mbcnt_lo_u32_b32")
                lane_id = true;
            // v_mbcnt_lo maps every lane at or above 32 to 32. It shows the program uses the hardware
            // lane id; it does not say the wave mode. v_mbcnt_hi is valid in wave32 as well, so it is
            // not a wave64 signal either.
            if (inst.form == x2w::gfx1013::Form::exp && ((raw >> 4) & 63u) == 20u)
                triangle_export = true;
            // exec_lo is SGPR 126. A 32-bit write of it, including an implicit saveexec or
            // wrexec whose destination field is the saved register, is wave32. A 64-bit write of
            // the exec pair is valid in wave32 (it writes exec_lo and exec_hi), so it proves nothing.
            const bool implicit32 = inst.name.find("saveexec_b32") != std::string_view::npos ||
                inst.name.find("wrexec_b32") != std::string_view::npos;
            if (implicit32)
                wave32 = true;
            else if (!inst.name.empty() &&
                     (inst.form == x2w::gfx1013::Form::sop1 || inst.form == x2w::gfx1013::Form::sop2 ||
                      inst.form == x2w::gfx1013::Form::sopk) &&
                     ((raw >> 16) & 127u) == 126u && !mesh57_scalar_sdst_is_not_data(inst.name)) {
                if (!mesh57_scalar_result_is_64(inst.name))
                    wave32 = true;
            }
            if (raw == 0xbf900009u) {
                if (!previous_immediate)
                    return out;
                const unsigned next_vertices = previous_word & 4095u;
                const unsigned next_primitives = (previous_word >> 12) & 4095u;
                if ((previous_word >> 24) != 0 || next_vertices == 0 || next_primitives == 0 ||
                    next_vertices > 64u || next_primitives > 64u)
                    return out;
                vertices = next_vertices;
                primitives = next_primitives;
                ++allocations;
            }
            previous_immediate = false;
            previous_word = 0;
            if (inst.form == x2w::gfx1013::Form::sop1 && inst.name == "s_mov_b32") {
                const unsigned dst = (raw >> 16) & 127u;
                const unsigned src = raw & 255u;
                if (dst == 124u) {
                    if (src >= 128u && src <= 192u) {
                        previous_immediate = true;
                        previous_word = static_cast<std::uint32_t>(src - 128u);
                    } else if (src == 255u && inst.size >= 8u) {
                        std::uint32_t literal = 0;
                        std::memcpy(&literal, code.data() + pc + 4, sizeof(literal));
                        previous_immediate = true;
                        previous_word = literal;
                    }
                }
            }
            pc += inst.size;
        }
        if (allocations != 1 || exchange)
            return out;
        if (wave32) {
            out.reason = "derived mesh is wave32";
            return out;
        }
        // The wave mode and the group size come from the caller, never from these bytes.
        if (declared.wave_size == 0 || declared.threads == 0) {
            out.reason = "derived mesh wave size and thread count are not declared";
            return out;
        }
        if (declared.wave_size == 32) {
            out.reason = "derived mesh is wave32";
            return out;
        }
        if (declared.wave_size != 64 || declared.threads != 64) {
            out.reason = "derived mesh declared group is not one wave64 of 64 threads";
            return out;
        }
        // v_mbcnt_lo of the hardware lane id is the proof this program uses that id.
        if (!lane_id) {
            out.reason = "derived mesh thread count is not proven";
            return out;
        }
        // The lowerer accepts topology 2 only, and only the primitive-index export (target 20)
        // is that triangle list. Any other topology is refused rather than drawn as triangles.
        if (!triangle_export) {
            out.reason = "derived mesh topology is not triangles";
            return out;
        }
        MeshDerivedLayout layout;
        layout.threads = declared.threads;
        layout.vertices = vertices;
        layout.primitives = primitives;
        layout.topology = 2;
        layout.group_stride = 0;
        layout.wave_size = declared.wave_size;
        out.layout = layout;
        out.reason = nullptr;
        return out;
    } catch (...) {
        return out;
    }
}

inline std::optional<MeshDerivedLayout> derive_immediate_mesh_layout(std::string_view code,
                                                                      MeshDeclaredGroup declared = {}) noexcept
{
    return mesh57_read_layout(code, declared).layout;
}

// The rasterizer this path binds: solid fill, cull none, depth clip, clockwise front faces.
// present is true only when a reviewed capture already stored a rasterizer. The slot 57
// PA_SU_SC_MODE_CNTL word has no established offset, so this function does not read one.
// An absent rasterizer is not a refusal. Slot 57 creation does not pass one, and the
// runtime then forwards the bound default. A present rasterizer that is not that default is.
struct Mesh57RasterizerView {
    bool present = false;
    bool cull_none = false;
    bool solid = false;
    bool depth_clip = false;
    bool front_ccw = false;
};

inline const char* mesh57_rasterizer_reason(const Mesh57RasterizerView& view) noexcept
{
    if (!view.present)
        return nullptr;
    if (!view.cull_none || !view.solid || !view.depth_clip || view.front_ccw)
        return "derived mesh rasterizer does not match the bound state";
    return nullptr;
}

// A slot 55 blend patch can replace these. They are the blend decoder reasons and the two
// derive reasons that were decided from the base blend or from creating the desktop pipeline.
// Any other remembered reason stays in force when a child is derived from that base.
inline bool mesh57_blend_override_replaces(const char* reason) noexcept
{
    if (!reason)
        return false;
    const char* const replaced[] = {
        "derived mesh blend was refused",
        "derived mesh desktop pipeline was refused",
        "state block A shorter than the blend words",
        "dual-source factor on a target other than 0",
        "dual-source blend on target 0 with another blending target",
        "target mask wider than four components",
        "BOTH_SRC_ALPHA / BOTH_INV_SRC_ALPHA factor",
        "CONSTANT_ALPHA factor without alpha blend factor support",
        "unknown blend factor",
        "unknown combine function",
        "MIN / MAX with factors other than ONE",
    };
    for (const char* item : replaced) {
        if (std::strcmp(reason, item) == 0)
            return true;
    }
    return false;
}

// Why a slot 57 creation record is not the fixed mesh+pixel pair this path can read.
// nullptr means both stages were captured from a 768-byte descriptor with no vertex span.
// The clauses match the capture in note_pipeline: a vertex span, a zero mesh length, or a
// short descriptor leaves the stage pointers empty, and an unreadable stage is dropped.
// A zero pixel length is an empty span in the descriptor, not a copy that failed.
struct Mesh57PairRecord {
    std::size_t desc_bytes = 0;
    bool mesh_captured = false;
    bool pixel_captured = false;
    std::uint64_t vertex_pointer = 0;
    std::uint64_t vertex_bytes = 0;
    std::uint64_t mesh_length = 0;
    std::uint64_t pixel_length = 0;
};

// One stage copy, matching note_pipeline's snapshot. readable is the caller's check of the
// guest bytes; this function does not read them. A zero length and a zero pointer is an empty
// span and the copy is skipped. A zero length with a pointer, or a non-zero length that is
// not readable, fails the copy. note_pipeline then drops both stages.
enum class Mesh57StageCopy : unsigned { empty = 0, copied = 1, unreadable = 2 };

inline Mesh57StageCopy mesh57_stage_copy(std::uint64_t pointer, std::uint64_t bytes, bool readable) noexcept
{
    if (!bytes)
        return pointer ? Mesh57StageCopy::unreadable : Mesh57StageCopy::empty;
    return readable ? Mesh57StageCopy::copied : Mesh57StageCopy::unreadable;
}

// True when note_pipeline keeps the stage copies. The vertex span must be empty, the mesh
// length must be non-zero, the mesh bytes must have been copied, and neither snapshot failed.
// An empty pixel span is kept with the mesh. An unreadable pixel drops the mesh as well.
inline bool mesh57_fixed_stages_kept(bool vertex_empty, bool mesh_length, Mesh57StageCopy pixel,
                                     Mesh57StageCopy mesh) noexcept
{
    if (!vertex_empty || !mesh_length)
        return false;
    if (pixel == Mesh57StageCopy::unreadable || mesh == Mesh57StageCopy::unreadable)
        return false;
    return mesh == Mesh57StageCopy::copied;
}

inline const char* mesh57_fixed_pair_reason(const Mesh57PairRecord& record) noexcept
{
    if (record.desc_bytes < 15 * sizeof(std::uint64_t))
        return "slot 57 descriptor is shorter than the fixed prefix";
    if (record.desc_bytes != 0x300)
        return "slot 57 descriptor is not 768 bytes";
    if (record.vertex_pointer || record.vertex_bytes)
        return "slot 57 descriptor has a vertex span";
    if (!record.mesh_length)
        return "slot 57 descriptor has no mesh stage length";
    if (!record.mesh_captured)
        return "slot 57 mesh stage was not captured";
    if (!record.pixel_captured) {
        if (!record.pixel_length)
            return "slot 57 pixel stage is absent from the descriptor";
        return "slot 57 pixel stage was not captured";
    }
    return nullptr;
}

// One sample of the bound pipeline for a DispatchMesh ExecuteIndirect the opt-in did not forward.
// Counts are call counts. The sample is the first call that used that reason.
struct Mesh57DeriveSample {
    int path = 0;
    int base_path = 0;
    std::uint64_t key = 0;
    std::uint32_t desc_bytes = 0;
    std::uint32_t mesh_bytes = 0;
    std::uint32_t pixel_bytes = 0;
    std::uint32_t state_a = 0;
    std::uint32_t state_b = 0;
    std::uint32_t vertex_bytes = 0;
    std::uint32_t mesh_length = 0;
    std::uint32_t pixel_length = 0;
    int list_type = 0;
    int real = 0;
    int mesh86 = 0;
    // Guest root at creation. type 0 in Mesh57RootParameterView is a 32-bit constant block.
    // other counts every parameter that is not one. heap is the heap-indexing flag word.
    std::uint32_t root_parameters = 0;
    std::uint32_t root_constant_dwords = 0;
    std::uint32_t root_other = 0;
    std::uint32_t root_heap = 0;
    // First parameters, in order. type 0 is a descriptor table, 1 is 32-bit constants
    // (count is the dword count), 2 is a root CBV, 3 is a root SRV, 4 is a root UAV.
    static constexpr int root_param_slots = 8;
    int root_param_n = 0;
    std::uint8_t root_param_type[root_param_slots]{};
    std::uint32_t root_param_count[root_param_slots]{};
    // First slot 55 patch records. tag is the record's first dword and bytes is its size.
    static constexpr int patch_slots = 4;
    int patch_n = 0;
    std::uint32_t patch_tag[patch_slots]{};
    std::uint32_t patch_size[patch_slots]{};
    // 0: no rasterizer was captured. 1: the captured rasterizer matches the bound default.
    // 2: a rasterizer was captured and does not match. The guest cull word is not read here.
    int raster = 0;
};

// One guest root parameter, without a D3D12 type. type 0 is 32-bit constants and
// constants is that block's dword count. Any other type is not a constant block.
struct Mesh57RootParameterView {
    unsigned type = 0;
    unsigned constants = 0;
};

// User SGPRs for a derived mesh start at s8, one dword per constant, in parameter
// order. That is the layout the mesh lowerer checks against the root signature.
// Only one constant block of 1..8 dwords fits the desktop b0 the draw path already copies.
struct Mesh57RootContract {
    unsigned parameters = 0;
    unsigned constant_dwords = 0;
    unsigned other_parameters = 0;
    unsigned heap_flags = 0;
    bool bind_constants = false;
    unsigned sgpr = 0;
};

inline Mesh57RootContract mesh57_root_contract(const Mesh57RootParameterView* params, unsigned count,
                                               unsigned heap_flags) noexcept
{
    Mesh57RootContract out;
    out.parameters = count;
    out.heap_flags = heap_flags;
    out.sgpr = 8;
    // A heap-indexing flag does not by itself name a descriptor. One constant block is still
    // copied into desktop b0; a shader that also reads the heap is refused by the lowerer.
    bool constants_only = count == 1 && params;
    if (constants_only) {
        out.constant_dwords = params[0].constants;
        constants_only = params[0].type == 0 && params[0].constants >= 1 && params[0].constants <= 8 &&
            out.sgpr <= 106 && params[0].constants <= 106 - out.sgpr;
    }
    for (unsigned i = 0; i < count; ++i) {
        if (!params || params[i].type != 0)
            out.other_parameters += 1;
        else if (count != 1)
            out.constant_dwords += params[i].constants;
    }
    out.bind_constants = constants_only;
    return out;
}

// nullptr when this root can take the existing empty path or the one-block constant path.
// Anything else stays refused: a descriptor or a heap flag needs a reviewed SGPR map.
inline const char* mesh57_root_bind_reason(const Mesh57RootContract& contract) noexcept
{
    if (contract.bind_constants)
        return nullptr;
    if (contract.parameters == 0 && contract.heap_flags == 0)
        return nullptr;
    if (contract.heap_flags)
        return "derived mesh guest root is heap indexed";
    if (contract.other_parameters)
        return "derived mesh guest root has descriptors";
    if (!contract.bind_constants)
        return "derived mesh guest root constants do not fit one user block";
    return nullptr;
}

// One slot 55 patch record. The creation path stores fixed 0x14c records. The only tag this
// repository applies is 2, the blend descriptor (derived_blend.h). Other tags are named and refused.
struct Mesh57PatchNote {
    std::uint32_t tag = 0;
    std::uint32_t bytes = 0;
};

enum class Mesh57PatchDecision : unsigned { accept = 0, unaligned = 1, other_tag = 2 };

struct Mesh57PatchScan {
    Mesh57PatchDecision decision = Mesh57PatchDecision::accept;
    std::uint32_t other_tag = 0;
    int notes = 0;
};

// Writes the first cap records. An empty list is accepted. Every whole record must be tag 2.
// A size that is not a whole number of 0x14c records is unaligned; a trailing partial record is
// still noted when cap allows. The first tag that is not 2 is other_tag.
inline Mesh57PatchScan mesh57_scan_slot55_patches(const unsigned char* records, std::size_t bytes,
                                                  Mesh57PatchNote* notes, int cap) noexcept
{
    constexpr std::size_t record = 0x14c;
    Mesh57PatchScan scan;
    if (!bytes)
        return scan;
    if (!records || cap < 0) {
        scan.decision = Mesh57PatchDecision::unaligned;
        return scan;
    }
    const bool whole = bytes % record == 0;
    const std::size_t whole_bytes = whole ? bytes : bytes - (bytes % record);
    for (std::size_t at = 0; at < whole_bytes; at += record) {
        std::uint32_t tag = 0;
        std::memcpy(&tag, records + at, sizeof(tag));
        if (tag != 2 && scan.decision == Mesh57PatchDecision::accept) {
            scan.decision = Mesh57PatchDecision::other_tag;
            scan.other_tag = tag;
        }
        if (notes && scan.notes < cap) {
            notes[scan.notes].tag = tag;
            notes[scan.notes].bytes = static_cast<std::uint32_t>(record);
            scan.notes += 1;
        }
    }
    if (!whole) {
        const std::size_t rest = bytes - whole_bytes;
        std::uint32_t tag = 0;
        if (rest >= sizeof(tag))
            std::memcpy(&tag, records + whole_bytes, sizeof(tag));
        if (notes && scan.notes < cap) {
            notes[scan.notes].tag = tag;
            notes[scan.notes].bytes = rest > 0xffffffffu ? 0xffffffffu : static_cast<std::uint32_t>(rest);
            scan.notes += 1;
        }
        scan.decision = Mesh57PatchDecision::unaligned;
    }
    return scan;
}

// Stable text for a tag this path does not apply. The caller keeps the buffer it passes.
inline std::size_t mesh57_slot55_tag_reason(std::uint32_t tag, char* out, std::size_t cap) noexcept
{
    if (!out || cap == 0)
        return 0;
    const int n = std::snprintf(out, cap, "slot 55 patch tag %u is not applied", tag);
    if (n < 0) {
        out[0] = 0;
        return 0;
    }
    if (static_cast<std::size_t>(n) >= cap) {
        out[cap - 1] = 0;
        return cap - 1;
    }
    return static_cast<std::size_t>(n);
}

struct Mesh57DeriveCensus {
    static constexpr int capacity = 24;
    struct Row {
        const char* reason = nullptr;
        std::uint64_t calls = 0;
        Mesh57DeriveSample sample;
    };
    Row rows[capacity];
    int used = 0;
    std::uint64_t overflow_calls = 0;

    Mesh57DeriveCensus()
    {
        for (int i = 0; i < capacity; ++i)
            rows[i] = Row();
    }

    // True the first time this reason text is stored. Later calls only add to the count.
    // The row keeps the first pointer, so that pointer must outlive the census. Matching is by
    // text: two copies of the same characters are one reason. String-literal addresses are not.
    bool note(const char* reason, const Mesh57DeriveSample& sample) noexcept
    {
        if (!reason)
            return false;
        for (int i = 0; i < used; ++i) {
            if (rows[i].reason && std::strcmp(rows[i].reason, reason) == 0) {
                rows[i].calls += 1;
                return false;
            }
        }
        if (used >= capacity) {
            overflow_calls += 1;
            return false;
        }
        rows[used].reason = reason;
        rows[used].calls = 1;
        rows[used].sample = sample;
        used += 1;
        return true;
    }

    std::uint64_t total() const noexcept
    {
        std::uint64_t calls = overflow_calls;
        for (int i = 0; i < used; ++i)
            calls += rows[i].calls;
        return calls;
    }
};

inline void mesh57_write_root_params(const Mesh57DeriveSample& sample, char* out, std::size_t cap) noexcept
{
    if (!out || cap == 0)
        return;
    out[0] = 0;
    if (sample.root_param_n <= 0) {
        std::snprintf(out, cap, "-");
        return;
    }
    std::size_t used = 0;
    const int n = sample.root_param_n < Mesh57DeriveSample::root_param_slots
        ? sample.root_param_n : Mesh57DeriveSample::root_param_slots;
    for (int i = 0; i < n && used + 1 < cap; ++i) {
        char piece[16];
        const unsigned type = sample.root_param_type[i];
        const unsigned count = sample.root_param_count[i];
        int wrote = 0;
        if (type == 0)
            wrote = std::snprintf(piece, sizeof(piece), "t");
        else if (type == 1)
            wrote = std::snprintf(piece, sizeof(piece), "c%u", count);
        else if (type == 2)
            wrote = std::snprintf(piece, sizeof(piece), "cbv");
        else if (type == 3)
            wrote = std::snprintf(piece, sizeof(piece), "srv");
        else if (type == 4)
            wrote = std::snprintf(piece, sizeof(piece), "uav");
        else
            wrote = std::snprintf(piece, sizeof(piece), "p%u", type);
        if (wrote <= 0)
            break;
        const int put = std::snprintf(out + used, cap - used, "%s%s", i ? "," : "", piece);
        if (put < 0 || static_cast<std::size_t>(put) >= cap - used) {
            out[cap - 1] = 0;
            return;
        }
        used += static_cast<std::size_t>(put);
    }
}

inline void mesh57_write_patches(const Mesh57DeriveSample& sample, char* out, std::size_t cap) noexcept
{
    if (!out || cap == 0)
        return;
    out[0] = 0;
    if (sample.patch_n <= 0) {
        std::snprintf(out, cap, "-");
        return;
    }
    std::size_t used = 0;
    const int n = sample.patch_n < Mesh57DeriveSample::patch_slots ? sample.patch_n : Mesh57DeriveSample::patch_slots;
    for (int i = 0; i < n && used + 1 < cap; ++i) {
        const int put = std::snprintf(out + used, cap - used, "%s%u:%u", i ? "," : "",
            sample.patch_tag[i], sample.patch_size[i]);
        if (put < 0 || static_cast<std::size_t>(put) >= cap - used) {
            out[cap - 1] = 0;
            return;
        }
        used += static_cast<std::size_t>(put);
    }
}

inline std::size_t mesh57_derive_sample_line(const char* reason, const Mesh57DeriveSample& sample,
                                             char* out, std::size_t cap) noexcept
{
    if (!out || cap == 0)
        return 0;
    char params[96];
    char patches[80];
    mesh57_write_root_params(sample, params, sizeof(params));
    mesh57_write_patches(sample, patches, sizeof(patches));
    const int n = std::snprintf(out, cap,
        "x2w-render mesh57-derive sample reason=%s path=%d base=%d desc=%u ms=%u ps=%u state_a=%u state_b=%u "
        "vs=%u ms_len=%u ps_len=%u key=%016llx list=%d real=%d mesh86=%d root=%u const=%u other=%u heap=%u "
        "params=%s patches=%s raster=%d",
        reason ? reason : "", sample.path, sample.base_path, sample.desc_bytes, sample.mesh_bytes,
        sample.pixel_bytes, sample.state_a, sample.state_b, sample.vertex_bytes, sample.mesh_length,
        sample.pixel_length, static_cast<unsigned long long>(sample.key), sample.list_type, sample.real,
        sample.mesh86, sample.root_parameters, sample.root_constant_dwords, sample.root_other, sample.root_heap,
        params, patches, sample.raster);
    if (n < 0) {
        out[0] = 0;
        return 0;
    }
    if (static_cast<std::size_t>(n) >= cap) {
        out[cap - 1] = 0;
        return cap - 1;
    }
    return static_cast<std::size_t>(n);
}

inline std::size_t mesh57_derive_summary_line(const Mesh57DeriveCensus& census, char* out, std::size_t cap) noexcept
{
    if (!out || cap == 0)
        return 0;
    out[0] = 0;
    if (!census.total())
        return 0;
    int n = std::snprintf(out, cap, "x2w-render mesh57-derive:");
    if (n < 0) {
        out[0] = 0;
        return 0;
    }
    for (int i = 0; i < census.used && static_cast<std::size_t>(n) + 1 < cap; ++i) {
        const int wrote = std::snprintf(out + n, cap - static_cast<std::size_t>(n), "%s %s %llu",
            i ? ";" : "", census.rows[i].reason ? census.rows[i].reason : "",
            static_cast<unsigned long long>(census.rows[i].calls));
        if (wrote < 0)
            break;
        if (static_cast<std::size_t>(n) + static_cast<std::size_t>(wrote) >= cap) {
            out[cap - 1] = 0;
            return cap - 1;
        }
        n += wrote;
    }
    if (census.overflow_calls && static_cast<std::size_t>(n) + 1 < cap) {
        const int wrote = std::snprintf(out + n, cap - static_cast<std::size_t>(n), "; unlisted %llu",
            static_cast<unsigned long long>(census.overflow_calls));
        if (wrote > 0 && static_cast<std::size_t>(n) + static_cast<std::size_t>(wrote) < cap)
            n += wrote;
    }
    return static_cast<std::size_t>(n);
}

// Calls whose reason text is "forwarded": a derived pipeline installed a desktop PSO.
inline std::uint64_t mesh57_derive_forwarded(const Mesh57DeriveCensus& census) noexcept
{
    for (int i = 0; i < census.used; ++i) {
        if (census.rows[i].reason && std::strcmp(census.rows[i].reason, "forwarded") == 0)
            return census.rows[i].calls;
    }
    return 0;
}

inline std::size_t mesh57_derive_forwards_line(const Mesh57DeriveCensus& census, char* out, std::size_t cap) noexcept
{
    if (!out || cap == 0)
        return 0;
    out[0] = 0;
    if (!census.total())
        return 0;
    const int n = std::snprintf(out, cap, "x2w-render mesh57-derive forwards: %llu",
        static_cast<unsigned long long>(mesh57_derive_forwarded(census)));
    if (n < 0) {
        out[0] = 0;
        return 0;
    }
    if (static_cast<std::size_t>(n) >= cap) {
        out[cap - 1] = 0;
        return cap - 1;
    }
    return static_cast<std::size_t>(n);
}

}  // namespace x2w_startup
