// Host check for the opt-in immediate mesh allocation reader. No device and no shader compiler.
#include "mesh57_alloc.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {
int fail(const char* name)
{
    std::fprintf(stderr, "mesh57 derive alloc: %s\n", name);
    return 1;
}

std::string words_of(const std::uint32_t* words, std::size_t count)
{
    std::string out(count * sizeof(std::uint32_t), '\0');
    if (count)
        std::memcpy(out.data(), words, count * sizeof(std::uint32_t));
    return out;
}

// The wave mode and group size come from the caller, never from the instruction bytes.
constexpr x2w_startup::MeshDeclaredGroup declared_wave64{64, 64};

bool accepted(std::string_view code, unsigned vertices, unsigned primitives)
{
    const auto read = x2w_startup::mesh57_read_layout(code, declared_wave64);
    const auto layout = read.layout;
    return layout && !read.reason && layout->vertices == vertices && layout->primitives == primitives &&
        layout->threads == 64 && layout->topology == 2 && layout->group_stride == 0 &&
        layout->wave_size == 64;
}

std::string code_from(const std::vector<std::uint32_t>& words)
{
    return words_of(words.data(), words.size());
}

bool expect_reason(const char* name, const std::vector<std::uint32_t>& words, const char* reason)
{
    const auto read = x2w_startup::mesh57_read_layout(code_from(words), declared_wave64);
    if (read.layout || !read.reason || std::strcmp(read.reason, reason) != 0) {
        std::fprintf(stderr, "mesh57 derive alloc: %s got %s\n", name, read.reason ? read.reason : "(null)");
        return false;
    }
    return true;
}

// SOP1/SOP2/SOPK fields match gfx1013::instruction. The opcode is the table index.
std::uint32_t sop1_word(unsigned op, unsigned dst, unsigned src)
{
    return (0x17du << 23) | (dst << 16) | (op << 8) | src;
}

std::uint32_t sop2_word(unsigned op, unsigned dst, unsigned src0, unsigned src1)
{
    return (2u << 30) | (op << 23) | (dst << 16) | (src1 << 8) | src0;
}

std::uint32_t sopk_word(unsigned op, unsigned dst, unsigned imm)
{
    return (11u << 28) | (op << 23) | (dst << 16) | (imm & 0xffffu);
}

bool named(std::uint32_t word, const char* name)
{
    std::string bytes(sizeof(word), '\0');
    std::memcpy(bytes.data(), &word, sizeof(word));
    return x2w::gfx1013::instruction(bytes, 0).name == name;
}

std::vector<std::uint32_t> with_word(std::vector<std::uint32_t> words, std::uint32_t word)
{
    words.insert(words.end() - 1, word);
    return words;
}
}  // namespace

int main()
{
    // Source-built triangle: m0 = (1 primitive << 12) | 3 vertices, then GS_ALLOC_REQ.
    // v_mbcnt_hi_u32_b32 is valid in wave32 and the bytes are the same in both modes, so it proves
    // nothing about the wave. The wave mode and the thread count are declared by the caller.
    const std::vector<std::uint32_t> triangle = {
        0xbefc03ffu, 0x1003u, 0xbf900009u, 0xd7650000u, 0x100c1u, 0x36020081u,
        0x2c040081u, 0x7e020d01u, 0x7e040d02u, 0x7e0602f0u, 0x7e0802f2u, 0xf80008cfu,
        0x04030201u, 0x7e0a02ffu, 0x200400u, 0xf8000941u, 0x80808005u, 0xd7660006u,
        0x000100c1u, 0xbf810000u};
    if (!accepted(code_from(triangle), 3, 1))
        return fail("triangle");
    {
        std::string hi(8, '\0');
        const std::uint32_t pair[] = {0xd7660006u, 0x000100c1u};
        std::memcpy(hi.data(), pair, sizeof(pair));
        if (x2w::gfx1013::instruction(hi, 0).name != "v_mbcnt_hi_u32_b32")
            return fail("mbcnt_hi encoding");
    }
    // The same bytes are one program in either mode. Only the declared group decides, and an
    // undeclared or wave32 group stays on the fallback path.
    const auto triangle_code = code_from(triangle);
    const auto undeclared = x2w_startup::mesh57_read_layout(triangle_code);
    if (undeclared.layout || !undeclared.reason ||
        std::strcmp(undeclared.reason, "derived mesh wave size and thread count are not declared") != 0)
        return fail("undeclared group");
    const x2w_startup::MeshDeclaredGroup missing_threads{64, 0};
    const x2w_startup::MeshDeclaredGroup missing_wave{0, 64};
    for (const auto& group : {missing_threads, missing_wave}) {
        const auto partial = x2w_startup::mesh57_read_layout(triangle_code, group);
        if (partial.layout || !partial.reason ||
            std::strcmp(partial.reason, "derived mesh wave size and thread count are not declared") != 0)
            return fail("half declared group");
    }
    const x2w_startup::MeshDeclaredGroup declared_wave32{32, 64};
    const auto wave32_declared = x2w_startup::mesh57_read_layout(triangle_code, declared_wave32);
    if (wave32_declared.layout || !wave32_declared.reason ||
        std::strcmp(wave32_declared.reason, "derived mesh is wave32") != 0)
        return fail("declared wave32 on wave64-looking bytes");
    for (const x2w_startup::MeshDeclaredGroup group : {x2w_startup::MeshDeclaredGroup{64, 32},
                                                          x2w_startup::MeshDeclaredGroup{64, 128},
                                                          x2w_startup::MeshDeclaredGroup{16, 64}}) {
        const auto other = x2w_startup::mesh57_read_layout(triangle_code, group);
        if (other.layout || !other.reason ||
            std::strcmp(other.reason, "derived mesh declared group is not one wave64 of 64 threads") != 0)
            return fail("declared group is not wave64 of 64");
    }
    // Without v_mbcnt_hi the bytes still read as the same declared wave64 program.
    std::vector<std::uint32_t> no_mbcnt_hi = triangle;
    no_mbcnt_hi.erase(no_mbcnt_hi.end() - 3, no_mbcnt_hi.end() - 1);
    if (!accepted(code_from(no_mbcnt_hi), 3, 1))
        return fail("declared wave64 without mbcnt_hi");

    const std::uint32_t only_alloc[] = {0xbefc03ffu, 0x1003u, 0xbf900009u, 0xbf810000u};
    const auto alone = x2w_startup::mesh57_read_layout(words_of(only_alloc, 4), declared_wave64);
    if (alone.layout || !alone.reason ||
        std::strcmp(alone.reason, "derived mesh thread count is not proven") != 0)
        return fail("alloc alone");

    const std::uint32_t no_export[] = {0xbefc03ffu, 0x1003u, 0xbf900009u, 0xd7650000u, 0x100c1u, 0xbf810000u};
    const auto points = x2w_startup::mesh57_read_layout(words_of(no_export, 6), declared_wave64);
    if (points.layout || !points.reason ||
        std::strcmp(points.reason, "derived mesh topology is not triangles") != 0)
        return fail("no triangle export");

    const char* const wave32_reason = "derived mesh is wave32";
    const std::uint32_t wave32_alu[] = {0xbefc03ffu, 0x1003u, 0xbf900009u, 0xd7650000u, 0x100c1u,
                                        0x877e7e7eu, 0xf8000941u, 0x80808005u, 0xbf810000u};
    const auto alu = x2w_startup::mesh57_read_layout(words_of(wave32_alu, 9), declared_wave64);
    if (alu.layout || !alu.reason || std::strcmp(alu.reason, wave32_reason) != 0)
        return fail("wave32 exec alu");
    const std::uint32_t and_exec = sop2_word(14, 126, 126, 126);
    if (!named(and_exec, "s_and_b32") || and_exec != 0x877e7e7eu)
        return fail("s_and_b32 encoding");
    if (!expect_reason("wave32 sop2 on triangle", with_word(triangle, and_exec), wave32_reason))
        return 1;

    x2w_startup::Mesh57RasterizerView absent;
    x2w_startup::Mesh57RasterizerView matched;
    matched.present = true;
    matched.cull_none = true;
    matched.solid = true;
    matched.depth_clip = true;
    x2w_startup::Mesh57RasterizerView culled = matched;
    culled.cull_none = false;
    x2w_startup::Mesh57RasterizerView wire = matched;
    wire.solid = false;
    x2w_startup::Mesh57RasterizerView no_clip = matched;
    no_clip.depth_clip = false;
    x2w_startup::Mesh57RasterizerView ccw = matched;
    ccw.front_ccw = true;
    const char* const raster_reason = "derived mesh rasterizer does not match the bound state";
    if (x2w_startup::mesh57_rasterizer_reason(absent) ||
        x2w_startup::mesh57_rasterizer_reason(matched) ||
        !x2w_startup::mesh57_rasterizer_reason(culled) ||
        std::strcmp(x2w_startup::mesh57_rasterizer_reason(culled), raster_reason) != 0 ||
        !x2w_startup::mesh57_rasterizer_reason(wire) ||
        std::strcmp(x2w_startup::mesh57_rasterizer_reason(wire), raster_reason) != 0 ||
        !x2w_startup::mesh57_rasterizer_reason(no_clip) ||
        std::strcmp(x2w_startup::mesh57_rasterizer_reason(no_clip), raster_reason) != 0 ||
        !x2w_startup::mesh57_rasterizer_reason(ccw) ||
        std::strcmp(x2w_startup::mesh57_rasterizer_reason(ccw), raster_reason) != 0)
        return fail("rasterizer");

    const char* const alloc_reason = "derived mesh needs one immediate allocation";
    std::vector<std::uint32_t> no_alloc = triangle;
    no_alloc.erase(no_alloc.begin(), no_alloc.begin() + 3);
    if (!expect_reason("no allocation", no_alloc, alloc_reason))
        return 1;

    std::vector<std::uint32_t> gap = triangle;
    gap.insert(gap.begin() + 2, 0xbf800000u);
    if (!expect_reason("instruction between m0 and GS_ALLOC_REQ", gap, alloc_reason))
        return 1;

    std::vector<std::uint32_t> twice = triangle;
    twice.insert(twice.end() - 1, {0xbefc03ffu, 0x1003u, 0xbf900009u});
    if (!expect_reason("two allocations", twice, alloc_reason))
        return 1;

    std::vector<std::uint32_t> high = triangle;
    high[1] = 0x01001003u;
    if (!expect_reason("high byte", high, alloc_reason))
        return 1;

    std::vector<std::uint32_t> zero = triangle;
    zero[1] = 0;
    if (!expect_reason("zero counts", zero, alloc_reason))
        return 1;

    std::vector<std::uint32_t> wide = triangle;
    wide[1] = (1u << 12) | 65u;
    if (!expect_reason("count above one wave", wide, alloc_reason))
        return 1;

    if (!expect_reason("count exchange", with_word(triangle, 0xbf8a0000u), alloc_reason))
        return 1;

    // s_mov_b32 exec_lo, 0. The destination field is exec_lo.
    const std::uint32_t wave32_mov = sop1_word(3, 126, 128);
    if (!named(wave32_mov, "s_mov_b32") || wave32_mov != 0xbefe0380u)
        return fail("exec_lo encoding");
    if (!expect_reason("wave32 exec move", with_word(triangle, wave32_mov), wave32_reason))
        return 1;

    std::vector<std::uint32_t> from_register = triangle;
    from_register[0] = 0xbefc0300u;
    if (!expect_reason("m0 from a register", from_register, alloc_reason))
        return 1;

    if (!expect_reason("empty", {}, alloc_reason))
        return 1;

    const std::uint32_t not_exec = sop1_word(7, 126, 126);
    if (!named(not_exec, "s_not_b32") ||
        !expect_reason("s_not_b32 exec_lo", with_word(triangle, not_exec), wave32_reason))
        return fail("s_not_b32 exec_lo");
    const std::uint32_t movk_exec = sopk_word(0, 126, 1);
    if (!named(movk_exec, "s_movk_i32") ||
        !expect_reason("s_movk_i32 exec_lo", with_word(triangle, movk_exec), wave32_reason))
        return fail("s_movk_i32 exec_lo");
    const std::uint32_t cselect_exec = sop2_word(10, 126, 126, 126);
    if (!named(cselect_exec, "s_cselect_b32") ||
        !expect_reason("s_cselect_b32 exec_lo", with_word(triangle, cselect_exec), wave32_reason))
        return fail("s_cselect_b32 exec_lo");
    const std::uint32_t add_exec = sop2_word(0, 126, 126, 126);
    if (!named(add_exec, "s_add_u32") ||
        !expect_reason("s_add_u32 exec_lo", with_word(triangle, add_exec), wave32_reason))
        return fail("s_add_u32 exec_lo");
    const std::uint32_t shift_exec = sop2_word(30, 126, 126, 128);
    if (!named(shift_exec, "s_lshl_b32") ||
        !expect_reason("s_lshl_b32 exec_lo", with_word(triangle, shift_exec), wave32_reason))
        return fail("s_lshl_b32 exec_lo");

    // Destination is s0, not exec. These forms write exec implicitly.
    const struct {
        unsigned op;
        const char* name;
    } saveexec_b32[] = {
        {60, "s_and_saveexec_b32"}, {61, "s_or_saveexec_b32"}, {62, "s_xor_saveexec_b32"},
        {63, "s_andn2_saveexec_b32"}, {64, "s_orn2_saveexec_b32"}, {65, "s_nand_saveexec_b32"},
        {66, "s_nor_saveexec_b32"}, {67, "s_xnor_saveexec_b32"}, {68, "s_andn1_saveexec_b32"},
        {69, "s_orn1_saveexec_b32"}, {70, "s_andn1_wrexec_b32"}, {71, "s_andn2_wrexec_b32"},
    };
    for (const auto& form : saveexec_b32) {
        const std::uint32_t word = sop1_word(form.op, 0, 126);
        if (!named(word, form.name) ||
            !expect_reason(form.name, with_word(triangle, word), wave32_reason))
            return fail(form.name);
    }

    // A 64-bit exec write is accepted under a declared wave64 group; it is no longer a wave signal.
    const std::uint32_t mov64 = sop1_word(4, 126, 126);
    if (!named(mov64, "s_mov_b64") || !accepted(code_from(with_word(triangle, mov64)), 3, 1))
        return fail("s_mov_b64 exec");
    const std::uint32_t save64 = sop1_word(36, 0, 126);
    if (!named(save64, "s_and_saveexec_b64") || !accepted(code_from(with_word(triangle, save64)), 3, 1))
        return fail("s_and_saveexec_b64");
    const std::uint32_t cmpk = sopk_word(3, 126, 1);
    if (!named(cmpk, "s_cmpk_eq_i32") || !accepted(code_from(with_word(triangle, cmpk)), 3, 1))
        return fail("s_cmpk_eq_i32 reads exec_lo");

    if (x2w_startup::mesh57_blend_override_replaces(nullptr) ||
        !x2w_startup::mesh57_blend_override_replaces(
            "CONSTANT_ALPHA factor without alpha blend factor support") ||
        !x2w_startup::mesh57_blend_override_replaces("derived mesh blend was refused") ||
        !x2w_startup::mesh57_blend_override_replaces("derived mesh desktop pipeline was refused") ||
        x2w_startup::mesh57_blend_override_replaces(wave32_reason) ||
        x2w_startup::mesh57_blend_override_replaces("derived mesh wave size is not proven") ||
        x2w_startup::mesh57_blend_override_replaces(alloc_reason) ||
        x2w_startup::mesh57_blend_override_replaces("derived mesh guest root is heap indexed"))
        return fail("blend override reasons");

    x2w_startup::Mesh57PairRecord pair;
    pair.desc_bytes = 0x300;
    pair.mesh_captured = true;
    pair.pixel_captured = true;
    pair.mesh_length = 64;
    pair.pixel_length = 16;
    if (x2w_startup::mesh57_fixed_pair_reason(pair))
        return fail("fixed pair");
    pair.desc_bytes = 64;
    if (std::strcmp(x2w_startup::mesh57_fixed_pair_reason(pair),
                    "slot 57 descriptor is shorter than the fixed prefix") != 0)
        return fail("short descriptor");
    pair.desc_bytes = 256;
    if (std::strcmp(x2w_startup::mesh57_fixed_pair_reason(pair),
                    "slot 57 descriptor is not 768 bytes") != 0)
        return fail("descriptor length");
    pair.desc_bytes = 0x300;
    pair.vertex_pointer = 0x1000;
    if (std::strcmp(x2w_startup::mesh57_fixed_pair_reason(pair),
                    "slot 57 descriptor has a vertex span") != 0)
        return fail("vertex span");
    pair.vertex_pointer = 0;
    pair.mesh_length = 0;
    if (std::strcmp(x2w_startup::mesh57_fixed_pair_reason(pair),
                    "slot 57 descriptor has no mesh stage length") != 0)
        return fail("mesh length");
    pair.mesh_length = 64;
    pair.mesh_captured = false;
    if (std::strcmp(x2w_startup::mesh57_fixed_pair_reason(pair),
                    "slot 57 mesh stage was not captured") != 0)
        return fail("mesh stage");
    pair.mesh_captured = true;
    pair.pixel_captured = false;
    if (std::strcmp(x2w_startup::mesh57_fixed_pair_reason(pair),
                    "slot 57 pixel stage was not captured") != 0)
        return fail("pixel stage");
    pair.pixel_length = 0;
    if (std::strcmp(x2w_startup::mesh57_fixed_pair_reason(pair),
                    "slot 57 pixel stage is absent from the descriptor") != 0)
        return fail("absent pixel span");
    // The descriptor words are zero, so the copy is skipped and the mesh bytes stay.
    // A non-zero span that cannot be read fails the snapshot and drops both stages.
    if (x2w_startup::mesh57_stage_copy(0, 0, false) != x2w_startup::Mesh57StageCopy::empty ||
        !x2w_startup::mesh57_fixed_stages_kept(true, true, x2w_startup::Mesh57StageCopy::empty,
                                               x2w_startup::Mesh57StageCopy::copied))
        return fail("empty pixel keeps the mesh");
    if (x2w_startup::mesh57_stage_copy(0x1000, 1408, false) != x2w_startup::Mesh57StageCopy::unreadable ||
        x2w_startup::mesh57_fixed_stages_kept(true, true, x2w_startup::Mesh57StageCopy::unreadable,
                                              x2w_startup::Mesh57StageCopy::copied))
        return fail("unreadable pixel drops the mesh");
    if (x2w_startup::mesh57_stage_copy(0, 1408, true) != x2w_startup::Mesh57StageCopy::copied)
        return fail("readable pixel is copied");

    x2w_startup::Mesh57DeriveCensus census;
    x2w_startup::Mesh57DeriveSample slot86;
    slot86.path = 86;
    slot86.mesh86 = 1;
    slot86.desc_bytes = 512;
    // Two objects with the same characters. A compiler that does not pool string literals gives
    // them different addresses; they are still one reason.
    char first_reason[] = "pipeline is slot 86";
    char second_reason[] = "pipeline is slot 86";
    if (&first_reason[0] == &second_reason[0])
        return fail("reason copies are the same object");
    if (!census.note(first_reason, slot86))
        return fail("first slot 86 note");
    slot86.path = 57;
    if (census.note(second_reason, slot86) || census.rows[0].calls != 2 || census.rows[0].sample.path != 86)
        return fail("slot 86 count keeps the first sample");
    x2w_startup::Mesh57DeriveSample missing_ps;
    missing_ps.path = 57;
    missing_ps.desc_bytes = 0x300;
    missing_ps.mesh_bytes = 128;
    if (!census.note("slot 57 pixel stage was not captured", missing_ps) || census.total() != 3)
        return fail("pixel stage count");
    char summary[512];
    const auto summary_n = x2w_startup::mesh57_derive_summary_line(census, summary, sizeof(summary));
    if (!summary_n || !std::strstr(summary, "pipeline is slot 86 2") ||
        !std::strstr(summary, "slot 57 pixel stage was not captured 1") ||
        std::strncmp(summary, "x2w-render mesh57-derive:", 25) != 0)
        return fail("summary");
    char sample[512];
    if (!x2w_startup::mesh57_derive_sample_line(census.rows[0].reason, census.rows[0].sample, sample, sizeof(sample)) ||
        !std::strstr(sample, "reason=pipeline is slot 86") || !std::strstr(sample, "path=86") ||
        !std::strstr(sample, "desc=512") || !std::strstr(sample, "root=0") ||
        !std::strstr(sample, "const=0") || !std::strstr(sample, "other=0") || !std::strstr(sample, "heap=0") ||
        !std::strstr(sample, "params=-") || !std::strstr(sample, "patches=-") ||
        !std::strstr(sample, "raster=0") ||
        std::strncmp(sample, "x2w-render mesh57-derive sample ", 32) != 0)
        return fail("sample");
    x2w_startup::Mesh57DeriveSample typed;
    typed.path = 57;
    typed.root_parameters = 5;
    typed.root_constant_dwords = 1;
    typed.root_other = 4;
    typed.root_heap = 1024;
    typed.root_param_n = 5;
    const unsigned typed_codes[] = {0u, 1u, 3u, 2u, 4u};
    const unsigned typed_counts[] = {0u, 1u, 0u, 0u, 0u};
    for (int i = 0; i < 5; ++i) {
        typed.root_param_type[i] = static_cast<std::uint8_t>(typed_codes[i]);
        typed.root_param_count[i] = typed_counts[i];
    }
    typed.patch_n = 1;
    typed.patch_tag[0] = 3;
    typed.patch_size[0] = 0x14c;
    char typed_line[640];
    if (!x2w_startup::mesh57_derive_sample_line("derived mesh guest root is heap indexed", typed, typed_line,
                                                sizeof(typed_line)) ||
        !std::strstr(typed_line, "params=t,c1,srv,cbv,uav") || !std::strstr(typed_line, "patches=3:332") ||
        !std::strstr(typed_line, "root=5") || !std::strstr(typed_line, "heap=1024"))
        return fail("parameter and patch sample");
    x2w_startup::Mesh57RootParameterView one;
    one.type = 0;
    one.constants = 1;
    const auto bound = x2w_startup::mesh57_root_contract(&one, 1, 0);
    if (!bound.bind_constants || bound.sgpr != 8 || bound.constant_dwords != 1 ||
        x2w_startup::mesh57_root_bind_reason(bound))
        return fail("one constant block");
    x2w_startup::Mesh57RootParameterView two[2];
    two[0].type = 0;
    two[0].constants = 1;
    two[1].type = 0;
    two[1].constants = 1;
    const auto split = x2w_startup::mesh57_root_contract(two, 2, 0);
    if (split.bind_constants || std::strcmp(x2w_startup::mesh57_root_bind_reason(split),
                                            "derived mesh guest root constants do not fit one user block") != 0)
        return fail("two constant blocks");
    x2w_startup::Mesh57RootParameterView table;
    table.type = 1;
    table.constants = 0;
    const auto described = x2w_startup::mesh57_root_contract(&table, 1, 0);
    if (described.bind_constants || std::strcmp(x2w_startup::mesh57_root_bind_reason(described),
                                                "derived mesh guest root has descriptors") != 0)
        return fail("descriptor root");
    const auto heaped = x2w_startup::mesh57_root_contract(&one, 1, 0x8);
    if (!heaped.bind_constants || x2w_startup::mesh57_root_bind_reason(heaped))
        return fail("heap plus one constant");
    const auto heap_only = x2w_startup::mesh57_root_contract(nullptr, 0, 0x8);
    if (heap_only.bind_constants || std::strcmp(x2w_startup::mesh57_root_bind_reason(heap_only),
                                                "derived mesh guest root is heap indexed") != 0)
        return fail("heap only");
    one.constants = 9;
    const auto wide_root = x2w_startup::mesh57_root_contract(&one, 1, 0);
    if (wide_root.bind_constants || !x2w_startup::mesh57_root_bind_reason(wide_root))
        return fail("wide constant block");
    const auto empty = x2w_startup::mesh57_root_contract(nullptr, 0, 0);
    if (empty.bind_constants || x2w_startup::mesh57_root_bind_reason(empty))
        return fail("empty root");
    unsigned char blend_record[0x14c];
    std::memset(blend_record, 0, sizeof(blend_record));
    const std::uint32_t blend_tag = 2;
    std::memcpy(blend_record, &blend_tag, sizeof(blend_tag));
    x2w_startup::Mesh57PatchNote notes[4];
    const auto blend_only = x2w_startup::mesh57_scan_slot55_patches(nullptr, 0, notes, 4);
    const auto one_blend = x2w_startup::mesh57_scan_slot55_patches(blend_record, sizeof(blend_record), notes, 4);
    if (blend_only.decision != x2w_startup::Mesh57PatchDecision::accept ||
        one_blend.decision != x2w_startup::Mesh57PatchDecision::accept || one_blend.notes != 1 ||
        notes[0].tag != 2 || notes[0].bytes != 0x14c)
        return fail("blend patch");
    unsigned char mixed[0x14c * 2];
    std::memset(mixed, 0, sizeof(mixed));
    std::memcpy(mixed, blend_record, sizeof(blend_record));
    const std::uint32_t other_tag = 3;
    std::memcpy(mixed + sizeof(blend_record), &other_tag, sizeof(other_tag));
    const auto mixed_scan = x2w_startup::mesh57_scan_slot55_patches(mixed, sizeof(mixed), notes, 4);
    char tag_reason[80];
    if (mixed_scan.decision != x2w_startup::Mesh57PatchDecision::other_tag || mixed_scan.other_tag != 3 ||
        mixed_scan.notes != 2 || notes[0].tag != 2 || notes[1].tag != 3 || notes[1].bytes != 0x14c ||
        !x2w_startup::mesh57_slot55_tag_reason(mixed_scan.other_tag, tag_reason, sizeof(tag_reason)) ||
        std::strcmp(tag_reason, "slot 55 patch tag 3 is not applied") != 0)
        return fail("named patch tag");
    char tag_reason_copy[80];
    x2w_startup::mesh57_slot55_tag_reason(3, tag_reason_copy, sizeof(tag_reason_copy));
    if (&tag_reason[0] == &tag_reason_copy[0] || std::strcmp(tag_reason, tag_reason_copy) != 0 ||
        !census.note(tag_reason, slot86) || census.note(tag_reason_copy, slot86))
        return fail("tag reason text is one reason");
    blend_record[0] = 1;
    const auto unknown = x2w_startup::mesh57_scan_slot55_patches(blend_record, sizeof(blend_record), notes, 4);
    const auto short_list = x2w_startup::mesh57_scan_slot55_patches(blend_record, 4, notes, 4);
    if (unknown.decision != x2w_startup::Mesh57PatchDecision::other_tag || unknown.other_tag != 1 ||
        short_list.decision != x2w_startup::Mesh57PatchDecision::unaligned || short_list.notes != 1 ||
        notes[0].bytes != 4)
        return fail("unknown patch");
    if (!census.note("forwarded", slot86) || x2w_startup::mesh57_derive_forwarded(census) != 1)
        return fail("forwarded count");
    char forwards[128];
    if (!x2w_startup::mesh57_derive_forwards_line(census, forwards, sizeof(forwards)) ||
        std::strcmp(forwards, "x2w-render mesh57-derive forwards: 1") != 0)
        return fail("forwards line");
    x2w_startup::Mesh57DeriveCensus full;
    if (!full.note("overflow-probe", slot86))
        return fail("overflow first");
    const char* extras[] = {
        "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10",
        "r11", "r12", "r13", "r14", "r15", "r16", "r17", "r18", "r19", "r20",
        "r21", "r22", "r23"};
    for (const char* extra : extras) {
        if (!full.note(extra, slot86))
            return fail("fill census");
    }
    if (full.note("r24", slot86) || full.overflow_calls != 1 || full.used != full.capacity)
        return fail("census overflow");
    return 0;
}
