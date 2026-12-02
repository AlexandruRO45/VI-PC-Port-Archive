// Portable C++17 unit and header-mutation tests for x2w::DxilModule
// (src/dxil_module.h, Refs #1149).
//
// The header builds DXIL text: resource handles, descriptor-heap
// handles, loop-dependency propagation, compute entry properties and
// graphics signatures with the ViewID bit matrix. It needs no device,
// no graphics API and no dxc.exe: every case below is pure string and
// bitset arithmetic over a fresh DxilModule, so it compiles and runs
// with any C++17 compiler.
//
// Usage: dxil_module_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero,
// so a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "dxil_module.h"

#include <climits>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Module = x2w::DxilModule;
using Resource = Module::Resource;
using Signature = Module::Signature;
using InputMask = Module::InputMask;

int g_failures = 0;

bool contains(const std::string& haystack, const std::string& needle)
{
    return haystack.find(needle) != std::string::npos;
}

std::size_t count_occurrences(const std::string& haystack, const std::string& needle)
{
    std::size_t count = 0, at = 0;
    while ((at = haystack.find(needle, at)) != std::string::npos) {
        ++count;
        at += needle.size();
    }
    return count;
}

void expect_contains(const char* name, const std::string& haystack, const std::string& needle)
{
    if (!contains(haystack, needle)) {
        std::fprintf(stderr, "FAIL: %s: expected text to contain %s, got:\n%s\n", name, needle.c_str(),
                     haystack.c_str());
        ++g_failures;
    }
}

void expect_not_contains(const char* name, const std::string& haystack, const std::string& needle)
{
    if (contains(haystack, needle)) {
        std::fprintf(stderr, "FAIL: %s: expected text not to contain %s, got:\n%s\n", name, needle.c_str(),
                     haystack.c_str());
        ++g_failures;
    }
}

void expect_text(const char* name, const std::string& got, const std::string& expected)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s, got %s\n", name, expected.c_str(), got.c_str());
        ++g_failures;
    }
}

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

template <typename F>
void expect_logic_error(const char* name, F&& f)
{
    try {
        f();
    } catch (const std::logic_error& e) {
        if (std::string(e.what()) != "incompatible DXIL binding declarations") {
            std::fprintf(stderr, "FAIL: %s: logic_error message was %s, expected "
                                 "\"incompatible DXIL binding declarations\"\n",
                         name, e.what());
            ++g_failures;
        }
        return;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s: wrong exception type: %s\n", name, e.what());
        ++g_failures;
        return;
    }
    std::fprintf(stderr, "FAIL: %s: expected std::logic_error(\"incompatible DXIL binding declarations\"), "
                         "no exception thrown\n",
                 name);
    ++g_failures;
}

template <typename F>
void expect_runtime_error(const char* name, F&& f)
{
    try {
        f();
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()) != "invalid graphics signature") {
            std::fprintf(stderr, "FAIL: %s: runtime_error message was %s, expected "
                                 "\"invalid graphics signature\"\n",
                         name, e.what());
            ++g_failures;
        }
        return;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s: wrong exception type: %s\n", name, e.what());
        ++g_failures;
        return;
    }
    std::fprintf(stderr, "FAIL: %s: expected std::runtime_error(\"invalid graphics signature\"), "
                         "no exception thrown\n",
                 name);
    ++g_failures;
}

Resource res(unsigned cls, unsigned reg, unsigned kind = 6, unsigned component = 0, unsigned width = 1,
             unsigned bytes = 0, unsigned count = 1, bool comparison = false, unsigned space = 0)
{
    return Resource{cls, reg, kind, component, width, bytes, count, comparison, space};
}

Signature sig(const char* name, unsigned row, unsigned first, unsigned width, unsigned used = 0,
              unsigned semantic_index = 0, unsigned kind = 9, unsigned component = 0, unsigned interpolation = 0)
{
    return Signature{std::string(name), semantic_index, kind, component, row, first, width, interpolation, used};
}

bool contains_name(const std::vector<std::string>& names, const std::string& wanted)
{
    for (const auto& name : names)
        if (name == wanted)
            return true;
    return false;
}

// ---------------------------------------------------------------- handle()

bool handle_sorting()
{
    const char* name = "handle_sorting";
    Module m;
    m.handle(res(1, 5, 11));
    m.handle(res(0, 2, 6));
    m.handle(res(2, 0, 5, 0, 1, 32));
    m.handle(res(1, 0, 11, 0, 1, 0, 1, false, 1));
    m.handle(res(0, 0, 6));
    const std::string text = m.finish_compute(1, 1, 1);
    // finish_compute sorts resources by (cls, space, reg).
    const std::size_t p0_0 = text.find("%res0_0 = type");
    const std::size_t p0_2 = text.find("%res0_2 = type");
    const std::size_t p1_5 = text.find("%res1_5 = type");
    const std::size_t p1_0_s1 = text.find("%res1_0_s1 = type");
    const std::size_t p2_0 = text.find("%res2_0 = type");
    expect_true(name, p0_0 != std::string::npos && p0_2 != std::string::npos && p1_5 != std::string::npos &&
                         p1_0_s1 != std::string::npos && p2_0 != std::string::npos,
                "all five resource types to be declared");
    expect_true(name, p0_0 < p0_2 && p0_2 < p1_5 && p1_5 < p1_0_s1 && p1_0_s1 < p2_0,
                "resource types to be sorted by (cls, space, reg)");
    return true;
}

bool handle_dedup_static()
{
    const char* name = "handle_dedup_static";
    Module m;
    const std::string first = m.handle(res(0, 3, 6));
    const std::string second = m.handle(res(0, 3, 6));
    expect_text(name, first, "%h0_3");
    expect_text(name, second, "%h0_3");
    expect_true(name, count_occurrences(m.setup.str(), "createHandleFromBinding") == 1,
                "the static handle to be emitted once");
    return true;
}

bool handle_distinct_spaces()
{
    const char* name = "handle_distinct_spaces";
    Module m;
    const std::string plain = m.handle(res(0, 3, 6));
    const std::string spaced = m.handle(res(0, 3, 6, 0, 1, 0, 1, false, 2));
    expect_text(name, plain, "%h0_3");
    expect_text(name, spaced, "%h0_3_s2");
    expect_contains(name, m.setup.str(), "%h0_3_s2 = call %dx.types.Handle @dx.op.annotateHandle");
    return true;
}

bool handle_offset_reg_nonzero()
{
    const char* name = "handle_offset_reg_nonzero";
    Module m;
    const std::string h = m.handle(res(0, 3, 6), "%t0");
    expect_text(name, h, "%indexed1");
    expect_contains(name, m.body.str(), "  %t0 = add i32 3, %t0\n");
    expect_contains(name, m.body.str(),
                    "%indexed1b = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, "
                    "%dx.types.ResBind { i32 3, i32 3, i32 0, i8 0 }, i32 %t0, i1 true)");
    expect_true(name, m.setup.str().empty(), "an indexed handle to be emitted to the body, not the setup");
    return true;
}

bool handle_offset_reg_zero()
{
    const char* name = "handle_offset_reg_zero";
    Module m;
    const std::string h = m.handle(res(0, 0, 6), "%t0");
    expect_text(name, h, "%indexed0");
    expect_contains(name, m.body.str(),
                    "%indexed0b = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, "
                    "%dx.types.ResBind { i32 0, i32 0, i32 0, i8 0 }, i32 %t0, i1 true)");
    expect_not_contains(name, m.body.str(), "add i32");
    return true;
}

bool handle_offset_track_inputs()
{
    const char* name = "handle_offset_track_inputs";
    Module m;
    m.track_inputs = true;
    m.loop_dependencies = true;
    m.dependencies["%seed"].set(3);
    const std::string index = m.value("add i32 %seed, 0");
    expect_text(name, index, "%t0");
    const std::string h = m.handle(res(0, 2, 6), index);
    expect_text(name, h, "%indexed2");
    expect_true(name, m.dependencies[h].test(3), "the indexed handle to inherit the index mask bit 3");
    expect_true(name, contains_name(m.consumers["%t1"], h), "consumers[%t1] to list the indexed handle");
    return true;
}

bool handle_cbuffer_props()
{
    const char* name = "handle_cbuffer_props";
    Module m;
    m.handle(res(2, 0, 5, 1, 1, 64));
    // cls == 2 takes props from bytes, not from component + width * 256.
    expect_contains(name, m.setup.str(), "ResourceProperties { i32 5, i32 64 }");
    return true;
}

bool handle_component_width_props()
{
    const char* name = "handle_component_width_props";
    Module m;
    m.handle(res(0, 1, 7, 3, 2));
    // props = component + width * 256 = 3 + 2 * 256 = 515.
    expect_contains(name, m.setup.str(), "ResourceProperties { i32 7, i32 515 }");
    return true;
}

bool handle_uav_4096()
{
    const char* name = "handle_uav_4096";
    Module m;
    m.handle(res(1, 0, 11));
    // cls == 1 adds 4096 to the resource kind: 11 + 4096 = 4107.
    expect_contains(name, m.setup.str(), "ResourceProperties { i32 4107, i32 256 }");
    return true;
}

bool handle_comparison_32768()
{
    const char* name = "handle_comparison_32768";
    Module m;
    m.handle(res(3, 0, 2, 0, 1, 0, 1, true));
    // A comparison resource adds 32768 to the resource kind: 2 + 32768 = 32770.
    expect_contains(name, m.setup.str(), "ResourceProperties { i32 32770, i32 256 }");
    return true;
}

bool handle_mismatch_kind()
{
    const char* name = "handle_mismatch_kind";
    Module m;
    m.handle(res(0, 4, 6, 1));
    expect_logic_error(name, [&] { m.handle(res(0, 4, 7, 1)); });
    return true;
}

bool handle_mismatch_width()
{
    const char* name = "handle_mismatch_width";
    Module m;
    m.handle(res(0, 4, 6, 1, 1));
    expect_logic_error(name, [&] { m.handle(res(0, 4, 6, 1, 2)); });
    return true;
}

bool handle_mismatch_component()
{
    const char* name = "handle_mismatch_component";
    Module m;
    m.handle(res(0, 4, 6, 1, 1));
    expect_logic_error(name, [&] { m.handle(res(0, 4, 6, 2, 1)); });
    return true;
}

bool handle_mismatch_bytes()
{
    const char* name = "handle_mismatch_bytes";
    Module m;
    m.handle(res(0, 4, 6, 1, 1, 0));
    expect_logic_error(name, [&] { m.handle(res(0, 4, 6, 1, 1, 16)); });
    return true;
}

bool handle_mismatch_count()
{
    const char* name = "handle_mismatch_count";
    Module m;
    m.handle(res(0, 4, 6, 1, 1, 0, 1));
    expect_logic_error(name, [&] { m.handle(res(0, 4, 6, 1, 1, 0, 2)); });
    return true;
}

bool handle_mismatch_comparison()
{
    const char* name = "handle_mismatch_comparison";
    Module m;
    m.handle(res(0, 4, 6, 1, 1, 0, 1, false));
    expect_logic_error(name, [&] { m.handle(res(0, 4, 6, 1, 1, 0, 1, true)); });
    return true;
}

bool handle_same_reg_diff_cls()
{
    const char* name = "handle_same_reg_diff_cls";
    Module m;
    expect_text(name, m.handle(res(0, 3, 6)), "%h0_3");
    expect_text(name, m.handle(res(1, 3, 11)), "%h1_3");
    return true;
}

bool handle_count_range()
{
    const char* name = "handle_count_range";
    Module m;
    m.handle(res(0, 5, 6, 0, 1, 0, 3));
    // The ResBind upper register is reg + count - 1 = 5 + 3 - 1 = 7.
    expect_contains(name, m.setup.str(), "ResBind { i32 5, i32 7, i32 0, i8 0 }");
    return true;
}

// ------------------------------------------------------------ heap handles

bool heap_handle_basic()
{
    const char* name = "heap_handle_basic";
    Module m;
    const std::string h = m.heap_handle("3", 11, 0);
    expect_text(name, h, "%heap0");
    expect_true(name, m.heap_used, "heap_used to be set");
    expect_contains(name, m.body.str(), "createHandleFromHeap(i32 218, i32 3, i1 false, i1 true)");
    expect_contains(name, m.body.str(), "ResourceProperties { i32 11, i32 0 }");
    return true;
}

bool heap_handle_uav_nonuniform_false()
{
    const char* name = "heap_handle_uav_nonuniform_false";
    Module m;
    const std::string h = m.heap_handle("4", 2, 7, true, false);
    expect_text(name, h, "%heap0");
    expect_contains(name, m.body.str(), "createHandleFromHeap(i32 218, i32 4, i1 false, i1 false)");
    // A UAV heap handle adds 4096 to the kind: 2 + 4096 = 4098.
    expect_contains(name, m.body.str(), "ResourceProperties { i32 4098, i32 7 }");
    return true;
}

bool heap_handle_track_inputs()
{
    const char* name = "heap_handle_track_inputs";
    Module m;
    m.track_inputs = true;
    m.loop_dependencies = true;
    m.dependencies["%idx"].set(7);
    const std::string h = m.heap_handle("%idx", 11, 0);
    expect_text(name, h, "%heap0");
    expect_true(name, m.dependencies[h].test(7), "the heap handle to inherit the index mask bit 7");
    expect_true(name, contains_name(m.consumers["%idx"], h), "consumers[%idx] to list the heap handle");
    return true;
}

bool heap_handle_annotate_even_empty_resources()
{
    const char* name = "heap_handle_annotate_even_empty_resources";
    Module m;
    m.heap_handle("1", 11, 0);
    const std::string text = m.finish_compute(1, 1, 1);
    expect_contains(name, text,
                    "declare %dx.types.Handle @dx.op.createHandleFromHeap(i32,i32,i1,i1) nounwind readnone");
    expect_contains(name, text,
                    "declare %dx.types.Handle "
                    "@dx.op.annotateHandle(i32,%dx.types.Handle,%dx.types.ResourceProperties) nounwind readnone");
    expect_not_contains(name, text, "!dx.resources");
    return true;
}

bool sampler_heap_handle()
{
    const char* name = "sampler_heap_handle";
    Module m;
    const std::string h = m.sampler_heap_handle("5");
    expect_text(name, h, "%heap0");
    expect_true(name, m.heap_used, "heap_used to be set");
    expect_contains(name, m.body.str(), "createHandleFromHeap(i32 218, i32 5, i1 true, i1 false)");
    expect_contains(name, m.body.str(), "ResourceProperties { i32 14, i32 0 }");
    return true;
}

// ------------------------------------------------------- loop dependencies

bool loop_dependencies_cyclic_multihop()
{
    const char* name = "loop_dependencies_cyclic_multihop";
    Module m;
    m.dependencies["%t0"].set(0);
    m.consumers["%t0"] = {"%t1"};
    m.consumers["%t1"] = {"%t2"};
    m.consumers["%t2"] = {"%t0"};
    m.finish_loop_dependencies();
    expect_true(name, m.dependencies["%t0"].test(0), "%t0 to keep bit 0");
    expect_true(name, m.dependencies["%t1"].test(0), "%t1 to gain bit 0 over one hop");
    expect_true(name, m.dependencies["%t2"].test(0), "%t2 to gain bit 0 over two hops");
    // A second pass over the converged cycle must terminate with no change.
    m.finish_loop_dependencies();
    expect_true(name, m.dependencies["%t1"].test(0) && m.dependencies["%t2"].test(0),
                "the converged cycle to stay converged");
    return true;
}

bool loop_dependencies_rasterizer_bit()
{
    const char* name = "loop_dependencies_rasterizer_bit";
    Module m;
    m.track_inputs = true;
    m.dependencies["%seed"].set(128);
    const std::string value = m.value("add i32 %seed, 0");
    m.output_values[2] = {value};
    m.finish_loop_dependencies();
    expect_true(name, m.output_dependencies[2].test(128), "rasterizer bit 128 to reach output_dependencies[2]");
    expect_true(name, m.output_dependencies[2].count() == 1, "output_dependencies[2] to hold only bit 128");
    return true;
}

bool loop_dependencies_merge_two_sources()
{
    const char* name = "loop_dependencies_merge_two_sources";
    Module m;
    m.dependencies["%a"].set(0);
    m.dependencies["%b"].set(1);
    m.consumers["%a"] = {"%c"};
    m.consumers["%b"] = {"%c"};
    m.finish_loop_dependencies();
    expect_true(name, m.dependencies["%c"].test(0), "%c to gain bit 0 from %a");
    expect_true(name, m.dependencies["%c"].test(1), "%c to gain bit 1 from %b");
    return true;
}

bool loop_dependencies_value_consumers()
{
    const char* name = "loop_dependencies_value_consumers";
    Module m;
    m.track_inputs = true;
    m.loop_dependencies = true;
    m.dependencies["%seed"].set(4);
    const std::string first = m.value("add i32 %seed, 0");
    const std::string second = m.value("add i32 %t0, 0");
    expect_text(name, first, "%t0");
    expect_text(name, second, "%t1");
    expect_true(name, m.dependencies["%t0"].test(4), "%t0 to inherit bit 4 from %seed");
    expect_true(name, m.dependencies["%t1"].test(4), "%t1 to inherit bit 4 from %t0");
    expect_true(name, contains_name(m.consumers["%t0"], "%t1"), "consumers[%t0] to list %t1");
    return true;
}

// ---------------------------------------------------------- finish_compute

bool finish_uav_8_clear()
{
    const char* name = "finish_uav_8_clear";
    Module m;
    for (unsigned reg = 0; reg < 8; ++reg)
        m.handle(res(1, reg, 11));
    const std::string text = m.finish_compute(1, 1, 1);
    expect_not_contains(name, text, "i64 32768");
    expect_contains(name, text, "i32 4, !");
    return true;
}

bool finish_uav_9_set()
{
    const char* name = "finish_uav_9_set";
    Module m;
    for (unsigned reg = 0; reg < 9; ++reg)
        m.handle(res(1, reg, 11));
    expect_contains(name, m.finish_compute(1, 1, 1), "i32 0, i64 32768, i32 4, ");
    return true;
}

bool finish_uav_single_range_count9()
{
    const char* name = "finish_uav_single_range_count9";
    Module m;
    m.handle(res(1, 0, 11, 0, 1, 0, 9));
    expect_contains(name, m.finish_compute(1, 1, 1), "i32 0, i64 32768, i32 4, ");
    return true;
}

bool finish_uav_count_clamped()
{
    const char* name = "finish_uav_count_clamped";
    Module m;
    // (min)(count, 9u) clamps a 12-wide UAV range to 9 slots, still over 8.
    m.handle(res(1, 0, 11, 0, 1, 0, 12));
    expect_contains(name, m.finish_compute(1, 1, 1), "i32 0, i64 32768, i32 4, ");
    return true;
}

bool finish_uses_wave()
{
    const char* name = "finish_uses_wave";
    Module m;
    m.uses_wave = true;
    expect_contains(name, m.finish_compute(1, 1, 1), "i32 0, i64 524288, i32 4, ");
    return true;
}

bool finish_features()
{
    const char* name = "finish_features";
    Module m;
    m.features = 7;
    expect_contains(name, m.finish_compute(1, 1, 1), "i32 0, i64 7, i32 4, ");
    return true;
}

bool finish_validator_minor()
{
    const char* name = "finish_validator_minor";
    Module m;
    m.validator_minor = 8;
    const std::string text = m.finish_compute(1, 1, 1);
    expect_contains(name, text, "i32 1, i32 8");
    expect_contains(name, text, "i32 1, i32 6");
    return true;
}

bool finish_llvm_ident()
{
    const char* name = "finish_llvm_ident";
    Module m;
    const std::string text = m.finish_compute(1, 1, 1);
    expect_contains(name, text, "!llvm.ident = !{!0}");
    expect_contains(name, text, "!0 = !{!\"x2w\"}");
    return true;
}

bool finish_compute_properties()
{
    const char* name = "finish_compute_properties";
    Module m;
    const std::string text = m.finish_compute(2, 3, 4);
    expect_contains(name, text, "!3 = !{i32 2, i32 3, i32 4}");
    expect_contains(name, text, "!4 = !{i32 32}");
    return true;
}

bool finish_mesh_properties()
{
    const char* name = "finish_mesh_properties";
    Module m;
    m.mesh_vertices = 7;
    m.mesh_primitives = 3;
    const std::string text = m.finish_compute(1, 1, 1, "ms");
    expect_contains(name, text, "i32 7, i32 3, i32 2, i32 0");
    expect_contains(name, text, "!5 = !{i32 9, !4}");
    expect_contains(name, text, "[3 x i32] [i32 0, i32 0, i32 0]");
    return true;
}

bool finish_gs_properties()
{
    const char* name = "finish_gs_properties";
    Module m;
    const std::string text = m.finish_compute(1, 1, 1, "gs");
    expect_contains(name, text, "i32 3, i32 6, i32 1, i32 5, i32 1");
    return true;
}

// ------------------------------------------- graphics signatures and ViewID

bool signature_row_uint_max()
{
    const char* name = "signature_row_uint_max";
    Module m;
    m.inputs = {sig("TEXCOORD", UINT_MAX, 2, 2)};
    const std::string text = m.finish_compute(1, 1, 1, "ps");
    expect_contains(name, text, "i32 -1, i8 -1");
    // row == UINT_MAX does not increment the scalar count, so the
    // ViewID matrix is just [in_count, out_count] = [0, 0].
    expect_contains(name, text, "[2 x i32] [i32 0, i32 0]");
    return true;
}

bool signature_used_zero_vs_nonzero()
{
    const char* name = "signature_used_zero_vs_nonzero";
    Module plain;
    plain.inputs = {sig("TEXCOORD", 0, 0, 1, 0)};
    expect_contains(name, plain.finish_compute(1, 1, 1, "ps"), "i8 0, null");
    Module used;
    used.inputs = {sig("TEXCOORD", 0, 0, 1, 3)};
    expect_contains(name, used.finish_compute(1, 1, 1, "ps"), "i32 3, i32 3");
    return true;
}

bool signature_multiword_stride()
{
    const char* name = "signature_multiword_stride";
    Module m;
    m.inputs = {sig("A", 0, 0, 1)};
    m.outputs = {sig("B", 9, 0, 4)};
    m.output_dependencies[0].set(0);
    m.output_dependencies[33].set(0);
    const std::string text = m.finish_compute(1, 1, 1, "ps");
    // out_count = 9 * 4 + 0 + 4 = 40, so the stride is (40 + 31) / 32 = 2
    // and outputs 0 and 33 land in words 2 and 3 as bits 0 and 1.
    expect_contains(name, text, "[4 x i32] [i32 1, i32 40, i32 1, i32 2]");
    return true;
}

bool signature_gs_trailing()
{
    const char* name = "signature_gs_trailing";
    Module m;
    m.inputs = {sig("A", 0, 0, 1)};
    m.outputs = {sig("B", 0, 0, 1)};
    const std::string text = m.finish_compute(1, 1, 1, "gs");
    // Base matrix [1, 1, 0] plus 3 trailing zeros for streams 1 to 3.
    expect_contains(name, text, "[6 x i32] [i32 1, i32 1, i32 0, i32 0, i32 0, i32 0]");
    return true;
}

bool signature_ms_trailing()
{
    const char* name = "signature_ms_trailing";
    Module m;
    m.inputs = {sig("A", 0, 0, 1)};
    m.outputs = {sig("B", 0, 0, 1)};
    const std::string text = m.finish_compute(1, 1, 1, "ms");
    // Base matrix [1, 1, 0] plus one trailing zero for per-primitive data.
    expect_contains(name, text, "[4 x i32] [i32 1, i32 1, i32 0, i32 0]");
    return true;
}

bool signature_viewid_bit()
{
    const char* name = "signature_viewid_bit";
    Module m;
    m.inputs = {sig("A", 0, 0, 1)};
    m.outputs = {sig("B", 0, 0, 1)};
    m.output_dependencies[0].set(0);
    const std::string text = m.finish_compute(1, 1, 1, "ps");
    expect_contains(name, text, "[3 x i32] [i32 1, i32 1, i32 1]");
    return true;
}

bool refuse_signature_empty_name()
{
    const char* name = "refuse_signature_empty_name";
    Module m;
    m.inputs = {sig("", 0, 0, 1)};
    expect_runtime_error(name, [&] { m.finish_compute(1, 1, 1, "ps"); });
    return true;
}

bool refuse_signature_invalid_char()
{
    const char* name = "refuse_signature_invalid_char";
    Module m;
    m.inputs = {sig("a-b", 0, 0, 1)};
    expect_runtime_error(name, [&] { m.finish_compute(1, 1, 1, "ps"); });
    return true;
}

bool refuse_signature_row_32()
{
    const char* name = "refuse_signature_row_32";
    Module m;
    m.inputs = {sig("TEXCOORD", 32, 0, 1)};
    expect_runtime_error(name, [&] { m.finish_compute(1, 1, 1, "ps"); });
    return true;
}

bool refuse_signature_width_zero()
{
    const char* name = "refuse_signature_width_zero";
    Module m;
    m.inputs = {sig("TEXCOORD", 0, 0, 0)};
    expect_runtime_error(name, [&] { m.finish_compute(1, 1, 1, "ps"); });
    return true;
}

bool refuse_signature_first_width_overflow()
{
    const char* name = "refuse_signature_first_width_overflow";
    Module m;
    m.inputs = {sig("TEXCOORD", 0, 3, 2)};
    expect_runtime_error(name, [&] { m.finish_compute(1, 1, 1, "ps"); });
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"handle_sorting", handle_sorting},
    {"handle_dedup_static", handle_dedup_static},
    {"handle_distinct_spaces", handle_distinct_spaces},
    {"handle_offset_reg_nonzero", handle_offset_reg_nonzero},
    {"handle_offset_reg_zero", handle_offset_reg_zero},
    {"handle_offset_track_inputs", handle_offset_track_inputs},
    {"handle_cbuffer_props", handle_cbuffer_props},
    {"handle_component_width_props", handle_component_width_props},
    {"handle_uav_4096", handle_uav_4096},
    {"handle_comparison_32768", handle_comparison_32768},
    {"handle_mismatch_kind", handle_mismatch_kind},
    {"handle_mismatch_width", handle_mismatch_width},
    {"handle_mismatch_component", handle_mismatch_component},
    {"handle_mismatch_bytes", handle_mismatch_bytes},
    {"handle_mismatch_count", handle_mismatch_count},
    {"handle_mismatch_comparison", handle_mismatch_comparison},
    {"handle_same_reg_diff_cls", handle_same_reg_diff_cls},
    {"handle_count_range", handle_count_range},
    {"heap_handle_basic", heap_handle_basic},
    {"heap_handle_uav_nonuniform_false", heap_handle_uav_nonuniform_false},
    {"heap_handle_track_inputs", heap_handle_track_inputs},
    {"heap_handle_annotate_even_empty_resources", heap_handle_annotate_even_empty_resources},
    {"sampler_heap_handle", sampler_heap_handle},
    {"loop_dependencies_cyclic_multihop", loop_dependencies_cyclic_multihop},
    {"loop_dependencies_rasterizer_bit", loop_dependencies_rasterizer_bit},
    {"loop_dependencies_merge_two_sources", loop_dependencies_merge_two_sources},
    {"loop_dependencies_value_consumers", loop_dependencies_value_consumers},
    {"finish_uav_8_clear", finish_uav_8_clear},
    {"finish_uav_9_set", finish_uav_9_set},
    {"finish_uav_single_range_count9", finish_uav_single_range_count9},
    {"finish_uav_count_clamped", finish_uav_count_clamped},
    {"finish_uses_wave", finish_uses_wave},
    {"finish_features", finish_features},
    {"finish_validator_minor", finish_validator_minor},
    {"finish_llvm_ident", finish_llvm_ident},
    {"finish_compute_properties", finish_compute_properties},
    {"finish_mesh_properties", finish_mesh_properties},
    {"finish_gs_properties", finish_gs_properties},
    {"signature_row_uint_max", signature_row_uint_max},
    {"signature_used_zero_vs_nonzero", signature_used_zero_vs_nonzero},
    {"signature_multiword_stride", signature_multiword_stride},
    {"signature_gs_trailing", signature_gs_trailing},
    {"signature_ms_trailing", signature_ms_trailing},
    {"signature_viewid_bit", signature_viewid_bit},
    {"refuse_signature_empty_name", refuse_signature_empty_name},
    {"refuse_signature_invalid_char", refuse_signature_invalid_char},
    {"refuse_signature_row_32", refuse_signature_row_32},
    {"refuse_signature_width_zero", refuse_signature_width_zero},
    {"refuse_signature_first_width_overflow", refuse_signature_first_width_overflow},
};

}  // namespace

int main(int argc, char** argv)
{
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: dxil_module_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: dxil_module %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: dxil_module: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: dxil_module: %d/%d cases passed\n", ran, ran);
    return 0;
}
