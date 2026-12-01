// Unit and mutation tests for x2w::native_rectangle_geometry
// (src/gfx1013_rect_geometry.cpp, Refs #1149).
//
// The check calls native_rectangle_geometry() directly on
// synthetic stage linkages built with the helpers below. No GPU,
// no device, no dxc.exe and no Windows header is needed: the
// check is portable C++17 and links only
// src/gfx1013_rect_geometry.cpp, which needs only the header-only
// DxilModule in src/dxil_module.h.
//
// Usage: gfx1013_rect_geometry_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead
// of passing silently. A valid case pins structural invariants
// of the emitted DXIL text (load/store counts, the exact
// viewIdState dependency matrix, the corner and right-angle
// guards, the stream markers and the gs finish); a refusal case
// pins the exact UnsupportedComputeShader message.
//
// GraphicsLinkage layout (src/gfx1013_compute_native.h):
//   name, index, row, first, width, component, used, kind,
//   interpolation
// kind 3 is SV_Position and must be a complete float4
// (component 9, first 0, used 15, width 4, exactly once); kinds
// 0, 6 and 7 are the other accepted stage interfaces. A channel
// is flat when it is not the position and either its component
// is not 9 or the matching pixel input has interpolation 1; a
// flat channel loads only vertex 0 and is never rotated into a
// fourth corner. Channels are loaded per used bit, so a sparse
// used mask skips columns and a nonzero first shifts the
// scalar (row * 4 + first + column) the dependency matrix names.

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "gfx1013_compute_native.h"

namespace {

int g_failures = 0;

void fail(const char* name, const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", name, message.c_str());
    ++g_failures;
}

struct Link {
    const char* name;
    unsigned index, row, first, width, component, used, kind, interpolation;
};

x2w::GraphicsLinkage to_linkage(const Link& link) {
    return x2w::GraphicsLinkage{link.name, link.index, link.row, link.first, link.width,
                                link.component, link.used, link.kind, link.interpolation};
}

std::vector<x2w::GraphicsLinkage> to_linkages(const std::vector<Link>& links) {
    std::vector<x2w::GraphicsLinkage> out;
    for (const Link& link : links)
        out.push_back(to_linkage(link));
    return out;
}

std::size_t count_substr(const std::string& haystack, const std::string& needle) {
    std::size_t count = 0, at = 0;
    while ((at = haystack.find(needle, at)) != std::string::npos) {
        ++count;
        at += needle.size();
    }
    return count;
}

void expect_contains(const char* name, const std::string& ir, const std::string& needle) {
    if (ir.find(needle) == std::string::npos)
        fail(name, "IR is missing \"" + needle + "\"");
}

void expect_count(const char* name, const std::string& ir, const std::string& needle,
                  std::size_t wanted) {
    const std::size_t got = count_substr(ir, needle);
    if (got != wanted)
        fail(name, "found " + std::to_string(got) + " \"" + needle + "\", expected " +
                       std::to_string(wanted));
}

// Lines (signature rows) containing both substrings: the input
// and output signatures repeat a linkage, so a promotion that
// only the output signature carries appears on exactly one line.
void expect_lines_with(const char* name, const std::string& ir, const std::string& first,
                       const std::string& second, std::size_t wanted) {
    std::size_t got = 0, at = 0;
    while (at < ir.size()) {
        const std::size_t eol = ir.find('\n', at);
        const std::string line = ir.substr(at, eol == std::string::npos ? std::string::npos : eol - at);
        if (line.find(first) != std::string::npos && line.find(second) != std::string::npos)
            ++got;
        if (eol == std::string::npos)
            break;
        at = eol + 1;
    }
    if (got != wanted)
        fail(name, "found " + std::to_string(got) + " lines with \"" + first + "\" and \"" +
                       second + "\", expected " + std::to_string(wanted));
}

// 0-based nth occurrence of needle, or npos when it is absent.
std::size_t nth_pos(const std::string& ir, const std::string& needle, std::size_t n) {
    std::size_t at = 0;
    for (std::size_t i = 0; i <= n; ++i) {
        at = ir.find(needle, at);
        if (at == std::string::npos)
            return std::string::npos;
        if (i < n)
            at += needle.size();
    }
    return at;
}

void expect_order(const char* name, const std::string& ir, const std::string& before,
                  const std::string& after) {
    const std::size_t first = ir.find(before), second = ir.find(after);
    if (first == std::string::npos || second == std::string::npos || first >= second)
        fail(name, "\"" + before + "\" does not come before \"" + after + "\"");
}

// The finish_compute(0, 0, 0, "gs") tail: the gs shader model,
// the gs entry properties, the draw/done branch and the six
// emitStream / two cutStream calls.
void check_gs_tail(const char* name, const std::string& ir) {
    expect_contains(name, ir, "target triple = \"dxil-ms-dx\"");
    expect_contains(name, ir, "\"gs\", i32 6, i32 6");
    expect_contains(name, ir, "i32 3, i32 6, i32 1, i32 5, i32 1");
    expect_contains(name, ir, "br i1 ");
    expect_contains(name, ir, "label %draw");
    expect_contains(name, ir, "label %done");
    expect_contains(name, ir, "ret void");
    expect_count(name, ir, "call void @dx.op.emitStream", 6);
    expect_count(name, ir, "call void @dx.op.cutStream", 2);
}

const char* kPosOnlyViewState =
    "[9 x i32] [i32 4, i32 4, i32 15, i32 15, i32 15, i32 15, i32 0, i32 0, i32 0]";
const char* kPosColorViewState =
    "[13 x i32] [i32 8, i32 8, i32 255, i32 255, i32 255, i32 255, i32 16, i32 32, "
    "i32 64, i32 128, i32 0, i32 0, i32 0]";

void check_position_only(const char* name, const std::string& ir) {
    // 4 position channels x 3 vertices, each guarded by
    // isSpecialFloat, plus one fourth-corner guard per channel.
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 12);
    expect_count(name, ir, "call i1 @dx.op.isSpecialFloat.f32", 16);
    expect_count(name, ir, "call void @dx.op.storeOutput.f32", 24);
    expect_count(name, ir, "select i1 ", 24);
    expect_count(name, ir, "fcmp oeq float", 14);
    expect_count(name, ir, "fcmp one float", 6);
    expect_count(name, ir, "fcmp ogt float", 7);
    expect_count(name, ir, "fcmp ole float", 3);
    expect_count(name, ir, "0x3EB0C6F7A0000000", 3);
    expect_count(name, ir, "xor i1 ", 3);
    expect_contains(name, ir, kPosOnlyViewState);
    check_gs_tail(name, ir);
}

void check_position_and_color(const char* name, const std::string& ir) {
    // 8 channels x 3 vertices; the colour fourth corners are
    // computed (48 selects) but only the position fourth
    // corners are finiteness-guarded, so the isSpecialFloat
    // count stays 16 instead of 20.
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 24);
    expect_count(name, ir, "call i1 @dx.op.isSpecialFloat.f32", 16);
    expect_count(name, ir, "call void @dx.op.storeOutput.f32", 48);
    expect_count(name, ir, "select i1 ", 48);
    // Every output depends on the four position scalars (the
    // guard) plus its own scalar: inputs 0..3 see all 8
    // outputs (255), input 4 sees output 4 (16), and so on.
    expect_contains(name, ir, kPosColorViewState);
    check_gs_tail(name, ir);
}

void check_axis_corners(const char* name, const std::string& ir) {
    // w must be positive (ogt pos[0][3], 0.0) and the two other
    // vertices must share it (oeq); each of the 3 corners needs
    // 4 axis equalities (12) plus 2 distinctness tests (one).
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 24);
    expect_count(name, ir, "fcmp oeq float", 14);
    expect_count(name, ir, "fcmp one float", 6);
    expect_contains(name, ir, "fcmp ogt float %t9, 0.000000e+00");
    expect_contains(name, ir, "fcmp oeq float %t9, %t10");
    expect_contains(name, ir, "fcmp oeq float %t9, %t11");
    check_gs_tail(name, ir);
}

void check_rotated_corners(const char* name, const std::string& ir) {
    // The right-angle corner: the diagonal (across) is longer
    // than both sides (ogt, 6 of the 7 ogt tests; the seventh
    // is the w guard), the squared dot product is at most
    // 1e-6 of |p - a|^2 |p - b|^2 (ole against the
    // 0x3EB0C6F7A0000000 limit), and the geometric corner only
    // applies when no axis corner matched (xor i1 any_axis,
    // true, once per corner).
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 24);
    expect_count(name, ir, "fcmp ogt float", 7);
    expect_count(name, ir, "fcmp ole float", 3);
    expect_count(name, ir, "0x3EB0C6F7A0000000", 3);
    expect_count(name, ir, "xor i1 ", 3);
    expect_contains(name, ir, "fcmp ogt float %t9, 0.000000e+00");
    check_gs_tail(name, ir);
}

void check_flat_interpolation(const char* name, const std::string& ir) {
    // The matching pixel input has interpolation 1, so the
    // colour channel is flat: 4 loads (one vertex, not 12),
    // no v=1/v=2 load for input 1, the output signature row
    // carries interpolation 1, and every one of the 6 stores
    // reuses the vertex-0 value (%t12..%t15). Flat channels
    // are never rotated, so only the position channels select.
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 16);
    expect_count(name, ir, "loadInput.f32(i32 4, i32 1,", 4);
    expect_count(name, ir, "loadInput.f32(i32 4, i32 1, i32 0, i8 0, i32 1)", 0);
    expect_count(name, ir, "loadInput.f32(i32 4, i32 1, i32 0, i8 0, i32 2)", 0);
    expect_count(name, ir, "storeOutput.f32(i32 5, i32 1, i32 0, i8 0, float %t12)", 6);
    expect_count(name, ir, "storeOutput.f32(i32 5, i32 1, i32 0, i8 3, float %t15)", 6);
    expect_count(name, ir, "call i1 @dx.op.isSpecialFloat.f32", 16);
    expect_count(name, ir, "call void @dx.op.storeOutput.f32", 48);
    expect_count(name, ir, "select i1 ", 24);
    expect_lines_with(name, ir, "\"COLOR\"", ", i8 1, ", 1);
    expect_contains(name, ir, kPosColorViewState);
    check_gs_tail(name, ir);
}

void check_flat_integer_component(const char* name, const std::string& ir) {
    // component 0 (not 9) is flat with no matching pixel
    // input at all: i32 loads, 2 of them (width 2, vertex 0
    // only), i32 stores for the 2 channels x 6 vertices, and
    // the dependency matrix still names the guard inputs
    // (inputs 0..3 see outputs 0..5, 63; inputs 4 and 5 see
    // only their own output, 16 and 32).
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 12);
    expect_count(name, ir, "call i32 @dx.op.loadInput.i32", 2);
    expect_count(name, ir, "loadInput.i32(i32 4, i32 1, i32 0, i8 0, i32 1)", 0);
    expect_count(name, ir, "call void @dx.op.storeOutput.i32", 12);
    expect_count(name, ir, "call void @dx.op.storeOutput.f32", 24);
    expect_count(name, ir, "call i1 @dx.op.isSpecialFloat.f32", 16);
    expect_count(name, ir, "select i1 ", 24);
    expect_contains(name, ir,
                    "[11 x i32] [i32 6, i32 6, i32 63, i32 63, i32 63, i32 63, i32 16, "
                    "i32 32, i32 0, i32 0, i32 0]");
    check_gs_tail(name, ir);
}

void check_sparse_used_first_offset(const char* name, const std::string& ir) {
    // kind 7, first 1, width 3, used 0b101: only columns 0
    // and 2 load (i8 0 and i8 2, three vertices each; i8 1
    // and i8 3 never load), at scalars 5 and 7 (row * 4 +
    // first + column). The dependency matrix names exactly
    // those scalars: inputs 0..3 see outputs 0..3, 5 and 7
    // (175), input 5 sees output 5 (32), input 7 sees
    // output 7 (128).
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 18);
    expect_count(name, ir, "loadInput.f32(i32 4, i32 1, i32 0, i8 0,", 3);
    expect_count(name, ir, "loadInput.f32(i32 4, i32 1, i32 0, i8 1,", 0);
    expect_count(name, ir, "loadInput.f32(i32 4, i32 1, i32 0, i8 2,", 3);
    expect_count(name, ir, "loadInput.f32(i32 4, i32 1, i32 0, i8 3,", 0);
    expect_count(name, ir, "call void @dx.op.storeOutput.f32", 36);
    expect_count(name, ir, "call i1 @dx.op.isSpecialFloat.f32", 16);
    expect_count(name, ir, "select i1 ", 36);
    expect_contains(name, ir,
                    "[13 x i32] [i32 8, i32 8, i32 175, i32 175, i32 175, i32 175, i32 0, "
                    "i32 32, i32 0, i32 128, i32 0, i32 0, i32 0]");
    expect_lines_with(name, ir, "\"TEXCOORD\"", "i32 1, i8 1,", 2);
    check_gs_tail(name, ir);
}

void check_stream_and_finish(const char* name, const std::string& ir) {
    // Six vertices: emitStream after each, cutStream after
    // the third and the sixth (v == 2 and v == 5), then the
    // draw/done branch and the gs finish.
    expect_count(name, ir, "call float @dx.op.loadInput.f32", 12);
    expect_count(name, ir, "call void @dx.op.storeOutput.f32", 24);
    expect_contains(name, ir, kPosOnlyViewState);
    const std::string emit = "call void @dx.op.emitStream";
    const std::string cut = "call void @dx.op.cutStream";
    const std::size_t emit2 = nth_pos(ir, emit, 2), cut0 = nth_pos(ir, cut, 0);
    const std::size_t emit3 = nth_pos(ir, emit, 3), emit5 = nth_pos(ir, emit, 5);
    const std::size_t cut1 = nth_pos(ir, cut, 1);
    if (cut0 == std::string::npos || cut1 == std::string::npos || emit2 == std::string::npos ||
        emit3 == std::string::npos || emit5 == std::string::npos ||
        !(cut0 > emit2 && cut0 < emit3 && cut1 > emit5))
        fail(name, "cutStream is not after the third and sixth emitStream calls");
    expect_order(name, ir, "br i1 ", "label %draw");
    check_gs_tail(name, ir);
}

enum Check {
    kNone,
    kPositionOnly,
    kPositionAndColor,
    kAxisCorners,
    kRotatedCorners,
    kFlatInterpolation,
    kFlatIntegerComponent,
    kSparseUsedFirstOffset,
    kStreamAndFinish
};

struct Case {
    const char* name;
    std::vector<Link> outputs;
    std::vector<Link> pixels;
    const char* refusal;  // nullptr for a valid case.
    Check check;
};

Link pos() { return {"POSITION", 0, 0, 0, 4, 9, 15, 3, 0}; }
Link color() { return {"COLOR", 0, 1, 0, 4, 9, 15, 0, 0}; }

std::vector<Case> cases() {
    std::vector<Case> all;
    // Valid paths: structural DXIL IR invariants.
    all.push_back({"valid_position_only", {pos()}, {}, nullptr, kPositionOnly});
    all.push_back({"valid_position_and_color", {pos(), color()}, {}, nullptr, kPositionAndColor});
    all.push_back({"valid_axis_corners", {pos(), color()}, {}, nullptr, kAxisCorners});
    all.push_back({"valid_rotated_corners", {pos(), color()}, {}, nullptr, kRotatedCorners});
    all.push_back({"valid_flat_interpolation",
                   {pos(), color()},
                   {{"COLOR", 0, 1, 0, 4, 9, 15, 0, 1}},
                   nullptr,
                   kFlatInterpolation});
    all.push_back({"valid_flat_integer_component",
                   {pos(), {"TEXCOORD", 0, 1, 0, 2, 0, 3, 6, 0}},
                   {},
                   nullptr,
                   kFlatIntegerComponent});
    all.push_back({"valid_sparse_used_first_offset",
                   {pos(), {"TEXCOORD", 0, 1, 1, 3, 9, 5, 7, 0}},
                   {},
                   nullptr,
                   kSparseUsedFirstOffset});
    all.push_back({"valid_stream_and_finish", {pos()}, {}, nullptr, kStreamAndFinish});
    // Refusals: exact UnsupportedComputeShader messages.
    all.push_back({"refuse_numeric_barycentrics",
                   {pos()},
                   {{"COLOR", 0, 0, 0, 1, 9, 1, 28, 0}},
                   "numeric barycentrics on an expanded rectangle",
                   kNone});
    all.push_back({"refuse_interface_bad_kind",
                   {pos(), {"COLOR", 0, 1, 0, 4, 9, 15, 1, 0}},
                   {},
                   "unsupported rectangle stage interface",
                   kNone});
    all.push_back({"refuse_interface_row",
                   {pos(), {"COLOR", 0, 32, 0, 4, 9, 15, 0, 0}},
                   {},
                   "unsupported rectangle stage interface",
                   kNone});
    all.push_back({"refuse_interface_zero_width",
                   {pos(), {"COLOR", 0, 1, 0, 0, 9, 0, 0, 0}},
                   {},
                   "unsupported rectangle stage interface",
                   kNone});
    all.push_back({"refuse_interface_first_width",
                   {pos(), {"COLOR", 0, 1, 3, 2, 9, 3, 0, 0}},
                   {},
                   "unsupported rectangle stage interface",
                   kNone});
    all.push_back({"refuse_position_duplicate",
                   {pos(), {"POSITION", 0, 1, 0, 4, 9, 15, 3, 0}},
                   {},
                   "rectangle requires a complete float4 position",
                   kNone});
    all.push_back({"refuse_position_component",
                   {{"POSITION", 0, 0, 0, 4, 0, 15, 3, 0}},
                   {},
                   "rectangle requires a complete float4 position",
                   kNone});
    all.push_back({"refuse_position_first",
                   {{"POSITION", 0, 0, 1, 3, 9, 15, 3, 0}},
                   {},
                   "rectangle requires a complete float4 position",
                   kNone});
    all.push_back({"refuse_position_used",
                   {{"POSITION", 0, 0, 0, 4, 9, 7, 3, 0}},
                   {},
                   "rectangle requires a complete float4 position",
                   kNone});
    all.push_back({"refuse_position_width",
                   {{"POSITION", 0, 0, 0, 3, 9, 15, 3, 0}},
                   {},
                   "rectangle requires a complete float4 position",
                   kNone});
    all.push_back({"refuse_missing_position",
                   {color()},
                   {},
                   "rectangle requires a position",
                   kNone});
    return all;
}

void run_case(const Case& c) {
    try {
        const std::string ir =
            x2w::native_rectangle_geometry(to_linkages(c.outputs), to_linkages(c.pixels));
        if (c.refusal != nullptr) {
            fail(c.name, "expected refusal \"" + std::string(c.refusal) + "\", got " +
                             std::to_string(ir.size()) + " bytes of IR");
            return;
        }
        switch (c.check) {
            case kPositionOnly: check_position_only(c.name, ir); break;
            case kPositionAndColor: check_position_and_color(c.name, ir); break;
            case kAxisCorners: check_axis_corners(c.name, ir); break;
            case kRotatedCorners: check_rotated_corners(c.name, ir); break;
            case kFlatInterpolation: check_flat_interpolation(c.name, ir); break;
            case kFlatIntegerComponent: check_flat_integer_component(c.name, ir); break;
            case kSparseUsedFirstOffset: check_sparse_used_first_offset(c.name, ir); break;
            case kStreamAndFinish: check_stream_and_finish(c.name, ir); break;
            default: fail(c.name, "valid case has no validation"); break;
        }
    } catch (const std::runtime_error& error) {
        if (c.refusal == nullptr) {
            fail(c.name, std::string("unexpected refusal: ") + error.what());
        } else if (std::string(error.what()).find(c.refusal) == std::string::npos) {
            fail(c.name, std::string("refusal is \"") + error.what() + "\", expected \"" +
                             c.refusal + "\"");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: gfx1013_rect_geometry_check [<case>]\n");
        return 2;
    }
    const auto all = cases();
    unsigned total = 0;
    for (const Case& c : all) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0)
            continue;
        ++total;
        run_case(c);
    }
    if (wanted != nullptr && total == 0) {
        std::fprintf(stderr, "FAIL: unknown case: %s\n", wanted);
        return 1;
    }
    if (g_failures != 0)
        return 1;
    if (wanted == nullptr)
        std::printf("PASS: gfx1013_rect_geometry: %u/%u cases passed\n", total, total);
    return 0;
}
