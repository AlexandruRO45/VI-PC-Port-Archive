// Every refusal of format_compute_runtime_manifest names its reason, and an accepted program's manifest is unchanged.
#include "direct_compute_cache.h"
#include "native_compute_output.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>

using namespace x2w;

static ComputeViewBinding view(ComputeViewKind kind, unsigned reg, unsigned root = 1, unsigned offset = 0) {
    ComputeViewBinding b{};
    b.kind = kind;
    b.root_parameter = root;
    b.byte_offset = offset;
    b.shader_register = reg;
    return b;
}

static NativeComputeShader base() {
    NativeComputeShader p{};
    p.group = {8, 4, 1};
    p.constants.push_back({0, 0, 2});
    p.bindings.push_back(view(ComputeViewKind::buffer_srv, 0, 1, 64));
    p.bindings.push_back(view(ComputeViewKind::raw_buffer_uav, 0, 1, 32));
    return p;
}

int main() {
    int failures = 0;
    std::string reason = "unset";
    const auto accepted = format_compute_runtime_manifest(base(), &reason);
    const std::string expected = "x2w-manifest 2\nstage cs\ngroup 8 4 1\nud 2\nudsrc 0 rootconst 0 0\n"
                                 "udsrc 1 rootconst 0 1\nsrv 0 buf table 1 64\nuav 0 table 1 32\nnative " +
                                 std::to_string(native_compute_output_revision) + "\n";
    if (!accepted || *accepted != expected || reason != "unset") {
        std::printf("FAIL accepted program: manifest %s, reason \"%s\"\n", accepted ? accepted->c_str() : "(none)",
                    reason.c_str());
        ++failures;
    }

    using K = ComputeViewKind;
    auto root_uav = base();
    root_uav.bindings[1] = view(K::root_buffer_uav, 0, 2);
    const auto root_manifest = format_compute_runtime_manifest(root_uav);
    if (!root_manifest || root_manifest->find("\nuav 0 root 2\n") == std::string::npos) {
        std::puts("FAIL root UAV manifest");
        ++failures;
    }
    const struct {
        const char *expected;
        std::function<void(NativeComputeShader &)> change;
    } cases[] = {
        {"group size has a zero dimension", [](auto &p) { p.group[2] = 0; }},
        {"root constants above root parameter 15", [](auto &p) { p.constants[0].root_parameter = 16; }},
        {"more than 8 root constants in one root parameter", [](auto &p) { p.constants[0].count = 9; }},
        {"more than 32 user data words", [](auto &p) {
             p.constants.assign(4, {0, 0, 8});
             p.bindings[0].kind = K::raw_vector_srv;
             p.stride_sources = {{0, false}};
         }},
        {"resource heap view", [](auto &p) { p.bindings.push_back(view(K::heap_buffer_srv, 1, compute_resource_heap)); }},
        {"sampler heap", [](auto &p) { p.bindings.push_back(view(K::heap_sampler, 1, compute_sampler_heap)); }},
        {"view above root parameter 15", [](auto &p) { p.bindings[1].root_parameter = 16; }},
        {"SRV registers not contiguous", [](auto &p) { p.bindings[0].shader_register = 1; }},
        {"UAV registers not contiguous", [](auto &p) { p.bindings[1].shader_register = 1; }},
        {"UAV kind root_buffer_uav", [](auto &p) { p.bindings[1].kind = K::root_buffer_uav; }},
        {"UAV kind root_buffer_uav array", [](auto &p) {
             p.bindings[1] = view(K::root_buffer_uav, 0);
             p.bindings[1].array_count = 2;
         }},
        {"UAV kind root_buffer_uav", [](auto &p) {
             p.bindings[1] = view(K::root_buffer_uav, 0);
             p.bindings[1].scalar_table = ComputeViewBinding::ScalarTable::srv;
         }},
        {"SRV kind root_buffer_srv", [](auto &p) {  // non-zero byte offset (base binding has offset 64)
             p.bindings[0].kind = K::root_buffer_srv;
         }},
        {"SRV kind root_buffer_srv array", [](auto &p) {
             p.bindings[0].kind = K::root_buffer_srv;
             p.bindings[0].byte_offset = 0;
             p.bindings[0].array_count = 2;
         }},
        {"SRV kind root_buffer_srv", [](auto &p) {  // identity_dst_sel has no root-descriptor line
             p.bindings[0].kind = K::root_buffer_srv;
             p.bindings[0].byte_offset = 0;
             p.bindings[0].requires_identity_dst_sel = true;
         }},
        {"SRV kind root_buffer_srv", [](auto &p) {  // a root CBV has no line (declared in the root signature)
             p.bindings[0].kind = K::root_buffer_srv;
             p.bindings[0].byte_offset = 0;
             p.bindings[0].scalar_table = ComputeViewBinding::ScalarTable::declared_cbv;
         }},
        {"SRV kind root_buffer_srv", [](auto &p) {  // a root CBV has no line (reflected from the guest stage)
             p.bindings[0].kind = K::root_buffer_srv;
             p.bindings[0].byte_offset = 0;
             p.bindings[0].scalar_table = ComputeViewBinding::ScalarTable::reflected_cbv;
         }},
        {"stride words from a view that is not one raw vector SRV", [](auto &p) {
             p.bindings[0].kind = K::root_buffer_srv;
             p.bindings[0].byte_offset = 0;
             p.stride_sources = {{0, false}};
         }},
        {"SRV kind texture_srv cube", [](auto &p) {
             p.bindings[0].kind = K::texture_srv;
             p.bindings[0].image_dimension = 3;
         }},
        {"SRV kind texture_srv 2d array", [](auto &p) {
             p.bindings[0].kind = K::texture_srv;
             p.bindings[0].array_count = 4;
         }},
        {"SRV kind d16_sample_srv cube", [](auto &p) {
             p.bindings[0].kind = K::d16_sample_srv;
             p.bindings[0].image_dimension = 3;
         }},
        {"SRV kind d16_sample_srv 2d array", [](auto &p) {
             p.bindings[0].kind = K::d16_sample_srv;
             p.bindings[0].array_count = 4;
         }},
        {"SRV kind typed_buffer_srv", [](auto &p) {  // wider than four 32-bit components
             p.bindings[0].kind = K::typed_buffer_srv;
             p.bindings[0].required_bytes = 20;
         }},
        {"SRV kind typed_buffer_srv", [](auto &p) {  // not whole 32-bit components
             p.bindings[0].kind = K::typed_buffer_srv;
             p.bindings[0].required_bytes = 6;
         }},
        {"SRV kind cube_comparison_srv cube", [](auto &p) {
             p.bindings[0].kind = K::cube_comparison_srv;
             p.bindings[0].image_dimension = 3;
         }},
        {"SRV kind comparison_texture_srv cube", [](auto &p) {
             p.bindings[0].kind = K::comparison_texture_srv;
             p.bindings[0].image_dimension = 3;
         }},
        {"SRV kind comparison_texture_srv 1d", [](auto &p) {
             // The translator refuses a compare op unless the dimension is 1, 3 or 5, and 3 is the
             // cube kind, so a 1D comparison never reaches the publisher.
             p.bindings[0].kind = K::comparison_texture_srv;
             p.bindings[0].image_dimension = 0;
         }},
        {"SRV kind comparison_texture_srv 3d", [](auto &p) {
             // Likewise a 3D comparison: only 2D and 2D-array comparisons are published.
             p.bindings[0].kind = K::comparison_texture_srv;
             p.bindings[0].image_dimension = 2;
         }},
        {"SRV kind comparison_texture_srv 2d array", [](auto &p) {
             p.bindings[0].kind = K::comparison_texture_srv;
             p.bindings[0].array_count = 4;
         }},
        {"SRV kind cube_sample_srv cube array", [](auto &p) {
             p.bindings[0].kind = K::cube_sample_srv;
             p.bindings[0].image_dimension = 3;
             p.bindings[0].array_count = 2;
         }},
        {"SRV kind cube_sample_srv 2d", [](auto &p) {
             p.bindings[0].kind = K::cube_sample_srv;
             p.bindings[0].image_dimension = 1;
         }},
        {"UAV kind typed_buffer_uav", [](auto &p) {  // a store wider than the four components a line carries
             p.bindings[1].kind = K::typed_buffer_uav;
             p.bindings[1].required_bytes = 20;
         }},
        {"UAV kind indexed_atomic_uav array", [](auto &p) {
             p.bindings[1].kind = K::indexed_atomic_uav;
             p.bindings[1].array_count = 2;
         }},
        {"UAV kind indexed_atomic_uav", [](auto &p) {
             p.bindings[1].kind = K::indexed_atomic_uav;
             p.bindings[1].required_bytes = 8;
         }},
        {"UAV kind packed_d16_x_uav", [](auto &p) {
             p.bindings[1].kind = K::packed_d16_x_uav;
             p.bindings[1].required_bytes = 4;
         }},
        {"UAV kind texture_uav cube", [](auto &p) {
             p.bindings[1].kind = K::texture_uav;
             p.bindings[1].image_dimension = 3;
         }},
        {"more than 32 SRVs", [](auto &p) {
             for (unsigned r = 1; r < 33; ++r)
                 p.bindings.push_back(view(K::buffer_srv, r, 1, 64 + 32 * r));
         }},
        {"more than 16 UAVs", [](auto &p) {
             for (unsigned r = 1; r < 17; ++r)
                 p.bindings.push_back(view(K::raw_buffer_uav, r, 2, 32 * r));
         }},
        {"root signature exceeds 64 DWORDs", [](auto &p) {
             p.constants = {{0, 0, 8}, {1, 8, 8}, {2, 16, 8}, {3, 24, 8}};
             p.bindings[1].kind = K::indexed_atomic_uav;
             p.bindings[1].required_bytes = 4;
             for (unsigned r = 1; r < 16; ++r) {
                 auto u = view(K::indexed_atomic_uav, r, 2, 32 * r);
                 u.required_bytes = 4;
                 p.bindings.push_back(u);
             }
         }},
        {"stride words from a view that is not one raw vector SRV", [](auto &p) { p.stride_sources = {{0, false}}; }},
        {"image field words from a view that is not one 2D texture SRV", [](auto &p) { p.image_fields = {{0, 0}}; }},
        {"image field words from a view that is not one 2D texture SRV", [](auto &p) {  // 1D
             p.bindings[0].kind = K::texture_srv;
             p.bindings[0].image_dimension = 0;
             p.image_fields = {{0, 1}};
         }},
        {"image field words from a view that is not one 2D texture SRV", [](auto &p) {  // 2D array dimension
             p.bindings[0].kind = K::texture_srv;
             p.bindings[0].image_dimension = 5;
             p.image_fields = {{0, 0}};
         }},
        {"image field words from a view that is not one 2D texture SRV", [](auto &p) {  // no such SRV
             p.bindings[0].kind = K::texture_srv;
             p.bindings[0].image_dimension = 1;
             p.image_fields = {{1, 0}};
         }},
        {"image field words from a view that is not one 2D texture SRV", [](auto &p) {  // unknown field
             p.bindings[0].kind = K::texture_srv;
             p.bindings[0].image_dimension = 1;
             p.image_fields = {{0, 2}};
         }},
        {"more than 32 user data words", [](auto &p) {
             p.constants.assign(3, {0, 0, 8});
             p.bindings[0].kind = K::texture_srv;
             p.bindings[0].image_dimension = 1;
             p.image_fields.assign(9, {0, 0});
         }},
        {"heap token view without heap token words", [](auto &p) {
             p.bindings.push_back(view(K::heap_token_srv, 1, compute_heap_token));
         }},
        {"heap token view with another root parameter", [](auto &p) {
             p.heap_token_word_count = 5;
             p.bindings.push_back(view(K::heap_token_srv, 1, 1));
         }},
        {"heap token view with another root parameter", [](auto &p) {
             p.bindings.push_back(view(K::buffer_srv, 1, compute_heap_token));
         }},
        {"heap token words without the three heap token views", [](auto &p) {
             p.heap_token_word_count = 5;
             p.bindings.push_back(view(K::heap_token_srv, 1, compute_heap_token));
         }},
        {"SRV registers not contiguous", [](auto &p) {
             p.heap_token_word_count = 5;
             p.bindings.push_back(view(K::heap_token_srv, 2, compute_heap_token));
         }},
        {"more than 32 user data words", [](auto &p) {
             p.constants.assign(3, {0, 0, 8});
             p.stride_sources = {};
             p.heap_token_word_count = 5;
             p.constants.push_back({0, 0, 4});
             p.bindings.push_back(view(K::heap_token_srv, 1, compute_heap_token));
             p.bindings.push_back(view(K::heap_token_dims_srv, 2, compute_heap_token));
             p.bindings.push_back(view(K::heap_token_miss_uav, 1, compute_heap_token));
         }},
        {"heap token words are five, or seven with a token buffer", [](auto &p) {
             p.heap_token_word_count = 6;
             p.bindings.push_back(view(K::heap_token_srv, 1, compute_heap_token));
             p.bindings.push_back(view(K::heap_token_dims_srv, 2, compute_heap_token));
             p.bindings.push_back(view(K::heap_token_miss_uav, 1, compute_heap_token));
         }},
    };
    for (const auto &c : cases) {
        auto program = base();
        c.change(program);
        reason.clear();
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const bool ok = !manifest && reason == c.expected;
        std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", c.expected, ok ? "" : " | got: ",
                    ok ? "" : manifest ? "a manifest" : reason.c_str());
        failures += !ok;
    }
    // Texture bindings are published under the dimension names the runtime's reader takes. A cube sample names
    // `texcubearr`: the program declares a TextureCubeArray (`texcube` stays the draw route's TextureCube).
    // A comparison texture shares the plain texture's 2D/2D-array line: the sampler line below carries the
    // comparison. A 1D or 3D comparison never reaches the publisher (the translator refuses compare ops
    // outside dimensions 1, 3 and 5, and 3 is the cube kind), so those stay refused above.
    // A D16 sample SRV publishes the same line as a texture SRV: the runtime binds the view the same way, and the
    // translator packs the sampled f32 channels into f16 halves.
    const struct {
        unsigned binding;
        K kind;
        unsigned image_dimension;
        const char *line;
    } published[] = {
        {0, K::texture_srv, 0, "srv 0 tex1d table 1 64\n"},
        {0, K::texture_srv, 1, "srv 0 tex2d table 1 64\n"},
        {0, K::texture_srv, 2, "srv 0 tex3d table 1 64\n"},
        {0, K::texture_srv, 5, "srv 0 tex2da table 1 64\n"},
        {0, K::comparison_texture_srv, 1, "srv 0 tex2d table 1 64\n"},
        {0, K::comparison_texture_srv, 5, "srv 0 tex2da table 1 64\n"},
        {0, K::cube_sample_srv, 3, "srv 0 texcubearr table 1 64\n"},
        {1, K::texture_uav, 0, "uav 0 tex1d float table 1 32 channels 4\n"},
        {1, K::texture_uav, 1, "uav 0 tex2d float table 1 32 channels 4\n"},
        {1, K::texture_uav, 2, "uav 0 tex3d float table 1 32 channels 4\n"},
        {1, K::texture_uav, 5, "uav 0 tex2da float table 1 32 channels 4\n"},
        {0, K::d16_sample_srv, 0, "srv 0 tex1d table 1 64\n"},
        {0, K::d16_sample_srv, 1, "srv 0 tex2d table 1 64\n"},
        {0, K::d16_sample_srv, 2, "srv 0 tex3d table 1 64\n"},
        {0, K::d16_sample_srv, 5, "srv 0 tex2da table 1 64\n"},
    };
    for (const auto &c : published) {
        auto program = base();
        auto &binding = program.bindings[c.binding];
        binding.kind = c.kind;
        binding.image_dimension = c.image_dimension;
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const char *buffer_line = c.binding == 0 ? "srv 0 buf table 1 64\n" : "uav 0 table 1 32\n";
        std::string wanted = expected;
        wanted.replace(wanted.find(buffer_line), std::strlen(buffer_line), c.line);
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes %s", ok ? "ok  " : "FAIL", c.line);
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // An indexed atomic UAV is published only as a single 4-byte view.
    {
        auto program = base();
        program.bindings[1].kind = K::indexed_atomic_uav;
        program.bindings[1].required_bytes = 4;
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        std::string wanted = expected;
        wanted.replace(wanted.find("uav 0 table 1 32\n"), std::strlen("uav 0 table 1 32\n"),
                       "uav 0 atomic table 1 32\n");
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes uav 0 atomic table 1 32\n", ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    {
        auto program = base();
        program.bindings[1].kind = K::packed_d16_x_uav;
        program.bindings[1].required_bytes = 2;
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const char *line = "uav 0 packed_d16_x table 1 32\n";
        std::string wanted = expected;
        wanted.replace(wanted.find("uav 0 table 1 32\n"), std::strlen("uav 0 table 1 32\n"), line);
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes %s", ok ? "ok  " : "FAIL", line);
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // The views and words of GPU-selected heap textures are published by name, in register order with the other views.
    {
        auto program = base();
        program.heap_token_word_count = 5;
        program.bindings.push_back(view(K::heap_token_srv, 1, compute_heap_token));
        program.bindings.push_back(view(K::heap_token_dims_srv, 2, compute_heap_token));
        program.bindings.push_back(view(K::heap_token_miss_uav, 1, compute_heap_token));
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const std::string wanted = "x2w-manifest 2\nstage cs\ngroup 8 4 1\nud 7\nudsrc 0 rootconst 0 0\n"
                                   "udsrc 1 rootconst 0 1\nudsrc 2 heaptok base1d\nudsrc 3 heaptok base2d\n"
                                   "udsrc 4 heaptok base2da\nudsrc 5 heaptok count\nudsrc 6 heaptok null\n"
                                   "srv 0 buf table 1 64\nsrv 1 heaptok\nsrv 2 heaptokdims\nuav 0 table 1 32\n"
                                   "uav 1 heaptokmiss\nnative " + std::to_string(native_compute_output_revision) + "\n";
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes the heap token views and words\n", ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // A program with a token buffer has seven words: baseraw and nullraw follow the five of the textures.
    {
        auto program = base();
        program.heap_token_word_count = 7;
        program.bindings.push_back(view(K::heap_token_srv, 1, compute_heap_token));
        program.bindings.push_back(view(K::heap_token_dims_srv, 2, compute_heap_token));
        program.bindings.push_back(view(K::heap_token_miss_uav, 1, compute_heap_token));
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const std::string wanted = "x2w-manifest 2\nstage cs\ngroup 8 4 1\nud 9\nudsrc 0 rootconst 0 0\n"
                                   "udsrc 1 rootconst 0 1\nudsrc 2 heaptok base1d\nudsrc 3 heaptok base2d\n"
                                   "udsrc 4 heaptok base2da\nudsrc 5 heaptok count\nudsrc 6 heaptok null\n"
                                   "udsrc 7 heaptok baseraw\nudsrc 8 heaptok nullraw\n"
                                   "srv 0 buf table 1 64\nsrv 1 heaptok\nsrv 2 heaptokdims\nuav 0 table 1 32\n"
                                   "uav 1 heaptokmiss\nnative " + std::to_string(native_compute_output_revision) + "\n";
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes the seven heap token words of a token buffer\n", ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // Image field words follow the root constants: `udsrc N imgwidth S` and `udsrc N imgbase S`, S the SRV index.
    {
        auto program = base();
        program.bindings[0].kind = K::texture_srv;
        program.bindings[0].image_dimension = 1;
        program.image_fields = {{0, 0}, {0, 1}};
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const std::string wanted = "x2w-manifest 2\nstage cs\ngroup 8 4 1\nud 4\nudsrc 0 rootconst 0 0\n"
                                   "udsrc 1 rootconst 0 1\nudsrc 2 imgwidth 0\nudsrc 3 imgbase 0\n"
                                   "srv 0 tex2d table 1 64\nuav 0 table 1 32\nnative " +
                                   std::to_string(native_compute_output_revision) + "\n";
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes udsrc imgwidth and imgbase\n", ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // A root buffer SRV is published only at byte offset 0, as one view, without identity_dst_sel, and only
    // for a root SRV: `scalar_table` `unknown` (no root signature seen) and `srv` both publish, while a root
    // CBV (`declared_cbv`/`reflected_cbv`) stays refused.
    {
        auto program = base();
        program.bindings[0].kind = K::root_buffer_srv;
        program.bindings[0].byte_offset = 0;
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const char *line = "srv 0 buf root 1\n";
        std::string wanted = expected;
        wanted.replace(wanted.find("srv 0 buf table 1 64\n"), std::strlen("srv 0 buf table 1 64\n"), line);
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes %s", ok ? "ok  " : "FAIL", line);
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // Samplers are published in register order. A comparison sampler is smpc even when it also carries
    // LOD limits, never smpl and never smp.
    {
        auto program = base();
        program.samplers.push_back({{0x10, 0xfff000, 0x4000000, 0}, false, false});
        program.samplers.push_back({{0x11, 0, 0x4000000, 0}, true, false});
        program.samplers.push_back({{0x8001012, 0, 0, 0}, true, true});
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        std::string wanted = expected;
        wanted.replace(wanted.find("native "), 0,
                       "smp 0 00000010 00fff000 04000000 00000000\n"
                       "smpl 1 00000011 00000000 04000000 00000000\n"
                       "smpc 2 08001012 00000000 00000000 00000000\n");
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes smp 0, smpl 1, smpc 2 in order\n", ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    {
        auto program = base();
        program.bindings[0].kind = K::root_buffer_srv;
        program.bindings[0].byte_offset = 0;
        program.bindings[0].scalar_table = ComputeViewBinding::ScalarTable::srv;
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const char *line = "srv 0 buf root 1\n";
        std::string wanted = expected;
        wanted.replace(wanted.find("srv 0 buf table 1 64\n"), std::strlen("srv 0 buf table 1 64\n"), line);
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes root SRV %s", ok ? "ok  " : "FAIL", line);
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    {
        auto program = base();
        program.samplers.push_back({{0x8001012, 0, 0, 0}, false, true});
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        std::string wanted = expected;
        wanted.replace(wanted.find("native "), 0, "smpc 0 08001012 00000000 00000000 00000000\n");
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes smpc 0\n", ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // A D16 sample SRV and a comparison sampler publish together: the view line is the plain texture's
    // 2D line and the sampler line is smpc, with neither refusing the other.
    {
        auto program = base();
        program.bindings[0].kind = K::d16_sample_srv;
        program.bindings[0].image_dimension = 1;
        program.samplers.push_back({{0x8001012, 0, 0, 0}, false, true});
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        std::string wanted = expected;
        wanted.replace(wanted.find("srv 0 buf table 1 64\n"), std::strlen("srv 0 buf table 1 64\n"),
                       "srv 0 tex2d table 1 64\n");
        wanted.replace(wanted.find("native "), 0, "smpc 0 08001012 00000000 00000000 00000000\n");
        const bool ok = manifest && *manifest == wanted && reason == "unset";
        std::printf("%s publishes d16 srv 0 tex2d with smpc 0\n", ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    // 64-DWORD root-signature boundary: 31 entry DWORDs + 1 view-table DWORD + 16 indexed atomic UAVs
    // (32 DWORDs) = 64 DWORDs publishes, while 32 entry DWORDs (65 DWORDs) is refused above.
    {
        auto program = base();
        program.constants = {{0, 0, 8}, {1, 8, 8}, {2, 16, 8}, {3, 24, 7}};
        program.bindings[1].kind = K::indexed_atomic_uav;
        program.bindings[1].required_bytes = 4;
        for (unsigned r = 1; r < 16; ++r) {
            auto u = view(K::indexed_atomic_uav, r, 2, 32 * r);
            u.required_bytes = 4;
            program.bindings.push_back(u);
        }
        reason = "unset";
        const auto manifest = format_compute_runtime_manifest(program, &reason);
        const bool ok = manifest && manifest->find("ud 31\n") != std::string::npos &&
                        manifest->find("uav 15 atomic table 2 480\n") != std::string::npos && reason == "unset";
        std::printf("%s publishes 64-DWORD root signature (31 entry + 1 view table + 16 atomic UAVs)\n",
                    ok ? "ok  " : "FAIL");
        if (!ok)
            std::printf(" | got: %s\n", manifest ? manifest->c_str() : reason.c_str());
        failures += !ok;
    }
    std::printf("%d of %zu manifest reasons wrong\n", failures, std::size(cases) + std::size(published) + 12);
    return failures ? 1 : 0;
}
