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
             p.stride_srvs = {0};
         }},
        {"resource heap view", [](auto &p) { p.bindings.push_back(view(K::heap_buffer_srv, 1, compute_resource_heap)); }},
        {"sampler heap", [](auto &p) { p.bindings.push_back(view(K::heap_sampler, 1, compute_sampler_heap)); }},
        {"view above root parameter 15", [](auto &p) { p.bindings[1].root_parameter = 16; }},
        {"SRV registers not contiguous", [](auto &p) { p.bindings[0].shader_register = 1; }},
        {"UAV registers not contiguous", [](auto &p) { p.bindings[1].shader_register = 1; }},
        {"SRV kind root_buffer_srv", [](auto &p) { p.bindings[0].kind = K::root_buffer_srv; }},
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
        {"comparison sampler", [](auto &p) {
             p.bindings[0].kind = K::d16_sample_srv;
             p.samplers.push_back({{0, 0, 0, 0}, true, true});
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
        {"more than 8 UAVs", [](auto &p) {
             for (unsigned r = 1; r < 9; ++r)
                 p.bindings.push_back(view(K::raw_buffer_uav, r, 2, 32 * r));
         }},
        {"comparison sampler", [](auto &p) { p.samplers.push_back({{0, 0, 0, 0}, true, true}); }},
        {"stride words from a view that is not one raw vector SRV", [](auto &p) { p.stride_srvs = {0}; }},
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
    std::printf("%d of %zu manifest reasons wrong\n", failures, std::size(cases) + std::size(published) + 3);
    return failures ? 1 : 0;
}
