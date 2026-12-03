#include "direct_compute_cache.h"
#include <iostream>

using namespace x2w;
using native_frontend_cache::decode;
using native_frontend_cache::encode;

static void check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

static bool refuses(std::string_view bytes) {
    try { decode(bytes); }
    catch (const std::runtime_error &) { return true; }
    return false;
}

int main() {
    try {
        NativeComputeShader shader{};
        shader.pixel_heap_spans = {{4, 17, 5, 1024}, {60, 63, 1, 1038}};
        shader.mesh_heap_reads = {{2, 3, 1023, 4, 6}};
        shader.mesh_texture_heap_slot_map = true;
        shader.mesh_texture_heap_d16 = true;
        shader.pixel_texture_heap_slot_map = true;
        shader.pixel_quad_coverage_branch = true;
        shader.pixel_descriptor_word_tables = {2, 5};
        shader.pixel_descriptor_records = {{2, 32}, {5, 160}};
        shader.mesh_heap_tokens = MeshHeapTokens{5, 6, 7, 8};
        shader.inputs = {{"TEXCOORD", 3, 6, 1, 2, 9, 3, 1, 2},
                         {"SV_Barycentrics", 1, ~0u, 0, 3, 9, 7, 28, 4}};
        shader.outputs = {{"SV_Target", 2, ~0u, 1, 3, 5, 7, 16, 1}};
        shader.constants = {{4, 28, 8}};
        shader.stride_sources = {{3, false}, {9, true}};
        shader.image_fields = {{4, 0}, {6, 1}};
        shader.heap_token_word_count = 7;
        shader.hlsl = "fixture HLSL\n";
        shader.dxil_ir = "fixture DXIL IR\n";
        shader.bindings = {{ComputeViewKind::cube_sample_srv, 3, 80, 5, 32, 4, 2, 3,
                            ComputeViewBinding::ScalarTable::srv, true, true},
                           {ComputeViewKind::d16_load_srv, 1, 32, 6, 0, 1, 0, 1}};
        shader.samplers = {{{17, 29, 61, 85}, true, true}};
        shader.sampler_heap = true;
        shader.instruction_count = 73;
        shader.group = {32, 7, 2};
        shader.vertex_fetch = true;
        shader.pixel_writes = {15, 2, 13, 4, 11, 6, 9, 8};

        const auto payload = encode(shader);
        check(decode(payload) == shader, "populated frontend shader changed on round trip");
        check(refuses(std::string_view(payload).substr(0, payload.size() - 1)), "accepted truncated payload");
        check(refuses(payload + 'x'), "accepted trailing payload data");

        auto different = shader;
        different.mesh_heap_tokens.reset();
        check(!(different == shader), "comparison ignored absent mesh heap tokens");
        check(decode(encode(different)) == different, "absent mesh heap tokens changed on round trip");
        different = shader;
        different.pixel_descriptor_records.back().second += 32;
        check(!(different == shader), "comparison ignored a pixel descriptor record");
        different = shader;
        different.bindings[0].dynamic_scalar_load = false;
        check(!(different == shader), "comparison ignored a dynamic scalar load binding");
        check(decode(encode(different)) == different, "a fixed-offset binding changed on round trip");
        different = shader;
        different.hlsl.clear();
        check(!(different == shader), "comparison ignored HLSL");
        check(decode(encode(different)) == different, "empty HLSL changed on round trip");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
