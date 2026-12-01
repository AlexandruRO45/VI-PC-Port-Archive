#include "startup_indirect_mesh.hlsl"

ByteAddressBuffer slots : register(t0, space1);
cbuffer Entry : register(b0) {
    uint2 gates;
};

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void texture_mesh(out vertices Vertex verts[3], out indices uint3 triangles[1]) {
    // Guest slot four is record five. Its physical descriptor is assigned by the runtime.
    uint address = (gates.y - 24) << 4;
#ifdef X2W_TEST_READ_METADATA
    uint index = slots.Load(address + 4);
#else
    uint index = slots.Load(address);
#endif
    Texture1D<float4> texture = ResourceDescriptorHeap[index];
    emit_triangle(texture.Load(int2(0, 0)).r > 0 ? 1 : 0, verts, triangles);
}

struct TextureOutput {
    float4 first : SV_Target0;
    float4 second : SV_Target1;
    float4 third : SV_Target2;
};

TextureOutput texture_pixel(Vertex input) {
    if (input.position.x >= 2) discard;
    TextureOutput output;
    output.first = output.second = output.third =
        input.side ? float4(1, 0, 0, 1) : float4(0, 1, 0, 1);
    return output;
}
