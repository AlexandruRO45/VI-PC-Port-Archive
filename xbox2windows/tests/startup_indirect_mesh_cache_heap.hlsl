// Desktop pixel stage of the slot 86 heap-buffer window fixture (ps_6_6). It reads typed buffer SRVs from the
// resource heap at slot 4 and at 4 + min(gates.y - 28, 1) = 5, the bounded form mesh86_cache.py accepts for
// the window 4+2. startup_indirect_draw_indexed.cpp names the colour each heap layout produces.
cbuffer Entry : register(b0) {
    uint2 gates;
};

struct PixelInput {
    float4 position : SV_Position;
    nointerpolation uint side : SIDE;
};

struct PixelOutput {
    float4 first : SV_Target0;
    float4 second : SV_Target1;
    float4 third : SV_Target2;
};

PixelOutput main(PixelInput input) {
    if (any(gates != uint2(17, 29)) || input.side != 0 || input.position.x >= 2)
        discard;
    Buffer<float4> fixed_slot = ResourceDescriptorHeap[4];
    Buffer<float4> selected = ResourceDescriptorHeap[4 + min(gates.y - 28, 1u)];
    const float4 a = fixed_slot[0];
    const float4 b = selected[0];
    PixelOutput output;
    output.first = output.second = output.third = float4(a.x, b.y, a.z, 1);
    return output;
}
