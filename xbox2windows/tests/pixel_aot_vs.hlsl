// PIXEL_FLAT_ATTR builds the variant with the flat p0 input, for the v_interp_mov_f32 draw.
// Every other pipeline keeps the two-field vertex output, so SV_Position stays on the same
// hardware register as the pixel stages expect (Fixes #3693).
#ifdef PIXEL_FLAT_ATTR
struct Vertex { float4 uv : TEXCOORD0; nointerpolation float4 flat : TEXCOORD1; float4 position : SV_Position; };
#else
struct Vertex { float4 uv : TEXCOORD0; float4 position : SV_Position; };
#endif
// PIXEL_MIP_LINEAR builds the variant that blends neighboring mips, for MinLod filter checks.
#ifdef PIXEL_MIP_LINEAR
#define PIXEL_FILTER "FILTER_MIN_MAG_POINT_MIP_LINEAR"
#else
#define PIXEL_FILTER "FILTER_MIN_MAG_MIP_POINT"
#endif
[RootSignature("DescriptorTable(SRV(t0,numDescriptors=2),visibility=SHADER_VISIBILITY_PIXEL),CBV(b0,visibility=SHADER_VISIBILITY_PIXEL),"
               "CBV(b1,visibility=SHADER_VISIBILITY_PIXEL),CBV(b2,visibility=SHADER_VISIBILITY_PIXEL),StaticSampler(s0,filter=" PIXEL_FILTER ","
               "addressU=TEXTURE_ADDRESS_CLAMP,addressV=TEXTURE_ADDRESS_CLAMP,addressW=TEXTURE_ADDRESS_CLAMP)")]
Vertex main(uint id : SV_VertexID)
{
    Vertex v;
    const bool partial = id >= 3;
    const uint corner = partial ? id - 3 : id;
    float2 xy = float2((corner << 1) & 2, corner & 2) * (partial ? 7.75f / 16.0f : 1.0f);
    v.uv = float4(xy, 0.25f + 0.5f * xy.x, 1.0f - xy.y);
#ifdef PIXEL_FLAT_ATTR
    // Flat p0 input. Keep in sync with INTERP_MOV_VALUES in tests/pixel_aot_check.py.
    v.flat = float4(0.125f, -0.25f, 2.0f, 4.0f);
#endif
    v.position = float4(xy * float2(2,-2) + float2(-1,1), 0, 1);
    return v;
}
