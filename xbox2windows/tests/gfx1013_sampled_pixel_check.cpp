// Unit and mutation tests for x2w::translate_gfx1013_sampled_pixel
// (src/gfx1013_sampled_pixel.cpp, Refs #1149).
//
// The check calls translate_gfx1013_sampled_pixel() directly on
// synthetic programs built with the helpers below, following the
// packet() program in tests/native_sampled_pixel_gpu.cpp. No GPU,
// no device, no dxc.exe and no Windows header is needed: the check
// is portable C++17 and links only src/gfx1013_sampled_pixel.cpp.
//
// Usage: gfx1013_sampled_pixel_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead
// of passing silently. A valid case pins the exact hlsl and
// bindings strings; a refusal case pins the exact
// std::runtime_error substring, "<reason> at pixel byte <addr>".
//
// Word layout (see PixelProgram in src/gfx1013_sampled_pixel.cpp):
// - Entry scalars are s8/s9 (descriptor tables 0/1) and s10
//   (primitive mask); s8/s9 are copied to s20/s21 with s21 = 0
//   so s_load_dwordx4/x16 can load descriptors from table 0.
// - s_load_dwordx4 (0xf408), x16 (0xf410) and x2 (0xf424) take
//   base = (op & 63) * 2, dst = (op >> 6) & 127 and a second word
//   0xfa000000 | byte offset; x4/x16 load descriptor words,
//   x2 loads two uints from a ByteAddressBuffer descriptor.
// - s_mov_b32 is 0xbe800300 | dst << 16 | src, s_mov_b64 is
//   0xbe800400 | dst << 16 | src (a 255 source reads the trailing
//   literal dword), s_movk_i32 is 0xb0000000 | dst << 16 | imm,
//   s_bfm_b32/b64 are 0x92000000/0x92800000 | dst << 16 |
//   src1 << 8 | src0. m0 is s124; writing it from s10 (the
//   primitive mask) enables interpolation.
// - v_interp_p1/p2 is 0xc8000000 | d << 18 | phase << 16 |
//   component << 8 | phase; phase 0 records the component for
//   VGPR d, phase 1 emits "param0.<xyzw[component]>".
// - image_sample_lz is 0xf0800008 (implicit Sample) or
//   0xf09c0008 (explicit SampleLevel) | mask << 8, with a second
//   word addr | dst << 8 | (tex / 4) << 16 | (sampler / 4) << 21.
//   The sampler is four SGPRs; word 2 holds the s6.8 bias in
//   bits 0-13 and the mip filter in bits 26-27.
// - VOP3 FMA is 0xd54b0000 | dst with a second word
//   src0 | src1 << 9 | src2 << 18 (a 255 source reads the
//   trailing literal dword); v_pk_fmac_f16 is 0xcc214000 (low
//   half) / 0xcc224000 (high half) | dst with a second word
//   0x82000000 | src1 << 9 | src0, the 0x82000000 being the
//   negated-zero half addend. VOP2 op 3 is add, 5 is sub and 43
//   is mad, as (op << 25) | dst << 17 | src1 << 9 | src0.
// - MRT0 export is 0xf800040f, MRT1 export is 0xf8001c13, each
//   with a second word 0x80800000 | ... holding the VGPRs whose
//   f16 halves feed the targets; s_endpgm is 0xbf810000.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gfx1013_sampled_pixel.h"

namespace {

int g_failures = 0;

void fail(const char* name, const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", name, message.c_str());
    ++g_failures;
}

using Words = std::vector<std::uint32_t>;

constexpr std::uint32_t mov(std::uint32_t d, std::uint32_t s) {
    return 0xbe800300u | (d << 16) | s;
}
constexpr std::uint32_t mov64(std::uint32_t d, std::uint32_t s) {
    return 0xbe800400u | (d << 16) | s;
}
constexpr std::uint32_t movk(std::uint32_t d, std::uint32_t imm) {
    return 0xb0000000u | (d << 16) | (imm & 0xffffu);
}
constexpr std::uint32_t bfm32(std::uint32_t d, std::uint32_t a, std::uint32_t b) {
    return 0x92000000u | (d << 16) | (b << 8) | a;
}
constexpr std::uint32_t bfm64(std::uint32_t d, std::uint32_t a, std::uint32_t b) {
    return 0x92800000u | (d << 16) | (b << 8) | a;
}
constexpr std::uint32_t vop2(std::uint32_t op, std::uint32_t d, std::uint32_t a,
                             std::uint32_t b) {
    return (op << 25) | (d << 17) | (b << 9) | a;
}
constexpr std::uint32_t sample_op(std::uint32_t mask, bool implicit) {
    return (implicit ? 0xf0800008u : 0xf09c0008u) | (mask << 8);
}
constexpr std::uint32_t sample_args(std::uint32_t d, std::uint32_t tex,
                                    std::uint32_t samp = 44, std::uint32_t addr = 6) {
    return addr | (d << 8) | ((tex / 4) << 16) | ((samp / 4) << 21);
}

Words interp(std::uint32_t d, std::uint32_t c) {
    return {0xc8000000u | (d << 18) | (c << 8),
            0xc8000000u | (d << 18) | (1u << 16) | (c << 8) | 1u};
}

Words mix(std::uint32_t d, std::uint32_t src, bool high) {
    return {(high ? 0xcc224000u : 0xcc214000u) | d,
            0x82000000u | ((256u + src) << 9) | (256u + 84u)};
}

void append(Words& out, const Words& in) { out.insert(out.end(), in.begin(), in.end()); }

// The packet() program from tests/native_sampled_pixel_gpu.cpp:
// descriptor loads from table 0, a buffer load, the sampler in
// s44:47, m0 = s10, interpolation of v4/v5, two VOP2 adds, two
// samples (mask 7 from tex 16, mask 1 from tex2), a VOP3 FMA
// into v84 with a shared trailing literal, four pk_fmac_f16
// mixes, and the MRT0/MRT1 exports. sampler_word2 is the
// literal for s46, i.e. sampler word 2 (bias + mip filter).
Words packet(std::uint32_t color_mask = 7, bool implicit = false,
             std::uint32_t sampler_word2 = 0, std::uint32_t tex2 = 24) {
    Words w{mov(20, 8), mov(21, 128),
            0xf4080000u | (32u << 6) | 10u, 0xfa000060u,
            0xf4100000u | (16u << 6) | 10u, 0xfa000020u,
            0xf4240000u | (12u << 6) | 16u, 0xfa000038u,
            bfm64(44, 130, 182), mov64(46, 255), sampler_word2,
            mov(124, 10)};
    append(w, interp(4, 0));
    append(w, interp(5, 1));
    w.push_back(vop2(3, 6, 12, 4));
    w.push_back(vop2(3, 7, 13, 5));
    w.push_back(sample_op(color_mask, implicit));
    w.push_back(sample_args(32, 16));
    w.push_back(sample_op(1, implicit));
    w.push_back(sample_args(12, tex2));
    w.push_back(0xd54b0000u | 84u);
    w.push_back(255u | (255u << 9) | (128u << 18));
    w.push_back(0x3f800000u);
    append(w, mix(80, 32, false));
    append(w, mix(80, 33, true));
    append(w, mix(81, 34, false));
    append(w, mix(47, 12, false));
    w.push_back(0xf800040fu);
    w.push_back(0x80800000u | (81u << 8) | 80u);
    w.push_back(0xf8001c13u);
    w.push_back(0x80808000u | 47u);
    w.push_back(0xbf810000u);
    return w;
}

const char* kBaseBindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 0 0
srv 2 tex2d table 0 64
)X2W";
const char* kBaseHlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.SampleLevel(q0,float2(p4,p5),0);
    float4 p7 = r2.SampleLevel(q0,float2(p4,p5),0);
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kBiasNeg128Bindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 67108864 0
srv 2 tex2d table 0 64
)X2W";
const char* kBiasNeg128Hlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.SampleBias(q0,float2(p4,p5),-128.0/256.0);
    float4 p7 = r2.SampleBias(q0,float2(p4,p5),-128.0/256.0);
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kBiasNegMinBindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 67108864 0
srv 2 tex2d table 0 64
)X2W";
const char* kBiasNegMinHlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.SampleBias(q0,float2(p4,p5),-4096.0/256.0);
    float4 p7 = r2.SampleBias(q0,float2(p4,p5),-4096.0/256.0);
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kBiasPos256Bindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 67108864 0
srv 2 tex2d table 0 64
)X2W";
const char* kBiasPos256Hlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.SampleBias(q0,float2(p4,p5),256.0/256.0);
    float4 p7 = r2.SampleBias(q0,float2(p4,p5),256.0/256.0);
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kBiasPosMaxBindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 67108864 0
srv 2 tex2d table 0 64
)X2W";
const char* kBiasPosMaxHlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.SampleBias(q0,float2(p4,p5),4093.0/256.0);
    float4 p7 = r2.SampleBias(q0,float2(p4,p5),4093.0/256.0);
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kImplicitMip1Bindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 67108864 0
srv 2 tex2d table 0 64
)X2W";
const char* kImplicitMip1Hlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.Sample(q0,float2(p4,p5));
    float4 p7 = r2.Sample(q0,float2(p4,p5));
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kImplicitMip2Bindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 134217728 0
srv 2 tex2d table 0 64
)X2W";
const char* kImplicitMip2Hlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.Sample(q0,float2(p4,p5));
    float4 p7 = r2.Sample(q0,float2(p4,p5));
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kInterpXyzwBindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 0 0
srv 2 tex2d table 0 64
)X2W";
const char* kInterpXyzwHlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = param0.z;
    float p5 = param0.w;
    float p6 = asfloat(p0)+p2;
    float p7 = asfloat(p1)+p3;
    float4 p8 = r1.SampleLevel(q0,float2(p6,p7),0);
    float4 p9 = r2.SampleLevel(q0,float2(p6,p7),0);
    float p10 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p11 = f32tof16(mad(p10,p8.x,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p10,p8.y,asfloat(0x80000000u)));
    uint p13 = f32tof16(mad(p10,p8.z,asfloat(0x80000000u)));
    uint p14 = f32tof16(mad(p10,p9.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p11),f16tof32(p12),f16tof32(p13));
    o.c1 = f16tof32(p14);
    return o;
}
)X2W";
const char* kReuseBindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 0 0
)X2W";
const char* kReuseHlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = asfloat(p0)+p2;
    float p5 = asfloat(p1)+p3;
    float4 p6 = r1.SampleLevel(q0,float2(p4,p5),0);
    float4 p7 = r1.SampleLevel(q0,float2(p4,p5),0);
    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));
    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));
    o.c1 = f16tof32(p12);
    return o;
}
)X2W";
const char* kVop2SubMadBindings = R"X2W(srv 0 buf table 0 96
srv 1 tex2d table 0 32
sampler 0 0 12582912 0 0
srv 2 tex2d table 0 64
)X2W";
const char* kVop2SubMadHlsl = R"X2W(ByteAddressBuffer r0 : register(t0);
Texture2D<float4> r1 : register(t1);
SamplerState q0 : register(s0);
Texture2D<float4> r2 : register(t2);
struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};
Out main(float4 param0:PARAM0){
    Out o;
    uint p0 = r0.Load(56u);
    uint p1 = r0.Load(60u);
    float p2 = param0.x;
    float p3 = param0.y;
    float p4 = param0.w;
    float p5 = p2-asfloat(p0);
    float p6 = mad(asfloat(p1),p3,p4);
    float4 p7 = r1.SampleLevel(q0,float2(p5,p6),0);
    float4 p8 = r2.SampleLevel(q0,float2(p5,p6),0);
    float p9 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));
    uint p10 = f32tof16(mad(p9,p7.x,asfloat(0x80000000u)));
    uint p11 = f32tof16(mad(p9,p7.y,asfloat(0x80000000u)));
    uint p12 = f32tof16(mad(p9,p7.z,asfloat(0x80000000u)));
    uint p13 = f32tof16(mad(p9,p8.x,asfloat(0x80000000u)));
    o.c0 = float3(f16tof32(p10),f16tof32(p11),f16tof32(p12));
    o.c1 = f16tof32(p13);
    return o;
}
)X2W";

struct Case {
    const char* name;
    Words words;
    unsigned byte_len;  // 0 means words.size() * 4.
    const char* hlsl;      // nullptr for a refusal case.
    const char* bindings;  // nullptr for a refusal case.
    const char* refusal;   // nullptr for a valid case.
};

std::vector<Case> cases() {
    std::vector<Case> all;
    // Valid paths: exact hlsl and bindings.
    all.push_back({"valid_sample_level", packet(), 0, kBaseHlsl, kBaseBindings, nullptr});
    all.push_back({"valid_sample_implicit_mip1", packet(7, true, 0x04000000u), 0,
                   kImplicitMip1Hlsl, kImplicitMip1Bindings, nullptr});
    all.push_back({"valid_sample_implicit_mip2", packet(7, true, 0x08000000u), 0,
                   kImplicitMip2Hlsl, kImplicitMip2Bindings, nullptr});
    // SampleBias, s6.8 bias in sampler word 2: -128, -4096, 4093, 256.
    // The -4096 and 4093 cases pin the bias range ends; the
    // bindings keep sampler word 2 at 0x04000000 in every case
    // because bits[2] &= ~0x3fffu dedups the bias field away.
    all.push_back({"valid_sample_bias_neg128", packet(7, true, 0x04003f80u), 0,
                   kBiasNeg128Hlsl, kBiasNeg128Bindings, nullptr});
    all.push_back({"valid_sample_bias_neg_min", packet(7, true, 0x04003000u), 0,
                   kBiasNegMinHlsl, kBiasNegMinBindings, nullptr});
    all.push_back({"valid_sample_bias_pos_max", packet(7, true, 0x04000ffdu), 0,
                   kBiasPosMaxHlsl, kBiasPosMaxBindings, nullptr});
    all.push_back({"valid_sample_bias_pos256", packet(7, true, 0x04000100u), 0,
                   kBiasPos256Hlsl, kBiasPos256Bindings, nullptr});
    all.push_back({"valid_sample_mask15", packet(15), 0, kBaseHlsl, kBaseBindings, nullptr});
    // The second sample reuses texture r1 and sampler q0, so no
    // srv 2 is declared and the bindings end after the sampler.
    all.push_back({"valid_sample_reuse", packet(7, false, 0, 16), 0,
                   kReuseHlsl, kReuseBindings, nullptr});
    {
        // Dead scalar moves that emit no HLSL: s_movk_i32 s56,
        // -1; s_bfm_b32 s54, 2, 22; s_mov_b64 s48:49 from the
        // 32-bit literal 0x12345678 (high half 0, since the
        // literal's top bit is clear); s_mov_b64 s50:51 from
        // s200 (bits 0xfffffff8, high half 0xffffffff, the
        // 193..208 sign-extension branch); s_mov_b64 s52:53
        // from s128 (bits 0, high half 0).
        Words w = packet();
        const Words extra{movk(56, 0xffffu), bfm32(54, 130, 150),
                          mov64(48, 255), 0x12345678u, mov64(50, 200),
                          mov64(52, 128)};
        w.insert(w.begin() + 11, extra.begin(), extra.end());
        all.push_back({"valid_scalar_moves", w, 0, kBaseHlsl, kBaseBindings, nullptr});
    }
    // s_prefetch, s_clause and s_waitcnt are no-ops.
    {
        Words w{0xbfa00000u, 0xbfa10000u, 0xbf8c0000u};
        append(w, packet());
        all.push_back({"valid_noop_instructions", w, 0, kBaseHlsl, kBaseBindings, nullptr});
    }
    {
        // Interpolation phase 0 + 1 for every component: v4/v5
        // keep param0.x/y, v6/v7 take param0.z/w (the VOP2 adds
        // then overwrite v6/v7, so the z/w lines are dead but
        // must still be emitted in order).
        Words w = packet();
        Words head(w.begin(), w.begin() + 12);
        Words tail(w.begin() + 16, w.end());
        append(head, interp(4, 0));
        append(head, interp(5, 1));
        append(head, interp(6, 2));
        append(head, interp(7, 3));
        append(head, tail);
        all.push_back({"valid_interp_xyzw", head, 0, kInterpXyzwHlsl, kInterpXyzwBindings,
                       nullptr});
    }
    {
        // VOP2 op 5 (sub) into v6 and op 43 (mad) into v7, whose
        // third operand is v7 itself as set by interpolation
        // (param0.w): mad(asfloat(p1), p3, p4).
        Words w = packet();
        Words head(w.begin(), w.begin() + 12);
        Words tail(w.begin() + 18, w.end());
        append(head, interp(4, 0));
        append(head, interp(5, 1));
        append(head, interp(7, 3));
        head.push_back(vop2(5, 6, 12, 4));
        head.push_back(vop2(43, 7, 13, 5));
        append(head, tail);
        all.push_back({"valid_vop2_sub_mad", head, 0, kVop2SubMadHlsl, kVop2SubMadBindings,
                       nullptr});
    }
    // Refusals: exact "<reason> at pixel byte <addr>".
    all.push_back({"refuse_truncated_instruction", {mov(20, 8), mov(21, 128)}, 6, nullptr,
                   nullptr, "truncated instruction at pixel byte 4"});
    all.push_back({"refuse_unsupported_scalar_operand", {mov(20, 209)}, 0, nullptr, nullptr,
                   "unsupported scalar operand at pixel byte 0"});
    all.push_back({"refuse_undefined_float_vgpr", packet(3), 0, nullptr, nullptr,
                   "undefined float VGPR at pixel byte 116"});
    all.push_back({"refuse_expected_float_operand", {vop2(3, 6, 8, 4)}, 0, nullptr, nullptr,
                   "expected float operand at pixel byte 0"});
    {
        Words w = packet();
        w[19] = sample_args(32, 124);
        all.push_back({"refuse_invalid_descriptor_sgpr_range", w, 0, nullptr, nullptr,
                       "invalid descriptor SGPR range at pixel byte 72"});
    }
    {
        Words w = packet();
        w[19] = sample_args(32, 0);
        all.push_back({"refuse_unresolved_descriptor_base", w, 0, nullptr, nullptr,
                       "unresolved descriptor base at pixel byte 72"});
    }
    {
        // s20 is overwritten with a constant after the x16
        // load, so the texture descriptor at s16:23 is no
        // longer eight consecutive descriptor words.
        Words w = packet();
        w.insert(w.begin() + 11, mov(20, 128));
        all.push_back({"refuse_incomplete_descriptor", w, 0, nullptr, nullptr,
                       "incomplete descriptor at pixel byte 76"});
    }
    {
        // The x2 buffer load is retargeted at s16:19, so the
        // texture at s16:23 reuses the buffer's table/offset
        // as a texture.
        Words w = packet();
        w[6] = 0xf4240000u | (12u << 6) | 8u;
        all.push_back({"refuse_conflicting_descriptor_type", w, 0, nullptr, nullptr,
                       "conflicting descriptor type at pixel byte 72"});
    }
    {
        Words w = packet();
        w[19] = sample_args(32, 16, 124);
        all.push_back({"refuse_invalid_sampler_sgpr_range", w, 0, nullptr, nullptr,
                       "invalid sampler SGPR range at pixel byte 72"});
    }
    {
        Words w = packet();
        w[19] = sample_args(32, 16, 16);
        all.push_back({"refuse_unresolved_sampler", w, 0, nullptr, nullptr,
                       "unresolved sampler at pixel byte 72"});
    }
    {
        Words w = packet();
        w[3] = 0xfb000060u;
        all.push_back({"refuse_unsupported_scalar_byte_offset", w, 0, nullptr, nullptr,
                       "unsupported scalar byte offset at pixel byte 8"});
    }
    {
        Words w = packet();
        w[7] = 0xfa000039u;
        all.push_back({"refuse_invalid_buffer_load", w, 0, nullptr, nullptr,
                       "invalid buffer load at pixel byte 24"});
    }
    {
        Words w = packet();
        w[2] = 0xf4080000u | (100u << 6) | 10u;
        all.push_back({"refuse_invalid_descriptor_load", w, 0, nullptr, nullptr,
                       "invalid descriptor load at pixel byte 8"});
    }
    {
        Words w = packet();
        w[0] = mov(20, 128);
        all.push_back({"refuse_expected_descriptor_table", w, 0, nullptr, nullptr,
                       "expected a descriptor table at pixel byte 8"});
    }
    {
        Words w = packet();
        w[18] = sample_op(0, false);
        all.push_back({"refuse_invalid_image_sample_lz", w, 0, nullptr, nullptr,
                       "invalid image_sample_lz at pixel byte 72"});
    }
    all.push_back({"refuse_unsupported_secondary_sampler_bias", packet(7, true, 0x04004000u),
                   0, nullptr, nullptr, "unsupported secondary sampler bias at pixel byte 72"});
    all.push_back({"refuse_unsupported_implicit_mip_filter", packet(7, true, 0), 0, nullptr,
                   nullptr, "unsupported implicit mip filter at pixel byte 72"});
    all.push_back({"refuse_unsupported_primary_bias_neg4097", packet(7, true, 0x04002fffu), 0,
                   nullptr, nullptr, "unsupported primary sampler bias at pixel byte 72"});
    all.push_back({"refuse_unsupported_primary_bias_pos4094", packet(7, true, 0x04000ffeu), 0,
                   nullptr, nullptr, "unsupported primary sampler bias at pixel byte 72"});
    all.push_back({"refuse_unsupported_primary_bias_nonimplicit",
                   packet(7, false, 0x04003f80u), 0, nullptr, nullptr,
                   "unsupported primary sampler bias at pixel byte 72"});
    {
        // s_bfm_b64 s44:45, 12, 32 makes sampler word 1
        // 0x00000fff, whose low LOD limit exceeds its high one.
        Words w = packet();
        w[8] = bfm64(44, 140, 160);
        all.push_back({"refuse_inverted_sampler_lod_limits", w, 0, nullptr, nullptr,
                       "inverted sampler LOD limits at pixel byte 72"});
    }
    {
        Words w = packet();
        w[19] = sample_args(254, 16);
        all.push_back({"refuse_sample_dst_overflow", w, 0, nullptr, nullptr,
                       "sample destination overflows VGPR file at pixel byte 72"});
    }
    {
        Words w = packet();
        w[35] = 0xf800040fu;
        all.push_back({"refuse_unexpected_render_target_export", w, 0, nullptr, nullptr,
                       "unexpected render target export at pixel byte 140"});
    }
    {
        Words w = packet();
        w[34] = 0x00000000u | (81u << 8) | 80u;
        all.push_back({"refuse_unsupported_compressed_export_mask", w, 0, nullptr, nullptr,
                       "unsupported compressed export mask at pixel byte 132"});
    }
    {
        // The high-half mix for v80 is retargeted at v81, so
        // MRT0's second channel has no live half.
        Words w = packet();
        w[27] = 0xcc224000u | 81u;
        all.push_back({"refuse_undefined_live_rt_channel", w, 0, nullptr, nullptr,
                       "undefined live render target channel at pixel byte 132"});
    }
    {
        Words w = packet();
        w[11] = mov(124, 8);
        all.push_back({"refuse_unsupported_m0_write", w, 0, nullptr, nullptr,
                       "unsupported m0 write at pixel byte 44"});
    }
    all.push_back({"refuse_invalid_scalar_move", {mov(20, 0)}, 0, nullptr, nullptr,
                   "invalid scalar move at pixel byte 0"});
    all.push_back({"refuse_invalid_movk_destination", {movk(102, 0)}, 0, nullptr, nullptr,
                   "invalid movk destination at pixel byte 0"});
    all.push_back({"refuse_unresolved_bfm_operands", {bfm32(20, 8, 130)}, 0, nullptr, nullptr,
                   "unresolved bfm operands at pixel byte 0"});
    all.push_back({"refuse_invalid_bfm_scalar_pair", {bfm64(45, 130, 182)}, 0, nullptr, nullptr,
                   "invalid bfm scalar pair at pixel byte 0"});
    all.push_back({"refuse_unsupported_interpolation_interface", {interp(4, 0)[0]}, 0,
                   nullptr, nullptr, "unsupported interpolation interface at pixel byte 0"});
    {
        // m0 = s10, then v_interp_p1/p2 for v0 twice: the
        // second phase 0 finds v0's interpolation already set.
        Words w{mov(124, 10)};
        append(w, interp(0, 0));
        append(w, interp(0, 0));
        all.push_back({"refuse_overwritten_ij_input", w, 0, nullptr, nullptr,
                       "overwritten IJ input at pixel byte 12"});
    }
    {
        // Phase 0 records component 0 for v4; phase 1 with
        // component 1 disagrees.
        Words w{mov(124, 10)};
        append(w, interp(4, 0));
        w.push_back(interp(4, 1)[1]);
        all.push_back({"refuse_interpolation_phase_mismatch", w, 0, nullptr, nullptr,
                       "interpolation phase mismatch at pixel byte 12"});
    }
    {
        Words w = packet();
        w[23] = w[23] | 0x10000000u;
        all.push_back({"refuse_unsupported_fma_modifiers", w, 0, nullptr, nullptr,
                       "unsupported FMA modifiers at pixel byte 88"});
    }
    {
        Words w = packet();
        w[26] = 0x02000000u | ((256u + 32u) << 9) | (256u + 84u);
        all.push_back({"refuse_expected_negated_zero_half_addend", w, 0, nullptr, nullptr,
                       "expected negated zero half addend at pixel byte 100"});
    }
    {
        Words w = packet();
        w.insert(w.begin() + 37, mov(20, 8));
        all.push_back({"refuse_instruction_after_final_export", w, 0, nullptr, nullptr,
                       "instruction after final export at pixel byte 148"});
    }
    {
        Words w = packet();
        w.resize(35);
        w.push_back(0xbf810000u);
        all.push_back({"refuse_incomplete_pixel_exports", w, 0, nullptr, nullptr,
                       "incomplete pixel exports or trailing instructions at pixel byte 140"});
    }
    {
        Words w = packet();
        w.push_back(mov(20, 8));
        all.push_back({"refuse_trailing_after_endpgm", w, 0, nullptr, nullptr,
                       "incomplete pixel exports or trailing instructions at pixel byte 148"});
    }
    all.push_back({"refuse_unsupported_sampled_pixel_instruction", {0xdeadbeefu}, 0, nullptr,
                   nullptr, "unsupported sampled pixel instruction at pixel byte 0"});
    {
        Words w = packet();
        w.resize(37);
        all.push_back({"refuse_missing_endpgm", w, 0, nullptr, nullptr,
                       "missing endpgm at pixel byte 140"});
    }
    all.push_back({"refuse_invalid_scalar_pair_destination", {mov64(101, 128)}, 0, nullptr,
                   nullptr, "invalid scalar pair destination at pixel byte 0"});
    all.push_back({"refuse_undefined_scalar_pair_source", {mov(50, 128), mov64(20, 50)}, 0,
                   nullptr, nullptr, "undefined scalar pair source at pixel byte 4"});
    all.push_back({"refuse_unsupported_64bit_scalar_constant", {mov64(20, 255), 0x80000000u},
                   0, nullptr, nullptr, "unsupported 64-bit scalar constant at pixel byte 0"});
    all.push_back({"refuse_truncated_sample_args", {sample_op(7, false)}, 0, nullptr, nullptr,
                   "truncated instruction at pixel byte 0"});
    return all;
}

std::string pack_code(const Case& c) {
    std::string code;
    for (const std::uint32_t word : c.words) {
        for (unsigned byte = 0; byte < 4; ++byte)
            code.push_back(static_cast<char>((word >> (8 * byte)) & 0xffu));
    }
    if (c.byte_len != 0 && c.byte_len < code.size())
        code.resize(c.byte_len);
    return code;
}

void run_case(const Case& c) {
    const std::string code = pack_code(c);
    try {
        const auto got = x2w::translate_gfx1013_sampled_pixel(std::string_view(code));
        if (c.refusal != nullptr) {
            fail(c.name, "expected refusal \"" + std::string(c.refusal) + "\", got a program");
            return;
        }
        if (got.hlsl != std::string(c.hlsl))
            fail(c.name, "hlsl differs:\n--- got ---\n" + got.hlsl + "--- expected ---\n" +
                         std::string(c.hlsl));
        if (got.bindings != std::string(c.bindings))
            fail(c.name, "bindings are \"" + got.bindings + "\", expected \"" +
                         std::string(c.bindings) + "\"");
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
        std::fprintf(stderr, "usage: gfx1013_sampled_pixel_check [<case>]\n");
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
        std::printf("PASS: gfx1013_sampled_pixel: %u/%u cases passed\n", total, total);
    return 0;
}
