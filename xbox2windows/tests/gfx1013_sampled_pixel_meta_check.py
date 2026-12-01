#!/usr/bin/env python3
"""Unit and mutation tests for x2w::translate_gfx1013_sampled_pixel (Refs #1149).

src/gfx1013_sampled_pixel.cpp translates a straight-line gfx1013
pixel program (two entry descriptor tables in s8/s9, primitive mask
in s10, perspective-center IJ in v0/v1, attr0 -> PARAM0, and
R11G11B10_FLOAT / R16_FLOAT targets) into HLSL plus a bindings
manifest. Unlike the D3D12 checks, this one is portable C++17
(tests/gfx1013_sampled_pixel_check.cpp plus
src/gfx1013_sampled_pixel.cpp only), so this no-arg check (Linux
CI) does more than audit the contract: it compiles and runs the
real C++ check with g++ -std=c++17, and it compiles each of the
five CMake mutation copies the same way and runs its control case,
which must fail. It also runs a mutation audit on a Python
transliteration of translate_gfx1013_sampled_pixel(): every case
must match its expectation under the correct model, and each of
the 8 targeted mutations must be killed by its designated control
case (5 are the CMake controls; 3 more pin guards the fragment
does not mutate).

Two cases pin their clause alone, so the matching mutant is
killable at all. refuse_incomplete_descriptor overwrites s20 with
a constant after the x16 load, so only the incomplete-descriptor
require can refuse the texture at s16:23. refuse_conflicting_
descriptor_type retargets the x2 buffer load at s16:19, so only
the conflicting-type require can refuse the texture at s16:23.
refuse_inverted_sampler_lod_limits changes the bfm_b64 operands
to 12 and 32, so sampler word 1 is exactly 0x00000fff, whose low
LOD limit exceeds its high one.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/gfx1013_sampled_pixel_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^gfx1013_sampled_pixel' -V
"""

import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "gfx1013_sampled_pixel.cpp"
CPP = ROOT / "tests" / "gfx1013_sampled_pixel_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "gfx1013_sampled_pixel.cmake"
DOC = ROOT / "docs" / "experiments" / "gfx1013-sampled-pixel.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "gfx1013_sampled_pixel.txt"


def mov(d, s):
    return 0xBE800300 | (d << 16) | s


def mov64(d, s):
    return 0xBE800400 | (d << 16) | s


def movk(d, imm):
    return 0xB0000000 | (d << 16) | (imm & 0xFFFF)


def bfm32(d, a, b):
    return 0x92000000 | (d << 16) | (b << 8) | a


def bfm64(d, a, b):
    return 0x92800000 | (d << 16) | (b << 8) | a


def vop2(op, d, a, b):
    return (op << 25) | (d << 17) | (b << 9) | a


def sample_op(mask, implicit):
    return (0xF0800008 if implicit else 0xF09C0008) | (mask << 8)


def sample_args(d, tex, samp=44, addr=6):
    return addr | (d << 8) | ((tex // 4) << 16) | ((samp // 4) << 21)


def interp(d, c):
    return [0xC8000000 | (d << 18) | (c << 8),
            0xC8000000 | (d << 18) | (1 << 16) | (c << 8) | 1]


def mix(d, src, high):
    return [(0xCC224000 if high else 0xCC214000) | d,
            0x82000000 | ((256 + src) << 9) | (256 + 84)]


def packet(color_mask=7, implicit=False, sampler_word2=0, tex2=24):
    w = [mov(20, 8), mov(21, 128),
         0xF4080000 | (32 << 6) | 10, 0xFA000060,
         0xF4100000 | (16 << 6) | 10, 0xFA000020,
         0xF4240000 | (12 << 6) | 16, 0xFA000038,
         bfm64(44, 130, 182), mov64(46, 255), sampler_word2,
         mov(124, 10)]
    w += interp(4, 0) + interp(5, 1)
    w += [vop2(3, 6, 12, 4), vop2(3, 7, 13, 5)]
    w += [sample_op(color_mask, implicit), sample_args(32, 16),
          sample_op(1, implicit), sample_args(12, tex2)]
    w += [0xD54B0000 | 84, 255 | (255 << 9) | (128 << 18), 0x3F800000]
    w += mix(80, 32, False) + mix(80, 33, True) + mix(81, 34, False) + mix(47, 12, False)
    w += [0xF800040F, 0x80800000 | (81 << 8) | 80,
          0xF8001C13, 0x80808000 | 47, 0xBF810000]
    return w


# name: (words, byte_len or 0 for words * 4, expected ("ok",) or
# ("err", refusal substring)). Valid cases look their exact
# (hlsl, bindings) up in EXPECTED, below.
def build_cases():
    cases = {}
    cases["valid_sample_level"] = (packet(), 0, ("ok",))
    cases["valid_sample_implicit_mip1"] = (packet(7, True, 0x04000000), 0, ("ok",))
    cases["valid_sample_implicit_mip2"] = (packet(7, True, 0x08000000), 0, ("ok",))
    cases["valid_sample_bias_neg128"] = (packet(7, True, 0x04003F80), 0, ("ok",))
    cases["valid_sample_bias_neg_min"] = (packet(7, True, 0x04003000), 0, ("ok",))
    cases["valid_sample_bias_pos_max"] = (packet(7, True, 0x04000FFD), 0, ("ok",))
    cases["valid_sample_bias_pos256"] = (packet(7, True, 0x04000100), 0, ("ok",))
    cases["valid_sample_mask15"] = (packet(15), 0, ("ok",))
    cases["valid_sample_reuse"] = (packet(7, False, 0, 16), 0, ("ok",))
    w = packet()
    extra = [movk(56, 0xFFFF), bfm32(54, 130, 150), mov64(48, 255), 0x12345678,
             mov64(50, 200), mov64(52, 128)]
    cases["valid_scalar_moves"] = (w[:11] + extra + w[11:], 0, ("ok",))
    cases["valid_noop_instructions"] = ([0xBFA00000, 0xBFA10000, 0xBF8C0000] + packet(),
                                        0, ("ok",))
    w = packet()
    cases["valid_interp_xyzw"] = (
        w[:12] + interp(4, 0) + interp(5, 1) + interp(6, 2) + interp(7, 3) + w[16:],
        0, ("ok",))
    w = packet()
    cases["valid_vop2_sub_mad"] = (
        w[:12] + interp(4, 0) + interp(5, 1) + interp(7, 3)
        + [vop2(5, 6, 12, 4), vop2(43, 7, 13, 5)] + w[18:], 0, ("ok",))
    cases["refuse_truncated_instruction"] = (
        [mov(20, 8), mov(21, 128)], 6, ("err", "truncated instruction at pixel byte 4"))
    cases["refuse_unsupported_scalar_operand"] = (
        [mov(20, 209)], 0, ("err", "unsupported scalar operand at pixel byte 0"))
    cases["refuse_undefined_float_vgpr"] = (
        packet(3), 0, ("err", "undefined float VGPR at pixel byte 116"))
    cases["refuse_expected_float_operand"] = (
        [vop2(3, 6, 8, 4)], 0, ("err", "expected float operand at pixel byte 0"))
    w = packet(); w[19] = sample_args(32, 124)
    cases["refuse_invalid_descriptor_sgpr_range"] = (
        w, 0, ("err", "invalid descriptor SGPR range at pixel byte 72"))
    w = packet(); w[19] = sample_args(32, 0)
    cases["refuse_unresolved_descriptor_base"] = (
        w, 0, ("err", "unresolved descriptor base at pixel byte 72"))
    w = packet(); w.insert(11, mov(20, 128))
    cases["refuse_incomplete_descriptor"] = (
        w, 0, ("err", "incomplete descriptor at pixel byte 76"))
    w = packet(); w[6] = 0xF4240000 | (12 << 6) | 8
    cases["refuse_conflicting_descriptor_type"] = (
        w, 0, ("err", "conflicting descriptor type at pixel byte 72"))
    w = packet(); w[19] = sample_args(32, 16, 124)
    cases["refuse_invalid_sampler_sgpr_range"] = (
        w, 0, ("err", "invalid sampler SGPR range at pixel byte 72"))
    w = packet(); w[19] = sample_args(32, 16, 16)
    cases["refuse_unresolved_sampler"] = (
        w, 0, ("err", "unresolved sampler at pixel byte 72"))
    w = packet(); w[3] = 0xFB000060
    cases["refuse_unsupported_scalar_byte_offset"] = (
        w, 0, ("err", "unsupported scalar byte offset at pixel byte 8"))
    w = packet(); w[7] = 0xFA000039
    cases["refuse_invalid_buffer_load"] = (
        w, 0, ("err", "invalid buffer load at pixel byte 24"))
    w = packet(); w[2] = 0xF4080000 | (100 << 6) | 10
    cases["refuse_invalid_descriptor_load"] = (
        w, 0, ("err", "invalid descriptor load at pixel byte 8"))
    w = packet(); w[0] = mov(20, 128)
    cases["refuse_expected_descriptor_table"] = (
        w, 0, ("err", "expected a descriptor table at pixel byte 8"))
    w = packet(); w[18] = sample_op(0, False)
    cases["refuse_invalid_image_sample_lz"] = (
        w, 0, ("err", "invalid image_sample_lz at pixel byte 72"))
    cases["refuse_unsupported_secondary_sampler_bias"] = (
        packet(7, True, 0x04004000), 0,
        ("err", "unsupported secondary sampler bias at pixel byte 72"))
    cases["refuse_unsupported_implicit_mip_filter"] = (
        packet(7, True, 0), 0, ("err", "unsupported implicit mip filter at pixel byte 72"))
    cases["refuse_unsupported_primary_bias_neg4097"] = (
        packet(7, True, 0x04002FFF), 0,
        ("err", "unsupported primary sampler bias at pixel byte 72"))
    cases["refuse_unsupported_primary_bias_pos4094"] = (
        packet(7, True, 0x04000FFE), 0,
        ("err", "unsupported primary sampler bias at pixel byte 72"))
    cases["refuse_unsupported_primary_bias_nonimplicit"] = (
        packet(7, False, 0x04003F80), 0,
        ("err", "unsupported primary sampler bias at pixel byte 72"))
    w = packet(); w[8] = bfm64(44, 140, 160)
    cases["refuse_inverted_sampler_lod_limits"] = (
        w, 0, ("err", "inverted sampler LOD limits at pixel byte 72"))
    w = packet(); w[19] = sample_args(254, 16)
    cases["refuse_sample_dst_overflow"] = (
        w, 0, ("err", "sample destination overflows VGPR file at pixel byte 72"))
    w = packet(); w[35] = 0xF800040F
    cases["refuse_unexpected_render_target_export"] = (
        w, 0, ("err", "unexpected render target export at pixel byte 140"))
    w = packet(); w[34] = 0x00000000 | (81 << 8) | 80
    cases["refuse_unsupported_compressed_export_mask"] = (
        w, 0, ("err", "unsupported compressed export mask at pixel byte 132"))
    w = packet(); w[27] = 0xCC224000 | 81
    cases["refuse_undefined_live_rt_channel"] = (
        w, 0, ("err", "undefined live render target channel at pixel byte 132"))
    w = packet(); w[11] = mov(124, 8)
    cases["refuse_unsupported_m0_write"] = (
        w, 0, ("err", "unsupported m0 write at pixel byte 44"))
    cases["refuse_invalid_scalar_move"] = (
        [mov(20, 0)], 0, ("err", "invalid scalar move at pixel byte 0"))
    cases["refuse_invalid_movk_destination"] = (
        [movk(102, 0)], 0, ("err", "invalid movk destination at pixel byte 0"))
    cases["refuse_unresolved_bfm_operands"] = (
        [bfm32(20, 8, 130)], 0, ("err", "unresolved bfm operands at pixel byte 0"))
    cases["refuse_invalid_bfm_scalar_pair"] = (
        [bfm64(45, 130, 182)], 0, ("err", "invalid bfm scalar pair at pixel byte 0"))
    cases["refuse_unsupported_interpolation_interface"] = (
        [interp(4, 0)[0]], 0, ("err", "unsupported interpolation interface at pixel byte 0"))
    w = [mov(124, 10)] + interp(0, 0) + interp(0, 0)
    cases["refuse_overwritten_ij_input"] = (
        w, 0, ("err", "overwritten IJ input at pixel byte 12"))
    w = [mov(124, 10)] + interp(4, 0) + [interp(4, 1)[1]]
    cases["refuse_interpolation_phase_mismatch"] = (
        w, 0, ("err", "interpolation phase mismatch at pixel byte 12"))
    w = packet(); w[23] = w[23] | 0x10000000
    cases["refuse_unsupported_fma_modifiers"] = (
        w, 0, ("err", "unsupported FMA modifiers at pixel byte 88"))
    w = packet(); w[26] = 0x02000000 | ((256 + 32) << 9) | (256 + 84)
    cases["refuse_expected_negated_zero_half_addend"] = (
        w, 0, ("err", "expected negated zero half addend at pixel byte 100"))
    w = packet(); w.insert(37, mov(20, 8))
    cases["refuse_instruction_after_final_export"] = (
        w, 0, ("err", "instruction after final export at pixel byte 148"))
    w = packet(); w = w[:35] + [0xBF810000]
    cases["refuse_incomplete_pixel_exports"] = (
        w, 0, ("err", "incomplete pixel exports or trailing instructions at pixel byte 140"))
    w = packet(); w = w + [mov(20, 8)]
    cases["refuse_trailing_after_endpgm"] = (
        w, 0, ("err", "incomplete pixel exports or trailing instructions at pixel byte 148"))
    cases["refuse_unsupported_sampled_pixel_instruction"] = (
        [0xDEADBEEF], 0, ("err", "unsupported sampled pixel instruction at pixel byte 0"))
    w = packet(); w = w[:37]
    cases["refuse_missing_endpgm"] = (
        w, 0, ("err", "missing endpgm at pixel byte 140"))
    cases["refuse_invalid_scalar_pair_destination"] = (
        [mov64(101, 128)], 0, ("err", "invalid scalar pair destination at pixel byte 0"))
    cases["refuse_undefined_scalar_pair_source"] = (
        [mov(50, 128), mov64(20, 50)], 0,
        ("err", "undefined scalar pair source at pixel byte 4"))
    cases["refuse_unsupported_64bit_scalar_constant"] = (
        [mov64(20, 255), 0x80000000], 0,
        ("err", "unsupported 64-bit scalar constant at pixel byte 0"))
    cases["refuse_truncated_sample_args"] = (
        [sample_op(7, False)], 0, ("err", "truncated instruction at pixel byte 0"))
    return cases


CASES = build_cases()

# Exact (hlsl, bindings) for every valid case, as produced by the
# real translator; the C++ check pins the same strings, and the
# model below must reproduce them.
EXPECTED = {
    'valid_sample_level': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleLevel(q0,float2(p4,p5),0);\n    float4 p7 = r2.SampleLevel(q0,float2(p4,p5),0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 0 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_implicit_mip1': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.Sample(q0,float2(p4,p5));\n    float4 p7 = r2.Sample(q0,float2(p4,p5));\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 67108864 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_implicit_mip2': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.Sample(q0,float2(p4,p5));\n    float4 p7 = r2.Sample(q0,float2(p4,p5));\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 134217728 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_bias_neg128': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleBias(q0,float2(p4,p5),-128.0/256.0);\n    float4 p7 = r2.SampleBias(q0,float2(p4,p5),-128.0/256.0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 67108864 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_bias_neg_min': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleBias(q0,float2(p4,p5),-4096.0/256.0);\n    float4 p7 = r2.SampleBias(q0,float2(p4,p5),-4096.0/256.0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 67108864 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_bias_pos_max': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleBias(q0,float2(p4,p5),4093.0/256.0);\n    float4 p7 = r2.SampleBias(q0,float2(p4,p5),4093.0/256.0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 67108864 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_bias_pos256': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleBias(q0,float2(p4,p5),256.0/256.0);\n    float4 p7 = r2.SampleBias(q0,float2(p4,p5),256.0/256.0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 67108864 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_mask15': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleLevel(q0,float2(p4,p5),0);\n    float4 p7 = r2.SampleLevel(q0,float2(p4,p5),0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 0 0\nsrv 2 tex2d table 0 64\n'),
    'valid_sample_reuse': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleLevel(q0,float2(p4,p5),0);\n    float4 p7 = r1.SampleLevel(q0,float2(p4,p5),0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 0 0\n'),
    'valid_scalar_moves': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleLevel(q0,float2(p4,p5),0);\n    float4 p7 = r2.SampleLevel(q0,float2(p4,p5),0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 0 0\nsrv 2 tex2d table 0 64\n'),
    'valid_noop_instructions': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = asfloat(p0)+p2;\n    float p5 = asfloat(p1)+p3;\n    float4 p6 = r1.SampleLevel(q0,float2(p4,p5),0);\n    float4 p7 = r2.SampleLevel(q0,float2(p4,p5),0);\n    float p8 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p9 = f32tof16(mad(p8,p6.x,asfloat(0x80000000u)));\n    uint p10 = f32tof16(mad(p8,p6.y,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p8,p6.z,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p8,p7.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p9),f16tof32(p10),f16tof32(p11));\n    o.c1 = f16tof32(p12);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 0 0\nsrv 2 tex2d table 0 64\n'),
    'valid_interp_xyzw': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = param0.z;\n    float p5 = param0.w;\n    float p6 = asfloat(p0)+p2;\n    float p7 = asfloat(p1)+p3;\n    float4 p8 = r1.SampleLevel(q0,float2(p6,p7),0);\n    float4 p9 = r2.SampleLevel(q0,float2(p6,p7),0);\n    float p10 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p11 = f32tof16(mad(p10,p8.x,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p10,p8.y,asfloat(0x80000000u)));\n    uint p13 = f32tof16(mad(p10,p8.z,asfloat(0x80000000u)));\n    uint p14 = f32tof16(mad(p10,p9.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p11),f16tof32(p12),f16tof32(p13));\n    o.c1 = f16tof32(p14);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 0 0\nsrv 2 tex2d table 0 64\n'),
    'valid_vop2_sub_mad': ('ByteAddressBuffer r0 : register(t0);\nTexture2D<float4> r1 : register(t1);\nSamplerState q0 : register(s0);\nTexture2D<float4> r2 : register(t2);\nstruct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\nOut main(float4 param0:PARAM0){\n    Out o;\n    uint p0 = r0.Load(56u);\n    uint p1 = r0.Load(60u);\n    float p2 = param0.x;\n    float p3 = param0.y;\n    float p4 = param0.w;\n    float p5 = p2-asfloat(p0);\n    float p6 = mad(asfloat(p1),p3,p4);\n    float4 p7 = r1.SampleLevel(q0,float2(p5,p6),0);\n    float4 p8 = r2.SampleLevel(q0,float2(p5,p6),0);\n    float p9 = mad(asfloat(1065353216u),asfloat(1065353216u),asfloat(0u));\n    uint p10 = f32tof16(mad(p9,p7.x,asfloat(0x80000000u)));\n    uint p11 = f32tof16(mad(p9,p7.y,asfloat(0x80000000u)));\n    uint p12 = f32tof16(mad(p9,p7.z,asfloat(0x80000000u)));\n    uint p13 = f32tof16(mad(p9,p8.x,asfloat(0x80000000u)));\n    o.c0 = float3(f16tof32(p10),f16tof32(p11),f16tof32(p12));\n    o.c1 = f16tof32(p13);\n    return o;\n}\n', 'srv 0 buf table 0 96\nsrv 1 tex2d table 0 32\nsampler 0 0 12582912 0 0\nsrv 2 tex2d table 0 64\n'),
}

# name: (source anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in gfx1013_sampled_pixel.cpp,
# and the fragment must apply exactly this replacement for the
# first five. The last three are model-only mutations pinning
# guards the fragment does not mutate.
MUTATIONS = [
    ("bias_range",
     "bias >= -4096 && bias <= 4093", "bias >= -4096",
     "refuse_unsupported_primary_bias_pos4094", {"bias_range": False}),
    ("secondary_bias",
     'require(!(bits[2] & 0xfc000), "unsupported secondary sampler bias");', "",
     "refuse_unsupported_secondary_sampler_bias", {"secondary_bias": False}),
    ("incomplete_descriptor",
     'require(s.type==first.type && s.number==first.number && s.offset==first.offset+4*i,"incomplete descriptor");',
     "", "refuse_incomplete_descriptor", {"incomplete_descriptor": False}),
    ("inverted_lod",
     'require((bits[1]&0xfff) <= ((bits[1]>>12)&0xfff), "inverted sampler LOD limits");',
     "", "refuse_inverted_sampler_lod_limits", {"inverted_lod": False}),
    ("after_final_export",
     'require(!done,"instruction after final export");', "",
     "refuse_instruction_after_final_export", {"after_final_export": False}),
    ("dedup", "bits[2] &= ~0x3fffu;", "",
     "valid_sample_bias_neg128", {"dedup": False}),
    ("implicit_mip",
     'require(!implicit || mip_filter == 1 || mip_filter == 2, "unsupported implicit mip filter");',
     "", "refuse_unsupported_implicit_mip_filter", {"implicit_mip": False}),
    ("dst_overflow",
     'require(dst<256,"sample destination overflows VGPR file");', "",
     "refuse_sample_dst_overflow", {"dst_overflow": False}),
]

CMAKE_MUTATIONS = MUTATIONS[:5]

MUTANT_TARGETS = (
    "gfx1013_sampled_pixel_bias_range_mut",
    "gfx1013_sampled_pixel_secondary_bias_mut",
    "gfx1013_sampled_pixel_incomplete_descriptor_mut",
    "gfx1013_sampled_pixel_inverted_lod_mut",
    "gfx1013_sampled_pixel_after_final_export_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))

DEFAULT_FLAGS = {"bias_range": True, "secondary_bias": True,
                 "incomplete_descriptor": True, "inverted_lod": True,
                 "after_final_export": True, "dedup": True,
                 "implicit_mip": True, "dst_overflow": True}

U32 = 0xFFFFFFFF
FLOATS = [0x3F000000, 0xBF000000, 0x3F800000, 0xBF800000,
          0x40000000, 0xC0000000, 0x40800000, 0xC0800000]


def pack(words, byte_len=0):
    code = struct.pack(f"<{len(words)}I", *words) if words else b""
    return code[:byte_len] if byte_len else code


def translate(code, flags=None):
    """Transliteration of x2w::translate_gfx1013_sampled_pixel."""
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    scalars = [{"type": "undefined", "number": 0, "offset": 0, "value": ""}
               for _ in range(102)]
    vectors = [{"value": "", "halves": ["", ""], "interp": -1}
               for _ in range(256)]
    resources = []  # (table, offset, texture)
    samplers = []   # tuple of 4 words
    state = {"pc": 0, "start": 0, "literal": None, "temp": 0,
             "primitive_mask": False, "exported": [False, False],
             "done": False, "decl": "", "body": "", "bindings": ""}

    def fail(why):
        raise RuntimeError(f"{why} at pixel byte {state['start']}")

    def require(ok, why):
        if not ok:
            fail(why)

    def word():
        if len(code) - state["pc"] < 4:
            fail("truncated instruction")
        value = struct.unpack_from("<I", code, state["pc"])[0]
        state["pc"] += 4
        return value

    def symbol(kind, expr):
        name = f"p{state['temp']}"
        state["temp"] += 1
        state["body"] += f"    {kind} {name} = {expr};\n"
        return name

    def source(index):
        if index < 102:
            return scalars[index]
        if 128 <= index <= 192:
            bits = index - 128
        elif 193 <= index <= 208:
            bits = (192 - index) & U32
        elif 240 <= index <= 247:
            bits = FLOATS[index - 240]
        elif index == 255:
            if state["literal"] is None:
                state["literal"] = word()
            bits = state["literal"]
        else:
            fail("unsupported scalar operand")
        return {"type": "constant", "number": bits, "offset": 0, "value": ""}

    def as_float(index):
        if index >= 256:
            value = vectors[index - 256]["value"]
            require(value != "", "undefined float VGPR")
            return value
        s = source(index)
        if s["type"] == "value":
            return f"asfloat({s['value']})"
        require(s["type"] == "constant", "expected float operand")
        return f"asfloat({s['number']}u)"

    def put(reg, expr):
        vectors[reg] = {"value": symbol("float", expr), "halves": ["", ""],
                        "interp": -1}

    def resource(base, words, texture):
        require(base + words <= 102, "invalid descriptor SGPR range")
        first = scalars[base]
        require(first["type"] == "descriptor_word" and first["offset"] % 32 == 0,
                "unresolved descriptor base")
        for i in range(1, words):
            s = scalars[base + i]
            if flags["incomplete_descriptor"]:
                require(s["type"] == first["type"] and s["number"] == first["number"]
                        and s["offset"] == first["offset"] + 4 * i,
                        "incomplete descriptor")
        for i, (table, offset, is_texture) in enumerate(resources):
            if table == first["number"] and offset == first["offset"]:
                require(is_texture == texture, "conflicting descriptor type")
                return f"r{i}"
        n = str(len(resources))
        state["decl"] += (("Texture2D<float4>" if texture else "ByteAddressBuffer")
                          + f" r{n} : register(t{n});\n")
        state["bindings"] += (f"srv {n}" + (" tex2d table " if texture else " buf table ")
                              + f"{first['number']} {first['offset']}\n")
        resources.append((first["number"], first["offset"], texture))
        return f"r{n}"

    def sampler_words(base):
        require(base + 4 <= 102, "invalid sampler SGPR range")
        bits = []
        for i in range(4):
            require(scalars[base + i]["type"] == "constant", "unresolved sampler")
            bits.append(scalars[base + i]["number"])
        return bits

    def sampler(bits):
        for i, s in enumerate(samplers):
            if s == tuple(bits):
                return f"q{i}"
        n = str(len(samplers))
        state["decl"] += f"SamplerState q{n} : register(s{n});\n"
        state["bindings"] += "sampler " + n + "".join(f" {b}" for b in bits) + "\n"
        samplers.append(tuple(bits))
        return f"q{n}"

    def scalar_load(op):
        base = (op & 63) * 2
        dst = (op >> 6) & 127
        imm = word()
        require((imm & 0xFFF00000) == 0xFA000000, "unsupported scalar byte offset")
        off = imm & 0xFFFFF
        if (op & 0xFFFFE000) == 0xF4240000:
            require(dst + 2 <= 102 and off % 4 == 0, "invalid buffer load")
            r = resource(base, 4, False)
            for i in range(2):
                scalars[dst + i] = {"type": "value", "number": 0, "offset": 0,
                                    "value": symbol("uint", f"{r}.Load({off + 4 * i}u)")}
            return
        count = 4 if (op & 0xFFFFE000) == 0xF4080000 else 16
        require(base + 1 < 102 and dst + count <= 102, "invalid descriptor load")
        ptr, hi = scalars[base], scalars[base + 1]
        require(ptr["type"] == "table" and hi["type"] == "constant"
                and hi["number"] == 0, "expected a descriptor table")
        for i in range(count):
            scalars[dst + i] = {"type": "descriptor_word", "number": ptr["number"],
                                "offset": off + 4 * i, "value": ""}

    def sample(op):
        args = word()
        addr, dst, mask = args & 255, (args >> 8) & 255, (op >> 8) & 15
        require(not (args & 0xFC000000) and mask and addr < 255,
                "invalid image_sample_lz")
        r = resource(((args >> 16) & 31) * 4, 8, True)
        bits = sampler_words(((args >> 21) & 31) * 4)
        implicit = (op & 0xFFFFF0FF) == 0xF0800008
        bias = ((bits[2] & 0x3FFF) ^ 0x2000) - 0x2000
        mip_filter = (bits[2] >> 26) & 3
        if flags["secondary_bias"]:
            require(not (bits[2] & 0xFC000), "unsupported secondary sampler bias")
        if flags["implicit_mip"]:
            require(not implicit or mip_filter in (1, 2),
                    "unsupported implicit mip filter")
        if flags["bias_range"]:
            require(not bias or (implicit and -4096 <= bias <= 4093),
                    "unsupported primary sampler bias")
        else:
            require(not bias or (implicit and bias >= -4096),
                    "unsupported primary sampler bias")
        if flags["inverted_lod"]:
            require((bits[1] & 0xFFF) <= ((bits[1] >> 12) & 0xFFF),
                    "inverted sampler LOD limits")
        if flags["dedup"]:
            bits[2] &= ~0x3FFF
        q = sampler(bits)
        uv = f"float2({as_float(256 + addr)},{as_float(257 + addr)})"
        if bias:
            call = f"{r}.SampleBias({q},{uv},{bias}.0/256.0)"
        elif implicit:
            call = f"{r}.Sample({q},{uv})"
        else:
            call = f"{r}.SampleLevel({q},{uv},0)"
        value = symbol("float4", call)
        for bit in range(4):
            if mask & (1 << bit):
                if flags["dst_overflow"]:
                    require(dst < 256, "sample destination overflows VGPR file")
                elif dst >= 256:
                    raise RuntimeError("sample destination index out of range")
                vectors[dst] = {"value": value + "." + "xyzw"[bit],
                                "halves": ["", ""], "interp": -1}
                dst += 1

    def export_mrt(op):
        args = word()
        mrt = (op >> 4) & 63
        require(mrt < 2 and not state["exported"][mrt],
                "unexpected render target export")
        require((op & 15) == (3 if mrt else 15)
                and (args & 0xFFFF0000) == 0x80800000,
                "unsupported compressed export mask")
        channels = 1 if mrt else 3
        value = ""
        for i in range(channels):
            v = vectors[(args >> (8 * (i // 2))) & 255]
            half = v["halves"][i % 2]
            require(half != "", "undefined live render target channel")
            if i:
                value += ","
            value += f"f16tof32({half})"
        state["body"] += ("    o.c" + str(mrt) + " = "
                          + (value if mrt else f"float3({value})") + ";\n")
        state["exported"][mrt] = True
        state["done"] = bool(op & 0x800)

    def instruction(op):
        dst = (op >> 16) & 127
        if (op >> 16) in (0xBFA0, 0xBFA1, 0xBF8C):
            return
        if (op & 0xFF80FF00) in (0xBE800300, 0xBE800400):
            s = source(op & 255)
            if dst == 124:
                require(((op >> 8) & 255) == 3 and s["type"] == "primitive_mask",
                        "unsupported m0 write")
                state["primitive_mask"] = True
                return
            require(dst < 102 and s["type"] != "undefined", "invalid scalar move")
            if ((op >> 8) & 255) == 4:
                selector = op & 255
                require(dst + 1 < 102, "invalid scalar pair destination")
                if selector < 101:
                    require(scalars[selector + 1]["type"] != "undefined",
                            "undefined scalar pair source")
                    scalars[dst + 1] = scalars[selector + 1]
                elif selector == 255 and not (s["number"] >> 31):
                    scalars[dst + 1] = {"type": "constant", "number": 0,
                                        "offset": 0, "value": ""}
                else:
                    require(128 <= selector <= 208,
                            "unsupported 64-bit scalar constant")
                    scalars[dst + 1] = {"type": "constant",
                                        "number": 0 if selector <= 192 else 0xFFFFFFFF,
                                        "offset": 0, "value": ""}
            scalars[dst] = s
        elif (op & 0xFF800000) == 0xB0000000:
            require(dst < 102, "invalid movk destination")
            imm = op & 0xFFFF
            scalars[dst] = {"type": "constant",
                            "number": (imm - 0x10000 if imm >= 0x8000 else imm) & U32,
                            "offset": 0, "value": ""}
        elif (op & 0xFF800000) in (0x92000000, 0x92800000):
            a, b = source(op & 255), source((op >> 8) & 255)
            require(dst < 102 and a["type"] == "constant" and b["type"] == "constant",
                    "unresolved bfm operands")
            if op & 0x800000:
                require(not (dst & 1) and dst + 1 < 102, "invalid bfm scalar pair")
                mask = ((1 << (a["number"] & 63)) - 1) << (b["number"] & 63)
                scalars[dst] = {"type": "constant", "number": mask & U32,
                                "offset": 0, "value": ""}
                scalars[dst + 1] = {"type": "constant", "number": (mask >> 32) & U32,
                                    "offset": 0, "value": ""}
            else:
                scalars[dst] = {"type": "constant",
                                "number": (((1 << (a["number"] & 31)) - 1)
                                           << (b["number"] & 31)) & U32,
                                "offset": 0, "value": ""}
        elif (op & 0xFFFFE000) in (0xF4080000, 0xF4100000, 0xF4240000):
            scalar_load(op)
        elif (op & 0xFC000000) == 0xC8000000:
            d, attr = (op >> 18) & 255, (op >> 10) & 63
            component, phase = (op >> 8) & 3, (op >> 16) & 3
            require(state["primitive_mask"] and attr == 0 and phase < 2
                    and (op & 255) == phase, "unsupported interpolation interface")
            require(vectors[phase]["value"] == "" and vectors[phase]["interp"] == -1
                    and vectors[phase]["halves"] == ["", ""],
                    "overwritten IJ input")
            if not phase:
                vectors[d] = {"value": "", "halves": ["", ""], "interp": component}
            else:
                require(vectors[d]["interp"] == component,
                        "interpolation phase mismatch")
                put(d, "param0." + "xyzw"[component])
        elif (op & 0xFFFFF0FF) in (0xF09C0008, 0xF0800008):
            sample(op)
        elif (op & 0xFFFFFF00) in (0xD54B0000, 0xCC214000, 0xCC224000):
            args = word()
            d = op & 255
            a, b = as_float(args & 511), as_float((args >> 9) & 511)
            if (op >> 16) == 0xD54B:
                require(not (args & 0xF8000000), "unsupported FMA modifiers")
                c = as_float((args >> 18) & 511)
                put(d, f"mad({a},{b},{c})")
            else:
                require((args & 0xFFFC0000) == 0x82000000,
                        "expected negated zero half addend")
                half = 1 if (op >> 16) == 0xCC22 else 0
                v = vectors[d]
                if v["value"] != "":
                    v["halves"][0] = f"(asuint({v['value']}) & 65535u)"
                    v["halves"][1] = f"(asuint({v['value']}) >> 16)"
                v["value"] = ""
                v["interp"] = -1
                v["halves"][half] = symbol(
                    "uint", f"f32tof16(mad({a},{b},asfloat(0x80000000u)))")
        elif op >> 25 in (3, 5, 43):
            d = (op >> 17) & 255
            a, b = as_float(op & 511), as_float(256 + ((op >> 9) & 255))
            if op >> 25 == 43:
                c = as_float(256 + d)
                put(d, f"mad({a},{b},{c})")
            else:
                put(d, f"{a}+{b}" if op >> 25 == 3 else f"{b}-{a}")
        elif op in (0xF800040F, 0xF8001C13):
            export_mrt(op)
        else:
            fail("unsupported sampled pixel instruction")

    scalars[8] = {"type": "table", "number": 0, "offset": 0, "value": ""}
    scalars[9] = {"type": "table", "number": 1, "offset": 0, "value": ""}
    scalars[10] = {"type": "primitive_mask", "number": 0, "offset": 0, "value": ""}
    while state["pc"] < len(code):
        state["start"] = state["pc"]
        state["literal"] = None
        op = word()
        if op == 0xBF810000:
            require(state["done"] and state["exported"][0] and state["exported"][1]
                    and state["pc"] == len(code),
                    "incomplete pixel exports or trailing instructions")
            return (state["decl"]
                    + "struct Out {float3 c0:SV_Target0; float c1:SV_Target1;};\n"
                    "Out main(float4 param0:PARAM0){\n    Out o;\n"
                    + state["body"] + "    return o;\n}\n",
                    state["bindings"])
        if flags["after_final_export"]:
            require(not state["done"], "instruction after final export")
        instruction(op)
    fail("missing endpgm")


def outcome(name, flags=None):
    """(is_valid, (hlsl, bindings) or None, message or None) for a case."""
    words, byte_len, _expected = CASES[name]
    try:
        return True, translate(pack(words, byte_len), flags), None
    except RuntimeError as error:
        return False, None, str(error)
    except Exception as error:  # a mutant must not crash the audit
        return False, None, f"{type(error).__name__}: {error}"


def run_cpp(binary, args):
    return subprocess.run([str(binary), *args], capture_output=True,
                          text=True, timeout=60)


def main():
    errors = []
    source = SOURCE.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    if len(CASES) != 57 or len(set(CASES)) != 57:
        errors.append(f"expected 57 distinct cases, found {len(CASES)} ({len(set(CASES))} distinct)")
    if len(EXPECTED) != 13:
        errors.append(f"expected 13 valid cases with exact output, found {len(EXPECTED)}")

    # The source keeps the contract the C++ check relies on.
    for needle in ("truncated instruction", "unsupported scalar operand",
                   "undefined float VGPR", "expected float operand",
                   "invalid descriptor SGPR range", "unresolved descriptor base",
                   "incomplete descriptor", "conflicting descriptor type",
                   "invalid sampler SGPR range", "unresolved sampler",
                   "unsupported scalar byte offset", "invalid buffer load",
                   "invalid descriptor load", "expected a descriptor table",
                   "invalid image_sample_lz", "unsupported secondary sampler bias",
                   "unsupported implicit mip filter",
                   "unsupported primary sampler bias",
                   "inverted sampler LOD limits",
                   "sample destination overflows VGPR file",
                   "unexpected render target export",
                   "unsupported compressed export mask",
                   "undefined live render target channel",
                   "unsupported m0 write", "invalid scalar move",
                   "invalid movk destination", "unresolved bfm operands",
                   "invalid bfm scalar pair",
                   "unsupported interpolation interface",
                   "overwritten IJ input", "interpolation phase mismatch",
                   "unsupported FMA modifiers",
                   "expected negated zero half addend",
                   "instruction after final export",
                   "incomplete pixel exports or trailing instructions",
                   "unsupported sampled pixel instruction", "missing endpgm",
                   "invalid scalar pair destination",
                   "undefined scalar pair source",
                   "unsupported 64-bit scalar constant",
                   "bias >= -4096 && bias <= 4093",
                   "bits[2] &= ~0x3fffu;", "mip_filter == 1 || mip_filter == 2",
                   "0xf0800008", "0xf09c0008", "0xf800040f", "0xf8001c13",
                   "0xbf810000"):
        if needle not in source:
            errors.append(f"src/gfx1013_sampled_pixel.cpp lost contract line {needle!r}")

    # The C++ check calls translate_gfx1013_sampled_pixel() directly
    # and fails loudly, pinning exact hlsl/bindings for valid cases.
    for needle in ('#include "gfx1013_sampled_pixel.h"',
                   "translate_gfx1013_sampled_pixel(",
                   "FAIL: %s:", "#include <initializer_list>",
                   "0xdeadbeefu", "0x04003f80u", "0x04003000u", "0x04000ffdu",
                   "0x04004000u", "0x04002fffu", "0x04000ffeu",
                   "0xbfa00000u", "0xbf8c0000u", "0x3f800000u", "0x12345678u",
                   "mov(20, 209)", "movk(102, 0)", "bfm64(45, 130, 182)",
                   "bfm64(44, 140, 160)", "sample_args(254, 16)",
                   "sample_args(32, 124)", "sample_args(32, 16, 124)",
                   "sample_args(32, 16, 16)", "vop2(43, 7, 13, 5)",
                   "vop2(5, 6, 12, 4)", "interp(6, 2)", "interp(7, 3)"):
        if needle not in cpp:
            errors.append(f"tests/gfx1013_sampled_pixel_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/gfx1013_sampled_pixel_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, every case, and all five controls.
    for needle in ("add_executable(gfx1013_sampled_pixel_check",
                   "src/gfx1013_sampled_pixel.cpp",
                   "target_compile_features(gfx1013_sampled_pixel_check PRIVATE cxx_std_17)",
                   "CMAKE_CONFIGURE_DEPENDS src/gfx1013_sampled_pixel.cpp",
                   "gfx1013_sampled_pixel_all", "TIMEOUT 60"):
        if needle not in fragment:
            errors.append(f"tests/cmake/gfx1013_sampled_pixel.cmake is missing {needle!r}")
    if "target_link_libraries(gfx1013_sampled_pixel_check" in fragment:
        errors.append("tests/cmake/gfx1013_sampled_pixel.cmake must not link a Windows library: the check is portable")
    for name in list(CASES) + ["all"]:
        if f"gfx1013_sampled_pixel_{name}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_sampled_pixel.cmake does not register test gfx1013_sampled_pixel_{name}")
    for target in ("gfx1013_sampled_pixel_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/gfx1013_sampled_pixel.cmake does not define executable {target}")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if source.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {source.count(anchor)} times in gfx1013_sampled_pixel.cpp, expected exactly once")
    for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
        escaped = lambda text: text.replace('"', '\\"')
        call = f'string(REPLACE "{escaped(anchor)}" "{escaped(replacement)}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"gfx1013_sampled_pixel_{name}_mut"
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("translate_gfx1013_sampled_pixel", "valid_sample_bias_neg128",
                   "valid_sample_bias_neg_min", "valid_sample_bias_pos_max",
                   "valid_sample_implicit_mip1", "valid_sample_implicit_mip2",
                   "valid_sample_reuse", "valid_scalar_moves", "valid_interp_xyzw",
                   "valid_vop2_sub_mad", "valid_sample_mask15",
                   "refuse_unsupported_primary_bias_neg4097",
                   "refuse_unsupported_primary_bias_pos4094",
                   "refuse_unsupported_primary_bias_nonimplicit",
                   "refuse_incomplete_descriptor", "refuse_conflicting_descriptor_type",
                   "refuse_inverted_sampler_lod_limits",
                   "refuse_instruction_after_final_export",
                   "refuse_sample_dst_overflow", "refuse_missing_endpgm",
                   "refuse_trailing_after_endpgm",
                   "bias_range_mut", "secondary_bias_mut",
                   "incomplete_descriptor_mut", "inverted_lod_mut",
                   "after_final_export_mut",
                   "ctest --preset dev --no-tests=error -R '^gfx1013_sampled_pixel'"):
        if needle not in doc:
            errors.append(f"docs/experiments/gfx1013-sampled-pixel.md is missing {needle!r}")
    for name in CASES:
        if name not in doc:
            errors.append(f"docs/experiments/gfx1013-sampled-pixel.md does not mention case {name!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/gfx1013_sampled_pixel_meta_check.py":
        errors.append("tests/checks/python-linux/gfx1013_sampled_pixel.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_words, _byte_len, expected) in CASES.items():
        valid, decoded, message = outcome(name)
        if expected[0] == "ok":
            if not valid or decoded != EXPECTED[name]:
                errors.append(f"model: case {name} returned valid={valid} decoded={decoded}, expected {EXPECTED[name]}")
        else:
            if valid or expected[1] not in (message or ""):
                errors.append(f"model: case {name} returned valid={valid} message={message!r}, expected refusal containing {expected[1]!r}")

    # Real C++ check: compile and run it with g++ on Linux.
    compiler = shutil.which("g++")
    if compiler is None:
        errors.append("g++ is not available to compile the real C++ check")
    else:
        with tempfile.TemporaryDirectory(prefix="gfx1013_sampled_pixel_") as tmp:
            binary = Path(tmp) / "gfx1013_sampled_pixel_check"
            built = subprocess.run(
                [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-Wall", "-Wextra",
                 "-o", str(binary), str(CPP), str(SOURCE)],
                capture_output=True, text=True, timeout=120)
            if built.returncode != 0 or not binary.exists():
                errors.append(f"real C++ check failed to compile: {built.stderr.strip()}")
            else:
                if "gfx1013_sampled_pixel_check.cpp" in built.stderr:
                    errors.append(f"real C++ check has warnings in the check file: {built.stderr.strip()}")
                ran = run_cpp(binary, [])
                if ran.returncode != 0 or "PASS: gfx1013_sampled_pixel: 57/57 cases passed" not in ran.stdout:
                    errors.append(f"real C++ check failed: rc={ran.returncode} stdout={ran.stdout!r} stderr={ran.stderr!r}")

                # Real C++ mutation audit: each CMake mutant must fail
                # its control case when compiled with g++.
                killed = 0
                for name, anchor, replacement, control, _flags in CMAKE_MUTATIONS:
                    mutated = source.replace(anchor, replacement)
                    if mutated == source or source.count(anchor) != 1:
                        errors.append(f"real C++ mutation {name}: anchor replacement did not apply exactly once")
                        continue
                    mutated_path = Path(tmp) / f"gfx1013_sampled_pixel_{name}.cpp"
                    mutated_path.write_text(mutated, encoding="utf-8")
                    mutant_binary = Path(tmp) / f"gfx1013_sampled_pixel_{name}_mut"
                    mutant_built = subprocess.run(
                        [compiler, "-std=c++17", f"-I{ROOT / 'src'}", "-o", str(mutant_binary),
                         str(CPP), str(mutated_path)],
                        capture_output=True, text=True, timeout=120)
                    if mutant_built.returncode != 0:
                        errors.append(f"real C++ mutation {name} failed to compile: {mutant_built.stderr.strip()}")
                        continue
                    result = run_cpp(mutant_binary, [control])
                    if result.returncode == 0:
                        errors.append(f"real C++ mutation {name} survived: control case {control} passed")
                    else:
                        killed += 1
                if killed != 5:
                    errors.append(f"real C++ mutation audit killed {killed}/5, expected 5/5")

    # Model mutation audit: each mutant must flip exactly its control case.
    model_killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        _words, _byte_len, expected = CASES[control]
        valid, decoded, message = outcome(control, flags)
        if expected[0] == "ok":
            flipped = not valid or decoded != EXPECTED[control]
        else:
            flipped = valid or expected[1] not in (message or "")
        if not flipped:
            errors.append(f"model mutation {name} survived: control case {control} still returns {expected}")
        else:
            model_killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: gfx1013 sampled pixel: {len(CASES)} cases, 5/5 real C++ mutations killed, "
          f"{model_killed}/{len(MUTATIONS)} model mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
