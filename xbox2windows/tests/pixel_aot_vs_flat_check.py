#!/usr/bin/env python3
"""Portable static regression test for the flat vertex attribute isolation (Fixes #3693).

#3623 added `nointerpolation float4 flat : TEXCOORD1;` unconditionally to
tests/pixel_aot_vs.hlsl, shifting SV_Position and breaking D3D12 PSO linkage
(D3D12 660 / 0x80070057) on startup_image_load_mip_*, pixel_position_centers_hardware,
startup_image_gather_lz_* and bc7_draw_hardware. The fix keeps the flat attribute
behind PIXEL_FLAT_ATTR, builds a separate pixel_aot_vs_flat vertex shader for it,
and routes only the v_interp_mov_f32 draw through that variant.

This no-arg check (Linux CI) verifies the gating statically, without DXC or a
device: the HLSL guard, the CMake flat build, the flatAttr plumbing through
draw_verified / check_pixel / check_translated_pixel, the new
--check-pixel-flat-batch / --check-pixel-flat-case operations, and that only
check_interp_mov_draw in tests/pixel_aot_check.py uses the flat flags while its
negative channel-y and interpolated-uv mutations stay in place.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/pixel_aot_vs_flat_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^(startup_image_load_mip|pixel_aot_interp_mov|pixel_position_centers|startup_image_gather_lz|bc7_draw)' -V
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HLSL = ROOT / "tests" / "pixel_aot_vs.hlsl"
CMAKE = ROOT / "CMakeLists.txt"
RENDER = ROOT / "tests" / "pixel_aot_render.cpp"
HEADER = ROOT / "tests" / "desktop_gpu.h"
OFFSCREEN = ROOT / "tests" / "offscreen_check.cpp"
CHECK = ROOT / "tests" / "pixel_aot_check.py"
LIST = ROOT / "tests" / "checks" / "python-linux" / "pixel_aot_vs_flat.txt"

FLAT_STRUCT = ("struct Vertex { float4 uv : TEXCOORD0; "
               "nointerpolation float4 flat : TEXCOORD1; float4 position : SV_Position; };")
DEFAULT_STRUCT = "struct Vertex { float4 uv : TEXCOORD0; float4 position : SV_Position; };"
FLAT_ASSIGN = "v.flat = float4(0.125f, -0.25f, 2.0f, 4.0f);"

failures = []


def check(label, ok, detail=""):
    print("%s: %s" % (label, "ok" if ok else "MISMATCH  " + detail))
    if not ok:
        failures.append(label)


def function_body(text, name):
    """The body of a top-level `def name(...)` in a Python source file."""
    start = text.index("def %s(" % name)
    end = text.find("\ndef ", start + 1)
    return text[start:] if end == -1 else text[start:end]


def main():
    hlsl = HLSL.read_text(encoding="utf-8")
    cmake = CMAKE.read_text(encoding="utf-8")
    render = RENDER.read_text(encoding="utf-8")
    header = HEADER.read_text(encoding="utf-8")
    offscreen = OFFSCREEN.read_text(encoding="utf-8")
    check_py = CHECK.read_text(encoding="utf-8")

    # The HLSL guard: the flat struct lives inside #ifdef PIXEL_FLAT_ATTR, the
    # default struct lives in the #else branch, and nothing flat appears before
    # the guard, so an unconditional flat attribute cannot slip back in.
    guard = hlsl.find("#ifdef PIXEL_FLAT_ATTR")
    otherwise = hlsl.find("#else", guard)
    end = hlsl.find("#endif", otherwise)
    flat_struct = hlsl.find(FLAT_STRUCT)
    default_struct = hlsl.find(DEFAULT_STRUCT)
    check("hlsl flat guard present", guard != -1 and otherwise != -1 and end != -1)
    check("hlsl flat struct inside guard",
          guard < flat_struct < otherwise, "flat struct at %d" % flat_struct)
    check("hlsl default struct in else branch",
          otherwise < default_struct < end, "default struct at %d" % default_struct)
    check("hlsl flat struct occurs once", hlsl.count(FLAT_STRUCT) == 1)
    check("hlsl default struct occurs once", hlsl.count(DEFAULT_STRUCT) == 1)
    check("hlsl nothing flat before guard",
          "flat : TEXCOORD1" not in hlsl[:guard] and "v.flat =" not in hlsl[:guard])
    check("hlsl mip-linear gating untouched", "#ifdef PIXEL_MIP_LINEAR" in hlsl)

    # The flat assignment is guarded by its own #ifdef, with the same values
    # check_interp_mov_draw expects, and occurs exactly once.
    assign_guard = hlsl.find("#ifdef PIXEL_FLAT_ATTR", end)
    assign_end = hlsl.find("#endif", assign_guard)
    assign = hlsl.find(FLAT_ASSIGN)
    check("hlsl flat assignment guarded",
          assign_guard < assign < assign_end, "flat assignment at %d" % assign)
    check("hlsl flat assignment occurs once", hlsl.count(FLAT_ASSIGN) == 1)

    # The CMake flat build mirrors the mip-linear build, with its own define
    # and variable name, and is a source of offscreen_check.
    check("cmake flat header variable",
          'set(pixel_vs_flat "${CMAKE_CURRENT_BINARY_DIR}/pixel_aot_vs_flat.h")' in cmake)
    check("cmake flat define", "-D PIXEL_FLAT_ATTR=1" in cmake)
    check("cmake flat variable name", "-Vn pixel_aot_vs_flat" in cmake)
    check("cmake flat build depends on hlsl",
          "DEPENDS tests/pixel_aot_vs.hlsl VERBATIM" in cmake)
    check("cmake flat header in offscreen_check", '"${pixel_vs_flat}"' in cmake)
    check("cmake flat header occurs once", cmake.count("pixel_aot_vs_flat.h") == 1)

    # The render plumbing: the flat header is included, both draw_verified
    # overloads take flatAttr, check_pixel forwards it, and check_translated_pixel
    # (declared in desktop_gpu.h) selects the flat vertex shader when it is set.
    check("render includes flat header", '#include "pixel_aot_vs_flat.h"' in render)
    check("render draw_verified overloads take flatAttr",
          render.count("bool flatAttr = false)") == 3,
          "flatAttr defaults: %d" % render.count("bool flatAttr = false"))
    check("render selects flat vertex shader",
          "pixel_aot_vs_flat, sizeof(pixel_aot_vs_flat)" in render)
    check("render wrapper forwards flatAttr", "rootOverride, vsPath, flatAttr);" in render)
    check("render check_pixel forwards flatAttr",
          "draw_verified(device, path, levels, 0, 0, nullptr, gpuConstants, rawReadback, "
          "nullptr, nullptr, flatAttr);" in render)
    check("render translated pixel forwards flatAttr",
          "check_pixel(device, path, swapRB, reference, writeMask, nullptr, rawReadback, flatAttr);"
          in render)
    check("render flat and linear are exclusive",
          "The flat attribute vertex shader is not available with the mip-linear sampler" in render)
    check("header declares flatAttr",
          "const char* rawReadback = nullptr,\n                            bool flatAttr = false);" in header)

    # The offscreen operations: the flat batch and case are dispatched next to
    # their default counterparts, the batch threads flatAttr through the
    # readback helper, and the self-test covers both new operations.
    check("offscreen flat batch dispatched",
          '{"--check-pixel-flat-batch", 5, kUnboundedArgc, nullptr, kNoGate, '
          "run_check_pixel_flat_batch}," in offscreen)
    check("offscreen flat case dispatched",
          '{"--check-pixel-flat-case", 5, 6, nullptr, kNoGate, run_check_pixel_flat_case},'
          in offscreen)
    check("offscreen batch threads flatAttr",
          "run_readback_batch(ctx, [](int) {}, true);" in offscreen)
    check("offscreen batch helper takes flatAttr",
          "OperationResult run_readback_batch(const OperationContext& ctx, AfterCase after_case, "
          "bool flatAttr = false)" in offscreen)
    check("offscreen batch passes flatAttr",
          "D3D12_COLOR_WRITE_ENABLE_ALL, nullptr, flatAttr);" in offscreen)
    check("offscreen flat case passes flatAttr",
          "ctx.argc == 6 ? ctx.argv[5] : nullptr, true);" in offscreen)
    check("offscreen self-test covers flat case",
          '"--check-pixel-flat-case", "a.cso", "a.case"' in offscreen)
    check("offscreen self-test covers flat batch",
          '"--check-pixel-flat-batch", "a.cso", "a.case"' in offscreen)

    # Only the interp-mov draw uses the flat flags: its batch goes through the
    # flat helper and its negative mutations still run against the flat case.
    interp_mov = function_body(check_py, "check_interp_mov_draw")
    check("interp-mov uses flat batch",
          "run_pixel_batch(renderer, backend, shader, [(case, \"pass\")], flat=True)" in interp_mov)
    check("interp-mov uses flat case",
          '"--check-pixel-flat-case"' in interp_mov)
    check("interp-mov keeps channel-y mutation",
          '("channel y", "flat0.x", "flat0.y")' in interp_mov)
    check("interp-mov keeps interpolated-uv mutation",
          '("interpolated uv", "flat0.x", "uv.x")' in interp_mov)
    check("interp-mov drops default case flag", '"--check-pixel-case"' not in interp_mov)
    batch_helper = function_body(check_py, "run_pixel_batch_statuses")
    check("batch helper selects flat operation",
          '"--check-pixel-flat-batch" if flat else "--check-pixel-batch"' in batch_helper)
    check("flat flags used nowhere else",
          check_py.count("--check-pixel-flat-") == 2,
          "flat flag occurrences: %d" % check_py.count("--check-pixel-flat-"))

    # This check is registered for the Linux CI run.
    check("linux check list registers this check",
          LIST.read_text(encoding="utf-8").strip() == "tests/pixel_aot_vs_flat_check.py")

    if failures:
        print("FAIL: %d check(s) failed: %s" % (len(failures), ", ".join(failures)))
        return 1
    print("PASS: pixel_aot_vs_flat: flat attribute isolated to the interp-mov fixture")
    return 0


if __name__ == "__main__":
    sys.exit(main())
