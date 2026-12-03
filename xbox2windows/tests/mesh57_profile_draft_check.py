"""Source-built controls for the slot 57 profile draft, review and refusal path.

The captures are assembled here from the source-built mesh fixture, a four-word
pixel program and a serialized root from the existing checks. No title bytes,
game identifiers or GDK files are used. The optional arguments run the offline
pixel compiler on the reviewed entry; without them the pure-Python controls run
on their own.
"""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "startup"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mesh57_pixel_entry
import mesh57_profile
import mesh57_profile_draft
from gfx2hlsl import fnv, mesh57_key
from native_direct_mesh_check import triangle
from startup_gfx2hlsl_root_check import VALID_ROOT


TOOL = Path(__file__).resolve().parents[1] / "tools" / "startup" / "mesh57_profile.py"
MS = struct.pack("<%dI" % len(triangle()), *triangle())
COLOR_PS = struct.pack("<4I", 0x7E0002F2, 0xF800180F, 0, 0xBF810000)
MRT1_PS = struct.pack("<4I", 0x7E0002F2, 0xF800181F, 0, 0xBF810000)
DEPTH_PS = struct.pack("<3I", 0xF8001881, 0, 0xBF810000)
NULL_PS = struct.pack("<6I", 0xC8020002, 0x7C0800F0, 0x8AFE6A7E, 0xF8001890, 0, 0xBF810000)
DISABLED_BLEND = (0x80000000,) * 8
TWO_TARGETS = "targets 2 29 28 dsv 45 writable 1 samples 4 3\n"


def block_a(depth=0x16, stencil=0, front=0, back=0, *, tag=6, blend=DISABLED_BLEND):
    block = bytearray(b"\x5a" * 0x1D8)
    struct.pack_into("<I", block, 0x004, tag)
    # Vertex-layout decoys: the mesh reader must not read either.
    struct.pack_into("<4I", block, 0x0B8, 0x00700712, 0, 0, 0)
    struct.pack_into("<8I", block, 0x0D0, 0xE5040504, *DISABLED_BLEND[1:])
    struct.pack_into("<4I", block, 0x10C, depth, stencil, front, back)
    struct.pack_into("<8I", block, 0x124, *blend)
    return bytes(block)


def capture(folder, *, ps=COLOR_PS, state_a=None, state_b=b"state-b", t57=None,
            ms=MS, root=VALID_ROOT, desc_fields=()):
    folder.mkdir(parents=True, exist_ok=True)
    state_a = block_a() if state_a is None else state_a
    key = mesh57_key(ms, ps, root)
    request = folder / f"req_{key:016x}.ps57"
    request.with_suffix(".m57").write_bytes(ms)
    request.write_bytes(ps)
    request.with_suffix(".root").write_bytes(root)
    desc = bytearray(0x300)
    for word, length in ((2, len(state_a)), (4, len(state_b)), (6, len(ps)), (14, len(ms))):
        struct.pack_into("<Q", desc, 8 * word, length)
    for layout, offset, value in desc_fields:
        struct.pack_into(layout, desc, offset, value)
    variant = key
    for part in (desc, state_a, state_b):
        variant = fnv(part, fnv(struct.pack("<Q", len(part)), variant))
    archive = folder / f"req_{variant:016x}.s57"
    archive.write_bytes(struct.pack("<Q3I", key, len(desc), len(state_a), len(state_b)) +
                        desc + state_a + state_b)
    if t57 is not None:
        archive.with_suffix(".t57").write_text(t57, encoding="utf-8")
    return archive, request


def run(*command):
    return subprocess.run([sys.executable, "-B", *map(str, command)], capture_output=True, text=True)


def refused(call, text, *args):
    try:
        call(*args)
    except ValueError as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"expected refusal: {text}")


def stencil_face(fail=1, depth_fail=1, passed=1, func=8):
    return {"fail": fail, "depth_fail": depth_fail, "pass": passed, "func": func}


def complete_review(draft, version=2, pixel=(0, 0, 64)):
    state = json.loads(json.dumps(draft))
    for name in ("review_required", "provenance", "capture"):
        state.pop(name)
    if version < 2:
        state.pop("pixel")
    else:
        state["pixel"] = dict(enable=pixel[0], address=pixel[1], wave_size=pixel[2])
    if version < 3:
        state.pop("constant")
    if version < 4:
        state.pop("views")
    if version < 5:
        state.pop("heap_sgpr")
    state.update(
        version=version,
        mesh=dict(threads=64, vertices=3, primitives=1, topology=2, group_stride=64, wave_size=64),
        rasterizer=dict(fill_mode=3, cull_mode=1, front_ccw=0, depth_bias=0, depth_bias_clamp=0,
                        slope_scaled_depth_bias=0, depth_clip=1, multisample=0, antialiased_line=0,
                        forced_sample_count=0, conservative_raster=0),
    )
    state["blend"]["alpha_to_coverage"] = 0
    for target in state["blend"]["targets"]:
        target.update(write_mask=15, logic_op=4, logic_op_enable=0)
    state["samples"]["mask"] = 0xFFFFFFFF
    return state


def check_classification():
    assert mesh57_profile.classify_pixel(COLOR_PS)["kind"] == "color"
    assert mesh57_profile.classify_pixel(COLOR_PS)["color_targets"] == [0]
    assert mesh57_profile.classify_pixel(MRT1_PS)["color_targets"] == [1]
    assert mesh57_profile.classify_pixel(DEPTH_PS)["kind"] == "depth"
    assert mesh57_profile.classify_pixel(DEPTH_PS)["depth_export"] is True
    assert mesh57_profile.classify_pixel(NULL_PS)["kind"] == "null"
    assert mesh57_profile.classify_pixel(b"")["kind"] == "empty"
    assert mesh57_profile.classify_pixel(struct.pack("<I", 0xBF810000))["kind"] == "none"


def check_depth_decode():
    decode = mesh57_profile.decode_mesh_depth_stencil
    # Mesh-layout values from startup_pipeline_state_check.cpp::layout_cases.
    decoded, reference = decode(block_a(0x007007E7, 0x00030030, 0x010FF021, 0x010FF021))
    assert decoded == {
        "depth_enable": 1, "depth_write_mask": 1, "depth_func": 7, "stencil_enable": 1,
        "stencil_read_mask": 0xF0, "stencil_write_mask": 0x0F,
        "front_face": stencil_face(passed=3), "back_face": stencil_face(passed=3),
    }
    assert reference == 0x21
    assert decode(block_a(0x007007E7, 0x00030030, 0x010FF021, 0x010FF021)[:0x11C]) == (decoded, reference)

    disabled, _ = decode(block_a(0x00700714))
    assert (disabled["depth_enable"], disabled["depth_write_mask"], disabled["depth_func"]) == (0, 0, 8)
    assert disabled["front_face"] == disabled["back_face"] == stencil_face()

    refused(decode, "too short for the mesh layout tag", block_a()[:7])
    refused(decode, "too short for the mesh depth-stencil words", block_a()[:0x11B])
    for tag in (4, 5):
        refused(decode, "requires mesh layout tag 6", block_a(tag=tag))
    for control, diagnostic in ((1 << 30, "colour writes"), (1 << 31, "colour writes"),
                                (8, "depth bounds")):
        refused(decode, diagnostic, block_a(control))
    for stencil, masks in ((2, 0x0100FF00), (4 << 4, 0x0100FF00),
                           (12 << 16, 0x0100FF00), (8 << 4, 0x0200FF00)):
        refused(decode, "stencil op without a D3D12 form", block_a(0x81, stencil, masks, masks))
    for delta in (1, 1 << 8, 1 << 16):
        refused(decode, "stencil masks or reference differ",
                block_a(0x81, 0, 0x010FFF00, 0x010FFF00 ^ delta))


def check_blend_words():
    decode = mesh57_profile.decode_blend_word
    assert decode(0x74331291) == dict(blend_enable=True, src=18, dest=19, op=3,
                                      src_alpha=14, dest_alpha=15, op_alpha=2)
    assert decode(0xDFFF0908) == dict(blend_enable=True, src=9, dest=10, op=1,
                                      src_alpha=7, dest_alpha=8, op_alpha=1)
    assert decode(0xC0000141) == dict(blend_enable=True, src=2, dest=2, op=4,
                                      src_alpha=2, dest_alpha=2, op_alpha=4)
    assert decode(0x80000000) == dict(blend_enable=False, src=2, dest=1, op=1,
                                      src_alpha=2, dest_alpha=1, op_alpha=1)
    for word, diagnostic in ((0x72911433, "CONSTANT_ALPHA"), (0x4000010B, "BOTH_SRC_ALPHA"),
                             (0x4000011F, "unknown blend factor"), (0x400001A1, "unknown combine function"),
                             (0x40000041, "MIN / MAX"), (0x60000101 | 3 << 21, "MIN / MAX")):
        refused(decode, diagnostic, word)


def check_color_draft(folder):
    words = (0xE5010504, 0xC0000102, *DISABLED_BLEND[2:])
    archive, _ = capture(folder, state_a=block_a(blend=words), t57=TWO_TARGETS)
    draft = mesh57_profile_draft.build_draft(archive)
    assert draft["capture"] == {
        "pixel_stage": "color", "color_targets": [0], "depth_export": False, "sidecar": True,
        "rtv_count": 2, "depth_writable": 1, "sample_count": 4, "sample_quality": 3,
    }
    assert draft["rt_formats"] == [29, 28] and draft["depth_format"] == 45
    assert draft["samples"] == {"count": 4, "quality": 3, "mask": None}
    assert draft["version"] is None and draft["review_required"] is True
    assert draft["blend"]["independent"] is True
    assert draft["blend"]["targets"] == [
        dict(blend_enable=True, src=5, dest=6, op=1, src_alpha=2, dest_alpha=6, op_alpha=1,
             write_mask=None, logic_op=None, logic_op_enable=None),
        dict(blend_enable=True, src=3, dest=2, op=1, src_alpha=5, dest_alpha=2, op_alpha=1,
             write_mask=None, logic_op=None, logic_op_enable=None),
    ]
    provenance = draft["provenance"]
    assert provenance["rt_formats"]["source"] == archive.with_suffix(".t57").name
    assert "2 ordered" in provenance["rt_formats"]["reason"]
    assert "0x10C" in provenance["depth_stencil.front_face.func"]["source"]
    assert "0x124" in provenance["blend.targets[0].src"]["source"]
    assert "0x128" in provenance["blend.targets[1].src"]["source"]
    for field in ("blend.alpha_to_coverage", "blend.targets[0].write_mask",
                  "blend.targets[0].logic_op", "blend.targets[0].logic_op_enable"):
        assert provenance[field] == dict(source=None, reason="not located in the capture")

    issues = mesh57_profile_draft.review_issues(archive, draft)
    for text in ("review_required marker still present", "review metadata still present: provenance",
                 "profile.version is null", "profile.mesh.threads is null",
                 "profile.rasterizer.fill_mode is null", "profile.samples.mask is null",
                 "profile.blend.targets[0].write_mask is null"):
        assert text in issues, text
    assert not any(text.startswith(("profile.rt_formats", "profile.depth_format",
                                    "profile.depth_stencil", "profile.samples.count"))
                   for text in issues), issues

    draft_file = folder / "draft.json"
    result = run(TOOL, "--draft", archive, draft_file)
    assert result.returncode == 0, result.stderr
    assert json.loads(draft_file.read_text(encoding="utf-8")) == draft
    before = draft_file.read_text(encoding="utf-8")
    result = run(TOOL, "--draft", archive, draft_file)
    assert result.returncode and draft_file.read_text(encoding="utf-8") == before, result
    result = run(TOOL, "--check", archive, draft_file)
    assert result.returncode and "profile incomplete:" in result.stdout, result.stdout
    assert "profile.version is null" in result.stdout and "profile.samples.mask is null" in result.stdout
    output = folder / "profiles"
    output.mkdir()
    result = run(TOOL, archive, draft_file, output)
    assert result.returncode and ("profile is incomplete" in result.stderr or
                                  "review_required" in result.stderr), result.stderr
    assert not list(output.iterdir())
    return archive, draft


def check_color_review(folder, compiler=None, dxc=None):
    words = (0xE5010504, 0xC0000102, *DISABLED_BLEND[2:])
    archive, request = capture(folder, state_a=block_a(blend=words),
                               t57="targets 2 29 28 dsv 45 writable 1 samples 1 0\n")
    draft = mesh57_profile_draft.build_draft(archive)
    state = complete_review(draft)
    assert mesh57_profile_draft.review_issues(archive, state) == []

    reviewed = folder / "reviewed.json"
    reviewed.write_text(json.dumps(state), encoding="utf-8")
    result = run(TOOL, "--check", archive, reviewed)
    assert result.returncode == 0 and result.stdout.startswith("profile complete: "), result.stdout

    name, blob = mesh57_profile.build_profile(archive, state)
    header = blob[:532]
    assert len(blob) > 532 and header[:8] == b"X2WM572\0"
    assert struct.unpack_from("<6I", header, 8) == tuple(map(len, (
        bytes(0x300), block_a(blend=words), b"state-b", VALID_ROOT, MS, COLOR_PS)))
    assert struct.unpack_from("<6I", header, 32) == (64, 3, 1, 2, 64, 64)
    assert struct.unpack_from("<2I", header, 56) == (0, 1)
    assert struct.unpack_from("<9IB3x", header, 64) == (1, 0, 5, 6, 1, 2, 6, 1, 4, 15)
    assert struct.unpack_from("<9IB3x", header, 104) == (1, 0, 3, 2, 1, 5, 2, 1, 4, 15)
    assert struct.unpack_from("<3I", header, 512) == (2, 45, 1)
    assert struct.unpack_from("<3I", header, 520) == (1, 0, 0xFFFFFFFF)
    assert struct.unpack_from("<3I", blob, 532) == (0, 0, 64)

    output = folder / "profiles"
    output.mkdir()
    result = run(TOOL, archive, reviewed, output)
    assert result.returncode == 0, result.stderr
    written = output / name
    assert written.read_bytes() == blob
    assert len(written.read_bytes()) > 532
    assert mesh57_pixel_entry.pixel_entry(request, archive, written) == "meshps1 0 0 64"

    if compiler is not None and dxc is not None:
        request.with_suffix(".pslayout").write_text("meshps1 0 0 64\n", encoding="ascii")
        (folder / "cache").mkdir()
        dxil = folder / "reviewed.dxil"
        result = subprocess.run([str(compiler), str(dxc), str(folder / "cache"), "gfx1013-raw-mesh-ps",
                                 str(request), str(dxil)], capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        assert dxil.read_bytes()[:4] == b"DXBC"


def check_mismatches(folder):
    archive, _ = capture(folder, state_a=block_a(blend=(0xE5010504, *DISABLED_BLEND[1:])),
                         t57="targets 1 28 dsv 45 writable 1 samples 1 0\n")
    draft = mesh57_profile_draft.build_draft(archive)
    state = complete_review(draft, version=2)
    reviewed = folder / "reviewed.json"

    def expect(edit, text):
        edited = json.loads(json.dumps(state))
        edit(edited)
        reviewed.write_text(json.dumps(edited), encoding="utf-8")
        result = run(TOOL, "--check", archive, reviewed)
        texts = (text,) if isinstance(text, str) else text
        assert result.returncode and all(item in result.stdout for item in texts), (text, result.stdout)
        output = folder / "out"
        output.mkdir(exist_ok=True)
        result = run(TOOL, archive, reviewed, output)
        assert result.returncode and not list(output.iterdir()), (text, result.stderr)

    expect(lambda value: value["depth_stencil"].update(depth_func=7), "depth_stencil.depth_func")
    expect(lambda value: value["blend"]["targets"][0].update(src=2), "blend.targets[0].src")
    expect(lambda value: value.update(rt_formats=[29]), "rt_formats[0]")
    expect(lambda value: value.update(depth_format=40, samples= {"count": 4, "quality": 3, "mask": 0xFFFFFFFF}),
           ("depth_format", "samples.count", "samples.quality"))
    expect(lambda value: value["samples"].update(mask=None), "profile.samples.mask is null")
    expect(lambda value: value.update(review_required=False), "review_required marker still present")
    expect(lambda value: value.update(unexpected=1), "profile has unexpected field unexpected")


def check_sidecar_refusals(folder):
    archive, _ = capture(folder, state_a=block_a(blend=(0xE5010504, *DISABLED_BLEND[1:])))
    sidecar = archive.with_suffix(".t57")
    first = "targets 1 28 dsv 45 writable 1 samples 1 0\n"
    second = "targets 1 29 dsv 45 writable 1 samples 1 0\n"
    sidecar.write_text(first + second, encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "conflicting attachment observations", archive)
    sidecar.write_text(first + "overflow 2\n", encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "overflow 2", archive)
    sidecar.write_text("targets 1 28 dsv 45 writable 1 samples\n", encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "invalid attachment tuple", archive)
    sidecar.write_text("targets 1 0 dsv 45 writable 1 samples 1 0\n", encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "invalid attachment values", archive)
    sidecar.write_text(first + first, encoding="utf-8")
    assert mesh57_profile_draft.build_draft(archive)["rt_formats"] == [28]
    sidecar.write_text("", encoding="utf-8")
    draft = mesh57_profile_draft.build_draft(archive)
    assert draft["rt_formats"] is None and draft["depth_format"] is None and draft["blend"] is None
    assert draft["capture"]["sidecar"] is True and draft["capture"]["rtv_count"] is None

    color, _ = capture(folder / "color", ps=COLOR_PS)
    color.with_suffix(".t57").write_text("targets 0 dsv 45 writable 1 samples 1 0\n", encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "pixel shader exports mrtN", color)

    empty, _ = capture(folder / "empty", ps=b"")
    empty.with_suffix(".t57").write_text(first, encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "empty .ps57", empty)

    mrt1, _ = capture(folder / "mrt1", ps=MRT1_PS)
    mrt1.with_suffix(".t57").write_text(first, encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "exports mrt1", mrt1)

    depth, _ = capture(folder / "depth", ps=DEPTH_PS)
    depth.with_suffix(".t57").write_text("targets 0 dsv 0 writable 0 samples 1 0\n", encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "exports depth but", depth)

    readonly, _ = capture(folder / "readonly", state_a=block_a())
    readonly.with_suffix(".t57").write_text("targets 1 28 dsv 45 writable 0 samples 1 0\n", encoding="utf-8")
    refused(mesh57_profile_draft.build_draft, "DSV is not writable", readonly)


def check_depth_only(folder):
    archive, _ = capture(folder / "capture", ps=b"", state_a=block_a(0x66),
                         t57="targets 0 dsv 55 writable 1 samples 1 0\n")
    draft = mesh57_profile_draft.build_draft(archive)
    assert draft["capture"]["pixel_stage"] == "empty"
    assert draft["rt_formats"] == [] and draft["depth_format"] == 55
    assert draft["blend"] == dict(alpha_to_coverage=None, independent=False, targets=[])

    state = complete_review(draft, version=1)
    assert mesh57_profile_draft.review_issues(archive, state) == []
    name, blob = mesh57_profile.build_profile(archive, state)
    header = blob[:532]
    assert header[:8] == b"X2WM571\0"
    assert struct.unpack_from("<2I", header, 512) == (0, 55)
    assert struct.unpack_from("<3I", header, 520) == (1, 0, 0xFFFFFFFF)
    # The fixed disabled RT0 entry keeps the blend structure canonical.
    assert struct.unpack_from("<9IB3x", header, 64) == (0, 0, 2, 1, 1, 2, 1, 1, 4, 15)

    zero_pixel = complete_review(draft, version=2, pixel=(0, 0, 0))
    name, blob = mesh57_profile.build_profile(archive, zero_pixel)
    assert blob[:8] == b"X2WM572\0"
    assert struct.unpack_from("<3I", blob, 532) == (0, 0, 0)
    nonzero_pixel = complete_review(draft, version=2, pixel=(0, 0, 64))
    refused(mesh57_profile.build_profile, "depth-only profile contains pixel entry metadata",
            archive, nonzero_pixel)

    write_off, _ = capture(folder / "write-off", ps=b"", state_a=block_a(0x12))
    write_off_draft = mesh57_profile_draft.build_draft(write_off)
    write_off_draft.update(rt_formats=[], depth_format=55,
                           blend=dict(alpha_to_coverage=None, independent=0, targets=[]),
                           samples=dict(count=1, quality=0, mask=0xFFFFFFFF))
    write_off_state = complete_review(write_off_draft, version=1)
    refused(mesh57_profile.build_profile, "depth-only profile requires enabled depth writes",
            write_off, write_off_state)

    untyped, _ = capture(folder / "untyped", ps=b"", state_a=block_a(0x66))
    untyped_draft = mesh57_profile_draft.build_draft(untyped)
    untyped_draft.update(rt_formats=[], depth_format=28,
                         blend=dict(alpha_to_coverage=None, independent=0, targets=[]),
                         samples=dict(count=1, quality=0, mask=0xFFFFFFFF))
    untyped_state = complete_review(untyped_draft, version=1)
    refused(mesh57_profile.build_profile, "depth-only profile requires a typed DSV format",
            untyped, untyped_state)

    version6 = complete_review(draft, version=6, pixel=(0, 0, 0))
    version6.update(constant=dict(sgpr=12, root_parameter=4, count=1),
                    views=[dict(sgpr=16, root_parameter=0, root_address=0)], heap_sgpr=19)
    refused(mesh57_profile.build_profile, "depth-only profile cannot use pixel heap version 6",
            archive, version6)


def check_census(folder):
    folder.mkdir(parents=True, exist_ok=True)
    good, _ = capture(folder, state_a=block_a())
    good.with_suffix(".t57").write_text("targets 1 28 dsv 45 writable 1 samples 1 0\n", encoding="utf-8")
    empty, _ = capture(folder, ps=b"", state_a=block_a(0x66))
    empty.with_suffix(".t57").write_text("targets 0 dsv 55 writable 1 samples 1 0\n", encoding="utf-8")
    bad, _ = capture(folder, ps=MRT1_PS)
    bad.with_suffix(".t57").write_text("targets 1 28 dsv 45 writable 1 samples 1 0\n", encoding="utf-8")
    (folder / "req_0000000000000001.s57").write_bytes(b"bad!")

    result = run(TOOL, "--census", folder)
    assert result.returncode == 0, result.stderr
    assert "captures 4: color 2, depth 0, null 0, param 0, none 0, empty 1, refused 1" in result.stdout, result.stdout
    assert "sidecars 3, attachment tuples 3, consistent stage/attachment pairs 2" in result.stdout, result.stdout
    result = run(TOOL, "--census", folder, "--verbose")
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("req_")]
    assert len(lines) == 4 and any("refused" in line for line in lines), result.stdout


def check_earlier_normalization(folder):
    # An extended descriptor as normalize_mesh57_descriptor leaves it: section pointer +0x38 zero, the other
    # required record pointers section-relative, both metadata words, the presence word at +0x160 (layout 2;
    # slots +0x198, +0x1d8, +0x2f8) and +0x2c0 zero. The runtime looks up no other extended shape, so the
    # writer must refuse each control below.
    extended = (("<I", 0x11C, 0x04010000), ("<I", 0x27C, 0x04010000), ("<Q", 0x198, 0x60), ("<Q", 0x1D8, 0x70))
    presence = ("<Q", 0x160, 2 << 32 | 0b1101)
    raw_pointers = tuple(("<Q", offset, 0x1F142476180 + offset)
                         for offset in mesh57_profile.SECTION_POINTERS if offset != 0x38)
    t57 = "targets 1 28 dsv 45 writable 1 samples 1 0\n"
    current, _ = capture(folder / "current", t57=t57, desc_fields=extended + (presence,))
    controls = {
        # The earlier normalization left +0x160 zero.
        "earlier": extended,
        # Raw, with a section pointer; its allocation address happens to read as layout 2.
        "raw": extended + (("<Q", 0x38, 0x10020000), ("<Q", 0x160, 0x230030000)),
        # Review of 2796f82e: zero section pointer, raw record pointers and raw allocation addresses, the first
        # of which reads as layout 2. The runtime leaves this record raw.
        "zero-section-raw": extended + raw_pointers + (("<Q", 0x160, 0x230030000), ("<Q", 0x2C0, 0x240040000)),
        "reserved-bits": extended + (("<Q", 0x160, 2 << 32 | 1 << 20 | 0b1101),),
        "allocation-kept": extended + (presence, ("<Q", 0x2C0, 0x240040000)),
        "pointer-not-relative": extended + (presence, ("<Q", 0x78, 0x1F142476180)),
        "section-not-zero": extended + (presence, ("<Q", 0x38, 0x40)),
    }
    state = complete_review(mesh57_profile_draft.build_draft(current))
    reviewed = folder / "reviewed.json"
    reviewed.write_text(json.dumps(state), encoding="utf-8")
    output = folder / "profiles"
    output.mkdir()
    result = run(TOOL, current, reviewed, output)
    assert result.returncode == 0, result.stderr
    assert [path.name for path in output.iterdir()] == [current.name[4:-4] + ".mesh57-state"]
    for name, fields in controls.items():
        archive, _ = capture(folder / name, t57=t57, desc_fields=fields)
        result = run(TOOL, archive, reviewed, output)
        assert result.returncode == 1 and "variant is not looked up" in result.stderr, (name, result.stderr)
        refused(mesh57_profile_draft.build_draft, "variant is not looked up", archive)
    assert len(list(output.iterdir())) == 1



def check_mesh_only_normalization(folder):
    # Without a pixel stage, +0x30 and +0x38 are zero and the records are relative to +0x78: the helper
    # writes layout 3 and clears +0x78, +0x160's allocation and +0x2c0 (slots +0x1d8 and +0x1c8 here).
    extended = (("<I", 0x11C, 0x04010000), ("<I", 0x27C, 0x04010000), ("<Q", 0x1D8, 0x1E0))
    t57 = "targets 0 dsv 55 writable 1 samples 1 0\n"
    current, _ = capture(folder / "current", ps=b"", state_a=block_a(0x66), t57=t57,
                         desc_fields=extended + (("<Q", 0x160, 3 << 32 | 0x44),))
    # A raw mesh-only descriptor keeps +0x78 and the allocation addresses; this one reads as layout 3.
    raw, _ = capture(folder / "raw", ps=b"", state_a=block_a(0x66), t57=t57,
                     desc_fields=extended + (("<Q", 0x78, 0x310020000), ("<Q", 0x160, 0x330030000),
                                             ("<Q", 0x2C0, 0x330030000)))
    # Layout 3 is only written without a pixel stage, and layout 2 only with one.
    pixel, _ = capture(folder / "pixel", t57="targets 1 28 dsv 45 writable 1 samples 1 0\n",
                       desc_fields=extended + (("<Q", 0x160, 3 << 32 | 0x44),))
    no_pixel, _ = capture(folder / "no-pixel", ps=b"", state_a=block_a(0x66), t57=t57,
                          desc_fields=extended + (("<Q", 0x160, 2 << 32 | 0x44),))
    # The base +0x78 relocates to zero; a kept value within 2 GiB is not the normalized shape.
    kept_base, _ = capture(folder / "kept-base", ps=b"", state_a=block_a(0x66), t57=t57,
                           desc_fields=extended + (("<Q", 0x78, 0x40), ("<Q", 0x160, 3 << 32 | 0x44)))
    reviewed = folder / "reviewed.json"
    reviewed.write_text(json.dumps(complete_review(mesh57_profile_draft.build_draft(current), version=1)),
                        encoding="utf-8")
    output = folder / "profiles"
    output.mkdir()
    result = run(TOOL, current, reviewed, output)
    assert result.returncode == 0, result.stderr
    assert [path.name for path in output.iterdir()] == [current.name[4:-4] + ".mesh57-state"]
    for archive in (raw, pixel, no_pixel, kept_base):
        refused(mesh57_profile_draft.build_draft, "variant is not looked up", archive)
    result = run(TOOL, raw, reviewed, output)
    assert result.returncode == 1 and "variant is not looked up" in result.stderr, result.stderr
    assert len(list(output.iterdir())) == 1


def main():
    compiler = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    dxc = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    check_classification()
    check_depth_decode()
    check_blend_words()
    with tempfile.TemporaryDirectory(prefix="mesh57-profile-") as temporary:
        root = Path(temporary)
        check_color_draft(root / "draft")
        check_color_review(root / "review", compiler, dxc)
        check_mismatches(root / "mismatch")
        check_sidecar_refusals(root / "sidecar")
        check_depth_only(root / "depth")
        check_census(root / "census")
        check_earlier_normalization(root / "normalization")
        check_mesh_only_normalization(root / "mesh-only")
    print("slot 57 profile draft, review, depth-only and refusal checks passed")


if __name__ == "__main__":
    main()
