"""Draft or build a slot-57 profile from a fixed creation capture.

Use the field names in this script and numeric D3D12/DXGI values. The
check_profile_writer fixture in tests/native_direct_mesh_check.py shows a
complete example. List one blend record per RTV format. Unused RTV and
blend slots are zero-filled. Versions 2–6 require pixel, 3–6 constant,
4–6 views, and 5–6 heap_sgpr. An empty .ps57 is a depth-only profile: it
has no RTV formats or blend targets, needs enabled depth writes and a typed
DSV format, and versions 2–5 carry a zeroed pixel record.

``--draft ARCHIVE DRAFT_JSON`` writes a draft with the depth-stencil and
blend fields decoded from state block A and the attachments read from the
adjacent .t57 sidecar when it exists. Fields the capture does not locate
stay null. ``--check ARCHIVE REVIEWED_JSON`` lists every field that still
needs review and every field whose reviewed value disagrees with the
capture, without writing a profile.
"""
import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import disasm_rdna2 as disasm

from gfx2hlsl import Unsupported, fnv, mesh57_key, parse_root


PROFILE_PREFIX = struct.Struct("<8s6I")
RASTERIZER_OFFSET = 384  # From the start of Mesh57Profile.

# DXGI_FORMAT_D32_FLOAT_S8X24_UINT, D32_FLOAT, D24_UNORM_S8_UINT, D16_UNORM.
TYPED_DSV_FORMATS = (20, 40, 45, 55)

MESH_FIELDS = "threads vertices primitives topology group_stride wave_size"
RASTERIZER_FIELDS = ("fill_mode cull_mode front_ccw depth_bias depth_bias_clamp slope_scaled_depth_bias "
                     "depth_clip multisample antialiased_line forced_sample_count conservative_raster")
BLEND_TARGET_FIELDS = ("blend_enable logic_op_enable src dest op src_alpha dest_alpha op_alpha logic_op "
                       "write_mask")
PIXEL_FIELDS = "enable address wave_size"
CONSTANT_FIELDS = "sgpr root_parameter count"

MESH_LAYOUT_OFFSET = 0x004
MESH_LAYOUT_TAG = 6
MESH_DEPTH_OFFSET = 0x10C
DEPTH_WORDS = struct.Struct("<4I")
MESH_BLEND_OFFSET = 0x124
BLEND_WORDS = struct.Struct("<8I")

# D3D12_BLEND by guest BlendOp, without the optional alpha blend factor feature.
BLEND_FACTORS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 0, 14, 15, 16, 17, 18, 19)
ALPHA_FORMS = {3: 5, 4: 6, 9: 7, 10: 8, 16: 18, 17: 19}
# D3D12_BLEND_OP for guest ADD, SUBTRACT, MIN, MAX and REVERSE_SUBTRACT.
BLEND_OPS = (1, 2, 4, 5, 3)
TARGET_TUPLE = re.compile(
    r"targets ([0-8])((?: [0-9]+){0,8}) dsv ([0-9]+) writable ([01]) samples ([0-9]+) ([0-9]+)")


# Record pointers normalize_mesh57_descriptor (mesh57_profile.h) requires within 2 GiB of the base and
# stores relative to it: the section pointer at +0x38 with a pixel stage (layout 2), +0x78 without (layout 3).
SECTION_POINTERS = (0x38, 0x78, 0x120, 0x128, 0x168, 0x178, 0x280, 0x288, 0x2C8, 0x2D8)
PRESENCE_LAYOUT_2 = 2 << 32
PRESENCE_LAYOUT_3 = 3 << 32


def is_extended(desc):
    return struct.unpack_from("<I", desc, 0x11C)[0] == 0x04010000 == struct.unpack_from("<I", desc, 0x27C)[0]


def normalized_extended(desc, pixel):
    """Whether an extended descriptor has the exact shape the runtime's normalization leaves.

    The runtime names a profile by the variant of the normalized descriptor. Only that shape is stable: the
    section pointer is zero, the other required record pointers are base-relative (signed, within 2 GiB),
    +0x160 holds the layout (2 with a pixel stage, 3 without, whose base +0x78 is then zero) with presence
    bits 0..7 and nothing else, and the allocation word +0x2C0 is zero.
    A raw descriptor keeps process addresses; the earlier normalization left +0x160 zero. The archive holds
    no raw bytes to normalize again.
    """
    relative = all(abs(struct.unpack_from("<q", desc, offset)[0]) <= 0x7FFFFFFF for offset in SECTION_POINTERS)
    presence, allocation = (struct.unpack_from("<Q", desc, offset)[0] for offset in (0x160, 0x2C0))
    zero = all(struct.unpack_from("<Q", desc, offset)[0] == 0 for offset in ((0x38,) if pixel else (0x38, 0x78)))
    layout = PRESENCE_LAYOUT_2 if pixel else PRESENCE_LAYOUT_3
    return zero and relative and presence & ~0xFF == layout and allocation == 0


def read_creation(archive, request=None):
    data = archive.read_bytes()
    if len(data) < 20:
        raise ValueError("truncated fixed creation archive")
    key, desc_size, a_size, b_size = struct.unpack_from("<Q3I", data)
    end_desc = 20 + desc_size
    end_a = end_desc + a_size
    if desc_size != 0x300 or max(a_size, b_size) > 0x1000 or len(data) != end_a + b_size:
        raise ValueError("creation archive lengths disagree")
    if request is None:
        request = archive.with_name(f"req_{key:016x}.ps57")
    ms, ps, root = (request.with_suffix(ext).read_bytes() for ext in (".m57", ".ps57", ".root"))
    if request.name != f"req_{key:016x}.ps57" or mesh57_key(ms, ps, root) != key:
        raise ValueError("raw MS, PS or creation root disagrees with request key")
    desc, a, b = data[20:end_desc], data[end_desc:end_a], data[end_a:]
    fields = struct.unpack_from("<15Q", desc)
    if (any(fields[i] for i in (0, 1, 3, 5, 9, 10, 13)) or
            (fields[2], fields[4], fields[6], fields[14]) != (len(a), len(b), len(ps), len(ms))):
        raise ValueError("normalized mesh descriptor disagrees with request and state lengths")
    if is_extended(desc) and not normalized_extended(desc, bool(fields[6])):
        raise ValueError("extended mesh descriptor is raw or from an earlier normalization, so its variant is not "
                         "looked up; capture it again with X2W_MESH57_CAPTURE_STATE=1 on a build with the presence "
                         "word (a descriptor that stays raw is a layout normalize_mesh57_descriptor does not know)")
    variant = key
    for part in (desc, a, b):
        variant = fnv(part, fnv(struct.pack("<Q", len(part)), variant))
    if archive.name != f"req_{variant:016x}.s57":
        raise ValueError("fixed-state variant disagrees with archive name")
    return variant, (desc, a, b, root, ms, ps)


def validate_stage_lengths(root, ms, ps):
    if not root or not ms or max(map(len, (root, ms, ps))) > 1 << 20 or len(ms) % 4 or len(ps) % 4:
        raise ValueError("invalid creation root or shader lengths")


def has_mesh_layout(block):
    return (len(block) >= MESH_LAYOUT_OFFSET + 4 and
            struct.unpack_from("<I", block, MESH_LAYOUT_OFFSET)[0] == MESH_LAYOUT_TAG)


def bits(word, lo, hi):
    return (word >> lo) & ((1 << (hi - lo + 1)) - 1)


def stencil_op(op, opval):
    # Guest encodings mapped to D3D12 KEEP, ZERO, REPLACE, INCR_SAT, DECR_SAT,
    # INVERT, INCR and DECR. Add and subtract can only use a step of one.
    desktop_ops = {0: 1, 1: 2, 3: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8}
    if op in desktop_ops and (op not in (5, 6, 8, 9) or opval == 1):
        return desktop_ops[op]
    raise ValueError("stencil op without a D3D12 form (ONES, REPLACE_OP, logic op, or add / subtract by other than one)")


def stencil_face(control, lo, compare, opval):
    return {
        "fail": stencil_op(bits(control, lo, lo + 3), opval),
        "pass": stencil_op(bits(control, lo + 4, lo + 7), opval),
        "depth_fail": stencil_op(bits(control, lo + 8, lo + 11), opval),
        "func": compare + 1,
    }


def decode_mesh_depth_stencil(block):
    """Decode the mesh-layout words with the rules of pipeline_state_decode.h."""
    if len(block) < MESH_LAYOUT_OFFSET + 4:
        raise ValueError("state block A too short for the mesh layout tag")
    if not has_mesh_layout(block):
        raise ValueError("draft requires mesh layout tag 6 in state block A")
    if len(block) < MESH_DEPTH_OFFSET + DEPTH_WORDS.size:
        raise ValueError("state block A too short for the mesh depth-stencil words")
    depth, stencil, refmask, refmask_bf = DEPTH_WORDS.unpack_from(block, MESH_DEPTH_OFFSET)
    if bits(depth, 30, 31):
        raise ValueError("colour writes tied to the depth result (DB_DEPTH_CONTROL bits 30-31)")

    depth_enable = bits(depth, 1, 1)
    stencil_enable = bits(depth, 0, 0)
    stencil_ref = None
    if stencil_enable:
        front = stencil_face(stencil, 0, bits(depth, 8, 10), bits(refmask, 24, 31))
        back = front.copy()
        if bits(depth, 7, 7):
            back = stencil_face(stencil, 12, bits(depth, 20, 22), bits(refmask_bf, 24, 31))
            if bits(refmask_bf, 0, 23) != bits(refmask, 0, 23):
                raise ValueError("front and back stencil masks or reference differ")
        read_mask = bits(refmask, 8, 15)
        write_mask = bits(refmask, 16, 23)
        stencil_ref = bits(refmask, 0, 7)
    else:
        read_mask = write_mask = 0xFF
        front = {"fail": 1, "depth_fail": 1, "pass": 1, "func": 8}
        back = front.copy()
    if bits(depth, 3, 3):
        raise ValueError("depth bounds enabled (DB_DEPTH_CONTROL bit 3)")
    return {
        "depth_enable": depth_enable,
        "depth_write_mask": depth_enable & bits(depth, 2, 2),
        "depth_func": bits(depth, 4, 6) + 1 if depth_enable else 8,
        "stencil_enable": stencil_enable,
        "stencil_read_mask": read_mask,
        "stencil_write_mask": write_mask,
        "front_face": front,
        "back_face": back,
    }, stencil_ref


def blend_factor(op, *, alpha=False):
    if op in (19, 20):
        if alpha:
            # CONSTANT_ALPHA reads the blend constant's alpha in these slots.
            return 14 if op == 19 else 15  # BLEND_FACTOR / INV_BLEND_FACTOR
        raise ValueError("CONSTANT_ALPHA factor without alpha blend factor support")
    if op in (11, 12):
        raise ValueError("BOTH_SRC_ALPHA / BOTH_INV_SRC_ALPHA factor")
    if op >= len(BLEND_FACTORS):
        raise ValueError("unknown blend factor")
    return BLEND_FACTORS[op]


def decode_blend_word(word):
    """Mirror cb_blend.h and the slot 57 caller's alpha_factor_supported=false."""
    if not bits(word, 30, 30):
        return dict(blend_enable=False, src=2, dest=1, op=1, src_alpha=2, dest_alpha=1, op_alpha=1)

    color_src, color_op, color_dest = bits(word, 0, 4), bits(word, 5, 7), bits(word, 8, 12)
    if bits(word, 29, 29):
        alpha_src, alpha_op, alpha_dest = bits(word, 16, 20), bits(word, 21, 23), bits(word, 24, 28)
    else:
        alpha_src, alpha_op, alpha_dest = color_src, color_op, color_dest

    src, dest = blend_factor(color_src), blend_factor(color_dest)
    src_alpha, dest_alpha = blend_factor(alpha_src, alpha=True), blend_factor(alpha_dest, alpha=True)
    if max(color_op, alpha_op) >= len(BLEND_OPS):
        raise ValueError("unknown combine function")
    op, op_alpha = BLEND_OPS[color_op], BLEND_OPS[alpha_op]
    if ((op in (4, 5) and (src, dest) != (2, 2)) or
            (op_alpha in (4, 5) and (src_alpha, dest_alpha) != (2, 2))):
        raise ValueError("MIN / MAX with factors other than ONE")
    return dict(blend_enable=True, src=src, dest=dest, op=op,
                src_alpha=ALPHA_FORMS.get(src_alpha, src_alpha),
                dest_alpha=ALPHA_FORMS.get(dest_alpha, dest_alpha), op_alpha=op_alpha)


def decode_mesh_blend(block):
    """Decode all eight CB_BLENDn_CONTROL words; the caller already checked layout tag 6."""
    if len(block) < MESH_BLEND_OFFSET + BLEND_WORDS.size:
        raise ValueError("state block A too short for the mesh blend words")
    targets = []
    target0_dual_source = False
    for index, word in enumerate(BLEND_WORDS.unpack_from(block, MESH_BLEND_OFFSET)):
        try:
            target = decode_blend_word(word)
            dual_source = any(target[field] in (16, 17, 18, 19)
                              for field in ("src", "dest", "src_alpha", "dest_alpha"))
            if index == 0:
                target0_dual_source = dual_source
            elif target["blend_enable"]:
                if dual_source:
                    raise ValueError("dual-source factor on a target other than 0")
                if target0_dual_source:
                    raise ValueError("dual-source blend on target 0 with another blending target")
        except ValueError as error:
            raise ValueError(f"CB_BLEND{index}_CONTROL 0x{word:08x}: {error}") from error
        targets.append(target)
    return targets


def read_targets(sidecar):
    """One distinct .t57 attachment tuple, or None when the file or a tuple is absent."""
    try:
        lines = sidecar.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None

    observations = {}
    overflow = None
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        marker = re.fullmatch(r"overflow ([1-9][0-9]*)", line)
        if marker and overflow is None:
            overflow = marker[1]
            continue
        match = TARGET_TUPLE.fullmatch(line)
        if not match or overflow is not None:
            raise ValueError(f"invalid attachment tuple or overflow marker in {sidecar.name} line {number}")
        rtvs = tuple(map(int, match[2].split()))
        dsv, writable, count, quality = map(int, match.group(3, 4, 5, 6))
        if (len(rtvs) != int(match[1]) or 0 in rtvs or not count or
                (not dsv and writable) or max((*rtvs, dsv, count, quality)) > 0xFFFFFFFF):
            raise ValueError(f"invalid attachment values in {sidecar.name} line {number}")
        observations[rtvs, dsv, writable, count, quality] = line

    if len(observations) > 1 or overflow is not None:
        details = list(observations.values())
        if overflow is not None:
            details.append(f"overflow {overflow}")
        raise ValueError(f"conflicting attachment observations in {sidecar.name}: " + "; ".join(details))
    return next(iter(observations), None)


def read_captured_state(sidecar, block_a, ps, *, require_mesh_layout=False):
    captured = {}
    stencil_ref = None
    mesh_layout = has_mesh_layout(block_a)
    if mesh_layout or require_mesh_layout:
        captured["depth_stencil"], stencil_ref = decode_mesh_depth_stencil(block_a)
    observations = read_targets(sidecar)
    if observations is not None:
        rtvs, dsv, _, count, quality = observations
        captured.update(rt_formats=list(rtvs), depth_format=dsv, samples=dict(count=count, quality=quality))
        if mesh_layout:
            targets = decode_mesh_blend(block_a)[:len(rtvs) if ps else 0]
            captured["blend"] = dict(independent=any(target != targets[0] for target in targets[1:]),
                                     targets=targets)
    return captured, stencil_ref, observations


def classify_pixel(ps):
    """Name the exports a raw pixel program reaches; no title bytes are retained."""
    if not ps:
        return dict(kind="empty", color_targets=[], depth_export=False, null_exports=0, param_exports=[])
    try:
        instructions = disasm.disassemble_binary(ps, "slot57-ps")
    except Exception as error:  # disasm has no single exception type for a malformed stream
        raise ValueError(f"pixel shader disassembly failed: {error}") from error
    targets = []
    for instruction in instructions:
        if instruction.get("opcode") != "exp":
            continue
        assembly = instruction.get("assembly", "")
        fields = assembly.split()
        if len(fields) < 2 or fields[0] != "exp":
            raise ValueError(f"unrecognized pixel export at byte {instruction.get('offset')}")
        targets.append(fields[1])
    color = sorted({int(target[3:]) for target in targets if re.fullmatch(r"mrt[0-7]", target)})
    params = sorted({int(target[5:]) for target in targets if re.fullmatch(r"param[0-9]+", target)})
    depth_export = "mrtz" in targets
    null_exports = targets.count("null")
    if color:
        kind = "color"
    elif depth_export:
        kind = "depth"
    elif params:
        kind = "param"
    elif null_exports:
        kind = "null"
    else:
        kind = "none"
    return dict(kind=kind, color_targets=color, depth_export=depth_export,
                null_exports=null_exports, param_exports=params)


def stage_consistency(stage, depth_stencil, observations, ps):
    """Refuse a stage/attachment pair that cannot describe the same pipeline."""
    if observations is None:
        return []
    rtvs, dsv, writable, _, _ = observations
    count = len(rtvs)
    issues = []
    if stage["kind"] == "empty" and count:
        issues.append(f"empty .ps57 but the .t57 tuple has {count} target(s)")
    elif stage["kind"] == "color":
        if not count:
            issues.append("pixel shader exports mrtN but the .t57 tuple has no targets")
        elif max(stage["color_targets"]) >= count:
            issues.append(f"pixel shader exports mrt{max(stage['color_targets'])} but the tuple has {count} target(s)")
    elif stage["kind"] in ("null", "none", "param") and count:
        issues.append(f"pixel shader has no color export but the tuple has {count} target(s)")
    if dsv == 0 and depth_stencil["depth_enable"]:
        issues.append("depth is enabled but the .t57 tuple has no DSV")
    if dsv == 0 and stage["depth_export"]:
        issues.append("pixel shader exports depth but the .t57 tuple has no DSV")
    if dsv and depth_stencil["depth_write_mask"] and not writable:
        issues.append("depth writes are enabled but the .t57 tuple's DSV is not writable")
    if count == 0 and dsv == 0:
        issues.append("the .t57 tuple has neither a color target nor a DSV")
    if not ps:
        if not depth_stencil["depth_enable"] or depth_stencil["depth_write_mask"] != 1:
            issues.append("empty .ps57 requires enabled depth writes")
        if dsv not in TYPED_DSV_FORMATS:
            issues.append("empty .ps57 requires a typed DSV format")
    return issues


def capture_mismatches(captured, reviewed, path):
    if isinstance(captured, dict) and isinstance(reviewed, dict):
        for name, value in captured.items():
            yield from capture_mismatches(value, reviewed.get(name), f"{path}.{name}")
    elif isinstance(captured, list) and isinstance(reviewed, list) and len(captured) == len(reviewed):
        for index, (expected, actual) in enumerate(zip(captured, reviewed)):
            yield from capture_mismatches(expected, actual, f"{path}[{index}]")
    elif captured != reviewed:
        yield path


def null_paths(value, path):
    if value is None:
        yield path
    elif isinstance(value, dict):
        for name, field in value.items():
            yield from null_paths(field, f"{path}.{name}")
    elif isinstance(value, list):
        for index, field in enumerate(value):
            yield from null_paths(field, f"{path}[{index}]")


def require_reviewed_values(value, path):
    missing = list(null_paths(value, path))
    if missing:
        raise ValueError(f"profile is incomplete: {len(missing)} unreviewed field(s): " + ", ".join(missing))


def require_fields(record, names, label):
    required = set(names.split())
    if not isinstance(record, dict):
        raise ValueError(f"{label} must be an object")
    missing, extra = required - record.keys(), record.keys() - required
    if missing or extra:
        raise ValueError(f"{label} fields disagree (missing {sorted(missing)}, unexpected {sorted(extra)})")


def pack_record(record, label, fmt, names):
    require_fields(record, names, label)
    values = [record[name] for name in names.split()]
    if any(type(value) is float and not math.isfinite(value) for value in values):
        raise ValueError(f"nonfinite value in {label}")
    try:
        return struct.pack("<" + fmt, *values)
    except (struct.error, OverflowError) as error:
        raise ValueError(f"invalid {label}: {error}") from error


def fixed_state(state, depth_only=False):
    mesh = state["mesh"]
    entry = pack_record(mesh, "mesh", "6I", MESH_FIELDS)
    if not (1 <= mesh["threads"] <= 128 and 1 <= mesh["vertices"] <= 256 and
            1 <= mesh["primitives"] <= 256 and mesh["topology"] == 2 and mesh["wave_size"] in (32, 64)):
        raise ValueError("unsupported mesh group, output dimensions, topology or wave size")
    formats = state["rt_formats"]
    if not isinstance(formats, list) or (not depth_only and not 1 <= len(formats) <= 8):
        raise ValueError("expected one to eight RTV formats")
    if depth_only and len(formats) != 0:
        raise ValueError("depth-only profile has color targets")
    blend = state["blend"]
    require_fields(blend, "alpha_to_coverage independent targets", "blend")
    targets = blend["targets"]
    if not isinstance(targets, list) or len(targets) != len(formats):
        raise ValueError("expected a blend target for each RTV format")
    out = entry + struct.pack("<2I", blend["alpha_to_coverage"], blend["independent"])
    for target in targets:
        out += pack_record(target, "blend target", "9IB3x", BLEND_TARGET_FIELDS)
    if depth_only:
        # Match the native depth fixture's disabled blend state (ONE/ZERO, ADD, NOOP, all channels).
        out += struct.pack("<9IB3x", 0, 0, 2, 1, 1, 2, 1, 1, 4, 15)
    out += bytes(RASTERIZER_OFFSET - PROFILE_PREFIX.size - len(out))
    out += pack_record(state["rasterizer"], "rasterizer", "3Ii2f5I",
                       RASTERIZER_FIELDS)
    depth = state["depth_stencil"]
    fields = "depth_enable depth_write_mask depth_func stencil_enable stencil_read_mask stencil_write_mask"
    require_fields(depth, fields + " front_face back_face", "depth_stencil")
    out += pack_record({name: depth[name] for name in fields.split()}, "depth_stencil", "4I2B2x", fields)
    if depth_only:
        if not depth["depth_enable"] or depth["depth_write_mask"] != 1:
            raise ValueError("depth-only profile requires enabled depth writes")
        if state["depth_format"] not in TYPED_DSV_FORMATS:
            raise ValueError("depth-only profile requires a typed DSV format")
    for face in ("front_face", "back_face"):
        out += pack_record(depth[face], face, "4I", "fail depth_fail pass func")
    samples = state["samples"]
    sample_bytes = pack_record(samples, "samples", "3I", "count quality mask")
    if (((depth["depth_enable"] or depth["stencil_enable"]) and state["depth_format"] == 0) or
            (samples["count"], samples["quality"], samples["mask"]) != (1, 0, 0xffffffff)):
        raise ValueError("unsupported fixed attachment or sample state")
    out += struct.pack("<10I", *formats, *([0] * (8 - len(formats))), len(formats), state["depth_format"])
    return out + sample_bytes


def extensions(state, version, root, depth_only=False):
    if depth_only and version == 6:
        raise ValueError("depth-only profile cannot use pixel heap version 6")
    signature = parse_root(root)
    heap_flags = signature["flags"] & 0xc00
    if ((version < 3 and (heap_flags or signature["params"])) or
            (version >= 3 and not heap_flags) or (version >= 5 and not heap_flags & 0x400)):
        raise ValueError("creation root disagrees with profile version")
    out = b""
    if version >= 2:
        pixel = state["pixel"]
        out += pack_record(pixel, "pixel", "3I", PIXEL_FIELDS)
        if depth_only:
            if any(pixel.values()):
                raise ValueError("depth-only profile contains pixel entry metadata")
        elif pixel["address"] > 0xffff or pixel["enable"] & ~pixel["address"] or pixel["wave_size"] not in (32, 64):
            raise ValueError("invalid reviewed pixel entry")
    if version >= 3:
        constant = state["constant"]
        out += pack_record(constant, "constant", "3I", CONSTANT_FIELDS)
        if constant["root_parameter"] >= 16 or not 1 <= constant["count"] <= 8:
            raise ValueError("invalid MS constant mapping")
    if version >= 4:
        views = state["views"]
        if not isinstance(views, list) or not 1 <= len(views) <= 15:
            raise ValueError("invalid MS view entry count")
        out += struct.pack("<I", len(views))
        for view in views:
            out += pack_record(view, "view", "3I", "sgpr root_parameter root_address")
            if view["root_address"] > 1:
                raise ValueError("invalid MS view mapping")
    if version >= 5:
        out += struct.pack("<I", state["heap_sgpr"])
    return out


def build_profile(archive, state):
    if isinstance(state, dict) and "review_required" in state:
        raise ValueError("profile is incomplete: review_required marker must be removed after review")
    require_reviewed_values(state, "profile")
    version = state.get("version") if isinstance(state, dict) else None
    if type(version) is not int or not 1 <= version <= 6:
        raise ValueError("expected profile version 1 through 6")
    sections = "version mesh blend rasterizer depth_stencil rt_formats depth_format samples"
    extra_sections = "pixel constant views heap_sgpr".split()[:version - 1]
    require_fields(state, " ".join([sections, *extra_sections]), "profile")
    variant, parts = read_creation(archive)
    root, ms, ps = parts[3:]
    validate_stage_lengths(root, ms, ps)
    captured, _, observations = read_captured_state(archive.with_suffix(".t57"), parts[1], ps)
    if "depth_stencil" in captured:
        inconsistent = stage_consistency(classify_pixel(ps), captured["depth_stencil"], observations, ps)
        if inconsistent:
            raise ValueError("capture is inconsistent: " + "; ".join(inconsistent))
    mismatches = [path for section, value in captured.items()
                  for path in capture_mismatches(value, state[section], section)]
    if mismatches:
        raise ValueError("reviewed state disagrees with capture: " + ", ".join(mismatches))
    depth_only = not ps
    header = PROFILE_PREFIX.pack(f"X2WM57{version}".encode("ascii"), *map(len, parts))
    header += fixed_state(state, depth_only)
    assert len(header) == 532  # Mesh57Profile in src/startup_stubs/mesh57_profile.h
    return (f"{variant:016x}.mesh57-state",
            header + extensions(state, version, root, depth_only) + b"".join(parts))


def unique_fields(pairs):
    record = {}
    for name, value in pairs:
        if name in record:
            raise ValueError(f"duplicate reviewed field {name}")
        record[name] = value
    return record


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("--draft", "--check", "--census"):
        from mesh57_profile_draft import draft_main
        raise SystemExit(draft_main(sys.argv[1:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="req_<variant>.s57 beside its .m57, .ps57 and .root companions")
    parser.add_argument("reviewed_state", type=Path, help="JSON record with explicitly reviewed desktop and entry fields")
    parser.add_argument("output_dir", type=Path, help="existing directory to publish <variant>.mesh57-state")
    args = parser.parse_args()
    try:
        state = json.loads(args.reviewed_state.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
        name, profile = build_profile(args.archive, state)
        output = args.output_dir / name
        with tempfile.TemporaryDirectory(dir=args.output_dir) as staging:
            staged = Path(staging) / name
            staged.write_bytes(profile)
            staged.replace(output)
    except (OSError, ValueError, Unsupported, struct.error) as error:
        parser.exit(1, f"{error}\n")
    print(output)


if __name__ == "__main__":
    main()
