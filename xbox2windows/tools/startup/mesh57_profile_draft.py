"""Draft a slot-57 review record from a fixed creation capture.

The capture and its adjacent .t57 sidecar hold the measured state block A,
the attachments and the two shaders. This tool decodes only the fields whose
register meanings are established (depth-stencil, blend, RTV/DSV formats and
samples), records where each value came from, and leaves every other field
null for a reviewer. It never copies SHA/bytecode into the review record.

``mesh57_profile.py --check`` lists every unresolved field and every
reviewed value that disagrees with the capture. A profile is written only
after those lists are empty.
"""
import argparse
import json
from pathlib import Path
import struct
import sys

from mesh57_profile import (
    BLEND_TARGET_FIELDS,
    CONSTANT_FIELDS,
    MESH_BLEND_OFFSET,
    MESH_FIELDS,
    PIXEL_FIELDS,
    RASTERIZER_FIELDS,
    Unsupported,
    build_profile,
    capture_mismatches,
    classify_pixel,
    read_captured_state,
    read_creation,
    stage_consistency,
    validate_stage_lengths,
)

BASE_SECTIONS = ("version", "mesh", "blend", "rasterizer", "depth_stencil", "rt_formats",
                 "depth_format", "samples")
OPTIONAL_SECTIONS = {"pixel": 2, "constant": 3, "views": 4, "heap_sgpr": 5}
METADATA = ("review_required", "provenance", "capture")


def require_fields(record, names, label):
    """Exact object keys, reused by the reviewer and the draft tests."""
    required = set(names.split())
    if not isinstance(record, dict):
        raise ValueError(f"{label} must be an object")
    missing, extra = required - record.keys(), record.keys() - required
    if missing or extra:
        raise ValueError(f"{label} fields disagree (missing {sorted(missing)}, unexpected {sorted(extra)})")


def analyze(archive):
    variant, parts = read_creation(archive)
    desc, block_a, block_b, root, ms, ps = parts
    validate_stage_lengths(root, ms, ps)
    sidecar = archive.with_suffix(".t57")
    captured, stencil_ref, observations = read_captured_state(sidecar, block_a, ps, require_mesh_layout=True)
    stage = classify_pixel(ps)
    issues = stage_consistency(stage, captured["depth_stencil"], observations, ps)
    return dict(variant=variant, parts=parts, block_a=block_a, block_b=block_b, root=root, ms=ms, ps=ps,
                sidecar=sidecar, captured=captured, stencil_ref=stencil_ref, observations=observations,
                stage=stage, issues=issues)


def record_provenance(provenance, path, value, source, reason):
    if isinstance(value, dict):
        for name, field in value.items():
            record_provenance(provenance, f"{path}.{name}", field, source, reason)
    else:
        provenance[path] = {"source": source, "reason": reason}


def draft_blend(blend, ps, sidecar, provenance):
    independent, targets = blend["independent"], blend["targets"]
    unlocated = "not located in the capture"
    record_provenance(provenance, "blend.alpha_to_coverage", None, None, unlocated)
    record_provenance(provenance, "blend.independent", independent, f"state block A and {sidecar.name}",
                      "Compared decoded blend controls for the selected render targets.")
    if not targets:
        source, reason = ((sidecar.name, "Observed zero render targets.") if ps else
                          (".ps57", "The pixel shader is empty."))
        record_provenance(provenance, "blend.targets", targets, source, reason)
    for index, target in enumerate(targets):
        path = f"blend.targets[{index}]"
        offset = MESH_BLEND_OFFSET + 4 * index
        record_provenance(provenance, path, target, f"state block A +0x{offset:X} (layout 6)",
                          f"Decoded CB_BLEND{index}_CONTROL.")
        missing = dict(write_mask=None, logic_op=None, logic_op_enable=None)
        record_provenance(provenance, path, missing, None, unlocated)
        target.update(missing)
    return dict(alpha_to_coverage=None, independent=independent, targets=targets)


def build_draft(archive):
    analysis = analyze(archive)
    if analysis["issues"]:
        raise ValueError("capture is inconsistent: " + "; ".join(analysis["issues"]))
    captured = analysis["captured"]
    observations = analysis["observations"]
    sidecar = analysis["sidecar"]
    ps = analysis["ps"]
    depth_stencil = captured["depth_stencil"]
    draft = {
        "version": None,
        "mesh": dict.fromkeys(MESH_FIELDS.split()),
        "blend": None,
        "rasterizer": dict.fromkeys(RASTERIZER_FIELDS.split()),
        "depth_stencil": depth_stencil,
        "rt_formats": None,
        "depth_format": None,
        "samples": {"count": None, "quality": None, "mask": None},
        "pixel": dict.fromkeys(PIXEL_FIELDS.split()),
        "constant": dict.fromkeys(CONSTANT_FIELDS.split()),
        "views": None,
        "heap_sgpr": None,
        "review_required": True,
        "capture": {
            "pixel_stage": analysis["stage"]["kind"],
            "color_targets": analysis["stage"]["color_targets"],
            "depth_export": analysis["stage"]["depth_export"],
            "sidecar": sidecar.exists(),
            "rtv_count": None if observations is None else len(observations[0]),
            "depth_writable": None if observations is None else observations[2],
            "sample_count": None if observations is None else observations[3],
            "sample_quality": None if observations is None else observations[4],
        },
    }
    provenance = {}
    unresolved = {
        "version": "Review the creation root and entry mappings to select a version.",
        "mesh": "Review mesh entry metadata and topology.",
        "rasterizer": "The capture has no established rasterizer field mapping.",
        "pixel": "Review pixel entry metadata if the chosen version requires it.",
        "constant": "Review root constant mapping if the chosen version requires it.",
        "views": "Review root view mappings if the chosen version requires them.",
        "heap_sgpr": "Review the resource heap mapping if the chosen version requires it.",
    }
    if not ps:
        draft["pixel"] = dict(enable=0, address=0, wave_size=0)
        unresolved["pixel"] = "The .ps57 is empty; versions 2-5 require a zeroed pixel entry."
    for section, reason in unresolved.items():
        record_provenance(provenance, section, draft[section], None, reason)
    record_provenance(provenance, "depth_stencil", depth_stencil, "state block A +0x10C..+0x118 (layout 6)",
                      "Decoded DB_DEPTH_CONTROL, DB_STENCIL_CONTROL and DB_STENCILREFMASK/_BF.")
    if analysis["stencil_ref"] is not None:
        provenance["depth_stencil.stencil_enable"]["reason"] += (
            f" The captured reference is 0x{analysis['stencil_ref']:02x}. "
            "Verify the native draw uses this command-list reference.")
    if observations is None:
        for field in ("blend", "rt_formats", "depth_format", "samples.count", "samples.quality"):
            provenance[field] = {"source": sidecar.name, "reason": "No attachment tuple was observed."}
    else:
        rtvs, _, writable, _, _ = observations
        draft["blend"] = draft_blend(captured["blend"], ps, sidecar, provenance)
        draft["rt_formats"] = captured["rt_formats"]
        draft["depth_format"] = captured["depth_format"]
        draft["samples"].update(captured["samples"])
        provenance["rt_formats"] = {"source": sidecar.name, "reason": f"Observed {len(rtvs)} ordered RTV formats."}
        provenance["depth_format"] = {"source": sidecar.name, "reason": f"Observed DSV format with writable={writable}."}
        for field in ("samples.count", "samples.quality"):
            provenance[field] = {"source": sidecar.name, "reason": "Observed resource sample description."}
    provenance["samples.mask"] = {"source": None,
                                   "reason": "Resource sample descriptions omit the pipeline sample mask."}
    draft["provenance"] = provenance
    return draft


def object_issues(value, path, fields):
    if value is None:
        return [f"{path} is null"]
    if not isinstance(value, dict):
        return [f"{path} must be an object"]
    required = set(fields.split())
    issues = [f"{path} is missing {name}" for name in sorted(required - value.keys())]
    issues += [f"{path} has unexpected field {name}" for name in sorted(value.keys() - required)]
    for name in fields.split():
        if name in value and value[name] is None:
            issues.append(f"{path}.{name} is null")
    return issues


def review_issues(archive, state):
    """Every reason the record is not a complete reviewed profile, not just the first."""
    if not isinstance(state, dict):
        return ["profile must be an object"]
    issues = []
    for name in METADATA:
        if name in state:
            issues.append("review_required marker still present" if name == "review_required"
                          else f"review metadata still present: {name}")
    version = state.get("version")
    if version is None:
        issues.append("profile.version is null")
    elif type(version) is not int or not 1 <= version <= 6:
        issues.append("profile.version must be an integer 1 through 6")
    known = set(BASE_SECTIONS) | set(OPTIONAL_SECTIONS) | set(METADATA)
    issues += [f"profile has unexpected field {name}" for name in sorted(state.keys() - known)]
    # Base sections are always required once a version is chosen. Before that, report
    # their nulls too: the version cannot make a missing mesh or depth state valid.
    for name in BASE_SECTIONS[1:]:
        value = state.get(name, "__missing__")
        if value == "__missing__":
            issues.append(f"profile is missing {name}")
        elif name == "blend":
            issues += blend_issues(value)
        elif name == "depth_stencil":
            issues += depth_issues(value)
        elif name == "mesh":
            issues += object_issues(value, "profile.mesh", MESH_FIELDS)
        elif name == "rasterizer":
            issues += object_issues(value, "profile.rasterizer", RASTERIZER_FIELDS)
        elif name == "samples":
            issues += object_issues(value, "profile.samples", "count quality mask")
        elif name == "rt_formats":
            if value is None:
                issues.append("profile.rt_formats is null")
            elif not isinstance(value, list):
                issues.append("profile.rt_formats must be a list")
            else:
                issues += [f"profile.rt_formats[{index}] is null" for index, item in enumerate(value) if item is None]
        elif name == "depth_format" and value is None:
            issues.append("profile.depth_format is null")
    if type(version) is int and 1 <= version <= 6:
        required_optional = {name for name, first in OPTIONAL_SECTIONS.items() if version >= first}
        for name in sorted(required_optional - set(state.keys())):
            issues.append(f"profile is missing {name}")
        for name, first in OPTIONAL_SECTIONS.items():
            if version < first and name in state:
                issues.append(f"profile.{name} is unused in version {version}; remove it")
            elif version >= first and name in state:
                if name == "pixel":
                    issues += object_issues(state[name], "profile.pixel", PIXEL_FIELDS)
                elif name == "constant":
                    issues += object_issues(state[name], "profile.constant", CONSTANT_FIELDS)
                elif name == "views":
                    views = state[name]
                    if views is None:
                        issues.append("profile.views is null")
                    elif not isinstance(views, list):
                        issues.append("profile.views must be a list")
                    else:
                        for index, view in enumerate(views):
                            issues += object_issues(view, f"profile.views[{index}]", "sgpr root_parameter root_address")
                elif name == "heap_sgpr" and state[name] is None:
                    issues.append("profile.heap_sgpr is null")
    issues = [issue for issue in issues if issue]
    if issues:
        return issues
    try:
        _, parts = read_creation(archive)
        captured, _, _ = read_captured_state(archive.with_suffix(".t57"), parts[1], parts[5])
    except (OSError, ValueError, Unsupported, struct.error) as error:
        return [str(error)]
    for section, value in captured.items():
        if section in state:
            issues += [f"reviewed state disagrees with capture: {path}"
                       for path in capture_mismatches(value, state[section], section)]
    if issues:
        return issues
    try:
        build_profile(archive, state)
    except (OSError, ValueError, Unsupported, struct.error) as error:
        return [str(error)]
    return []


def blend_issues(value):
    if value is None:
        return ["profile.blend is null"]
    if not isinstance(value, dict):
        return ["profile.blend must be an object"]
    issues = object_issues({k: v for k, v in value.items() if k != "targets"}, "profile.blend",
                           "alpha_to_coverage independent")
    targets = value.get("targets")
    if targets is None:
        issues.append("profile.blend.targets is null")
    elif not isinstance(targets, list):
        issues.append("profile.blend.targets must be a list")
    else:
        for index, target in enumerate(targets):
            issues += object_issues(target, f"profile.blend.targets[{index}]", BLEND_TARGET_FIELDS)
    return issues


def depth_issues(value):
    fields = "depth_enable depth_write_mask depth_func stencil_enable stencil_read_mask stencil_write_mask"
    if value is None:
        return ["profile.depth_stencil is null"]
    if not isinstance(value, dict):
        return ["profile.depth_stencil must be an object"]
    issues = object_issues(value, "profile.depth_stencil", fields + " front_face back_face")
    for face in ("front_face", "back_face"):
        if value.get(face) is not None:
            issues += object_issues(value[face], f"profile.depth_stencil.{face}", "fail depth_fail pass func")
    return issues


def draft_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--draft", action="store_true", help="write a new review JSON from a capture")
    group.add_argument("--check", action="store_true", help="list unresolved fields and capture disagreements")
    group.add_argument("--census", type=Path, help="summarize captures in a directory without writing")
    parser.add_argument("archive", type=Path, nargs="?", help="req_<variant>.s57 beside its .m57, .ps57 and .root")
    parser.add_argument("json", type=Path, nargs="?", help="draft output or reviewed input")
    parser.add_argument("--verbose", action="store_true", help="census: print one line per capture")
    args = parser.parse_args(argv)
    try:
        if args.census is not None:
            if args.archive is not None or args.json is not None:
                parser.error("--census takes only a directory")
            return census(args.census, args.verbose)
        if args.archive is None or args.json is None:
            parser.error("--draft and --check take ARCHIVE JSON")
        if args.draft:
            draft = build_draft(args.archive)
            with args.json.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(draft, indent=2) + "\n")
            print(args.json)
            return 0
        with args.json.open(encoding="utf-8") as stream:
            state = json.load(stream, object_pairs_hook=unique_fields)
        issues = review_issues(args.archive, state)
        if issues:
            print("profile incomplete:")
            for issue in issues:
                print(f"  - {issue}")
            return 1
        name, _ = build_profile(args.archive, state)
        print(f"profile complete: {name}")
        return 0
    except (OSError, ValueError, Unsupported, struct.error) as error:
        print(error, file=sys.stderr)
        return 1


def unique_fields(pairs):
    record = {}
    for name, value in pairs:
        if name in record:
            raise ValueError(f"duplicate reviewed field {name}")
        record[name] = value
    return record


def census(directory, verbose=False):
    files = sorted(directory.glob("req_*.s57"))
    counts = {name: 0 for name in ("color", "depth", "null", "none", "param", "empty", "refused")}
    sidecars = attachment_known = consistent = 0
    rows = []
    for path in files:
        try:
            analysis = analyze(path)
        except (OSError, ValueError, Unsupported, struct.error) as error:
            counts["refused"] += 1
            rows.append(f"{path.name}\trefused\t{error}")
            continue
        counts[analysis["stage"]["kind"]] += 1
        if analysis["sidecar"].exists():
            sidecars += 1
        observations = analysis["observations"]
        rtv = "?" if observations is None else len(observations[0])
        dsv = "?" if observations is None else observations[1]
        if observations is not None:
            attachment_known += 1
            if not analysis["issues"]:
                consistent += 1
        rows.append(
            f"{path.name}\t{analysis['stage']['kind']}\trtv={rtv}\tdsv={dsv}"
            f"\tsidecar={int(analysis['sidecar'].exists())}\tdepth={analysis['captured']['depth_stencil']['depth_enable']}/"
            f"{analysis['captured']['depth_stencil']['depth_write_mask']}"
          f"\tconsistent={int(observations is not None and not analysis['issues'])}")
    for row in rows:
        if verbose:
            print(row)
    print(f"captures {len(files)}: color {counts['color']}, depth {counts['depth']}, null {counts['null']}, "
          f"param {counts['param']}, none {counts['none']}, empty {counts['empty']}, refused {counts['refused']}")
    print(f"sidecars {sidecars}, attachment tuples {attachment_known}, "
          f"consistent stage/attachment pairs {consistent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(draft_main())
