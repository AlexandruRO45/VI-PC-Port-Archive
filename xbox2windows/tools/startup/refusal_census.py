#!/usr/bin/env python3
"""Rank the first shader refusals of a run by the draws and dispatches they block.

Usage:
  refusal_census.py --cache <X2W_SHADER_CACHE dir> --log <stand-in stderr> [--log ...]
                    [--compare-cache <before X2W_SHADER_CACHE dir>]
                    [--out-md FILE] [--out-tsv FILE] [--top N] [--shareable]

The shader cache holds one request set per key (req_<key>.<ext>) and, for every key the translator
refused, <key>.fail whose first line is the first refusal. The stage comes from the request files:
.c67 compute, .m57 / .m86 mesh, .a / .b graphics (VS+PS pair), .rtv render-target variant.

The weight of a refused key is the largest failure count in the stand-in logs, with total-use
estimates as a fallback:
  x2w-render compute census key K: N dispatches, T translated[, first refusal: ...]   -> max(0, N - T)
  x2w-render compute census key K: N dispatches (older logs)                         -> N
  x2w-draw no RTV translation for K                                                 -> lines
  x2w-render translated ExecuteIndirect Draw refused, shader K                      -> lines
  x2w-render ExecuteIndirect refused, key K                                         -> lines
  x2w-render key use graphics|compute K ... uses N   (per-key use report, if the build prints it) -> N
  x2w-render not drawn key K: N                       (not-drawn report, if the build prints it)  -> N
A refused key absent from the logs has weight 0 because the logs recorded no evidence for it.
Runtime indirect-draw counters are reported separately by key and reason.

Classes: the fixed category labels of triage_run.py when one matches, otherwise the first refusal with
registers, numbers and addresses normalized. Instruction mnemonics stay verbatim, digits included: they are
part of the opcode (buffer_load_dwordx2 and buffer_load_dwordx4 are different instructions), so only the
operands are normalized. --shareable keeps only the fixed labels (unknown text becomes "other (text
omitted)"), like triage_run.py reports.

Shapes (--shapes): each refused key's cached request program (req_<key>.<stage part>) is disassembled around the
instruction offset its first refusal names, by tools/disasm_rdna2.py through tools/startup/gfx2hlsl.py, the
decoder the translator itself uses. Instructions keep their operand kinds only: registers print as sN, vN and
ttmpN (a range keeps its width, s[N:N+3]), hexadecimal immediates as 0xK, other numbers as K and byte offsets as
offset:K. The window is --shape-window instructions either side of the refusing one (default 2). Keys whose window
differs only in a register number or an immediate share one aggregated row, with the number of keys and the total
blocked weight. A refusal that names no +0x instruction offset is placed by the one mnemonic its line names when
that mnemonic occurs once; otherwise the key is listed under a fixed reason. An offset is read in the
coordinate system of the diagnostic's producer first: a native refusal counts from the capture, so the
stripped header shifts it before matching, while a translator refusal already counts from the stripped
program. When the producer's own convention lands on no instruction boundary but the other one does, the key
is listed under a fixed ambiguity reason instead of silently taking the other reading; only a mnemonic the
same line names that matches that other boundary establishes it, because the bold opcode is then the one the
diagnostic itself names. The section prints counts and normalized instruction text only: never program bytes,
request keys, module names or title data, so it can be pasted into an issue. Without the repository
disassembler the mode fails with a capability message instead of a traceback. Standard library only,
deterministic output.
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from triage_run import OTHER, classify_shader_reason  # noqa: E402

STAGES = (("c67", "compute"), ("m57", "mesh57"), ("m86", "mesh86"), ("ps86", "mesh86-pixel"),
          ("a", "graphics"), ("b", "graphics"), ("rtv", "rtv"))
TRANSLATION_OUTPUTS = ("cso", "cs.cso", "vs.cso", "ps.cso", "ms.cso")
KEY = r"([0-9a-f]{16})"
KEY_USE = re.compile(r"key use (?:graphics|compute) " + KEY + r" .* uses (\d+)")
INDIRECT_DRAW = re.compile(r"x2w-d3d12 indirect-draw refusal \d+: key=" + KEY +
                           r" reason=(\w+) calls=(\d+)\b")
MISSING_EVIDENCE = "Keys absent from sampled or truncated logs have weight 0 for lack of recorded evidence."
SHAPES_SAFETY = ("--shapes prints counts and normalized instruction text only: no program bytes, request keys, "
                 "module names or title data.")
# (pattern, group holding the count or None to count lines)
WEIGHT_LINES = (
    (re.compile(r"compute census key " + KEY + r": (\d+) dispatches(?:, (?P<translated>\d+) translated)?"), 2),
    (re.compile(r"no RTV translation for " + KEY), None),
    (re.compile(r"translated ExecuteIndirect Draw refused, shader " + KEY), None),
    (re.compile(r"ExecuteIndirect refused, key " + KEY), None),
    (re.compile(r"not drawn key " + KEY + r": (\d+)"), 2),
)
NORMALIZE = (
    # Keep the slot 57 refusal class stable when the translator adds proof details.
    (re.compile(r"^(slot 57 mesh: .+?) \(proof stage [^()]+\)$"), r"\1"),
    (re.compile(r"\b(?:s|v|ttmp)(?:\d+|\[\d+:\d+\])"), "R"),
    (re.compile(r"\b(?:vcc_hi|vcc_lo|vcc|exec_lo|exec_hi|exec|m0)\b"), "R"),
    (re.compile(r"0x[0-9a-fA-F]+"), "H"),
    (re.compile(r"\d+"), "N"),
)
# The cached code part of each stage. A refused key's first line names the instruction offset in one of these.
PROGRAM_PARTS = ("c67", "m57", "ps57", "m86", "ps86", "a", "b")
REFUSAL_OFFSET = re.compile(r"\+0x([0-9a-fA-F]+)")
# gfx2hlsl appends " in <mnemonic>" to an operand refusal; the native path writes "unsupported instruction <name>".
SHAPE_MNEMONIC = r"(?:s|v|ds|buffer|image|flat|global|scratch|tbuffer)_[a-z0-9_]+|exp"
REFUSAL_MNEMONIC = re.compile(r"\b(?:in|instruction) (" + SHAPE_MNEMONIC + r")\b")
# A mnemonic anywhere in a line, so the class text can be normalized without losing its opcode digits.
MNEMONIC_IN_LINE = re.compile(r"\b(?:" + SHAPE_MNEMONIC + r")\b")
# The two producers of a first refusal name instruction offsets in different coordinate systems. The native
# compiler's refuse() (src/gfx1013_compute_native.cpp, whose text tools/startup/compile_dxil.cpp writes verbatim
# into <key>.fail) decodes the capture from its entry, so its pc counts from the capture and the stripped header
# shifts it; gfx2hlsl.py decodes strip_header(code), so its refusals already count from the stripped program.
NATIVE_REFUSAL = re.compile(r"native compute \+0x[0-9a-fA-F]+: ")
SHAPE_WINDOW = 2
# Operand kinds of a printed instruction: the shape keeps which kind, never the register number or the value.
SHAPE_RANGE = re.compile(r"\b(ttmp|s|v)\[(\d+):(\d+)\]")
SHAPE_REGISTER = re.compile(r"\b(ttmp|s|v)(\d+)\b")
SHAPE_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
SHAPE_FLOAT = re.compile(r"\b-?\d+\.\d+\b")
SHAPE_NUMBER = re.compile(r"\b-?\d+\b")
# Fixed reasons a refused key has no shape. They name no key, path, mnemonic or immediate, so they are shareable.
UNSHAPED_NO_PROGRAM = "no cached request program"
UNSHAPED_UNDECODABLE = "the cached program could not be decoded"
UNSHAPED_NO_SITE = "the refusal line names no instruction offset"
UNSHAPED_OFFSET = "the refusal offset is not in the cached program"
UNSHAPED_SEVERAL = "several cached stage programs hold the refusal offset"
UNSHAPED_MNEMONIC = "the refusal names an instruction the cached programs do not hold once"
UNSHAPED_COORDINATES = ("the refusal offset is an instruction boundary only in the other producer's "
                        "coordinate system")


class Capability(Exception):
    """A repository tool the shapes mode needs is missing from this checkout."""


def first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0].strip() if stripped else "(empty .fail)"


def normalized(line: str) -> str:
    """The refusal text with registers, numbers and addresses normalized and mnemonics kept verbatim.

    A mnemonic's digits are part of the opcode (buffer_load_dwordx2 and buffer_load_dwordx4 are different
    instructions), so every instruction name the line holds is parked while the rest is normalized.
    """
    parked: list[str] = []

    def park(match: re.Match) -> str:
        parked.append(match[0])
        return chr(0xE000 + len(parked) - 1)  # a private-use marker no decoder text contains

    line = MNEMONIC_IN_LINE.sub(park, line)
    for pattern, replacement in NORMALIZE:
        line = pattern.sub(replacement, line)
    for index, text in enumerate(parked):
        line = line.replace(chr(0xE000 + index), text)
    return line[:140]


def refusal_class(line: str, shareable: bool) -> str:
    label = classify_shader_reason(line)
    if label != OTHER or shareable:
        return label
    return normalized(line)


def stage_of(extensions: set[str]) -> str:
    return next((stage for ext, stage in STAGES if ext in extensions), "unknown")


def translation_evidence(cache: Path, key: str, extensions: set[str]) -> bool:
    """An output file is positive evidence that a request passed translation."""
    if "m86" in extensions and "ps86" in extensions:
        from mesh86_translate import request_complete  # The paired-cache readiness contract.
        try:
            return request_complete(cache, int(key, 16))
        except ValueError:
            return False
    for suffix in TRANSLATION_OUTPUTS:
        output = cache / f"{key}.{suffix}"
        try:
            if output.is_file() and output.stat().st_size:
                return True
        except OSError:
            continue
    return False


def outcome(cache: Path, key: str, extensions: set[str], refusals: dict[str, str], shareable: bool) -> str:
    if key in refusals:
        return refusal_class(refusals[key], shareable)
    if translation_evidence(cache, key, extensions):
        return "(translated)"
    return "(unknown / no result evidence)"


def load_cache(cache: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    extensions: dict[str, set[str]] = collections.defaultdict(set)
    refusals: dict[str, str] = {}
    for path in sorted(cache.iterdir()):
        name = path.name
        if name.startswith("req_"):
            key, _, ext = name[4:].partition(".")
            extensions[key].add(ext)
        elif name.endswith(".fail"):
            refusals[name[:-5]] = first_line(path.read_text(errors="replace"))
    return extensions, refusals


def load_weights(logs: list[Path]) -> tuple[collections.Counter[str], collections.Counter[tuple[str, str]]]:
    weights: collections.Counter[str] = collections.Counter()
    estimates: collections.Counter[str] = collections.Counter()
    indirect_draw: collections.Counter[tuple[str, str]] = collections.Counter()
    for log in logs:
        per_line: collections.Counter[tuple[int, str]] = collections.Counter()
        with log.open(errors="replace") as lines:
            for line in lines:
                if "x2w-" not in line:
                    continue
                if match := INDIRECT_DRAW.search(line):
                    key, reason, calls = match.groups()
                    if key != "0" * 16:
                        pair = (key, reason)
                        indirect_draw[pair] = max(indirect_draw[pair], int(calls))
                    continue
                if match := KEY_USE.search(line):
                    key, uses = match.groups()
                    estimates[key] = max(estimates[key], int(uses))
                    continue
                for index, (pattern, group) in enumerate(WEIGHT_LINES):
                    match = pattern.search(line)
                    if not match:
                        continue
                    count = int(match[group]) if group else 1
                    if translated := match.groupdict().get("translated"):
                        count = max(0, count - int(translated))
                    slot = (index, match[1])
                    # Count lines add up; reported totals are cumulative, so the last (largest) one wins.
                    per_line[slot] = per_line[slot] + count if group is None else max(per_line[slot], count)
                    break
        for (_, key), count in per_line.items():
            weights[key] = max(weights[key], count)
    for key, count in estimates.items():
        weights.setdefault(key, count)
    return weights, indirect_draw


def census_rows(cache: Path, weights: collections.Counter[str], shareable: bool,
                extensions: dict[str, set[str]] | None = None) -> list[tuple[str, str, str, int]]:
    """(key, stage, class, weight) of every refused key, heaviest first."""
    loaded_extensions, refusals = load_cache(cache)
    if extensions is None:
        extensions = loaded_extensions
    rows = [(key, stage_of(extensions.get(key, set())), refusal_class(line, shareable), weights[key])
            for key, line in refusals.items()]
    return sorted(rows, key=lambda row: (-row[3], row[0]))


def ranked_classes(rows: list[tuple[str, str, str, int]]) -> list[tuple[str, int, int, str]]:
    """(class, keys, weight, stages) heaviest first."""
    totals: dict[str, list] = collections.defaultdict(lambda: [0, 0, set()])
    for _, stage, label, weight in rows:
        entry = totals[label]
        entry[0] += 1
        entry[1] += weight
        entry[2].add(stage)
    ranked = sorted(totals.items(), key=lambda item: (-item[1][1], -item[1][0], item[0]))
    return [(label, keys, weight, ",".join(sorted(stages))) for label, (keys, weight, stages) in ranked]


def markdown(rows: list[tuple[str, str, str, int]], top: int,
             runtime_rows: list[tuple[str, str, int]], extensions: dict[str, set[str]], cache: Path) -> str:
    out = ["# Shader refusal census", "",
           "Weight uses logged failure counts where available, with total-use estimates as a fallback.",
           MISSING_EVIDENCE, "",
           "| stage | refused keys | keys with positive weight | blocked weight | request keys | translated (output proof) | unknown / no result evidence |",
           "|---|---|---|---|---|---|---|"]
    by_stage: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    for _, stage, _, weight in rows:
        by_stage[stage][0] += 1
        by_stage[stage][1] += weight > 0
        by_stage[stage][2] += weight
    requests_by_stage = collections.Counter(stage_of(items) for items in extensions.values())
    refused_keys = {row[0] for row in rows}
    translated_by_stage = collections.Counter()
    unknown_by_stage = collections.Counter()
    for key, items in extensions.items():
        stage = stage_of(items)
        if key not in refused_keys:
            if translation_evidence(cache, key, items):
                translated_by_stage[stage] += 1
            else:
                unknown_by_stage[stage] += 1
    for stage in sorted(set(by_stage) | set(requests_by_stage)):
        refused, positive, weight = by_stage[stage]
        requests = requests_by_stage[stage]
        out.append("| %s | %d | %d | %d | %d | %d | %d |" %
                   (stage, refused, positive, weight, requests, translated_by_stage[stage],
                    unknown_by_stage[stage]))
    out += ["", "| # | first refusal class | keys | blocked weight | stages |", "|---|---|---|---|---|"]
    for rank, (label, keys, weight, stages) in enumerate(ranked_classes(rows)[:top], 1):
        out.append("| %d | %s | %d | %d | %s |" % (rank, label.replace("|", "/"), keys, weight, stages))
    if runtime_rows:
        out += ["", "## Runtime indirect-draw refusals", "",
                "| key | reason | calls |", "|---|---|---|"]
        out += ["| %s | %s | %d |" % row for row in runtime_rows]
    return "\n".join(out) + "\n"


def comparison_markdown(before: Path, after: Path, shareable: bool) -> str:
    """Compare first-refusal outcomes for request keys present in both caches."""
    before_extensions, before_refusals = load_cache(before)
    after_extensions, after_refusals = load_cache(after)
    before_keys = set(before_extensions) | set(before_refusals)
    after_keys = set(after_extensions) | set(after_refusals)
    common = before_keys & after_keys
    stage_counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
    transitions: collections.Counter[tuple[str, str, str]] = collections.Counter()
    for key in before_keys & after_keys:
        before_stage = stage_of(before_extensions.get(key, set()))
        after_stage = stage_of(after_extensions.get(key, set()))
        stage = before_stage if before_stage == after_stage else f"{before_stage} -> {after_stage}"
        before_failed = key in before_refusals
        after_failed = key in after_refusals
        before_outcome = outcome(before, key, before_extensions.get(key, set()), before_refusals, shareable)
        after_outcome = outcome(after, key, after_extensions.get(key, set()), after_refusals, shareable)
        stage_counts[stage][0] += 1
        stage_counts[stage][1] += before_failed
        stage_counts[stage][2] += after_failed
        stage_counts[stage][3] += before_outcome == after_outcome == "(translated)"
        transitions[(stage, before_outcome, after_outcome)] += 1
    out = ["## Paired census comparison", "",
           "Only request keys present in both caches are compared.", "",
           "| before-only keys | after-only keys | compared keys |", "|---|---|---|",
           "| %d | %d | %d |" % (len(before_keys - after_keys), len(after_keys - before_keys), len(common)),
           "", "| stage | compared keys | before refused | after refused | translated in both |",
           "|---|---:|---:|---:|---:|"]
    for stage in sorted(stage_counts):
        out.append("| %s | %d | %d | %d | %d |" % (stage, *stage_counts[stage]))
    out += ["", "| stage | before outcome | after outcome | keys |", "|---|---|---|---:|"]
    for (stage, left, right), count in sorted(transitions.items(), key=lambda item: (-item[1], item[0])):
        out.append("| %s | %s | %s | %d |" %
                   (stage, left.replace("|", "/"), right.replace("|", "/"), count))
    return "\n".join(out) + "\n"


def tsv(rows: list[tuple[str, str, str, int]], runtime_rows: list[tuple[str, str, int]]) -> str:
    lines = ["key\tstage\tclass\tweight"] + ["%s\t%s\t%s\t%d" % row for row in rows]
    if runtime_rows:
        lines += ["", "key\tindirect-draw reason\tcalls"]
        lines += ["%s\t%s\t%d" % row for row in runtime_rows]
    return "\n".join(lines) + "\n"


def translator():
    """tools/startup/gfx2hlsl.py, imported on first use: only the shapes mode needs the disassembler."""
    try:
        import gfx2hlsl
    except Exception as error:  # noqa: BLE001 - a missing disassembler is a capability, not a crash
        raise Capability("needs the translator's RDNA disassembler (tools/startup/gfx2hlsl.py and "
                         "tools/disasm_rdna2.py): %s" % error) from None
    return gfx2hlsl


def shape_line(assembly: str) -> str:
    """One decoded instruction with every register number, immediate and offset replaced by its kind.

    A register range keeps the width it printed (s[N:N+3]), so the widths are parked while the numbers are
    replaced and restored afterwards.
    """
    ranges: list[str] = []

    def park_range(match: re.Match) -> str:
        ranges.append("%s[N:N+%d]" % (match[1], int(match[3]) - int(match[2])))
        return chr(0xE000 + len(ranges) - 1)  # a private-use marker no decoder text contains

    line = SHAPE_RANGE.sub(park_range, assembly)
    line = SHAPE_REGISTER.sub(r"\1N", line)
    line = SHAPE_HEX.sub("0xK", line)
    line = SHAPE_FLOAT.sub("F", line)
    line = SHAPE_NUMBER.sub("K", line)
    for index, text in enumerate(ranges):
        line = line.replace(chr(0xE000 + index), text)
    return line


def decode_program(code: bytes) -> list[tuple[int, str, str]]:
    """[(offset, mnemonic, assembly)] of one program as the translator decodes it, with its header stripped."""
    module = translator()
    decoded, offset = [], 0
    while offset + 4 <= len(code):
        try:
            length, mnemonic, assembly, _comment = module.D.decode_instruction(code, offset)
        except Exception:  # noqa: BLE001 - a torn capture ends the readable span; it is not a crash
            break
        decoded.append((offset, mnemonic, assembly))
        offset += max(4, length)
    return decoded


def rtv_base_key(cache: Path, key: str) -> str | None:
    """The base request key an <key>.rtv variant names, or None when the line is unreadable."""
    try:
        words = (cache / ("req_%s.rtv" % key)).read_text(errors="replace").split()
    except OSError:
        return None
    if len(words) < 2 or words[0] != "rtv1" or not words[1].isdigit():
        return None
    value = int(words[1])
    return "%016x" % value if value < 1 << 64 else None


def program_spans(cache: Path, key: str, hint: set[str] | None = None,
                  variant: bool = True) -> list[tuple[list[tuple[int, str, str]], int]]:
    """[(decoded instructions, stripped header length)] of the cached code parts of a refused key.

    A part holds the program bytes as captured, so the translator sees it after gfx2hlsl.strip_header. The header
    length lets a native refusal offset, which counts from the capture, be read in the stripped program too. An
    <key>.rtv variant has no program of its own and reads the base request it names, once.
    """
    module = translator()
    spans = []
    for extension in PROGRAM_PARTS:
        if hint is not None and extension not in hint:
            continue
        path = cache / ("req_%s.%s" % (key, extension))
        try:
            code = path.read_bytes() if path.is_file() else b""
        except OSError:
            continue
        if not code:
            continue
        stripped = module.strip_header(code)
        spans.append((decode_program(stripped), len(code) - len(stripped)))
    if not spans and variant:
        base = rtv_base_key(cache, key)
        if base is not None and base != key:
            return program_spans(cache, base, None, variant=False)
    return spans


def named_instruction(line: str) -> str | None:
    match = REFUSAL_MNEMONIC.search(line)
    return match[1] if match else None


def boundary_index(decoded: list[tuple[int, str, str]], at: int | None,
                   mnemonic: str | None) -> int | None:
    """Index of the instruction starting at offset at; a named mnemonic must agree with it."""
    if at is None or at < 0:
        return None
    for index, (instruction_offset, name, _assembly) in enumerate(decoded):
        if instruction_offset == at:
            return index if mnemonic is None or name == mnemonic else None
    return None


def instruction_at(decoded: list[tuple[int, str, str]], offset: int | None, header: int,
                   native: bool, mnemonic: str | None) -> tuple[int | None, bool]:
    """(index or None, the other producer's convention is the only match) of the instruction an offset names.

    The offset is resolved in the coordinate system of the diagnostic's producer first: a native-path
    refusal counts from the capture, so the stripped header shifts it before matching, while a translator
    refusal already counts from the stripped program. When the producer's own convention lands on no
    instruction boundary but the other one does, no index is returned and the caller reports the site as
    ambiguous rather than silently reading the other convention - unless the mnemonic the same line names
    matches that other boundary, which establishes where the producer meant: the bold opcode is then the one
    the diagnostic itself names.
    """
    if offset is None:
        return None, False
    own, other = (offset - header, offset) if native else (offset, offset - header)
    index = boundary_index(decoded, own, mnemonic)
    if index is not None:
        return index, False
    index = boundary_index(decoded, other, mnemonic)
    if index is None:
        return None, False
    return (index, False) if mnemonic is not None else (None, True)


def shape_window(decoded: list[tuple[int, str, str]], index: int, window: int) -> tuple[str, ...]:
    """The normalized instructions around the refusing one, which is bold."""
    lines = []
    for position in range(max(0, index - window), min(len(decoded), index + window + 1)):
        line = shape_line(decoded[position][2])
        lines.append("**%s**" % line if position == index else line)
    return tuple(lines)


def shape_of(cache: Path, key: str, extensions: dict[str, set[str]], line: str,
             window: int) -> tuple[tuple[str, ...] | None, str | None]:
    """The aggregated shape of one refused key, or the fixed reason it has none."""
    spans = program_spans(cache, key, extensions.get(key, set()))
    if not spans:
        return None, UNSHAPED_NO_PROGRAM
    if not any(decoded for decoded, _header in spans):
        return None, UNSHAPED_UNDECODABLE
    offset = next((int(value, 16) for value in REFUSAL_OFFSET.findall(line)), None)
    mnemonic = named_instruction(line)
    if offset is None and mnemonic is None:
        return None, UNSHAPED_NO_SITE
    native = NATIVE_REFUSAL.match(line) is not None
    matches = []
    other_convention_only = False
    for decoded, header in spans:
        index, other_only = instruction_at(decoded, offset, header, native, mnemonic)
        if index is not None:
            matches.append((decoded, index))
        other_convention_only = other_convention_only or other_only
    if not matches and other_convention_only:
        # The offset lands only in the coordinate system of the other producer, so the site is ambiguous.
        return None, UNSHAPED_COORDINATES
    if not matches and mnemonic is not None:
        # No offset, or one that is no longer an instruction boundary: the mnemonic names the instruction instead.
        matches = [(decoded, index) for decoded, _header in spans
                   for index, (_offset, name, _assembly) in enumerate(decoded) if name == mnemonic]
        if len(matches) != 1:
            return None, UNSHAPED_MNEMONIC
    if not matches:
        return None, UNSHAPED_OFFSET
    if len(matches) > 1:
        return None, UNSHAPED_SEVERAL
    decoded, index = matches[0]
    return shape_window(decoded, index, window), None


def shapes_census(cache: Path, rows: list[tuple[str, str, str, int]], refusals: dict[str, str],
                  extensions: dict[str, set[str]], window: int) -> tuple[dict, dict]:
    """({shape: [keys, weight, stages]}, {reason: [keys, weight, stages]}), heaviest first when rendered."""
    shapes: dict[tuple[str, ...], list] = {}
    unshaped: dict[str, list] = {}
    for key, stage, _label, weight in rows:
        lines, reason = shape_of(cache, key, extensions, refusals.get(key, ""), window)
        entry = (shapes if lines is not None else unshaped).setdefault(lines if lines is not None else reason,
                                                                     [0, 0, set()])
        entry[0] += 1
        entry[1] += weight
        entry[2].add(stage)
    return shapes, unshaped


def shapes_markdown(shapes: dict, unshaped: dict, refused: int, window: int, top: int) -> str:
    out = ["", "## Refusal shapes", "",
           "Each refused key's cached program is disassembled around the instruction offset its first refusal names, "
           "with the translator's own decoder (tools/disasm_rdna2.py). The refusing instruction is bold and the "
           "window is %d instruction(s) either side (--shape-window). Registers print as sN, vN or ttmpN and a "
           "range keeps its width (s[N:N+3]); hexadecimal immediates print as 0xK, other numbers as K and byte "
           "offsets as offset:K. Keys whose window differs only in a register number or an immediate share one "
           "row. This section prints counts and normalized instruction text only: no program bytes, request keys, "
           "module names or title data." % window, "",
           "| # | keys | blocked weight | stages | shape |", "|---|---:|---:|---|---|"]
    ranked = sorted(shapes.items(), key=lambda item: (-item[1][1], -item[1][0], item[0]))
    for rank, (lines, (keys, weight, stages)) in enumerate(ranked[:top], 1):
        out.append("| %d | %d | %d | %s | %s |" % (rank, keys, weight, ",".join(sorted(stages)),
                                                   "<br>".join(line.replace("|", "/") for line in lines)))
    if unshaped:
        out += ["", "Refused keys without a shape:", "",
                "| reason | keys | blocked weight | stages |", "|---|---:|---:|---|"]
        for reason, (keys, weight, stages) in sorted(unshaped.items(),
                                                     key=lambda item: (-item[1][1], -item[1][0], item[0])):
            out.append("| %s | %d | %d | %s |" % (reason, keys, weight, ",".join(sorted(stages))))
    out += ["", "Refused keys: %d; keys with a shape: %d; distinct shapes: %d; rows listed: %d." %
            (refused, sum(entry[0] for entry in shapes.values()), len(shapes), min(len(shapes), top))]
    return "\n".join(out) + "\n"


def shapes_tsv(shapes: dict, unshaped: dict) -> str:
    lines = ["", "shape\tkeys\tblocked weight\tstages"]
    for lines_, (keys, weight, stages) in sorted(shapes.items(), key=lambda item: (-item[1][1], -item[1][0], item[0])):
        lines.append("%s\t%d\t%d\t%s" % (" / ".join(lines_), keys, weight, ",".join(sorted(stages))))
    if unshaped:
        lines += ["", "reason\tkeys\tblocked weight\tstages"]
        for reason, (keys, weight, stages) in sorted(unshaped.items(),
                                                     key=lambda item: (-item[1][1], -item[1][0], item[0])):
            lines.append("%s\t%d\t%d\t%s" % (reason, keys, weight, ",".join(sorted(stages))))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     epilog=MISSING_EVIDENCE + "\n\n" + SHAPES_SAFETY)
    parser.add_argument("--cache", type=Path, required=True, help="X2W_SHADER_CACHE directory")
    parser.add_argument("--log", type=Path, action="append", required=True, help="stand-in stderr (repeatable)")
    parser.add_argument("--compare-cache", type=Path,
                        help="before cache with the same request keys; --cache names the after cache")
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--out-tsv", type=Path)
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--shareable", action="store_true", help="fixed category labels only, no refusal text")
    parser.add_argument("--shapes", action="store_true",
                        help="add the aggregated normalized instruction window around each refusal offset; prints "
                             "no program bytes, request keys, module names or title data")
    parser.add_argument("--shape-window", type=int, default=SHAPE_WINDOW, metavar="N",
                        help="instructions shown either side of the refusing one (default %d)" % SHAPE_WINDOW)
    args = parser.parse_args(argv)
    if not args.cache.is_dir():
        parser.error("--cache %s is not a directory" % args.cache)
    if args.compare_cache is not None and not args.compare_cache.is_dir():
        parser.error("--compare-cache %s is not a directory" % args.compare_cache)
    if args.shape_window < 0:
        parser.error("--shape-window must not be negative")
    missing = [str(log) for log in args.log if not log.is_file()]
    if missing:
        parser.error("--log not found: %s" % ", ".join(missing))
    weights, indirect_draw = load_weights(args.log)
    extensions, refusals = load_cache(args.cache)
    rows = census_rows(args.cache, weights, args.shareable, extensions)
    runtime_rows = [(key, reason, count) for (key, reason), count in
                    sorted(indirect_draw.items(), key=lambda item: (-item[1], item[0]))]
    report = markdown(rows, args.top, runtime_rows, extensions, args.cache)
    shapes = unshaped = None
    if args.shapes:
        try:
            shapes, unshaped = shapes_census(args.cache, rows, refusals, extensions, args.shape_window)
        except Capability as error:
            parser.exit(1, "refusal_census: --shapes %s\n" % error)
        report += shapes_markdown(shapes, unshaped, len(rows), args.shape_window, args.top)
    if args.compare_cache is not None:
        report += "\n" + comparison_markdown(args.compare_cache, args.cache, args.shareable)
    if args.out_md:
        args.out_md.write_text(report)
    else:
        sys.stdout.write(report)
    if args.out_tsv:
        table = tsv(rows, runtime_rows)
        if shapes is not None:
            table += shapes_tsv(shapes, unshaped)
        args.out_tsv.write_text(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
