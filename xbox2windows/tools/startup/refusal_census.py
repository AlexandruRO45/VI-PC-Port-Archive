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
registers, numbers and addresses normalized. --shareable keeps only the fixed labels (unknown text becomes
"other (text omitted)"), like triage_run.py reports. Standard library only, deterministic output.
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triage_run import OTHER, classify_shader_reason  # noqa: E402

STAGES = (("c67", "compute"), ("m57", "mesh57"), ("m86", "mesh86"), ("ps86", "mesh86-pixel"),
          ("a", "graphics"), ("b", "graphics"), ("rtv", "rtv"))
TRANSLATION_OUTPUTS = ("cso", "cs.cso", "vs.cso", "ps.cso", "ms.cso")
KEY = r"([0-9a-f]{16})"
KEY_USE = re.compile(r"key use (?:graphics|compute) " + KEY + r" .* uses (\d+)")
INDIRECT_DRAW = re.compile(r"x2w-d3d12 indirect-draw refusal \d+: key=" + KEY +
                           r" reason=(\w+) calls=(\d+)\b")
MISSING_EVIDENCE = "Keys absent from sampled or truncated logs have weight 0 for lack of recorded evidence."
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


def first_line(text: str) -> str:
    stripped = text.strip()
    return stripped.splitlines()[0].strip() if stripped else "(empty .fail)"


def normalized(line: str) -> str:
    for pattern, replacement in NORMALIZE:
        line = pattern.sub(replacement, line)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=MISSING_EVIDENCE)
    parser.add_argument("--cache", type=Path, required=True, help="X2W_SHADER_CACHE directory")
    parser.add_argument("--log", type=Path, action="append", required=True, help="stand-in stderr (repeatable)")
    parser.add_argument("--compare-cache", type=Path,
                        help="before cache with the same request keys; --cache names the after cache")
    parser.add_argument("--out-md", type=Path)
    parser.add_argument("--out-tsv", type=Path)
    parser.add_argument("--top", type=int, default=40)
    parser.add_argument("--shareable", action="store_true", help="fixed category labels only, no refusal text")
    args = parser.parse_args(argv)
    if not args.cache.is_dir():
        parser.error("--cache %s is not a directory" % args.cache)
    if args.compare_cache is not None and not args.compare_cache.is_dir():
        parser.error("--compare-cache %s is not a directory" % args.compare_cache)
    missing = [str(log) for log in args.log if not log.is_file()]
    if missing:
        parser.error("--log not found: %s" % ", ".join(missing))
    weights, indirect_draw = load_weights(args.log)
    extensions, _ = load_cache(args.cache)
    rows = census_rows(args.cache, weights, args.shareable, extensions)
    runtime_rows = [(key, reason, count) for (key, reason), count in
                    sorted(indirect_draw.items(), key=lambda item: (-item[1], item[0]))]
    report = markdown(rows, args.top, runtime_rows, extensions, args.cache)
    if args.compare_cache is not None:
        report += "\n" + comparison_markdown(args.compare_cache, args.cache, args.shareable)
    if args.out_md:
        args.out_md.write_text(report)
    else:
        sys.stdout.write(report)
    if args.out_tsv:
        args.out_tsv.write_text(tsv(rows, runtime_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
