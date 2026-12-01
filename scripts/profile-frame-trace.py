#!/usr/bin/env python3
"""Summarize bounded frame profiling output."""

import argparse
import bisect
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def frame_windows(trace, minimum):
    frames = []
    shown = {}
    for event in trace["traceEvents"]:
        if event["name"] == "a frame ends":
            args = event["args"]
            frames.append((int(args["qpc"]), args["frame"], args["draw_delta"]))
        elif event["name"] == "base present status":
            args = event["args"]
            shown[args["b"]] = args["a"] == 1
    frames.sort()
    return [
        (start, end, shown.get(frame_id, False) and draws >= minimum)
        for (start, _, _), (end, frame_id, draws) in zip(frames, frames[1:])
        if start < end
    ]


def sample_groups(rows, windows):
    starts = [start for start, _, _ in windows]
    groups = defaultdict(list)
    unmatched = 0
    for row in rows:
        start, end = int(row["qpc_start"]), int(row["qpc_end"])
        index = bisect.bisect_right(starts, start) - 1
        if index < 0 or not start <= end <= windows[index][1]:
            unmatched += 1
            continue
        groups[(windows[index][2], row["category"])].append(float(row["gpu_us"]))
    return groups, unmatched


def summarize(directory):
    status_text = (directory / "status.txt").read_text(encoding="utf-8").strip()
    print(status_text)
    status = dict(field.strip().split("=", 1) for field in status_text.split(";") if "=" in field)
    trace = json.loads((directory / "timeline.json").read_text(encoding="utf-8"))
    minimum = int(status.get("min_draw_delta", 0))
    windows = frame_windows(trace, minimum)
    shown = sum(qualified for _, _, qualified in windows)
    print(f"{len(windows)} base Present intervals; {shown} shown with draw delta >= {minimum}")

    path = directory / "gpu-samples.tsv"
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as stream:
        header = stream.readline().strip()
        print(header)
        if "clock=timeline" not in header.split():
            print("No shared timeline clock; samples cannot be assigned to frames.")
            return
        groups, unmatched = sample_groups(csv.DictReader(stream, delimiter="\t"), windows)
    for (qualified, category), durations in sorted(groups.items(), reverse=True):
        label = "shown, at or above threshold" if qualified else "other intervals"
        durations.sort()
        p95 = durations[math.ceil(0.95 * len(durations)) - 1]
        print(f"  {label} | {category}: n={len(durations)}, "
              f"P50={statistics.median(durations):.3f} us, P95={p95:.3f} us")
    if unmatched:
        print(f"  {unmatched} samples not fully inside one interval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing timeline.json")
    args = parser.parse_args()
    try:
        summarize(args.directory)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
