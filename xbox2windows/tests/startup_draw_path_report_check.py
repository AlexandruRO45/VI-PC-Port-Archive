#!/usr/bin/env python3
"""Source-built placeholder, compute-refusal, direct-refusal and true-draw path check."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "startup"))
import triage_run  # noqa: E402


def run_fixture(executable: Path, backend: str, mode: str | None) -> str:
    command = [str(executable), backend]
    if mode is not None:
        command.append(mode)
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"fixture {mode or 'translated-indexed'} exceeded 90 s")
    if completed.returncode == 77:
        print(f"SKIP: fixture {mode or 'translated-indexed'} reported a capability skip")
        print(completed.stdout, end="")
        print(completed.stderr, end="", file=sys.stderr)
        raise SystemExit(77)
    if completed.returncode != 0:
        print(f"FAIL: fixture {mode or 'translated-indexed'} exited {completed.returncode}", file=sys.stderr)
        print(completed.stdout, end="", file=sys.stderr)
        print(completed.stderr, end="", file=sys.stderr)
        raise SystemExit(1)
    return completed.stdout + "\n" + completed.stderr


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: startup_draw_path_report_check.py <startup_indirect_draw_indexed> warp|hardware",
              file=sys.stderr)
        return 2
    executable = Path(sys.argv[1])
    backend = sys.argv[2]
    if backend not in ("warp", "hardware"):
        return 2

    # These source-built runs exercise all three paths. The selected-mode commands fail nonzero
    # unless their named refusal or rendered result is correct; the default run also emits the
    # cumulative ExecuteIndirect line consumed by the paired report.
    output = "".join((
        run_fixture(executable, backend, None),
        run_fixture(executable, backend, "bucket-placeholder"),
        run_fixture(executable, backend, "bucket-compute-pipeline"),
        run_fixture(executable, backend, "direct-draw-census"),
    ))
    summary = triage_run.summarize_lines(output.splitlines())

    pairs: dict[tuple[str, str, str], int] = summary["pipeline_pairs"]
    direct_pairs: dict[tuple[str, str], tuple[int, int | None]] = summary["direct_draw_pairs"]
    direct_summary = summary["direct_draw_summary"]
    indirect: Counter[tuple[str, str]] = summary["indirect_peaks"] or Counter()
    failures: list[str] = []
    if pairs.get(("placeholder", "placeholder_signature", "0000000000000000")) != 1:
        failures.append("placeholder signature refusal was not parsed as one source-built call")
    if pairs.get(("compute", "no_compute_pipeline", "0000000000000000")) != 1:
        failures.append("compute-pipeline refusal was not parsed as one source-built call")
    if direct_summary is None or direct_summary[0] != 1:
        failures.append("direct-draw census did not report one refused source-built draw")
    if direct_pairs.get(("no_pipeline_bound", "0000000000000000"), (0, None))[0] != 1:
        failures.append("direct-draw census lost its named reason")
    if indirect["forwarded", "drawindexed"] != 3:
        failures.append("the three forwarded indexed draws were not reported")
    if indirect["placeholder-signature", "other"] != 1:
        failures.append("the placeholder signature was not reported by the aggregate census")
    if indirect["compute-pipeline", "dispatch"] != 1:
        failures.append("the compute-pipeline refusal was not reported by the aggregate census")

    rendered = triage_run.format_markdown(
        summary=summary,
        shader_failures=Counter(),
        files_scanned=4,
        shader_cache_provided=False,
        max_items=16,
        shareable=True,
    )
    for text in (
        "### Direct Draw Refusals",
        "| 1 | no_pipeline_bound |",
        "### `ExecuteIndirect` Refusal Causes",
        "| 1 | placeholder | placeholder_signature |",
        "| 1 | compute | no_compute_pipeline |",
    ):
        if text not in rendered:
            failures.append(f"triage output omitted {text!r}")

    for failure in failures:
        print("FAIL:", failure, file=sys.stderr)
    if failures:
        return 1
    print("source-built draw path report: forwarded-indexed=3 placeholder=1 compute=1 direct=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
