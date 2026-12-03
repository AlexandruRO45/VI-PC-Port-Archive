"""Tests for tools/startup/triage_run.py using synthetic logs and negative controls."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_STARTUP = REPO_ROOT / "tools" / "startup"
sys.path.insert(0, str(TOOLS_STARTUP))
import triage_run  # noqa: E402


SYNTHETIC_STDERR = """\
x2w-d3d12 Device::slot70 unsupported memory SRV arguments: reason=unsupported_description res{dim=1 fmt=0 size=4096x1x1 mips=1 layout=0x1 flags=0x0 align=0 samples=1/0} view{dim=11 fmt=0 map=0x1688 raw=55667788,11223344,00000000,00000000,00000000,00000000 (acceleration structure views are not supported)} dest=0x00007ff712340000 dest_in_view_heap=1 address=0x00000180deadbeef address_readable=0
x2w-d3d12 Device::slot70 unsupported memory SRV arguments: reason=unsupported_description res{dim=1 fmt=0 size=8192x1x1 mips=1 layout=0x1 flags=0x0 align=0 samples=1/0} view{dim=11 fmt=0 map=0x1688 raw=55667788,11223344,00000000,00000000,00000000,00000000 (acceleration structure views are not supported)} dest=0x00007ff712340080 dest_in_view_heap=1 address=0x00000180cafebabe address_readable=1
x2w-d3d12 Device::slot70 unsupported memory SRV arguments: reason=destination_outside_view_heaps res{dim=3 fmt=98 size=128x128x2 mips=6 layout=0x105 flags=0x300000 align=65536 samples=1/0} view{dim=5 fmt=98 map=0x1688 mostmip=1 mips=5 first=1 count=1 plane=0 clamp=0.5} dest=0x00007ff712341001 dest_in_view_heap=0 address=0x0000018000007000 address_readable=1
x2w-d3d12 Device::slot70 unsupported memory SRV arguments: reason=unreadable_resource res{unreadable} view{unreadable} dest=0x1000 dest_in_view_heap=1 address=0x0 address_readable=0
x2w-noop d3d12_xs!Device::slot44 rcx=0x0000018011112222 rdx=0x0000018033334444 r8=0x0 r9=0x0 ret=sample_app.exe+0x1234 exit=0xe257002c
x2w-trap d3d12_xs!Device::slot99 rcx=0x0000018011112222 rdx=0x0 r8=0x0 r9=0x0 ret=C:\\Users\\alice\\secret\\game.exe+0x4560 exit=0xe2570063
x2w-d3d12 Device::slot10(CreateGraphicsPipelineState) desc=[00 01] riid={1234} -> trap
x2w-d3d12-debug [Device 44] sev=2 id=999 Failed reading C:\\Users\\alice\\secret\\game.exe at 0x00007ff7deadbeef
x2w-dstorage   options=0x1 dest=0x0000018044440000 dest_size=0x1000 source=0x1 offset=0x0 size=0x100 -> zlib failed
x2w-dstorage   options=0x1 dest=0x0000018044441000 dest_size=0x1000 source=0x1 offset=0x200 size=0x100 -> zlib failed
x2w-dstorage   options=0x1 dest=0x0000018044442000 dest_size=0x1000 source=0x1 offset=0x400 size=0x100 -> done
x2w-dstorage Factory::OpenFile path="C:\\Users\\alice\\secret\\data.pak" riid={abcd} -> fail (err 2)
x2w-dstorage StatusArray::GetHResult index=0 -> 0x80004005
x2w-dstorage StatusArray::GetHResult index=1 -> 0x00000000
x2w-runtime 12345678::slot5(0x1, 0x2, 0x3 | 0x4, 0x5) -> 0xffffffff80004005 from +0x100
x2w-runtime 12345678::slot5(0x1, 0x2, 0x3 | 0x4, 0x5) -> 0x80004005 from +0x104
x2w-runtime 12345678::slot6(0x1, 0x2, 0x3 | 0x4, 0x5) -> 0x0 from +0x108
x2w-runtime persistent local storage: local object instead of 0x80070005
x2w-draw compute 8d990b92ca548681 Dispatch(5, 5, 33) refused: an input is in a placed buffer that does not alias title memory
x2w-draw compute 8d990b92ca548681 Dispatch(5, 5, 33) refused: C:\\Users\\alice\\secret\\key words
x2w-render compute dispatches: translated 1, refused 2, no translation 3, not modelled 4, builder gate refused 5; placed inputs from a GPU copy 6, from a title snapshot 7 (8 KiB)
"""


def check_aggregation_and_redaction(failures: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        logdir = root / "logs"
        logdir.mkdir()
        (logdir / "stderr.txt").write_text(SYNTHETIC_STDERR, encoding="utf-8")

        cache_dir = root / "shader_cache"
        cache_dir.mkdir()
        (cache_dir / "0000000000000001.fail").write_text(
            "image_load_mip tfe\n", encoding="utf-8"
        )
        (cache_dir / "0000000000000002.fail").write_text(
            "image_load_mip tfe\n", encoding="utf-8"
        )
        (cache_dir / "0000000000000003.fail").write_text(
            "fxc ps: /home/alice/secret/shader.hlsl(1,1): error X3000 at 0x00007ff712345678\n",
            encoding="utf-8",
        )
        # A device slot 67 compute request with the same reason is counted in its own class.
        (cache_dir / "0000000000000004.fail").write_text("image_load_mip tfe\n", encoding="utf-8")
        (cache_dir / "req_0000000000000004.c67").write_bytes(b"\0" * 4)
        # A compute runtime manifest reason is a fixed category; text outside its allowlist is not copied.
        for key, line in ((5, "unsupported startup runtime manifest bindings: UAV kind texture_uav cube"),
                          (6, "unsupported startup runtime manifest bindings: SRV kind /home/alice/x")):
            (cache_dir / f"{key:016x}.fail").write_text(line + "\n", encoding="utf-8")
            (cache_dir / f"req_{key:016x}.c67").write_bytes(b"\0" * 4)

        report = triage_run.triage_run(logdir, shader_cache=cache_dir, max_items=16)

        expected_snippets = [
            "Log files scanned: `1`",
            "| 2 | unsupported_description | 1 | 0 | 11 | 0 | 0x1 | 0x0 |",
            "| 1 | destination_outside_view_heaps | 3 | 98 | 5 | 98 | 0x105 | 0x300000 |",
            "| 1 | unreadable_resource | unreadable | unreadable | unreadable | unreadable | unreadable | unreadable |",
            "| 1 | `x2w-noop Device::slot44` |",
            "| 1 | `Device::slot10(CreateGraphicsPipelineState)` |",
            "| 2 | zlib failed |",
            "| 1 | 2 | 999 |",
            "| 1 | OpenFile: fail (err 2) |",
            "| 1 | `0x80004005` |",
            "| 2 | `slot5` | `0x80004005` |",
            "| 1 | `persistent_local_storage` | `0x80070005` |",
            "| 2 | `image_load_mip tfe` |",
            "| 1 | `compute: image_load_mip tfe` |",
            "| 1 | `compute: runtime manifest: UAV kind texture_uav cube` |",
            f"| 1 | `compute: {triage_run.OTHER}` |",
            "| 1 | `an input is in a placed buffer that does not alias title memory` |",
            f"| 1 | `{triage_run.OTHER}` |",
            "| translated | refused | no translation | not modelled | builder gate refused |",
            "| 1 | 2 | 3 | 4 | 5 |",
        ]
        for snippet in expected_snippets:
            if snippet not in report:
                failures.append(f"missing expected summary line: {snippet!r}")

        # Negative controls: sensitive paths, executables, and 64-bit addresses must never leak.
        forbidden = [
            "alice",
            "game.exe",
            "sample_app.exe",
            "C:\\Users",
            "/home/alice",
            "0x00007ff712340000",
            "0x00000180deadbeef",
            "0x00007ff7deadbeef",
            "0x00007ff712345678",
            "data.pak",
        ]
        for secret in forbidden:
            if secret in report:
                failures.append(f"negative control failed: leaked {secret!r} in report")


PRIVATE_LINES = """\
x2w-d3d12 Device::slot70 unsupported memory SRV arguments: reason=ACMEPrivateReason res{dim=PrivateDim fmt=acme_fmt layout=0xZZ flags=acmeflag} view{dim=x fmt=y} dest=0x1
x2w-trap acmegame_private!Device::slot31 rcx=0x1 ret=acmegame+0x10
x2w-noop ACMEOpaqueObject rcx=0x1
x2w-d3d12-debug [AcmeContext 7] sev=2 id=1234 loading AcmeTitle shader [secret](https://acme.example/leak) 0000018012345678 acme_widget_7f3a
x2w-d3d12 Device::slot44 view skipped: acme_widget_7f3a in AcmeModule.dll
x2w-d3d12 DEVICE REMOVED, reason 0x887a0005, first noticed after acme_widget_7f3a
x2w-dstorage   options=0x1 dest=0x1 dest_size=0x1 source=0x1 offset=0x0 size=0x1 -> acme_widget_7f3a exploded
x2w-dstorage entry type 3 failed: AcmeTitle bad [secret](https://acme.example/leak)
x2w-dstorage Factory::OpenFile path="x" riid={1} -> fail acme_widget_7f3a
x2w-runtime 0000018012345678::slot9(0x1) -> 0x80004005 from +0x1
x2w-runtime 0000018012345678::slot5555555555555555(0x1) -> 0x80004005
x2w-runtime 0000018012345678::slot9(0x1) -> 0x00000180DEADBEEF
"""
PRIVATE_SHADER_FAILS = [
    "AcmeModule: 0000018012345678 acme_widget_7f3a [secret](https://acme.example/leak)",
    "v_acme_widget_7f3a_private with AcmeTitle",
    "acmegame_private",
    "undecodable word at +0x10: AcmeTitle shader text",
    "image_load_mip tfe AcmeTitle",
    "image_load_mip tfe",
    "native compute +0x1a: unsupported instruction v_acme_widget_7f3a 0xdeadbeefu",
    "native compute +0x1c: AcmeTitle secret reason",
    "native compute +0x8: unsupported opcode 0xdeadbeefu",
    "unknown gfx1013 opcode 64 at byte 8",
    "internal: AcmeModule 0000018012345678 [secret](https://acme.example/leak)",
]
PRIVATE_NEEDLES = [
    "Acme", "acme", "ACME", "Private", "secret", "leak", "widget", "7f3a", "exploded",
    "0000018012345678", "12345678", "5555555555555555", "deadbeef", "[", "](", "http", ".dll", "Opaque",
]


def check_private_text_never_echoed(failures: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        logdir = root / "logs"
        logdir.mkdir()
        (logdir / "stderr.txt").write_text(PRIVATE_LINES, encoding="utf-8")
        cache_dir = root / "cache"
        cache_dir.mkdir()
        for index, text in enumerate(PRIVATE_SHADER_FAILS):
            (cache_dir / f"{index:016x}.fail").write_text(text + "\n", encoding="utf-8")
        report = triage_run.triage_run(logdir, shader_cache=cache_dir)
        for needle in PRIVATE_NEEDLES:
            if needle in report:
                failures.append(f"free-form text leaked into report: {needle!r}\n{report}")
        for want in [
            "| 1 | 2 | 1234 |",
            "`DEVICE REMOVED 0x887a0005`",
            "`x2w-trap Device::slot31`",
            "`x2w-noop other (text omitted)`",
            "`Device::slot44 view skipped`",
            "| 1 | OpenFile: fail (other) |",
            "| 1 | entry failed |",
            "`slot9` | `0x80004005`",
            "`undecodable word`",
            "`image_load_mip tfe`",
            "`v_* with modifier`",
            "| 2 | `unsupported opcode` |",
            "| 1 | `internal translator error` |",
            "`other (text omitted)`",
        ]:
            if want not in report:
                failures.append(f"missing grouped allowlist row: {want!r}")
        if "| 4 | `other (text omitted)` |" not in report:
            failures.append("unknown shader .fail lines were not grouped as other (text omitted)")
        if "| 1 | `v_* instruction` |" not in report:
            failures.append("native unsupported instruction .fail line was not grouped under its mnemonic family")
        if "| 1 | other (text omitted) | ? | ? | ? | ? | ? | ? |" not in report:
            failures.append("unknown slot70 reason/values were not grouped as other/?")


def check_review_regressions(failures: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        logdir = root / "run"
        logdir.mkdir()
        fail_line = "x2w-dstorage   options=0x1 dest=0x1 dest_size=0x1000 source=0x1 offset=0x0 size=0x100 -> zlib failed\n"
        (logdir / "stderr.txt").write_text(fail_line, encoding="utf-8")
        (logdir / "trap.log").write_text(fail_line, encoding="utf-8")
        report = triage_run.triage_run(logdir)
        if "| 1 | zlib failed |" not in report:
            failures.append("mirrored stderr.txt/trap.log line counted other than once:\n" + report)
        # A genuine repeat (second occurrence only in trap.log) still counts.
        (logdir / "trap.log").write_text(fail_line * 2, encoding="utf-8")
        report = triage_run.triage_run(logdir)
        if "| 2 | zlib failed |" not in report:
            failures.append("repeated trap.log occurrence beyond stderr.txt was dropped:\n" + report)
    # Successful forwarded slots are not "unhandled"; failed ones and untraced calls still are.
    lines = [
        "x2w-d3d12 Device::slot13(0x1, 0x2, 0x3, 0x4, 0x5) -> 0x0\n",
        "x2w-d3d12 Device::slot41(0x1, 0x2, 0x3, 0x4, 0x5) -> 0x0\n",
        "x2w-d3d12 Device::slot14(0x1, 0x2, 0x3, 0x4, 0x5) -> 0x80070057\n",
        "x2w-d3d12 Device::slot15 not implemented\n",
    ]
    unhandled = triage_run.summarize_lines(lines)["d3d12_unhandled"]
    if "Device::slot13" in unhandled or "Device::slot41" in unhandled:
        failures.append(f"successful forwarded slots counted as unhandled: {dict(unhandled)}")
    if "Device::slot14" not in unhandled or "Device::slot15" not in unhandled:
        failures.append(f"failed/untraced slots missing from unhandled: {dict(unhandled)}")


def check_every_slot70_reason_is_reported(failures: list[str]) -> None:
    # Each reason the producer can log keeps its own row; none is folded into "other".
    cases = [
        ("unsupported memory SRV arguments", "null_destination"),
        ("unsupported memory SRV arguments", "unreadable_resource"),
        ("unsupported memory SRV arguments", "unreadable_view"),
        ("unsupported memory SRV arguments", "null_address"),
        ("unsupported memory SRV arguments", "unsupported_description"),
        ("unsupported memory SRV arguments", "destination_outside_view_heaps"),
        ("GPU-written resource at the supplied address", "gpu_written_resource"),
        ("unavailable acceleration structure at the supplied address", "as_unaligned"),
        ("unavailable acceleration structure at the supplied address", "as_not_placed"),
        ("unavailable acceleration structure at the supplied address", "as_wrong_state"),
        ("unavailable buffer at the supplied address", "buffer_unavailable"),
        ("unavailable texture at the supplied base and layout", "texture_unavailable"),
        ("unavailable texture at the supplied base and layout", "texture_no_resource"),
        ("unavailable texture at the supplied base and layout", "texture_unreadable"),
        ("unavailable texture at the supplied base and layout", "texture_over_64mib"),
        ("unavailable texture at the supplied base and layout", "partial_tile_xg_rows"),
        ("unavailable texture at the supplied base and layout", "partial_tile_beyond_xg_size"),
        ("unavailable texture at the supplied base and layout", "unsupported_desktop_format"),
        ("unavailable texture at the supplied base and layout", "console_layout_xg_rows"),
        ("unavailable texture at the supplied base and layout", "console_layout_without_footprints"),
        ("unavailable texture at the supplied base and layout", "console_layout_beyond_xg_size"),
        ("unavailable texture at the supplied base and layout", "overlapping_resource"),
    ]
    reasons = [reason for _, reason in cases]
    lines = [
        f"x2w-d3d12 Device::slot70 {what}: reason={reason} "
        "res{dim=3 fmt=98 size=128x128x2 mips=6 layout=0x105 flags=0x300000 align=65536 samples=1/0} "
        "view{dim=5 fmt=98 map=0x1688} dest=0x1 dest_in_view_heap=1 address=0x2 address_readable=1\n"
        for what, reason in cases
    ]
    refusals = triage_run.summarize_lines(lines)["slot70_refusals"]
    reported = sorted(key[0] for key in refusals)
    if reported != sorted(reasons):
        failures.append(f"slot70 reasons reported as {reported}, expected {sorted(reasons)}")
    # The acceleration-structure names come from the header, so a new one cannot be forgotten here.
    as_header = (Path(__file__).resolve().parent.parent / "src" / "startup_stubs" / "memory_srv_as.h").read_text(encoding="utf-8")
    body = as_header.split("as_srv_refusal_name", 1)[1].split("}", 1)[0]
    as_names = re.findall(r'return "(as_\w+)";', body)
    if len(as_names) < 3:
        failures.append(f"as_srv_refusal_name names not found in memory_srv_as.h: {as_names}")
    for name in as_names:
        if name not in triage_run.SLOT70_REASONS:
            failures.append(f"SLOT70_REASONS lacks acceleration-structure refusal {name}")


def check_empty_and_missing_dirs(failures: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        empty_dir = root / "empty"
        empty_dir.mkdir()
        missing_dir = root / "does_not_exist"

        for target in (empty_dir, missing_dir):
            report = triage_run.triage_run(target, shader_cache=missing_dir)
            if "Log files scanned: `0`" not in report:
                failures.append(f"expected 0 scanned files for {target}")
            if "_None observed._" not in report:
                failures.append(f"expected '_None observed._' for {target}")


def check_slot133_outcomes(failures: list[str]) -> None:
    # Device::slot133 logs every handled placement with a trailing "aliased|not aliased gpuva=..." field.
    prefix = "x2w-d3d12 Device::slot133(CreatePlacedResourceX?) "
    lines = [
        prefix + "address=0x1000 base=0x1000 offset=0x0 width=0x100 flags=0x0 state=0x0 clear=0x0 riid=ID3D12Resource -> 0x00000000 aliased gpuva=0x2000\n",
        prefix + "address=0x3000 base=0x3000 offset=0x0 width=0x100 flags=0x0 state=0x0 clear=0x0 riid=ID3D12Resource -> 0x00000000 not aliased gpuva=0x4000\n",
        prefix + "address=0x5000 base=0x5000 offset=0x0 width=0x100 flags=0x0 state=0x0 clear=0x0 riid=ID3D12Resource -> 0x80070057 not aliased gpuva=0x0\n",
        prefix + "texture address=0x6000 dim=3 64x64x1 mips=1 fmt=28 samples=1 flags=0x0 layout=0x0 state=0x0 clear=0x0 -> 0x00000000 not aliased []\n",
        prefix + "address=0x7000 not committed -> E_INVALIDARG\n",
        "x2w-d3d12 Device::slot15 not implemented\n",
    ]
    summary = triage_run.summarize_lines(lines)
    outcomes = dict(summary["slot133_outcomes"])
    if outcomes != {"aliased": 1, "not_aliased": 2, "failed": 2}:
        failures.append(f"slot133 outcomes wrong: {outcomes}")
    unhandled = dict(summary["d3d12_unhandled"])
    if unhandled != {"Device::slot133": 2, "Device::slot15": 1}:
        failures.append(f"slot133 successes counted as unhandled, or failures dropped: {unhandled}")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "stderr.txt").write_text("".join(lines), encoding="utf-8")
        report = triage_run.triage_run(Path(tmp))
    if "| 2 | not_aliased |" not in report or "| 1 | aliased |" not in report or "| 2 | failed |" not in report:
        failures.append("slot133 outcome table missing from the report:\n" + report)
    if "gpuva" in report or "0x4000" in report:
        failures.append("slot133 addresses leaked into the report:\n" + report)
    # Control: with the old classification (no slot133 rule) the same log counts the successes as unhandled.
    saved = (triage_run.RE_D3D12_SLOT133, triage_run.RE_D3D12_SLOT133_UNCOMMITTED)
    never = re.compile(r"(?!)")
    triage_run.RE_D3D12_SLOT133 = triage_run.RE_D3D12_SLOT133_UNCOMMITTED = never
    try:
        old = triage_run.summarize_lines(lines)["d3d12_unhandled"]
    finally:
        triage_run.RE_D3D12_SLOT133, triage_run.RE_D3D12_SLOT133_UNCOMMITTED = saved
    if old.get("Device::slot133") != 5:
        failures.append(f"control did not reproduce the old unhandled noise: {dict(old)}")


def check_compute_dispatch_refusals(failures: list[str]) -> None:
    refused = "x2w-draw compute 8d990b92ca548681 Dispatch(5, 5, 33) refused: "
    # The runtime's real line continues after the fifth number with the placed-input counters.
    totals = (
        "x2w-render compute dispatches: translated {}, refused {}, no translation {}, "
        "not modelled {}, builder gate refused {}; placed inputs from a GPU copy 6, "
        "from a title snapshot 7 (8 KiB)\n"
    )
    known = "an input is in a placed buffer that does not alias title memory"
    lines = [
        refused + known + "\n",
        refused + known + "\n",
        refused + "no translation\n",
        refused + "C:\\Users\\alice\\secret\\game.exe words\n",
        totals.format(1, 10, 0, 0, 0),
        totals.format(2, 20, 0, 0, 0),
        totals.format(0, 5, 0, 0, 0),
    ]
    summary = triage_run.summarize_lines(lines)
    counts = dict(summary["compute_refusals"])
    if counts != {known: 2, "no translation": 1, triage_run.OTHER: 1}:
        failures.append(f"compute refusal counts wrong: {counts}")
    if summary["compute_totals"] != {
        "translated": 2, "refused": 20, "no translation": 0, "not modelled": 0, "builder gate refused": 0,
    }:
        failures.append(f"compute totals did not take per-bucket maxima: {summary['compute_totals']}")
    with tempfile.TemporaryDirectory() as tmp:
        logdir = Path(tmp)
        (logdir / "stderr.txt").write_text("".join(lines), encoding="utf-8")
        # trap.log mirrors one line already in stderr.txt; the deduplication must not double-count it.
        (logdir / "trap.log").write_text(refused + known + "\n", encoding="utf-8")
        report = triage_run.triage_run(logdir)
    for snippet in (
        "### Compute Dispatch Refusals (logged lines, capped per process)",
        f"| 2 | `{known}` |",
        "| 1 | `no translation` |",
        "| 2 | 20 | 0 | 0 | 0 |",
    ):
        if snippet not in report:
            failures.append(f"compute dispatch section missing {snippet!r}:\n{report}")
    for private in ("alice", "secret", "8d990b92ca548681", "Dispatch(5, 5, 33)"):
        if private in report:
            failures.append(f"compute dispatch report copied private text {private!r}:\n{report}")
    # A totals-only log must still produce the section: the table is not the condition for it.
    totals_only = triage_run.summarize_lines([totals.format(3, 4, 0, 0, 0)])
    if totals_only["compute_totals"]["refused"] != 4 or totals_only["compute_refusals"]:
        failures.append(f"totals-only line not classified: {totals_only}")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "stderr.txt").write_text(totals.format(3, 4, 0, 0, 0), encoding="utf-8")
        report = triage_run.triage_run(Path(tmp))
    if "| 3 | 4 | 0 | 0 | 0 |" not in report:
        failures.append(f"totals-only log produced no totals row:\n{report}")
    # Negative control: without the rule the refusals and the section both disappear.
    saved = triage_run.RE_COMPUTE_DISPATCH_REFUSED
    triage_run.RE_COMPUTE_DISPATCH_REFUSED = re.compile(r"(?!)")
    try:
        old = triage_run.summarize_lines(lines)
        if old["compute_refusals"]:
            failures.append("control still classified compute refusals")
    finally:
        triage_run.RE_COMPUTE_DISPATCH_REFUSED = saved


def check_allowlist_covers_source_reasons(failures: list[str]) -> None:
    """Every reason literal the Dispatch refusal line can carry must be allowlisted.

    Reviewers flagged reasons from compute_root_srv_buffer, compute_token_output,
    volume_uav_range_error, load_compute_translation and indirect_table_buffer that had
    folded into `other (text omitted)`. Scanning the source here makes a new reason fail
    the test instead of silently disappearing from reports.
    """
    quote = chr(34)
    reason_start = re.compile(
        "^(?:a|an|the|no|not|zeros|formatted|translated indirect|manifest|native|root|pipeline|entry|"
        "more than|resource|view above|stride words)\\b",
        re.I,
    )
    # Source labels printed beside a reason, not refusal reasons themselves.
    labels = {
        "a GPU copy this list made", "a snapshot of title memory", "zeros for a null descriptor",
        "native", "native ", "no token",
    }

    def literals(text: str) -> set[str]:
        # The * matters: L"" pairs must stay aligned or every later string is mispaired.
        return {
            s for s in re.findall(quote + "([^" + quote + "]*)" + quote, text)
            if reason_start.match(s) and s not in labels
        }

    def function_body(text: str, name: str) -> str:
        m = re.search(r"\b" + re.escape(name) + r"\s*\(", text)
        if m is None:
            failures.append(f"source function {name} not found")
            return ""
        i = m.end()
        depth = 1
        while depth:
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
            i += 1
        while text[i] in " \n\t":
            i += 1
        start = i
        depth = 0
        for j in range(start, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:j + 1]
        failures.append(f"unbalanced source function {name}")
        return ""

    dispatch_path = REPO_ROOT / "src" / "startup_stubs" / "d3d12_compute_dispatch.inl"
    draw_path = REPO_ROOT / "src" / "startup_stubs" / "d3d12_draw.inl"
    token_path = REPO_ROOT / "src" / "startup_stubs" / "input_view_token.h"
    root_path = REPO_ROOT / "src" / "startup_stubs" / "translated_sampler_bindings.h"
    if not dispatch_path.exists() or not draw_path.exists() or not token_path.exists() or not root_path.exists():
        failures.append("compute Dispatch source files not found")
        return
    found = literals(dispatch_path.read_text(encoding="utf-8"))
    found |= literals(function_body(draw_path.read_text(encoding="utf-8"), "indirect_table_buffer"))
    found |= literals(function_body(token_path.read_text(encoding="utf-8"), "input_view_token_refusal"))
    found |= literals(function_body(root_path.read_text(encoding="utf-8"), "compute_root_refusal"))
    missing = sorted(s for s in found if s not in triage_run.COMPUTE_DISPATCH_REASONS)
    if missing:
        failures.append("source reasons missing from COMPUTE_DISPATCH_REASONS: " + ", ".join(repr(s) for s in missing))
    # The two entries a reviewer found stale on main must not come back.
    for stale in ("zeros for a null descriptor", "an output texture view is not 1D"):
        if stale in triage_run.COMPUTE_DISPATCH_REASONS:
            failures.append(f"stale reason still allowlisted: {stale!r}")


def check_cli_invocation(failures: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        log_file = Path(tmp) / "single.log"
        log_file.write_text(
            "x2w-dstorage   options=0x1 dest=0x0000018000001000 dest_size=0x10 "
            "source=0x1 offset=0x0 size=0x10 -> read failed\n",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [sys.executable, "-B", str(TOOLS_STARTUP / "triage_run.py"), str(log_file), "--max-items", "4"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            failures.append(f"CLI exited with {proc.returncode}: {proc.stderr}")
        elif "| 1 | read failed |" not in proc.stdout:
            failures.append(f"CLI output missing expected row: {proc.stdout!r}")


HEARTBEAT_FAILURES = (
    "x2w-dstorage heartbeat {second} s: failed requests by cause read-at-or-past-eof={a} read-crossing-eof=0 "
    "read-other={b} destination-capacity=3 destination-not-writable=0 zlib=11 bcpack=0 other=1\n"
)
HEARTBEAT_COMMIT = (
    "x2w-dstorage heartbeat {second} s: requests done=10, commit peak={peak} MiB current={current} MiB, "
    "live physical-page sections=4\n"
)
ENDPOINT_EVENTS = """\
  0.120 module load C:\\Users\\alice\\secret\\game.exe base=0x00007ff700000000
  1.500 exception 0x80000003 breakpoint at ntdll.dll+0x1234 first-chance params=[]
  2.000 exception 0x406d1388 thread name at game.exe+0x10 first-chance params=['0x1']
  250.250 exception 0xE06D7363 C++ exception at C:\\Users\\alice\\secret\\game.exe+0x55 first-chance params=['0x19930520', '0x00007ff7deadbeef']
  299.900 exception 0xC0000005 access violation at KERNELBASE.dll+0x9000 second-chance params=['0x0', '0x00007ff7cafebabe']
"""
ENDPOINT_FORBIDDEN = [
    "alice", "secret", "game.exe", "KERNELBASE", "ntdll", "deadbeef", "cafebabe", "0x19930520", "00007ff", "params",
]


def _endpoint_report(logs: dict[str, str]) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        logdir = Path(tmp)
        for name, text in logs.items():
            (logdir / name).write_text(text, encoding="utf-8")
        return triage_run.triage_run(logdir)


def _check_endpoint_complete(failures: list[str]) -> None:
    report = _endpoint_report(
        {
            "stderr.txt": HEARTBEAT_COMMIT.format(second=20, peak=900, current=800)
            + HEARTBEAT_FAILURES.format(second=20, a=1, b=2)
            + HEARTBEAT_COMMIT.format(second=290, peak=16208, current=15000)
            + HEARTBEAT_COMMIT.format(second=299, peak=14000, current=13000)  # a lower peak after a higher one
            + HEARTBEAT_FAILURES.format(second=299, a=7, b=9)
            + HEARTBEAT_FAILURES.format(second=50, a=99, b=99),
            "events.txt": ENDPOINT_EVENTS,
        }
    )
    for want in [
        "### Run End-Point",
        "| Peak commit (maximum of the `commit peak=` values) | `16208` MiB |",
        "| Last heartbeat | `299` s |",
        "| Confirmed debugger stop | not reported |",
        "| First observed exception | `0xe06d7363` (first-chance) |",
        "| Last observed exception | `0xc0000005` (second-chance) |",
        "| Observed exceptions | `2` |",
        "at heartbeat second `299`",
        "| read-at-or-past-eof | 7 |",
        "| read-other | 9 |",
        "| destination-capacity | 3 |",
        "| zlib | 11 |",
    ]:
        if want not in report:
            failures.append(f"run end-point: missing {want!r}\n{report}")
    for secret in ENDPOINT_FORBIDDEN:
        if secret in report:
            failures.append(f"run end-point leaked {secret!r}")
    for stepped_over in ("0x80000003", "0x406d1388"):
        if stepped_over in report.lower():
            failures.append(f"run end-point reported a stepped-over exception {stepped_over}")


def _check_endpoint_without_commit(failures: list[str]) -> None:
    report = _endpoint_report({"stderr.txt": HEARTBEAT_FAILURES.format(second=40, a=0, b=0)})
    for want in [
        "| Peak commit (maximum of the `commit peak=` values) | not reported |",
        "| Last heartbeat | `40` s |",
        "| Confirmed debugger stop | not reported |",
        "| Observed exceptions | `0` |",
        "at heartbeat second `40`",
    ]:
        if want not in report:
            failures.append(f"run end-point without commit line: missing {want!r}")
    report = _endpoint_report({"stderr.txt": "x2w-dstorage heartbeat 12 s: requests done=1, commit unknown, live physical-page sections=unknown\n"})
    if "| Peak commit (maximum of the `commit peak=` values) | not reported |" not in report or "| Last heartbeat | `12` s |" not in report:
        failures.append("run end-point: a 'commit unknown' heartbeat was not handled")
    if "_No failed-requests-by-cause heartbeat line._" not in report:
        failures.append("run end-point: missing the note for a run with no cause line")
    report = _endpoint_report({})
    if "| Last heartbeat | not reported |" not in report:
        failures.append("run end-point: an empty run must report no heartbeat")


def _check_endpoint_second_stop(failures: list[str]) -> None:
    events = (
        "  10.000 exception 0xC0000005 access violation at a.dll+0x1 first-chance params=[]\n"
        "  11.000 exception 0xC0000005 access violation at a.dll+0x1 second-chance params=[]\n"
        "debugger stop 0xc0000005 second-chance\n"
    )
    report = _endpoint_report({"events.txt": events})
    for want in [
        "| First observed exception | `0xc0000005` (first-chance) |",
        "| Last observed exception | `0xc0000005` (second-chance) |",
        "| Confirmed debugger stop | `0xc0000005` (second-chance) |",
        "| Observed exceptions | `2` |",
    ]:
        if want not in report:
            failures.append(f"run end-point with a second stop: missing {want!r}")


def _check_endpoint_breakpoint(failures: list[str]) -> None:
    events = (
        "  1.000 exception 0x80000003 breakpoint at ntdll.dll+0x13 first-chance params=[]\n"
        "  2.000 exception 0x80000003 breakpoint at app.exe+0x20 first-chance params=[]\n"
    )
    modern = _endpoint_report({"events.txt": events + "debugger stop 0x80000003 first-chance\n"})
    legacy = _endpoint_report({
        "events.txt": events,
        "run.out": "stopped at breakpoint (0x80000003) at app.exe+0x20 after 2.00 s (first chance) params=[]\n",
    })
    unfinished = _endpoint_report({"events.txt": events})
    for report in (modern, legacy):
        if "| Confirmed debugger stop | `0x80000003` (first-chance) |" not in report:
            failures.append("run end-point: stopping breakpoint was lost")
        if "| Observed exceptions | `0` |" not in report or "app.exe" in report:
            failures.append("run end-point: loader or assertion breakpoint details were counted or copied")
    if "| Confirmed debugger stop | not reported |" not in unfinished:
        failures.append("run end-point: first-chance event alone was classified as a stop")


def _check_endpoint_private_lines(failures: list[str]) -> None:
    hostile = (
        "  5.000 exception 0xE06D7363deadbeef C++ exception at X first-chance params=[]\n"  # not a 32-bit code
        "  6.000 exception 0xZZ00ZZ00 junk at Y second-chance\n"
        "  7.000 exception 0xC0000005 at C:\\Users\\alice\\x.dll+0x1 [secret](https://acme.example/leak) second-chance\n"
        "x2w-dstorage heartbeat 30 s: failed requests by cause read-other=5 acme_widget=99 zlib=0x7ff7deadbeef other=2\n"
        "x2w-dstorage heartbeat 31 s: requests done=1, commit peak=0x00007ff7deadbeef MiB current=1 MiB, live physical-page sections=1\n"
    )
    report = _endpoint_report({"events.txt": hostile})
    for needle in ["alice", "secret", "acme", "widget", "deadbeef", "leak", "http", "99 |"]:
        if needle in report:
            failures.append(f"run end-point copied hostile text {needle!r}\n{report}")
    if "| Observed exceptions | `1` |" not in report or "`0xc0000005` (second-chance)" not in report:
        failures.append("run end-point: only the well-formed 32-bit code should be reported")
    if "| Peak commit (maximum of the `commit peak=` values) | not reported |" not in report:
        failures.append("run end-point: a non-decimal peak must not be reported")


def _endpoint_failures() -> list[str]:
    failures: list[str] = []
    for check in (
        _check_endpoint_complete,
        _check_endpoint_without_commit,
        _check_endpoint_second_stop,
        _check_endpoint_breakpoint,
        _check_endpoint_private_lines,
    ):
        check(failures)
    return failures


def check_run_endpoint(failures: list[str]) -> None:
    failures.extend(_endpoint_failures())
    # Mutations: each wrong behaviour must make the end-point checks fail.
    mutations = {
        "peak taken from the last line instead of the maximum": ("_keep_peak", lambda old, new: new),
        "an earlier cause line replaces a later one": ("_is_later_sample", lambda old, new: old is None),
        "an out-of-order cause line replaces a later one": ("_is_later_sample", lambda old, new: True),
        "the exception code is not limited to 32 bits": (
            "RE_EXCEPTION",
            re.compile(r"^\s*\d+\.\d+\s+exception\s+(0x[0-9a-fA-F]+)\b.*?\b(first|second)-chance\b"),
        ),
        "stepped-over exceptions are counted": ("FILTERED_FIRST_CHANCE", set()),
    }
    for label, (name, replacement) in mutations.items():
        original = getattr(triage_run, name)
        setattr(triage_run, name, replacement)
        try:
            caught = bool(_endpoint_failures())
        finally:
            setattr(triage_run, name, original)
        if not caught:
            failures.append(f"mutation not caught by the run end-point checks: {label}")

def check_every_shader_reason_entry_is_reachable(failures: list[str]) -> None:
    # Each table entry is a distinct report token. A pattern that can never match, or a label whose
    # text changed, folds a known cause into "other" without failing anything else. The samples are
    # matched back to the table so a new entry without a sample fails here.
    samples = (
        ("native compute +0x14: unsupported instruction v_add3_u32 0xd76d0002u", "v_* instruction"),
        ("native compute +0x8: unsupported opcode 0xdeadbeefu", "unsupported opcode"),
        ("unknown gfx1013 opcode 64 at byte 8", "unsupported opcode"),
        ("internal: inconsistent DXIL declaration", "internal translator error"),
        ("native compute +0x10: unsupported pixel entry VGPR 2", "unsupported pixel entry VGPR"),
        ("unsupported startup runtime manifest bindings: SRV kind texture_srv 2d array",
         "runtime manifest: SRV kind texture_srv 2d array"),
        ("unsupported startup runtime manifest bindings: more than 8 UAVs", "runtime manifest: more than 8 UAVs"),
        ("unsupported startup runtime manifest bindings: more than 16 UAVs", "runtime manifest: more than 16 UAVs"),
        ("native compute +0x1c: unproven resource descriptor s12", "unproven resource descriptor"),
        ("native compute +0x20: unbound numeric SGPR s0", "unbound numeric SGPR"),
        ("unknown gfx1013 instruction format at byte 24", "undecodable word"),
        ("graphics request key mismatch or missing root", "graphics request key mismatch"),
        ("compute request key mismatch", "compute request key mismatch"),
        ("stale pixel input description: graphics request key mismatch", "stale pixel input description"),
        ("pixel input description names another pipeline", "pixel input description names another pipeline"),
        ("contradictory pixel input enable/address masks", "contradictory pixel input enable/address masks"),
        ("pixel input enable mask missing from the stream description", "invalid pixel input description"),
        ("invalid pixel input description", "invalid pixel input description"),
        ("image_load_mip tfe", "image_load_mip tfe"),
        ("image_load_mip a16", "image_load_mip a16"),
        ("buffer_load_format_xyzw requires descriptor FORMAT and DST_SEL", "buffer_* instruction"),
        ("SDWA UNUSED_SEXT", "SDWA UNUSED_SEXT"),
        ("SDWA dst_unused:UNUSED_PRESERVE needs a tracked destination", "SDWA dst_unused"),
        ("undecodable word at +0x10", "undecodable word"),
        ("numeric use of s0 holding a descriptor", "numeric use of scalar register"),
        ("operand v[0:3] is not a single register", "unsupported operand"),
        ("modifier r128 is not lowered", "unsupported modifier"),
        ("descriptor operand s[0:7]", "descriptor operand"),
        ("sampler operand s[8:11]", "sampler operand"),
        ("mask from descriptor data", "mask from descriptor data"),
        ("s_load of 4 dwords from an unaligned address", "s_load form"),
        ("v_mov_b32 SDWA sel_enc", "v_* SDWA form"),
        ("v_mov_b32 with clamp", "v_* with modifier"),
        ("v_mov_b32", "v_* instruction"),
    )
    covered: set[int] = set()
    for line, expected in samples:
        got = triage_run.classify_shader_reason(line)
        if got != expected:
            failures.append(f"classify_shader_reason({line!r}) -> {got!r}, expected {expected!r}")
        for index, (pattern, _) in enumerate(triage_run.SHADER_REASONS):
            if pattern.match(line):
                covered.add(index)
                break
    missing = [index for index in range(len(triage_run.SHADER_REASONS)) if index not in covered]
    for index in missing:
        failures.append(
            f"SHADER_REASONS[{index}] ({triage_run.SHADER_REASONS[index][0].pattern!r}) has no sample line"
        )
    if triage_run.classify_shader_reason("a reason nobody modelled") != triage_run.OTHER:
        failures.append("an unmodelled reason did not fall back to the other token")

def check_indirect_outcomes(failures: list[str]) -> None:
    initial = (
        "x2w-render indirect: forwarded: draw 2; refused graphics-pipeline: dispatchmesh 5; "
        "compute-pipeline: dispatch 3; placeholder-signature: drawindexed 1; other: other 1"
    )
    later = initial.replace("dispatchmesh 5", "dispatchmesh 12")
    older = initial.replace("dispatchmesh 5", "dispatchmesh 4")
    invalid = (
        later.replace("other: other 1", r"other: C:\Users\alice\secret.exe"),
        later.replace("draw 2", "draw 2 draw 99"),
        later.replace("dispatchmesh 12", "dispatchmesh 99999999999999999999"),
        later.replace("dispatchmesh 12", "dispatchmesh -99"),
        later.replace("; other: other 1", ""),
        later.replace("forwarded: draw 2", "forwarded: draw 2 dispatchmesh 0x00007ff712345678"),
    )
    zero = (
        "x2w-render indirect: forwarded: 0; refused graphics-pipeline: 0; "
        "compute-pipeline: 0; placeholder-signature: 0; other: 0"
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "stderr.txt").write_text("\n".join((initial, later, later, *invalid)), encoding="utf-8")
        (root / "trap.log").write_text(initial + "\n" + older + "\n", encoding="utf-8")
        report = triage_run.triage_run(root)
        expected = (
            "### `ExecuteIndirect` Outcomes",
            "| forwarded | 0 | 0 | 2 | 0 | 0 |",
            "| refused graphics-pipeline | 0 | 0 | 0 | 0 | 12 |",
            "| compute-pipeline | 0 | 3 | 0 | 0 | 0 |",
            "| placeholder-signature | 0 | 0 | 0 | 1 | 0 |",
            "| other | 1 | 0 | 0 | 0 | 0 |",
        )
        for snippet in expected:
            if snippet not in report:
                failures.append(f"missing indirect summary line: {snippet!r}")
        for secret in ("alice", "secret.exe", "0x00007ff712345678"):
            if secret in report:
                failures.append(f"indirect summary copied private text: {secret!r}")
        log = root / "stderr.txt"
        log.write_text(zero + "\n", encoding="utf-8")
        if "| forwarded | 0 | 0 | 0 | 0 | 0 |" not in triage_run.triage_run(log):
            failures.append("a complete zero snapshot was not reported")
        log.write_text("\n".join(invalid), encoding="utf-8")
        if "### `ExecuteIndirect` Outcomes" in triage_run.triage_run(log):
            failures.append("a malformed snapshot produced an indirect summary")


def check_indirect_pipeline_refusals(failures: list[str]) -> None:
    first = (
        "x2w-d3d12 indirect-pipeline refusal 1: key=0123456789abcdef "
        "reason=graphics/no_translation calls=4"
    )
    later = first.replace("calls=4", "calls=9")
    compute = (
        "x2w-d3d12 indirect-pipeline refusal 2: key=fedcba9876543210 "
        "reason=compute/no_compute_pipeline calls=3"
    )
    placeholder = (
        "x2w-d3d12 indirect-pipeline refusal 3: key=aaaaaaaaaaaaaaaa "
        "reason=placeholder/placeholder_signature calls=1"
    )
    key_lines = (
        "x2w-d3d12 indirect-pipeline key-total 1: key=0123456789abcdef calls=9",
        "x2w-d3d12 indirect-pipeline key-total 2: key=fedcba9876543210 calls=3",
        "x2w-d3d12 indirect-pipeline key-total 1: key=0123456789abcdef calls=4",
    )
    count_lines = (
        "x2w-d3d12 indirect-pipeline count dispatchmesh graphics/mesh_profile_missing 20",
        "x2w-d3d12 indirect-pipeline count dispatchmesh graphics/mesh_profile_missing 7",
        "x2w-d3d12 indirect-pipeline count draw graphics/no_translation 5",
    )
    overflow_old = "x2w-d3d12 indirect-pipeline key-overflow: keys 10 calls 20 unstored-calls 1"
    overflow = "x2w-d3d12 indirect-pipeline key-overflow: keys 268 calls 12000 unstored-calls 5"
    unkeyed_old = "x2w-d3d12 indirect-pipeline no-pipeline-key: calls 2"
    unkeyed = "x2w-d3d12 indirect-pipeline no-pipeline-key: calls 7"
    private = "x2w-d3d12 indirect-pipeline refusal 4: key=0123456789abcdef reason=NOT_A_CODE calls=99"
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "stderr.txt"
        log.write_text(
            "\n".join((first, later, compute, placeholder, *key_lines, *count_lines, overflow_old, overflow,
                       unkeyed_old, unkeyed, private)),
            encoding="utf-8")
        report = triage_run.triage_run(log)
        shareable = triage_run.triage_run(log, shareable=True)
        for snippet in (
            "### `ExecuteIndirect` Refusal Causes",
            "| 9 | graphics | no_translation | 0123456789abcdef |",
            "| 3 | compute | no_compute_pipeline | fedcba9876543210 |",
            "| 1 | placeholder | placeholder_signature | aaaaaaaaaaaaaaaa |",
            "### `ExecuteIndirect` Refusal Keys",
            "| 9 | 0123456789abcdef |",
            "Key overflow: `268` keys, `12000` calls, `5` unstored calls.",
            "No pipeline key: `7` calls.",
            "| 20 | dispatchmesh | graphics | mesh_profile_missing |",
            "| 5 | draw | graphics | no_translation |",
        ):
            if snippet not in report:
                failures.append(f"missing pipeline refusal line: {snippet!r}")
        if "| 4 | 0123456789abcdef |" in report or "| 7 | dispatchmesh | graphics | mesh_profile_missing |" in report:
            failures.append("a later smaller cumulative count replaced the higher one")
        for snippet in (
            "| 9 | graphics | no_translation |",
            "| 3 | compute | no_compute_pipeline |",
            "| 1 | placeholder | placeholder_signature |",
            "Key overflow: `268` keys, `12000` calls, `5` unstored calls.",
            "No pipeline key: `7` calls.",
            "| 20 | dispatchmesh | graphics | mesh_profile_missing |",
            "| 5 | draw | graphics | no_translation |",
        ):
            if snippet not in shareable:
                failures.append(f"missing shareable pipeline refusal line: {snippet!r}")
        if "### `ExecuteIndirect` Refusal Keys" in shareable:
            failures.append("shareable output included the per-key table")
        for secret in ("0123456789abcdef", "fedcba9876543210", "aaaaaaaaaaaaaaaa", "NOT_A_CODE"):
            if secret in shareable:
                failures.append(f"shareable output copied a key or private text: {secret!r}")
        if "NOT_A_CODE" in report:
            failures.append("pipeline refusal table copied a malformed reason")
        if "calls=4" in report or "No pipeline key: `2` calls." in report:
            failures.append("an older cumulative count replaced the later one")
        log.write_text(private + "\n", encoding="utf-8")
        if "### `ExecuteIndirect` Refusal Causes" in triage_run.triage_run(log):
            failures.append("a malformed pipeline refusal produced a section")


def check_direct_draw_census(failures: list[str]) -> None:
    first = (
        "x2w-d3d12 direct-draw refusal 1: key=0123456789abcdef "
        "reason=no_pipeline_bound calls=2 first_seen_frame=3"
    )
    later = first.replace("calls=2", "calls=4")
    manifest = (
        "x2w-d3d12 direct-draw refusal 2: key=fedcba9876543210 "
        "reason=manifest_absent calls=1 first_seen_frame=7"
    )
    unknown = (
        "x2w-d3d12 direct-draw refusal 3: key=aaaaaaaaaaaaaaaa "
        "reason=new_private_reason calls=2 first_seen_frame=9"
    )
    summary = "x2w-d3d12 direct-draw refusals: total 7; distinct keys 3, distinct pairs 3 (overflow calls 0)"
    key_lines = (
        "x2w-d3d12 direct-draw key-total 1: key=0123456789abcdef calls=4",
        "x2w-d3d12 direct-draw key-total 2: key=fedcba9876543210 calls=1",
    )
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "stderr.txt"
        log.write_text("\n".join((first, later, manifest, unknown, summary, *key_lines)), encoding="utf-8")
        report = triage_run.triage_run(log)
        for snippet in (
            "- Direct draws not drawn: `7` (3 keys, 3 pairs)",
            "### Direct Draw Refusals",
            "Census total `7`; distinct keys `3`, distinct pairs `3`, overflow calls `0`.",
            "| 4 | no_pipeline_bound | 0123456789abcdef | 3 |",
            "| 1 | manifest_absent | fedcba9876543210 | 7 |",
            "| 2 | other (text omitted) | aaaaaaaaaaaaaaaa | 9 |",
            "#### Direct Draw Refusal Keys",
        ):
            if snippet not in report:
                failures.append(f"missing direct draw census line: {snippet!r}")
        if "new_private_reason" in report:
            failures.append("direct draw census copied an unlisted reason")

        shareable = triage_run.triage_run(log, shareable=True)
        if "0123456789abcdef" in shareable or "| 4 | no_pipeline_bound |" not in shareable:
            failures.append("shareable direct draw census kept a key or lost its reason")

        malformed = summary.replace("total 7", "total 7x")
        log.write_text("\n".join((first, malformed)), encoding="utf-8")
        malformed_report = triage_run.triage_run(log)
        if "Direct draws not drawn" in malformed_report:
            failures.append("malformed direct draw census produced a total")


def check_paired_path_report(failures: list[str]) -> None:
    run_a = "\n".join((
        "x2w-render totals: resets 1, translated draws 10 (not drawn 3), pipelines translated 1 / missing 0",
        "x2w-render indirect: forwarded: draw 2; refused graphics-pipeline: 0; compute-pipeline: dispatch 3; "
        "placeholder-signature: other 4; other: 0",
        "x2w-render compute dispatches: translated 5, refused 6, no translation 1, not modelled 0, builder gate refused 0",
        "x2w-d3d12 direct-draw refusals: total 3; distinct keys 1, distinct pairs 1 (overflow calls 0)",
        "x2w-d3d12 direct-draw refusal 1: key=0123456789abcdef reason=manifest_absent calls=3 first_seen_frame=2",
    ))
    run_b = "\n".join((
        "x2w-render totals: resets 1, translated draws 14 (not drawn 2), pipelines translated 1 / missing 0",
        "x2w-render indirect: forwarded: draw 5; refused graphics-pipeline: 0; compute-pipeline: dispatch 1; "
        "placeholder-signature: other 2; other: 0",
        "x2w-render compute dispatches: translated 8, refused 4, no translation 0, not modelled 0, builder gate refused 0",
        "x2w-d3d12 direct-draw refusals: total 2; distinct keys 2, distinct pairs 2 (overflow calls 0)",
        "x2w-d3d12 direct-draw refusal 1: key=0123456789abcdef reason=manifest_absent calls=1 first_seen_frame=4",
        "x2w-d3d12 direct-draw refusal 2: key=fedcba9876543210 reason=no_pipeline_bound calls=1 first_seen_frame=5",
    ))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a").mkdir()
        (root / "b").mkdir()
        (root / "a" / "stderr.txt").write_text(run_a, encoding="utf-8")
        (root / "b" / "stderr.txt").write_text(run_b, encoding="utf-8")
        report = triage_run.triage_run_pair(root / "a", root / "b", max_items=16, shareable=True)
        for snippet in (
            "## Paired Path Comparison",
            "| Direct draws not drawn | 3 | 2 | -1 |",
            "| Translated draw calls (direct + indirect) | 10 | 14 | 4 |",
            "| ExecuteIndirect forwarded draw | 2 | 5 | 3 |",
            "| ExecuteIndirect placeholder-signature | 4 | 2 | -2 |",
            "| ExecuteIndirect compute-pipeline refusal | 3 | 1 | -2 |",
            "| Compute dispatches translated | 5 | 8 | 3 |",
            "| manifest_absent | 3 | 1 | -2 |",
            "| no_pipeline_bound | 0 | 1 | 1 |",
        ):
            if snippet not in report:
                failures.append(f"missing paired path line: {snippet!r}")
        if str(root) in report:
            failures.append("paired path report copied an input path")


def check_direct_draw_allowlist(failures: list[str]) -> None:
    source = (REPO_ROOT / "src" / "startup_stubs" / "d3d12_draw.inl").read_text(encoding="utf-8")
    calls = re.findall(r"note_draw_refusal\((.*?)\);", source, re.S)
    found = {code for call in calls for code in re.findall(r'"([a-z][a-z0-9_]{1,63})"', call)}
    missing = sorted(found - triage_run.DIRECT_DRAW_REASONS)
    stale = sorted(triage_run.DIRECT_DRAW_REASONS - found)
    if missing:
        failures.append("direct draw reasons missing from allowlist: " + ", ".join(missing))
    if stale:
        failures.append("stale direct draw reasons still allowlisted: " + ", ".join(stale))


def check_gpu_memory_budget(failures: list[str]) -> None:
    def sample(local, texture, commit=""):
        return (
            f'x2w-budget local={local} nonlocal=2/8 placed=10000/2+20000/3 texture={texture} '
            f'buffer=1/1+0/0 upload=0/0+0/0 readback=0/0+0/0 heap=0/0+0/0 unmeasured=0{commit}'
        )

    # The system commit and pool counters report_budget() appends (known, and unavailable).
    with_commit = " commit=14335/16100 avail=1765 sections=113609 slabs=3 slots=113000/609 job_peak=14250 job_limit=14336"
    commit_n_a = " commit=n/a avail=n/a sections=n/a slabs=n/a slots=n/a job_peak=n/a job_limit=none"

    high_usage = sample("2500/3000", "100/5+40/2")
    high_ratio = sample("1800/1000", "150/7+50/3")
    high_retained = sample("n/a", "250/8+900/40").replace("nonlocal=2/8", "nonlocal=n/a")
    malformed = (
        sample("4000/1", "500/7+950/4").replace(" unmeasured=0", ""),
        sample("9000/1", "900/1+999/1").replace(" buffer=1/1+0/0", r" buffer=C:\Users\alice"),
        sample("9000/1", "900/1+999/1") + " path=secret.exe",
        sample("9000/1", "900/1+999/1", " commit=14335/x avail=1765 sections=1 slabs=1 slots=1/1"),
        sample("9000/1", "900/1+999/1", with_commit + " path=secret.exe"),
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        log = root / "stderr.txt"
        samples = (high_usage, high_ratio, sample("2100/1800", "170/8+80/4", with_commit), high_retained,
                   sample("5000/0", "300/9+10/3", commit_n_a), sample("1000/1000", "90/6+20/1"), *malformed)
        log.write_text("\n".join(samples), encoding="utf-8")
        (root / "trap.log").write_text(high_ratio + "\n", encoding="utf-8")
        report = triage_run.triage_run(root)
        for snippet in (
            "### GPU Memory Budget",
            "Complete samples: `6`",
            "Samples above local budget: `2` of `4`",
            "| Highest local usage-to-budget ratio | 1800 | 1000 | 150 | 50 | 3 |",
            "| Most retained texture bytes | n/a | n/a | 250 | 900 | 40 |",
        ):
            if snippet not in report:
                failures.append(f"missing memory budget line: {snippet!r}")
        for private in ("alice", "secret.exe"):
            if private in report:
                failures.append(f"memory budget copied private text: {private!r}")
        log.write_text("\n".join(malformed), encoding="utf-8")
        if "### GPU Memory Budget" in triage_run.triage_run(log):
            failures.append("incomplete or malformed budget rows produced a section")
        log.write_text(high_retained, encoding="utf-8")
        report = triage_run.triage_run(log)
        if "Highest local usage-to-budget ratio" in report or "Most retained texture bytes" not in report:
            failures.append("an unavailable DXGI budget hid the retained-texture sample or produced a ratio")

        # 10+20+5+8+9+7+11 = 70 live bytes, 1+2+1+1+1+0+1 = 7 live objects,
        # 1+0+0+1+0+1+1 = 4 retained bytes, 1+0+0+0+0+1+0 = 2 retained objects.
        parts = ((10, 1, 1, 1), (20, 2, 0, 0), (5, 1, 0, 0), (8, 1, 1, 0),
                 (9, 1, 0, 0), (7, 0, 1, 1), (11, 1, 1, 0))
        columns = " " + " ".join(
            f"{name}={live_bytes}/{live_objects}+{retained_bytes}/{retained_objects}"
            for name, (live_bytes, live_objects, retained_bytes, retained_objects)
            in zip(triage_run.UPLOAD_CREATORS, parts))
        balanced = sample("1000/1000", "1/1+0/0").replace("upload=0/0+0/0", "upload=70/7+4/2" + columns)
        unbalanced = balanced.replace("upload_ring=10/1+1/1", "upload_ring=11/1+1/1", 1)
        partial = balanced.replace(" upload_other=11/1+1/0", "", 1)
        if triage_run.upload_columns_balanced(sample("1000/1000", "1/1+0/0")) is not None:
            failures.append("a budget line without creator columns was not accepted as the old shape")
        if triage_run.RE_GPU_BUDGET.fullmatch(balanced) is None or triage_run.upload_columns_balanced(balanced) is not True:
            failures.append("a balanced upload-creator line did not match")
        if triage_run.RE_GPU_BUDGET.fullmatch(unbalanced) is None or triage_run.upload_columns_balanced(unbalanced) is not False:
            failures.append("an unbalanced upload-creator line was accepted as adding up")
        if triage_run.RE_GPU_BUDGET.fullmatch(partial) is not None or triage_run.upload_columns_balanced(partial) is not False:
            failures.append("a budget line with only some creator columns matched")
        log.write_text(balanced + "\n", encoding="utf-8")
        report = triage_run.triage_run(log)
        if "### GPU Memory Budget" not in report or "Complete samples: `1`" not in report:
            failures.append("a balanced upload-creator line was not a complete budget sample")
        log.write_text(unbalanced + "\n", encoding="utf-8")
        if "Complete samples: `1`" not in triage_run.triage_run(log):
            failures.append("an unbalanced creator line stopped being a complete sample")
        log.write_text(partial + "\n", encoding="utf-8")
        if "### GPU Memory Budget" in triage_run.triage_run(log):
            failures.append("a partial creator line produced a budget section")


def main() -> int:
    failures: list[str] = []
    check_aggregation_and_redaction(failures)
    check_private_text_never_echoed(failures)
    check_review_regressions(failures)
    check_every_slot70_reason_is_reported(failures)
    check_empty_and_missing_dirs(failures)
    check_cli_invocation(failures)
    check_slot133_outcomes(failures)
    check_compute_dispatch_refusals(failures)
    check_allowlist_covers_source_reasons(failures)
    check_indirect_outcomes(failures)
    check_indirect_pipeline_refusals(failures)
    check_direct_draw_census(failures)
    check_paired_path_report(failures)
    check_direct_draw_allowlist(failures)
    check_gpu_memory_budget(failures)
    check_run_endpoint(failures)
    check_every_shader_reason_entry_is_reachable(failures)
    for item in failures:
        print("FAIL", item)
    print(f"startup triage_run checks: {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
