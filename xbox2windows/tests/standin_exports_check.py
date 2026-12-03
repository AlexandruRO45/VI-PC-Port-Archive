#!/usr/bin/env python3
"""Unit, error-path and mutation tests for tools/standin_exports.py (Refs #1149).

tools/standin_exports.py builds the static export catalogs behind
tools/compat_report.py: load_catalogs() reads the shim .def files in
DEFAULT_DEFS (tools/gdk_shim_coverage.py) plus the xgameruntime thunk
table, and export_coverage() classifies one import as implemented,
trap, absent or unmeasured. The source itself is unchanged by this
change; only tests are added.

The check runs against the real repository (every DEFAULT_DEFS stem,
xgameruntime.dll and an unknown DLL) and against synthetic temporary
repository trees that exercise every parser helper and its exact
ValueError messages. It then runs a self-contained mutation harness:
each of the six copy-mutations below is applied to a copy of
tools/standin_exports.py in a temporary sandbox, loaded as a separate
module, and run against the control case that must catch it. A
mutation that survives (its control still passes) fails the check.
Every temporary directory is registered in _TEMPDIRS and removed in
the finally block of main(), whether the run passes or fails.

No check here uses a bare exception-type-only assertion or a broad
except: every refusal pins the exact exception type and message
substring.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/standin_exports_check.py
/tmp/pe-env/bin/python -B tests/standin_exports_check.py --mutate <name>
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^standin_exports' -V
"""

import importlib.util
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SOURCE = TOOLS / "standin_exports.py"
sys.path.insert(0, str(TOOLS))

import standin_exports as se  # noqa: E402
from gdk_shim_coverage import DEFAULT_DEFS, read_def_exports  # noqa: E402

COUNT = 0
_TEMPDIRS = []


def check(condition, label):
    global COUNT
    COUNT += 1
    if not condition:
        raise AssertionError(f"standin_exports: {label}")


def expect_value_error(func, substring, label):
    """Run func(); it must raise ValueError whose message holds substring."""
    try:
        func()
    except ValueError as exc:
        check(substring in str(exc), f"{label}: {exc!r} lacks {substring!r}")
        return
    raise AssertionError(f"{label}: expected ValueError containing {substring!r}")


def make_root(entries):
    """Create a temporary repository tree; the caller never removes it.

    Every directory is registered in _TEMPDIRS and removed in the
    finally block of main(). Values are str (UTF-8 text) or bytes.
    """
    tmp = tempfile.TemporaryDirectory()
    _TEMPDIRS.append(tmp)
    root = Path(tmp.name)
    for rel, content in entries.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    return root


def patch_root(module, root):
    """Point module.ROOT at a synthetic tree, returning the old value."""
    old = module.ROOT
    module.ROOT = root
    return old


# ---------------------------------------------------------------- real repo

def _direct_export_source(rel_path, symbol):
    for lineno, line in enumerate(
        (ROOT / rel_path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if "__declspec(dllexport)" in line and symbol in line:
            return f"{rel_path}:{lineno}"
    raise AssertionError(f"{symbol} export not found in {rel_path}")


def test_real_catalogs():
    modules = [stem + ".dll" for stem in DEFAULT_DEFS]
    modules += ["xgameruntime.dll", "unknown.dll", "XMem.DLL", "xmem.dll"]
    catalogs = se.load_catalogs(modules)
    expected = set(modules[:8]) | {"xgameruntime.dll"}
    check(set(catalogs) == expected,
          f"load_catalogs keys {sorted(catalogs)} != {sorted(expected)}")
    counts = {"xmem": 54, "d3d12_xs": 87, "acphal": 10, "chad": 5,
              "xapu": 6, "xcrdapi": 3, "xg_xs": 2, "gameinput": 2}
    for stem, path in DEFAULT_DEFS.items():
        catalog = catalogs[stem + ".dll"]
        declarations = read_def_exports(ROOT / path)
        check(catalog.names_source == f"{path}:{declarations[0].line}",
              f"{stem} names_source {catalog.names_source}")
        check(len(catalog.entries) == counts[stem],
              f"{stem} entries {len(catalog.entries)} != {counts[stem]}")
        for entry in catalog.entries.values():
            check(entry.status in se.STATUSES,
                  f"{stem} status {entry.status!r} not in STATUSES")
        for declaration in declarations:
            check(declaration.name in catalog.entries
                  or declaration.noname,
                  f"{stem} missing name {declaration.name}")
            if declaration.ordinal is not None:
                check(declaration.ordinal in catalog.entries,
                      f"{stem} missing ordinal {declaration.ordinal}")
                check(catalog.entries[declaration.ordinal]
                      == catalog.entries.get(declaration.name,
                                             catalog.entries[declaration.ordinal]),
                      f"{stem} ordinal {declaration.ordinal} evidence differs")
    # Complete ordinal lists (xmem, gameinput) cite the DEF as the
    # ordinals source; every other stem leaves it unset.
    for stem in ("xmem", "gameinput"):
        check(catalogs[stem + ".dll"].ordinals_source
              == catalogs[stem + ".dll"].names_source,
              f"{stem} ordinals_source should equal names_source")
    for stem in ("d3d12_xs", "acphal", "chad", "xapu", "xcrdapi", "xg_xs"):
        check(catalogs[stem + ".dll"].ordinals_source is None,
              f"{stem} ordinals_source should be None")
    check(Counter(e.status for e in catalogs["xmem.dll"].entries.values())
          == Counter({"implemented": 52, "unmeasured": 2}),
          "xmem status counts differ")
    check(Counter(e.status for e in catalogs["acphal.dll"].entries.values())
          == Counter({"trap": 9, "implemented": 1}),
          "acphal status counts differ")
    check(Counter(e.status for e in catalogs["d3d12_xs.dll"].entries.values())
          == Counter({"implemented": 35, "unmeasured": 52}),
          "d3d12_xs status counts differ")
    mesh86_upload = catalogs["d3d12_xs.dll"].lookup("x2w_budget_mesh86_upload_for_test")
    check(mesh86_upload.status == "unmeasured" and
          mesh86_upload.source == _direct_export_source(
              "src/startup_stubs/d3d12_xs_device.cpp", "x2w_budget_mesh86_upload_for_test"),
          "d3d12_xs Mesh86 upload test export evidence")
    check(Counter(e.status for e in catalogs["xgameruntime.dll"].entries.values())
          == Counter({"implemented": 38}),
          "xgameruntime status counts differ")

    xmem = catalogs["xmem.dll"]
    check(xmem.lookup("XMemAlloc").status == "implemented", "xmem XMemAlloc")
    check(xmem.lookup("XMemAlloc").behavior == "src/xmem_shim.cpp:84",
          f"xmem XMemAlloc behavior {xmem.lookup('XMemAlloc').behavior}")
    check(xmem.lookup(1) == xmem.lookup("XMemAlloc"), "xmem ordinal 1")
    check(xmem.lookup(5).behavior == "src/xmem_shim.cpp:84",
          "xmem ordinal 5 is XMemAllocDefault")
    check(xmem.lookup("XMemTransferMemory").status == "unmeasured",
          "xmem XMemTransferMemory is unreviewed")
    check(xmem.lookup("XMemTransferMemory").behavior is None,
          "xmem unmeasured behavior should be None")
    check(xmem.lookup("NoSuchExport").status == "absent",
          "xmem absent name should be absent")
    check(xmem.lookup("NoSuchExport").source == "src/xmem_shim.def:3",
          "xmem absent name source should be the first DEF export")
    check(xmem.lookup(999).status == "absent", "xmem absent ordinal")
    check(xmem.lookup(65535).status == "absent", "xmem ordinal 65535")

    gameinput = catalogs["gameinput.dll"]
    check(gameinput.lookup("GameInputCreate").status == "implemented",
          "gameinput GameInputCreate")
    check(gameinput.lookup("GameInputCreate").behavior
          == "src/startup_stubs/gameinput.cpp:964",
          "gameinput GameInputCreate behavior source")
    check(gameinput.lookup(1) == gameinput.lookup("GameInputCreate"),
          "gameinput ordinal 1")

    acphal = catalogs["acphal.dll"]
    check(acphal.lookup("AcpHalCreate").status == "trap", "acphal trap")
    check(acphal.lookup("AcpHalCreate").behavior
          == "src/startup_stubs/acphal.cpp:425",
          "acphal AcpHalCreate behavior source")
    check(acphal.lookup("x2w_acphal_xma_activity").status == "implemented",
          "acphal implemented helper")
    # Names are absent when the DEF lists them nowhere, but ordinals
    # are unmeasured when the ordinal list is incomplete.
    check(acphal.lookup("NoSuchExport").status == "absent",
          "acphal absent name should be absent")
    check(acphal.lookup(999).status == "unmeasured",
          "acphal absent ordinal should be unmeasured")
    check(acphal.lookup(999).source is None,
          "acphal unmeasured ordinal source should be None")

    check(catalogs["chad.dll"].lookup("XDspActivate").status == "trap",
          "chad trap")
    check(catalogs["xapu.dll"].lookup("XApuConnect").status == "trap",
          "xapu trap")
    check(catalogs["xapu.dll"].lookup("x2w_xapu_command_counts").status
          == "implemented", "xapu implemented helper")
    check(catalogs["xg_xs.dll"].lookup("XGCreateTextureComputer").status
          == "trap", "xg_xs trap")
    check(catalogs["xcrdapi.dll"].lookup("DStorageGetFactory").status
          == "implemented", "xcrdapi implemented")

    d3d12 = catalogs["d3d12_xs.dll"]
    for name in ("IID_ID3D12Device", "IID_ID3D12CommandAllocator",
                 "WKPDID_D3DDebugObjectNameW"):
        evidence = d3d12.lookup(name)
        check(evidence.status == "implemented", f"d3d12_xs {name}")
        check(evidence.behavior == "src/d3d12_xs_iids.cpp:1",
              f"d3d12_xs {name} behavior {evidence.behavior}")
    check(d3d12.lookup("IID_ID3D12Device").source
          == "src/d3d12_xs_shim.def:13",
          "d3d12_xs IID_ID3D12Device DEF source")
    check(d3d12.lookup("D3D12SerializeVersionedRootSignature").status
          == "implemented", "d3d12_xs reviewed root signature export")
    evidence = d3d12.lookup("x2w_d3d12_mesh86_material_resolve")
    check(evidence is not None and evidence.status == "unmeasured"
          and evidence.source == _direct_export_source(
              "src/startup_stubs/d3d12_xs_device.cpp",
              "x2w_d3d12_mesh86_material_resolve"),
          "d3d12_xs Mesh86 material resolver export evidence")
    check(d3d12.lookup("x2w_d3d12_compute_census").status == "unmeasured",
          "d3d12_xs direct export is unmeasured")
    check(d3d12.lookup("x2w_d3d12_compute_census").source
          == _direct_export_source(
              "src/startup_stubs/d3d12_compute_dispatch.inl",
              "x2w_d3d12_compute_census"),
          "d3d12_xs direct export source is the included file")
    check(d3d12.lookup("x2w_d3d12_gpu_to_cpu_snapshot").status == "unmeasured",
          "d3d12_xs GPU-to-CPU census export")
    check(d3d12.lookup("NoSuchExport").status == "absent",
          "d3d12_xs absent name")
    check(d3d12.lookup(999).status == "unmeasured",
          "d3d12_xs absent ordinal is unmeasured")

    runtime = catalogs["xgameruntime.dll"]
    check(runtime.names_source == "src/xgameruntime_shim.cpp:197",
          f"xgameruntime names_source {runtime.names_source}")
    check(runtime.ordinals_source is None, "xgameruntime ordinals_source")
    check(len(runtime.entries) == 38, "xgameruntime entries")
    for name in ("XUserAddAsync", "XGameSaveCreateContainer",
                 "XPackageMount", "XTaskQueueCreate"):
        check(runtime.lookup(name).status == "implemented",
              f"xgameruntime {name}")
    check(runtime.lookup("XUserAddAsync").behavior
          == "src/xgameruntime_shim.cpp:198",
          "xgameruntime table row behavior source")
    check(runtime.lookup("XGameRuntimeShimGetLog").status == "implemented",
          "xgameruntime GetLog")
    check(runtime.lookup("XGameRuntimeShimGetLog").behavior
          == "src/xgameruntime_shim.cpp:1636",
          "xgameruntime GetLog behavior source")
    check(runtime.lookup("XGameRuntimeShimClearLog").status == "implemented",
          "xgameruntime ClearLog")
    check(runtime.lookup("NoSuchExport").status == "absent",
          "xgameruntime absent name")
    check(se.load_catalogs([]) == {}, "load_catalogs([]) is empty")


def test_export_coverage():
    catalogs = se.load_catalogs(["xmem.dll", "acphal.dll", "d3d12_xs.dll",
                                 "xgameruntime.dll", "unknown.dll"])
    check("unknown.dll" not in catalogs, "unknown DLL is not catalogued")
    cases = [
        ("xmem.dll", "XMemAlloc", "implemented", "xmem.dll", "shim",
         "src/xmem_shim.def:3", "src/xmem_shim.cpp:84"),
        ("acphal.dll", "AcpHalCreate", "trap", "acphal.dll", "startup",
         "src/startup_stubs/acphal.def:4", "src/startup_stubs/acphal.cpp:425"),
        ("xmem.dll", "NoSuchExport", "absent", "xmem.dll", "shim",
         "src/xmem_shim.def:3", None),
        ("xmem.dll", 999, "absent", "xmem.dll", "shim",
         "src/xmem_shim.def:3", None),
        ("acphal.dll", 999, "unmeasured", "acphal.dll", "startup", None, None),
        ("xmem.dll", "XMemTransferMemory", "unmeasured", "xmem.dll", "shim",
         "src/xmem_shim.def:15", None),
        ("d3d12_xs.dll", "x2w_d3d12_compute_census", "unmeasured",
         "d3d12_xs.dll", "shim",
         _direct_export_source(
             "src/startup_stubs/d3d12_compute_dispatch.inl",
             "x2w_d3d12_compute_census"), None),
        ("d3d12_xs.dll", "IID_ID3D12Device", "implemented", "d3d12_xs.dll",
         "shim", "src/d3d12_xs_shim.def:13", "src/d3d12_xs_iids.cpp:1"),
        ("xgameruntime.dll", "XUserAddAsync", "implemented",
         "xgameruntime.dll", "fixture_only",
         "src/xgameruntime_shim.cpp:198", "src/xgameruntime_shim.cpp:198"),
        ("xgameruntime.dll", "NoSuchExport", "absent", "xgameruntime.dll",
         "fixture_only", "src/xgameruntime_shim.cpp:197", None),
        ("unknown.dll", "Foo", "unmeasured", None, None, None, None),
        ("nope.dll", "Foo", "unmeasured", None, None, None, None),
    ]
    for module, symbol, status, standin, kind, source, behavior in cases:
        row = se.export_coverage(catalogs, module, symbol)
        check(set(row) == {"export_status", "standin_module", "standin_kind",
                           "export_source", "behavior_source"},
              f"export_coverage keys for {module} {symbol!r}")
        check(row == {"export_status": status, "standin_module": standin,
                      "standin_kind": kind, "export_source": source,
                      "behavior_source": behavior},
              f"export_coverage {module} {symbol!r} gave {row}")
    check(se.export_coverage({}, "xmem.dll", "XMemAlloc")
          == {"export_status": "unmeasured", "standin_module": None,
              "standin_kind": "shim", "export_source": None,
              "behavior_source": None},
          "export_coverage with no catalogs is unmeasured")


# ------------------------------------------------------- synthetic: direct

def test_direct_exports():
    lines = ['extern "C" __declspec(dllexport) void Foo(',
             'extern "C" __declspec(dllexport) void Bar( \\']
    check(list(se._direct_exports(lines, "src/x.cpp"))
          == [("Foo", "src/x.cpp:1")],
          "backslash continuation lines are skipped by _direct_exports")
    expect_value_error(
        lambda: list(se._direct_exports(
            ['extern "C" __declspec(dllexport) void'], "src/x.cpp")),
        "src/x.cpp:1: malformed direct export", "malformed direct export")
    expect_value_error(
        lambda: list(se._direct_exports(
            ['extern "C" __declspec(dllexport) void Foo(',
             'extern "C" __declspec(dllexport) void Bad'], "src/x.cpp")),
        "src/x.cpp:2: malformed direct export",
        "malformed direct export on the second line")
    entries = {}
    se._add(entries, "DupFn", se.Evidence("src/x.cpp:1"))
    check(entries == {"DupFn": se.Evidence("src/x.cpp:1")}, "_add stores")
    expect_value_error(
        lambda: se._add(entries, "DupFn", se.Evidence("src/x.cpp:2")),
        "src/x.cpp:2: duplicate export 'DupFn'", "duplicate export guard")

    root = make_root({
        "src/sub/foo.cpp": '#include "helper.h"\n#include "helper.h"\n'
                           'extern "C" __declspec(dllexport) void Top(\n',
        "src/sub/helper.h": '#include "foo.cpp"\n'
                            'extern "C" __declspec(dllexport) void Rel(\n',
        "src/helper.h": 'extern "C" __declspec(dllexport) void SrcRoot(\n',
        "src/sub/other.cpp": '#include "helper.h"\n'
                             'extern "C" __declspec(dllexport) void Other(\n',
    })
    old = patch_root(se, root)
    try:
        check(list(se._direct_exports_with_includes("src/sub/foo.cpp"))
              == [("Top", "src/sub/foo.cpp:3"),
                  ("Rel", "src/sub/helper.h:2")],
              "relative include wins and a repeated include yields once")
        (root / "src/sub/helper.h").unlink()
        check(list(se._direct_exports_with_includes("src/sub/other.cpp"))
              == [("Other", "src/sub/other.cpp:2"),
                  ("SrcRoot", "src/helper.h:1")],
              "src/ include root is the fallback lookup")
    finally:
        se.ROOT = old


def test_reviewed_sources():
    root = make_root({
        "src/a.cpp": "X2W_TRAP_EXPORT(7, TrappedFn)\n"
                     'extern "C" void PlainFn() {\n}\n',
    })
    old = patch_root(se, root)
    try:
        check(se._reviewed_sources("src/a.cpp", {"TrappedFn", "PlainFn"})
              == {"TrappedFn": "src/a.cpp:1", "PlainFn": "src/a.cpp:2"},
              "X2W_TRAP_EXPORT and plain function extraction")
        expect_value_error(
            lambda: se._reviewed_sources("src/a.cpp", {"TrappedFn", "Nope"}),
            "src/a.cpp: missing reviewed export 'Nope'",
            "missing reviewed export")
    finally:
        se.ROOT = old
    check(se._reviewed_sources("src/xmem_shim.cpp", {"XMemAlloc"})
          == {"XMemAlloc": "src/xmem_shim.cpp:84"},
          "real reviewed source for XMemAlloc")
    check(se._reviewed_sources("src/startup_stubs/acphal.cpp",
                               {"AcpHalCreate"})
          == {"AcpHalCreate": "src/startup_stubs/acphal.cpp:425"},
          "real reviewed source for AcpHalCreate")


def test_source_encoding():
    root = make_root({
        "src/bom.cpp": b'\xef\xbb\xbfextern "C" void Foo() {\n}\n',
        "src/bad.cpp": b"\xff\xfe bad",
    })
    old = patch_root(se, root)
    try:
        check(se._source_lines("src/bom.cpp")
              == ['extern "C" void Foo() {', '}'],
              "UTF-8 BOM is accepted and stripped by _source_lines")
        expect_value_error(lambda: se._source_lines("src/bad.cpp"),
                           "src/bad.cpp: invalid source encoding",
                           "invalid source encoding")
    finally:
        se.ROOT = old


# ------------------------------------------------------ synthetic: runtime

_RUNTIME_HEADER = "#define XGAMERUNTIME_THUNK_TABLE(X) \\"


def make_runtime_root(rows, extra="", def_text="LIBRARY xgameruntime\n"):
    return make_root({
        "src/xgameruntime_shim.def": def_text,
        "src/xgameruntime_shim.cpp":
            _RUNTIME_HEADER + "\n" + "\n".join(rows)
            + ("\n" + extra if extra else "") + "\n",
    })


def test_runtime_catalog():
    rows = [
        "    X(StubFn, XUser, HRESULT, (void), stub, (), stub) \\",
        "    X(VoidFn, XUser, void, (void), implemented_void, (), impl_void) \\",
        "    X(ValueFn, XUser, HRESULT, (void), implemented_value, (), impl_value) \\",
        "    X(HrFn, XUser, HRESULT, (void), implemented_hr, (), impl_hr)",
    ]
    extra = ('extern "C" __declspec(dllexport) std::size_t WINAPI '
             "XGameRuntimeShimGetLog(\n"
             'extern "C" __declspec(dllexport) void WINAPI OtherDirect() {\n}\n')
    root = make_runtime_root(rows, extra)
    old = patch_root(se, root)
    try:
        catalog = se._runtime_catalog()
        check(catalog.names_source == "src/xgameruntime_shim.cpp:1",
              f"runtime names_source {catalog.names_source}")
        check(catalog.ordinals_source is None, "runtime ordinals_source")
        got = {name: (e.status, e.behavior)
               for name, e in catalog.entries.items()}
        check(got == {
            "StubFn": ("trap", "src/xgameruntime_shim.cpp:2"),
            "VoidFn": ("implemented", "src/xgameruntime_shim.cpp:3"),
            "ValueFn": ("implemented", "src/xgameruntime_shim.cpp:4"),
            "HrFn": ("implemented", "src/xgameruntime_shim.cpp:5"),
            "XGameRuntimeShimGetLog": (
                "implemented", "src/xgameruntime_shim.cpp:6"),
            "OtherDirect": ("unmeasured", None),
        }, f"runtime catalog entries {got}")
        check(catalog.lookup("XGameRuntimeShimGetLog").source
              == "src/xgameruntime_shim.cpp:6",
              "runtime GetLog source")
    finally:
        se.ROOT = old

    unknown = make_runtime_root(
        ["    X(MysteryFn, XUser, HRESULT, (void), future_state, (), impl_fn)"])
    old = patch_root(se, unknown)
    try:
        check(se._runtime_catalog().lookup("MysteryFn").status == "unmeasured",
              "unknown runtime macro state is unmeasured")
        check(se._runtime_catalog().lookup("MysteryFn").behavior is None,
              "unknown runtime state has no behavior source")
    finally:
        se.ROOT = old

    for label, def_text, cpp_rows in [
        ("wrong library", "LIBRARY other\n", rows),
        ("two directives", "LIBRARY xgameruntime\nEXPORTS\n", rows),
        ("empty def", "", rows),
    ]:
        root = make_runtime_root(cpp_rows, def_text=def_text)
        old = patch_root(se, root)
        try:
            expect_value_error(se._runtime_catalog,
                               "src/xgameruntime_shim.def: expected the "
                               "xgameruntime library declaration",
                               f"runtime {label}")
        finally:
            se.ROOT = old
    root = make_runtime_root([], def_text="LIBRARY xgameruntime\n")
    old = patch_root(se, root)
    try:
        (root / "src/xgameruntime_shim.cpp").write_text(
            "// no thunk table here\n", encoding="utf-8")
        expect_value_error(se._runtime_catalog,
                           "src/xgameruntime_shim.cpp: missing "
                           "XGAMERUNTIME_THUNK_TABLE",
                           "runtime missing thunk table")
    finally:
        se.ROOT = old
    root = make_runtime_root(["    not a row"])
    old = patch_root(se, root)
    try:
        expect_value_error(se._runtime_catalog,
                           "malformed runtime export row",
                           "runtime malformed row")
    finally:
        se.ROOT = old
    root = make_runtime_root(
        ["    X(OnlyFn, XUser, HRESULT, (void), stub, (), stub) \\"])
    old = patch_root(se, root)
    try:
        expect_value_error(se._runtime_catalog,
                           "src/xgameruntime_shim.cpp: unterminated "
                           "runtime export table",
                           "runtime unterminated table")
    finally:
        se.ROOT = old
    root = make_runtime_root([
        "    X(DupFn, XUser, HRESULT, (void), stub, (), stub) \\",
        "    X(DupFn, XUser, HRESULT, (void), stub, (), stub)",
    ])
    old = patch_root(se, root)
    try:
        expect_value_error(se._runtime_catalog,
                           "duplicate export 'DupFn'",
                           "runtime duplicate row")
    finally:
        se.ROOT = old


# ---------------------------------------------------------- synthetic: def

_GAME_CPP = ('extern "C" HRESULT GameInputCreate(void** out) {\n'
             "    return 0;\n}\n")


def test_def_catalog():
    root = make_root({
        "src/startup_stubs/gameinput.def":
            "LIBRARY GameInput\nEXPORTS\n    GameInputCreate @1 NONAME\n",
        "src/startup_stubs/gameinput.cpp": _GAME_CPP,
    })
    old = patch_root(se, root)
    try:
        catalog = se._def_catalog("gameinput")
        check(list(catalog.entries) == [1],
              "NONAME export is ordinal-only in the catalog")
        check(catalog.lookup("GameInputCreate").status == "absent",
              "NONAME name lookup is absent")
        check(catalog.lookup(1).status == "implemented",
              "NONAME ordinal lookup is implemented")
        check(catalog.ordinals_source == catalog.names_source,
              "NONAME ordinal list is still complete")
    finally:
        se.ROOT = old

    root = make_root({
        "src/startup_stubs/gameinput.def":
            "LIBRARY GameInput\nEXPORTS\n    GameInputCreate\n",
        "src/startup_stubs/gameinput.cpp": _GAME_CPP,
    })
    old = patch_root(se, root)
    try:
        catalog = se._def_catalog("gameinput")
        check(list(catalog.entries) == ["GameInputCreate"],
              "ordinal-free DEF has only the name entry")
        check(catalog.ordinals_source is None,
              "incomplete ordinal list disables ordinals_source")
        check(catalog.lookup(999).status == "unmeasured",
              "incomplete ordinal list makes an absent ordinal unmeasured")
        check(catalog.lookup(999).source is None,
              "unmeasured ordinal has no source")
    finally:
        se.ROOT = old

    root = make_root({
        "src/startup_stubs/gameinput.def": b"\xff\xfe",
        "src/startup_stubs/gameinput.cpp": _GAME_CPP,
    })
    old = patch_root(se, root)
    try:
        expect_value_error(lambda: se._def_catalog("gameinput"),
                           "src/startup_stubs/gameinput.def: invalid DEF "
                           "encoding", "invalid DEF encoding")
    finally:
        se.ROOT = old

    reviewed = "\n".join(
        f'extern "C" void {name}() {{' for name in (
            "x2w_stripped_root_flags",
            "d3d12_xs_SerializeVersionedRootSignature",
            "d3d12_xs_CreateRootSignatureDeserializer",
            "d3d12_xs_XboxCreateDevice",
            "d3d12_xs_ConfigureVirtualMemoryX")) + "\n"
    root = make_root({
        "src/d3d12_xs_shim.def":
            "LIBRARY d3d12_xs\nEXPORTS\n"
            "    D3D12SerializeVersionedRootSignature"
            "=d3d12_xs_SerializeVersionedRootSignature\n",
        "src/d3d12_xs_shim.cpp": reviewed,
        "src/d3d12_xs_iids.cpp": "// iids\n",
        "src/startup_stubs/d3d12_xs_device.cpp":
            'extern "C" __declspec(dllexport) void DupFn(\n'
            'extern "C" __declspec(dllexport) void DupFn(\n',
    })
    old = patch_root(se, root)
    try:
        expect_value_error(lambda: se._def_catalog("d3d12_xs"),
                           "duplicate export 'DupFn'",
                           "d3d12_xs duplicate direct export")
    finally:
        se.ROOT = old


def test_load_catalogs_oserror():
    root = make_root({})
    old = patch_root(se, root)
    try:
        catalogs = se.load_catalogs(["xmem.dll", "xgameruntime.dll"])
        for module in ("xmem.dll", "xgameruntime.dll"):
            check(catalogs[module] == se.Catalog(),
                  f"OSError fallback yields an empty Catalog for {module}")
            check(se.export_coverage(catalogs, module, "Foo")
                  == {"export_status": "unmeasured", "standin_module": module,
                      "standin_kind": se._KINDS[module],
                      "export_source": None, "behavior_source": None},
                  f"OSError fallback coverage for {module}")
    finally:
        se.ROOT = old
    check(se.Catalog().lookup("Foo").status == "unmeasured",
          "empty Catalog name lookup is unmeasured")
    check(se.Catalog().lookup(1).status == "unmeasured",
          "empty Catalog ordinal lookup is unmeasured")
    check(se.Catalog().lookup("Foo").source is None,
          "empty Catalog lookup source is None")


# ------------------------------------------------------------- mutations

def _control_duplicate(mut):
    entries = {}
    mut._add(entries, "DupFn", mut.Evidence("src/x.cpp:1"))
    expect_value_error(
        lambda: mut._add(entries, "DupFn", mut.Evidence("src/x.cpp:2")),
        "duplicate export 'DupFn'", "duplicate guard control")


def _control_incomplete_ordinals(mut):
    # The guard only matters for the complete-ordinal stems: acphal
    # is False either way, so use a synthetic gameinput DEF whose
    # single export has no ordinal.
    root = make_root({
        "src/startup_stubs/gameinput.def":
            "LIBRARY GameInput\nEXPORTS\n    GameInputCreate\n",
        "src/startup_stubs/gameinput.cpp": _GAME_CPP,
    })
    old = patch_root(mut, root)
    try:
        catalog = mut.load_catalogs(["gameinput.dll"])["gameinput.dll"]
        check(catalog.ordinals_source is None,
              "incomplete ordinals control: ordinals_source")
        check(catalog.lookup(999).status == "unmeasured",
              "incomplete ordinals control: absent ordinal")
    finally:
        mut.ROOT = old


def _control_unknown_runtime_state(mut):
    root = make_runtime_root(
        ["    X(MysteryFn, XUser, HRESULT, (void), future_state, (), impl_fn)"])
    old = patch_root(mut, root)
    try:
        check(mut._runtime_catalog().lookup("MysteryFn").status == "unmeasured",
              "unknown runtime state control")
    finally:
        mut.ROOT = old


def _control_d3d_data(mut):
    catalog = mut.load_catalogs(["d3d12_xs.dll"])["d3d12_xs.dll"]
    evidence = catalog.lookup("IID_ID3D12Device")
    check(evidence.status == "implemented", "D3D_DATA control: status")
    check(evidence.behavior == "src/d3d12_xs_iids.cpp:1",
          "D3D_DATA control: behavior")


def _control_malformed_runtime_row(mut):
    root = make_runtime_root([
        "    X(JunkFn, XUser, HRESULT, (void), stub, (), stub) trailing"])
    old = patch_root(mut, root)
    try:
        expect_value_error(mut._runtime_catalog,
                           "malformed runtime export row",
                           "malformed runtime row control")
    finally:
        mut.ROOT = old


def _control_oserror_fallback(mut):
    root = make_root({})
    old = patch_root(mut, root)
    try:
        try:
            catalogs = mut.load_catalogs(["xmem.dll"])
        except OSError:
            raise AssertionError(
                "OSError fallback control: OSError escaped load_catalogs")
        check(catalogs["xmem.dll"] == mut.Catalog(),
              "OSError fallback control: empty Catalog")
    finally:
        mut.ROOT = old


# name, anchor in tools/standin_exports.py, replacement, control.
# The task lists five mutations; its fifth item splits into the two
# distinct guards below (malformed-row regex, OSError fallback), so
# the harness runs six.
MUTATIONS = [
    ("duplicate_export_guard_dropped",
     '    if key in entries:\n'
     '        raise ValueError(f"{evidence.source}: duplicate export {key!r}")\n'
     "    entries[key] = evidence",
     "    entries[key] = evidence",
     _control_duplicate),
    ("incomplete_ordinals_still_absent",
     '    ordinals_complete = stem in {"xmem", "gameinput"} and all(\n'
     "        item.ordinal is not None for item in declarations\n    )",
     '    ordinals_complete = stem in {"xmem", "gameinput"}',
     _control_incomplete_ordinals),
    ("unknown_runtime_state_implemented",
     '        status = _RUNTIME_STATES.get(state, "unmeasured")',
     '        status = _RUNTIME_STATES.get(state, "implemented")',
     _control_unknown_runtime_state),
    ("d3d_data_classification_dropped",
     '        if stem == "d3d12_xs" and export.data and export.target in _D3D_DATA:',
     "        if False:",
     _control_d3d_data),
    ("malformed_runtime_row_regex_loosened",
     "        match = _RUNTIME_ROW.fullmatch(raw.strip())",
     "        match = _RUNTIME_ROW.match(raw.strip())",
     _control_malformed_runtime_row),
    ("oserror_fallback_dropped",
     "        except OSError:",
     "        except ValueError:",
     _control_oserror_fallback),
]


def load_mutated(name, anchor, replacement):
    source = SOURCE.read_text(encoding="utf-8")
    check(source.count(anchor) == 1,
          f"mutation {name}: anchor is not unique in standin_exports.py")
    mutated = source.replace(anchor, replacement, 1)
    check(mutated != source, f"mutation {name}: replacement changed nothing")
    tmp = tempfile.TemporaryDirectory()
    _TEMPDIRS.append(tmp)
    tools = Path(tmp.name) / "tools"
    tools.mkdir()
    (tools / "standin_exports.py").write_text(mutated, encoding="utf-8")
    shutil.copyfile(TOOLS / "gdk_shim_coverage.py",
                    tools / "gdk_shim_coverage.py")
    sys.path.insert(0, str(tools))
    try:
        spec = importlib.util.spec_from_file_location(
            f"standin_exports_mut_{name}", tools / "standin_exports.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(tools))
    module.ROOT = ROOT
    return module


def run_mutations(names=None):
    wanted = MUTATIONS if names is None else [
        item for item in MUTATIONS if item[0] in names]
    check(len(wanted) == len(names or MUTATIONS),
          f"unknown mutation name in {names}")
    killed = []
    survived = []
    for name, anchor, replacement, control in wanted:
        module = load_mutated(name, anchor, replacement)
        try:
            control(module)
        except AssertionError:
            killed.append(name)
        else:
            survived.append(name)
    check(not survived, f"mutations survived: {survived}")
    return killed


def run_all_tests():
    test_real_catalogs()
    test_export_coverage()
    test_direct_exports()
    test_reviewed_sources()
    test_source_encoding()
    test_runtime_catalog()
    test_def_catalog()
    test_load_catalogs_oserror()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "--mutate":
            if len(args) != 2 or args[1] not in [item[0] for item in MUTATIONS]:
                print("usage: standin_exports_check.py [--mutate <name>]")
                print("mutations: " + ", ".join(item[0] for item in MUTATIONS))
                return 2
            killed = run_mutations([args[1]])
            print(f"standin_exports: mutation {args[1]} killed")
            return 0
        if args:
            print("usage: standin_exports_check.py [--mutate <name>]")
            return 2
        run_all_tests()
        killed = run_mutations()
        print(f"standin_exports: {COUNT} cases, "
              f"{len(killed)}/{len(MUTATIONS)} mutations killed PASS")
        return 0
    finally:
        for tmp in _TEMPDIRS:
            tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
