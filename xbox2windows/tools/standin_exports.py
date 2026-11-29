"""Static export evidence for the default repository stand-in profile."""

from dataclasses import dataclass, field
from pathlib import Path
import re

from gdk_shim_coverage import DEFAULT_DEFS, read_def_exports


ROOT = Path(__file__).resolve().parents[1]
STATUSES = ("implemented", "trap", "absent", "unmeasured")

# Reviewed local targets. Resolve their source lines when building the catalog.
# New or renamed targets remain unmeasured until reviewed.
_BEHAVIOR = {
    "xmem": (
        ("src/xmem_shim.cpp", "implemented", {
            "XMemAlloc", "XMemFree", "XMemVirtualQuery",
            "XMemGetWorkingSetStatistics", "XMemIsToolsMemAvailable",
        }),
        ("src/xmem_mapped_pages.cpp", "implemented", {
            "XMemAllocatePhysicalPages", "XMemFreePhysicalPages",
            "X2WMapPageBatch", "x2w_xmem_lease_section",
            "x2w_xmem_match_section", "x2w_xmem_release_section",
            "x2w_xmem_page_stats", "x2w_xmem_stable_call",
            "x2w_xmem_map_counts", "x2w_xmem_alias_counts",
            "x2w_xmem_slab_stats", "x2w_xmem_commit_range",
            "x2w_xmem_copy_to_destination", "x2w_xmem_copy_counts",
            "x2w_xmem_commit_block", "x2w_xmem_write_physical",
            "XMemMapPhysicalPages", "XMemMapPhysicalPagesScatter",
            "XMemVirtualAlloc",
        }),
    ),
    "d3d12_xs": (
        ("src/d3d12_xs_shim.cpp", "implemented", {
            "x2w_stripped_root_flags", "d3d12_xs_SerializeVersionedRootSignature",
            "d3d12_xs_CreateRootSignatureDeserializer",
            "d3d12_xs_XboxCreateDevice", "d3d12_xs_ConfigureVirtualMemoryX",
        }),
    ),
    "acphal": (
        ("src/startup_stubs/acphal.cpp", "trap", {
            "AcpHalReleaseShapeContexts", "ApuCreateHeap",
            "AcpHalAllocateShapeContexts", "AcpHalCreate", "ApuAlloc",
            "ApuFree", "ApuIsVirtualAddressValid",
            "ApuMapApuAddress", "ApuMapVirtualAddress",
        }),
        ("src/startup_stubs/acphal.cpp", "implemented", {"x2w_acphal_xma_activity"}),
    ),
    "chad": (
        ("src/startup_stubs/chad.cpp", "trap", {
            "XDspActivate", "XDspConnectWithMaximumStreamLimit",
            "XDspDeactivate", "XDspDisconnect", "XDspSubmitCommand",
        }),
    ),
    "xapu": (
        ("src/startup_stubs/xapu.cpp", "trap", {
            "XApuConnect", "XApuGetResultCount", "XApuDequeueResult",
            "XApuEnqueueCommand", "XApuDisconnect",
        }),
        ("src/startup_stubs/xapu.cpp", "implemented", {"x2w_xapu_command_counts"}),
    ),
    "xcrdapi": (
        ("src/startup_stubs/xcrdapi.cpp", "implemented", {
            "x2w_xcrdapi_live_objects", "x2w_xcrdapi_live_workers",
            "DStorageGetFactory",
        }),
    ),
    "xg_xs": (
        ("src/startup_stubs/xg_xs.cpp", "trap", {
            "XGCreateTextureComputer", "XGSuggestSwizzleMode",
        }),
    ),
    "gameinput": (
        ("src/startup_stubs/gameinput.cpp", "implemented", {"GameInputCreate"}),
    ),
}
_D3D_DATA = frozenset("""
IID_ID3D12CommandAllocator IID_ID3D12CommandList IID_ID3D12CommandQueue IID_ID3D12Debug
IID_ID3D12DescriptorHeap IID_ID3D12Device IID_ID3D12DeviceChild IID_ID3D12Fence
IID_ID3D12GraphicsCommandList IID_ID3D12Heap IID_ID3D12Object IID_ID3D12Pageable
IID_ID3D12PipelineState IID_ID3D12Resource IID_ID3D12RootSignature
IID_ID3D12RootSignatureDeserializer IID_IDXGIAdapter IID_IDXGIAdapter1 IID_IDXGIAdapter2
IID_IDXGIDevice IID_IDXGIDevice1 IID_IDXGIDevice2 IID_IDXGIDeviceSubObject IID_IDXGIFactory
IID_IDXGIFactory1 IID_IDXGIFactory2 IID_IDXGIObject IID_IDXGISwapChain IID_IDXGISwapChain1
WKPDID_D3DDebugObjectNameW
""".split())
_KINDS = {stem + ".dll": "startup" for stem in DEFAULT_DEFS}
_KINDS.update({"xmem.dll": "shim", "d3d12_xs.dll": "shim", "xgameruntime.dll": "fixture_only"})

_DIRECT_MARKER = 'extern "C" __declspec(dllexport)'
_DIRECT = re.compile(r'extern "C" __declspec\(dllexport\)\s+[\w:\s*]+\s+(\w+)\(')
_REVIEWED_FUNCTION = re.compile(
    r'^[ \t]*extern "C" +(?:__declspec\(\w+\) +)?[\w: *]+ +(\w+)\([^;{}]*\)\s*\{',
    re.MULTILINE,
)
_REVIEWED_TRAP = re.compile(r"^[ \t]*X2W_TRAP_EXPORT\(\s*\d+\s*,\s*(\w+)\s*\)", re.MULTILINE)
_LOCAL_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"')
_RUNTIME_HEADER = "#define XGAMERUNTIME_THUNK_TABLE(X) \\"
_RUNTIME_ROW = re.compile(
    r"X\(\s*(\w+)\s*,\s*\w+\s*,\s*\w+\s*,\s*\([^)]*\)\s*,"
    r"\s*(\w+)\s*,\s*\([^)]*\)\s*,\s*\w+\s*\)\s*\\?"
)
_RUNTIME_STATES = {
    "stub": "trap", "implemented_hr": "implemented",
    "implemented_void": "implemented", "implemented_value": "implemented",
}


@dataclass(frozen=True)
class Evidence:
    source: str | None
    status: str = "unmeasured"
    behavior: str | None = None


@dataclass
class Catalog:
    entries: dict = field(default_factory=dict)
    names_source: str | None = None
    ordinals_source: str | None = None

    def lookup(self, symbol):
        if symbol in self.entries:
            return self.entries[symbol]
        source = self.ordinals_source if isinstance(symbol, int) else self.names_source
        return Evidence(source, "absent") if source else Evidence(None)


def _source_lines(path):
    try:
        return (ROOT / path).read_text(encoding="utf-8-sig").splitlines()
    except UnicodeError as exc:
        raise ValueError(f"{path}: invalid source encoding") from exc


def _add(entries, key, evidence):
    if key in entries:
        raise ValueError(f"{evidence.source}: duplicate export {key!r}")
    entries[key] = evidence


def _direct_exports(lines, path):
    for line, raw in enumerate(lines, 1):
        text = raw.strip()
        if not text.startswith(_DIRECT_MARKER) or text.endswith("\\"):
            continue
        match = _DIRECT.match(text)
        if not match:
            raise ValueError(f"{path}:{line}: malformed direct export")
        yield match[1], f"{path}:{line}"


def _direct_exports_with_includes(path):
    lines = _source_lines(path)
    yield from _direct_exports(lines, path)
    seen = {path}
    for raw in lines:
        match = _LOCAL_INCLUDE.match(raw)
        if not match:
            continue
        # The compiler searches beside the source first, then the src include root.
        for candidate in (Path(path).parent / match[1], Path("src") / match[1]):
            if (ROOT / candidate).is_file():
                included = candidate.as_posix()
                if included not in seen:
                    seen.add(included)
                    yield from _direct_exports(_source_lines(included), included)
                break


def _runtime_catalog():
    definition = "src/xgameruntime_shim.def"
    directives = [(line, raw.partition(";")[0].strip())
                  for line, raw in enumerate(_source_lines(definition), 1)
                  if raw.partition(";")[0].strip()]
    if len(directives) != 1 or directives[0][1].lower() != "library xgameruntime":
        raise ValueError(f"{definition}: expected the xgameruntime library declaration")

    path = "src/xgameruntime_shim.cpp"
    lines = _source_lines(path)
    try:
        header = lines.index(_RUNTIME_HEADER)
    except ValueError as exc:
        raise ValueError(f"{path}: missing XGAMERUNTIME_THUNK_TABLE") from exc
    entries = {}
    for line, raw in enumerate(lines[header + 1:], header + 2):
        source = f"{path}:{line}"
        match = _RUNTIME_ROW.fullmatch(raw.strip())
        if not match:
            raise ValueError(f"{source}: malformed runtime export row")
        name, state = match.groups()
        status = _RUNTIME_STATES.get(state, "unmeasured")
        _add(entries, name, Evidence(source, status, source if status != "unmeasured" else None))
        if not raw.rstrip().endswith("\\"):
            break
    else:
        raise ValueError(f"{path}: unterminated runtime export table")

    direct_reviewed = {"XGameRuntimeShimGetLog", "XGameRuntimeShimClearLog"}
    for name, source in _direct_exports(lines, path):
        evidence = Evidence(source, "implemented", source) if name in direct_reviewed else Evidence(source)
        _add(entries, name, evidence)
    return Catalog(entries, names_source=f"{path}:{header + 1}")


def _reviewed_sources(path, targets):
    text = "\n".join(_source_lines(path))
    sources = {}
    for pattern in (_REVIEWED_FUNCTION, _REVIEWED_TRAP):
        for match in pattern.finditer(text):
            name = match[1]
            if name in targets:
                line = text.count("\n", 0, match.start(1)) + 1
                _add(sources, name, Evidence(f"{path}:{line}"))
    missing = targets - sources.keys()
    if missing:
        raise ValueError(f"{path}: missing reviewed export {min(missing)!r}")
    return {name: evidence.source for name, evidence in sources.items()}


def _def_catalog(stem):
    path = DEFAULT_DEFS[stem]
    try:
        declarations = read_def_exports(ROOT / path)
    except UnicodeError as exc:
        raise ValueError(f"{path}: invalid DEF encoding") from exc
    export_table = f"{path}:{declarations[0].line}"
    behavior = {}
    for cpp, status, targets in _BEHAVIOR[stem]:
        sources = _reviewed_sources(cpp, targets)
        behavior.update({name: (status, source) for name, source in sources.items()})

    if stem == "d3d12_xs":
        _source_lines("src/d3d12_xs_iids.cpp")

    entries = {}
    for export in declarations:
        source = f"{path}:{export.line}"
        status, body = behavior.get(export.target, ("unmeasured", None))
        if stem == "d3d12_xs" and export.data and export.target in _D3D_DATA:
            status, body = "implemented", "src/d3d12_xs_iids.cpp:1"
        evidence = Evidence(source, status, body)
        if not export.noname:
            _add(entries, export.name, evidence)
        if export.ordinal is not None:
            _add(entries, export.ordinal, evidence)
    if stem == "d3d12_xs":
        cpp = "src/startup_stubs/d3d12_xs_device.cpp"
        for name, source in _direct_exports_with_includes(cpp):
            _add(entries, name, Evidence(source))
    ordinals_complete = stem in {"xmem", "gameinput"} and all(
        item.ordinal is not None for item in declarations
    )
    ordinals_source = export_table if ordinals_complete else None
    return Catalog(entries, export_table, ordinals_source)


def load_catalogs(modules):
    catalogs = {}
    for module in sorted(set(modules) & _KINDS.keys()):
        try:
            catalogs[module] = (
                _runtime_catalog() if module == "xgameruntime.dll"
                else _def_catalog(module.removesuffix(".dll"))
            )
        except OSError:
            # Missing or unreadable evidence cannot establish an absent export.
            catalogs[module] = Catalog()
    return catalogs


def export_coverage(catalogs, module, symbol):
    catalog = catalogs.get(module)
    evidence = catalog.lookup(symbol) if catalog is not None else Evidence(None)
    return {
        "export_status": evidence.status,
        "standin_module": module if catalog is not None else None,
        "standin_kind": _KINDS.get(module),
        "export_source": evidence.source,
        "behavior_source": evidence.behavior,
    }
