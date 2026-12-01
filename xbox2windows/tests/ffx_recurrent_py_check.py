#!/usr/bin/env python3
"""Synthetic AMD64 PE32+ unit, boundary, error/refusal and mutation
suite for tools/ffx_recurrent.py (Refs #1149).

tools/ffx_recurrent.py has no command line of its own: it exposes
generate_recurrent(pe), which lowers the default-provider first
resource of the pinned upscaler image to C++ through
tools/ffx_version_query.py (region/lower). Its only caller with a CLI
is tools/ffx_device_init.py, so there is no recurrent CLI to test
here; the CLI paths of that caller are covered by
tests/ffx_device_init_check.py.

The suite builds a minimal synthetic AMD64 PE32+ image in memory
(zero external binaries or DLLs): a NOP-filled .text section holding
the code ranges generate_recurrent() lowers (with a CALL at every
bound call site, a RET at the end of each format leaf, and a jump at
the end of the state block, whose range end is not an exits key) and
a .rdata section holding the recurrent resource name and UUID the
identity check pins, plus the format/state/view jump tables. Every
temporary directory is removed in the finally block of main().

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/ffx_recurrent_py_check.py
/tmp/pe-env/bin/python -B tests/ffx_recurrent_py_check.py <case>
/tmp/pe-env/bin/python -B tests/ffx_recurrent_py_check.py --mutate <name>
/tmp/pe-env/bin/python -B tests/ffx_recurrent_py_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^ffx_recurrent_py' -V
"""

import importlib.util
from pathlib import Path
import struct
import sys
import tempfile
from uuid import UUID

import pefile
from pefile import PEFormatError

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SOURCE = TOOLS / "ffx_recurrent.py"
sys.path.insert(0, str(TOOLS))

import ffx_recurrent as _recurrent_module  # noqa: E402

# The module under test; --mutate rebinds this to the mutated copy.
RECURRENT_MODULE = _recurrent_module

COUNT = 0
_TEMPDIRS = []

IMAGE_BASE = 0x180000000
TEXT_RVA = 0x1000
TEXT_SIZE = 0xD000
RDATA_RVA = 0x48000
RDATA_SIZE = 0x6000
TEXT_RAW = 0x200
RDATA_RAW = TEXT_RAW + TEXT_SIZE
NAME_RVA = 0x4D928
UUID_RVA = 0x48310
EXPECTED_NAME = "FSR4UPSCALER_Recurrent"
EXPECTED_UUID = UUID("696442be-a72e-4059-bc79-5b5c98040fad")
FMT_RVA = 0x4000
STATE_RVA = 0x4100
# Every call site generate_recurrent() binds, with its exact lowering.
CALL_SITES = {
    0x2EA1: "rax = 0; /* No Xbox working-set statistics on this host. */",
    0x2FD0: ('if (rcx != 10) throw std::runtime_error("Outside default recurrent resource path");'
             " rax = recurrent_format();"),
    0x33CC: "rax = binding.create(rcx, rdx, r8, r9, frame);",
    0x33D4: 'check(static_cast<HRESULT>(rcx), "Recurrent resource creation");',
    0x33F9: 'check(binding.resource->SetName(reinterpret_cast<const wchar_t*>(rdx)), "Name recurrent resource");',
    0x3432: "store(rdx, reinterpret_cast<ID3D12Resource*>(rcx)->GetDesc());",
    0x34DD: "rax = recurrent_srv_format(rcx);",
    0x37AA: "binding.create_srv(rcx, rdx, r8, r9);",
    0x3844: "binding.create_uav(rcx, rdx, r8, r9, frame[4]);",
    0x388A: "binding.create_uav(rcx, rdx, r8, r9, frame[4]);",
    0x377C: "rax = reinterpret_cast<ID3D12DescriptorHeap*>(rcx)->GetCPUDescriptorHandleForHeapStart().ptr;",
    0x3810: "rax = reinterpret_cast<ID3D12DescriptorHeap*>(rcx)->GetCPUDescriptorHandleForHeapStart().ptr;",
    0x3856: "rax = reinterpret_cast<ID3D12DescriptorHeap*>(rcx)->GetCPUDescriptorHandleForHeapStart().ptr;",
    0x378A: ("rax = reinterpret_cast<ID3D12Device*>(rcx)->GetDescriptorHandleIncrementSize("
             "static_cast<D3D12_DESCRIPTOR_HEAP_TYPE>(rdx));"),
    0x381E: ("rax = reinterpret_cast<ID3D12Device*>(rcx)->GetDescriptorHandleIncrementSize("
             "static_cast<D3D12_DESCRIPTOR_HEAP_TYPE>(rdx));"),
    0x3864: ("rax = reinterpret_cast<ID3D12Device*>(rcx)->GetDescriptorHandleIncrementSize("
             "static_cast<D3D12_DESCRIPTOR_HEAP_TYPE>(rdx));"),
}
# Every backend exit generate_recurrent() binds, with its exact lowering.
UNSUPPORTED = 'throw std::runtime_error("Outside default recurrent resource path");'
BACKEND_EXITS = {
    0x2F7F: UNSUPPORTED, 0x301B: UNSUPPORTED, 0x3002: UNSUPPORTED,
    0x303D: UNSUPPORTED, 0x321C: UNSUPPORTED, 0x32A8: UNSUPPORTED,
    0x3302: UNSUPPORTED, 0x33F2: UNSUPPORTED, 0x3611: UNSUPPORTED,
    0x35B5: UNSUPPORTED, 0x350C: UNSUPPORTED, 0x3580: UNSUPPORTED,
    0x362E: UNSUPPORTED, 0x38A5: UNSUPPORTED, 0x37E8: UNSUPPORTED,
    0xD1FF: "goto block_2e5d;",
    0x322B: f"if (rbx != 2) {UNSUPPORTED} goto block_{STATE_RVA:x};",
    0x343B: f"if (rdx != 28) {UNSUPPORTED} goto block_34cf;",
    0x3895: f"if (!zero || r13 != 1) {UNSUPPORTED} goto block_389b;",
    0x38A0: "return;",
}
BUILDER_EXITS = {
    0xCFD2: "goto block_cfe0;",
    0xD001: "r14 = r8; rdi = reinterpret_cast<word>(descriptor); goto block_bf95;",
    0xC038: "return;",
}


def check(condition, label):
    global COUNT
    COUNT += 1
    if not condition:
        raise AssertionError(f"ffx_recurrent_py: {label}")


def expect_error(func, exc_type, substring, label):
    """Run func(); it must raise exactly exc_type with substring in its message."""
    try:
        func()
    except exc_type as exc:
        check(type(exc) is exc_type,
              f"{label}: raised {type(exc).__name__}, expected {exc_type.__name__}")
        check(substring in str(exc),
              f"{label}: {exc!r} lacks {substring!r}")
        return
    except Exception as exc:  # noqa: BLE001 - a different type is a failure, not a pass
        raise AssertionError(
            f"{label}: raised {type(exc).__name__} ({exc}), expected {exc_type.__name__}"
        ) from exc
    raise AssertionError(f"{label}: expected {exc_type.__name__} containing {substring!r}")


def build_synthetic_pe(
    *,
    name=EXPECTED_NAME,
    uuid=EXPECTED_UUID.bytes_le,
    fmt=FMT_RVA,
    state=STATE_RVA,
    state_selector=0,
    state_other=0,
    view1=0x34CF,
    view1_index=0,
    view1_other=0,
    view2=0x1F87,
    view2_index=0,
    view2_other=0,
    patch_text=None,
):
    """Build a minimal synthetic AMD64 PE32+ image for generate_recurrent().

    The .text section is NOP-filled; the jump tables resolve to the
    format leaf (fmt, RET-terminated) and the state block (state, whose
    last instruction jumps to the next path range at 0x329d because
    state + 7 is not an exits key). patch_text maps an RVA to bytes
    written over the finished .text for surgical refusal cases.
    """
    text = bytearray(b"\x90" * TEXT_SIZE)
    rdata = bytearray(RDATA_SIZE)

    def put32(buf, rva, base, value):
        struct.pack_into("<I", buf, rva - base, value)

    # Format table: format_code 10 reads the dword at 0x2294; the
    # neighbouring slot (code 11) is zero, so a wrong code faults.
    put32(text, 0x2294, TEXT_RVA, fmt)
    put32(text, 0x2298, TEXT_RVA, 0)
    # State table: the selector byte at 0x3a21 picks the dword slot at
    # 0x39f4 + 4 * selector; the byte at 0x3a22 is what state_code 3
    # would read, and its slot holds state_other.
    put32(text, 0x39F4 + 4 * state_selector, TEXT_RVA, state)
    put32(text, 0x39F4 + 4 * (1 - state_selector), TEXT_RVA, state_other)
    text[0x3A21 - TEXT_RVA] = state_selector
    text[0x3A22 - TEXT_RVA] = 1
    # View tables: the selector byte picks the dword slot; the other
    # slot holds view*_other, so an indexed read is proved, not assumed.
    put32(text, 0x3AA0 + 4 * view1_index, TEXT_RVA, view1)
    put32(text, 0x3AA0 + 4 * (1 - view1_index), TEXT_RVA, view1_other)
    text[0x3AFF - TEXT_RVA] = view1_index
    put32(text, 0x1F8C + 4 * view2_index, TEXT_RVA, view2)
    put32(text, 0x1F8C + 4 * (1 - view2_index), TEXT_RVA, view2_other)
    text[0x1FEB - TEXT_RVA] = view2_index
    # RET-terminated format leaf and SRV-format leaf. An out-of-range
    # fmt/state (a refusal case) has no leaf to write in .text.
    if TEXT_RVA <= fmt < TEXT_RVA + TEXT_SIZE - 6:
        text[fmt + 5 - TEXT_RVA] = 0xC3
    text[0x1F89 - TEXT_RVA] = 0xC3
    # The state block ends in a jump to the next path range at 0x329d.
    if TEXT_RVA <= state < TEXT_RVA + TEXT_SIZE - 7:
        text[state + 2 - TEXT_RVA: state + 7 - TEXT_RVA] = (
            b"\xe9" + struct.pack("<i", 0x329D - (state + 2 + 5)))
    # CALL rax at every bound call site.
    for site in CALL_SITES:
        text[site - TEXT_RVA: site - TEXT_RVA + 2] = b"\xff\xd0"
    # Recurrent resource identity in .rdata.
    rdata[UUID_RVA - RDATA_RVA: UUID_RVA - RDATA_RVA + 16] = uuid
    raw_name = (name + "\0").encode("utf-16le")
    rdata[NAME_RVA - RDATA_RVA: NAME_RVA - RDATA_RVA + len(raw_name)] = raw_name
    for rva, patch in (patch_text or {}).items():
        text[rva - TEXT_RVA: rva - TEXT_RVA + len(patch)] = patch

    buf = bytearray(RDATA_RAW + RDATA_SIZE)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 60, 0x80)
    buf[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", buf, 0x84, 0x8664, 2, 0, 0, 0, 0xF0, 0x2022)
    opt = 0x98
    struct.pack_into(
        "<HBBIIIIIQIIHHHHHHIIIIHHQQQQII",
        buf, opt,
        0x20B, 14, 0, TEXT_SIZE, RDATA_SIZE, 0, 0x1000, TEXT_RVA,
        IMAGE_BASE, 0x1000, 0x200, 6, 0, 0, 0, 6, 0, 0,
        RDATA_RVA + RDATA_SIZE, TEXT_RAW, 0, 3, 0x160,
        0x100000, 0x1000, 0x100000, 0x1000, 0, 16,
    )
    sec = opt + 0xF0
    struct.pack_into("<8sIIIIIIHHI", buf, sec,
                     b".text\0\0\0", TEXT_SIZE, TEXT_RVA, TEXT_SIZE, TEXT_RAW,
                     0, 0, 0, 0, 0x60000020)
    struct.pack_into("<8sIIIIIIHHI", buf, sec + 40,
                     b".rdata\0\0", RDATA_SIZE, RDATA_RVA, RDATA_SIZE, RDATA_RAW,
                     0, 0, 0, 0, 0x40000040)
    buf[TEXT_RAW:TEXT_RAW + TEXT_SIZE] = text
    buf[RDATA_RAW:RDATA_RAW + RDATA_SIZE] = rdata
    return bytes(buf)


def generate(module, raw):
    with pefile.PE(data=raw, fast_load=True) as pe:
        return module.generate_recurrent(pe)


def test_positive_structure():
    raw = build_synthetic_pe()
    out = generate(RECURRENT_MODULE, raw)
    check(out == generate(RECURRENT_MODULE, raw),
          "positive: generation is deterministic")
    check(out.startswith('\n#include "ffx_recurrent.h"\n#include <stdexcept>\n'),
          "positive: header includes")
    check("static const word no_callback = 0;" in out,
          "positive: no_callback")
    iid = ",".join(map(str, EXPECTED_UUID.bytes_le))
    check(f"static const uint8_t resource_iid[] = {{{iid}}};" in out,
          "positive: exact resource_iid bytes")
    check("static word recurrent_format() {" in out, "positive: recurrent_format")
    check("block_4000: ;" in out, "positive: format leaf starts at 0x4000")
    check("block_4005: return rax;" in out, "positive: format leaf ends in RET")
    check("static word recurrent_srv_format(word format) {" in out,
          "positive: recurrent_srv_format")
    check("rcx = format;" in out, "positive: srv format takes the format argument")
    check("block_1f87: ;" in out, "positive: srv leaf starts at 0x1f87")
    check("block_1f89: return rax;" in out, "positive: srv leaf ends in RET")
    check("static void first_descriptor(RecurrentProvider& provider, const RecurrentConfig& config, "
          "uint8_t* descriptor) {" in out, "positive: first_descriptor")
    check("rdi = reinterpret_cast<word>(&provider); rdx = reinterpret_cast<word>(&config);" in out,
          "positive: first_descriptor prologue")
    check("uint8_t local[192]{}; rbp = reinterpret_cast<word>(local + 112);" in out,
          "positive: first_descriptor frame")
    check("void run_recurrent(RecurrentBinding& binding, RecurrentProvider& provider, "
          "const RecurrentConfig& config) {" in out, "positive: run_recurrent")
    check("uint8_t descriptor[0x68]{}; first_descriptor(provider, config, descriptor);" in out,
          "positive: run_recurrent descriptor")
    check("uint8_t local[448]{}; rbp = reinterpret_cast<word>(local + 128);" in out,
          "positive: backend frame")
    check(out.rstrip().endswith("block_38a0: return;\n}"),
          "positive: output ends at the backend return block")


def test_positive_tables():
    out = generate(RECURRENT_MODULE, build_synthetic_pe())
    check("block_2fd0: if (rcx != 10) " + UNSUPPORTED + " rax = recurrent_format();" in out,
          "tables: format_code 10 guards the format call")
    check(f"block_322b: if (rbx != 2) {UNSUPPORTED} goto block_{STATE_RVA:x};" in out,
          "tables: state_code 2 guards the state edge")
    check("block_4100: ;" in out, "tables: state block starts at 0x4100")
    check("block_4102: goto block_329d;" in out,
          "tables: state block jumps to the next path range")
    check("block_34dd: rax = recurrent_srv_format(rcx);" in out,
          "tables: SRV format call is bound")
    # Relocated leaves prove the tables are really read: new targets
    # change the emitted block labels.
    moved = generate(RECURRENT_MODULE, build_synthetic_pe(fmt=0x4200, state=0x4300))
    check("block_4200: ;" in moved and "block_4205: return rax;" in moved,
          "tables: relocated format leaf is used")
    check(f"block_322b: if (rbx != 2) {UNSUPPORTED} goto block_4300;" in moved,
          "tables: relocated state target is used")
    check("block_4302: goto block_329d;" in moved,
          "tables: relocated state block jumps on")
    check("block_4000" not in moved and "block_4100" not in moved,
          "tables: relocated run leaves no stale labels")
    # Indexed reads prove the selector bytes are really used: the
    # unselected slots hold a wrong value, so only the indexed slot
    # can satisfy the checks.
    indexed = generate(RECURRENT_MODULE, build_synthetic_pe(
        state_selector=1, state_other=0x4400, view1_index=1, view2_index=1))
    check(f"block_322b: if (rbx != 2) {UNSUPPORTED} goto block_{STATE_RVA:x};" in indexed,
          "tables: selector 1 still resolves state 0x4100")
    check("block_4400" not in indexed,
          "tables: unselected state slot is never emitted")


def test_positive_calls():
    out = generate(RECURRENT_MODULE, build_synthetic_pe())
    for site, binding in CALL_SITES.items():
        check(f"block_{site:x}: {binding}" in out,
              f"calls: site 0x{site:x} lowers to its binding")


def test_positive_edges():
    out = generate(RECURRENT_MODULE, build_synthetic_pe())
    for target, statement in BUILDER_EXITS.items():
        check(f"block_{target:x}: {statement}" in out,
              f"edges: builder exit 0x{target:x}")
    for target, statement in BACKEND_EXITS.items():
        check(f"block_{target:x}: {statement}" in out,
              f"edges: backend exit 0x{target:x}")
    check("goto block_cfd2;" in out, "edges: builder falls through to 0xcfd2")
    check("goto block_d001;" in out, "edges: builder falls through to 0xd001")
    check("goto block_2e5d;" in out, "edges: backend falls through to 0x2e5d")
    check("goto block_2f7f;" in out, "edges: backend falls through to 0x2f7f")


def test_identity_refusals():
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        name="FSR4UPSCALER_Recurrenx")),
        ValueError, "unexpected recurrent resource identity", "identity: wrong name")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        name="FSR4UPSCALER_RecurrentX")),
        ValueError, "unexpected recurrent resource identity", "identity: long name")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(name="")),
                 ValueError, "unexpected recurrent resource identity", "identity: empty name")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(uuid=b"\x00" * 16)),
                 ValueError, "unexpected recurrent resource identity", "identity: zero UUID")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        uuid=EXPECTED_UUID.bytes)),
        ValueError, "unexpected recurrent resource identity", "identity: byte-swapped UUID")
    swapped = bytearray(EXPECTED_UUID.bytes_le)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(uuid=bytes(swapped))),
                 ValueError, "unexpected recurrent resource identity",
                 "identity: first two UUID bytes swapped")


def test_truncated_pe_refusals():
    raw = build_synthetic_pe()
    expect_error(lambda: generate(RECURRENT_MODULE, b""),
                 PEFormatError, "DOS Header", "truncated: empty input")
    expect_error(lambda: generate(RECURRENT_MODULE, b"not a portable executable"),
                 PEFormatError, "DOS Header", "truncated: non-PE input")
    expect_error(lambda: generate(RECURRENT_MODULE, raw[:0x100]),
                 PEFormatError, "Corrupt header", "truncated: headers cut at 0x100")
    expect_error(lambda: generate(RECURRENT_MODULE, raw[:TEXT_RAW]),
                 ValueError, "unexpected recurrent resource identity",
                 "truncated: image cut before .text")
    expect_error(lambda: generate(RECURRENT_MODULE, raw[:TEXT_RAW + 0x1000]),
                 ValueError, "unexpected recurrent resource identity",
                 "truncated: image cut inside .text")


def test_range_refusals():
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(fmt=0)),
                 ValueError, "invalid file-backed range at RVA 0x0",
                 "ranges: format table points at RVA 0")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(fmt=0x50000)),
                 ValueError, "invalid file-backed range at RVA 0x50000",
                 "ranges: format table points outside the image")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(state=0x50000)),
                 ValueError, "invalid file-backed range at RVA 0x50000",
                 "ranges: state table points outside the image")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        patch_text={0xCFD1: b"\x48"})),
        ValueError, "query interval does not end on an instruction boundary",
        "ranges: builder range ends mid-instruction")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        patch_text={FMT_RVA + 5: b"\x90"})),
        ValueError, "unbound fallthrough at 0x4005",
        "ranges: format leaf without RET falls through")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        patch_text={0x1F89: b"\x90"})),
        ValueError, "unbound fallthrough at 0x1f89",
        "ranges: SRV leaf without RET falls through")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        patch_text={STATE_RVA + 2: b"\x90" * 5})),
        ValueError, "unbound fallthrough at 0x4106",
        "ranges: state block without its jump falls through")


def test_view_refusals():
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(view1=0x34CE)),
                 ValueError, "unexpected RGBA8 view format conversion",
                 "views: first view table target is wrong")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(view2=0x1F88)),
                 ValueError, "unexpected RGBA8 view format conversion",
                 "views: second view table target is wrong")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(view1=0)),
                 ValueError, "unexpected RGBA8 view format conversion",
                 "views: first view table target is zero")


def test_unbound_refusals():
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        patch_text={0x2E5D: b"\xff\xd0"})),
        KeyError, "11869", "unbound: CALL with no binding raises KeyError")
    expect_error(lambda: generate(RECURRENT_MODULE, build_synthetic_pe(
        patch_text={0x2E5D: b"\xe9" + struct.pack("<i", 0x9000 - (0x2E5D + 5))})),
        ValueError, "unbound branch at 0x2e5d", "unbound: JMP outside the body")


def _control_positive(module):
    global RECURRENT_MODULE
    old = RECURRENT_MODULE
    RECURRENT_MODULE = module
    try:
        test_positive_structure()
        test_positive_tables()
        test_positive_calls()
        test_positive_edges()
    finally:
        RECURRENT_MODULE = old


# name, anchor (exactly once in tools/ffx_recurrent.py), replacement, control.
MUTATIONS = [
    ("identity_name",
     'name = "FSR4UPSCALER_Recurrent"',
     'name = "FSR4UPSCALER_Recurrenx"',
     _control_positive),
    ("identity_uuid",
     'UUID("696442be-a72e-4059-bc79-5b5c98040fad")',
     'UUID("696442be-a72e-4059-bc79-5b5c98040fae")',
     _control_positive),
    ("format_code",
     "format_code, state_code = 10, 2",
     "format_code, state_code = 11, 2",
     _control_positive),
    ("state_code",
     "format_code, state_code = 10, 2",
     "format_code, state_code = 10, 3",
     _control_positive),
    ("view_format",
     "view_case(0x3ae4, 0x3aa0) != 0x34cf",
     "view_case(0x3ae4, 0x3aa0) != 0x34ce",
     _control_positive),
]
MUTATION_NAMES = [item[0] for item in MUTATIONS]

CASES = [
    "positive_structure",
    "positive_tables",
    "positive_calls",
    "positive_edges",
    "identity_refusals",
    "truncated_pe_refusals",
    "range_refusals",
    "view_refusals",
    "unbound_refusals",
]
_TESTS = {
    "positive_structure": test_positive_structure,
    "positive_tables": test_positive_tables,
    "positive_calls": test_positive_calls,
    "positive_edges": test_positive_edges,
    "identity_refusals": test_identity_refusals,
    "truncated_pe_refusals": test_truncated_pe_refusals,
    "range_refusals": test_range_refusals,
    "view_refusals": test_view_refusals,
    "unbound_refusals": test_unbound_refusals,
}


def load_mutated(name, anchor, replacement):
    source = SOURCE.read_text(encoding="utf-8")
    check(source.count(anchor) == 1,
          f"mutation {name}: anchor is not unique in ffx_recurrent.py")
    mutated = source.replace(anchor, replacement, 1)
    check(mutated != source, f"mutation {name}: replacement changed nothing")
    tmp = tempfile.TemporaryDirectory()
    _TEMPDIRS.append(tmp)
    tools = Path(tmp.name) / "tools"
    tools.mkdir()
    (tools / "ffx_recurrent.py").write_text(mutated, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        f"ffx_recurrent_mut_{name}", tools / "ffx_recurrent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_mutation(name):
    """Run one mutation's control against the mutated copy.

    Returns True when the mutant is killed (its control fails), False
    when it survives (its control still passes).
    """
    item = next(item for item in MUTATIONS if item[0] == name)
    _name, anchor, replacement, control = item
    module = load_mutated(name, anchor, replacement)
    try:
        control(module)
    except Exception:  # noqa: BLE001 - any control failure kills the mutant
        return True
    return False


def run_mutations(names=None):
    """Run controls against mutated copies; return the killed names.

    A control that raises (any exception) means the mutant did not
    pass it, so the mutation is killed. A control that returns
    normally means the mutation survived.
    """
    wanted = MUTATIONS if names is None else [
        item for item in MUTATIONS if item[0] in names]
    check(len(wanted) == len(names or MUTATIONS),
          f"unknown mutation name in {names}")
    killed = []
    survived = []
    for name, anchor, replacement, _control in wanted:
        if run_mutation(name):
            killed.append(name)
        else:
            survived.append(name)
    check(not survived, f"mutations survived: {survived}")
    return killed


def run_all_tests():
    for name in CASES:
        _TESTS[name]()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "--mutate":
            if len(args) != 2 or args[1] not in MUTATION_NAMES:
                print("usage: ffx_recurrent_py_check.py [--mutate <name>]")
                print("mutations: " + ", ".join(MUTATION_NAMES))
                return 2
            name = args[1]
            try:
                killed = run_mutation(name)
            except AssertionError as exc:
                # The harness itself (anchor, load) failed: the mutant
                # was not exercised, so this is not a kill.
                print(f"ffx_recurrent_py: mutation {name} harness failed: {exc}",
                      file=sys.stderr)
                return 2
            if killed:
                print(f"ffx_recurrent_py: mutation {name} killed", file=sys.stderr)
                return 1
            print(f"ffx_recurrent_py: mutation {name} SURVIVED", file=sys.stderr)
            return 0
        if len(args) == 1 and args[0] in _TESTS:
            _TESTS[args[0]]()
            print(f"ffx_recurrent_py: case {args[0]} PASS")
            return 0
        if args:
            print("usage: ffx_recurrent_py_check.py [--mutate <name>] [<case>]")
            print("cases: " + ", ".join(CASES))
            return 2
        run_all_tests()
        killed = run_mutations()
        print(f"ffx_recurrent_py: {COUNT} cases, "
              f"{len(killed)}/{len(MUTATIONS)} mutations killed PASS")
        return 0
    finally:
        for tmp in _TEMPDIRS:
            tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
