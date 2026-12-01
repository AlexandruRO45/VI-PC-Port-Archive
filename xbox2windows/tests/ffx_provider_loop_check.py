#!/usr/bin/env python3
"""Synthetic AMD64 PE32+ unit, boundary, error/refusal and mutation
suite for tools/ffx_provider_loop.py (Refs #1149).

tools/ffx_provider_loop.py has no command line of its own: it exposes
generate_loop(pe), which lowers the default-provider create path of
the pinned upscaler image to C++ through tools/ffx_version_query.py
(region/leaf/lower/export_body). Its only caller with a CLI is
tools/ffx_device_init.py, whose main() runs the SHA check
(checked_image) and then generate_loop(pe) inside generate(), so the
CLI paths below go through ffx_device_init.

The suite builds a minimal synthetic AMD64 PE32+ image in memory
(zero external binaries or DLLs): a .text section holding NOP-filled
code regions with the exact instructions generate_loop() reads (LEA
rip-relative globals, the helper immediate, a RET leaf, CALL/JMP
substitutions and the ffxCreateContext export slices) and a .rdata
section holding the three uint32 tables, two UTF-16 resource names,
the export directory, the .pdata records and the heap interface GUID
the device-init CLI needs. Every temporary directory is removed in
the finally block of main().

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/ffx_provider_loop_check.py
/tmp/pe-env/bin/python -B tests/ffx_provider_loop_check.py --mutate <name>
/tmp/pe-env/bin/python -B tests/ffx_provider_loop_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution (MSVC) awaits Windows verification:

ctest --preset dev --no-tests=error -R '^ffx_provider_loop' -V
"""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch
from uuid import UUID

import pefile

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SOURCE = TOOLS / "ffx_provider_loop.py"
DEVICE_INIT_TOOL = TOOLS / "ffx_device_init.py"
sys.path.insert(0, str(TOOLS))

import ffx_device_init  # noqa: E402
import ffx_provider_loop as _loop_module  # noqa: E402

# The module under test; --mutate rebinds this to the mutated copy.
LOOP_MODULE = _loop_module

COUNT = 0
_TEMPDIRS = []

IMAGE_BASE = 0x180000000
TEXT_RVA = 0x1000
TEXT_SIZE = 0xD000
RDATA_RVA = 0x48000
RDATA_SIZE = 0x70000
TEXT_RAW = 0x200
RDATA_RAW = TEXT_RAW + TEXT_SIZE

DATA_486F0 = (0x11111111, 0x22222222)
DATA_48838 = (0x33333333, 0x44444444)
DATA_B79D0 = (0x55555555, 0x66666666, 0x77777777, 0x88888888)
STR1_RVA = 0x49000
STR2_RVA = 0x49100
STR1 = "FSR4UPSCALER_Recurrent"
STR2 = "FSR4UPSCALER_History"
HEAP_GUID = UUID("8efb471d-616c-4f49-90f7-127bb763fa51")


def check(condition, label):
    global COUNT
    COUNT += 1
    if not condition:
        raise AssertionError(f"ffx_provider_loop: {label}")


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


def _lea(reg, ip, target):
    return b"\x48\x8d" + bytes([reg]) + struct.pack("<i", target - (ip + 7))


def _jmp_rel32(ip, target):
    return b"\xe9" + struct.pack("<i", target - (ip + 5))


def build_synthetic_pe(
    *,
    str1=STR1,
    str2=STR2,
    data_486f0=DATA_486F0,
    data_48838=DATA_48838,
    data_b79d0=DATA_B79D0,
    helper_imm=0x12345678,
    leaf_ret=True,
    pdata_end=0x1400,
    export_name="ffxCreateContext",
    code_overrides=None,
    lea_targets=None,
):
    """Build a minimal synthetic AMD64 PE32+ image for generate_loop().

    code_overrides maps a .text RVA to bytes written over the defaults
    (used for the corrupt-region refusals); lea_targets maps a body
    LEA ip to a replacement rip-relative target RVA (used for the
    out-of-range RVA refusals).
    """
    text = bytearray(b"\x90" * TEXT_SIZE)
    rdata = bytearray(RDATA_SIZE)

    def put(rva, data):
        off = rva - TEXT_RVA
        text[off:off + len(data)] = data

    # helper_size: mov eax, imm32 at 0x1049 (region 0x1049-0x1054).
    put(0x1049, b"\xb8" + struct.pack("<I", helper_imm))
    # scratch_size leaf: ret at 0x7900.
    if leaf_ret:
        put(0x7900, b"\xc3")
    # Device-init slice at 0x27f8: call [rax+8], call [rax+0x70],
    # lea rdx, [rip+heap_iid]; the CLI positive path lowers these.
    put(0x27F8, b"\xff\x50\x08\xff\x50\x70" + b"\x48\x8d\x15"
        + struct.pack("<i", 0x482E0 - (0x27F8 + 6 + 7)))
    # schedule_upload: xor eax,eax; je rel32 -> 0x39a0; call rax at 0x3912.
    put(0x38A8, b"\x31\xc0" + b"\x0f\x84" + struct.pack("<i", 0x39A0 - (0x38AA + 6)))
    put(0x3912, b"\xff\xd0")
    # build() body LEAs: the three uint32 tables and the two names.
    targets = {0xBF95: (0x05, 0x486F0), 0xBF9C: (0x0D, 0x48838),
               0xBFA3: (0x15, 0xB79D0), 0xBFAA: (0x1D, STR1_RVA),
               0xBFB1: (0x35, STR2_RVA)}
    for ip, target in (lea_targets or {}).items():
        reg, _old = targets[ip]
        targets[ip] = (reg, target)
    for ip, (reg, target) in targets.items():
        put(ip, _lea(reg, ip, target))
    # build() call substitution at 0xc4ff.
    put(0xC4FF, b"\xff\xd0")
    # run_loop: lea rax, [rip+loop_callback]; calls at 0xd207/0xd20e;
    # jmp to the 0xcf52 tail at the end of the first region.
    put(0xD117, _lea(0x05, 0xD117, 0x2E30))
    put(0xD207, b"\xff\xd0")
    put(0xD20E, b"\xff\xd1")
    put(0xD268, _jmp_rel32(0xD268, 0xCF52))
    # create_loop_context: call rax at 0x1349; jmp to 0x12bc at 0x138a.
    put(0x1349, b"\xff\xd0")
    put(0x138A, _jmp_rel32(0x138A, 0x12BC))
    for rva, data in (code_overrides or {}).items():
        put(rva, data)

    struct.pack_into("<2I", rdata, 0x486F0 - RDATA_RVA, *data_486f0)
    struct.pack_into("<2I", rdata, 0x48838 - RDATA_RVA, *data_48838)
    struct.pack_into("<4I", rdata, 0xB79D0 - RDATA_RVA, *data_b79d0)
    for rva, name in ((STR1_RVA, str1), (STR2_RVA, str2)):
        encoded = name.encode("utf-16le") + b"\x00\x00"
        off = rva - RDATA_RVA
        rdata[off:off + len(encoded)] = encoded
    # Heap interface GUID for the device-init CLI, at 0x482e0.
    guid_off = 0x482E0 - RDATA_RVA
    rdata[guid_off:guid_off + 16] = HEAP_GUID.bytes_le
    # Export directory at 0x48000 for ffxCreateContext at 0x1000.
    name_rva = 0x48080
    func_name_rva = 0x48090
    rdata[0x80:0x80 + len(b"synthetic.dll\x00")] = b"synthetic.dll\x00"
    encoded_name = export_name.encode("ascii") + b"\x00"
    rdata[0x90:0x90 + len(encoded_name)] = encoded_name
    struct.pack_into("<IIHHIIIIIII", rdata, 0, 0, 0, 0, 0, name_rva, 1, 1, 1,
                     0x48040, 0x48044, 0x48048)
    struct.pack_into("<I", rdata, 0x40, 0x1000)
    struct.pack_into("<I", rdata, 0x44, func_name_rva)
    struct.pack_into("<H", rdata, 0x48, 0)
    # .pdata records: the exported function and the device callback.
    struct.pack_into("<III", rdata, 0x100, 0x1000, pdata_end, 0x48200)
    struct.pack_into("<III", rdata, 0x10C, 0x2720, 0x2B00, 0x48200)
    rdata[0x200:0x204] = b"\x01\x00\x00\x00"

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
        RDATA_RVA + RDATA_SIZE, 0x200, 0, 3, 0x160,
        0x100000, 0x1000, 0x100000, 0x1000, 0, 16,
    )
    dd = opt + 112
    struct.pack_into("<II", buf, dd + 0 * 8, 0x48000, 0x60)
    struct.pack_into("<II", buf, dd + 3 * 8, 0x48100, 24)
    sections_off = opt + 0xF0
    for idx, (name, vsize, va, rsize, roff, chars) in enumerate([
            (b".text\0\0\0", TEXT_SIZE, TEXT_RVA, TEXT_SIZE, TEXT_RAW, 0x60000020),
            (b".rdata\0\0", RDATA_SIZE, RDATA_RVA, RDATA_SIZE, RDATA_RAW, 0x40000040)]):
        struct.pack_into("<8sIIIIIIHHI", buf, sections_off + idx * 40,
                         name, vsize, va, rsize, roff, 0, 0, 0, 0, chars)
    buf[TEXT_RAW:TEXT_RAW + TEXT_SIZE] = text
    buf[RDATA_RAW:RDATA_RAW + RDATA_SIZE] = rdata
    return bytes(buf)


def generate(raw, module=None):
    """Run generate_loop() on a synthetic image (bytes) with module."""
    module = LOOP_MODULE if module is None else module
    with pefile.PE(data=raw, fast_load=True) as pe:
        return module.generate_loop(pe)


# ---------------------------------------------------------------- positive

def test_positive_structure():
    out = generate(build_synthetic_pe())
    again = generate(build_synthetic_pe())
    check(out == again, "generate_loop is not deterministic")
    check(out.split("\n")[0] == '#include "ffx_provider_loop.h"',
          "first line is not the provider loop header")
    check(out.rstrip().endswith("}"), "output does not end with a closing brace")
    lines = [
        "static const uint32_t loop_data_486f0[] = {286331153, 572662306};",
        "static const uint32_t loop_data_48838[] = {858993459, 1145324612};",
        'static const wchar_t loop_data_49000[] = L"FSR4UPSCALER_Recurrent";',
        'static const wchar_t loop_data_49100[] = L"FSR4UPSCALER_History";',
        "static const uint32_t loop_data_b79d0[] = {1431655765, 1717986918, 2004318071, 2290649224};",
    ]
    for line in lines:
        check(line in out, f"missing global line {line!r}")
    positions = [out.index(line) for line in lines]
    check(positions == sorted(positions),
          "global arrays are not emitted in sorted RVA order")
    check(out.count("static const uint32_t loop_data_") == 3,
          "expected exactly three uint32 global arrays")
    check(out.count("static const wchar_t loop_data_") == 2,
          "expected exactly two wchar_t global arrays")
    # scratch_size: the tier leaf.
    check("static word scratch_size(word tier) {" in out, "missing scratch_size")
    check("rdx = tier;" in out, "scratch_size does not bind tier to rdx")
    check("block_7900: return rax;" in out, "scratch_size leaf does not return rax")
    # build(): setup prefix, helper size, LEA globals, call and jumps.
    check("static void build(LoopContext& ctx, const RecurrentConfig& config, LoopDesc* descriptors) {"
          in out, "missing build")
    check("uint8_t local[192]{}; rbp = reinterpret_cast<word>(local + 112);" in out,
          "build does not set up its 192-byte local frame")
    check("rdi = reinterpret_cast<word>(&ctx.state); rdx = reinterpret_cast<word>(&config);"
          in out, "build does not bind ctx.state and config")
    check("word helper[] = {0, 0, 305419896}; rsi = reinterpret_cast<word>(helper);" in out,
          "build helper array does not carry helper_size 305419896")
    for line in (
        "block_bf95: rax = static_cast<uint64_t>(reinterpret_cast<word>(loop_data_486f0));",
        "block_bf9c: rcx = static_cast<uint64_t>(reinterpret_cast<word>(loop_data_48838));",
        "block_bfa3: rdx = static_cast<uint64_t>(reinterpret_cast<word>(loop_data_b79d0));",
        "block_bfaa: rbx = static_cast<uint64_t>(reinterpret_cast<word>(loop_data_49000));",
        "block_bfb1: rsi = static_cast<uint64_t>(reinterpret_cast<word>(loop_data_49100));",
        "block_c4ff: rax = scratch_size(rdx);",
    ):
        check(line in out, f"missing build line {line!r}")
    for line in (
        "block_cfd2: goto block_cfe0;",
        "block_d001: goto block_d061;",
        "block_d064: goto block_d07c;",
        "block_d083: goto block_d094;",
        "block_d098: goto block_d0f5;",
        "block_d0fc: r14 = r8; rbx = rdi + 0x228; rdi = reinterpret_cast<word>(descriptors); goto block_bf95;",
        "block_c750: return;",
    ):
        check(line in out, f"missing build jump/exit line {line!r}")
    # reserve_resource().
    check("void reserve_resource(uint8_t* slot, uint8_t* scratch, const LoopDesc& desc, uint32_t* index) {"
          in out, "missing reserve_resource")
    check("r12 = reinterpret_cast<word>(slot); rbx = reinterpret_cast<word>(scratch);"
          in out, "reserve_resource does not bind slot and scratch")
    check("rsi = reinterpret_cast<word>(index); rdi = reinterpret_cast<word>(&desc); r8 = 1;"
          in out, "reserve_resource does not bind index, desc and the count")
    check("block_2f1f: return;" in out, "reserve_resource does not return at 0x2f1f")
    # schedule_upload().
    check("uint32_t schedule_upload(LoopContext& ctx, const LoopDesc& desc) {"
          in out, "missing schedule_upload")
    check("uint8_t local[320]{}; rbp = reinterpret_cast<word>(local + 128);" in out,
          "schedule_upload does not set up its 320-byte local frame")
    check("rdi = reinterpret_cast<word>(&desc);" in out,
          "schedule_upload does not bind desc")
    check("block_38aa: if (zero) goto block_39a0;" in out,
          "schedule_upload does not branch to the 0x39a0 exit")
    check("block_3912: return ctx.make_upload(desc, load<LoopDesc>(rdx));" in out,
          "schedule_upload does not return make_upload at 0x3912")
    check("block_39a0: return 0;" in out, "schedule_upload missing 0x39a0 return")
    check("block_3915: return 0;" in out, "schedule_upload missing 0x3915 return")
    # run_loop().
    check("static uint32_t run_loop(LoopContext& ctx, void** output, const RecurrentConfig& config) {"
          in out, "missing run_loop")
    check("alignas(16) uint8_t stack[0x600]{}; rsp = reinterpret_cast<word>(stack); rbp = rsp + 0x100;"
          in out, "run_loop does not set up its 0x600 stack")
    check("rdi = reinterpret_cast<word>(&ctx.state); rsi = 3; store(rsp + 0x48, output);"
          in out, "run_loop does not bind ctx.state and the output slot")
    check("LoopDesc descriptors[12]{}; build(ctx, config, descriptors); memcpy(stack+0xc0, descriptors, sizeof descriptors);"
          in out, "run_loop does not build and copy the 12 descriptors")
    check("block_d117: rax = static_cast<uint64_t>(loop_callback);" in out,
          "run_loop does not load loop_callback")
    check("block_d207: rax = ctx.create(rcx, load<LoopDesc>(rdx), r8, reinterpret_cast<uint32_t*>(r9));"
          in out, "run_loop does not call ctx.create at 0xd207")
    check('block_d20e: throw std::runtime_error("Unsupported provider callback");'
          in out, "run_loop does not throw at 0xd20e")
    check("block_d268: goto block_cf52;" in out,
          "run_loop does not jump to the 0xcf52 tail")
    check("block_cf54: return static_cast<uint32_t>(rax);" in out,
          "run_loop does not return rax at 0xcf54")
    # create_loop_context().
    check("uint32_t create_loop_context(LoopContext& ctx, void** output, const RecurrentConfig& config) {"
          in out, "missing create_loop_context")
    check("word selected[] = {0,1}; rbx = reinterpret_cast<word>(selected);" in out,
          "create_loop_context does not bind the selected array")
    check("r13 = rcx = reinterpret_cast<word>(output); r12 = reinterpret_cast<word>(&config);"
          in out, "create_loop_context does not bind output and config")
    check("block_1349: rax = run_loop(ctx, reinterpret_cast<void**>(rdx), *reinterpret_cast<const RecurrentConfig*>(r8));"
          in out, "create_loop_context does not call run_loop at 0x1349")
    check("block_138a: goto block_12bc;" in out,
          "create_loop_context does not jump to the 0x12bc return")
    check("block_11f7: goto block_1338;" in out,
          "create_loop_context does not jump from 0x11f7 to 0x1338")
    check("block_12bc: return static_cast<uint32_t>(rax);" in out,
          "create_loop_context does not return rax at 0x12bc")
    check('block_1359: throw std::runtime_error("Unsupported provider fallback");'
          in out, "create_loop_context does not throw at 0x1359")


def test_positive_boundaries():
    out = generate(build_synthetic_pe(helper_imm=0))
    check("word helper[] = {0, 0, 0};" in out,
          "helper_size 0 does not lower to a zero helper entry")
    out = generate(build_synthetic_pe(helper_imm=0xFFFFFFFF))
    check("word helper[] = {0, 0, 4294967295};" in out,
          "helper_size 0xffffffff does not lower to 4294967295")
    out = generate(build_synthetic_pe(data_486f0=(0xFFFFFFFF, 0),
                                      data_b79d0=(0, 0, 0, 0)))
    check("static const uint32_t loop_data_486f0[] = {4294967295, 0};" in out,
          "uint32 boundary values 0xffffffff/0 are not decoded exactly")
    check("static const uint32_t loop_data_b79d0[] = {0, 0, 0, 0};" in out,
          "all-zero b79d0 table is not decoded exactly")
    out = generate(build_synthetic_pe(str1="A1_2", str2="123"))
    check('static const wchar_t loop_data_49000[] = L"A1_2";' in out,
          "alphanumeric-plus-underscore name A1_2 is not accepted")
    check('static const wchar_t loop_data_49100[] = L"123";' in out,
          "all-digit name 123 is not accepted")
    out = generate(build_synthetic_pe(str1="a"))
    check('static const wchar_t loop_data_49000[] = L"a";' in out,
          "single-character name a is not accepted")


# ---------------------------------------------------------------- refusals

def test_resource_name_refusals():
    for label, name in (("hyphen", "Bad-Name"), ("space", "Bad Name"),
                        ("underscore-only", "_")):
        expect_error(lambda name=name: generate(build_synthetic_pe(str1=name)),
                     ValueError, "unexpected provider resource name",
                     f"resource name {label} {name!r}")
    expect_error(lambda: generate(build_synthetic_pe(str1="")),
                 ValueError, "unexpected provider resource name",
                 "empty resource name")
    expect_error(lambda: generate(build_synthetic_pe(str2="Bad-Name")),
                 ValueError, "unexpected provider resource name",
                 "hyphen in the second resource name")
    expect_error(lambda: generate(build_synthetic_pe(str1="Caf\u00e9")),
                 UnicodeDecodeError, "'ascii' codec can't decode",
                 "non-ASCII resource name")


def test_invalid_pe_and_ranges():
    expect_error(lambda: pefile.PE(data=b"not a portable executable", fast_load=True),
                 pefile.PEFormatError,
                 "Unable to read the DOS Header, possibly a truncated file.",
                 "non-PE input")
    expect_error(lambda: pefile.PE(data=b"", fast_load=True),
                 pefile.PEFormatError,
                 "Unable to read the DOS Header, possibly a truncated file.",
                 "empty input")
    expect_error(lambda: generate(build_synthetic_pe()[:0x400]),
                 ValueError, "truncated range at RVA 0xbf95",
                 "truncated image")
    expect_error(
        lambda: generate(build_synthetic_pe(code_overrides={0xBF95: b"\xff\xff"})),
        ValueError, "query interval does not end on an instruction boundary",
        "invalid instruction in the build body")
    expect_error(
        lambda: generate(build_synthetic_pe(code_overrides={0x1049: b"\xff\xff"})),
        ValueError, "query interval does not end on an instruction boundary",
        "invalid instruction in the helper region")
    expect_error(
        lambda: generate(build_synthetic_pe(code_overrides={0x38A8: b"\xff\xff"})),
        ValueError, "query interval does not end on an instruction boundary",
        "invalid instruction in the upload region")
    expect_error(lambda: generate(build_synthetic_pe(leaf_ret=False)),
                 ValueError, "unsupported provider predicate",
                 "scratch_size leaf without a RET")
    expect_error(
        lambda: generate(build_synthetic_pe(lea_targets={0xBFB1: 0x999000})),
        pefile.PEFormatError, "data at RVA can't be fetched. Corrupt header?",
        "out-of-range second resource name RVA")
    expect_error(
        lambda: generate(build_synthetic_pe(lea_targets={0xBF95: 0x999000})),
        pefile.PEFormatError, "data at RVA can't be fetched. Corrupt header?",
        "out-of-range uint32 table RVA")
    expect_error(lambda: generate(build_synthetic_pe(pdata_end=0x1200)),
                 ValueError, "slice outside exported function ffxCreateContext",
                 "export slices outside the owned function range")
    expect_error(lambda: generate(build_synthetic_pe(export_name="ffxCreateContextX")),
                 ValueError, "expected one local export for ffxCreateContext",
                 "renamed ffxCreateContext export")


# ---------------------------------------------------------------- CLI

def _run_device_init_main(argv):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        try:
            code = ffx_device_init.main(argv)
        except SystemExit as exc:
            code = exc.code
    return code, stdout.getvalue(), stderr.getvalue()


def _run_device_init_subprocess(*args):
    return subprocess.run(
        [sys.executable, "-B", str(DEVICE_INIT_TOOL), *args],
        capture_output=True, text=True, timeout=60,
    )


def test_cli_device_init_positive():
    raw = build_synthetic_pe()
    digest = hashlib.sha256(raw).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "upscaler.dll"
        out_cpp = Path(tmp) / "device_init.cpp"
        image.write_bytes(raw)
        with (
            patch.object(ffx_device_init, "UPSCALER", digest),
            patch.object(ffx_device_init, "generate_recurrent", return_value="// recurrent\n"),
            patch.object(ffx_device_init, "dispatch_slices", return_value="// dispatch\n"),
        ):
            code, _out, err = _run_device_init_main([str(image), str(out_cpp)])
        check(code == 0, f"device-init CLI returned {code}: {err}")
        written = out_cpp.read_text(encoding="ascii")
        check('#include "ffx_device_init.h"' in written, "CLI output lacks the device-init header")
        check('#include "ffx_provider_loop.h"' in written,
              "CLI output lacks the generated provider loop")
        check("static const uint32_t loop_data_b79d0[] = {1431655765, 1717986918, 2004318071, 2290649224};"
              in written, "CLI output lacks the generated b79d0 table")
        check("static const unsigned char heap_iid[] = {" in written,
              "CLI output lacks the heap interface GUID")
        check("void run_device_slice(FfxDeviceProbe& probe) {" in written,
              "CLI output lacks run_device_slice")
        check("rax = probe.retain(rcx);" in written, "CLI output lacks probe.retain")
        check("rax = probe.create(rcx, rdx, r8, r9);" in written, "CLI output lacks probe.create")
        check("reinterpret_cast<word>(heap_iid)" in written,
              "CLI output does not bind heap_iid")
        check("uint32_t run_backend_slots(uint8_t* scratch, FfxSlotOutput& provider, const uint32_t* sizes) {"
              in written, "CLI output lacks run_backend_slots")
        check("r14 = r9; goto block_27a7;" in written, "CLI output lacks the slot prefix")
        check("// recurrent\n" in written and "// dispatch\n" in written,
              "CLI output lacks the recurrent and dispatch slices")


def test_cli_device_init_refusals():
    raw = build_synthetic_pe()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        image = root / "upscaler.dll"
        out_cpp = root / "out.cpp"
        image.write_bytes(raw)

        # Mismatched upscaler SHA: the pinned digest never matches the
        # synthetic image, in-process and as a subprocess.
        code, _out, err = _run_device_init_main([str(image), str(out_cpp)])
        check(code == 1, f"mismatched SHA returned {code}, expected 1")
        check("version-query profile" in err, f"mismatched SHA error lacks the profile text: {err!r}")
        check("Traceback" not in err, "mismatched SHA error shows a traceback")
        check(not out_cpp.exists(), "mismatched SHA wrote an output file")

        proc = _run_device_init_subprocess(str(image), str(out_cpp))
        check(proc.returncode == 1, f"mismatched SHA subprocess returned {proc.returncode}")
        check("version-query profile" in proc.stderr,
              f"mismatched SHA subprocess error lacks the profile text: {proc.stderr!r}")
        check("Traceback" not in proc.stderr, "mismatched SHA subprocess shows a traceback")
        check(not out_cpp.exists(), "mismatched SHA subprocess wrote an output file")

        # Missing PE.
        missing = root / "missing.dll"
        code, _out, err = _run_device_init_main([str(missing), str(out_cpp)])
        check(code == 1, f"missing PE returned {code}, expected 1")
        check(err.strip() != "", "missing PE error is empty")
        check("Traceback" not in err, "missing PE error shows a traceback")
        check(not out_cpp.exists(), "missing PE wrote an output file")

        proc = _run_device_init_subprocess(str(missing), str(out_cpp))
        check(proc.returncode == 1, f"missing PE subprocess returned {proc.returncode}")
        check("Traceback" not in proc.stderr, "missing PE subprocess shows a traceback")
        check(not out_cpp.exists(), "missing PE subprocess wrote an output file")

        # Non-PE input whose SHA is patched to match still exits 1.
        bad = root / "not_pe.dll"
        payload = b"not a portable executable"
        bad.write_bytes(payload)
        with patch.object(ffx_device_init, "UPSCALER", hashlib.sha256(payload).hexdigest()):
            code, _out, err = _run_device_init_main([str(bad), str(out_cpp)])
        check(code == 1, f"non-PE input returned {code}, expected 1")
        check(err.strip() != "", "non-PE error is empty")
        check("Traceback" not in err, "non-PE error shows a traceback")
        check(not out_cpp.exists(), "non-PE input wrote an output file")

        # Non-.cpp output suffix.
        proc = _run_device_init_subprocess(str(image), str(root / "out.txt"))
        check(proc.returncode == 1, f"non-.cpp output returned {proc.returncode}")
        check("choose a distinct .cpp output" in proc.stderr,
              f"non-.cpp error lacks the suffix text: {proc.stderr!r}")
        check("Traceback" not in proc.stderr, "non-.cpp error shows a traceback")
        check(not (root / "out.txt").exists(), "non-.cpp output wrote a file")


# ---------------------------------------------------------------- mutations

def _control_positive(module):
    global LOOP_MODULE
    old = LOOP_MODULE
    LOOP_MODULE = module
    try:
        test_positive_structure()
    finally:
        LOOP_MODULE = old


def _control_resource_names(module):
    global LOOP_MODULE
    old = LOOP_MODULE
    LOOP_MODULE = module
    try:
        test_resource_name_refusals()
    finally:
        LOOP_MODULE = old


# name, anchor in tools/ffx_provider_loop.py, replacement, control.
MUTATIONS = [
    ("b79d0_count_2",
     "count = 4 if addr == 0xb79d0 else 2",
     "count = 2",
     _control_positive),
    ("resource_name_validation_dropped",
     'if not name or not name.replace("_", "").isalnum() or not name.isascii():',
     "if False:",
     _control_resource_names),
    ("helper_size_zeroed",
     'f"word helper[] = {{0, 0, {helper_size}}}; rsi = reinterpret_cast<word>(helper);"',
     'f"word helper[] = {{0, 0, 0}}; rsi = reinterpret_cast<word>(helper);"',
     _control_positive),
    ("scratch_size_call_replaced",
     '0xc4ff: "rax = scratch_size(rdx);"',
     '0xc4ff: "rax = 0;"',
     _control_positive),
    ("loop_callback_binding_zeroed",
     '{0x2e30: "loop_callback"}',
     '{0x2e30: "0"}',
     _control_positive),
]
MUTATION_NAMES = [item[0] for item in MUTATIONS]


def load_mutated(name, anchor, replacement):
    source = SOURCE.read_text(encoding="utf-8")
    check(source.count(anchor) == 1,
          f"mutation {name}: anchor is not unique in ffx_provider_loop.py")
    mutated = source.replace(anchor, replacement, 1)
    check(mutated != source, f"mutation {name}: replacement changed nothing")
    tmp = tempfile.TemporaryDirectory()
    _TEMPDIRS.append(tmp)
    tools = Path(tmp.name) / "tools"
    tools.mkdir()
    (tools / "ffx_provider_loop.py").write_text(mutated, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        f"ffx_provider_loop_mut_{name}", tools / "ffx_provider_loop.py")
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


def run_all_tests():
    test_positive_structure()
    test_positive_boundaries()
    test_resource_name_refusals()
    test_invalid_pe_and_ranges()
    test_cli_device_init_positive()
    test_cli_device_init_refusals()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args and args[0] == "--mutate":
            if len(args) != 2 or args[1] not in MUTATION_NAMES:
                print("usage: ffx_provider_loop_check.py [--mutate <name>]")
                print("mutations: " + ", ".join(MUTATION_NAMES))
                return 2
            name = args[1]
            try:
                killed = run_mutation(name)
            except AssertionError as exc:
                # The harness itself (anchor, load) failed: the mutant
                # was not exercised, so this is not a kill.
                print(f"ffx_provider_loop: mutation {name} harness failed: {exc}",
                      file=sys.stderr)
                return 2
            if killed:
                print(f"ffx_provider_loop: mutation {name} killed", file=sys.stderr)
                return 1
            print(f"ffx_provider_loop: mutation {name} SURVIVED", file=sys.stderr)
            return 0
        if args:
            print("usage: ffx_provider_loop_check.py [--mutate <name>]")
            return 2
        run_all_tests()
        print(f"ffx_provider_loop: {COUNT} cases PASS")
        return 0
    finally:
        for tmp in _TEMPDIRS:
            tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
