#!/usr/bin/env python3
"""D3D12 guard and mutation tests for x2w_startup::indexed_indirect_guard (Refs #1149, #2252).

src/startup_stubs/indexed_indirect_guard.h needs Windows (D3D12,
D3DCompile), so no Linux host can compile or run it. This no-arg check
(Linux CI) audits the contract instead: the C++ check
(tests/startup_indexed_indirect_guard_check.cpp), the CMake fragment that
registers it and its five mutation controls
(tests/cmake/startup_indexed_indirect_guard.cmake), the note
(docs/experiments/startup-indexed-indirect-guard.md), and the Linux list
entry. It then runs a mutation audit on a Python uint32 transliteration of
guard(): every case must match its expectation under the correct model, and
each of the 5 targeted HLSL mutations must be killed by its designated
WILL_FAIL control case.

The header writes verified with two Store3 calls, not separate Store /
Store4 calls: FXC cs_5_0 (flags=0) dropped the separate Store(24,
start_instance), leaving word 6 at the sentinel on the valid draws.
The model loads guest_args with offset & ~3, matching D3D12 Load4,
which ignores bits [1:0]; the C++ dispatch and the fixture below upload
the draw arguments at arg_offset & ~3 for the same reason.

Two cases pin their clause alone, so the matching mutant is killable at all.
refuse_neg_base_underflow uses a UINT_MAX vertex count: base -5 with index 2
wraps to 0xFFFFFFFD, which is below UINT_MAX, so only the dropped
negative-base underflow clause refuses it (the trailing indices are 0, so
their wrapped adjusteds 0xFFFFFFFB stay below UINT_MAX too; indices 2, 3, 4
would not, since the last adjusted is exactly UINT_MAX and the vertices
clause would refuse it instead). refuse_count_bounds uses 4098 u32 indices,
so only the count bound (not the start-index bound) refuses count 4098.
Dropping "(arg_offset & 3)" takes its "|| " with it, so the shader still
compiles and the control fails because the guard accepts the bad draw, not
because D3DCompile fails.

Run the Linux checks with:

/tmp/pe-env/bin/python -B tests/startup_indexed_indirect_guard_meta_check.py
/tmp/pe-env/bin/python -B tests/form_coverage_check.py
/tmp/pe-env/bin/python -B tests/docs_links_check.py
/tmp/pe-env/bin/python -B tests/bidi_controls_check.py

Windows execution awaits Windows verification:

ctest --preset dev --no-tests=error -R '^startup_indexed_indirect_guard' -V
"""

import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "src" / "startup_stubs" / "indexed_indirect_guard.h"
CPP = ROOT / "tests" / "startup_indexed_indirect_guard_check.cpp"
CMAKE = ROOT / "tests" / "cmake" / "startup_indexed_indirect_guard.cmake"
DOC = ROOT / "docs" / "experiments" / "startup-indexed-indirect-guard.md"
LIST = ROOT / "tests" / "checks" / "python-linux" / "startup_indexed_indirect_guard.txt"

MASK = 0xFFFFFFFF
SENTINEL = 0xDEADBEEF


def u32(value):
    return value & MASK


def s32(value):
    value &= MASK
    return value - 0x100000000 if value >= 0x80000000 else value


def load(buf, offset):
    # D3D12 ByteAddressBuffer::Load / Load4 ignore bits [1:0] of the
    # offset (ld_raw reads at offset & ~3), so model that here.
    return struct.unpack_from("<I", buf, offset & ~3)[0]


def load4(buf, offset):
    return [load(buf, offset + 4 * i) for i in range(4)]


def bounds(arg_offset, arg_size, index_offset, index_size, index_backing_size,
           index_element_size, vertices):
    return (arg_offset, arg_size, index_offset, index_size, index_backing_size,
            index_element_size, vertices, 0)


# name: (bounds, args words, start_instance, index words, counts, expected valid).
# The draw arguments sit at arg_offset & ~3 in the guest_args buffer, where
# the guard's aligned-down Load4 reads them; the start instance sits 16
# bytes past that base. For refuse_arg_align (arg_offset 2) this uploads
# at 0, so Load4(2) reads the valid {3, 1, 0, 0} and dropping the alignment
# clause makes the guard accept the draw.
CASES = {
    "valid_u16_high_low": (
        bounds(0, 20, 2, 6, 8, 2, 100), (3, 1, 0, 0), 0,
        (0x0002BEEF, 0x00040003), (3,), True),
    "valid_u32_neg_base": (
        bounds(0, 20, 0, 12, 12, 4, 100), (3, 1, 0, 0xFFFFFFFE), 0,
        (2, 3, 4), (3,), True),
    "refuse_arg_align": (
        bounds(2, 24, 0, 12, 12, 4, 100), (3, 1, 0, 0), 0,
        (2, 3, 4), (3,), False),
    "refuse_arg_oob": (
        bounds(0, 16, 0, 12, 12, 4, 100), (3, 1, 0, 0), 0,
        (2, 3, 4), (3,), False),
    "refuse_elem_size": (
        bounds(0, 20, 0, 12, 12, 1, 100), (3, 1, 0, 0), 0,
        (2, 3, 4), (3,), False),
    "refuse_index_align": (
        bounds(0, 20, 2, 12, 16, 4, 100), (3, 1, 0, 0), 0,
        (2, 3, 4), (3,), False),
    "refuse_count_bounds": (
        bounds(0, 20, 0, 16392, 16392, 4, 100), (0, 1, 0, 0), 0,
        (0, 0, 0), (2, 4, 4098), False),
    "refuse_instance_nonone": (
        bounds(0, 20, 0, 12, 12, 4, 100), (3, 2, 0, 0), 0,
        (2, 3, 4), (3,), False),
    "refuse_start_instance": (
        bounds(0, 20, 0, 12, 12, 4, 100), (3, 1, 0, 0), 1,
        (2, 3, 4), (3,), False),
    "refuse_neg_base_underflow": (
        bounds(0, 20, 0, 12, 12, 4, 0xFFFFFFFF), (3, 1, 0, 0xFFFFFFFB), 0,
        (2, 0, 0), (3,), False),
    "refuse_pos_base_overflow": (
        bounds(0, 20, 0, 12, 12, 4, 100), (3, 1, 0, 0x7FFFFFFF), 0,
        (0x80000001, 0, 0), (3,), False),
    "refuse_vertex_oob": (
        bounds(0, 20, 0, 12, 12, 4, 3), (3, 1, 0, 0), 0,
        (2, 3, 4), (3,), False),
}

# name: (header anchor, replacement, control case, model flags to drop).
# Each anchor must occur exactly once in indexed_indirect_guard.h, and the
# fragment must apply exactly this replacement; the model flags mirror it.
MUTATIONS = [
    ("arg_align", "(arg_offset & 3) || ", "",
     "refuse_arg_align", {"align": False}),
    ("start_inst", "|| start_instance", "",
     "refuse_start_instance", {"start_inst": False}),
    ("neg_underflow", "(base < 0 && adjusted > idx) || ", "",
     "refuse_neg_base_underflow", {"neg_underflow": False}),
    ("u16_shift", "(idx >> ((at & 2) * 8)) & 65535", "(idx & 65535)",
     "valid_u16_high_low", {"u16_shift": False}),
    ("vertex_oob", "|| adjusted >= vertices", "",
     "refuse_vertex_oob", {"vertex_oob": False}),
]

MUTANT_TARGETS = (
    "startup_indexed_indirect_guard_arg_align_mut",
    "startup_indexed_indirect_guard_start_inst_mut",
    "startup_indexed_indirect_guard_neg_underflow_mut",
    "startup_indexed_indirect_guard_u16_shift_mut",
    "startup_indexed_indirect_guard_vertex_oob_mut",
)

# Built from fragments so no drive-letter or Unix home path literal appears
# in this file.
_USER_PATH = re.compile("".join(
    (r"[A-Za-z]:", r"[/\\]", "Us", "ers", r"[/\\]", "|", "/", "ho", "me", r"/")))


def fixture(case):
    """Build the (bounds, guest_args bytes, guest_indices bytes) for a case."""
    bound, arg_words, start_instance, index_words, _counts, _expected = CASES[case]
    arg_offset = bound[0]
    arg_base = arg_offset & ~3
    guest_args = bytearray(arg_offset + 20)
    struct.pack_into("<4I", guest_args, arg_base, *arg_words)
    struct.pack_into("<I", guest_args, arg_base + 16, start_instance)
    guest_indices = bytearray(bound[4])
    struct.pack_into("<%dI" % len(index_words), guest_indices, 0, *index_words)
    return bound, bytes(guest_args), bytes(guest_indices)


def guard(bound, guest_args, guest_indices, count, *, align=True, start_inst=True,
          neg_underflow=True, u16_shift=True, vertex_oob=True):
    """Transliteration of guard() over uint32 buffers.

    Every early return mirrors the HLSL order, including the short-circuit
    `or` chains: the subtracted bound is only evaluated once the earlier
    term has ruled out the underflow that would wrap it.
    """
    verified = [SENTINEL] * 7
    verified[0] = 0
    (arg_offset, arg_size, index_offset, index_size, index_backing_size,
     index_element_size, vertices, _reserved) = bound
    if (align and (arg_offset & 3)) or arg_size < 20 or arg_offset > u32(arg_size - 20):
        return False, verified
    if index_element_size != 2 and index_element_size != 4:
        return False, verified
    if (index_offset % index_element_size or index_size % index_element_size
            or index_offset > index_backing_size
            or index_size > u32(index_backing_size - index_offset)):
        return False, verified
    args = load4(guest_args, arg_offset)
    args[0] = count
    start_instance = load(guest_args, arg_offset + 16)
    max_indices = index_size // index_element_size
    if (args[0] < 3 or args[0] > 4096 or args[0] % 3 or args[1] != 1
            or (start_inst and start_instance)
            or args[2] > max_indices or args[0] > u32(max_indices - args[2])):
        return False, verified
    base = s32(args[3])
    for i in range(args[0]):
        at = index_offset + (args[2] + i) * index_element_size
        word_at = at & ~3
        if index_backing_size < 4 or word_at > u32(index_backing_size - 4):
            return False, verified
        idx = load(guest_indices, word_at)
        if index_element_size == 2:
            idx = ((idx >> ((at & 2) * 8)) & 0xFFFF) if u16_shift else (idx & 0xFFFF)
        adjusted = u32(idx + args[3])
        if ((neg_underflow and base < 0 and adjusted > idx)
                or (base >= 0 and adjusted < idx)
                or (vertex_oob and adjusted >= vertices)):
            return False, verified
    verified[0] = 1
    verified[1] = args[3]
    verified[2:6] = args
    verified[6] = start_instance
    return True, verified


def expected_words(case, count):
    _bound, arg_words, start_instance, _index_words, _counts, expected = CASES[case]
    if not expected:
        return [0] + [SENTINEL] * 6
    return [1, arg_words[3], count, arg_words[1], arg_words[2], arg_words[3], start_instance]


def fail(message):
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


def main():
    errors = []
    header = HEADER.read_text(encoding="utf-8")
    cpp = CPP.read_text(encoding="utf-8")
    fragment = CMAKE.read_text(encoding="utf-8")
    doc = DOC.read_text(encoding="utf-8")

    # The header keeps the contract the C++ check relies on.
    for needle in ("cbuffer Bounds : register(b0)", "ByteAddressBuffer guest_args : register(t0)",
                   "ByteAddressBuffer guest_indices : register(t1)",
                   "RWByteAddressBuffer verified : register(u0)", "[numthreads(1, 1, 1)]",
                   "void guard()", "verified.Store(0, 0)", "verified.Store3(4, uint3(args.w, args.x, args.y))",
                   "verified.Store3(16, uint3(args.z, args.w, start_instance))",
                   "verified.Store(0, 1)"):
        if needle not in header:
            errors.append(f"indexed_indirect_guard.h lost contract line {needle!r}")

    # The C++ check compiles the guard, dispatches every case, and fails loudly.
    for needle in ('#include "startup_stubs/indexed_indirect_guard.h"',
                   '#include "xmem_test_device.h"', "D3DCompile", '"guard"', '"cs_5_0"',
                   "create_device(warp, unmatched)", "return 77", "WARP device unavailable",
                   "SetComputeRootConstantBufferView", "SetComputeRootShaderResourceView",
                   "SetComputeRootUnorderedAccessView", "Dispatch(1, 1, 1)",
                   "0xDEADBEEF", "16392", "0x0002BEEF", "0xFFFFFFFE", "0xFFFFFFFB",
                   "0x7FFFFFFF", "0x80000001", "{2u, 4u, 4098u}", "FAIL: %s:",
                   "arg_base", "arg_offset & ~3u"):
        if needle not in cpp:
            errors.append(f"tests/startup_indexed_indirect_guard_check.cpp is missing {needle!r}")
    for name in CASES:
        if f'{{"{name}",' not in cpp:
            errors.append(f"tests/startup_indexed_indirect_guard_check.cpp does not dispatch case {name!r}")
    own = Path(__file__).read_text(encoding="utf-8")
    for text, label in ((cpp, "C++ check"), (fragment, "CMake fragment"),
                        (doc, "note"), (own, "meta check")):
        if _USER_PATH.search(text):
            errors.append(f"{label} must have zero personal paths")

    # The fragment registers the binary, both adapters, and all five controls.
    for needle in ("add_executable(startup_indexed_indirect_guard_check",
                   "target_link_libraries(startup_indexed_indirect_guard_check PRIVATE d3d12 dxgi d3dcompiler)",
                   "CMAKE_CONFIGURE_DEPENDS src/startup_stubs/indexed_indirect_guard.h",
                   "startup_indexed_indirect_guard_warp", "startup_indexed_indirect_guard_hardware",
                   "TIMEOUT 60", "SKIP_RETURN_CODE 77"):
        if needle not in fragment:
            errors.append(f"tests/cmake/startup_indexed_indirect_guard.cmake is missing {needle!r}")
    for target in ("startup_indexed_indirect_guard_check",) + MUTANT_TARGETS:
        if f"add_executable({target}" not in fragment:
            errors.append(f"tests/cmake/startup_indexed_indirect_guard.cmake does not define executable {target}")
        if target != "startup_indexed_indirect_guard_check" and "BEFORE PRIVATE" not in fragment:
            errors.append("mutant executables must include their mutated header copy BEFORE src")
    if fragment.count("PROPERTIES WILL_FAIL TRUE") != 5:
        errors.append(f"expected 5 WILL_FAIL TRUE controls, found {fragment.count('PROPERTIES WILL_FAIL TRUE')}")

    # Each mutation is a single anchored edit, wired to its control case.
    for name, anchor, replacement, control, _flags in MUTATIONS:
        if header.count(anchor) != 1:
            errors.append(f"mutation {name}: anchor {anchor!r} occurs {header.count(anchor)} times in indexed_indirect_guard.h, expected exactly once")
        call = f'string(REPLACE "{anchor}" "{replacement}"'
        if call not in fragment:
            errors.append(f"mutation {name}: fragment does not apply string(REPLACE {anchor!r} -> {replacement!r}")
        target = f"startup_indexed_indirect_guard_{name}_mut"
        # The fragment wraps long add_test lines; collapse whitespace first.
        flat = re.sub(r"\s+", " ", fragment)
        if f"add_test(NAME {target} COMMAND {target} warp {control})" not in flat:
            errors.append(f"mutation {name}: fragment does not run control case {control!r} as {target}")

    # The note documents the cases, the controls, and the Windows run.
    for needle in ("indexed_indirect_guard", "valid_u16_high_low", "valid_u32_neg_base",
                   "refuse_arg_align", "refuse_arg_oob", "refuse_elem_size", "refuse_index_align",
                   "refuse_count_bounds", "refuse_instance_nonone", "refuse_start_instance",
                   "refuse_neg_base_underflow", "refuse_pos_base_overflow", "refuse_vertex_oob",
                   "4098", "UINT_MAX", "0xBEEF", "0xFFFFFFFD", "arg_align_mut", "start_inst_mut",
                   "neg_underflow_mut", "u16_shift_mut", "vertex_oob_mut", "Store3", "FXC",
                   "arg_offset & ~3",
                   "ctest --preset dev --no-tests=error -R '^startup_indexed_indirect_guard'"):
        if needle not in doc:
            errors.append(f"docs/experiments/startup-indexed-indirect-guard.md is missing {needle!r}")

    if LIST.read_text(encoding="utf-8").strip() != "tests/startup_indexed_indirect_guard_meta_check.py":
        errors.append("tests/checks/python-linux/startup_indexed_indirect_guard.txt must list exactly this check")

    # Model: every case matches its expectation under the correct function.
    for name, (_bound, _args, _si, _idx, counts, expected) in CASES.items():
        bound, guest_args, guest_indices = fixture(name)
        for count in counts:
            valid, words = guard(bound, guest_args, guest_indices, count)
            if valid != expected or words != expected_words(name, count):
                errors.append(f"model: case {name} (count {count}) returned valid={valid} words={words}, "
                              f"expected valid={expected} words={expected_words(name, count)}")

    # Mutation audit: each mutant must flip exactly its control case.
    killed = 0
    for name, _anchor, _replacement, control, flags in MUTATIONS:
        bound, guest_args, guest_indices = fixture(control)
        _b, _a, _s, _i, counts, expected = CASES[control]
        flipped = False
        for count in counts:
            valid, words = guard(bound, guest_args, guest_indices, count, **flags)
            if valid != expected or words != expected_words(control, count):
                flipped = True
        if not flipped:
            errors.append(f"mutation {name} survived: control case {control} still returns {expected}")
        else:
            killed += 1

    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: startup indexed indirect guard: {len(CASES)} cases, {killed}/{len(MUTATIONS)} mutations killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
