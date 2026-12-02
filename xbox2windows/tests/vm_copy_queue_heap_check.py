"""SectionPage heaps in tests/vm_copy_queue_check.cpp open from a mapped address (#2234).

OpenExistingHeapFromFileMapping can leave the section committed after the
process exits (#2234). SectionPage::init therefore opens each 64 KiB section
heap with ID3D12Device3::OpenExistingHeapFromAddress on the mapped CPU view
(`canonical`), mirroring #2393 / 7092683a in tests/vm_translation_check.cpp
(SectionBuffer::open). The view is mapped FILE_MAP_ALL_ACCESS, the placed
staging buffer keeps D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER, and the
destructor still releases staging, then the heap, before it unmaps the view
and closes the section. The section handle stays alive because
SectionWindow::init remaps it with MapViewOfFile3.

No-arg mode (Linux CI) audits the source text: the SectionPage contract
(map access, open call and its argument, open-before-place order, teardown
order, cross-adapter flag, error returns, section creation and its reuse by
SectionWindow), the note, and that all four CTest families built from this
binary (vm_copy_queue_*, vm_page_provenance_*, vm_raw_srv_*, vm_raw_uav_*)
are still registered in CMakeLists.txt and dispatched by main(). It then
runs a mutation audit: each targeted source mutation must be killed with
its exact expected error message. D3D12 execution itself runs on Windows:
ctest --preset dev --no-tests=error -R '^vm_(copy_queue|page_provenance|raw_srv|raw_uav)_(warp|hardware)$' -V
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "tests" / "vm_copy_queue_check.cpp"
CMAKE = ROOT / "CMakeLists.txt"
DOC = ROOT / "docs" / "experiments" / "vm-copy-queue-address-heap.md"

MAP_CALL = "MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, tile_bytes)"
OPEN_CALL = "device->OpenExistingHeapFromAddress(canonical, IID_PPV_ARGS(&heap))"
SECTION_CREATE = "CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,"

FAMILIES = ("vm_copy_queue_", "vm_page_provenance_", "vm_raw_srv_", "vm_raw_uav_")
FAMILY_MODES = {
    "vm_copy_queue_": ('"warp"', '"hardware"'),
    "vm_page_provenance_": ('"provenance_warp"', '"provenance_hardware"'),
    "vm_raw_srv_": ('"raw_srv_warp"', '"raw_srv_hardware"'),
    "vm_raw_uav_": ('"raw_uav_warp"', '"raw_uav_hardware"'),
}


def section_page(text):
    """The SectionPage struct body, from its opening line to its closing brace."""
    start = text.find("struct SectionPage {")
    if start < 0:
        return ""
    end = text.find("\n};", start)
    if end < 0:
        return ""
    return text[start:end]


def check_source(text, cmake_text):
    """All contract violations in `text`, as exact error messages."""
    errors = []
    page = section_page(text)
    if not page:
        return ["SectionPage struct not found in tests/vm_copy_queue_check.cpp"]
    init = page[page.find("HRESULT init(ID3D12Device3* device)"):]
    if "HRESULT init(ID3D12Device3* device)" not in page:
        return ["SectionPage::init(ID3D12Device3*) not found"]
    destructor = page[:page.find("HRESULT init(ID3D12Device3* device)")]

    if MAP_CALL not in init:
        errors.append("SectionPage must map the section with FILE_MAP_ALL_ACCESS")
    if "FILE_MAP_WRITE" in init:
        errors.append("SectionPage still maps with FILE_MAP_WRITE, expected FILE_MAP_ALL_ACCESS")
    # Count calls, not the #2234 comment in SectionPage::init, which names
    # the old call to explain why it is gone.
    file_mapping_calls = text.count("OpenExistingHeapFromFileMapping(")
    if file_mapping_calls:
        errors.append(
            f"tests/vm_copy_queue_check.cpp still calls OpenExistingHeapFromFileMapping "
            f"({file_mapping_calls} time(s))")
    if OPEN_CALL not in init:
        errors.append(
            "SectionPage must open the heap with "
            "OpenExistingHeapFromAddress(canonical, IID_PPV_ARGS(&heap))")
    if text.count("OpenExistingHeapFromAddress(") != 1:
        errors.append("expected exactly one OpenExistingHeapFromAddress call in "
                      "tests/vm_copy_queue_check.cpp")
    if "OpenExistingHeapFromFileMapping can leave the section committed after exit (#2234)" not in init:
        errors.append("SectionPage::init must cite #2234 for opening the heap from the mapped view")
    if not (init.find("MapViewOfFile(section,") < init.find("OpenExistingHeapFromAddress") <
            init.find("CreatePlacedResource")):
        errors.append("SectionPage::init must map the view, then open the heap, then place the staging buffer")
    if SECTION_CREATE not in init:
        errors.append("SectionPage must create the section PAGE_READWRITE")
    if "if (!section) return HRESULT_FROM_WIN32(GetLastError());" not in init:
        errors.append("SectionPage::init must return HRESULT_FROM_WIN32(GetLastError()) when section is null")
    if "if (!canonical) return HRESULT_FROM_WIN32(GetLastError());" not in init:
        errors.append("SectionPage::init must return HRESULT_FROM_WIN32(GetLastError()) when canonical is null")
    if "if (FAILED(result)) return result;" not in init:
        errors.append("SectionPage::init must return the OpenExistingHeapFromAddress result on failure")
    if "desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;" not in init:
        errors.append("SectionPage staging buffer must keep D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER")
    if "constexpr UINT64 tile_bytes = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES;" not in text:
        errors.append("tile_bytes must stay D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES (64 KiB)")
    if ("MapViewOfFile3(page->section, process, address, 0, tile_bytes, MEM_REPLACE_PLACEHOLDER,"
            not in text):
        errors.append("SectionWindow must still remap page->section with MapViewOfFile3")

    teardown = ("staging.Reset();", "heap.Reset();",
                "if (canonical) UnmapViewOfFile(canonical);", "if (section) CloseHandle(section);")
    positions = [destructor.find(step) for step in teardown]
    missing = [step for step, position in zip(teardown, positions) if position < 0]
    if missing:
        # Name the order the missing step breaks, so a dropped release is
        # killed with the same message as a reordered one.
        if "heap.Reset();" in missing:
            errors.append("destructor must release the heap before unmapping the view")
        elif "staging.Reset();" in missing:
            errors.append("destructor must release staging before the heap")
        else:
            errors.append("destructor must unmap the view before closing the section")
    elif positions != sorted(positions):
        if positions[0] > positions[1]:
            errors.append("destructor must release staging before the heap")
        elif positions[1] > positions[2]:
            errors.append("destructor must release the heap before unmapping the view")
        else:
            errors.append("destructor must unmap the view before closing the section")

    for family in FAMILIES:
        registration = (f"add_test(NAME {family}${{adapter}} "
                        f"COMMAND vm_copy_queue_check ")
        if registration not in cmake_text:
            errors.append(f"CTest family {family}* missing from CMakeLists.txt")
        for mode in FAMILY_MODES[family]:
            if mode not in text:
                errors.append(f"main() no longer dispatches {family} mode {mode}")
    return errors


# name: (old text, new text, expected error substring). Each old text must
# occur exactly once in the source, so the mutant is a single targeted edit.
MUTATIONS = [
    ("map-write-only",
     "FILE_MAP_ALL_ACCESS", "FILE_MAP_WRITE", "FILE_MAP_ALL_ACCESS"),
    ("open-from-file-mapping",
     OPEN_CALL,
     "device->OpenExistingHeapFromFileMapping(section, IID_PPV_ARGS(&heap))",
     "OpenExistingHeapFromFileMapping"),
    ("open-from-section-handle",
     "OpenExistingHeapFromAddress(canonical,", "OpenExistingHeapFromAddress(section,",
     "OpenExistingHeapFromAddress(canonical"),
    ("heap-before-staging",
     "staging.Reset();\n        heap.Reset();", "heap.Reset();\n        staging.Reset();",
     "staging before the heap"),
    ("heap-not-released-before-unmap",
     "        heap.Reset();\n", "", "release the heap before unmapping"),
    ("drop-cross-adapter",
     "desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER;",
     "desc.Flags = D3D12_RESOURCE_FLAG_NONE;", "ALLOW_CROSS_ADAPTER"),
    ("drop-canonical-null-check",
     "        if (!canonical) return HRESULT_FROM_WIN32(GetLastError());\n", "",
     "when canonical is null"),
    ("section-read-only",
     "PAGE_READWRITE, 0,", "PAGE_READONLY, 0,", "PAGE_READWRITE"),
]


def audit():
    """Contract + note + mutation audit on the real source; 0 on success."""
    source = CPP.read_text(encoding="utf-8")
    cmake_text = CMAKE.read_text(encoding="utf-8")
    errors = check_source(source, cmake_text)
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    if not DOC.exists():
        print(f"FAIL: {DOC} missing", file=sys.stderr)
        return 1
    note = DOC.read_text(encoding="utf-8")
    for needle in ("OpenExistingHeapFromAddress", "#2234",
                   "^vm_(copy_queue|page_provenance|raw_srv|raw_uav)_(warp|hardware)$"):
        if needle not in note:
            print(f"FAIL: note {DOC.name} must mention {needle}", file=sys.stderr)
            return 1
    killed = 0
    for name, old, new, expected in MUTATIONS:
        if source.count(old) != 1:
            print(f"FAIL: mutation {name}: {old!r} occurs {source.count(old)} times, expected 1",
                  file=sys.stderr)
            return 1
        mutant_errors = check_source(source.replace(old, new), cmake_text)
        if not any(expected in error for error in mutant_errors):
            print(f"FAIL: mutation {name} survived (expected error containing {expected!r}, "
                  f"got {mutant_errors})", file=sys.stderr)
            return 1
        killed += 1
        print(f"mutation {name}: killed by {expected!r}")
    print(f"vm_copy_queue heap contract: {len(MUTATIONS)} checks passed; "
          f"mutation audit: {killed}/{len(MUTATIONS)} killed")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 1:
        print("usage: vm_copy_queue_heap_check.py", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(audit())
