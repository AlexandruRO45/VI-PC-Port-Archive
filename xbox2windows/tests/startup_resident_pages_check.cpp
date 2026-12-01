// Device-free Win32 test for x2w_local::resident_read_write
// (src/startup_stubs/resident_pages.h, Refs #1149).
//
// The function only reads working-set attributes, so no device, no
// graphics API and no title data are needed: each case commits pages with
// VirtualAlloc, touches them so they are resident, optionally re-protects
// one page, and checks the exact range the callers pass (XCRDAPI's
// destination check in src/startup_stubs/xcrdapi.cpp and the xmem copy
// destination in src/xmem_mapped_pages.cpp).
//
// Usage: startup_resident_pages_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero, so
// a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/resident_pages.h"

#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr std::uintptr_t kPage = 0x1000;
constexpr DWORD kLargePages = 520;  // > 512, so the check crosses the QueryWorkingSetEx batch loop.

int g_failures = 0;

// Expect resident_read_write(start, end) to return `expected`; any other
// result is a loud failure naming the case.
void expect(const char* name, std::uintptr_t start, std::uintptr_t end, bool expected)
{
    const bool got = x2w_local::resident_read_write(start, end);
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: resident_read_write(0x%zx, 0x%zx) returned %s, expected %s\n",
                     name, static_cast<std::size_t>(start), static_cast<std::size_t>(end),
                     got ? "true" : "false", expected ? "true" : "false");
        ++g_failures;
    }
}

void* alloc_pages(const char* name, DWORD pages, DWORD protect, DWORD type)
{
    void* base = VirtualAlloc(nullptr, pages * kPage, type, protect);
    if (base == nullptr) {
        std::fprintf(stderr, "FAIL: %s: VirtualAlloc(%lu pages) failed, GetLastError=%lu\n", name,
                     static_cast<unsigned long>(pages), static_cast<unsigned long>(GetLastError()));
        ++g_failures;
    }
    return base;
}

void free_pages(const char* name, void* base)
{
    if (base != nullptr && !VirtualFree(base, 0, MEM_RELEASE)) {
        std::fprintf(stderr, "FAIL: %s: VirtualFree failed, GetLastError=%lu\n", name,
                     static_cast<unsigned long>(GetLastError()));
        ++g_failures;
    }
}

void protect_page(const char* name, std::uintptr_t address, DWORD protect)
{
    DWORD old = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(address), kPage, protect, &old)) {
        std::fprintf(stderr, "FAIL: %s: VirtualProtect(0x%zx, 0x%lx) failed, GetLastError=%lu\n", name,
                     static_cast<std::size_t>(address), static_cast<unsigned long>(protect),
                     static_cast<unsigned long>(GetLastError()));
        ++g_failures;
    }
}

// One byte per page, so every page of the range is faulted in and resident.
void touch(void* base, DWORD pages)
{
    auto* bytes = static_cast<volatile unsigned char*>(base);
    for (DWORD i = 0; i < pages; ++i) bytes[i * kPage] = 0xA5;
}

std::uintptr_t addr(void* base, std::uintptr_t offset)
{
    return reinterpret_cast<std::uintptr_t>(base) + offset;
}

bool valid_rw()
{
    const char* name = "valid_rw";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    expect(name, addr(base, 0), addr(base, 2 * kPage), true);
    free_pages(name, base);
    return true;
}

bool valid_exec_rw()
{
    const char* name = "valid_exec_rw";
    void* base = alloc_pages(name, 2, PAGE_EXECUTE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    expect(name, addr(base, 0), addr(base, 2 * kPage), true);
    free_pages(name, base);
    return true;
}

bool unaligned_span()
{
    const char* name = "unaligned_span";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    // [page0 + 0xFFE, page1 + 4): the start aligns down to page0, so both
    // pages are in range even though neither bound is page-aligned.
    expect(name, addr(base, 0xFFE), addr(base, kPage + 4), true);
    free_pages(name, base);
    return true;
}

bool unaligned_span_first_corrupt()
{
    const char* name = "unaligned_span_first_corrupt";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    protect_page(name, addr(base, 0), PAGE_READONLY);
    expect(name, addr(base, 0xFFE), addr(base, kPage + 4), false);
    free_pages(name, base);
    return true;
}

bool unaligned_span_second_corrupt()
{
    const char* name = "unaligned_span_second_corrupt";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    protect_page(name, addr(base, kPage), PAGE_READONLY);
    expect(name, addr(base, 0xFFE), addr(base, kPage + 4), false);
    free_pages(name, base);
    return true;
}

bool large_valid()
{
    const char* name = "large_valid";
    void* base = alloc_pages(name, kLargePages, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, kLargePages);
    expect(name, addr(base, 0), addr(base, kLargePages * kPage), true);
    free_pages(name, base);
    return true;
}

bool large_last_corrupt()
{
    const char* name = "large_last_corrupt";
    void* base = alloc_pages(name, kLargePages, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, kLargePages);
    // Page 519 sits in the second QueryWorkingSetEx batch (pages 512..519);
    // a single-batch implementation never looks at it.
    protect_page(name, addr(base, 519 * kPage), PAGE_READONLY);
    expect(name, addr(base, 0), addr(base, kLargePages * kPage), false);
    free_pages(name, base);
    return true;
}

bool reserve_refused()
{
    const char* name = "reserve_refused";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE);
    if (base == nullptr) return false;
    expect(name, addr(base, 0), addr(base, 2 * kPage), false);
    free_pages(name, base);
    return true;
}

bool untouched_refused()
{
    const char* name = "untouched_refused";
    // Committed but never touched: no page is in the working set yet, so
    // Valid is clear even though the protection already reads PAGE_READWRITE.
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    expect(name, addr(base, 0), addr(base, 2 * kPage), false);
    free_pages(name, base);
    return true;
}

bool readonly_refused()
{
    const char* name = "readonly_refused";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    protect_page(name, addr(base, 0), PAGE_READONLY);
    protect_page(name, addr(base, kPage), PAGE_READONLY);
    expect(name, addr(base, 0), addr(base, 2 * kPage), false);
    free_pages(name, base);
    return true;
}

bool noaccess_refused()
{
    const char* name = "noaccess_refused";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    protect_page(name, addr(base, 0), PAGE_NOACCESS);
    protect_page(name, addr(base, kPage), PAGE_NOACCESS);
    expect(name, addr(base, 0), addr(base, 2 * kPage), false);
    free_pages(name, base);
    return true;
}

bool guard_refused()
{
    const char* name = "guard_refused";
    void* base = alloc_pages(name, 1, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 1);
    // Re-protecting a resident page keeps it in the working set with
    // PAGE_GUARD in its protection. Never touch it again: that would raise
    // STATUS_GUARD_PAGE_VIOLATION and clear the guard.
    protect_page(name, addr(base, 0), PAGE_READWRITE | PAGE_GUARD);
    expect(name, addr(base, 0), addr(base, kPage), false);
    free_pages(name, base);
    return true;
}

bool mixed_boundary_refused()
{
    const char* name = "mixed_boundary_refused";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    protect_page(name, addr(base, kPage), PAGE_READONLY);
    expect(name, addr(base, 0), addr(base, 2 * kPage), false);
    free_pages(name, base);
    return true;
}

bool empty_range()
{
    const char* name = "empty_range";
    void* base = alloc_pages(name, 1, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 1);
    // start == end: the loop never runs, so the empty range is accepted.
    expect(name, addr(base, 0x800), addr(base, 0x800), true);
    free_pages(name, base);
    return true;
}

bool inverted_range()
{
    const char* name = "inverted_range";
    void* base = alloc_pages(name, 2, PAGE_READWRITE, MEM_RESERVE | MEM_COMMIT);
    if (base == nullptr) return false;
    touch(base, 2);
    // start > end: the loop never runs, so the range is accepted. Callers
    // pass start + bytes, so this is a defensive edge, not a real range.
    expect(name, addr(base, kPage), addr(base, 0), true);
    free_pages(name, base);
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"valid_rw", valid_rw},
    {"valid_exec_rw", valid_exec_rw},
    {"unaligned_span", unaligned_span},
    {"unaligned_span_first_corrupt", unaligned_span_first_corrupt},
    {"unaligned_span_second_corrupt", unaligned_span_second_corrupt},
    {"large_valid", large_valid},
    {"large_last_corrupt", large_last_corrupt},
    {"reserve_refused", reserve_refused},
    {"untouched_refused", untouched_refused},
    {"readonly_refused", readonly_refused},
    {"noaccess_refused", noaccess_refused},
    {"guard_refused", guard_refused},
    {"mixed_boundary_refused", mixed_boundary_refused},
    {"empty_range", empty_range},
    {"inverted_range", inverted_range},
};

}  // namespace

int main(int argc, char** argv)
{
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: startup_resident_pages_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: startup_resident_pages %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: startup_resident_pages: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: startup_resident_pages: %d/%d cases passed\n", ran, ran);
    return 0;
}
