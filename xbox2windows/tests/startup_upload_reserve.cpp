// Source-built control for the upload allocation behind list slot 148 (src/startup_stubs/
// list_upload_pages.h) and the store the console builder makes through it.
//
// The observed stop was a second-chance access violation at XboxBvhBuilder.dll+0x1cef4, the first
// 8-byte store of a loop that fills 32-byte records, with the base pointer register at 0. Slot 148
// had just logged a page that CreateCommittedResource refused, and the arena returned null. This
// fixture runs the same two outcomes without a device or an upload heap: a page maker that hands
// out a page, and one that fails the way a desktop allocation does under memory pressure.
//
// Exit codes: 0 pass, 5 a contract mismatch.

#include "startup_stubs/list_upload_pages.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

std::vector<void*>& fixtures() {
    static std::vector<void*> pages;
    return pages;
}

// The desktop page a real allocation would create, with a synthetic GPU address. Arena::take only
// needs the CPU and GPU bases to share their low bits.
HRESULT fixture_page(ID3D12Device*, UINT64 bytes, x2w_upload::Page& page, x2w_upload::UploadFailure*) {
    void* cpu = VirtualAlloc(nullptr, static_cast<SIZE_T>(bytes), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!cpu) return E_OUTOFMEMORY;
    fixtures().push_back(cpu);
    page.cpu = static_cast<unsigned char*>(cpu);
    page.gpu = 0x00007f0000000000ull;
    page.size = bytes;
    return S_OK;
}

// The failure in the observed run: CreateCommittedResource returned E_OUTOFMEMORY.
HRESULT refused_page(ID3D12Device*, UINT64 bytes, x2w_upload::Page&, x2w_upload::UploadFailure* failure) {
    if (failure) *failure = {"CreateCommittedResource", E_OUTOFMEMORY, bytes};
    return E_OUTOFMEMORY;
}

// The builder's store at the inspected site: the first 8 bytes of each 32-byte record, written
// through the pointer slot 148 returned, once per record. A null allocation or one shorter than
// the records stops it before the first store, which is the fault this fixture guards.
unsigned fill_records(const x2w_upload::Allocation& allocation, unsigned records) {
    if (!allocation.cpu || allocation.bytes < UINT64{records} * 32) return 0;
    for (unsigned i = 0; i < records; ++i)
        *reinterpret_cast<std::uint64_t*>(allocation.cpu + i * 32) = 0xb100000000000000ull + i;
    return records;
}

bool records_held(const x2w_upload::Allocation& allocation, unsigned records) {
    for (unsigned i = 0; i < records; ++i)
        if (*reinterpret_cast<const std::uint64_t*>(allocation.cpu + i * 32) != 0xb100000000000000ull + i) return false;
    return true;
}

const char* check_page_backed(ID3D12Device* device) {
    x2w_upload::Arena arena;
    arena.page_maker = &fixture_page;
    const auto first = arena.allocate(device, 544, 16);
    if (!first.cpu || first.cpu_only) return "page-backed allocation";
    if (first.cpu % 16 || first.bytes != 544 || !first.gpu) return "page-backed allocation shape";
    if (arena.translate(first.cpu, 544) != first.gpu) return "page-backed translation";
    if (arena.translate(first.cpu, 545)) return "short range translated";

    // A valid allocation still fills records: 17 records of 32 bytes in 544 bytes.
    if (fill_records(first, 17) != 17 || !records_held(first, 17)) return "records not filled through a page";

    // A page that cannot cover the request rolls to a new page instead of handing out a short range.
    const auto tail = arena.allocate(device, 65536, 16);
    if (!tail.cpu || tail.cpu == first.cpu || tail.bytes != 65536 || !tail.gpu) return "page rollover";
    if (arena.translate(tail.cpu, tail.bytes) != tail.gpu) return "page rollover translation";
    if (!arena.range(first.cpu, 544).cpu || arena.range(first.cpu, 545).cpu) return "page range";
    return nullptr;
}

const char* check_reserve(ID3D12Device* device) {
    x2w_upload::Arena arena;
    arena.page_maker = &refused_page;
    const unsigned before = x2w_upload::upload_cpu_reserve().slices();
    const auto served = arena.allocate(device, 560, 16);
    if (!served.cpu) return "refused page returned null";
    if (!served.cpu_only || served.gpu || served.resource || served.bytes != 560) return "CPU reserve allocation shape";
    if (x2w_upload::upload_cpu_reserve().slices() != before + 1) return "CPU reserve slice not recorded";
    if (served.cpu % 16) return "CPU reserve alignment";

    // The range is refused, so no desktop binding or copy can use the reserve as an upload page.
    if (arena.translate(served.cpu, 560) || arena.range(served.cpu, 32).cpu) return "CPU reserve range translated";

    // The builder's store lands in writable memory instead of address 0.
    if (fill_records(served, 17) != 17 || !records_held(served, 17)) return "records not filled through the reserve";

    // A second request gets its own zeroed slice, not the first one's bytes.
    const auto next = arena.allocate(device, 32, 256);
    if (!next.cpu || !next.cpu_only || next.cpu % 256 || next.cpu == served.cpu) return "second CPU reserve slice";
    if (*reinterpret_cast<const std::uint64_t*>(next.cpu) != 0) return "CPU reserve slice not zeroed";

    // A request the reserve cannot cover is refused, and the builder's fill writes nothing.
    const auto short_of_reserve = x2w_upload::upload_cpu_reserve().size() + 1;
    const auto refused = arena.allocate(device, short_of_reserve, 16);
    if (refused.cpu) return "oversized CPU reserve request accepted";
    if (fill_records(refused, 17)) return "builder filled records without an allocation";

    // A request shorter than the records stops the fill before the first store.
    const auto tiny = arena.allocate(device, 16, 16);
    if (!tiny.cpu || !tiny.cpu_only) return "tiny CPU reserve request";
    if (fill_records(tiny, 2)) return "builder filled records past a short allocation";
    if (*reinterpret_cast<const std::uint64_t*>(tiny.cpu) != 0) return "short allocation written";

    // A recording that retires stops translating its ranges; a later request gets a new slice.
    arena.reset();
    const auto after_reset = arena.allocate(device, 32, 16);
    if (!after_reset.cpu || after_reset.cpu == next.cpu) return "allocation after reset";
    return nullptr;
}

const char* check_invalid_requests(ID3D12Device* device) {
    x2w_upload::Arena arena;
    arena.page_maker = &refused_page;
    if (arena.allocate(nullptr, 560, 16).cpu) return "null device accepted";
    if (arena.allocate(device, 0, 16).cpu) return "zero size accepted";
    if (arena.allocate(device, 560, 0).cpu) return "zero alignment accepted";
    if (arena.allocate(device, 560, 3).cpu) return "non-power-of-two alignment accepted";
    return nullptr;
}

}  // namespace

int main() {
    // The page maker is replaced in every check, so this pointer is never dereferenced.
    auto* device = reinterpret_cast<ID3D12Device*>(static_cast<std::uintptr_t>(0x10));
    const char* mismatch = check_page_backed(device);
    if (!mismatch) mismatch = check_reserve(device);
    if (!mismatch) mismatch = check_invalid_requests(device);
    for (void* page : fixtures()) VirtualFree(page, 0, MEM_RELEASE);
    if (mismatch) {
        std::fprintf(stderr, "upload reserve contract failed: %s\n", mismatch);
        return 5;
    }
    std::puts("upload reserve contract passed");
    return 0;
}

