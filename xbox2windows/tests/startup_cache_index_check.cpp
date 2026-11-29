// Checks src/startup_stubs/cache_index.h without a device. prepare_native_mesh57 asks the index before it opens
// <variant>.mesh57-state, and opens the file only for present or unknown. The cache directory holds 2000 other
// cache files, names that look like profiles, a subdirectory and a directory with a profile's name.
//   (a) 515 lookups of missing profiles probe the disk 0 times;  (b) present profiles, any ASCII case, are read;
//   (c) one listing of the top-level files only;                 (d) other directories and subdirectories: unknown;
//   (e) add() and the contradiction counter;                     (f) an empty directory lists empty, a missing one
//   is unknown;  (g) concurrent first lookups list once and agree;  (h) the name hash and the sorted set.
// --mutate per-call probes the disk for every name, as the stand-in did before the index; it must fail (a) only.
// --measure <dir> lists <dir> once and opens one missing name there, timing both; it changes nothing.
#include "startup_stubs/cache_index.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using x2w_startup::CacheLookup;
using Clock = std::chrono::steady_clock;

bool per_call = false;
int failures = 0;

void fail(const char* part, const std::string& what)
{
    std::printf("FAIL: (%s) %s\n", part, what.c_str());
    ++failures;
}

unsigned long long key(unsigned long long seed)
{
    return (seed + 1) * 0x9e3779b97f4a7c15ull;
}

// The name cache_lookup(L"", variant, L".mesh57-state") asks for.
std::wstring profile(unsigned long long variant)
{
    wchar_t name[64];
    std::swprintf(name, 64, L"%016llx.mesh57-state", variant);
    return name;
}

void write(const fs::path& path, const std::string& bytes)
{
    std::ofstream(path, std::ios::binary) << bytes;
}

// What prepare_native_mesh57 does: skip the open when the index says absent, else open the file.
bool load(x2w_startup::CacheDirectoryIndex& index, const fs::path& directory, const std::wstring& name,
          std::string& bytes, unsigned& probes)
{
    if (!per_call && index.lookup(directory.c_str(), name.c_str()) == CacheLookup::absent) return false;
    ++probes;
    std::ifstream file(directory / name, std::ios::binary);
    if (!file) return false;
    bytes.assign(std::istreambuf_iterator<char>(file), {});
    return true;
}

const char* text(CacheLookup lookup)
{
    return lookup == CacheLookup::absent ? "absent" : lookup == CacheLookup::present ? "present" : "unknown";
}

void expect(const char* part, x2w_startup::CacheDirectoryIndex& index, const fs::path& directory,
            const std::wstring& name, CacheLookup expected)
{
    const auto got = index.lookup(directory.c_str(), name.c_str());
    if (got != expected) {
        char narrow[96];
        std::snprintf(narrow, sizeof(narrow), "%ls", name.c_str());
        fail(part, std::string(narrow) + " is " + text(got) + ", expected " + text(expected));
    }
}

int measure(const fs::path& directory)
{
    x2w_startup::CacheDirectoryIndex index;
    const auto missing = profile(0xfedcba9876543210ull);
    auto start = Clock::now();
    const auto first = index.lookup(directory.c_str(), missing.c_str());
    const double listing = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    start = Clock::now();
    const auto second = index.lookup(directory.c_str(), missing.c_str());
    const double lookup = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    start = Clock::now();
    const bool opened = static_cast<bool>(std::ifstream(directory / missing, std::ios::binary));
    const double open = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::printf("measure: listing %zu names (error %lu, own timer %llu ms): first lookup %s in %.1f ms, second %s in "
                "%.3f ms; one missing-name open %s in %.1f ms\n", index.names(),
                static_cast<unsigned long>(index.listing_error()), index.listing_ms(), text(first), listing,
                text(second), lookup, opened ? "opened" : "failed", open);
    return 0;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--measure") == 0) return measure(argv[2]);
    if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "per-call") == 0) {
        per_call = true;
    } else if (argc != 1) {
        return 2;
    }
    // Windows recycles process IDs; never reuse an old directory.
    const auto prefix = "cache-index-" + std::to_string(GetCurrentProcessId()) + "-";
    fs::path cache;
    for (unsigned attempt = 0;; ++attempt) {
        cache = fs::current_path() / (prefix + std::to_string(attempt));
        if (fs::create_directory(cache)) break;
    }
    // 2000 other cache files, as cache_path names them.
    const wchar_t* const others[]{L"req_%016llx.c67", L"%016llx.txt", L"%016llx.cs.cso", L"req_%016llx.ia"};
    for (unsigned i = 0; i < 2000; ++i) {
        wchar_t name[64];
        std::swprintf(name, 64, others[i % 4], key(i));
        write(cache / name, "x");
    }
    // Names that look like profiles but are none a lookup below asks for: a short variant, a non-hex name and a
    // profile name with another extension. A directory with a profile's name, and a profile in a subdirectory.
    const auto as_directory = key(7000), other_extension = key(7001), nested = key(7002);
    write(cache / L"0123456789abcde.mesh57-state", "short");
    write(cache / L"zz.mesh57-state", "not hex");
    write(cache / (profile(other_extension) + L".tmp"), "tmp");
    fs::create_directory(cache / profile(as_directory));
    fs::create_directory(cache / L"sub");
    write(cache / L"sub" / profile(nested), "nested");
    // Two reviewed profiles: one as cache_path spells it, one with upper-case hex and extension on disk.
    const auto lower = key(8000), upper = key(8001);
    write(cache / profile(lower), "profile lower");
    wchar_t upper_name[64];
    std::swprintf(upper_name, 64, L"%016llX.MESH57-STATE", upper);
    write(cache / upper_name, "profile upper");
    const std::size_t files = 2000 + 3 + 2;

    x2w_startup::CacheDirectoryIndex index;
    std::string bytes;
    unsigned probes = 0;
    for (unsigned i = 0; i < 512; ++i)
        if (load(index, cache, profile(key(9000 + i)), bytes, probes)) fail("a", "loaded a missing profile");
    for (const auto variant : {as_directory, other_extension, nested})
        if (load(index, cache, profile(variant), bytes, probes)) fail("a", "loaded a decoy");
    if (probes) fail("a", std::to_string(probes) + " disk probes for 515 lookups of missing profiles, expected 0");
    std::printf("(a) 515 lookups of missing profiles: %u disk probes\n", probes);

    probes = 0;
    if (!load(index, cache, profile(lower), bytes, probes) || bytes != "profile lower")
        fail("b", "lower-case profile not read");
    if (!load(index, cache, profile(upper), bytes, probes) || bytes != "profile upper")
        fail("b", "upper-case profile not read through its lower-case name");
    expect("b", index, cache, L"ZZ.MESH57-STATE", CacheLookup::present);
    expect("b", index, cache, L"0123456789ABCDE.mesh57-state", CacheLookup::present);
    std::printf("(b) 2 present profiles: %u disk probes, both read\n", probes);

    if (!index.ready() || index.names() != files || index.listing_error())
        fail("c", "listing ready " + std::to_string(index.ready()) + ", " + std::to_string(index.names()) +
                      " names (expected " + std::to_string(files) + "), error " + std::to_string(index.listing_error()));
    expect("c", index, cache, L"sub", CacheLookup::absent);
    std::printf("(c) one listing: %zu names in %llu ms\n", index.names(), index.listing_ms());

    expect("d", index, cache / L"sub", profile(nested), CacheLookup::unknown);
    expect("d", index, cache / L"missing", profile(lower), CacheLookup::unknown);
    expect("d", index, fs::path(cache.wstring() + L"X"), profile(lower), CacheLookup::unknown);
    auto upper_directory = cache.wstring();
    for (auto& c : upper_directory) c = static_cast<wchar_t>(std::towupper(c));
    expect("d", index, fs::path(upper_directory), profile(lower), CacheLookup::present);

    const auto late = key(8002);
    write(cache / profile(late), "profile late");
    expect("e", index, cache, profile(late), CacheLookup::absent);
    index.add(profile(late).c_str());
    expect("e", index, cache, profile(late), CacheLookup::present);
    expect("e", index, cache, profile(key(8003)), CacheLookup::absent);
    index.count_contradiction();
    index.count_contradiction();
    if (index.contradictions() != 2) fail("e", std::to_string(index.contradictions()) + " contradictions, expected 2");

    const auto empty = cache / L"empty";
    fs::create_directory(empty);
    x2w_startup::CacheDirectoryIndex empty_index;
    expect("f", empty_index, empty, profile(lower), CacheLookup::absent);
    if (!empty_index.ready() || empty_index.names()) fail("f", "the empty directory's listing is not ready and empty");
    x2w_startup::CacheDirectoryIndex missing_index;
    expect("f", missing_index, cache / L"missing", profile(lower), CacheLookup::unknown);
    if (missing_index.ready() || !missing_index.listing_error())
        fail("f", "a missing directory gave a usable listing");
    std::printf("(f) missing directory: listing error %lu, lookups unknown\n",
                static_cast<unsigned long>(missing_index.listing_error()));

    x2w_startup::CacheDirectoryIndex shared;
    std::atomic<int> wrong{0}, listed{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            for (unsigned i = 0; i < 256; ++i) {
                const bool present = (i + t) % 16 == 0;
                bool listed_now = false;
                const auto got = shared.lookup(cache.c_str(), profile(present ? lower : key(20000 + 256 * t + i)).c_str(),
                                               &listed_now);
                listed += listed_now;
                if (got != (present ? CacheLookup::present : CacheLookup::absent)) ++wrong;
            }
        });
    for (auto& thread : threads) thread.join();
    if (wrong || listed != 1) fail("g", std::to_string(wrong.load()) + " wrong answers, " + std::to_string(listed.load()) +
                                            " calls reported the listing");

    if (x2w_startup::cache_name_hash(L"Req_ABCDEF.C67") != x2w_startup::cache_name_hash(L"req_abcdef.c67") ||
        x2w_startup::cache_name_hash(L"req_abcdef.c67") == x2w_startup::cache_name_hash(L"req_abcdeg.c67") ||
        x2w_startup::cache_name_hash(L"ab") == x2w_startup::cache_name_hash(L"ba"))
        fail("h", "name hash folds the wrong characters or ignores order");
    x2w_startup::CacheNameIndex names;
    for (const auto* name : {L"b.txt", L"A.TXT", L"a.txt", L"c.txt"}) names.add(name);
    names.seal();
    if (names.size() != 3 || !names.contains(L"a.txt") || !names.contains(L"B.TXT") || names.contains(L"d.txt"))
        fail("h", "sorted name set gives the wrong answers (" + std::to_string(names.size()) + " names)");

    std::printf("startup_cache_index_check: %d failed\n", failures);
    if (!failures) fs::remove_all(cache);
    return failures ? 1 : 0;
}
