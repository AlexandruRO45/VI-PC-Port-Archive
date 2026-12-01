// Checks src/startup_stubs/cache_index.h without a device. prepare_native_mesh57 asks the index before it opens
// <variant>.mesh57-state, and opens the file only for present or unknown. The cache directory holds 2000 other
// cache files, names that look like profiles, a subdirectory and a directory with a profile's name.
//   (a) 515 lookups of missing profiles probe the disk 0 times;  (b) present profiles, any ASCII case, are read;
//   (c) one listing of the top-level files only;                 (d) other directories and subdirectories: unknown;
//   (e) add() and the contradiction counter;                     (f) an empty directory lists empty, a missing one
//   is unknown;  (g) concurrent first lookups list once and agree;  (h) the name hash and the sorted set.
// The change feed (watch() and peek(), which the draw and Dispatch probes use; fresh = a translator-written name):
//   (i) peek() never lists: unknown until a listing exists;
//   (j) with the feed reading, the feed thread lists, and a file that another process creates, or renames into
//       place, after the listing reads absent before and present after (fresh and plain); one written in this
//       process too;
//   (k) without the feed, such a file stays absent for plain lookups and fresh lookups are unknown;
//   (l) a feed started after the listing leaves fresh lookups unknown;
//   (m) a dropped batch (a batch buffer smaller than one record) ends the feed: fresh lookups are unknown;
//   (n) a feed on a missing directory fails, and its lookups are unknown; destroying a watching index ends its thread.
// Change marks (the compute manifest retry, load_compute_translation, repeats an unchanged miss without I/O):
//   (o) a key whose file another process creates, rewrites in place or renames into place after the mark reads
//       changed; a change to another key or to a name that is no key leaves a key unchanged; a later mark resets it;
//   (p) with no feed, or after a dropped batch, the mark is 0 and every key reads changed;
//   (q) the retry loop: 50 retries of an absent manifest look on disk once; a manifest another process publishes
//       later is picked up, with one more look on disk.
// --mutate per-call probes the disk for every name, as the stand-in did before the index; it must fail (a) only.
// --mutate no-added drops created-file records (j: the created file never reads present); --mutate no-rename drops
// renamed-to records (j: the renamed file never reads present); --mutate listing-only answers fresh lookups from the
// listing and own writes alone (k, l and m: absent instead of unknown); --mutate ignore-changes lets a retry trust its
// mark whatever changed (q: the late manifest is never picked up); --mutate names-only watches names but not writes
// (o: the file rewritten in place never reads changed). Each must fail only those parts.
// --child-create <path>, --child-rename <temporary> <path> and --child-rewrite <path> are the other process of (j),
// (k), (o) and (q).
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
enum class Mutation { none, no_added, no_rename, listing_only, ignore_changes, names_only } mutation = Mutation::none;
int failures = 0;

// The feed's record filter: cache_feed_adds, or a mutated one that drops created files or renamed-to names.
bool feed_adds(DWORD action)
{
    if (mutation == Mutation::no_added && action == FILE_ACTION_ADDED) return false;
    if (mutation == Mutation::no_rename && action == FILE_ACTION_RENAMED_NEW_NAME) return false;
    return x2w_startup::cache_feed_adds(action);
}

// What the feeds of (o) and (q) watch; --mutate names-only leaves out writes.
DWORD feed_filter()
{
    return mutation == Mutation::names_only ? FILE_NOTIFY_CHANGE_FILE_NAME : x2w_startup::cache_feed_filter;
}

// A fresh lookup as cache_absent makes it; --mutate listing-only ignores the feed.
CacheLookup fresh(x2w_startup::CacheDirectoryIndex& index, const fs::path& directory, const std::wstring& name)
{
    return index.peek(directory.c_str(), name.c_str(), mutation != Mutation::listing_only);
}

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

void expect_peek(const char* part, CacheLookup got, const std::wstring& name, const char* how, CacheLookup expected)
{
    if (got == expected) return;
    char narrow[96];
    std::snprintf(narrow, sizeof(narrow), "%ls", name.c_str());
    fail(part, std::string(how) + " " + narrow + " is " + text(got) + ", expected " + text(expected));
}

// Runs this program as another process with arguments, and waits for it.
bool run_child(const std::wstring& arguments)
{
    wchar_t self[MAX_PATH];
    if (!GetModuleFileNameW(nullptr, self, MAX_PATH)) return false;
    std::wstring line = L"\"" + std::wstring(self) + L"\" " + arguments;
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &process))
        return false;
    WaitForSingleObject(process.hProcess, 30000);
    DWORD code = 1;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return code == 0;
}

int child_create(const wchar_t* path)
{
    const HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return 3;
    DWORD done = 0;
    const bool ok = WriteFile(file, "child", 5, &done, nullptr) && done == 5;
    CloseHandle(file);
    return ok ? 0 : 4;
}

int child_rename(const wchar_t* temporary, const wchar_t* path)
{
    if (child_create(temporary)) return 5;
    return MoveFileExW(temporary, path, 0) ? 0 : 6;
}

// Writes over the start of an existing file: no name changes, only its last write.
int child_rewrite(const wchar_t* path)
{
    const HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return 7;
    DWORD done = 0;
    const bool ok = WriteFile(file, "REWRITE", 7, &done, nullptr) && done == 7;
    CloseHandle(file);
    return ok ? 0 : 8;
}

// Polls until the lookup answers expected, for up to 5 s (the feed thread reads change records asynchronously).
CacheLookup settle(x2w_startup::CacheDirectoryIndex& index, const fs::path& directory, const std::wstring& name,
                   bool fresh_lookup, CacheLookup expected)
{
    CacheLookup got = CacheLookup::unknown;
    for (int i = 0; i < 250; ++i) {
        got = fresh_lookup ? fresh(index, directory, name) : index.peek(directory.c_str(), name.c_str(), false);
        if (got == expected) break;
        Sleep(20);
    }
    return got;
}

bool wait_listing(const x2w_startup::CacheDirectoryIndex& index)
{
    for (int i = 0; i < 500 && !index.listing_finished(); ++i) Sleep(20);
    return index.listing_finished();
}

std::wstring key_file(unsigned long long key, const wchar_t* extension)
{
    wchar_t name[64];
    std::swprintf(name, 64, L"%016llx%s", key, extension);
    return name;
}

// Polls until key reads changed since mark, for up to 5 s.
bool settle_changed(const x2w_startup::CacheDirectoryIndex& index, unsigned long long key, std::uint64_t mark)
{
    for (int i = 0; i < 250; ++i) {
        if (index.key_changed(key, mark)) return true;
        Sleep(20);
    }
    return false;
}

// Parts (o) to (q), in their own directory under cache.
void check_marks(const fs::path& cache)
{
    const fs::path dir = cache / L"marks";
    fs::create_directory(dir);
    const auto created = key(40000), rewritten = key(40001), renamed = key(40002), untouched = key(40003), other = key(40004);
    write(dir / key_file(rewritten, L".txt"), "manifest 1");
    {
        x2w_startup::CacheDirectoryIndex index(64 * 1024, feed_adds, feed_filter());
        index.watch(dir.c_str());
        if (!wait_listing(index)) fail("o", "the feed thread made no listing in 10 s");
        const auto mark = index.change_mark();
        if (!mark) fail("o", "no change mark while the feed reads");
        if (index.key_changed(created, mark)) fail("o", "a key nothing touched reads changed");
        if (!run_child(L"--child-create \"" + (dir / key_file(created, L".txt")).wstring() + L"\""))
            fail("o", "the other process could not create its file");
        else if (!settle_changed(index, created, mark)) fail("o", "a file another process created never read changed");
        if (!run_child(L"--child-rewrite \"" + (dir / key_file(rewritten, L".txt")).wstring() + L"\""))
            fail("o", "the other process could not rewrite its file");
        else if (!settle_changed(index, rewritten, mark)) fail("o", "a file another process rewrote in place never read changed");
        if (!run_child(L"--child-rename \"" + (dir / L"mark.tmp").wstring() + L"\" \"" + (dir / key_file(renamed, L".cs.hlsl")).wstring() + L"\""))
            fail("o", "the other process could not rename its file");
        else if (!settle_changed(index, renamed, mark)) fail("o", "a file another process renamed into place never read changed");
        write(dir / key_file(other, L".fail"), "other key");
        write(dir / L"revision.txt", "no key");
        Sleep(300);
        if (index.key_changed(untouched, mark)) fail("o", "a change to another key or to a name that is no key flagged a key");
        const auto later = index.change_mark();
        if (index.key_changed(created, later)) fail("o", "a mark taken after the change still reads changed");
        std::printf("(o) marks: %lld records, mark %llu then %llu\n", static_cast<long long>(index.feed_records()),
                    static_cast<unsigned long long>(mark), static_cast<unsigned long long>(later));
    }
    {
        x2w_startup::CacheDirectoryIndex index;
        index.lookup(dir.c_str(), L"x");
        if (index.change_mark() || !index.key_changed(untouched, 1)) fail("p", "without a feed a mark is given or a key reads unchanged");
        x2w_startup::CacheDirectoryIndex dropping(16, feed_adds, feed_filter());
        dropping.watch(dir.c_str());
        wait_listing(dropping);
        const auto mark = dropping.change_mark();
        if (!mark || dropping.key_changed(untouched, mark)) fail("p", "no usable mark before the dropped batch");
        write(dir / key_file(other, L".txt"), "drop");
        for (int i = 0; i < 250 && dropping.feed_state() == x2w_startup::CacheDirectoryIndex::feed_reading; ++i) Sleep(20);
        if (dropping.change_mark() || !dropping.key_changed(untouched, mark))
            fail("p", "after a dropped batch a mark is given or a key reads unchanged");
    }
    {
        x2w_startup::CacheDirectoryIndex index(64 * 1024, feed_adds, feed_filter());
        index.watch(dir.c_str());
        wait_listing(index);
        const auto late = key(40010);
        unsigned disk = 0, skipped = 0;
        std::uint64_t manifest_mark = 0;
        bool found = false;
        // load_compute_translation's retry: repeat an unchanged miss, else mark, then look on disk.
        const auto retry = [&] {
            if (manifest_mark && (mutation == Mutation::ignore_changes || !index.key_changed(late, manifest_mark))) {
                ++skipped;
                return;
            }
            const auto mark = index.change_mark();
            ++disk;
            if (fs::exists(dir / key_file(late, L".txt"))) {
                found = true;
                manifest_mark = 0;
            } else {
                manifest_mark = mark;
            }
        };
        for (int i = 0; i < 50; ++i) retry();
        if (disk != 1 || skipped != 49)
            fail("q", "50 retries of an unchanged absent manifest: " + std::to_string(disk) + " on disk, " +
                          std::to_string(skipped) + " without I/O");
        if (!run_child(L"--child-create \"" + (dir / key_file(late, L".txt")).wstring() + L"\""))
            fail("q", "the other process could not publish its manifest");
        for (int i = 0; i < 250 && !found; ++i) {
            retry();
            Sleep(20);
        }
        if (!found) fail("q", "a manifest published after the miss was never picked up");
        else if (disk != 2) fail("q", "the late manifest took " + std::to_string(disk) + " looks on disk, expected 2");
        std::printf("(q) retry loop: %u looks on disk, %u retries without I/O, late manifest %s\n", disk, skipped,
                    found ? "picked up" : "missed");
    }
}

// Parts (i) to (n), in their own directory under cache.
void check_feed(const fs::path& cache)
{
    const fs::path dir = cache / L"feed";
    fs::create_directory(dir);
    for (unsigned i = 0; i < 64; ++i) write(dir / profile(key(30000 + i)), "x");
    const auto listed = profile(key(30000)), missing = profile(key(31000));

    {
        x2w_startup::CacheDirectoryIndex index;
        expect_peek("i", index.peek(dir.c_str(), listed.c_str(), false), listed, "plain peek before any listing",
                    CacheLookup::unknown);
        expect_peek("i", fresh(index, dir, listed), listed, "fresh peek before any listing", CacheLookup::unknown);
        if (index.listing_finished() || index.ready()) fail("i", "peek() made a listing");
    }

    {
        x2w_startup::CacheDirectoryIndex index(64 * 1024, feed_adds);
        index.watch(dir.c_str());
        if (!wait_listing(index)) fail("j", "the feed thread made no listing in 10 s");
        if (index.feed_state() != x2w_startup::CacheDirectoryIndex::feed_reading || !index.listed_while_reading())
            fail("j", "feed state " + std::to_string(index.feed_state()) + ", listed while reading " +
                          std::to_string(index.listed_while_reading()) + ", error " + std::to_string(index.feed_error()));
        if (index.names() != 64) fail("j", std::to_string(index.names()) + " names listed, expected 64");
        expect_peek("j", fresh(index, dir, listed), listed, "fresh", CacheLookup::present);
        expect_peek("j", fresh(index, dir, missing), missing, "fresh", CacheLookup::absent);

        const auto created = profile(key(31001)), renamed = profile(key(31002)), own = profile(key(31003));
        expect_peek("j", fresh(index, dir, created), created, "fresh, before the other process creates it,", CacheLookup::absent);
        if (!run_child(L"--child-create \"" + (dir / created).wstring() + L"\""))
            fail("j", "the other process could not create its file");
        else if (settle(index, dir, created, true, CacheLookup::present) != CacheLookup::present)
            fail("j", "a file created by another process after the listing never read present (fresh)");
        else expect_peek("j", index.peek(dir.c_str(), created.c_str(), false), created, "plain", CacheLookup::present);

        expect_peek("j", fresh(index, dir, renamed), renamed, "fresh, before the other process renames it,", CacheLookup::absent);
        if (!run_child(L"--child-rename \"" + (dir / L"rename.tmp").wstring() + L"\" \"" + (dir / renamed).wstring() + L"\""))
            fail("j", "the other process could not rename its file");
        else if (settle(index, dir, renamed, true, CacheLookup::present) != CacheLookup::present)
            fail("j", "a file renamed into place by another process after the listing never read present (fresh)");

        write(dir / own, "own");
        if (settle(index, dir, own, true, CacheLookup::present) != CacheLookup::present)
            fail("j", "a file this process wrote after the listing never read present (fresh)");
        expect_peek("j", fresh(index, dir, missing), missing, "fresh, after the writes,", CacheLookup::absent);
        std::printf("(j) feed %ld: %lld records, %lld names added, %lld lookups of names added after the listing\n",
                    index.feed_state(), static_cast<long long>(index.feed_records()),
                    static_cast<long long>(index.feed_added()), static_cast<long long>(index.later_present()));
    }

    {
        x2w_startup::CacheDirectoryIndex index(64 * 1024, feed_adds);
        index.lookup(dir.c_str(), listed.c_str());
        const auto late = profile(key(31004));
        if (!run_child(L"--child-create \"" + (dir / late).wstring() + L"\"")) fail("k", "the other process could not create its file");
        Sleep(200);
        expect_peek("k", index.peek(dir.c_str(), late.c_str(), false), late, "plain, without a feed,", CacheLookup::absent);
        expect_peek("k", fresh(index, dir, late), late, "fresh, without a feed,", CacheLookup::unknown);
        expect_peek("k", fresh(index, dir, missing), missing, "fresh, without a feed,", CacheLookup::unknown);

        // (l) The same index, now with a feed: its listing began before the feed read, so fresh stays unknown.
        index.watch(dir.c_str());
        if (index.feed_state() != x2w_startup::CacheDirectoryIndex::feed_reading || index.listed_while_reading())
            fail("l", "feed state " + std::to_string(index.feed_state()) + ", listed while reading " +
                          std::to_string(index.listed_while_reading()));
        expect_peek("l", fresh(index, dir, missing), missing, "fresh, feed started after the listing,", CacheLookup::unknown);
        expect_peek("l", index.peek(dir.c_str(), missing.c_str(), false), missing, "plain", CacheLookup::absent);
    }

    {
        // 16 bytes hold no record with a name of more than one character: the system drops the batch.
        x2w_startup::CacheDirectoryIndex index(16, feed_adds);
        index.watch(dir.c_str());
        if (!wait_listing(index)) fail("m", "the feed thread made no listing in 10 s");
        expect_peek("m", fresh(index, dir, missing), missing, "fresh, before the dropped batch,", CacheLookup::absent);
        write(dir / profile(key(31005)), "dropped");
        for (int i = 0; i < 250 && index.feed_state() == x2w_startup::CacheDirectoryIndex::feed_reading; ++i) Sleep(20);
        if (index.feed_state() != x2w_startup::CacheDirectoryIndex::feed_dropped)
            fail("m", "feed state " + std::to_string(index.feed_state()) + " after an overflowing batch, error " +
                          std::to_string(index.feed_error()) + ", expected dropped");
        expect_peek("m", fresh(index, dir, missing), missing, "fresh, after the dropped batch,", CacheLookup::unknown);
        expect_peek("m", index.peek(dir.c_str(), missing.c_str(), false), missing, "plain, after the dropped batch,",
                    CacheLookup::absent);
        std::printf("(m) feed %ld, error %lu\n", index.feed_state(), static_cast<unsigned long>(index.feed_error()));
    }

    {
        const auto gone = cache / L"no-such-directory";
        const auto start = Clock::now();
        {
            x2w_startup::CacheDirectoryIndex index(64 * 1024, feed_adds);
            index.watch(gone.c_str());
            wait_listing(index);
            if (index.feed_state() != x2w_startup::CacheDirectoryIndex::feed_failed || !index.feed_error())
                fail("n", "a feed on a missing directory is in state " + std::to_string(index.feed_state()));
            expect_peek("n", fresh(index, gone, missing), missing, "fresh, missing directory,", CacheLookup::unknown);
            expect_peek("n", index.peek(gone.c_str(), missing.c_str(), false), missing, "plain, missing directory,",
                        CacheLookup::unknown);
            x2w_startup::CacheDirectoryIndex reading;
            reading.watch(dir.c_str());
            wait_listing(reading);
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (ms > 10000) fail("n", "destroying two watching indexes took " + std::to_string(ms) + " ms");
        std::printf("(n) missing directory and teardown: %.0f ms\n", ms);
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--measure") == 0) return measure(argv[2]);
    if (argc == 3 && std::strcmp(argv[1], "--child-create") == 0) return child_create(fs::path(argv[2]).c_str());
    if (argc == 3 && std::strcmp(argv[1], "--child-rewrite") == 0) return child_rewrite(fs::path(argv[2]).c_str());
    if (argc == 4 && std::strcmp(argv[1], "--child-rename") == 0)
        return child_rename(fs::path(argv[2]).c_str(), fs::path(argv[3]).c_str());
    if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "per-call") == 0) {
        per_call = true;
    } else if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "no-added") == 0) {
        mutation = Mutation::no_added;
    } else if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "no-rename") == 0) {
        mutation = Mutation::no_rename;
    } else if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "listing-only") == 0) {
        mutation = Mutation::listing_only;
    } else if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "ignore-changes") == 0) {
        mutation = Mutation::ignore_changes;
    } else if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 && std::strcmp(argv[2], "names-only") == 0) {
        mutation = Mutation::names_only;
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

    check_feed(cache);
    check_marks(cache);

    std::printf("startup_cache_index_check: %d failed\n", failures);
    if (!failures) fs::remove_all(cache);
    return failures ? 1 : 0;
}
