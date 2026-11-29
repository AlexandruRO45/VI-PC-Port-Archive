// Experimental (docs/startup-runtime.md, X2W_SHADER_CACHE): one listing of the shader cache's top-level files, so
// that looking up a name that is not there costs no file-system call.
//
// Under Wine, opening a missing name in a cache directory with ~274k entries costs ~155 ms, because the
// case-insensitive lookup reads the whole directory. CacheNameIndex keeps the FNV-1a-64 hash of each
// ASCII-lowercased name in a sorted vector, never the names (8 bytes per name). Windows and Wine match the cache's
// ASCII names case-insensitively, and so does the index. A hash collision can only report a missing name as
// present: the caller then opens it and takes its missing-file path. A listed name is never reported absent.
//
// CacheDirectoryIndex lists one directory once, at its first lookup (std::call_once; FindFirstFileExW on
// "<directory>\*", files only, so names in subdirectories are not indexed). A lookup answers present, absent or
// unknown. unknown means "look on disk": the listing failed (any error, including a missing directory), or the
// lookup names a directory other than the listed one. An empty directory lists empty, through its "." and ".."
// entries; a directory with no entry at all, such as an empty volume root, fails with ERROR_FILE_NOT_FOUND and so
// uses the disk, as the stand-in did before the index. A file that another process creates after the listing reads
// absent until the next process starts. add() records the caller's own writes, and count_contradiction() counts a
// write that found a file the index had reported absent.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace x2w_startup {

inline wchar_t cache_name_fold(wchar_t c) noexcept
{
    return c >= L'A' && c <= L'Z' ? static_cast<wchar_t>(c - L'A' + L'a') : c;
}

// FNV-1a-64 over the folded name's UTF-16 code units, low byte first.
inline std::uint64_t cache_name_hash(const wchar_t* name) noexcept
{
    std::uint64_t hash = 1469598103934665603ull;
    for (; *name; ++name) {
        const auto unit = static_cast<std::uint32_t>(cache_name_fold(*name)) & 0xffffu;
        hash = (hash ^ (unit & 0xffu)) * 1099511628211ull;
        hash = (hash ^ (unit >> 8)) * 1099511628211ull;
    }
    return hash;
}

// add() every name, then seal() once; contains() and size() answer for the sealed set.
class CacheNameIndex {
public:
    void add(const wchar_t* name) { hashes_.push_back(cache_name_hash(name)); }
    void seal()
    {
        std::sort(hashes_.begin(), hashes_.end());
        hashes_.erase(std::unique(hashes_.begin(), hashes_.end()), hashes_.end());
    }
    bool contains(const wchar_t* name) const noexcept
    {
        return std::binary_search(hashes_.begin(), hashes_.end(), cache_name_hash(name));
    }
    std::size_t size() const noexcept { return hashes_.size(); }
    void clear() noexcept { hashes_.clear(); hashes_.shrink_to_fit(); }

private:
    std::vector<std::uint64_t> hashes_;
};

}  // namespace x2w_startup

#ifdef _WIN32
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_set>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace x2w_startup {

enum class CacheLookup : unsigned char { absent, present, unknown };

class CacheDirectoryIndex {
public:
    CacheDirectoryIndex() = default;
    CacheDirectoryIndex(const CacheDirectoryIndex&) = delete;
    CacheDirectoryIndex& operator=(const CacheDirectoryIndex&) = delete;

    // Whether <directory>\<name> exists. The first call lists directory; *listed_now is set for that one call, so
    // its caller can log the listing.
    CacheLookup lookup(const wchar_t* directory, const wchar_t* name, bool* listed_now = nullptr) noexcept
    {
        if (listed_now) *listed_now = false;
        try {
            std::call_once(once_, [&] {
                list(directory);
                if (listed_now) *listed_now = true;
            });
        } catch (...) {
            return CacheLookup::unknown;
        }
        if (!ready_.load(std::memory_order_acquire) || !same_directory(directory)) return CacheLookup::unknown;
        if (listed_.contains(name)) return CacheLookup::present;
        SharedLock guard(lock_);
        return written_.count(cache_name_hash(name)) ? CacheLookup::present : CacheLookup::absent;
    }

    // A file the caller created in the listed directory, after or during the listing.
    void add(const wchar_t* name) noexcept
    {
        try {
            ExclusiveLock guard(lock_);
            written_.insert(cache_name_hash(name));
        } catch (...) {
            // The name keeps its listed answer.
        }
    }

    // A write found a file that the index had reported absent: another writer created it after the listing.
    void count_contradiction() noexcept { InterlockedIncrement(&contradictions_); }
    LONG contradictions() const noexcept { return contradictions_; }

    // The listing, once lookup() has made it: usable, number of distinct names, time taken, and the error that
    // made it unusable (0 when usable).
    bool ready() const noexcept { return ready_.load(std::memory_order_acquire); }
    std::size_t names() const noexcept { return ready() ? listed_.size() : 0; }
    unsigned long long listing_ms() const noexcept { return listing_ms_.load(std::memory_order_acquire); }
    DWORD listing_error() const noexcept { return listing_error_.load(std::memory_order_acquire); }

private:
    struct SharedLock {
        explicit SharedLock(SRWLOCK& lock) : lock(lock) { AcquireSRWLockShared(&lock); }
        ~SharedLock() { ReleaseSRWLockShared(&lock); }
        SRWLOCK& lock;
    };
    struct ExclusiveLock {
        explicit ExclusiveLock(SRWLOCK& lock) : lock(lock) { AcquireSRWLockExclusive(&lock); }
        ~ExclusiveLock() { ReleaseSRWLockExclusive(&lock); }
        SRWLOCK& lock;
    };

    bool same_directory(const wchar_t* directory) const noexcept
    {
        std::size_t i = 0;
        for (; directory[i]; ++i)
            if (i == directory_.size() || cache_name_fold(directory[i]) != directory_[i]) return false;
        return i == directory_.size();
    }

    void list(const wchar_t* directory) noexcept
    {
        LARGE_INTEGER start{}, end{}, frequency{};
        QueryPerformanceCounter(&start);
        DWORD error = ERROR_SUCCESS;
        try {
            directory_ = directory;
            for (auto& c : directory_) c = cache_name_fold(c);
            const std::wstring mask = std::wstring(directory) + L"\\*";
            WIN32_FIND_DATAW found;
            const HANDLE find = FindFirstFileExW(mask.c_str(), FindExInfoBasic, &found, FindExSearchNameMatch, nullptr,
                                                 FIND_FIRST_EX_LARGE_FETCH);
            if (find == INVALID_HANDLE_VALUE) {
                // Every failure leaves the index unusable, ERROR_FILE_NOT_FOUND (no entry at all, not even "." or
                // "..", as in an empty volume root) included: its lookups use the disk.
                error = GetLastError();
            } else {
                try {
                    do {
                        if (!(found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) listed_.add(found.cFileName);
                    } while (FindNextFileW(find, &found));
                    error = GetLastError();
                    if (error == ERROR_NO_MORE_FILES) error = ERROR_SUCCESS;
                } catch (...) {
                    error = ERROR_NOT_ENOUGH_MEMORY;
                }
                FindClose(find);
            }
            if (error == ERROR_SUCCESS) listed_.seal();
        } catch (...) {
            error = ERROR_NOT_ENOUGH_MEMORY;
        }
        if (error != ERROR_SUCCESS) listed_.clear();
        QueryPerformanceCounter(&end);
        QueryPerformanceFrequency(&frequency);
        listing_ms_.store(static_cast<unsigned long long>((end.QuadPart - start.QuadPart) * 1000 / frequency.QuadPart),
                          std::memory_order_release);
        listing_error_.store(error, std::memory_order_release);
        ready_.store(error == ERROR_SUCCESS, std::memory_order_release);
    }

    std::once_flag once_;
    std::atomic<bool> ready_{false};
    std::atomic<unsigned long long> listing_ms_{0};
    std::atomic<DWORD> listing_error_{0};
    std::wstring directory_;  // folded
    CacheNameIndex listed_;
    mutable SRWLOCK lock_ = SRWLOCK_INIT;  // leaf lock for written_; never held across I/O
    std::unordered_set<std::uint64_t> written_;
    volatile LONG contradictions_ = 0;
};

}  // namespace x2w_startup
#endif
