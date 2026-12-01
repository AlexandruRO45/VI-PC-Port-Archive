// Experimental (docs/startup-runtime.md, X2W_SHADER_CACHE): one listing of the shader cache's top-level files, so
// that looking up a name that is not there costs no file-system call.
//
// Under Wine, opening a missing name in a cache directory with ~274k entries costs ~155 ms, because the
// case-insensitive lookup reads the whole directory. CacheNameIndex keeps the FNV-1a-64 hash of each
// ASCII-lowercased name in a sorted vector, never the names (8 bytes per name). Windows and Wine match the cache's
// ASCII names case-insensitively, and so does the index. A hash collision can only report a missing name as
// present: the caller then opens it and takes its missing-file path. A listed name is never reported absent.
//
// CacheDirectoryIndex lists one directory once (std::call_once; FindFirstFileExW on "<directory>\*", files only, so
// names in subdirectories are not indexed): at the first lookup(), or on the change feed's thread (watch()). A
// lookup answers present, absent or unknown. unknown means "look on disk": the listing failed (any error, including
// a missing directory), is not made yet (peek()), or the lookup names a directory other than the listed one. An
// empty directory lists empty, through its "." and ".." entries; a directory with no entry at all, such as an empty
// volume root, fails with ERROR_FILE_NOT_FOUND and so uses the disk, as the stand-in did before the index.
//
// Names created after the listing: add() records the caller's own writes, and count_contradiction() counts a write
// that found a file the index had reported absent. Without the change feed, a file that another process creates
// after the listing reads absent until the next process starts. watch() starts the feed: one thread queues
// ReadDirectoryChangesW on the directory (file names, top level), then makes the listing, so that every file created
// after the listing began is in a change record; each created or renamed-to name is added as add() would. peek() with
// fresh set trusts absent only while that feed is reading and was reading before the listing began; a dropped batch
// (ERROR_NOTIFY_ENUM_DIR or an empty completion) or any feed error ends the feed, and fresh lookups are unknown from
// then on. A name created just before its record is read still reads absent until then.
//
// Change marks: the feed also numbers every record (created, removed, renamed or rewritten in place: the feed watches
// last writes and sizes too) whose name starts with a cache key, "<16 hex digits>.". change_mark() taken before a
// look on disk, and key_changed() later, tell whether any <key>.* name may have changed since: true for a record
// numbered from the mark on, and always true when the feed is not reading, was not reading when the listing began,
// or the mark is 0 (change_mark() gives 0 in those states). A record read after the mark for a change made before
// it also answers true, so a caller that marks first never trusts a look that raced a change.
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

// FNV-1a-64 over the folded name's UTF-16 code units, low byte first: the first length units, or up to the NUL.
inline std::uint64_t cache_name_hash(const wchar_t* name, std::size_t length) noexcept
{
    std::uint64_t hash = 1469598103934665603ull;
    for (std::size_t i = 0; i < length; ++i) {
        const auto unit = static_cast<std::uint32_t>(cache_name_fold(name[i])) & 0xffffu;
        hash = (hash ^ (unit & 0xffu)) * 1099511628211ull;
        hash = (hash ^ (unit >> 8)) * 1099511628211ull;
    }
    return hash;
}

inline std::uint64_t cache_name_hash(const wchar_t* name) noexcept
{
    std::size_t length = 0;
    while (name[length]) ++length;
    return cache_name_hash(name, length);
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
#include <unordered_map>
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

// The change records that name a file that now exists: a created file and the new name of a rename.
inline bool cache_feed_adds(DWORD action) noexcept
{
    return action == FILE_ACTION_ADDED || action == FILE_ACTION_RENAMED_NEW_NAME;
}

// What the feed watches: names (create, delete, rename), and last writes and sizes, so that a file rewritten in place
// has a record too.
constexpr DWORD cache_feed_filter = FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_SIZE;

// The key that name starts with: "<16 hex digits>." in either case, else false.
inline bool cache_name_key(const wchar_t* name, std::size_t length, std::uint64_t& key) noexcept
{
    if (length < 17 || name[16] != L'.') return false;
    key = 0;
    for (int i = 0; i < 16; ++i) {
        const wchar_t c = cache_name_fold(name[i]);
        const int digit = c >= L'0' && c <= L'9' ? c - L'0' : c >= L'a' && c <= L'f' ? c - L'a' + 10 : -1;
        if (digit < 0) return false;
        key = key << 4 | static_cast<unsigned>(digit);
    }
    return true;
}

class CacheDirectoryIndex {
public:
    // off: watch() not called. starting: until the first read is queued. reading: fresh lookups may answer absent.
    // failed: the feed could not start or a read failed. dropped: the system dropped a batch. stopped: destroyed.
    enum FeedState : LONG { feed_off, feed_starting, feed_reading, feed_failed, feed_dropped, feed_stopped };

    // feed_bytes is the size of each ReadDirectoryChangesW batch; feed_adds picks the records that add a name, and
    // feed_filter is what the feed watches.
    explicit CacheDirectoryIndex(DWORD feed_bytes = 64 * 1024, bool (*feed_adds)(DWORD) = cache_feed_adds,
                                 DWORD feed_filter = cache_feed_filter) noexcept
        : feed_bytes_(feed_bytes), feed_adds_(feed_adds), feed_filter_(feed_filter)
    {
    }
    CacheDirectoryIndex(const CacheDirectoryIndex&) = delete;
    CacheDirectoryIndex& operator=(const CacheDirectoryIndex&) = delete;
    ~CacheDirectoryIndex() { stop_feed(); }

    // Whether <directory>\<name> exists. The first call lists directory, or waits for the feed thread's listing;
    // *listed_now is set for the one call that made it, so its caller can log the listing.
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
        return answer(name);
    }

    // lookup() without making or waiting for the listing: unknown until it is ready. With fresh, absent also needs
    // the change feed to be reading, and to have been reading when the listing began; otherwise unknown.
    CacheLookup peek(const wchar_t* directory, const wchar_t* name, bool fresh) noexcept
    {
        if (!ready_.load(std::memory_order_acquire) || !same_directory(directory)) return CacheLookup::unknown;
        if (fresh && (!listed_while_reading_ || feed_state() != feed_reading)) return CacheLookup::unknown;
        return answer(name);
    }

    // A file the caller created in the listed directory, after or during the listing.
    void add(const wchar_t* name) noexcept { add_hash(cache_name_hash(name)); }

    // A write found a file that the index had reported absent: another writer created it after the listing.
    void count_contradiction() noexcept { InterlockedIncrement(&contradictions_); }
    LONG contradictions() const noexcept { return contradictions_; }

    // Starts the change feed on directory and waits up to 5 s for its first read to be queued. Its thread then
    // makes the listing (the one lookup() makes) unless a lookup made it first. Later calls do nothing.
    void watch(const wchar_t* directory) noexcept
    {
        if (InterlockedCompareExchange(&feed_state_, feed_starting, feed_off) != feed_off) return;
        try {
            feed_directory_ = directory;
        } catch (...) {
            feed_end(feed_failed, ERROR_NOT_ENOUGH_MEMORY);
            return;
        }
        queued_ = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (queued_) feed_thread_ = CreateThread(nullptr, 0, feed_main, this, 0, nullptr);
        if (!feed_thread_) {
            feed_end(feed_failed, GetLastError());
            return;
        }
        WaitForSingleObject(queued_, 5000);
    }

    // The listing: usable, number of distinct names, time taken, the error that made it unusable (0 when usable),
    // and whether it is finished, usable or not.
    bool ready() const noexcept { return ready_.load(std::memory_order_acquire); }
    std::size_t names() const noexcept { return ready() ? listed_.size() : 0; }
    unsigned long long listing_ms() const noexcept { return listing_ms_.load(std::memory_order_acquire); }
    DWORD listing_error() const noexcept { return listing_error_.load(std::memory_order_acquire); }
    bool listing_finished() const noexcept { return listing_finished_.load(std::memory_order_acquire); }

    // The change feed: its state, the error that ended it, records read, names those records added, whether its
    // listing began after its first read was queued, and lookups that found a name added after the listing (by
    // add() or the feed).
    LONG feed_state() const noexcept { return InterlockedCompareExchange(const_cast<volatile LONG*>(&feed_state_), 0, 0); }
    DWORD feed_error() const noexcept { return feed_error_.load(std::memory_order_acquire); }
    LONG64 feed_records() const noexcept { return read64(feed_records_); }
    LONG64 feed_added() const noexcept { return read64(feed_added_); }
    bool listed_while_reading() const noexcept { return ready() && listed_while_reading_; }
    LONG64 later_present() const noexcept { return read64(later_present_); }

    // A mark for key_changed(), taken before a look on disk; 0 while fresh lookups would be unknown.
    std::uint64_t change_mark() const noexcept
    {
        if (!fresh_ready()) return 0;
        SharedLock guard(lock_);
        return key_records_ + 1;
    }

    // Whether any <key>.* name may have changed since mark (see the comment at the top).
    bool key_changed(std::uint64_t key, std::uint64_t mark) const noexcept
    {
        if (!mark || !fresh_ready()) return true;
        SharedLock guard(lock_);
        const auto found = key_changes_.find(key);
        return found != key_changes_.end() && found->second >= mark;
    }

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

    static LONG64 read64(const volatile LONG64& value) noexcept
    {
        return InterlockedCompareExchange64(const_cast<volatile LONG64*>(&value), 0, 0);
    }

    bool fresh_ready() const noexcept
    {
        return ready_.load(std::memory_order_acquire) && listed_while_reading_ && feed_state() == feed_reading;
    }

    CacheLookup answer(const wchar_t* name) noexcept
    {
        if (listed_.contains(name)) return CacheLookup::present;
        SharedLock guard(lock_);
        if (!written_.count(cache_name_hash(name))) return CacheLookup::absent;
        InterlockedIncrement64(&later_present_);
        return CacheLookup::present;
    }

    void note_key_change(std::uint64_t key) noexcept
    {
        ExclusiveLock guard(lock_);
        const std::uint64_t number = ++key_records_;
        try {
            key_changes_[key] = number;
        } catch (...) {
            // Out of memory: the feed can no longer say which keys changed.
            feed_end(feed_failed, ERROR_NOT_ENOUGH_MEMORY);
        }
    }

    void add_hash(std::uint64_t hash) noexcept
    {
        try {
            ExclusiveLock guard(lock_);
            written_.insert(hash);
        } catch (...) {
            // The name keeps its listed answer.
        }
    }

    bool same_directory(const wchar_t* directory) const noexcept
    {
        std::size_t i = 0;
        for (; directory[i]; ++i)
            if (i == directory_.size() || cache_name_fold(directory[i]) != directory_[i]) return false;
        return i == directory_.size();
    }

    void list(const wchar_t* directory) noexcept
    {
        listed_while_reading_ = feed_state() == feed_reading;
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
        listing_finished_.store(true, std::memory_order_release);
    }

    // The feed ends once: a failure or a dropped batch keeps the first reason, and stop_feed() marks it stopped.
    void feed_end(LONG state, DWORD error) noexcept
    {
        for (LONG now = feed_state(); now == feed_starting || now == feed_reading; now = feed_state()) {
            if (InterlockedCompareExchange(&feed_state_, state, now) == now) {
                feed_error_.store(error, std::memory_order_release);
                break;
            }
        }
        if (queued_) SetEvent(queued_);
    }

    static DWORD WINAPI feed_main(void* self)
    {
        static_cast<CacheDirectoryIndex*>(self)->feed();
        return 0;
    }

    bool queue_read(HANDLE directory, HANDLE event, void* buffer, OVERLAPPED& overlapped) noexcept
    {
        overlapped = {};
        overlapped.hEvent = event;
        ResetEvent(event);
        return !stopping_.load(std::memory_order_acquire) &&
               ReadDirectoryChangesW(directory, buffer, feed_bytes_, FALSE, feed_filter_, nullptr,
                                     &overlapped, nullptr);
    }

    void feed() noexcept
    {
        const HANDLE directory = CreateFileW(feed_directory_.c_str(), FILE_LIST_DIRECTORY,
                                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                             OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED, nullptr);
        DWORD error = directory == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
        const HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!event && !error) error = GetLastError();
        // ReadDirectoryChangesW needs a DWORD-aligned buffer; VirtualAlloc gives a page.
        void* const buffer = feed_bytes_ ? VirtualAlloc(nullptr, feed_bytes_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                                         : nullptr;
        if (!buffer && !error) error = feed_bytes_ ? GetLastError() : ERROR_INVALID_PARAMETER;
        OVERLAPPED overlapped{};
        bool reading = false;
        if (error) {
            feed_end(feed_failed, error);
        } else {
            feed_handle_.store(directory, std::memory_order_release);
            reading = queue_read(directory, event, buffer, overlapped);
            if (reading) InterlockedCompareExchange(&feed_state_, feed_reading, feed_starting);
            else feed_end(feed_failed, GetLastError());
        }
        SetEvent(queued_);
        // From here on, a file created in the directory is in a change record, so the listing misses none.
        try {
            std::call_once(once_, [&] { list(feed_directory_.c_str()); });
        } catch (...) {
            // Lookups stay unknown.
        }
        while (reading) {
            DWORD got = 0;
            if (!GetOverlappedResult(directory, &overlapped, &got, TRUE)) {
                const DWORD failure = GetLastError();
                feed_end(failure == ERROR_NOTIFY_ENUM_DIR ? feed_dropped : feed_failed, failure);
                break;
            }
            if (!got) {
                feed_end(feed_dropped, ERROR_NOTIFY_ENUM_DIR);
                break;
            }
            for (DWORD at = 0; at + sizeof(FILE_NOTIFY_INFORMATION) <= got;) {
                const auto* info = reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(static_cast<unsigned char*>(buffer) + at);
                InterlockedIncrement64(&feed_records_);
                const std::size_t length = info->FileNameLength / sizeof(WCHAR);
                if (feed_adds_(info->Action)) {
                    add_hash(cache_name_hash(info->FileName, length));
                    InterlockedIncrement64(&feed_added_);
                }
                std::uint64_t key = 0;
                if (cache_name_key(info->FileName, length, key)) note_key_change(key);
                if (!info->NextEntryOffset) break;
                at += info->NextEntryOffset;
            }
            reading = queue_read(directory, event, buffer, overlapped);
            if (!reading) feed_end(feed_failed, stopping_.load(std::memory_order_acquire) ? ERROR_OPERATION_ABORTED : GetLastError());
        }
        {
            // stop_feed() cancels through feed_handle_ under the shared lock, never on a closed handle.
            ExclusiveLock guard(feed_handle_lock_);
            feed_handle_.store(INVALID_HANDLE_VALUE, std::memory_order_release);
        }
        if (directory != INVALID_HANDLE_VALUE) {
            CancelIoEx(directory, nullptr);
            CloseHandle(directory);
        }
        if (event) CloseHandle(event);
        if (buffer) VirtualFree(buffer, 0, MEM_RELEASE);
    }

    // The stand-in never destroys its index; a test does, and this ends the feed thread first.
    void stop_feed() noexcept
    {
        if (!feed_thread_) {
            if (queued_) CloseHandle(queued_);
            return;
        }
        stopping_.store(true, std::memory_order_release);
        do {
            SharedLock guard(feed_handle_lock_);
            const HANDLE directory = feed_handle_.load(std::memory_order_acquire);
            if (directory != INVALID_HANDLE_VALUE) CancelIoEx(directory, nullptr);
        } while (WaitForSingleObject(feed_thread_, 100) == WAIT_TIMEOUT);
        CloseHandle(feed_thread_);
        CloseHandle(queued_);
        InterlockedExchange(&feed_state_, feed_stopped);
    }

    std::once_flag once_;
    std::atomic<bool> ready_{false}, listing_finished_{false};
    std::atomic<unsigned long long> listing_ms_{0};
    std::atomic<DWORD> listing_error_{0};
    std::wstring directory_;  // folded
    CacheNameIndex listed_;
    bool listed_while_reading_ = false;  // written by list() before ready_
    mutable SRWLOCK lock_ = SRWLOCK_INIT;  // leaf lock for written_; never held across I/O
    std::unordered_set<std::uint64_t> written_;
    std::uint64_t key_records_ = 0;                            // under lock_: records that named a key, numbered from 1
    std::unordered_map<std::uint64_t, std::uint64_t> key_changes_;  // under lock_: key -> number of its latest record
    volatile LONG contradictions_ = 0;

    const DWORD feed_bytes_;
    bool (*const feed_adds_)(DWORD);
    const DWORD feed_filter_;
    std::wstring feed_directory_;  // as given to watch()
    HANDLE feed_thread_ = nullptr, queued_ = nullptr;
    std::atomic<HANDLE> feed_handle_{INVALID_HANDLE_VALUE};
    SRWLOCK feed_handle_lock_ = SRWLOCK_INIT;  // leaf lock: the feed thread clears feed_handle_ under it
    std::atomic<bool> stopping_{false};
    volatile LONG feed_state_ = feed_off;
    std::atomic<DWORD> feed_error_{0};
    volatile LONG64 feed_records_ = 0, feed_added_ = 0, later_present_ = 0;
};

}  // namespace x2w_startup
#endif
