// Experimental (docs/startup-runtime.md): writes shader-cache request parts on one background thread.
//
// A mesh pipeline creation publishes its request (several parts, each a probe, a temporary file and a rename) before
// it can answer. A title that creates thousands of mesh pipelines then waits on that file work, one creation at a
// time. The publisher takes a copy of a request's parts and returns; its thread writes them.
//
// - The parts of one request are written in the order given, and requests in the order queued.
// - A key is queued once per process. A repeated enqueue of it returns true without copying anything. A request that
//   could not be queued (out of memory) or written forgets its key, so a later enqueue of it is accepted again.
// - The queued bytes are bounded. A request that would pass the bound is dropped and counted.
// - stop() ends the thread and joins it (the destructor calls it).
// - drain() is for module unload: it writes what is still queued on the calling thread, with its own writer (one that
//   takes no lock a terminated thread may hold), and only once the writer thread has ended. While the thread still
//   runs (an executable's static destructors) it waits for the thread instead. Queued requests live in an atomic
//   singly-linked list of immutable nodes, so even if ExitProcess terminated the writer thread while it held lock_,
//   drain() still walks and writes every unwritten request without acquiring lock_.
#pragma once

#include <windows.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace x2w_startup {

struct RequestPublisherTestAccess;

class RequestPublisher {
public:
    // Writes one part; returns false when the part could not be written.
    using Write = bool (*)(void* context, std::uint64_t key, const wchar_t* extension, const void* data, std::size_t bytes);

    struct Part {
        const wchar_t* extension;
        const void* data;
        std::size_t bytes;
    };

    struct Stats {
        long long queued = 0;    // requests accepted
        long long repeated = 0;  // enqueues of a key already accepted
        long long written = 0;   // requests whose parts were all written
        long long failed = 0;    // requests with a part that could not be written
        long long dropped = 0;   // requests over the byte bound
        std::size_t pending = 0, pending_bytes = 0, high_water_bytes = 0;
    };

    RequestPublisher(Write write, void* context, std::size_t byte_limit, bool start_thread = true) noexcept
        : write_(write), context_(context), byte_limit_(byte_limit), start_thread_(start_thread)
    {
    }
    RequestPublisher(const RequestPublisher&) = delete;
    RequestPublisher& operator=(const RequestPublisher&) = delete;
    ~RequestPublisher()
    {
        stop();
        Node* cur = head_.load(std::memory_order_relaxed);
        Node* next = cur->next.load(std::memory_order_relaxed);
        if (cur != &sentinel_) delete cur;
        while (next) {
            Node* after = next->next.load(std::memory_order_relaxed);
            delete next;
            next = after;
        }
    }

    // Copies the parts and queues them as one request. False when the request was dropped (or out of memory).
    bool enqueue(std::uint64_t key, const Part* parts, std::size_t count)
    {
        std::size_t bytes = 0;
        for (std::size_t i = 0; i < count; ++i) bytes += parts[i].bytes;
        AcquireSRWLockExclusive(&lock_);
        if (seen_.count(key)) {
            ++stats_.repeated;
            ReleaseSRWLockExclusive(&lock_);
            return true;
        }
        if (stopping_ || bytes > byte_limit_ || stats_.pending_bytes > byte_limit_ - bytes) {
            ++stats_.dropped;
            ReleaseSRWLockExclusive(&lock_);
            return false;
        }
        try {
            auto node = std::make_unique<Node>();
            node->key = key;
            node->bytes = bytes;
            node->parts.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                const auto* begin = static_cast<const unsigned char*>(parts[i].data);
                node->parts.push_back({parts[i].extension, std::vector<unsigned char>(begin, begin + parts[i].bytes)});
            }
            seen_.insert(key);
            Node* raw = node.release();
            tail_->next.store(raw, std::memory_order_release);
            tail_ = raw;
        } catch (...) {
            // The key may already be recorded when queuing the copy fails: forget it, so a retry is accepted.
            seen_.erase(key);
            ++stats_.dropped;
            ReleaseSRWLockExclusive(&lock_);
            return false;
        }
        ++stats_.queued;
        ++stats_.pending;
        stats_.pending_bytes += bytes;
        if (stats_.pending_bytes > stats_.high_water_bytes) stats_.high_water_bytes = stats_.pending_bytes;
        const bool start = start_thread_ && !thread_started_;
        thread_started_ = thread_started_ || start;
        // No thread could be started: the queuing thread writes, as before the publisher.
        while (inline_writes_ && !queue_empty()) write_front(write_);
        ReleaseSRWLockExclusive(&lock_);
        if (start) start_thread();
        WakeConditionVariable(&work_);
        return true;
    }

    // Waits until every queued request is written or timeout_ms passes; true when the queue is empty.
    // Acquiring lock_ is bounded by the same deadline so a live writer holding lock_ cannot block past timeout_ms.
    bool flush(DWORD timeout_ms)
    {
        const ULONGLONG deadline = GetTickCount64() + timeout_ms;
        if (!try_acquire_lock_until(deadline)) return false;
        while (!queue_empty()) {
            const ULONGLONG now = GetTickCount64();
            if (now >= deadline || !thread_running()) break;
            SleepConditionVariableSRW(&idle_, &lock_, static_cast<DWORD>(deadline - now), 0);
        }
        const bool empty = queue_empty();
        ReleaseSRWLockExclusive(&lock_);
        return empty;
    }

    // Ends the writer thread after the request it is writing, and joins it. What is still queued stays queued.
    void stop()
    {
        AcquireSRWLockExclusive(&lock_);
        stopping_ = true;
        const HANDLE thread = thread_.load(std::memory_order_acquire);
        ReleaseSRWLockExclusive(&lock_);
        WakeAllConditionVariable(&work_);
        if (thread && thread_alive(thread)) WaitForSingleObject(thread, INFINITE);
    }

    // Ordinary drain (explicit unload or tests while other threads may still be alive). While the writer thread runs,
    // waits for it (bounded by timeout_ms). Otherwise acquires lock_ without blocking and drains queued requests on
    // the calling thread; returns 0 if lock_ is held by another live caller. Never traverses unlocked.
    std::size_t drain(DWORD timeout_ms, Write write = nullptr)
    {
        const HANDLE thread = thread_.load(std::memory_order_acquire);
        if (thread && thread_alive(thread)) {
            flush(timeout_ms);
            return 0;
        }
        if (!TryAcquireSRWLockExclusive(&lock_)) return 0;
        const ULONGLONG deadline = GetTickCount64() + timeout_ms;
        const Write target = write ? write : write_;
        std::size_t done = 0;
        while (!queue_empty() && GetTickCount64() < deadline) {
            write_front(target);
            ++done;
        }
        ReleaseSRWLockExclusive(&lock_);
        return done;
    }

    // Process-termination drain (DLL_PROCESS_DETACH with lpReserved != nullptr, after ExitProcess has told every other
    // thread in the process to end). First waits, within timeout_ms, for the writer thread to have ended, so no
    // producer or consumer can mutate or free nodes; returns 0 if it has not. Uses the locked path when lock_ is free; if a terminated thread left lock_ held, walks the immutable node list
    // atomically without taking lock_, mutating stats_/seen_, or freeing nodes.
    std::size_t drain_at_process_exit(DWORD timeout_ms, Write write = nullptr)
    {
        const ULONGLONG deadline = GetTickCount64() + timeout_ms;
        const HANDLE thread = thread_.load(std::memory_order_acquire);
        // ExitProcess ends the other threads asynchronously: the writer's handle can still read as alive here, and a
        // writer that has not run yet ends only once it is scheduled. An ended writer never wakes a flush, so wait for
        // the thread itself to end, then write what it left queued.
        if (thread && WaitForSingleObject(thread, timeout_ms) != WAIT_OBJECT_0) return 0;
        const Write target = write ? write : write_;
        std::size_t done = 0;
        if (TryAcquireSRWLockExclusive(&lock_)) {
            while (!queue_empty() && GetTickCount64() < deadline) {
                write_front(target);
                ++done;
            }
            ReleaseSRWLockExclusive(&lock_);
            return done;
        }
        Node* cursor = head_.load(std::memory_order_acquire);
        while (cursor && GetTickCount64() < deadline) {
            Node* node = cursor->next.load(std::memory_order_acquire);
            if (!node) break;
            if (!node->written.load(std::memory_order_acquire)) {
                bool complete = true;
                for (const auto& part : node->parts) {
                    if (!target(context_, node->key, part.extension.c_str(), part.data.data(), part.data.size())) {
                        complete = false;
                        break;
                    }
                }
                if (complete) node->written.store(true, std::memory_order_release);
                ++done;
            }
            cursor = node;
        }
        return done;
    }

    Stats stats() const
    {
        AcquireSRWLockShared(&lock_);
        const Stats copy = stats_;
        ReleaseSRWLockShared(&lock_);
        return copy;
    }

private:
    friend struct RequestPublisherTestAccess;

    struct OwnedPart {
        std::wstring extension;
        std::vector<unsigned char> data;
    };
    struct Node {
        std::uint64_t key = 0;
        std::size_t bytes = 0;
        std::vector<OwnedPart> parts;
        std::atomic<Node*> next{nullptr};
        std::atomic<bool> written{false};
    };

    static bool thread_alive(HANDLE thread) { return WaitForSingleObject(thread, 0) == WAIT_TIMEOUT; }

    bool try_acquire_lock_until(ULONGLONG deadline) noexcept
    {
        while (!TryAcquireSRWLockExclusive(&lock_)) {
            if (GetTickCount64() >= deadline) return false;
            Sleep(1);
        }
        return true;
    }

    bool queue_empty() const noexcept
    {
        return head_.load(std::memory_order_acquire)->next.load(std::memory_order_acquire) == nullptr;
    }

    // With lock_ held: the writer thread exists and has not ended.
    bool thread_running() const
    {
        const HANDLE thread = thread_.load(std::memory_order_acquire);
        return thread && thread_alive(thread);
    }

    // Writes the front request with `write` and advances head_. Called with lock_ held exclusive; releases it while
    // writing when unlock (only the writer thread advances head_ while it runs, so the front node stays valid).
    void write_front(Write write, bool unlock = false)
    {
        Node* prev = head_.load(std::memory_order_relaxed);
        Node* node = prev->next.load(std::memory_order_acquire);
        if (unlock) ReleaseSRWLockExclusive(&lock_);
        bool complete = node->written.load(std::memory_order_acquire);
        if (!complete) {
            complete = true;
            for (const auto& part : node->parts)
                if (!write(context_, node->key, part.extension.c_str(), part.data.data(), part.data.size())) {
                    complete = false;
                    break;
                }
            if (complete) node->written.store(true, std::memory_order_release);
        }
        if (unlock) AcquireSRWLockExclusive(&lock_);
        ++(complete ? stats_.written : stats_.failed);
        if (!complete) seen_.erase(node->key);
        --stats_.pending;
        stats_.pending_bytes -= node->bytes;
        head_.store(node, std::memory_order_release);
        if (prev != &sentinel_) delete prev;
    }

    static DWORD WINAPI thread_main(void* self)
    {
        auto* publisher = static_cast<RequestPublisher*>(self);
        const HMODULE module = publisher->module_;
        publisher->run();
        if (module) FreeLibraryAndExitThread(module, 0);
        return 0;
    }

    void run()
    {
        AcquireSRWLockExclusive(&lock_);
        for (;;) {
            while (queue_empty() && !stopping_) {
                WakeAllConditionVariable(&idle_);
                SleepConditionVariableSRW(&work_, &lock_, INFINITE, 0);
            }
            if (stopping_) break;
            write_front(write_, true);
            if (queue_empty()) WakeAllConditionVariable(&idle_);
        }
        WakeAllConditionVariable(&idle_);
        ReleaseSRWLockExclusive(&lock_);
    }

    void start_thread()
    {
        // The thread holds a reference on this module so a FreeLibrary cannot unmap the code it runs; it releases it
        // when stop() ends it.
        HMODULE module = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, reinterpret_cast<LPCWSTR>(&thread_main), &module);
        module_ = module;
        // Created suspended so stop() always finds the handle of a thread that has started.
        if (HANDLE thread = CreateThread(nullptr, 0, thread_main, this, CREATE_SUSPENDED, nullptr)) {
            AcquireSRWLockExclusive(&lock_);
            thread_.store(thread, std::memory_order_release);
            ReleaseSRWLockExclusive(&lock_);
            ResumeThread(thread);
            return;
        }
        module_ = nullptr;
        if (module) FreeLibrary(module);
        // No thread: write on the queuing threads instead, as before the publisher.
        AcquireSRWLockExclusive(&lock_);
        thread_started_ = false;
        start_thread_ = false;
        inline_writes_ = true;
        while (!queue_empty()) write_front(write_);
        ReleaseSRWLockExclusive(&lock_);
    }

    Write write_;
    void* context_;
    std::size_t byte_limit_;
    bool start_thread_;
    bool thread_started_ = false;
    bool inline_writes_ = false;
    bool stopping_ = false;
    std::atomic<HANDLE> thread_{nullptr};
    HMODULE module_ = nullptr;
    mutable SRWLOCK lock_ = SRWLOCK_INIT;
    CONDITION_VARIABLE work_ = CONDITION_VARIABLE_INIT, idle_ = CONDITION_VARIABLE_INIT;
    Node sentinel_;
    std::atomic<Node*> head_{&sentinel_};
    Node* tail_ = &sentinel_;
    std::unordered_set<std::uint64_t> seen_;
    Stats stats_;
};

}  // namespace x2w_startup
