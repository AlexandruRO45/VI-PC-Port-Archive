// Checks src/startup_stubs/request_publisher.h without a device: a queued request returns while its writer is held,
// parts and requests are written in order, a repeated key is written once, the byte bound drops and counts, a failed
// part stops its request, an enqueue that runs out of memory at any allocation can be retried, and drain() writes the queue on the calling thread (module unload). --mutate inline is the
// negative control: each enqueue waits for its write, as a slot 86 mesh creation did before the publisher, so the
// held-writer case must fail.
#include "startup_stubs/request_publisher.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <new>
#include <iterator>
#include <string>
#include <vector>

// Allocation failure injection for this thread only (the writer thread is unaffected): with allocations_left >= 0,
// that many allocations succeed and the next one throws std::bad_alloc. Debug builds (_ITERATOR_DEBUG_LEVEL != 0)
// also allocate an iterator proxy inside noexcept container constructors, where a throw ends in std::terminate and
// the CRT's modal report: those allocations are neither failed nor counted.
thread_local long allocations_left = -1;

void* operator new(std::size_t size)
{
#if _ITERATOR_DEBUG_LEVEL != 0
    if (size == sizeof(std::_Container_proxy)) {
        if (void* p = std::malloc(size)) return p;
        throw std::bad_alloc();
    }
#endif
    if (allocations_left == 0) {
        allocations_left = -1;
        throw std::bad_alloc();
    }
    if (allocations_left > 0) --allocations_left;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace x2w_startup {

struct RequestPublisherTestAccess {
    static SRWLOCK* lock_of(RequestPublisher& publisher) { return &publisher.lock_; }
    static HANDLE thread_of(RequestPublisher& publisher) { return publisher.thread_.load(std::memory_order_acquire); }
    static void mark_front_written(RequestPublisher& publisher)
    {
        auto* node = publisher.head_.load(std::memory_order_acquire)->next.load(std::memory_order_acquire);
        if (node) node->written.store(true, std::memory_order_release);
    }
};

}  // namespace x2w_startup

namespace {

using x2w_startup::RequestPublisher;
using x2w_startup::RequestPublisherTestAccess;

bool inline_mutation = false;
int failures = 0;

void expect(bool ok, const char* what)
{
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

struct Writer {
    SRWLOCK lock = SRWLOCK_INIT;
    std::vector<std::string> writes;  // "<key>:<extension>:<bytes>"
    HANDLE gate = nullptr;            // when set, every write waits for it
    std::wstring fail_extension;

    static bool write(void* context, std::uint64_t key, const wchar_t* extension, const void* data, std::size_t bytes)
    {
        auto& self = *static_cast<Writer*>(context);
        if (self.gate) WaitForSingleObject(self.gate, 5000);
        if (bytes && !data) return false;
        if (extension == self.fail_extension) return false;
        char line[64];
        std::snprintf(line, sizeof(line), "%llx:%ls:%zu", static_cast<unsigned long long>(key), extension, bytes);
        AcquireSRWLockExclusive(&self.lock);
        self.writes.push_back(line);
        ReleaseSRWLockExclusive(&self.lock);
        return true;
    }
    // The unload writer: recorded with an "exit " prefix.
    static bool exit_write(void* context, std::uint64_t key, const wchar_t* extension, const void* data, std::size_t bytes)
    {
        auto& self = *static_cast<Writer*>(context);
        char line[64];
        std::snprintf(line, sizeof(line), "exit %llx:%ls:%zu", static_cast<unsigned long long>(key), extension, bytes);
        AcquireSRWLockExclusive(&self.lock);
        self.writes.push_back(line);
        ReleaseSRWLockExclusive(&self.lock);
        return data || !bytes;
    }
    std::vector<std::string> snapshot()
    {
        AcquireSRWLockShared(&lock);
        auto copy = writes;
        ReleaseSRWLockShared(&lock);
        return copy;
    }
};

const unsigned char bytes[64]{};

// Queues a one-part request.
bool one_part(RequestPublisher& publisher, std::uint64_t key, std::size_t size)
{
    const RequestPublisher::Part part{L".a", bytes, size};
    return publisher.enqueue(key, &part, 1);
}

bool queue(RequestPublisher& publisher, std::uint64_t key, std::size_t size = 4)
{
    const RequestPublisher::Part parts[]{{L".a", bytes, size}, {L".b", bytes, size}, {L".m", bytes, size}};
    const bool queued = publisher.enqueue(key, parts, std::size(parts));
    if (inline_mutation) publisher.flush(500);  // the creation waits for its own write
    return queued;
}

void held_writer()
{
    Writer writer;
    writer.gate = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    RequestPublisher publisher(Writer::write, &writer, 1 << 20);
    const ULONGLONG start = GetTickCount64();
    for (std::uint64_t key = 1; key <= 3; ++key) queue(publisher, key);
    const ULONGLONG queued_ms = GetTickCount64() - start;
    expect(queued_ms < 250, "three requests queue while the writer is held");
    expect(writer.snapshot().empty(), "nothing is written before the writer is released");
    SetEvent(writer.gate);
    expect(publisher.flush(5000), "flush returns once every request is written");
    const std::vector<std::string> want{"1:.a:4", "1:.b:4", "1:.m:4", "2:.a:4", "2:.b:4", "2:.m:4",
                                        "3:.a:4", "3:.b:4", "3:.m:4"};
    expect(writer.snapshot() == want, "parts and requests are written in the order queued");
    const auto s = publisher.stats();
    expect(s.queued == 3 && s.written == 3 && s.pending == 0 && s.pending_bytes == 0 && s.high_water_bytes == 36,
           "stats count three written requests and a 36-byte high water");

    expect(queue(publisher, 2), "a repeated key is accepted");
    publisher.flush(5000);
    expect(writer.snapshot().size() == want.size() && publisher.stats().repeated == 1,
           "a repeated key is not written again");
    std::printf("held writer: %llu ms to queue three requests\n", static_cast<unsigned long long>(queued_ms));
    CloseHandle(writer.gate);
}

void byte_bound_and_drain()
{
    Writer writer;
    RequestPublisher publisher(Writer::write, &writer, 100, /*start_thread=*/false);
    expect(one_part(publisher, 7, 60), "a 60-byte request fits");
    expect(!one_part(publisher, 8, 60), "a second one is dropped");
    expect(!one_part(publisher, 9, 101), "one over the bound is dropped");
    expect(publisher.stats().dropped == 2 && publisher.stats().pending == 1, "two drops, one pending");
    expect(writer.snapshot().empty(), "nothing is written without the thread");
    expect(publisher.drain(1000, Writer::exit_write) == 1, "drain writes the pending request");
    expect(writer.snapshot() == std::vector<std::string>{"exit 7:.a:60"}, "drain wrote it with the unload writer");
    expect(one_part(publisher, 8, 60),
           "a dropped key is accepted once there is room");
    expect(publisher.drain(1000) == 1 && publisher.stats().pending_bytes == 0, "the queue is empty after drain");
}

void failed_part()
{
    Writer writer;
    writer.fail_extension = L".b";
    RequestPublisher publisher(Writer::write, &writer, 1 << 20);
    queue(publisher, 5);
    publisher.flush(5000);
    expect(writer.snapshot() == std::vector<std::string>{"5:.a:4"}, "a failed part stops its request");
    expect(publisher.stats().failed == 1 && publisher.stats().written == 0, "the request counts as failed");
    writer.fail_extension.clear();
    queue(publisher, 5);
    publisher.flush(5000);
    const auto s = publisher.stats();
    expect(s.queued == 2 && s.repeated == 0 && s.written == 1, "a failed request is accepted and written again");
}

// Fails each allocation of an enqueue in turn, from the first one until the enqueue no longer fails. Every failed
// enqueue must report a drop and leave its key unrecorded, so the same key is queued (not counted as repeated) on retry.
void allocation_failure_retry()
{
    Writer writer;
    RequestPublisher publisher(Writer::write, &writer, 1 << 20);
    int failed = 0;
    for (long n = 0; n < 256; ++n) {
        const std::uint64_t key = 0x100 + static_cast<std::uint64_t>(n);
        const auto before = publisher.stats();
        allocations_left = n;
        const bool queued = queue(publisher, key);
        allocations_left = -1;
        if (queued) break;
        ++failed;
        expect(publisher.stats().dropped == before.dropped + 1, "an enqueue out of memory counts a drop");
        expect(queue(publisher, key), "a retry after an allocation failure is accepted");
        const auto after = publisher.stats();
        expect(after.queued == before.queued + 1 && after.repeated == before.repeated,
               "a retry after an allocation failure queues the request");
    }
    expect(failed >= 3, "allocation failures were injected inside enqueue");
    publisher.flush(5000);
    expect(publisher.stats().written == publisher.stats().queued, "every retried request is written");
}

void drain_while_running_and_stop()
{
    Writer writer;
    writer.gate = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    {
        RequestPublisher publisher(Writer::write, &writer, 1 << 20);
        queue(publisher, 9);
        // The thread still runs (an executable's static destructors): drain waits for it and writes nothing itself.
        SetEvent(writer.gate);
        expect(publisher.drain(5000, Writer::exit_write) == 0, "drain writes nothing while the thread runs");
        expect(writer.snapshot().size() == 3 && writer.snapshot()[0] == "9:.a:4", "the thread wrote the request");
        publisher.stop();
        expect(!one_part(publisher, 10, 4),
               "a stopped publisher accepts nothing");
    }  // the destructor joins the stopped thread
    CloseHandle(writer.gate);
}

// Reproduces #3822 and verifies the separation between ordinary drain() and process-termination drain_at_process_exit():
// 1. Gated live owner (start_thread=false): while one live drain() holds lock_ inside its write callback, a second
//    ordinary drain() must return 0 and never re-enter the callback or traverse unlocked.
// 2. Bounded wait for a live writer holding lock_: flush(timeout_ms) and drain(timeout_ms) must return within their
//    timeout instead of blocking forever when lock_ is held.
// 3. Forced abandoned lock on drain_at_process_exit(): simulates ExitProcess terminating the writer thread while
//    holding lock_, verifying that unwritten requests are drained in order without taking lock_, completed requests
//    are skipped, and repeated calls do not duplicate writes.
void drain_when_lock_held()
{
    struct HoldLock {
        SRWLOCK* lock;
        HANDLE acquired;
        HANDLE release;
        static DWORD WINAPI run(void* param)
        {
            auto* self = static_cast<HoldLock*>(param);
            AcquireSRWLockExclusive(self->lock);
            SetEvent(self->acquired);
            WaitForSingleObject(self->release, 5000);
            ReleaseSRWLockExclusive(self->lock);
            return 0;
        }
    };

    // Case 1: Gated live owner on ordinary drain() (start_thread=false).
    {
        struct GatedWriter {
            Writer base;
            HANDLE entered = nullptr;
            HANDLE release = nullptr;
            static bool write(void* context, std::uint64_t key, const wchar_t* extension, const void* data, std::size_t bytes)
            {
                auto& self = *static_cast<GatedWriter*>(context);
                SetEvent(self.entered);
                WaitForSingleObject(self.release, 5000);
                return Writer::exit_write(&self.base, key, extension, data, bytes);
            }
        } gated;
        gated.entered = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        gated.release = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        RequestPublisher publisher(Writer::write, &gated, 1 << 20, /*start_thread=*/false);
        expect(one_part(publisher, 0x31, 4), "single part queued for gated live-owner drain");
        struct FirstDrain {
            RequestPublisher* publisher;
            std::size_t result = 0;
            static DWORD WINAPI run(void* param)
            {
                auto* self = static_cast<FirstDrain*>(param);
                self->result = self->publisher->drain(5000, GatedWriter::write);
                return 0;
            }
        } first{&publisher};
        HANDLE drainer = CreateThread(nullptr, 0, FirstDrain::run, &first, 0, nullptr);
        expect(drainer != nullptr && WaitForSingleObject(gated.entered, 5000) == WAIT_OBJECT_0,
               "first live drain entered write callback while holding lock_");
        // Ordinary drain() must not traverse unlocked while a live owner holds lock_.
        const std::size_t second = publisher.drain(1000, GatedWriter::write);
        expect(second == 0, "second ordinary drain returns 0 while live owner holds lock_");
        SetEvent(gated.release);
        WaitForSingleObject(drainer, 5000);
        CloseHandle(drainer);
        CloseHandle(gated.entered);
        CloseHandle(gated.release);
        expect(first.result == 1, "first live drain wrote the request once");
        expect(gated.base.snapshot() == std::vector<std::string>{"exit 31:.a:4"},
               "gated live-owner write callback ran exactly once");
    }

    // Case 2: Bounded wait when a live writer thread exists and lock_ is held.
    {
        Writer writer;
        writer.gate = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        RequestPublisher publisher(Writer::write, &writer, 1 << 20);
        expect(one_part(publisher, 0x32, 4), "request queued on live writer for bounded-wait check");
        HoldLock hold{RequestPublisherTestAccess::lock_of(publisher), CreateEventW(nullptr, TRUE, FALSE, nullptr),
                      CreateEventW(nullptr, TRUE, FALSE, nullptr)};
        HANDLE holder = CreateThread(nullptr, 0, HoldLock::run, &hold, 0, nullptr);
        expect(holder != nullptr && WaitForSingleObject(hold.acquired, 5000) == WAIT_OBJECT_0,
               "helper thread acquired lock_ while live writer runs");
        const ULONGLONG t0 = GetTickCount64();
        const bool flushed = publisher.flush(50);
        const ULONGLONG flush_ms = GetTickCount64() - t0;
        const ULONGLONG t1 = GetTickCount64();
        const std::size_t drained = publisher.drain(50, Writer::exit_write);
        const ULONGLONG drain_ms = GetTickCount64() - t1;
        expect(!flushed && flush_ms < 500, "flush returns within its timeout when lock_ is held");
        expect(drained == 0 && drain_ms < 500, "drain waiting on live writer returns within its timeout when lock_ is held");
        SetEvent(hold.release);
        WaitForSingleObject(holder, 5000);
        CloseHandle(holder);
        CloseHandle(hold.acquired);
        CloseHandle(hold.release);
        SetEvent(writer.gate);
        expect(publisher.flush(5000), "live writer finishes once lock_ and gate are released");
        CloseHandle(writer.gate);
    }

    // Case 3: Forced abandoned lock on drain_at_process_exit() (two unwritten requests).
    {
        Writer writer;
        RequestPublisher publisher(Writer::write, &writer, 1 << 20, /*start_thread=*/false);
        expect(queue(publisher, 0x15), "first request queued before process-exit drain");
        expect(queue(publisher, 0x16), "second request queued before process-exit drain");
        HoldLock hold{RequestPublisherTestAccess::lock_of(publisher), CreateEventW(nullptr, TRUE, FALSE, nullptr),
                      CreateEventW(nullptr, TRUE, FALSE, nullptr)};
        HANDLE holder = CreateThread(nullptr, 0, HoldLock::run, &hold, 0, nullptr);
        expect(holder != nullptr && WaitForSingleObject(hold.acquired, 5000) == WAIT_OBJECT_0,
               "helper thread acquired publisher lock");
        const std::size_t drained = publisher.drain_at_process_exit(1000, Writer::exit_write);
        const std::vector<std::string> want{"exit 15:.a:4", "exit 15:.b:4", "exit 15:.m:4",
                                            "exit 16:.a:4", "exit 16:.b:4", "exit 16:.m:4"};
        expect(drained == 2, "drain_at_process_exit writes both queued requests while lock_ is held");
        expect(writer.snapshot() == want, "process-exit drain writes parts in order via exit writer");
        expect(publisher.drain_at_process_exit(1000, Writer::exit_write) == 0 && writer.snapshot() == want,
               "repeated process-exit drain does not rewrite completed requests");
        SetEvent(hold.release);
        WaitForSingleObject(holder, 5000);
        CloseHandle(holder);
        CloseHandle(hold.acquired);
        CloseHandle(hold.release);
        // After lock_ is released, normal drain advances head_ and stats without rewriting parts.
        expect(publisher.drain(1000, Writer::exit_write) == 2 && writer.snapshot() == want,
               "post-unlock drain retires already-written nodes without rewriting");
        expect(publisher.stats().pending == 0 && publisher.stats().pending_bytes == 0,
               "post-unlock drain leaves queue empty");
    }

    // Case 4: Front request already marked written (terminated after write_front finished writing, before head_ moved);
    // drain_at_process_exit() must skip it and write only the following queued request.
    {
        Writer writer;
        RequestPublisher publisher(Writer::write, &writer, 1 << 20, /*start_thread=*/false);
        expect(queue(publisher, 0x21) && queue(publisher, 0x22), "two requests queued for partial process-exit drain");
        RequestPublisherTestAccess::mark_front_written(publisher);
        HoldLock hold{RequestPublisherTestAccess::lock_of(publisher), CreateEventW(nullptr, TRUE, FALSE, nullptr),
                      CreateEventW(nullptr, TRUE, FALSE, nullptr)};
        HANDLE holder = CreateThread(nullptr, 0, HoldLock::run, &hold, 0, nullptr);
        expect(holder != nullptr && WaitForSingleObject(hold.acquired, 5000) == WAIT_OBJECT_0,
               "helper thread acquired publisher lock (case 4)");
        const std::size_t drained = publisher.drain_at_process_exit(1000, Writer::exit_write);
        const std::vector<std::string> want{"exit 22:.a:4", "exit 22:.b:4", "exit 22:.m:4"};
        expect(drained == 1, "process-exit drain skips already-written front node and writes second request");
        expect(writer.snapshot() == want, "process-exit drain wrote only the unwritten second request");
        SetEvent(hold.release);
        WaitForSingleObject(holder, 5000);
        CloseHandle(holder);
        CloseHandle(hold.acquired);
        CloseHandle(hold.release);
    }

    // Case 5: ExitProcess ends the other threads asynchronously, so at DLL_PROCESS_DETACH the writer's handle can still
    // read as alive (it is ended only once it is scheduled). A writer ended that way never wakes a flush, so the
    // process-exit drain must wait for the thread to end and then write the queue itself, well within its timeout.
    // Here the writer is held inside its first write (lock_ released) and ended 100 ms after the drain starts.
    {
        Writer writer;
        writer.gate = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        RequestPublisher publisher(Writer::write, &writer, 1 << 20);
        expect(one_part(publisher, 0x41, 4) && one_part(publisher, 0x42, 4),
               "two requests queued on a writer held inside its first write");
        const HANDLE thread = RequestPublisherTestAccess::thread_of(publisher);
        expect(thread != nullptr && WaitForSingleObject(thread, 0) == WAIT_TIMEOUT, "the writer thread is alive");
        struct EndLater {
            HANDLE thread;
            static DWORD WINAPI run(void* param)
            {
                Sleep(100);
                TerminateThread(static_cast<EndLater*>(param)->thread, 0);
                return 0;
            }
        } end{thread};
        HANDLE ender = CreateThread(nullptr, 0, EndLater::run, &end, 0, nullptr);
        expect(ender != nullptr, "helper thread started to end the writer");
        const ULONGLONG t0 = GetTickCount64();
        const std::size_t drained = publisher.drain_at_process_exit(1000, Writer::exit_write);
        const ULONGLONG drain_ms = GetTickCount64() - t0;
        WaitForSingleObject(ender, 5000);
        CloseHandle(ender);
        const std::vector<std::string> want{"exit 41:.a:4", "exit 42:.a:4"};
        expect(drained == 2, "process-exit drain writes both requests once the ended writer's handle signals");
        expect(writer.snapshot() == want, "process-exit drain wrote both requests with the exit writer, in order");
        expect(drain_ms < 900, "process-exit drain does not wait out its timeout for an ended writer");
        CloseHandle(writer.gate);
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && !std::strcmp(argv[1], "--mutate") && !std::strcmp(argv[2], "inline")) inline_mutation = true;
    else if (argc != 1) {
        std::printf("usage: %s [--mutate inline]\n", argv[0]);
        return 2;
    }
    held_writer();
    byte_bound_and_drain();
    failed_part();
    allocation_failure_retry();
    drain_while_running_and_stop();
    drain_when_lock_held();
    if (failures) {
        std::printf("request publisher: %d failed\n", failures);
        return 1;
    }
    std::printf("request publisher: all cases passed\n");
    return 0;
}
