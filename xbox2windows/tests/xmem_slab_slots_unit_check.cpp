// Portable C++17 unit, exception-safety, and header-mutation tests for
// x2w_xmem::SlabSlots in src/xmem_slab_slots.h (Refs #1149).
//
// SlabSlots books the 4096 slots of each slab (256 MiB of 64 KiB pages):
// take_fresh() hands out never-used slots in order from the newest slab
// and opens a new slab when the newest is full, unwind_fresh() undoes
// the last take_fresh(), release() returns a slot to an ordered set
// that lowest_free() / take_lowest_free() reuse lowest first, and
// reclaim_empty_slabs() closes slabs whose slots are all released,
// tombstoning non-trailing slabs and popping trailing ones. The check
// is pure in-memory: a fake slab factory hands out int handles
// (100, 101, ...) and a throwing handle type proves the take_fresh()
// rollback, with no temp files. It compiles and runs with any C++17
// compiler.
//
// Usage: xmem_slab_slots_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently.
#include "xmem_slab_slots.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using Slots = x2w_xmem::SlabSlots<int>;

int g_failures = 0;

// Lambda-visible constants are static constexpr, never captured
// (MSVC /W4-safe): the cases below use plain functions, not lambdas
// that capture them, and the callbacks only capture a factory.
static constexpr std::uint64_t kSlotBytes = 65536;
static constexpr std::uint64_t kPerSlab = 4096;
static constexpr std::uint64_t kSlabBytes = kPerSlab * kSlotBytes;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_u64(const char* name, std::uint64_t got, std::uint64_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %llu, expected %llu\n", name, what,
                     static_cast<unsigned long long>(got),
                     static_cast<unsigned long long>(expected));
        ++g_failures;
    }
}

void expect_size(const char* name, std::size_t got, std::size_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %zu, expected %zu\n", name, what, got, expected);
        ++g_failures;
    }
}

void expect_int(const char* name, int got, int expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %d, expected %d\n", name, what, got, expected);
        ++g_failures;
    }
}

template <class T>
void counters(const char* name, const T& slots, std::uint64_t open, std::uint64_t used,
              std::uint64_t free_slots)
{
    expect_u64(name, slots.slab_count(), open, "slab_count to match");
    expect_u64(name, slots.slots_in_use(), used, "slots_in_use to match");
    // slots_free() is slab_count() * slots_per_slab - slots_in_use(),
    // so this also pins the slots_free invariant at every step.
    expect_u64(name, slots.slots_free(), free_slots, "slots_free to match");
}

struct Factory {
    int made = 0, discarded = 0;
    int fail_at = -1;  // the n-th creation (0-based) fails
    int attempts = 0;
    bool operator()(int& handle)
    {
        if (attempts++ == fail_at) return false;
        handle = 100 + made++;
        return true;
    }
};

Slots::Slot fresh(Slots& slots, Factory& factory, const char* name)
{
    Slots::Slot slot;
    expect_true(name, slots.take_fresh(factory, [&](int) { ++factory.discarded; }, slot),
                "take_fresh to succeed");
    return slot;
}

// What xmem_mapped_pages.cpp does: a released slot first, otherwise a fresh one.
Slots::Slot acquire(Slots& slots, Factory& factory, const char* name)
{
    Slots::Slot slot;
    if (slots.lowest_free(slot)) {
        slots.take_lowest_free();
        return slot;
    }
    return fresh(slots, factory, name);
}

// A handle whose copy constructor and copy assignment throw while
// a flag is set, but whose move operations are noexcept: copying
// one into the slab vector in take_fresh() is the throwing step,
// and moving one (reallocation, reclaim, assignment from a
// temporary) never throws.
struct ThrowHandle {
    int id = 0;
    static inline bool throw_on_copy = false;
    ThrowHandle() = default;
    explicit ThrowHandle(int value) : id(value) {}
    ThrowHandle(const ThrowHandle& other) : id(other.id)
    {
        if (throw_on_copy) throw std::runtime_error("ThrowHandle copy throws");
    }
    ThrowHandle(ThrowHandle&& other) noexcept : id(other.id) { other.id = 0; }
    ThrowHandle& operator=(const ThrowHandle& other)
    {
        if (throw_on_copy) throw std::runtime_error("ThrowHandle copy throws");
        id = other.id;
        return *this;
    }
    ThrowHandle& operator=(ThrowHandle&& other) noexcept
    {
        id = other.id;
        other.id = 0;
        return *this;
    }
    bool operator==(const ThrowHandle& other) const { return id == other.id; }
    bool operator!=(const ThrowHandle& other) const { return id != other.id; }
};

using ThrowSlots = x2w_xmem::SlabSlots<ThrowHandle>;

struct ThrowFactory {
    int made = 0, discarded = 0;
    bool operator()(ThrowHandle& handle)
    {
        handle = ThrowHandle{100 + made++};
        return true;
    }
};

ThrowSlots::Slot throw_fresh(ThrowSlots& slots, ThrowFactory& factory, const char* name)
{
    ThrowSlots::Slot slot;
    // The discard callback takes its handle by const reference:
    // taking it by value would copy it, and that copy would throw
    // again while throw_on_copy is set, before the callback runs.
    expect_true(name,
                slots.take_fresh(factory, [&](const ThrowHandle&) { ++factory.discarded; }, slot),
                "take_fresh to succeed");
    return slot;
}

// ---------------------------------------------------------------- fresh_rollover

bool fresh_rollover()
{
    const char* name = "fresh_rollover";
    Slots slots(kSlotBytes);
    Factory factory;
    expect_u64(name, Slots::slots_per_slab, kPerSlab, "slots_per_slab to be 4096");
    expect_u64(name, slots.slab_bytes(), kSlabBytes, "slab_bytes to be 4096 * 65536");
    counters(name, slots, 0, 0, 0);
    for (std::uint64_t i = 0; i < kPerSlab; ++i) {
        const auto slot = fresh(slots, factory, name);
        expect_int(name, slot.slab, 100, "a fresh slot on slab 0 to carry handle 100");
        expect_size(name, slot.slab_index, 0, "a fresh slot on slab 0 to have index 0");
        expect_u64(name, slot.offset, i * kSlotBytes, "a fresh slot to sit at i * slot_bytes");
    }
    expect_int(name, factory.made, 1, "4096 fresh slots to open exactly one slab");
    counters(name, slots, 1, kPerSlab, 0);
    const auto next = fresh(slots, factory, name);  // the 4097th slot opens a second slab
    expect_int(name, next.slab, 101, "the 4097th slot to carry handle 101");
    expect_size(name, next.slab_index, 1, "the 4097th slot to have index 1");
    expect_u64(name, next.offset, 0, "the 4097th slot to sit at offset 0");
    expect_int(name, factory.made, 2, "the 4097th slot to open a second slab");
    counters(name, slots, 2, kPerSlab + 1, kPerSlab - 1);
    expect_size(name, slots.slabs().size(), 2, "two slabs to be recorded");
    expect_int(name, slots.slabs()[0], 100, "slabs()[0] to be 100");
    expect_int(name, slots.slabs()[1], 101, "slabs()[1] to be 101");
    const auto second = fresh(slots, factory, name);
    expect_size(name, second.slab_index, 1, "the next slot to stay on slab 1");
    expect_u64(name, second.offset, kSlotBytes, "the next slot on slab 1 to sit at slot_bytes");
    counters(name, slots, 2, kPerSlab + 2, kPerSlab - 2);
    return true;
}

// ------------------------------------------------------------------- make_false

bool make_false()
{
    const char* name = "make_false";
    // A make() that returns false on an empty SlabSlots leaves
    // everything unchanged and does not call discard().
    {
        Slots slots(kSlotBytes);
        Factory factory;
        factory.fail_at = 0;
        Slots::Slot slot;
        expect_true(name, !slots.take_fresh(factory, [&](int) { ++factory.discarded; }, slot),
                    "a failing make on an empty SlabSlots to return false");
        expect_int(name, factory.attempts, 1, "a failing make to be attempted once");
        expect_int(name, factory.made, 0, "a failing make to make no slab");
        expect_int(name, factory.discarded, 0, "a failing make to discard nothing");
        counters(name, slots, 0, 0, 0);
        expect_true(name, slots.slabs().empty(), "a failing make to record no slabs");
        const auto retry = fresh(slots, factory, name);  // the next attempt succeeds
        expect_u64(name, retry.offset, 0, "the retry after a failing make to sit at offset 0");
        counters(name, slots, 1, 1, kPerSlab - 1);
    }
    // A failure on the second slab leaves the full first slab and
    // its counters as they were.
    {
        Slots full(kSlotBytes);
        Factory second_fails;
        second_fails.fail_at = 1;
        for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(full, second_fails, name);
        counters(name, full, 1, kPerSlab, 0);
        Slots::Slot slot;
        expect_true(name, !full.take_fresh(second_fails, [&](int) { ++second_fails.discarded; }, slot),
                    "a failing make on the second slab to return false");
        expect_int(name, second_fails.made, 1, "a failing second make to make no second slab");
        expect_int(name, second_fails.discarded, 0, "a failing second make to discard nothing");
        counters(name, full, 1, kPerSlab, 0);
        expect_size(name, full.slabs().size(), 1, "a failing second make to record one slab");
        const auto opened = fresh(full, second_fails, name);
        expect_size(name, opened.slab_index, 1, "the retry to open slab 1");
        counters(name, full, 2, kPerSlab + 1, kPerSlab - 1);
    }
    return true;
}

// ---------------------------------------------------------------- throw_discard

bool throw_discard()
{
    const char* name = "throw_discard";
    // A throwing Handle copy while the first slab is being
    // recorded: discard() is called once and the state is intact.
    {
        ThrowSlots slots(kSlotBytes);
        ThrowFactory factory;
        ThrowHandle::throw_on_copy = true;
        ThrowSlots::Slot slot;
        bool threw = false;
        try {
            const bool ok = slots.take_fresh(
                factory, [&](const ThrowHandle&) { ++factory.discarded; }, slot);
            (void)ok;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ThrowHandle::throw_on_copy = false;
        expect_true(name, threw, "a throwing Handle copy to propagate out of take_fresh");
        expect_int(name, factory.made, 1, "a throwing make to have made one handle");
        expect_int(name, factory.discarded, 1, "a throwing Handle copy to discard the slab once");
        counters(name, slots, 0, 0, 0);
        expect_true(name, slots.slabs().empty(), "a throwing Handle copy to leave no slabs");
        const auto retry = throw_fresh(slots, factory, name);
        expect_int(name, retry.slab.id, 101, "the retry to carry the next handle, 101");
        expect_size(name, retry.slab_index, 0, "the retry to sit on slab 0");
        expect_u64(name, retry.offset, 0, "the retry to sit at offset 0");
        expect_int(name, factory.made, 2, "the retry to be the second make");
        expect_int(name, factory.discarded, 1, "the retry to discard nothing more");
        counters(name, slots, 1, 1, kPerSlab - 1);
    }
    // A throwing Handle copy while a second slab is being
    // recorded: the full first slab, its counters and its handle
    // are all intact, and the retry opens slab 1.
    {
        ThrowSlots full(kSlotBytes);
        ThrowFactory factory;
        for (std::uint64_t i = 0; i < kPerSlab; ++i) throw_fresh(full, factory, name);
        counters(name, full, 1, kPerSlab, 0);
        expect_int(name, factory.made, 1, "a full first slab to have made one handle");
        expect_int(name, full.slabs()[0].id, 100, "the full first slab to carry handle 100");
        ThrowHandle::throw_on_copy = true;
        bool threw = false;
        try {
            ThrowSlots::Slot slot;
            const bool ok = full.take_fresh(
                factory, [&](const ThrowHandle&) { ++factory.discarded; }, slot);
            (void)ok;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ThrowHandle::throw_on_copy = false;
        expect_true(name, threw, "a throwing second-slab copy to propagate out of take_fresh");
        expect_int(name, factory.made, 2, "a throwing second make to have made a handle");
        expect_int(name, factory.discarded, 1, "a throwing second-slab copy to discard once");
        counters(name, full, 1, kPerSlab, 0);
        expect_size(name, full.slabs().size(), 1, "a throwing second-slab copy to record one slab");
        expect_int(name, full.slabs()[0].id, 100, "a throwing second-slab copy to keep handle 100");
        const auto opened = throw_fresh(full, factory, name);
        expect_int(name, opened.slab.id, 102, "the retry to carry the next handle, 102");
        expect_size(name, opened.slab_index, 1, "the retry to open slab 1");
        expect_u64(name, opened.offset, 0, "the retry to sit at offset 0 on slab 1");
        expect_int(name, factory.made, 3, "the retry to be the third make");
        counters(name, full, 2, kPerSlab + 1, kPerSlab - 1);
    }
    return true;
}

// ---------------------------------------------------------------- unwind_fresh

bool unwind_fresh()
{
    const char* name = "unwind_fresh";
    Slots slots(kSlotBytes);
    Factory factory;
    // Unwinding on an empty SlabSlots is a no-op.
    slots.unwind_fresh(Slots::Slot{0, 0, 0});
    counters(name, slots, 0, 0, 0);
    const auto zero = fresh(slots, factory, name);
    counters(name, slots, 1, 1, kPerSlab - 1);
    // Unwinding the only (last) slot gives it back, and it was
    // never handed out, so release() refuses it.
    slots.unwind_fresh(zero);
    counters(name, slots, 1, 0, kPerSlab);
    expect_true(name, !slots.release(0, 0), "an unwound slot to be refused by release");
    expect_int(name, factory.made, 1, "unwinding to open no new slab");
    expect_u64(name, fresh(slots, factory, name).offset, 0,
               "the slot after an unwind to sit at offset 0 again");
    counters(name, slots, 1, 1, kPerSlab - 1);
    // Two slots: unwinding the first, a wrong index, or a wrong
    // offset are all no-ops; only the last slot unwinds.
    const auto first = fresh(slots, factory, name);  // offset slot_bytes
    const auto last = fresh(slots, factory, name);   // offset 2 * slot_bytes
    counters(name, slots, 1, 3, kPerSlab - 3);
    slots.unwind_fresh(first);
    counters(name, slots, 1, 3, kPerSlab - 3);
    slots.unwind_fresh(Slots::Slot{100, 5, last.offset});
    counters(name, slots, 1, 3, kPerSlab - 3);
    slots.unwind_fresh(Slots::Slot{100, 0, 3 * kSlotBytes});
    counters(name, slots, 1, 3, kPerSlab - 3);
    slots.unwind_fresh(last);
    counters(name, slots, 1, 2, kPerSlab - 2);
    // Unwinding the same slot twice is a no-op the second time:
    // after the first unwind it is no longer the last slot.
    slots.unwind_fresh(last);
    counters(name, slots, 1, 2, kPerSlab - 2);
    expect_u64(name, fresh(slots, factory, name).offset, last.offset,
               "the slot after unwinding the last to sit at its offset again");
    counters(name, slots, 1, 3, kPerSlab - 3);
    // Unwinding the last slot, then unwinding it again with
    // fresh_used_ back at the start, is a no-op.
    slots.unwind_fresh(Slots::Slot{100, 0, 2 * kSlotBytes});
    counters(name, slots, 1, 2, kPerSlab - 2);
    slots.unwind_fresh(Slots::Slot{100, 0, kSlotBytes});
    counters(name, slots, 1, 1, kPerSlab - 1);
    slots.unwind_fresh(Slots::Slot{100, 0, 0});
    counters(name, slots, 1, 0, kPerSlab);
    slots.unwind_fresh(Slots::Slot{100, 0, 0});
    counters(name, slots, 1, 0, kPerSlab);
    // A slot from an older slab never unwinds, even at that
    // slab's last offset: only the newest slab's last slot does.
    for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
    counters(name, slots, 1, kPerSlab, 0);
    const auto newest = fresh(slots, factory, name);
    counters(name, slots, 2, kPerSlab + 1, kPerSlab - 1);
    slots.unwind_fresh(Slots::Slot{100, 0, (kPerSlab - 1) * kSlotBytes});
    counters(name, slots, 2, kPerSlab + 1, kPerSlab - 1);
    slots.unwind_fresh(newest);
    counters(name, slots, 2, kPerSlab, kPerSlab);
    return true;
}

// ------------------------------------------------------------ release_validation

bool release_validation()
{
    const char* name = "release_validation";
    Slots slots(kSlotBytes);
    Factory factory;
    const auto first = fresh(slots, factory, name);
    fresh(slots, factory, name);
    fresh(slots, factory, name);
    counters(name, slots, 1, 3, kPerSlab - 3);
    expect_true(name, !slots.release(5, 0), "release of a bad slab index to be refused");
    expect_true(name, !slots.release(1, 0), "release of a slab that does not exist to be refused");
    expect_true(name, !slots.release(0, 1), "release of a misaligned offset to be refused");
    expect_true(name, !slots.release(0, kSlotBytes - 1), "release just before a boundary to be refused");
    expect_true(name, !slots.release(0, kSlotBytes + 1), "release just after a boundary to be refused");
    expect_true(name, !slots.release(0, kSlabBytes), "release at offset == slab_bytes to be refused");
    expect_true(name, !slots.release(0, kSlabBytes + kSlotBytes),
                "release past slab_bytes to be refused");
    expect_true(name, !slots.release(0, 3 * kSlotBytes),
                "release of an unallocated fresh slot to be refused");
    expect_true(name, !slots.release(0, 100 * kSlotBytes),
                "release of a far unallocated fresh slot to be refused");
    counters(name, slots, 1, 3, kPerSlab - 3);
    expect_true(name, slots.release(0, first.offset), "release of a handed-out slot to succeed");
    counters(name, slots, 1, 2, kPerSlab - 2);
    expect_true(name, !slots.release(0, first.offset), "a duplicate release to be refused");
    counters(name, slots, 1, 2, kPerSlab - 2);
    expect_true(name, slots.release(0, kSlotBytes), "release of a second handed-out slot to succeed");
    counters(name, slots, 1, 1, kPerSlab - 1);
    // A tombstone slab refuses every release, while the live slab
    // beside it still releases.
    {
        Slots two(kSlotBytes);
        Factory second;
        for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(two, second, name);
        const auto live = fresh(two, second, name);
        counters(name, two, 2, kPerSlab + 1, kPerSlab - 1);
        for (std::uint64_t i = 0; i < kPerSlab; ++i)
            expect_true(name, two.release(0, i * kSlotBytes), "releasing slab 0 for its tombstone");
        std::vector<int> closed;
        two.reclaim_empty_slabs([&](int h) { closed.push_back(h); });
        expect_size(name, closed.size(), 1, "reclaiming slab 0 to close one handle");
        expect_int(name, closed[0], 100, "reclaiming slab 0 to close handle 100");
        counters(name, two, 1, 1, kPerSlab - 1);
        expect_true(name, two.slabs()[0] == 0, "slab 0 to be a tombstone after reclaim");
        expect_true(name, !two.release(0, 0), "release on a tombstone slab to be refused");
        expect_true(name, !two.release(0, (kPerSlab - 1) * kSlotBytes),
                    "release of a tombstone slab's last slot to be refused");
        counters(name, two, 1, 1, kPerSlab - 1);
        expect_true(name, two.release(live.slab_index, live.offset),
                    "release on the live slab beside a tombstone to succeed");
        counters(name, two, 1, 0, kPerSlab);
    }
    return true;
}

// ----------------------------------------------------------------- lowest_free

bool lowest_free()
{
    const char* name = "lowest_free";
    Slots slots(kSlotBytes);
    Factory factory;
    // Empty: lowest_free() is false and leaves its output alone,
    // and take_lowest_free() is a no-op.
    Slots::Slot sentinel{999, 999, 999};
    expect_true(name, !slots.lowest_free(sentinel), "lowest_free on an empty SlabSlots to be false");
    expect_int(name, sentinel.slab, 999, "a failed lowest_free to leave its output alone");
    expect_size(name, sentinel.slab_index, 999, "a failed lowest_free to leave its index alone");
    expect_u64(name, sentinel.offset, 999, "a failed lowest_free to leave its offset alone");
    slots.take_lowest_free();
    counters(name, slots, 0, 0, 0);
    // Two slabs, freed in scrambled order: the lowest (slab,
    // offset) comes back first, and lowest_free() does not
    // consume it until take_lowest_free() runs.
    for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
    for (std::uint64_t i = 0; i < 10; ++i) fresh(slots, factory, name);
    counters(name, slots, 2, kPerSlab + 10, kPerSlab - 10);
    expect_true(name, slots.release(1, 4 * kSlotBytes), "releasing slab 1 offset 4");
    expect_true(name, slots.release(0, 9 * kSlotBytes), "releasing slab 0 offset 9");
    expect_true(name, slots.release(1, 0), "releasing slab 1 offset 0");
    expect_true(name, slots.release(0, 0), "releasing slab 0 offset 0");
    counters(name, slots, 2, kPerSlab + 6, kPerSlab - 6);
    Slots::Slot lowest;
    expect_true(name, slots.lowest_free(lowest), "lowest_free to find a released slot");
    expect_int(name, lowest.slab, 100, "the lowest free slot to carry handle 100");
    expect_size(name, lowest.slab_index, 0, "the lowest free slot to be on slab 0");
    expect_u64(name, lowest.offset, 0, "the lowest free slot to sit at offset 0");
    counters(name, slots, 2, kPerSlab + 6, kPerSlab - 6);
    expect_true(name, slots.lowest_free(lowest), "lowest_free to return the same slot twice");
    expect_u64(name, lowest.offset, 0, "the second lowest_free to sit at offset 0 too");
    slots.take_lowest_free();
    counters(name, slots, 2, kPerSlab + 7, kPerSlab - 7);
    expect_true(name, slots.lowest_free(lowest), "lowest_free after one take to find the next slot");
    expect_size(name, lowest.slab_index, 0, "the next lowest free slot to stay on slab 0");
    expect_u64(name, lowest.offset, 9 * kSlotBytes, "the next lowest free slot to sit at offset 9");
    slots.take_lowest_free();
    counters(name, slots, 2, kPerSlab + 8, kPerSlab - 8);
    expect_true(name, slots.lowest_free(lowest), "lowest_free to move to slab 1 next");
    expect_int(name, lowest.slab, 101, "the slab 1 free slot to carry handle 101");
    expect_size(name, lowest.slab_index, 1, "the slab 1 free slot to be on slab 1");
    expect_u64(name, lowest.offset, 0, "the slab 1 free slot to sit at offset 0");
    slots.take_lowest_free();
    counters(name, slots, 2, kPerSlab + 9, kPerSlab - 9);
    expect_true(name, slots.lowest_free(lowest), "lowest_free to find the last released slot");
    expect_u64(name, lowest.offset, 4 * kSlotBytes, "the last released slot to sit at offset 4");
    slots.take_lowest_free();
    counters(name, slots, 2, kPerSlab + 10, kPerSlab - 10);
    sentinel = Slots::Slot{999, 999, 999};
    expect_true(name, !slots.lowest_free(sentinel), "lowest_free with nothing free to be false");
    expect_int(name, sentinel.slab, 999, "a failed lowest_free to leave its output alone again");
    slots.take_lowest_free();
    counters(name, slots, 2, kPerSlab + 10, kPerSlab - 10);
    return true;
}

// ------------------------------------------------------------ reclaim_tombstone

bool reclaim_tombstone()
{
    const char* name = "reclaim_tombstone";
    Slots slots(kSlotBytes);
    Factory factory;
    for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
    for (std::uint64_t i = 0; i < 10; ++i) fresh(slots, factory, name);
    counters(name, slots, 2, kPerSlab + 10, kPerSlab - 10);
    for (std::uint64_t i = 0; i < kPerSlab; ++i)
        expect_true(name, slots.release(0, i * kSlotBytes), "releasing every slot of slab 0");
    counters(name, slots, 2, 10, 2 * kPerSlab - 10);
    // Slab 0 is empty but not trailing, so it becomes a Handle{}
    // tombstone: slab 1 keeps its index, and slab 0's freed slots
    // are gone from the free set.
    std::vector<int> closed;
    slots.reclaim_empty_slabs([&](int h) { closed.push_back(h); });
    expect_size(name, closed.size(), 1, "reclaiming a non-trailing slab to close one handle");
    expect_int(name, closed[0], 100, "reclaiming slab 0 to close handle 100");
    counters(name, slots, 1, 10, kPerSlab - 10);
    expect_size(name, slots.slabs().size(), 2, "a tombstone to keep the slab vector at size 2");
    expect_int(name, slots.slabs()[0], 0, "slab 0 to be a Handle{} tombstone");
    expect_int(name, slots.slabs()[1], 101, "slab 1 to keep handle 101 at index 1");
    Slots::Slot sentinel{999, 999, 999};
    expect_true(name, !slots.lowest_free(sentinel),
                "lowest_free after a tombstone reclaim to find nothing free");
    expect_true(name, !slots.release(0, 0), "release on the tombstone slab to be refused");
    counters(name, slots, 1, 10, kPerSlab - 10);
    // The next acquire skips the tombstone and uses slab 1.
    const auto next = acquire(slots, factory, name);
    expect_int(name, next.slab, 101, "the acquire after a tombstone to carry handle 101");
    expect_size(name, next.slab_index, 1, "the acquire after a tombstone to stay on slab 1");
    expect_u64(name, next.offset, 10 * kSlotBytes, "the acquire after a tombstone to sit at offset 10");
    counters(name, slots, 1, 11, kPerSlab - 11);
    expect_int(name, factory.made, 2, "the acquire after a tombstone to open no new slab");
    return true;
}

// ------------------------------------------------------------- reclaim_trailing

bool reclaim_trailing()
{
    const char* name = "reclaim_trailing";
    // A trailing empty slab pops while an earlier slab stays
    // live, and fresh_used_ resets to 4096: the next fresh slot
    // opens a new slab instead of reusing the live slab's slots.
    {
        Slots slots(kSlotBytes);
        Factory factory;
        for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
        for (std::uint64_t i = 0; i < 5; ++i) fresh(slots, factory, name);
        counters(name, slots, 2, kPerSlab + 5, kPerSlab - 5);
        for (std::uint64_t i = 0; i < 5; ++i)
            expect_true(name, slots.release(1, i * kSlotBytes), "releasing every slot of slab 1");
        counters(name, slots, 2, kPerSlab, kPerSlab);
        std::vector<int> closed;
        slots.reclaim_empty_slabs([&](int h) { closed.push_back(h); });
        expect_size(name, closed.size(), 1, "reclaiming a trailing slab to close one handle");
        expect_int(name, closed[0], 101, "reclaiming the trailing slab to close handle 101");
        counters(name, slots, 1, kPerSlab, 0);
        expect_size(name, slots.slabs().size(), 1, "a trailing reclaim to pop the slab vector to 1");
        expect_int(name, slots.slabs()[0], 100, "the live slab to keep handle 100");
        const auto opened = fresh(slots, factory, name);
        expect_int(name, opened.slab, 102, "the fresh slot after a trailing reclaim to carry a new handle");
        expect_size(name, opened.slab_index, 1, "the fresh slot after a trailing reclaim to open slab 1");
        expect_u64(name, opened.offset, 0, "the fresh slot after a trailing reclaim to sit at offset 0");
        expect_int(name, factory.made, 3, "the fresh slot after a trailing reclaim to be the third make");
        counters(name, slots, 2, kPerSlab + 1, kPerSlab - 1);
    }
    // Releasing every slot and reclaiming pops all slabs, and
    // fresh_used_ resets to 0: the next fresh slot starts a new
    // slab 0 at offset 0.
    {
        Slots slots(kSlotBytes);
        Factory factory;
        for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
        for (std::uint64_t i = 0; i < 3; ++i) fresh(slots, factory, name);
        counters(name, slots, 2, kPerSlab + 3, kPerSlab - 3);
        for (std::uint64_t i = 0; i < kPerSlab; ++i)
            expect_true(name, slots.release(0, i * kSlotBytes), "releasing slab 0 for a full reclaim");
        for (std::uint64_t i = 0; i < 3; ++i)
            expect_true(name, slots.release(1, i * kSlotBytes), "releasing slab 1 for a full reclaim");
        counters(name, slots, 2, 0, 2 * kPerSlab);
        std::vector<int> closed;
        slots.reclaim_empty_slabs([&](int h) { closed.push_back(h); });
        expect_size(name, closed.size(), 2, "a full reclaim to close two handles");
        expect_int(name, closed[0], 100, "a full reclaim to close handle 100 first");
        expect_int(name, closed[1], 101, "a full reclaim to close handle 101 second");
        counters(name, slots, 0, 0, 0);
        expect_true(name, slots.slabs().empty(), "a full reclaim to leave no slabs");
        Slots::Slot sentinel{999, 999, 999};
        expect_true(name, !slots.lowest_free(sentinel), "lowest_free after a full reclaim to be false");
        const auto restarted = fresh(slots, factory, name);
        expect_int(name, restarted.slab, 102, "the fresh slot after a full reclaim to carry a new handle");
        expect_size(name, restarted.slab_index, 0, "the fresh slot after a full reclaim to start slab 0");
        expect_u64(name, restarted.offset, 0, "the fresh slot after a full reclaim to sit at offset 0");
        counters(name, slots, 1, 1, kPerSlab - 1);
    }
    // Consecutive tombstones pop together: three full-then-empty
    // slabs reclaim to nothing in one call, in index order.
    {
        Slots slots(kSlotBytes);
        Factory factory;
        for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
        for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
        for (std::uint64_t i = 0; i < 5; ++i) fresh(slots, factory, name);
        counters(name, slots, 3, 2 * kPerSlab + 5, kPerSlab - 5);
        for (std::size_t slab = 0; slab < 2; ++slab)
            for (std::uint64_t i = 0; i < kPerSlab; ++i)
                expect_true(name, slots.release(slab, i * kSlotBytes), "releasing a full slab");
        for (std::uint64_t i = 0; i < 5; ++i)
            expect_true(name, slots.release(2, i * kSlotBytes), "releasing the trailing slab");
        counters(name, slots, 3, 0, 3 * kPerSlab);
        std::vector<int> closed;
        slots.reclaim_empty_slabs([&](int h) { closed.push_back(h); });
        expect_size(name, closed.size(), 3, "reclaiming three empty slabs to close three handles");
        expect_int(name, closed[0], 100, "the three-slab reclaim to close handle 100 first");
        expect_int(name, closed[1], 101, "the three-slab reclaim to close handle 101 second");
        expect_int(name, closed[2], 102, "the three-slab reclaim to close handle 102 third");
        counters(name, slots, 0, 0, 0);
        expect_true(name, slots.slabs().empty(), "the three-slab reclaim to pop every tombstone");
        const auto restarted = fresh(slots, factory, name);
        expect_int(name, restarted.slab, 103, "the fresh slot after the three-slab reclaim to carry 103");
        expect_size(name, restarted.slab_index, 0, "the fresh slot after the three-slab reclaim to start 0");
        counters(name, slots, 1, 1, kPerSlab - 1);
    }
    return true;
}

// --------------------------------------------------------- reclaim_free_entries

bool reclaim_free_entries()
{
    const char* name = "reclaim_free_entries";
    Slots slots(kSlotBytes);
    Factory factory;
    for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(slots, factory, name);
    for (std::uint64_t i = 0; i < 10; ++i) fresh(slots, factory, name);
    counters(name, slots, 2, kPerSlab + 10, kPerSlab - 10);
    // Free a few slots on each slab, then check the lowest one.
    expect_true(name, slots.release(0, 0), "releasing slab 0 offset 0");
    expect_true(name, slots.release(0, 5 * kSlotBytes), "releasing slab 0 offset 5");
    expect_true(name, slots.release(0, 100 * kSlotBytes), "releasing slab 0 offset 100");
    expect_true(name, slots.release(1, 0), "releasing slab 1 offset 0");
    expect_true(name, slots.release(1, 3 * kSlotBytes), "releasing slab 1 offset 3");
    counters(name, slots, 2, kPerSlab + 5, kPerSlab - 5);
    Slots::Slot lowest;
    expect_true(name, slots.lowest_free(lowest), "lowest_free before reclaim to find a slot");
    expect_size(name, lowest.slab_index, 0, "the lowest free slot before reclaim to be on slab 0");
    expect_u64(name, lowest.offset, 0, "the lowest free slot before reclaim to sit at offset 0");
    // Release the rest of slab 0 and reclaim it: its free_ entries
    // must go with it, so the lowest free slot is now slab 1's.
    for (std::uint64_t i = 0; i < kPerSlab; ++i) {
        if (i == 0 || i == 5 || i == 100) continue;
        expect_true(name, slots.release(0, i * kSlotBytes), "releasing the rest of slab 0");
    }
    counters(name, slots, 2, 8, 2 * kPerSlab - 8);
    std::vector<int> closed;
    slots.reclaim_empty_slabs([&](int h) { closed.push_back(h); });
    expect_size(name, closed.size(), 1, "reclaiming slab 0 to close one handle");
    expect_int(name, closed[0], 100, "reclaiming slab 0 to close handle 100");
    counters(name, slots, 1, 8, kPerSlab - 8);
    expect_int(name, slots.slabs()[0], 0, "slab 0 to be a tombstone after its free entries are freed");
    expect_true(name, slots.lowest_free(lowest), "lowest_free after reclaim to find a slot");
    expect_int(name, lowest.slab, 101, "the lowest free slot after reclaim to carry handle 101");
    expect_size(name, lowest.slab_index, 1, "the lowest free slot after reclaim to be on slab 1");
    expect_u64(name, lowest.offset, 0, "the lowest free slot after reclaim to sit at offset 0");
    // A mutant that drops the free_ erase in reclaim_empty_slabs()
    // leaves stale slab-0 entries behind, so lowest_free() still
    // returns slab 0 here. Stop now: taking those stale entries
    // and reclaiming the emptied slabs would let lowest_free()
    // index the emptied slabs_ vector below.
    if (lowest.slab != 101 || lowest.slab_index != 1) return false;
    slots.take_lowest_free();
    counters(name, slots, 1, 9, kPerSlab - 9);
    expect_true(name, slots.lowest_free(lowest), "lowest_free to find the last slab 1 free slot");
    expect_u64(name, lowest.offset, 3 * kSlotBytes, "the last slab 1 free slot to sit at offset 3");
    slots.take_lowest_free();
    counters(name, slots, 1, 10, kPerSlab - 10);
    Slots::Slot sentinel{999, 999, 999};
    expect_true(name, !slots.lowest_free(sentinel), "lowest_free after retaking both to be false");
    // Releasing slab 1 and reclaiming it pops the tombstone too.
    // Do it on a fresh Slots, so a stale free_ entry left behind
    // by the first reclaim cannot drive lowest_free() into the
    // emptied slabs_ vector of the slots above: the fresh slots
    // first tombstone slab 0 the same way, then release slab 1
    // and reclaim it.
    {
        Slots fresh_slots(kSlotBytes);
        Factory fresh_factory;
        for (std::uint64_t i = 0; i < kPerSlab; ++i) fresh(fresh_slots, fresh_factory, name);
        for (std::uint64_t i = 0; i < 10; ++i) fresh(fresh_slots, fresh_factory, name);
        for (std::uint64_t i = 0; i < kPerSlab; ++i)
            expect_true(name, fresh_slots.release(0, i * kSlotBytes),
                        "releasing slab 0 of the fresh slots");
        std::vector<int> fresh_closed;
        fresh_slots.reclaim_empty_slabs([&](int h) { fresh_closed.push_back(h); });
        expect_size(name, fresh_closed.size(), 1,
                    "reclaiming slab 0 of the fresh slots to close one handle");
        expect_int(name, fresh_closed[0], 100,
                   "reclaiming slab 0 of the fresh slots to close handle 100");
        counters(name, fresh_slots, 1, 10, kPerSlab - 10);
        expect_int(name, fresh_slots.slabs()[0], 0,
                   "slab 0 of the fresh slots to be a tombstone");
        for (std::uint64_t i = 0; i < 10; ++i)
            expect_true(name, fresh_slots.release(1, i * kSlotBytes), "releasing slab 1 for its reclaim");
        counters(name, fresh_slots, 1, 0, kPerSlab);
        fresh_slots.reclaim_empty_slabs([&](int h) { fresh_closed.push_back(h); });
        expect_size(name, fresh_closed.size(), 2, "the second reclaim to close one more handle");
        if (fresh_closed.size() >= 2)
            expect_int(name, fresh_closed[1], 101, "the second reclaim to close handle 101");
        counters(name, fresh_slots, 0, 0, 0);
        expect_true(name, fresh_slots.slabs().empty(), "the second reclaim to leave no slabs");
        expect_true(name, !fresh_slots.lowest_free(sentinel),
                    "lowest_free after every reclaim to be false");
    }
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"fresh_rollover", fresh_rollover},
    {"make_false", make_false},
    {"throw_discard", throw_discard},
    {"unwind_fresh", unwind_fresh},
    {"release_validation", release_validation},
    {"lowest_free", lowest_free},
    {"reclaim_tombstone", reclaim_tombstone},
    {"reclaim_trailing", reclaim_trailing},
    {"reclaim_free_entries", reclaim_free_entries},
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
        std::fprintf(stderr, "FAIL: usage: xmem_slab_slots_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: xmem_slab_slots_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: xmem_slab_slots_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: xmem_slab_slots_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
