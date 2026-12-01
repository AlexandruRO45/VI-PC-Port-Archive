// Portable C++17 unit, boundary, and header-mutation tests for
// x2w_startup::ViewHeapSelection and x2w_startup::ComputeTables in
// src/startup_stubs/list_compute_root.h (Refs #1149).
//
// ViewHeapSelection::note() records one wrapper for the compute
// tables when the heap is shader-visible, and for the graphics
// lookup when the logical heap is larger than the desktop heap:
// the two selections are independent, so updating one never
// clobbers the other. ComputeTables keeps up to 16 descriptor
// tables (max_parameters) under one root signature and one view
// heap: setting the same signature or heap keeps the tables,
// setting a different signature (or none) or a different heap
// clears all 16 slots, a parameter past the range is refused and
// counted, and table() past the range returns an empty table.
//
// The check is pure in-memory: signatures are the addresses of
// two static ints, tables are small ViewTable literals, and no
// temp files are used. It compiles and runs with any C++17
// compiler.
//
// Usage: list_compute_root_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently.
#include "startup_stubs/list_compute_root.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

using x2w_startup::ComputeTables;
using x2w_startup::ViewHeapSelection;
using x2w_startup::ViewTable;

int g_failures = 0;

// Stable signature identities: the header only compares pointers,
// so two distinct ints give two distinct signatures.
int g_sig_a = 0;
int g_sig_b = 0;
const void* kSigA = &g_sig_a;
const void* kSigB = &g_sig_b;

// Lambda-visible constants are static constexpr, never captured
// (MSVC /W4-safe): the cases below use plain functions, not lambdas.
static constexpr std::uint64_t kHeapA = 0x1111;
static constexpr std::uint64_t kHeapB = 0x2222;
static constexpr std::uint64_t kHeapC = 0x3333;
static constexpr std::uint64_t kHeapD = 0x4444;
static constexpr std::uint64_t kViewHeapA = 0x5000;
static constexpr std::uint64_t kViewHeapB = 0x6000;
static constexpr ViewTable kTable0{0x1000, 0x40};
static constexpr ViewTable kTable7{0x7000, 0x70};
static constexpr ViewTable kTable15{0xf000, 0xf0};
static constexpr ViewTable kTable7b{0x7777, 0x77};
static constexpr ViewTable kEmpty{0, 0};

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_uint(const char* name, unsigned got, unsigned expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %u, expected %u\n", name, what, got, expected);
        ++g_failures;
    }
}

void expect_u32(const char* name, std::uint32_t got, std::uint32_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %u, expected %u\n", name, what, got, expected);
        ++g_failures;
    }
}

void expect_ptr(const char* name, const void* got, const void* expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %p, expected %p\n", name, what, got, expected);
        ++g_failures;
    }
}

void expect_table(const char* name, ViewTable got, ViewTable expected, const char* what)
{
    if (got.address != expected.address || got.bytes != expected.bytes) {
        std::fprintf(stderr,
                     "FAIL: %s: %s: got {0x%llx, 0x%llx}, expected {0x%llx, 0x%llx}\n", name,
                     what, static_cast<unsigned long long>(got.address),
                     static_cast<unsigned long long>(got.bytes),
                     static_cast<unsigned long long>(expected.address),
                     static_cast<unsigned long long>(expected.bytes));
        ++g_failures;
    }
}

void expect_selection(const char* name, const ViewHeapSelection& got, std::uint64_t graphics,
                      std::uint64_t compute, const char* what)
{
    if (got.graphics != graphics || got.compute != compute) {
        std::fprintf(stderr,
                     "FAIL: %s: %s: got graphics=0x%llx compute=0x%llx, expected graphics=0x%llx "
                     "compute=0x%llx\n",
                     name, what, static_cast<unsigned long long>(got.graphics),
                     static_cast<unsigned long long>(got.compute),
                     static_cast<unsigned long long>(graphics),
                     static_cast<unsigned long long>(compute));
        ++g_failures;
    }
}

// Every slot of the tables object must hold the expected table.
void expect_all_slots(const char* name, const ComputeTables& tables, ViewTable expected,
                      const char* what)
{
    for (unsigned i = 0; i < ComputeTables::max_parameters; ++i) {
        if (tables.table(i).address != expected.address ||
            tables.table(i).bytes != expected.bytes) {
            std::fprintf(stderr,
                         "FAIL: %s: %s: slot %u got {0x%llx, 0x%llx}, expected {0x%llx, 0x%llx}\n",
                         name, what, i,
                         static_cast<unsigned long long>(tables.table(i).address),
                         static_cast<unsigned long long>(tables.table(i).bytes),
                         static_cast<unsigned long long>(expected.address),
                         static_cast<unsigned long long>(expected.bytes));
            ++g_failures;
        }
    }
}

// A filled object: signature kSigA with distinct tables at slots
// 0, 7 and 15, every other slot empty, nothing refused.
void fill_tables(ComputeTables& tables)
{
    const char* name = "fill_tables";
    tables.set_signature(kSigA);
    expect_true(name, tables.set_table(0, kTable0), "slot 0 to accept its table");
    expect_true(name, tables.set_table(7, kTable7), "slot 7 to accept its table");
    expect_true(name, tables.set_table(15, kTable15), "slot 15 to accept its table");
    expect_u32(name, tables.out_of_range_count(), 0, "filling to refuse nothing");
}

void expect_filled(const char* name, const ComputeTables& tables, const char* what)
{
    expect_table(name, tables.table(0), kTable0, what);
    expect_table(name, tables.table(7), kTable7, what);
    expect_table(name, tables.table(15), kTable15, what);
    for (unsigned i = 0; i < ComputeTables::max_parameters; ++i) {
        if (i == 0 || i == 7 || i == 15) continue;
        expect_table(name, tables.table(i), kEmpty, what);
    }
}

// ------------------------------------------------------- ViewHeapSelection

bool selection_defaults()
{
    const char* name = "selection_defaults";
    ViewHeapSelection selection;
    expect_selection(name, selection, 0, 0, "a fresh selection to select no heap");
    return true;
}

bool selection_equal_counts()
{
    const char* name = "selection_equal_counts";
    ViewHeapSelection selection;
    // logical == desktop is not oversized: the graphics lookup
    // must not take the wrapper, and a CPU-only heap selects
    // nothing at all.
    selection.note(kHeapA, false, 5, 5);
    expect_selection(name, selection, 0, 0, "logical == desktop to select no heap");
    selection.note(kHeapB, false, 0, 0);
    expect_selection(name, selection, 0, 0, "logical == desktop == 0 to select no heap");
    selection.note(kHeapC, false, 4, 5);
    expect_selection(name, selection, 0, 0, "logical < desktop to select no heap");
    return true;
}

bool selection_logical_plus_one()
{
    const char* name = "selection_logical_plus_one";
    ViewHeapSelection selection;
    // logical == desktop + 1 is oversized by exactly one.
    selection.note(kHeapA, false, 6, 5);
    expect_selection(name, selection, kHeapA, 0,
                     "logical == desktop + 1 to select the graphics heap only");
    // A later equal-count note does not clear the graphics heap.
    selection.note(kHeapB, false, 5, 5);
    expect_selection(name, selection, kHeapA, 0,
                     "a later equal-count note to keep the graphics heap");
    // A much larger logical heap replaces it.
    selection.note(kHeapC, false, 100, 5);
    expect_selection(name, selection, kHeapC, 0, "a larger logical heap to replace it");
    return true;
}

bool selection_shader_visible_updates_compute()
{
    const char* name = "selection_shader_visible_updates_compute";
    ViewHeapSelection selection;
    selection.note(kHeapA, true, 5, 5);
    expect_selection(name, selection, 0, kHeapA,
                     "a shader-visible heap to select the compute heap only");
    selection.note(kHeapB, true, 0, 0);
    expect_selection(name, selection, 0, kHeapB,
                     "a later shader-visible heap to replace the compute heap");
    return true;
}

bool selection_shader_visible_false_keeps_compute()
{
    const char* name = "selection_shader_visible_false_keeps_compute";
    ViewHeapSelection selection;
    selection.note(kHeapA, true, 5, 5);
    expect_selection(name, selection, 0, kHeapA, "a shader-visible heap to select compute");
    // Not shader-visible: the compute heap must stay, even when
    // the wrapper differs, and even when the logical heap is
    // oversized (that updates graphics only).
    selection.note(kHeapB, false, 5, 5);
    expect_selection(name, selection, 0, kHeapA,
                     "a CPU-only note to keep the compute heap");
    selection.note(kHeapC, false, 6, 5);
    expect_selection(name, selection, kHeapC, kHeapA,
                     "an oversized CPU-only note to update graphics only");
    return true;
}

bool selection_shader_visible_keeps_graphics()
{
    const char* name = "selection_shader_visible_keeps_graphics";
    ViewHeapSelection selection;
    selection.note(kHeapA, false, 6, 5);
    expect_selection(name, selection, kHeapA, 0, "an oversized heap to select graphics");
    selection.note(kHeapB, true, 5, 5);
    expect_selection(name, selection, kHeapA, kHeapB,
                     "a shader-visible note to update compute without clobbering graphics");
    return true;
}

bool selection_graphics_keeps_compute()
{
    const char* name = "selection_graphics_keeps_compute";
    ViewHeapSelection selection;
    selection.note(kHeapA, true, 5, 5);
    expect_selection(name, selection, 0, kHeapA, "a shader-visible heap to select compute");
    selection.note(kHeapB, false, 6, 5);
    expect_selection(name, selection, kHeapB, kHeapA,
                     "an oversized note to update graphics without clobbering compute");
    return true;
}

bool selection_both_flags_one_call()
{
    const char* name = "selection_both_flags_one_call";
    ViewHeapSelection selection;
    // One note can set both sides at once.
    selection.note(kHeapA, true, 6, 5);
    expect_selection(name, selection, kHeapA, kHeapA,
                     "a shader-visible oversized heap to select both heaps");
    return true;
}

bool selection_later_note_replaces()
{
    const char* name = "selection_later_note_replaces";
    ViewHeapSelection selection;
    selection.note(kHeapA, true, 6, 5);
    expect_selection(name, selection, kHeapA, kHeapA, "the first note to select both heaps");
    selection.note(kHeapB, true, 7, 5);
    expect_selection(name, selection, kHeapB, kHeapB, "a later note to replace both heaps");
    // A note that selects neither side leaves both in place.
    selection.note(kHeapC, false, 5, 5);
    expect_selection(name, selection, kHeapB, kHeapB,
                     "a note selecting neither side to keep both heaps");
    // A note that selects one side replaces only that side.
    selection.note(kHeapD, false, 8, 5);
    expect_selection(name, selection, kHeapD, kHeapB,
                     "an oversized CPU-only note to replace graphics only");
    return true;
}

// ------------------------------------------------------------ ComputeTables

bool tables_initial_empty()
{
    const char* name = "tables_initial_empty";
    ComputeTables tables;
    expect_ptr(name, tables.signature(), nullptr, "a fresh tables object to have no signature");
    expect_all_slots(name, tables, kEmpty, "a fresh tables object to have empty slots 0..15");
    expect_u32(name, tables.out_of_range_count(), 0, "a fresh tables object to refuse nothing");
    expect_uint(name, ComputeTables::max_parameters, 16, "max_parameters to be 16");
    return true;
}

bool tables_set_table_ends()
{
    const char* name = "tables_set_table_ends";
    ComputeTables tables;
    expect_true(name, tables.set_table(0, kTable0), "slot 0 to accept its table");
    expect_true(name, tables.set_table(15, kTable15), "slot 15 to accept its table");
    expect_table(name, tables.table(0), kTable0, "slot 0 to keep its table");
    expect_table(name, tables.table(15), kTable15, "slot 15 to keep its table");
    expect_table(name, tables.table(1), kEmpty, "slot 1 to stay empty");
    expect_table(name, tables.table(14), kEmpty, "slot 14 to stay empty");
    expect_u32(name, tables.out_of_range_count(), 0, "valid sets to refuse nothing");
    return true;
}

bool tables_set_table_middle_overwrite()
{
    const char* name = "tables_set_table_middle_overwrite";
    ComputeTables tables;
    expect_true(name, tables.set_table(7, kTable7), "slot 7 to accept its table");
    expect_table(name, tables.table(7), kTable7, "slot 7 to keep its table");
    expect_true(name, tables.set_table(7, kTable7b), "slot 7 to accept a replacement table");
    expect_table(name, tables.table(7), kTable7b, "slot 7 to hold the replacement table");
    expect_table(name, tables.table(0), kEmpty, "replacing slot 7 to leave slot 0 empty");
    expect_table(name, tables.table(15), kEmpty, "replacing slot 7 to leave slot 15 empty");
    expect_u32(name, tables.out_of_range_count(), 0, "overwriting a slot to refuse nothing");
    return true;
}

bool tables_same_signature_keeps_tables()
{
    const char* name = "tables_same_signature_keeps_tables";
    ComputeTables tables;
    fill_tables(tables);
    tables.set_signature(kSigA);
    expect_filled(name, tables, "setting the same signature to keep the tables");
    expect_ptr(name, tables.signature(), kSigA, "the signature to stay kSigA");
    expect_u32(name, tables.out_of_range_count(), 0, "setting the same signature to refuse nothing");
    return true;
}

bool tables_null_signature_when_unset_keeps_tables()
{
    const char* name = "tables_null_signature_when_unset_keeps_tables";
    ComputeTables tables;
    expect_true(name, tables.set_table(0, kTable0), "slot 0 to accept its table");
    expect_true(name, tables.set_table(15, kTable15), "slot 15 to accept its table");
    tables.set_signature(nullptr);
    expect_table(name, tables.table(0), kTable0,
                 "setting nullptr over an unset signature to keep slot 0");
    expect_table(name, tables.table(15), kTable15,
                 "setting nullptr over an unset signature to keep slot 15");
    expect_ptr(name, tables.signature(), nullptr, "the signature to stay nullptr");
    expect_u32(name, tables.out_of_range_count(), 0, "setting nullptr to refuse nothing");
    return true;
}

bool tables_signature_change_clears()
{
    const char* name = "tables_signature_change_clears";
    ComputeTables tables;
    fill_tables(tables);
    expect_true(name, !tables.set_table(16, kTable0), "slot 16 to be refused");
    expect_u32(name, tables.out_of_range_count(), 1, "one refused set to count once");
    tables.set_signature(kSigB);
    expect_all_slots(name, tables, kEmpty, "a different signature to clear all 16 slots");
    expect_ptr(name, tables.signature(), kSigB, "the active signature to become kSigB");
    expect_u32(name, tables.out_of_range_count(), 1,
               "a signature change to keep the refusal count");
    return true;
}

bool tables_null_signature_from_set_clears()
{
    const char* name = "tables_null_signature_from_set_clears";
    ComputeTables tables;
    fill_tables(tables);
    tables.set_signature(nullptr);
    expect_all_slots(name, tables, kEmpty, "setting nullptr over a set signature to clear all 16 slots");
    expect_ptr(name, tables.signature(), nullptr, "the signature to become nullptr");
    expect_u32(name, tables.out_of_range_count(), 0, "clearing by nullptr to refuse nothing");
    return true;
}

bool tables_same_heap_keeps_tables()
{
    const char* name = "tables_same_heap_keeps_tables";
    ComputeTables tables;
    tables.set_view_heap(kViewHeapA);
    fill_tables(tables);
    tables.set_view_heap(kViewHeapA);
    expect_filled(name, tables, "setting the same view heap to keep the tables");
    expect_ptr(name, tables.signature(), kSigA, "the signature to stay kSigA");
    expect_u32(name, tables.out_of_range_count(), 0, "setting the same heap to refuse nothing");
    return true;
}

bool tables_heap_change_clears()
{
    const char* name = "tables_heap_change_clears";
    ComputeTables tables;
    tables.set_view_heap(kViewHeapA);
    fill_tables(tables);
    expect_true(name, !tables.set_table(16, kTable0), "slot 16 to be refused");
    expect_u32(name, tables.out_of_range_count(), 1, "one refused set to count once");
    tables.set_view_heap(kViewHeapB);
    expect_all_slots(name, tables, kEmpty, "a different view heap to clear all 16 slots");
    expect_ptr(name, tables.signature(), kSigA,
               "a heap change to keep the active signature");
    expect_u32(name, tables.out_of_range_count(), 1, "a heap change to keep the refusal count");
    return true;
}

bool tables_set_table_bounds()
{
    const char* name = "tables_set_table_bounds";
    ComputeTables tables;
    expect_true(name, !tables.set_table(16, kTable0), "slot 16 to be refused");
    expect_true(name,
                !tables.set_table((std::numeric_limits<unsigned>::max)(), kTable0),
                "slot UINT_MAX to be refused");
    expect_u32(name, tables.out_of_range_count(), 2, "two refused sets to count twice");
    expect_table(name, tables.table(16), kEmpty, "table(16) to return an empty table");
    expect_table(name, tables.table((std::numeric_limits<unsigned>::max)()), kEmpty,
                 "table(UINT_MAX) to return an empty table");
    expect_table(name, tables.table(0), kEmpty, "a refused set to leave slot 0 empty");
    // A refused call leaves the valid slots usable.
    expect_true(name, tables.set_table(15, kTable15), "slot 15 to stay usable after refusals");
    expect_table(name, tables.table(15), kTable15, "slot 15 to keep its table");
    expect_u32(name, tables.out_of_range_count(), 2, "a valid set to leave the refusal count alone");
    return true;
}

bool tables_out_of_range_count_preserved()
{
    const char* name = "tables_out_of_range_count_preserved";
    ComputeTables tables;
    fill_tables(tables);
    expect_true(name, !tables.set_table(16, kTable0), "slot 16 to be refused");
    expect_true(name, !tables.set_table(17, kTable0), "slot 17 to be refused");
    expect_u32(name, tables.out_of_range_count(), 2, "two refused sets to count twice");
    tables.set_signature(kSigB);
    expect_all_slots(name, tables, kEmpty, "a signature change to clear the tables");
    expect_u32(name, tables.out_of_range_count(), 2,
               "a signature change to keep the refusal count");
    expect_true(name,
                !tables.set_table((std::numeric_limits<unsigned>::max)(), kTable0),
                "slot UINT_MAX to be refused after the clear");
    expect_u32(name, tables.out_of_range_count(), 3, "a later refusal to count on top");
    expect_table(name, tables.table(0), kEmpty, "slot 0 to stay empty after the clear");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"selection_defaults", selection_defaults},
    {"selection_equal_counts", selection_equal_counts},
    {"selection_logical_plus_one", selection_logical_plus_one},
    {"selection_shader_visible_updates_compute", selection_shader_visible_updates_compute},
    {"selection_shader_visible_false_keeps_compute", selection_shader_visible_false_keeps_compute},
    {"selection_shader_visible_keeps_graphics", selection_shader_visible_keeps_graphics},
    {"selection_graphics_keeps_compute", selection_graphics_keeps_compute},
    {"selection_both_flags_one_call", selection_both_flags_one_call},
    {"selection_later_note_replaces", selection_later_note_replaces},
    {"tables_initial_empty", tables_initial_empty},
    {"tables_set_table_ends", tables_set_table_ends},
    {"tables_set_table_middle_overwrite", tables_set_table_middle_overwrite},
    {"tables_same_signature_keeps_tables", tables_same_signature_keeps_tables},
    {"tables_null_signature_when_unset_keeps_tables",
     tables_null_signature_when_unset_keeps_tables},
    {"tables_signature_change_clears", tables_signature_change_clears},
    {"tables_null_signature_from_set_clears", tables_null_signature_from_set_clears},
    {"tables_same_heap_keeps_tables", tables_same_heap_keeps_tables},
    {"tables_heap_change_clears", tables_heap_change_clears},
    {"tables_set_table_bounds", tables_set_table_bounds},
    {"tables_out_of_range_count_preserved", tables_out_of_range_count_preserved},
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
        std::fprintf(stderr, "FAIL: usage: list_compute_root_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: list_compute_root_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: list_compute_root_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: list_compute_root_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
