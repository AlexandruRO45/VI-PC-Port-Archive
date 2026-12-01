#include "src/startup_stubs/logical_view_table.h"
#include <cassert>
#include <cstdint>

int main()
{
    std::uint32_t data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    x2w_startup::ViewTable table{reinterpret_cast<std::uintptr_t>(data), sizeof(data)};
    int reads = 0;
    auto readable = [&](const void*, std::size_t) { ++reads; return true; };
    auto prev = x2w_startup::sampled_table_neighbor(table, 12, 12, false, readable);
    auto next = x2w_startup::sampled_table_neighbor(table, 12, 12, true, readable);
    assert(prev.present && prev.words[0] == 1 && prev.words[2] == 3);
    assert(next.present && next.words[0] == 7 && next.words[2] == 9);
    assert(!x2w_startup::sampled_table_neighbor(table, 11, 12, false, readable).present);
    assert(!x2w_startup::sampled_table_neighbor(table, 24, 12, true, readable).present);
    assert(!x2w_startup::sampled_table_neighbor(table, UINT64_MAX - 11, 12, true, readable).present);
    assert(!x2w_startup::sampled_table_neighbor(table, 12, 0, true, readable).present);
    assert(reads == 2);
    auto unreadable = [](const void*, std::size_t) { return false; };
    auto absent = x2w_startup::sampled_table_neighbor(table, 12, 12, false, unreadable);
    assert(!absent.present && absent.words[0] == 0 && absent.words[2] == 0);
    table.bytes = 11;
    assert(!x2w_startup::sampled_table_neighbor(table, 12, 12, false, readable).present);
    assert(reads == 2);
}
