#include "startup_stubs/indexed_resource_list.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <stdexcept>
#include <utility>

using Entry = std::pair<int, int>;
struct Key { int operator()(const Entry& entry) const { return entry.first; } };
using List = IndexedResourceList<int, Entry, Key>;

int main() {
    List list;
    for (int i = 0; i < 1000; ++i) list.emplace_back(i, i * 2);
    assert(list.find(1001) == list.end());
    list.erase(list.find(0));
    list.erase(list.find(500));
    list.erase(list.find(999));
    for (int i = 1; i < 999; ++i) {
        auto it = list.find(i);
        if (i == 500) assert(it == list.end());
        else assert(it != list.end() && it->second == i * 2);
    }
    list.emplace_back(500, 7);
    try { list.emplace_back(500, 8); assert(false); } catch (const std::logic_error&) {}
    assert(list.find(500)->second == 7 && list.size() == 998);
    List moved = std::move(list);
    assert(moved.find(500)->second == 7);
    moved.clear();
    assert(moved.empty() && moved.find(500) == moved.end());
    moved.emplace_back(1, 42);
    assert(moved.find(1)->second == 42);
}
