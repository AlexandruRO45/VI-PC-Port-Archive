#include "startup_stubs/diagnostic_span.h"
#undef NDEBUG
#include <cassert>
#include <cstdint>
#include <limits>

int main() {
    DiagnosticSpan s;
    s.consider(100, 0, 100);
    assert(!s.size);
    s.consider(100, 50, 50);
    assert(s.base == 50 && s.distance == 1);
    s.consider(100, 100, 4);
    assert(s.base == 100 && s.distance == 0);
    DiagnosticSpan far;
    far.consider(1, (std::uint64_t{64} << 20) + 2, 4);
    assert(!far.size);
    far.consider(1, (std::uint64_t{64} << 20) + 1, 4);
    assert(far.size && far.distance == (std::uint64_t{64} << 20));
    DiagnosticSpan overflow;
    overflow.consider(std::numeric_limits<std::uint64_t>::max(), 10, 20);
    assert(!overflow.size);
}
