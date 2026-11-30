// The largest number of planes the output window compositor can draw. Its capacity is fixed on the
// first present (d3d12_present.inl), so it must cover a later multi-plane present: a first
// one-plane present must not cap every present at one plane. Shared with the pure selection test so
// the value the presenter passes is checked there too.
#pragma once

#include <cstdint>

namespace x2w_startup {
// The presenter's capacity is a count of planes; std::uint32_t is the same width as D3D12's UINT
// on the supported x64 host, and this header is also included by the pure C++ test.
inline constexpr std::uint32_t window_present_max_planes = 4;
}  // namespace x2w_startup
