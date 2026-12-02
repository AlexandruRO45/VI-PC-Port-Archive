#pragma once

#include <charconv>
#include <string_view>

namespace x2w {
// Bump whenever a native translation of an unchanged request can change meaning.
// 2: a request that loads a texture from the directly indexed resource heap at a GPU-selected offset was refused before
// and is published now (heap token lines), so the same request changed meaning. The cost is that every manifest of
// revision 1 reads as "another compiler revision; rebuild it" although the ones without such a load differ only in
// this marker line; they are rebuilt once.
// 3: the same for a raw buffer read through a view token (heap token words baseraw and nullraw).
constexpr unsigned native_compute_output_revision = 3;

enum class NativeComputeOutput { unmarked, current, incompatible };

inline NativeComputeOutput native_compute_output(std::string_view manifest)
{
    auto output = NativeComputeOutput::unmarked;
    while (!manifest.empty()) {
        const auto end = manifest.find('\n');
        auto line = manifest.substr(0, end);
        manifest.remove_prefix(end == std::string_view::npos ? manifest.size() : end + 1);
        if (!line.empty() && line.back() == '\r')
            line.remove_suffix(1);
        if (line != "native" && line.substr(0, 7) != "native ")
            continue;
        if (output != NativeComputeOutput::unmarked || line.size() <= 7)
            return NativeComputeOutput::incompatible;
        unsigned revision = 0;
        const auto last = line.data() + line.size();
        const auto parsed = std::from_chars(line.data() + 7, last, revision);
        if (parsed.ec != std::errc{} || parsed.ptr != last || revision != native_compute_output_revision)
            return NativeComputeOutput::incompatible;
        output = NativeComputeOutput::current;
    }
    return output;
}
}
