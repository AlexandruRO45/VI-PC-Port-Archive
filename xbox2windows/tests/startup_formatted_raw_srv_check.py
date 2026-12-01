"""Exercise formatted_buffer_word3 with raw and non-raw SRV descriptions."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
source = (ROOT / 'src/startup_stubs/d3d12_draw.inl').read_text()
start = source.index('const char* formatted_buffer_word3(', source.index('struct FormattedViewDetails {'))
function = source[start:source.index('\nbool formatted_buffers_ready(', start)]
prefix = r'''
#include <cassert>
#include <cstdint>
#include <cstring>
#include <utility>
#include <initializer_list>
using UINT = unsigned;
enum { DXGI_FORMAT_UNKNOWN = 0, DXGI_FORMAT_R32_TYPELESS = 39, DXGI_FORMAT_R32_FLOAT = 41,
       D3D12_SRV_DIMENSION_BUFFER = 1, D3D12_UAV_DIMENSION_BUFFER = 1,
       DXGI_FORMAT_R32G32_FLOAT = 16, DXGI_FORMAT_R32G32B32_FLOAT = 6,
       DXGI_FORMAT_R32G32B32A32_FLOAT = 2, DXGI_FORMAT_R16G16_FLOAT = 34, D3D12_BUFFER_SRV_FLAG_NONE = 0,
       D3D12_BUFFER_SRV_FLAG_RAW = 1, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING = 0x1688 };
struct BufferDesc { std::uint64_t FirstElement; UINT NumElements, StructureByteStride, Flags; };
struct D3D12_SHADER_RESOURCE_VIEW_DESC { UINT Format, ViewDimension, Shader4ComponentMapping; BufferDesc Buffer; };
struct D3D12_UNORDERED_ACCESS_VIEW_DESC { UINT Format, ViewDimension; };
static_assert(sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC) == 40);
struct ViewRecord { UINT slot, desc_bytes; unsigned char desc[64]; } record;
struct FormattedViewDetails { bool present = false; UINT format = 0, mapping = 0, dimension = 0, flags = 0, stride = 0; };
constexpr UINT view_token_magic = 123;
bool token_view(std::uint32_t*, ViewRecord& out) { out = record; return true; }
namespace x2w_startup {
UINT synthesized_format;
const char* view_word3(const D3D12_SHADER_RESOURCE_VIEW_DESC& view, std::uint32_t& word) {
    synthesized_format = view.Format;
    if (view.ViewDimension != D3D12_SRV_DIMENSION_BUFFER || view.Buffer.Flags || view.Buffer.StructureByteStride ||
        (view.Format != DXGI_FORMAT_R32_FLOAT && view.Format != DXGI_FORMAT_R32G32_FLOAT &&
         view.Format != DXGI_FORMAT_R32G32B32_FLOAT && view.Format != DXGI_FORMAT_R32G32B32A32_FLOAT &&
         view.Format != DXGI_FORMAT_R16G16_FLOAT))
        return "not a typed buffer view";
    word = view.Shader4ComponentMapping; return nullptr;
}
unsigned formatted_buffer_code(unsigned) { return 0; }
bool formatted_buffer_supported(unsigned) { return true; }
const char* descriptor_word3_refusal(unsigned) { return nullptr; }
}
'''
suffix = r'''
int main() {
    std::uint32_t words[8] = {view_token_magic}, format = 0;
    D3D12_SHADER_RESOURCE_VIEW_DESC view{};
    view.Format = DXGI_FORMAT_R32_TYPELESS; view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    view.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    record.slot = 18; record.desc_bytes = sizeof(view);
    auto run = [&]() { std::memcpy(record.desc, &view, sizeof(view));
        return formatted_buffer_word3(words, format); };
    FormattedViewDetails details;
    std::memcpy(record.desc, &view, sizeof(view));
    assert(formatted_buffer_word3(words, format, &details));
    assert(details.dimension == D3D12_SRV_DIMENSION_BUFFER && details.flags == 0 && details.stride == 0);
    view.Buffer.StructureByteStride = 16; view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    std::memcpy(record.desc, &view, sizeof(view));
    assert(!formatted_buffer_word3(words, format, &details));
    assert(details.flags == D3D12_BUFFER_SRV_FLAG_RAW && details.stride == 16);
    view.Buffer.StructureByteStride = 0; view.Buffer.Flags = 0;
    assert(run()); // Non-raw typeless must remain refused.
    view.Format = DXGI_FORMAT_UNKNOWN; view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    assert(run()); // UNKNOWN remains refused even with the raw flag.
    view.Buffer.Flags = 0;
    for (auto pair : {std::pair<UINT, UINT>{4, DXGI_FORMAT_R32_FLOAT}, {8, DXGI_FORMAT_R32G32_FLOAT},
                      {12, DXGI_FORMAT_R32G32B32_FLOAT}, {16, DXGI_FORMAT_R32G32B32A32_FLOAT}}) {
        view.Buffer.StructureByteStride = pair.first;
        assert(!run() && x2w_startup::synthesized_format == pair.second);
        assert(words[3] == D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
    }
    view.Buffer.StructureByteStride = 0; assert(run());
    view.Buffer.StructureByteStride = 16; view.Buffer.Flags = 1; assert(run());
    view.Buffer.Flags = 2; assert(run());
    view.Buffer.Flags = 0; view.Buffer.StructureByteStride = 20; assert(run());
    view.Buffer.StructureByteStride = 164;
    assert(std::strcmp(run(), "unsupported structured buffer stride") == 0);
    view.Format = DXGI_FORMAT_R16G16_FLOAT; view.ViewDimension = 2;
    std::memcpy(record.desc, &view, sizeof(view));
    assert(std::strcmp(formatted_buffer_word3(words, format, &details), "not a typed buffer view") == 0);
    assert(details.format == 34 && details.mapping == 0x1688 && details.dimension == 2 &&
           details.flags == 0 && details.stride == 0);
    view.Format = DXGI_FORMAT_UNKNOWN;
    view.Buffer.StructureByteStride = 16; view.ViewDimension = 2; assert(run());
    view.ViewDimension = D3D12_SRV_DIMENSION_BUFFER; view.Buffer.StructureByteStride = 0;
    view.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    view.Format = DXGI_FORMAT_R32_TYPELESS;
    assert(!run() && words[3] == D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING);
    view.ViewDimension = 2; assert(run());
    record.desc_bytes = sizeof(view) - 1; assert(run());
}
'''
# Exercise the actual view-token range calculation.
range_start = source.index('if (view.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && resource && resource->own().title_memory)')
range_end = source.index('\n            }', range_start)
range_code = source[range_start:range_end]
range_prefix = r'''
#include <cassert>
#include <cstdint>
#include <cstddef>
using UINT = unsigned; using u64 = std::uint64_t;
enum { DXGI_FORMAT_R32_TYPELESS = 39, DXGI_FORMAT_R32_FLOAT = 41, D3D12_SRV_DIMENSION_BUFFER = 1 };
struct BufferDesc { u64 FirstElement; UINT NumElements, StructureByteStride; };
struct View { UINT Format, ViewDimension; BufferDesc Buffer; };
struct Memory { void* title_memory; };
struct Wrapper { Memory memory; Memory& own() { return memory; } };
namespace x2w_startup { UINT typed_buffer_format_bytes(UINT) { return 4; } }
void check(UINT stride) {
    std::uint32_t data[128] = {};
    data[(stride ? stride : 4) / 4] = 0x3fc00000;
    Wrapper wrapper{{data}}; Wrapper* resource = &wrapper;
    View view{stride ? 0u : UINT(DXGI_FORMAT_R32_TYPELESS), D3D12_SRV_DIMENSION_BUFFER, {1, 3, stride}};
    std::size_t bytes = 0; u64 address = 0;
    UINT strides[1]{}; int i = 0;
'''
range_suffix = r'''
    assert(bytes == 3 * (stride ? stride : 4) && strides[0] == (stride ? stride : 4));
    assert(address == reinterpret_cast<u64>(data) + (stride ? stride : 4));
    assert(*reinterpret_cast<const std::uint32_t*>(address) == 0x3fc00000);
}
int main() { check(0); check(4); check(16); check(164); }
'''
with tempfile.TemporaryDirectory() as temp:
    cpp = Path(temp) / 'test.cpp'
    exe = Path(temp) / 'test'
    cpp.write_text(prefix + function + suffix)
    subprocess.run(['c++', '-std=c++17', str(cpp), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
    cpp.write_text(range_prefix + range_code + range_suffix)
    subprocess.run(['c++', '-std=c++17', str(cpp), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print('formatted raw SRV checks passed')
