#include "native_buffer_store_view.h"
#include <cstdio>
#include <limits>

int main()
{
    const x2w::ComputeViewBinding binding{x2w::ComputeViewKind::raw_buffer_uav, 0, 32, 0, 4};
    D3D12_UNORDERED_ACCESS_VIEW_DESC view{DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER};
    view.Buffer.FirstElement = 4;
    view.Buffer.NumElements = 16;
    view.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    const auto valid = [&](D3D12_UNORDERED_ACCESS_VIEW_DESC v, UINT64 bytes) {
        return x2w::native_buffer_store_view(binding, v, bytes);
    };
    if (!valid(view, 128) || valid(view, 79)) return 1;
    auto last = view;
    last.Buffer.FirstElement = 16;
    if (!valid(last, 128) || valid(last, 127)) return 2;
    auto invalid = view;
    invalid.Buffer.FirstElement = 5;
    if (valid(invalid, 128)) return 3;
    invalid = view;
    invalid.Buffer.FirstElement = (std::numeric_limits<UINT64>::max)() - 3;
    if (valid(invalid, 128)) return 4;
    invalid = view;
    invalid.Buffer.NumElements = 0;
    if (valid(invalid, 128)) return 5;
    invalid.Buffer.NumElements = 29;
    if (valid(invalid, 128)) return 6;
    invalid = view;
    invalid.Buffer.CounterOffsetInBytes = 4096;
    if (valid(invalid, 128)) return 7;
    invalid = view;
    invalid.Buffer.StructureByteStride = 4;
    if (valid(invalid, 128)) return 8;
    invalid = view;
    invalid.Format = DXGI_FORMAT_R32_UINT;
    if (valid(invalid, 128)) return 9;
    invalid = view;
    invalid.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_NONE;
    if (valid(invalid, 128)) return 10;
    D3D12_UNORDERED_ACCESS_VIEW_DESC structured{DXGI_FORMAT_UNKNOWN, D3D12_UAV_DIMENSION_BUFFER};
    structured.Buffer.NumElements = 4096;
    structured.Buffer.StructureByteStride = 12;
    auto converted = structured;
    if (!x2w::native_buffer_store_view(binding, converted, 49152) ||
        converted.Format != DXGI_FORMAT_R32_TYPELESS || converted.Buffer.FirstElement != 0 ||
        converted.Buffer.NumElements != 12288 || converted.Buffer.StructureByteStride != 0 ||
        converted.Buffer.Flags != D3D12_BUFFER_UAV_FLAG_RAW || converted.Buffer.CounterOffsetInBytes != 0) return 11;
    structured.Buffer.FirstElement = 4;
    converted = structured;
    if (!x2w::native_buffer_store_view(binding, converted, 49200) || converted.Buffer.FirstElement != 12 ||
        converted.Buffer.NumElements != 12288) return 12;
    invalid = structured;
    invalid.Buffer.FirstElement = 10; // 120 bytes is not aligned for a raw UAV.
    if (valid(invalid, 50000)) return 13;
    invalid = structured; invalid.Buffer.StructureByteStride = 6;
    if (valid(invalid, 50000)) return 14;
    invalid = structured; invalid.Buffer.StructureByteStride = 0;
    if (valid(invalid, 50000)) return 15;
    invalid = structured; invalid.Buffer.CounterOffsetInBytes = 4;
    if (valid(invalid, 50000)) return 16;
    invalid = structured; invalid.Buffer.FirstElement = (std::numeric_limits<UINT64>::max)();
    if (valid(invalid, (std::numeric_limits<UINT64>::max)())) return 17;
    if (valid(structured, 49199)) return 18;
    invalid = structured; invalid.Buffer.FirstElement = 0; invalid.Buffer.StructureByteStride = 4;
    invalid.Buffer.NumElements = (1u << D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP) + 1;
    if (valid(invalid, UINT64(invalid.Buffer.NumElements) * 4)) return 19;
    invalid.Buffer.NumElements--;
    if (!valid(invalid, UINT64(invalid.Buffer.NumElements) * 4)) return 20;
    invalid = structured; invalid.Buffer.StructureByteStride = D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES + 4;
    if (valid(invalid, UINT64(invalid.Buffer.NumElements + 4) * invalid.Buffer.StructureByteStride)) return 21;
    invalid = structured; invalid.Buffer.NumElements = 0;
    if (valid(invalid, 50000)) return 22;
    invalid = structured; invalid.Format = DXGI_FORMAT_R32_UINT;
    if (valid(invalid, 50000)) return 23;
    invalid = structured; invalid.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    if (valid(invalid, 50000)) return 24;
    invalid = structured; invalid.Buffer.FirstElement = 5000;
    if (valid(invalid, 50000)) return 25;
    auto root = binding; root.kind = x2w::ComputeViewKind::root_buffer_uav;
    converted = structured;
    if (x2w::native_buffer_store_view(root, converted, 50000)) return 26;
    std::puts("raw buffer view: aligned and exact-end accepted; truncated, unaligned, overflowing, empty, counter, stride, format and flags refused");
    return 0;
}
