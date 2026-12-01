// D3D12 cs_5_0 dispatch + boundary tests for x2w_startup::indexed_indirect_guard
// (src/startup_stubs/indexed_indirect_guard.h, Refs #1149, #2252).
//
// The guard validates the desktop GPU buffers behind an indexed indirect draw
// before ExecuteIndirect: argument alignment and size, index element size and
// alignment, draw count / instance count / start-instance bounds, and a
// per-index base-vertex adjustment that must not underflow, overflow or run
// past the vertex count. Each case uploads one Bounds cbuffer, one guest_args
// buffer and one guest_indices buffer, clears the verified buffer to a
// sentinel, dispatches guard() once, and reads back words 0..6 of verified:
// [valid, base, count, instances, start, base, start_instance]. A refused
// draw writes only word 0 (0); the other words stay at the sentinel, which
// pins that the guard returned early instead of writing arguments.
//
// Usage: startup_indexed_indirect_guard_check <warp|hardware> [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero, so
// a WILL_FAIL mutation control fails loudly instead of passing silently.
// Hardware mode honors XBOX2WINDOWS_ADAPTER and exits 77 when no hardware
// adapter is available; WARP never skips.

#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

#include "startup_stubs/indexed_indirect_guard.h"
#include "xmem_test_device.h"

namespace {
using Microsoft::WRL::ComPtr;

constexpr std::uint32_t kSentinel = 0xDEADBEEFu;
constexpr std::uint32_t kVerifiedWords = 7;
constexpr std::uint32_t kVerifiedBytes = 256;
constexpr std::uint32_t kBoundsBytes = 256;  // CBV size must be a multiple of 256.
constexpr std::uint32_t kArgsBytes = 64;
constexpr std::uint32_t kIndexBytes = 16392;  // 4098 u32 indices, the largest count_bounds fixture.

int g_failures = 0;

bool check(HRESULT hr, const char* stage)
{
    if (SUCCEEDED(hr)) return true;
    std::fprintf(stderr, "%s failed: 0x%08lx\n", stage, static_cast<unsigned long>(hr));
    return false;
}

void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    list->ResourceBarrier(1, &barrier);
}

ComPtr<ID3D12Resource> make_buffer(ID3D12Device* device, UINT64 bytes, D3D12_HEAP_TYPE heap,
                                   D3D12_RESOURCE_STATES state, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_HEAP_PROPERTIES props{};
    props.Type = heap;
    props.CreationNodeMask = props.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = desc.SampleDesc.Count = 1;
    desc.DepthOrArraySize = desc.MipLevels = static_cast<UINT16>(1);
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    ComPtr<ID3D12Resource> buffer;
    if (!check(device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                               IID_PPV_ARGS(&buffer)), "CreateCommittedResource")) {
        return nullptr;
    }
    return buffer;
}

// Map the whole buffer, write `bytes` at `offset`, unmap the written range.
bool upload(ID3D12Resource* buffer, const void* data, std::size_t bytes, std::size_t offset = 0)
{
    const D3D12_RANGE no_read{0, 0};
    void* mapped = nullptr;
    if (!check(buffer->Map(0, &no_read, &mapped), "Map upload buffer")) return false;
    std::memcpy(static_cast<char*>(mapped) + offset, data, bytes);
    const D3D12_RANGE written{offset, offset + bytes};
    buffer->Unmap(0, &written);
    return true;
}

bool upload_zeroed(ID3D12Resource* buffer, const void* data, std::size_t bytes, std::size_t total)
{
    const D3D12_RANGE no_read{0, 0};
    void* mapped = nullptr;
    if (!check(buffer->Map(0, &no_read, &mapped), "Map upload buffer")) return false;
    std::memset(mapped, 0, total);
    if (data != nullptr && bytes != 0) std::memcpy(mapped, data, bytes);
    const D3D12_RANGE written{0, total};
    buffer->Unmap(0, &written);
    return true;
}

struct Runner {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso;
    ComPtr<ID3D12Resource> bounds;
    ComPtr<ID3D12Resource> args;
    ComPtr<ID3D12Resource> indices;
    ComPtr<ID3D12Resource> staging;
    ComPtr<ID3D12Resource> verified;
    ComPtr<ID3D12Resource> readback;
    D3D12_RESOURCE_STATES verified_state = D3D12_RESOURCE_STATE_COMMON;
    UINT64 fence_value = 0;
    HANDLE event = nullptr;

    ~Runner()
    {
        if (event != nullptr) CloseHandle(event);
    }

    bool init(ComPtr<ID3D12Device> created)
    {
        device = created;
        if (!device) return false;

        ComPtr<ID3DBlob> code, errors;
        const HRESULT compile = D3DCompile(x2w_startup::indexed_indirect_guard,
                                           sizeof(x2w_startup::indexed_indirect_guard) - 1, nullptr, nullptr, nullptr,
                                           "guard", "cs_5_0", 0, 0, &code, &errors);
        if (FAILED(compile)) {
            if (errors) std::fprintf(stderr, "%s\n", static_cast<const char*>(errors->GetBufferPointer()));
            std::fprintf(stderr, "FAIL: D3DCompile guard cs_5_0 failed: 0x%08lx\n",
                         static_cast<unsigned long>(compile));
            return false;
        }

        // b0 CBV, t0 SRV, t1 SRV, u0 UAV as root descriptors: no descriptor
        // heap is needed for a single dispatch.
        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor.ShaderRegister = 0;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].Descriptor.ShaderRegister = 0;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[2].Descriptor.ShaderRegister = 1;
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[3].Descriptor.ShaderRegister = 0;
        D3D12_ROOT_SIGNATURE_DESC root_desc{};
        root_desc.NumParameters = 4;
        root_desc.pParameters = params;
        root_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ComPtr<ID3DBlob> serialized, serialize_errors;
        if (FAILED(D3D12SerializeRootSignature(&root_desc, D3D_ROOT_SIGNATURE_VERSION_1, &serialized,
                                               &serialize_errors))) {
            if (serialize_errors)
                std::fprintf(stderr, "%s\n", static_cast<const char*>(serialize_errors->GetBufferPointer()));
            std::fprintf(stderr, "FAIL: D3D12SerializeRootSignature failed\n");
            return false;
        }
        if (!check(device->CreateRootSignature(0, serialized->GetBufferPointer(), serialized->GetBufferSize(),
                                               IID_PPV_ARGS(&root)), "CreateRootSignature")) {
            return false;
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc{};
        pso_desc.pRootSignature = root.Get();
        pso_desc.CS = {code->GetBufferPointer(), code->GetBufferSize()};
        if (!check(device->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&pso)),
                   "CreateComputePipelineState")) {
            return false;
        }

        const D3D12_COMMAND_QUEUE_DESC queue_desc{};
        if (!check(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue") ||
            !check(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)),
                   "CreateCommandAllocator") ||
            !check(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), pso.Get(),
                                            IID_PPV_ARGS(&list)), "CreateCommandList") ||
            !check(list->Close(), "Close initial command list") ||
            !check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence")) {
            return false;
        }
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (event == nullptr) {
            std::fprintf(stderr, "FAIL: CreateEvent failed, GetLastError=%lu\n",
                         static_cast<unsigned long>(GetLastError()));
            return false;
        }

        bounds = make_buffer(device.Get(), kBoundsBytes, D3D12_HEAP_TYPE_UPLOAD,
                             D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        args = make_buffer(device.Get(), kArgsBytes, D3D12_HEAP_TYPE_UPLOAD,
                           D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        indices = make_buffer(device.Get(), kIndexBytes, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        staging = make_buffer(device.Get(), kVerifiedBytes, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        verified = make_buffer(device.Get(), kVerifiedBytes, D3D12_HEAP_TYPE_DEFAULT,
                               D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        readback = make_buffer(device.Get(), kVerifiedBytes, D3D12_HEAP_TYPE_READBACK,
                               D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        return bounds && args && indices && staging && verified && readback;
    }

    bool wait()
    {
        ++fence_value;
        if (!check(queue->Signal(fence.Get(), fence_value), "Signal completion fence")) return false;
        if (!check(fence->SetEventOnCompletion(fence_value, event), "SetEventOnCompletion")) return false;
        if (WaitForSingleObject(event, 10000) != WAIT_OBJECT_0) {
            std::fprintf(stderr, "FAIL: GPU did not complete the dispatch within 10s\n");
            return false;
        }
        return check(device->GetDeviceRemovedReason(), "GPU completion");
    }
};

struct Spec {
    const char* name;
    std::uint32_t arg_offset, arg_size, index_offset, index_size, index_backing_size, index_element_size, vertices;
    std::uint32_t count, instances, start_index, base, start_instance;
    std::uint32_t index_words[8];
    std::uint32_t index_word_count;
    bool expect_valid;
};

bool dispatch(Runner& r, const Spec& spec, std::uint32_t count, std::uint32_t out[kVerifiedWords])
{
    const std::uint32_t bound_words[8] = {spec.arg_offset, spec.arg_size, spec.index_offset,
                                          spec.index_size, spec.index_backing_size,
                                          spec.index_element_size, spec.vertices, 0};
    const std::uint32_t arg_words[4] = {count, spec.instances, spec.start_index, spec.base};
    std::uint32_t sentinel_words[kVerifiedBytes / 4];
    for (std::uint32_t& word : sentinel_words) word = kSentinel;

    if (!upload_zeroed(r.bounds.Get(), bound_words, sizeof(bound_words), kBoundsBytes) ||
        !upload_zeroed(r.args.Get(), nullptr, 0, kArgsBytes) ||
        !upload_zeroed(r.indices.Get(), nullptr, 0, kIndexBytes) ||
        !upload_zeroed(r.staging.Get(), sentinel_words, sizeof(sentinel_words), kVerifiedBytes)) {
        return false;
    }
    // The draw arguments sit at arg_offset & ~3, where the guard's
    // aligned-down Load4 reads them; the start instance sits 16 bytes
    // past that base. For the aligned cases arg_offset is 0, so this is
    // the usual layout. For a misaligned arg_offset (refuse_arg_align,
    // [1:0] and reads at arg_offset & ~3, so upload at that aligned-down
    // base instead: Load4(2) then reads the valid {3, 1, 0, 0}, and
    // dropping the alignment clause makes the guard accept the draw
    // (verified[0] = 1), which is what kills arg_align_mut. Uploading
    // only at offset 2 would instead read {0x00030000, ...} (count >
    // 4096), so the mutant would still refuse and survive.
    const std::uint32_t arg_base = spec.arg_offset & ~3u;
    if (!upload(r.args.Get(), arg_words, sizeof(arg_words), arg_base) ||
        !upload(r.args.Get(), &spec.start_instance, sizeof(spec.start_instance), arg_base + 16) ||
        !upload(r.indices.Get(), spec.index_words, spec.index_word_count * 4, 0)) {
        return false;
    }

    if (!check(r.allocator->Reset(), "Reset command allocator") ||
        !check(r.list->Reset(r.allocator.Get(), r.pso.Get()), "Reset command list")) {
        return false;
    }
    transition(r.list.Get(), r.verified.Get(), r.verified_state, D3D12_RESOURCE_STATE_COPY_DEST);
    r.list->CopyBufferRegion(r.verified.Get(), 0, r.staging.Get(), 0, kVerifiedBytes);
    transition(r.list.Get(), r.verified.Get(), D3D12_RESOURCE_STATE_COPY_DEST,
               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    r.list->SetPipelineState(r.pso.Get());
    r.list->SetComputeRootSignature(r.root.Get());
    r.list->SetComputeRootConstantBufferView(0, r.bounds->GetGPUVirtualAddress());
    r.list->SetComputeRootShaderResourceView(1, r.args->GetGPUVirtualAddress());
    r.list->SetComputeRootShaderResourceView(2, r.indices->GetGPUVirtualAddress());
    r.list->SetComputeRootUnorderedAccessView(3, r.verified->GetGPUVirtualAddress());
    r.list->Dispatch(1, 1, 1);
    transition(r.list.Get(), r.verified.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
               D3D12_RESOURCE_STATE_COPY_SOURCE);
    r.list->CopyBufferRegion(r.readback.Get(), 0, r.verified.Get(), 0, kVerifiedWords * 4);
    r.verified_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    if (!check(r.list->Close(), "Close command list")) return false;
    ID3D12CommandList* submitted[]{r.list.Get()};
    r.queue->ExecuteCommandLists(1, submitted);
    if (!r.wait()) return false;

    const D3D12_RANGE read_range{0, kVerifiedWords * 4};
    void* mapped = nullptr;
    if (!check(r.readback->Map(0, &read_range, &mapped), "Map readback buffer")) return false;
    std::memcpy(out, mapped, kVerifiedWords * 4);
    const D3D12_RANGE no_write{0, 0};
    r.readback->Unmap(0, &no_write);
    return true;
}

void expect_valid(Runner& r, const Spec& spec, std::uint32_t count)
{
    std::uint32_t out[kVerifiedWords]{};
    if (!dispatch(r, spec, count, out)) {
        std::fprintf(stderr, "FAIL: %s: dispatch failed\n", spec.name);
        ++g_failures;
        return;
    }
    const std::uint32_t expected[kVerifiedWords] = {1, spec.base, count, spec.instances,
                                                    spec.start_index, spec.base, spec.start_instance};
    for (std::uint32_t i = 0; i < kVerifiedWords; ++i) {
        if (out[i] != expected[i]) {
            std::fprintf(stderr, "FAIL: %s: verified[%u] = 0x%08x, expected 0x%08x\n", spec.name, i, out[i],
                         expected[i]);
            ++g_failures;
            return;
        }
    }
}

void expect_refused(Runner& r, const Spec& spec, std::uint32_t count)
{
    std::uint32_t out[kVerifiedWords]{};
    if (!dispatch(r, spec, count, out)) {
        std::fprintf(stderr, "FAIL: %s: dispatch failed\n", spec.name);
        ++g_failures;
        return;
    }
    if (out[0] != 0) {
        std::fprintf(stderr, "FAIL: %s: verified[0] = 0x%08x, expected 0 (refused)\n", spec.name, out[0]);
        ++g_failures;
        return;
    }
    for (std::uint32_t i = 1; i < kVerifiedWords; ++i) {
        if (out[i] != kSentinel) {
            std::fprintf(stderr, "FAIL: %s: verified[%u] = 0x%08x, expected sentinel 0x%08x (early return)\n",
                         spec.name, i, out[i], kSentinel);
            ++g_failures;
            return;
        }
    }
}

// One valid draw per element size. valid_u16_high_low uses index_offset 2 so
// the first index comes from the high half of word 0 ((at & 2) * 8 == 16)
// and the next two from the low and high halves of word 1; the low half of
// word 0 holds a large value that only the shifted read avoids.
const Spec kValidU16HighLow = {"valid_u16_high_low", 0, 20, 2, 6, 8, 2, 100,
                               3, 1, 0, 0, 0, {0x0002BEEFu, 0x00040003u}, 2, true};
const Spec kValidU32NegBase = {"valid_u32_neg_base", 0, 20, 0, 12, 12, 4, 100,
                               3, 1, 0, 0xFFFFFFFEu, 0, {2, 3, 4}, 3, true};
const Spec kRefuseArgAlign = {"refuse_arg_align", 2, 24, 0, 12, 12, 4, 100,
                              3, 1, 0, 0, 0, {2, 3, 4}, 3, false};
const Spec kRefuseArgOob = {"refuse_arg_oob", 0, 16, 0, 12, 12, 4, 100,
                            3, 1, 0, 0, 0, {2, 3, 4}, 3, false};
const Spec kRefuseElemSize = {"refuse_elem_size", 0, 20, 0, 12, 12, 1, 100,
                              3, 1, 0, 0, 0, {2, 3, 4}, 3, false};
const Spec kRefuseIndexAlign = {"refuse_index_align", 0, 20, 2, 12, 16, 4, 100,
                                3, 1, 0, 0, 0, {2, 3, 4}, 3, false};
// 4098 u32 indices, so only the count bound (not the start-index bound)
// refuses count 4098; counts 2 and 4 are refused by the lower bound and
// the % 3 rule.
const Spec kRefuseCountBounds = {"refuse_count_bounds", 0, 20, 0, 16392, 16392, 4, 100,
                                 0, 1, 0, 0, 0, {0, 0, 0}, 3, false};
const Spec kRefuseInstanceNonone = {"refuse_instance_nonone", 0, 20, 0, 12, 12, 4, 100,
                                    3, 2, 0, 0, 0, {2, 3, 4}, 3, false};
const Spec kRefuseStartInstance = {"refuse_start_instance", 0, 20, 0, 12, 12, 4, 100,
                                   3, 1, 0, 0, 1, {2, 3, 4}, 3, false};
// vertices is UINT_MAX so only the negative-base underflow clause (not the
// vertices clause) refuses: the wrapped adjusteds 0xFFFFFFFD, 0xFFFFFFFB,
// 0xFFFFFFFB are all below UINT_MAX. The first index (2) is the trigger;
// the trailing zeros keep the later adjusteds below UINT_MAX too.
const Spec kRefuseNegBaseUnderflow = {"refuse_neg_base_underflow", 0, 20, 0, 12, 12, 4, 0xFFFFFFFFu,
                                      3, 1, 0, 0xFFFFFFFBu, 0, {2, 0, 0}, 3, false};
const Spec kRefusePosBaseOverflow = {"refuse_pos_base_overflow", 0, 20, 0, 12, 12, 4, 100,
                                     3, 1, 0, 0x7FFFFFFFu, 0, {0x80000001u, 0, 0}, 3, false};
const Spec kRefuseVertexOob = {"refuse_vertex_oob", 0, 20, 0, 12, 12, 4, 3,
                               3, 1, 0, 0, 0, {2, 3, 4}, 3, false};

struct Case {
    const char* name;
    void (*run)(Runner&);
};

void run_valid_u16_high_low(Runner& r) { expect_valid(r, kValidU16HighLow, kValidU16HighLow.count); }
void run_valid_u32_neg_base(Runner& r) { expect_valid(r, kValidU32NegBase, kValidU32NegBase.count); }
void run_refuse_arg_align(Runner& r) { expect_refused(r, kRefuseArgAlign, kRefuseArgAlign.count); }
void run_refuse_arg_oob(Runner& r) { expect_refused(r, kRefuseArgOob, kRefuseArgOob.count); }
void run_refuse_elem_size(Runner& r) { expect_refused(r, kRefuseElemSize, kRefuseElemSize.count); }
void run_refuse_index_align(Runner& r) { expect_refused(r, kRefuseIndexAlign, kRefuseIndexAlign.count); }
void run_refuse_count_bounds(Runner& r)
{
    // Below the minimum, not a multiple of 3, above the maximum: each count
    // must refuse on its own clause.
    for (const std::uint32_t count : {2u, 4u, 4098u}) expect_refused(r, kRefuseCountBounds, count);
}
void run_refuse_instance_nonone(Runner& r)
{
    expect_refused(r, kRefuseInstanceNonone, kRefuseInstanceNonone.count);
}
void run_refuse_start_instance(Runner& r)
{
    expect_refused(r, kRefuseStartInstance, kRefuseStartInstance.count);
}
void run_refuse_neg_base_underflow(Runner& r)
{
    expect_refused(r, kRefuseNegBaseUnderflow, kRefuseNegBaseUnderflow.count);
}
void run_refuse_pos_base_overflow(Runner& r)
{
    expect_refused(r, kRefusePosBaseOverflow, kRefusePosBaseOverflow.count);
}
void run_refuse_vertex_oob(Runner& r) { expect_refused(r, kRefuseVertexOob, kRefuseVertexOob.count); }

const Case kCases[] = {
    {"valid_u16_high_low", run_valid_u16_high_low},
    {"valid_u32_neg_base", run_valid_u32_neg_base},
    {"refuse_arg_align", run_refuse_arg_align},
    {"refuse_arg_oob", run_refuse_arg_oob},
    {"refuse_elem_size", run_refuse_elem_size},
    {"refuse_index_align", run_refuse_index_align},
    {"refuse_count_bounds", run_refuse_count_bounds},
    {"refuse_instance_nonone", run_refuse_instance_nonone},
    {"refuse_start_instance", run_refuse_start_instance},
    {"refuse_neg_base_underflow", run_refuse_neg_base_underflow},
    {"refuse_pos_base_overflow", run_refuse_pos_base_overflow},
    {"refuse_vertex_oob", run_refuse_vertex_oob},
};

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2 || (std::strcmp(argv[1], "warp") != 0 && std::strcmp(argv[1], "hardware") != 0)) {
        std::fprintf(stderr, "FAIL: usage: startup_indexed_indirect_guard_check <warp|hardware> [<case>]\n");
        return 1;
    }
    const bool warp = std::strcmp(argv[1], "warp") == 0;
    const char* wanted = nullptr;
    if (argc == 3) {
        wanted = argv[2];
    } else if (argc == 4 && std::strcmp(argv[2], "--case") == 0) {
        wanted = argv[3];
    } else if (argc != 2) {
        std::fprintf(stderr, "FAIL: usage: startup_indexed_indirect_guard_check <warp|hardware> [<case>]\n");
        return 1;
    }

    // One device creation: a filter that matches no adapter is a failure
    // (exit 1), a missing hardware adapter is a skip (exit 77), and a WARP
    // failure is never reported as a skip.
    bool unmatched = false;
    ComPtr<ID3D12Device> device = create_device(warp, unmatched);
    if (unmatched) {
        std::fprintf(stderr, "FAIL: no D3D12 hardware adapter matches XBOX2WINDOWS_ADAPTER\n");
        return 1;
    }
    if (!device) {
        if (warp) {
            std::fprintf(stderr, "FAIL: WARP device unavailable\n");
            return 1;
        }
        std::fputs("No physical D3D12 adapter available\n", stderr);
        return 77;
    }

    Runner runner;
    if (!runner.init(device)) {
        std::fprintf(stderr, "FAIL: D3D12 setup failed\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run(runner);
        ++ran;
        if (g_failures == before) std::printf("PASS: startup_indexed_indirect_guard %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: startup_indexed_indirect_guard: %d failure(s) in %d case(s)\n", g_failures,
                     ran);
        return 1;
    }
    std::printf("PASS: startup_indexed_indirect_guard: %d/%d cases passed\n", ran, ran);
    return 0;
}
