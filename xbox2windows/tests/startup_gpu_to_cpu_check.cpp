// GPU-to-CPU census (#3676 item f). Logging and counters only.
//
//   startup_gpu_to_cpu_check <warp|hardware> <map-readback|map-other|copy-dest|resolve-refusal|misattribute>
//
// The stand-in is d3d12_xs.dll through D3D12XboxCreateDevice (X2W_D3D12_PERMISSIVE=1,
// X2W_D3D12_LIST_NOOP=1, X2W_D3D12_RENDER=1, X2W_D3D12_QUERY_SLOTS=1). Counts come from
// x2w_d3d12_gpu_to_cpu_snapshot. Nothing here changes Map's pointer, copy forwarding or a refusal.
//
//   map-readback      Map a slot-27 READBACK resource with no title memory, then a slot-76 READBACK
//                     resource whose title memory is returned without a desktop Map. map_readback
//                     moves for both.
//   map-other         Map a slot-27 DEFAULT resource and a slot-27 UPLOAD resource. map_readback stays.
//   copy-dest         CopyBufferRegion into a slot-76 buffer that carries title memory stays forwarded
//                     (x2w_d3d12_list_copy_stats) and copy_dest_title moves. A zero-byte copy into that
//                     buffer increments dest_title_refusals. Refused CopyResource, CopyTextureRegion and
//                     ResolveSubresource calls into title-memory destinations do too; their valid calls
//                     still forward and count on the forwarded fields. A copy into a slot-27 buffer with
//                     no title memory does not count. After the queue fence the buffer's title bytes are
//                     unchanged.
//   resolve-refusal   With the query slots on, both an unended ResolveQueryData and the title-memory-specific
//                     rejection increment dest_title_refusals; only the latter increments
//                     dest_title_query_refusals. Both leave the destination bytes unchanged.
//   misattribute      Requires the DEFAULT Map to have been counted as readback. The census does not, so
//                     this mode fails.
//
// Exit codes: 0 pass, 1 a check failed, 2 usage, 3 setup failed, 77 no physical adapter.
#include "startup_stubs/gpu_to_cpu_counters.h"

#include <d3d12.h>
#include <dxgi1_6.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" __declspec(dllimport) HRESULT WINAPI D3D12XboxCreateDevice(IUnknown*, const void*, REFIID, void**);
extern "C" __declspec(dllimport) BOOL x2w_d3d12_gpu_to_cpu_snapshot(x2w_startup::GpuToCpuCounts*, SIZE_T);
extern "C" __declspec(dllimport) void x2w_d3d12_list_copy_stats(unsigned*, unsigned*, unsigned*, unsigned*);
extern "C" __declspec(dllimport) void x2w_d3d12_list_copy_texture_stats(LONG*, LONG*);

// Slot 76 gives a committed resource title memory only through this export. It stays off until a case
// asks for title memory, so slot 76 resources created before that have none.
static bool hook_on = false;
static void* hooked = nullptr;
static void* __stdcall fixture_xmem_alloc(SIZE_T size, ULONGLONG)
{
    if (!hook_on || !size) return nullptr;
    hooked = VirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    return hooked;
}
extern "C" __declspec(dllexport) void* __XMemAllocationHooks__[2] = {reinterpret_cast<void*>(&fixture_xmem_alloc), nullptr};

namespace {
using Word = std::uint64_t;
template <class T> Word arg(T* value) { return reinterpret_cast<Word>(value); }
Word invoke(void* object, unsigned index, Word a = 0, Word b = 0, Word c = 0, Word d = 0, Word e = 0, Word f = 0, Word g = 0)
{
    using Slot = Word(WINAPI*)(void*, Word, Word, Word, Word, Word, Word, Word);
    return reinterpret_cast<Slot>((*static_cast<void***>(object))[index])(object, a, b, c, d, e, f, g);
}
bool ok(Word hr) { return SUCCEEDED(static_cast<HRESULT>(hr)); }

constexpr unsigned char title_fill = 0xA5;
constexpr unsigned char upload_fill = 0x5A;

struct Counts {
    long long map_readback = 0, copy_dest_title = 0, resolve_dest_title = 0, dest_title_refusals = 0,
              dest_title_query_refusals = 0;
};
struct CopyCounts {
    unsigned buffers = 0, resources = 0, resolves = 0, refused = 0;
    LONG texture_forwarded = 0, texture_refused = 0;
};

Counts census()
{
    x2w_startup::GpuToCpuCounts raw{};
    if (!x2w_d3d12_gpu_to_cpu_snapshot(&raw, sizeof(raw))) return {};
    return {raw.map_readback, raw.copy_dest_title, raw.resolve_dest_title, raw.dest_title_refusals,
            raw.dest_title_query_refusals};
}
CopyCounts copies()
{
    CopyCounts c;
    x2w_d3d12_list_copy_stats(&c.buffers, &c.resources, &c.resolves, &c.refused);
    x2w_d3d12_list_copy_texture_stats(&c.texture_forwarded, &c.texture_refused);
    return c;
}
bool census_ok()
{
    x2w_startup::GpuToCpuCounts raw{};
    return x2w_d3d12_gpu_to_cpu_snapshot(&raw, sizeof(raw)) == TRUE &&
           x2w_d3d12_gpu_to_cpu_snapshot(&raw, sizeof(raw) - 1) == FALSE;
}

D3D12_RESOURCE_DESC buffer_desc(UINT64 width)
{
    return {D3D12_RESOURCE_DIMENSION_BUFFER, 0, width, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            D3D12_RESOURCE_FLAG_NONE};
}
D3D12_RESOURCE_DESC texture_desc(UINT samples, D3D12_RESOURCE_FLAGS flags)
{
    return {D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 4, 4, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {samples, 0},
            D3D12_TEXTURE_LAYOUT_UNKNOWN, flags};
}

// Device slot 27: committed resource, no title memory.
void* create27(void* device, D3D12_HEAP_TYPE type, const D3D12_RESOURCE_DESC& desc, UINT state)
{
    const D3D12_HEAP_PROPERTIES heap{type};
    void* resource = nullptr;
    const Word hr = invoke(device, 27, arg(&heap), D3D12_HEAP_FLAG_NONE, arg(&desc), state, 0, arg(&__uuidof(ID3D12Resource)),
                           arg(&resource));
    if (!ok(hr))
        std::printf("slot 27 hr=0x%08lx heap=%d\n", static_cast<unsigned long>(hr), static_cast<int>(type));
    return ok(hr) ? resource : nullptr;
}
// Device slot 76. Title memory is whatever the hook returned for this call (null while hook_on is false).
void* create76(void* device, D3D12_HEAP_TYPE type, const D3D12_RESOURCE_DESC& desc, UINT state, const D3D12_CLEAR_VALUE* clear,
               void** title)
{
    hooked = nullptr;
    const D3D12_HEAP_PROPERTIES heap{type};
    void* resource = nullptr;
    const Word hr = invoke(device, 76, arg(&heap), D3D12_HEAP_FLAG_NONE, arg(&desc), state, arg(clear),
                           arg(&__uuidof(ID3D12Resource)), arg(&resource));
    if (title) *title = hooked;
    if (!ok(hr))
        std::printf("slot 76 hr=0x%08lx heap=%d\n", static_cast<unsigned long>(hr), static_cast<int>(type));
    return ok(hr) ? resource : nullptr;
}

Word map_resource(void* resource, void** mapped)
{
    *mapped = nullptr;
    return invoke(resource, 8, 0, 0, arg(mapped));
}

bool line_is(const Counts& c, const char* expect)
{
    x2w_startup::GpuToCpuCounts raw{c.map_readback, c.copy_dest_title, c.resolve_dest_title, c.dest_title_refusals,
                                    c.dest_title_query_refusals};
    char line[320];
    x2w_startup::gpu_to_cpu_line(raw, line, sizeof(line));
    if (std::strcmp(line, expect) == 0) {
        std::puts(line);
        return true;
    }
    std::printf("FAIL: line '%s'\n", line);
    return false;
}

struct Recording {
    void* queue = nullptr;
    void* fence = nullptr;
    void* allocator = nullptr;
    void* list = nullptr;
    Word fence_value = 0;

    bool open(void* device)
    {
        D3D12_COMMAND_QUEUE_DESC queue_desc{};
        const unsigned list_desc[] = {D3D12_COMMAND_LIST_TYPE_DIRECT, 2, 1, 0};
        if (!ok(invoke(device, 8, arg(&queue_desc), arg(&__uuidof(ID3D12CommandQueue)), arg(&queue))) ||
            !ok(invoke(device, 36, 0, 0, arg(&__uuidof(ID3D12Fence)), arg(&fence))) ||
            !ok(invoke(device, 9, D3D12_COMMAND_LIST_TYPE_DIRECT, arg(&__uuidof(ID3D12CommandAllocator)), arg(&allocator))) ||
            !ok(invoke(device, 73, arg(list_desc), arg(allocator), 0, arg(&__uuidof(ID3D12GraphicsCommandList)), arg(&list))) ||
            !ok(invoke(list, 139, arg(allocator))))
            return false;
        return list != nullptr;
    }
    bool submit(void* device)
    {
        if (!ok(invoke(list, 9))) return false;
        void* lists[] = {list};
        invoke(queue, 10, 1, arg(lists));
        if (!ok(invoke(queue, 14, arg(fence), ++fence_value))) return false;
        const auto deadline = GetTickCount64() + 10000;
        while (invoke(fence, 8) < fence_value) {
            if (GetTickCount64() >= deadline) return false;
            Sleep(1);
        }
        return ok(invoke(device, 37));
    }
};

int fail_counts(const char* step, const Counts& got, const Counts& want, const CopyCounts* copied = nullptr,
                 const CopyCounts* copy_want = nullptr)
{
    std::printf("FAIL: %s map_readback %lld (%lld), copy_dest_title %lld (%lld), resolve_dest_title %lld (%lld), "
                "dest_title_refusals %lld (%lld), dest_title_query_refusals %lld (%lld)\n",
                step, got.map_readback, want.map_readback, got.copy_dest_title, want.copy_dest_title, got.resolve_dest_title,
                want.resolve_dest_title, got.dest_title_refusals, want.dest_title_refusals,
                got.dest_title_query_refusals, want.dest_title_query_refusals);
    if (copied && copy_want)
        std::printf("FAIL: %s copies buffers %u (%u), resources %u (%u), resolves %u (%u), refused %u (%u), "
                    "texture forwarded %ld (%ld), texture refused %ld (%ld)\n",
                    step, copied->buffers, copy_want->buffers, copied->resources, copy_want->resources, copied->resolves,
                    copy_want->resolves, copied->refused, copy_want->refused, copied->texture_forwarded,
                    copy_want->texture_forwarded, copied->texture_refused, copy_want->texture_refused);
    return 1;
}
}  // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::puts("usage: startup_gpu_to_cpu_check <warp|hardware> "
                  "<map-readback|map-other|copy-dest|resolve-refusal|misattribute>");
        return 2;
    }
    const bool warp = std::strcmp(argv[1], "warp") == 0;
    if (!warp && std::strcmp(argv[1], "hardware") != 0) return 2;
    const char* mode = argv[2];
    const bool map_readback = std::strcmp(mode, "map-readback") == 0;
    const bool map_other = std::strcmp(mode, "map-other") == 0;
    const bool copy_dest = std::strcmp(mode, "copy-dest") == 0;
    const bool resolve_refusal = std::strcmp(mode, "resolve-refusal") == 0;
    const bool misattribute = std::strcmp(mode, "misattribute") == 0;
    if (!map_readback && !map_other && !copy_dest && !resolve_refusal && !misattribute) return 2;

    SetEnvironmentVariableA("X2W_D3D12_PERMISSIVE", "1");
    SetEnvironmentVariableA("X2W_D3D12_LIST_NOOP", "1");
    SetEnvironmentVariableA("X2W_D3D12_RENDER", "1");
    SetEnvironmentVariableA("X2W_D3D12_QUERY_SLOTS", "1");

    IDXGIFactory6* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return 3;
    IDXGIAdapter* adapter = nullptr;
    if (warp) {
        if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter)))) return 3;
    } else {
        for (UINT n = 0;; ++n) {
            IDXGIAdapter1* candidate = nullptr;
            const HRESULT hr = factory->EnumAdapterByGpuPreference(n, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&candidate));
            if (hr == DXGI_ERROR_NOT_FOUND) return 77;
            if (FAILED(hr)) return 3;
            DXGI_ADAPTER_DESC1 desc{};
            const bool usable = SUCCEEDED(candidate->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
                                SUCCEEDED(D3D12CreateDevice(candidate, D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr));
            if (usable) {
                adapter = candidate;
                break;
            }
            candidate->Release();
        }
    }
    DXGI_ADAPTER_DESC adapter_desc{};
    if (FAILED(adapter->GetDesc(&adapter_desc))) return 3;
    std::printf("adapter=%ls\n", adapter_desc.Description);

    std::array<unsigned char, 64> parameters{};
    void* device = nullptr;
    if (FAILED(D3D12XboxCreateDevice(adapter, parameters.data(), __uuidof(ID3D12Device), &device)) || !census_ok()) return 3;

    const D3D12_RESOURCE_DESC bytes = buffer_desc(256);
    if (map_readback || map_other || misattribute) {
        if (map_readback) {
            void* readback = create27(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
            if (!readback) return 3;
            void* mapped = nullptr;
            if (!ok(map_resource(readback, &mapped)) || !mapped) {
                std::puts("FAIL: slot 27 readback Map");
                return 1;
            }
            Counts got = census();
            if (got.map_readback != 1 || got.copy_dest_title || got.resolve_dest_title || got.dest_title_refusals)
                return fail_counts("slot 27 readback", got, {1, 0, 0, 0});
            hook_on = true;
            void* title = nullptr;
            void* titled = create76(device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, &title);
            hook_on = false;
            if (!titled || !title) return 3;
            std::memset(title, 0x11, 16);
            mapped = nullptr;
            if (!ok(map_resource(titled, &mapped)) || mapped != title || static_cast<unsigned char*>(title)[0] != 0x11) {
                std::puts("FAIL: title-memory readback Map did not return title memory");
                return 1;
            }
            got = census();
            if (got.map_readback != 2 || got.copy_dest_title || got.resolve_dest_title || got.dest_title_refusals)
                return fail_counts("title-memory readback", got, {2, 0, 0, 0});
            if (!line_is(got, "x2w-d3d12 gpu-to-cpu: map_readback 2, copy_dest_title 0, resolve_dest_title 0, "
                              "dest_title_refusals 0, dest_title_query_refusals 0"))
                return 1;
        }
        if (map_other || misattribute) {
            void* plain = create27(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON);
            void* upload = create27(device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
            if (!plain || !upload) return 3;
            const Counts before = census();
            void* mapped = nullptr;
            map_resource(plain, &mapped);
            const Counts after_default = census();
            if (!ok(map_resource(upload, &mapped)) || !mapped) {
                std::puts("FAIL: upload Map");
                return 1;
            }
            const Counts after = census();
            if (misattribute) {
                if (after_default.map_readback != before.map_readback) {
                    std::printf("BUG: default map counted as readback (%lld)\n", after_default.map_readback);
                    return 1;
                }
                std::printf("FAIL: misattribute map_readback stayed %lld\n", after_default.map_readback);
                return 1;
            }
            if (after.map_readback != before.map_readback || after.copy_dest_title != before.copy_dest_title ||
                after.resolve_dest_title != before.resolve_dest_title || after.dest_title_refusals != before.dest_title_refusals)
                return fail_counts("default and upload", after, before);
            if (!line_is(after, "x2w-d3d12 gpu-to-cpu: map_readback 0, copy_dest_title 0, resolve_dest_title 0, "
                                "dest_title_refusals 0, dest_title_query_refusals 0"))
                return 1;
        }
        std::puts("PASS");
        return 0;
    }

    Recording recording;
    if (!recording.open(device)) {
        std::puts("FAIL: recording was not opened");
        return 3;
    }

    if (copy_dest) {
        void* upload = nullptr;
        void* upload_memory = nullptr;
        hook_on = false;
        upload = create76(device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, &upload_memory);
        if (!upload || upload_memory) return 3;
        if (!ok(map_resource(upload, &upload_memory)) || !upload_memory) return 3;
        std::memset(upload_memory, upload_fill, 256);
        invoke(upload, 9, 0, 0);
        void* plain = create27(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON);
        hook_on = true;
        void* title = nullptr;
        void* titled = create76(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON, nullptr, &title);
        hook_on = false;
        if (!plain || !titled || !title) return 3;
        std::memset(title, title_fill, 256);

        Counts before = census();
        CopyCounts copy_before = copies();
        invoke(recording.list, 15, arg(titled), 0, arg(upload), 0, 0);
        Counts got = census();
        CopyCounts copied = copies();
        CopyCounts want_copy = copy_before;
        want_copy.refused += 1;
        Counts want_census = before;
        want_census.dest_title_refusals += 1;
        if (got.copy_dest_title != want_census.copy_dest_title ||
            got.dest_title_refusals != want_census.dest_title_refusals ||
            got.dest_title_query_refusals != want_census.dest_title_query_refusals ||
            copied.refused != want_copy.refused || copied.buffers != copy_before.buffers)
            return fail_counts("zero-byte copy into title memory", got, want_census, &copied, &want_copy);

        invoke(recording.list, 15, arg(plain), 0, arg(upload), 0, 64);
        got = census();
        copied = copies();
        want_copy.buffers += 1;
        if (got.copy_dest_title != want_census.copy_dest_title ||
            got.dest_title_refusals != want_census.dest_title_refusals || copied.buffers != want_copy.buffers)
            return fail_counts("copy into a buffer with no title memory", got, want_census, &copied, &want_copy);

        invoke(recording.list, 15, arg(titled), 0, arg(upload), 0, 64);
        got = census();
        copied = copies();
        want_copy.buffers += 1;
        const Counts want_buffer{before.map_readback, before.copy_dest_title + 1, before.resolve_dest_title,
                                 before.dest_title_refusals + 1, before.dest_title_query_refusals};
        if (got.copy_dest_title != want_buffer.copy_dest_title || got.dest_title_refusals != want_buffer.dest_title_refusals ||
            copied.buffers != want_copy.buffers || copied.refused != want_copy.refused)
            return fail_counts("CopyBufferRegion into title memory", got, want_buffer, &copied, &want_copy);

        const D3D12_RESOURCE_DESC tex = texture_desc(1, D3D12_RESOURCE_FLAG_NONE);
        void* tex_src = create76(device, D3D12_HEAP_TYPE_DEFAULT, tex, D3D12_RESOURCE_STATE_COMMON, nullptr, nullptr);
        hook_on = true;
        void* tex_title = nullptr;
        void* tex_dst = create76(device, D3D12_HEAP_TYPE_DEFAULT, tex, D3D12_RESOURCE_STATE_COMMON, nullptr, &tex_title);
        hook_on = false;
        void* region_src = create76(device, D3D12_HEAP_TYPE_DEFAULT, tex, D3D12_RESOURCE_STATE_COMMON, nullptr, nullptr);
        hook_on = true;
        void* region_title = nullptr;
        void* region_dst = create76(device, D3D12_HEAP_TYPE_DEFAULT, tex, D3D12_RESOURCE_STATE_COMMON, nullptr, &region_title);
        hook_on = false;
        const D3D12_CLEAR_VALUE clear{DXGI_FORMAT_R8G8B8A8_UNORM, {0, 0, 0, 1}};
        void* msaa = create76(device, D3D12_HEAP_TYPE_DEFAULT, texture_desc(4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
                              D3D12_RESOURCE_STATE_COMMON, &clear, nullptr);
        hook_on = true;
        void* resolve_title = nullptr;
        void* resolved = create76(device, D3D12_HEAP_TYPE_DEFAULT, tex, D3D12_RESOURCE_STATE_COMMON, nullptr, &resolve_title);
        hook_on = false;
        if (!tex_src || !tex_dst || !tex_title || !region_src || !region_dst || !region_title || !msaa || !resolved ||
            !resolve_title) {
            std::puts("FAIL: a texture or the multisample source was not created");
            return 3;
        }

        invoke(recording.list, 17, arg(tex_dst), arg(upload));
        got = census();
        copied = copies();
        want_copy.refused += 1;
        want_census = want_buffer;
        want_census.dest_title_refusals += 1;
        if (got.dest_title_refusals != want_census.dest_title_refusals ||
            got.dest_title_query_refusals != want_census.dest_title_query_refusals ||
            copied.resources != want_copy.resources || copied.refused != want_copy.refused)
            return fail_counts("refused CopyResource into title memory", got, want_census, &copied, &want_copy);

        invoke(recording.list, 17, arg(tex_dst), arg(tex_src));
        got = census();
        copied = copies();
        want_copy.resources += 1;
        const Counts want_resource{before.map_readback, before.copy_dest_title + 2, before.resolve_dest_title,
                                   before.dest_title_refusals + 2, before.dest_title_query_refusals};
        if (got.copy_dest_title != want_resource.copy_dest_title || copied.resources != want_copy.resources)
            return fail_counts("CopyResource into title memory", got, want_resource, &copied, &want_copy);

        D3D12_TEXTURE_COPY_LOCATION to{static_cast<ID3D12Resource*>(region_dst), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION from{static_cast<ID3D12Resource*>(region_src), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION same{static_cast<ID3D12Resource*>(region_dst),
                                         D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        invoke(recording.list, 16, arg(&to), 0, 0, 0, arg(&same), 0);
        got = census();
        copied = copies();
        want_copy.texture_refused += 1;
        want_census = want_resource;
        want_census.dest_title_refusals += 1;
        if (got.dest_title_refusals != want_census.dest_title_refusals ||
            got.dest_title_query_refusals != want_census.dest_title_query_refusals ||
            copied.texture_forwarded != want_copy.texture_forwarded ||
            copied.texture_refused != want_copy.texture_refused)
            return fail_counts("refused CopyTextureRegion into title memory", got, want_census, &copied, &want_copy);

        invoke(recording.list, 16, arg(&to), 0, 0, 0, arg(&from), 0);
        got = census();
        copied = copies();
        want_copy.texture_forwarded += 1;
        const Counts want_region{before.map_readback, before.copy_dest_title + 3, before.resolve_dest_title,
                                 before.dest_title_refusals + 3, before.dest_title_query_refusals};
        if (got.copy_dest_title != want_region.copy_dest_title || copied.texture_forwarded != want_copy.texture_forwarded)
            return fail_counts("CopyTextureRegion into title memory", got, want_region, &copied, &want_copy);

        invoke(recording.list, 19, arg(resolved), 0, arg(tex_src), 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        got = census();
        copied = copies();
        want_copy.refused += 1;
        want_census = want_region;
        want_census.dest_title_refusals += 1;
        if (got.dest_title_refusals != want_census.dest_title_refusals ||
            got.dest_title_query_refusals != want_census.dest_title_query_refusals ||
            copied.resolves != want_copy.resolves || copied.refused != want_copy.refused)
            return fail_counts("refused ResolveSubresource into title memory", got, want_census, &copied, &want_copy);

        invoke(recording.list, 19, arg(resolved), 0, arg(msaa), 0, DXGI_FORMAT_R8G8B8A8_UNORM);
        got = census();
        copied = copies();
        want_copy.resolves += 1;
        const Counts want_resolve{before.map_readback, before.copy_dest_title + 3, before.resolve_dest_title + 1,
                                  before.dest_title_refusals + 4, before.dest_title_query_refusals};
        if (got.resolve_dest_title != want_resolve.resolve_dest_title || got.copy_dest_title != want_resolve.copy_dest_title ||
            copied.resolves != want_copy.resolves || got.map_readback != before.map_readback)
            return fail_counts("ResolveSubresource into title memory", got, want_resolve, &copied, &want_copy);

        if (!recording.submit(device)) {
            std::puts("FAIL: copy submission");
            return 1;
        }
        void* mapped = nullptr;
        if (!ok(map_resource(titled, &mapped)) || mapped != title ||
            std::memcmp(title, std::vector<unsigned char>(256, title_fill).data(), 256) != 0) {
            std::puts("FAIL: title memory changed after the forwarded copy");
            return 1;
        }
        got = census();
        if (got.map_readback != want_resolve.map_readback || got.copy_dest_title != want_resolve.copy_dest_title ||
            got.resolve_dest_title != want_resolve.resolve_dest_title || got.dest_title_refusals != want_resolve.dest_title_refusals)
            return fail_counts("map of the copy destination", got, want_resolve);
        if (!line_is(got, "x2w-d3d12 gpu-to-cpu: map_readback 0, copy_dest_title 3, resolve_dest_title 1, "
                          "dest_title_refusals 4, dest_title_query_refusals 0"))
            return 1;
        std::puts("PASS");
        return 0;
    }

    hook_on = true;
    void* title = nullptr;
    void* titled = create76(device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON, nullptr, &title);
    hook_on = false;
    if (!titled || !title) return 3;
    std::memset(title, title_fill, 256);
    const D3D12_QUERY_HEAP_DESC heap_desc{D3D12_QUERY_HEAP_TYPE_OCCLUSION, 1, 0};
    void* heap = nullptr;
    if (!ok(invoke(device, 39, arg(&heap_desc), arg(&__uuidof(ID3D12QueryHeap)), arg(&heap))) || !heap) return 3;
    const Counts before = census();
    const CopyCounts copy_before = copies();
    invoke(recording.list, 30, arg(heap), D3D12_QUERY_TYPE_OCCLUSION, 0, 1, arg(titled), 0);
    const Counts before_end = census();
    const Counts want_before_end{before.map_readback, before.copy_dest_title, before.resolve_dest_title,
                                 before.dest_title_refusals + 1, before.dest_title_query_refusals};
    if (before_end.dest_title_refusals != want_before_end.dest_title_refusals ||
        before_end.dest_title_query_refusals != want_before_end.dest_title_query_refusals)
        return fail_counts("ResolveQueryData without an ended query into title memory", before_end, want_before_end);

    invoke(recording.list, 28, arg(heap), D3D12_QUERY_TYPE_OCCLUSION, 0);
    invoke(recording.list, 29, arg(heap), D3D12_QUERY_TYPE_OCCLUSION, 0);
    invoke(recording.list, 30, arg(heap), D3D12_QUERY_TYPE_OCCLUSION, 0, 1, arg(titled), 0);
    const Counts got = census();
    const CopyCounts copied = copies();
    const Counts want_refusal{before.map_readback, before.copy_dest_title, before.resolve_dest_title,
                              before.dest_title_refusals + 2, before.dest_title_query_refusals + 1};
    if (got.dest_title_refusals != want_refusal.dest_title_refusals || got.copy_dest_title != want_refusal.copy_dest_title ||
        got.resolve_dest_title != want_refusal.resolve_dest_title ||
        got.dest_title_query_refusals != want_refusal.dest_title_query_refusals ||
        copied.resolves != copy_before.resolves || copied.refused != copy_before.refused)
        return fail_counts("ResolveQueryData into title memory", got, want_refusal, &copied, &copy_before);
    if (std::memcmp(title, std::vector<unsigned char>(256, title_fill).data(), 256) != 0) {
        std::puts("FAIL: destination bytes changed on the refused resolve");
        return 1;
    }
    if (!recording.submit(device)) {
        std::puts("FAIL: resolve submission");
        return 1;
    }
    if (std::memcmp(title, std::vector<unsigned char>(256, title_fill).data(), 256) != 0) {
        std::puts("FAIL: destination bytes changed after submission");
        return 1;
    }
    void* mapped = nullptr;
    if (!ok(map_resource(titled, &mapped)) || mapped != title) {
        std::puts("FAIL: Map of the resolve destination did not return title memory");
        return 1;
    }
    const Counts after_map = census();
    if (after_map.map_readback != before.map_readback || after_map.dest_title_refusals != before.dest_title_refusals + 2 ||
        after_map.dest_title_query_refusals != before.dest_title_query_refusals + 1)
        return fail_counts("map after the refusal", after_map, {before.map_readback, before.copy_dest_title,
                                                                 before.resolve_dest_title, before.dest_title_refusals + 2,
                                                                 before.dest_title_query_refusals + 1});
    if (!line_is(after_map, "x2w-d3d12 gpu-to-cpu: map_readback 0, copy_dest_title 0, resolve_dest_title 0, "
                            "dest_title_refusals 2, dest_title_query_refusals 1"))
        return 1;
    std::puts("PASS");
    return 0;
}
