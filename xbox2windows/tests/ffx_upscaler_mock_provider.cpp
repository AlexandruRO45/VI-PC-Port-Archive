#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstdint>
#include <cstring>

namespace {

using ffxContext = void*;
using ffxReturnCode_t = std::uint32_t;
using ffxStructType_t = std::uint64_t;

constexpr ffxReturnCode_t FFX_API_RETURN_OK = 0;

constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12 = 0x00000002ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION = 6ull;
constexpr ffxStructType_t FFX_API_DISPATCH_DESC_TYPE_UPSCALE = 0x00010001ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS = 0x0001000aull;

struct FfxApiHeader {
    ffxStructType_t type;
    FfxApiHeader* pNext;
};

struct FfxCreateBackendDX12Desc {
    FfxApiHeader header;
    void* device;
};

struct FfxQueryGetProviderVersion {
    FfxApiHeader header;
    std::uint64_t versionId;
    const char* versionName;
};

struct FfxQueryDescUpscaleGetResourceRequirements {
    FfxApiHeader header;
    std::uint64_t required_resources;
    std::uint64_t optional_resources;
};

struct FfxApiResourceDescription {
    std::uint32_t type;
    std::uint32_t format;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t depth;
    std::uint32_t mipCount;
    std::uint32_t flags;
    std::uint32_t usage;
};

struct FfxApiResource {
    void* resource;
    FfxApiResourceDescription description;
    std::uint32_t state;
};

struct FfxDispatchDescUpscale {
    FfxApiHeader header;
    void* commandList;
    FfxApiResource color;
    FfxApiResource depth;
    FfxApiResource motionVectors;
    FfxApiResource exposure;
    FfxApiResource reactive;
    FfxApiResource transparencyAndComposition;
    FfxApiResource output;
};

struct MockFfxStats {
    std::uint32_t create_calls;
    std::uint32_t destroy_calls;
    std::uint32_t configure_calls;
    std::uint32_t query_calls;
    std::uint32_t dispatch_calls;
    std::uint64_t last_create_backend_type;
    void* last_create_device;
    void* last_dispatch_cmd_list;
    void* last_dispatch_color;
    void* last_dispatch_depth;
    void* last_dispatch_output;
};

MockFfxStats g_stats{};
int g_dummy_ctx = 0x1234;

}  // namespace

extern "C" {

__declspec(dllexport) void mock_ffx_reset_stats()
{
    std::memset(&g_stats, 0, sizeof(g_stats));
}

__declspec(dllexport) void mock_ffx_get_stats(MockFfxStats* out)
{
    if (out) *out = g_stats;
}

__declspec(dllexport) ffxReturnCode_t ffxCreateContext(ffxContext* context, FfxApiHeader* desc, const void* memCb)
{
    (void)memCb;
    ++g_stats.create_calls;
    for (const FfxApiHeader* cur = desc; cur; cur = cur->pNext) {
        if (cur->type == FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12) {
            const auto* b = reinterpret_cast<const FfxCreateBackendDX12Desc*>(cur);
            g_stats.last_create_backend_type = cur->type;
            g_stats.last_create_device = b->device;
        }
    }
    if (context) *context = &g_dummy_ctx;
    return FFX_API_RETURN_OK;
}

__declspec(dllexport) ffxReturnCode_t ffxDestroyContext(ffxContext* context, const void* memCb)
{
    (void)memCb;
    ++g_stats.destroy_calls;
    if (context) *context = nullptr;
    return FFX_API_RETURN_OK;
}

__declspec(dllexport) ffxReturnCode_t ffxConfigure(ffxContext* context, const FfxApiHeader* desc)
{
    (void)context;
    (void)desc;
    ++g_stats.configure_calls;
    return FFX_API_RETURN_OK;
}

__declspec(dllexport) ffxReturnCode_t ffxQuery(ffxContext* context, FfxApiHeader* desc)
{
    (void)context;
    ++g_stats.query_calls;
    for (FfxApiHeader* cur = desc; cur; cur = cur->pNext) {
        if (cur->type == FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION) {
            auto* v = reinterpret_cast<FfxQueryGetProviderVersion*>(cur);
            v->versionId = 0xCAFEBABE12345678ull;
            v->versionName = "mock-ffx-2.0";
        } else if (cur->type == FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS) {
            auto* r = reinterpret_cast<FfxQueryDescUpscaleGetResourceRequirements*>(cur);
            r->required_resources = 0xA5A50001ull;
            r->optional_resources = 0x5A5A0002ull;
        }
    }
    return FFX_API_RETURN_OK;
}

__declspec(dllexport) ffxReturnCode_t ffxDispatch(ffxContext* context, const FfxApiHeader* desc)
{
    (void)context;
    ++g_stats.dispatch_calls;
    for (const FfxApiHeader* cur = desc; cur; cur = cur->pNext) {
        if (cur->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE) {
            const auto* d = reinterpret_cast<const FfxDispatchDescUpscale*>(cur);
            g_stats.last_dispatch_cmd_list = d->commandList;
            g_stats.last_dispatch_color = d->color.resource;
            g_stats.last_dispatch_depth = d->depth.resource;
            g_stats.last_dispatch_output = d->output.resource;
        }
    }
    return FFX_API_RETURN_OK;
}

}  // extern "C"

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID reserved)
{
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
    }
    return TRUE;
}
