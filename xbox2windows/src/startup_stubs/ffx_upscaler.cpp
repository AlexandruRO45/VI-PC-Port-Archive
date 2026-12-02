// Proxy shim for amd_fidelityfx_upscaler_xbox.dll -> desktop amd_fidelityfx_upscaler_dx12.dll.
// Unwraps wrapped x2w D3D12 device, command list, and resource pointers in local copies of
// FidelityFX API 2.0 descriptor chains and normalizes Xbox backend header types to DX12.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "startup_stubs/local_log.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {

using ffxContext = void*;
using ffxReturnCode_t = std::uint32_t;
using ffxStructType_t = std::uint64_t;

constexpr ffxReturnCode_t FFX_API_RETURN_OK = 0;
constexpr ffxReturnCode_t FFX_API_RETURN_ERROR = 1;
constexpr ffxReturnCode_t FFX_API_RETURN_NO_PROVIDER = 4;
constexpr ffxReturnCode_t FFX_API_RETURN_ERROR_PARAMETER = 6;

// General / versioning descriptor types (ffx_api.h)
constexpr ffxStructType_t FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG1 = 0x00000001ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_GET_VERSIONS = 4ull;
constexpr ffxStructType_t FFX_API_DESC_TYPE_OVERRIDE_VERSION = 5ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION = 6ull;
constexpr ffxStructType_t FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG = 7ull;

// DX12 backend descriptor types (ffx_api_dx12.h)
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12 = 0x00000002ull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12_ALLOCATION_CALLBACKS = 0x00000003ull;

// Xbox backend descriptor types:
// 0x01000002 / 0x01000003 observed in game-files/amd_fidelityfx_upscaler_xbox.dll;
// 0x02000002 / 0x02000003 from FFX_API_BACKEND_ID_XBOX (0x02000000) in FidelityFX SDK 2.0.
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V1 = 0x01000002ull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V1 = 0x01000003ull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V2 = 0x02000002ull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V2 = 0x02000003ull;

// Upscaler descriptor types (ffx_upscale.h)
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE = 0x00010000ull;
constexpr ffxStructType_t FFX_API_DISPATCH_DESC_TYPE_UPSCALE = 0x00010001ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE = 0x00010002ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE = 0x00010003ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT = 0x00010004ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET = 0x00010005ull;
constexpr ffxStructType_t FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK = 0x00010006ull;
constexpr ffxStructType_t FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE = 0x00010007ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE = 0x00010008ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2 = 0x00010009ull;
constexpr ffxStructType_t FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS = 0x0001000aull;
constexpr ffxStructType_t FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION = 0x0001000bull;

struct FfxApiHeader {
    ffxStructType_t type;
    FfxApiHeader* pNext;
};
static_assert(sizeof(FfxApiHeader) == 16);

struct FfxApiDimensions2D {
    std::uint32_t width;
    std::uint32_t height;
};

struct FfxApiFloatCoords2D {
    float x;
    float y;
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
static_assert(sizeof(FfxApiResourceDescription) == 32);

struct FfxApiResource {
    void* resource;
    FfxApiResourceDescription description;
    std::uint32_t state;
};
static_assert(sizeof(FfxApiResource) == 48);
static_assert(offsetof(FfxApiResource, resource) == 0);

struct FfxCreateBackendDX12Desc {
    FfxApiHeader header;
    void* device;
};
static_assert(offsetof(FfxCreateBackendDX12Desc, device) == 0x10);
static_assert(sizeof(FfxCreateBackendDX12Desc) == 24);

struct FfxCreateBackendDX12AllocationCallbacksDesc {
    FfxApiHeader header;
    void* pfnFfxResourceAllocator;
    void* pfnFfxResourceDeallocator;
    void* pfnFfxHeapAllocator;
    void* pfnFfxHeapDeallocator;
    void* pfnFfxConstantBufferAllocator;
};
static_assert(sizeof(FfxCreateBackendDX12AllocationCallbacksDesc) == 56);

struct FfxCreateContextDescUpscale {
    FfxApiHeader header;
    std::uint32_t flags;
    FfxApiDimensions2D maxRenderSize;
    FfxApiDimensions2D maxUpscaleSize;
    void* fpMessage;
};
static_assert(sizeof(FfxCreateContextDescUpscale) == 48);

struct FfxCreateContextDescUpscaleVersion {
    FfxApiHeader header;
    std::uint32_t version;
};
static_assert(sizeof(FfxCreateContextDescUpscaleVersion) == 24);

struct FfxOverrideVersion {
    FfxApiHeader header;
    std::uint64_t versionId;
};
static_assert(sizeof(FfxOverrideVersion) == 24);

struct FfxConfigureDescGlobalDebug {
    FfxApiHeader header;
    std::uint64_t effectId;
    void* fpMessage;
    std::uint32_t debugLevel;
};
static_assert(sizeof(FfxConfigureDescGlobalDebug) == 40);

struct FfxConfigureDescGlobalDebug1 {
    FfxApiHeader header;
    void* fpMessage;
    std::uint32_t debugLevel;
};
static_assert(sizeof(FfxConfigureDescGlobalDebug1) == 32);

struct FfxConfigureDescUpscaleKeyValue {
    FfxApiHeader header;
    std::uint64_t key;
    std::uint64_t u64;
    void* ptr;
};
static_assert(sizeof(FfxConfigureDescUpscaleKeyValue) == 40);

struct FfxQueryDescGetVersions {
    FfxApiHeader header;
    std::uint64_t createDescType;
    void* device;
    std::uint64_t* outputCount;
    std::uint64_t* versionIds;
    const char** versionNames;
};
static_assert(offsetof(FfxQueryDescGetVersions, device) == 0x18);
static_assert(sizeof(FfxQueryDescGetVersions) == 56);

struct FfxQueryGetProviderVersion {
    FfxApiHeader header;
    std::uint64_t versionId;
    const char* versionName;
};
static_assert(sizeof(FfxQueryGetProviderVersion) == 32);

struct FfxQueryDescUpscaleGetUpscaleRatioFromQualityMode {
    FfxApiHeader header;
    std::uint32_t qualityMode;
    float* pOutUpscaleRatio;
};
static_assert(sizeof(FfxQueryDescUpscaleGetUpscaleRatioFromQualityMode) == 32);

struct FfxQueryDescUpscaleGetRenderResolutionFromQualityMode {
    FfxApiHeader header;
    std::uint32_t displayWidth;
    std::uint32_t displayHeight;
    std::uint32_t qualityMode;
    std::uint32_t* pOutRenderWidth;
    std::uint32_t* pOutRenderHeight;
};
static_assert(sizeof(FfxQueryDescUpscaleGetRenderResolutionFromQualityMode) == 48);

struct FfxQueryDescUpscaleGetJitterPhaseCount {
    FfxApiHeader header;
    std::uint32_t renderWidth;
    std::uint32_t displayWidth;
    std::int32_t* pOutPhaseCount;
};
static_assert(sizeof(FfxQueryDescUpscaleGetJitterPhaseCount) == 32);

struct FfxQueryDescUpscaleGetJitterOffset {
    FfxApiHeader header;
    std::int32_t index;
    std::int32_t phaseCount;
    float* pOutX;
    float* pOutY;
};
static_assert(sizeof(FfxQueryDescUpscaleGetJitterOffset) == 40);

struct FfxQueryDescUpscaleGetGPUMemoryUsage {
    FfxApiHeader header;
    void* gpuMemoryUsageUpscaler;
};
static_assert(sizeof(FfxQueryDescUpscaleGetGPUMemoryUsage) == 24);

struct FfxQueryDescUpscaleGetGPUMemoryUsageV2 {
    FfxApiHeader header;
    void* device;
    FfxApiDimensions2D maxRenderSize;
    FfxApiDimensions2D maxUpscaleSize;
    std::uint32_t flags;
    void* gpuMemoryUsageUpscaler;
};
static_assert(offsetof(FfxQueryDescUpscaleGetGPUMemoryUsageV2, device) == 0x10);
static_assert(sizeof(FfxQueryDescUpscaleGetGPUMemoryUsageV2) == 56);

struct FfxQueryDescUpscaleGetResourceRequirements {
    FfxApiHeader header;
    std::uint64_t required_resources;
    std::uint64_t optional_resources;
};
static_assert(sizeof(FfxQueryDescUpscaleGetResourceRequirements) == 32);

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
    FfxApiFloatCoords2D jitterOffset;
    FfxApiFloatCoords2D motionVectorScale;
    FfxApiDimensions2D renderSize;
    FfxApiDimensions2D upscaleSize;
    bool enableSharpening;
    float sharpness;
    float frameTimeDelta;
    float preExposure;
    bool reset;
    float cameraNear;
    float cameraFar;
    float cameraFovAngleVertical;
    float viewSpaceToMetersFactor;
    std::uint32_t flags;
};
static_assert(offsetof(FfxDispatchDescUpscale, commandList) == 0x10);
static_assert(offsetof(FfxDispatchDescUpscale, color) == 0x18);
static_assert(offsetof(FfxDispatchDescUpscale, depth) == 0x48);
static_assert(offsetof(FfxDispatchDescUpscale, motionVectors) == 0x78);
static_assert(offsetof(FfxDispatchDescUpscale, exposure) == 0xa8);
static_assert(offsetof(FfxDispatchDescUpscale, reactive) == 0xd8);
static_assert(offsetof(FfxDispatchDescUpscale, transparencyAndComposition) == 0x108);
static_assert(offsetof(FfxDispatchDescUpscale, output) == 0x138);
static_assert(offsetof(FfxDispatchDescUpscale, jitterOffset) == 0x168);
static_assert(offsetof(FfxDispatchDescUpscale, sharpness) == 0x18c);
static_assert(offsetof(FfxDispatchDescUpscale, preExposure) == 0x194);
static_assert(offsetof(FfxDispatchDescUpscale, cameraFovAngleVertical) == 0x1a4);
static_assert(sizeof(FfxDispatchDescUpscale) == 0x1b0);

struct FfxDispatchDescUpscaleGenerateReactiveMask {
    FfxApiHeader header;
    void* commandList;
    FfxApiResource colorOpaqueOnly;
    FfxApiResource colorPreUpscale;
    FfxApiResource outReactive;
    FfxApiDimensions2D renderSize;
    float scale;
    float cutoffThreshold;
    float binaryValue;
    std::uint32_t flags;
};
static_assert(offsetof(FfxDispatchDescUpscaleGenerateReactiveMask, commandList) == 0x10);
static_assert(offsetof(FfxDispatchDescUpscaleGenerateReactiveMask, colorOpaqueOnly) == 0x18);
static_assert(offsetof(FfxDispatchDescUpscaleGenerateReactiveMask, colorPreUpscale) == 0x48);
static_assert(offsetof(FfxDispatchDescUpscaleGenerateReactiveMask, outReactive) == 0x78);
static_assert(sizeof(FfxDispatchDescUpscaleGenerateReactiveMask) == 0xc0);

using PfnFfxCreateContext = ffxReturnCode_t (*)(ffxContext* context, FfxApiHeader* desc, const void* memCb);
using PfnFfxDestroyContext = ffxReturnCode_t (*)(ffxContext* context, const void* memCb);
using PfnFfxConfigure = ffxReturnCode_t (*)(ffxContext* context, const FfxApiHeader* desc);
using PfnFfxQuery = ffxReturnCode_t (*)(ffxContext* context, FfxApiHeader* desc);
using PfnFfxDispatch = ffxReturnCode_t (*)(ffxContext* context, const FfxApiHeader* desc);
using PfnUnwrap = void* (*)(void*);

struct BackendState {
    SRWLOCK lock = SRWLOCK_INIT;
    bool attempted = false;
    HMODULE module = nullptr;
    PfnFfxCreateContext create_context = nullptr;
    PfnFfxDestroyContext destroy_context = nullptr;
    PfnFfxConfigure configure = nullptr;
    PfnFfxQuery query = nullptr;
    PfnFfxDispatch dispatch = nullptr;
};

BackendState backend;
volatile LONG dispatch_log_count = 0;

void* unwrap_ptr(void* ptr) noexcept
{
    if (!ptr) return nullptr;
    static PfnUnwrap fn = nullptr;
    PfnUnwrap resolved = fn;
    if (!resolved) {
        const HMODULE d3d = GetModuleHandleW(L"d3d12_xs.dll");
        if (d3d) {
            resolved = reinterpret_cast<PfnUnwrap>(GetProcAddress(d3d, "x2w_d3d12_unwrap"));
            if (resolved) fn = resolved;
        }
    }
    return resolved ? resolved(ptr) : ptr;
}

HMODULE try_load_from_self_dir(wchar_t* path_out, DWORD path_cap) noexcept
{
    HMODULE self = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&try_load_from_self_dir), &self) ||
        !self) {
        return nullptr;
    }
    const DWORD len = GetModuleFileNameW(self, path_out, path_cap);
    if (!len || len >= path_cap) return nullptr;
    wchar_t* slash = nullptr;
    for (DWORD i = 0; i < len; ++i) {
        if (path_out[i] == L'\\' || path_out[i] == L'/') slash = path_out + i;
    }
    if (!slash) return nullptr;
    const wchar_t dll_name[] = L"amd_fidelityfx_upscaler_dx12.dll";
    const std::size_t prefix = static_cast<std::size_t>(slash - path_out + 1);
    if (prefix + (sizeof(dll_name) / sizeof(dll_name[0])) > path_cap) return nullptr;
    std::memcpy(path_out + prefix, dll_name, sizeof(dll_name));
    return LoadLibraryW(path_out);
}

bool ensure_backend() noexcept
{
    AcquireSRWLockExclusive(&backend.lock);
    if (!backend.attempted) {
        backend.attempted = true;
        wchar_t path[MAX_PATH * 2]{};
        const DWORD env_len = GetEnvironmentVariableW(L"X2W_FFX_UPSCALER_DLL", path, MAX_PATH * 2);
        if (env_len > 0 && env_len < MAX_PATH * 2) {
            backend.module = LoadLibraryW(path);
        }
        if (!backend.module) {
            backend.module = try_load_from_self_dir(path, MAX_PATH * 2);
        }
        if (!backend.module) {
            std::wcscpy(path, L"amd_fidelityfx_upscaler_dx12.dll");
            backend.module = LoadLibraryW(path);
        }
        if (backend.module) {
            backend.create_context =
                reinterpret_cast<PfnFfxCreateContext>(GetProcAddress(backend.module, "ffxCreateContext"));
            backend.destroy_context =
                reinterpret_cast<PfnFfxDestroyContext>(GetProcAddress(backend.module, "ffxDestroyContext"));
            backend.configure = reinterpret_cast<PfnFfxConfigure>(GetProcAddress(backend.module, "ffxConfigure"));
            backend.query = reinterpret_cast<PfnFfxQuery>(GetProcAddress(backend.module, "ffxQuery"));
            backend.dispatch = reinterpret_cast<PfnFfxDispatch>(GetProcAddress(backend.module, "ffxDispatch"));
            x2w_local::logf("x2w-ffx loaded %ls -> create=%p destroy=%p configure=%p query=%p dispatch=%p", path,
                            reinterpret_cast<void*>(backend.create_context),
                            reinterpret_cast<void*>(backend.destroy_context),
                            reinterpret_cast<void*>(backend.configure), reinterpret_cast<void*>(backend.query),
                            reinterpret_cast<void*>(backend.dispatch));
        } else {
            x2w_local::logf("x2w-ffx failed to load amd_fidelityfx_upscaler_dx12.dll (err=%lu)",
                            static_cast<unsigned long>(GetLastError()));
        }
    }
    const bool ready = backend.module && backend.create_context && backend.destroy_context && backend.configure &&
                       backend.query && backend.dispatch;
    ReleaseSRWLockExclusive(&backend.lock);
    return ready;
}

bool needs_rewrite(ffxStructType_t type) noexcept
{
    switch (type) {
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V1:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V2:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V1:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V2:
    case FFX_API_QUERY_DESC_TYPE_GET_VERSIONS:
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2:
    case FFX_API_DISPATCH_DESC_TYPE_UPSCALE:
    case FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK:
        return true;
    default:
        return false;
    }
}

std::size_t known_desc_size(ffxStructType_t type) noexcept
{
    switch (type) {
    case FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG1:
        return sizeof(FfxConfigureDescGlobalDebug1);
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V1:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V2:
        return sizeof(FfxCreateBackendDX12Desc);
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12_ALLOCATION_CALLBACKS:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V1:
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V2:
        return sizeof(FfxCreateBackendDX12AllocationCallbacksDesc);
    case FFX_API_QUERY_DESC_TYPE_GET_VERSIONS:
        return sizeof(FfxQueryDescGetVersions);
    case FFX_API_DESC_TYPE_OVERRIDE_VERSION:
        return sizeof(FfxOverrideVersion);
    case FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION:
        return sizeof(FfxQueryGetProviderVersion);
    case FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG:
        return sizeof(FfxConfigureDescGlobalDebug);
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE:
        return sizeof(FfxCreateContextDescUpscale);
    case FFX_API_DISPATCH_DESC_TYPE_UPSCALE:
        return sizeof(FfxDispatchDescUpscale);
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE:
        return sizeof(FfxQueryDescUpscaleGetUpscaleRatioFromQualityMode);
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE:
        return sizeof(FfxQueryDescUpscaleGetRenderResolutionFromQualityMode);
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT:
        return sizeof(FfxQueryDescUpscaleGetJitterPhaseCount);
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET:
        return sizeof(FfxQueryDescUpscaleGetJitterOffset);
    case FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK:
        return sizeof(FfxDispatchDescUpscaleGenerateReactiveMask);
    case FFX_API_CONFIGURE_DESC_TYPE_UPSCALE_KEYVALUE:
        return sizeof(FfxConfigureDescUpscaleKeyValue);
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE:
        return sizeof(FfxQueryDescUpscaleGetGPUMemoryUsage);
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2:
        return sizeof(FfxQueryDescUpscaleGetGPUMemoryUsageV2);
    case FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS:
        return sizeof(FfxQueryDescUpscaleGetResourceRequirements);
    case FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION:
        return sizeof(FfxCreateContextDescUpscaleVersion);
    default:
        return 0;
    }
}

struct ClonedChain {
    static constexpr std::size_t kBufferBytes = 2048;
    static constexpr std::size_t kMaxNodes = 16;

    struct NodeRecord {
        FfxApiHeader* orig;
        FfxApiHeader* copy;
        std::size_t size;
        bool writeback;
    };

    alignas(16) std::uint8_t buffer[kBufferBytes];
    std::size_t used = 0;
    NodeRecord nodes[kMaxNodes]{};
    std::size_t node_count = 0;

    // Summary for diagnostics
    ffxStructType_t rewritten_from = 0;
    ffxStructType_t rewritten_to = 0;
    void* orig_device = nullptr;
    void* unwrapped_device = nullptr;

    [[nodiscard]] bool prepare(const FfxApiHeader* head, FfxApiHeader*& out_head) noexcept
    {
        node_count = 0;
        used = 0;
        rewritten_from = 0;
        rewritten_to = 0;
        orig_device = nullptr;
        unwrapped_device = nullptr;
        out_head = nullptr;

        if (!head) return true;

        FfxApiHeader* prev_copy = nullptr;
        FfxApiHeader* new_head = nullptr;

        for (const FfxApiHeader* cur = head; cur; cur = cur->pNext) {
            if (node_count >= kMaxNodes) {
                x2w_local::logf("x2w-ffx descriptor chain exceeds %zu nodes", kMaxNodes);
                node_count = 0;
                return false;
            }
            const std::size_t sz = known_desc_size(cur->type);
            if (!sz) {
                x2w_local::logf("x2w-ffx unsupported node in chain type=0x%llx index=%zu",
                                static_cast<unsigned long long>(cur->type), node_count);
                node_count = 0;
                return false;
            }
            const std::size_t aligned_sz = (sz + 15u) & ~std::size_t{15u};
            if (used + aligned_sz > kBufferBytes) {
                x2w_local::logf("x2w-ffx descriptor chain exceeds %zu bytes", kBufferBytes);
                node_count = 0;
                return false;
            }
            auto* copy = reinterpret_cast<FfxApiHeader*>(buffer + used);
            used += aligned_sz;
            std::memcpy(copy, cur, sz);
            copy->pNext = nullptr;

            const bool writeback = (cur->type == FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION ||
                                    cur->type == FFX_API_QUERY_DESC_TYPE_UPSCALE_GET_RESOURCE_REQUIREMENTS);
            nodes[node_count++] = {const_cast<FfxApiHeader*>(cur), copy, sz, writeback};

            rewrite_node(copy);

            if (prev_copy) {
                prev_copy->pNext = copy;
            } else {
                new_head = copy;
            }
            prev_copy = copy;
        }
        out_head = new_head;
        return true;
    }

    void copy_back_outputs() const noexcept
    {
        for (std::size_t i = 0; i < node_count; ++i) {
            if (!nodes[i].writeback || nodes[i].size <= sizeof(FfxApiHeader)) continue;
            std::memcpy(reinterpret_cast<std::uint8_t*>(nodes[i].orig) + sizeof(FfxApiHeader),
                        reinterpret_cast<const std::uint8_t*>(nodes[i].copy) + sizeof(FfxApiHeader),
                        nodes[i].size - sizeof(FfxApiHeader));
        }
    }

private:
    void rewrite_node(FfxApiHeader* node) noexcept
    {
        switch (node->type) {
        case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V1:
        case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_V2:
            rewritten_from = node->type;
            rewritten_to = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
            node->type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12;
            [[fallthrough]];
        case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12: {
            auto* backend_desc = reinterpret_cast<FfxCreateBackendDX12Desc*>(node);
            orig_device = backend_desc->device;
            backend_desc->device = unwrap_ptr(backend_desc->device);
            unwrapped_device = backend_desc->device;
            break;
        }
        case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V1:
        case FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_XBOX_ALLOC_V2: {
            rewritten_from = node->type;
            rewritten_to = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12_ALLOCATION_CALLBACKS;
            node->type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12_ALLOCATION_CALLBACKS;
            const auto* alloc_desc = reinterpret_cast<const FfxCreateBackendDX12AllocationCallbacksDesc*>(node);
            if (alloc_desc->pfnFfxResourceAllocator || alloc_desc->pfnFfxHeapAllocator ||
                alloc_desc->pfnFfxConstantBufferAllocator) {
                x2w_local::logf("x2w-ffx warning: non-null DX12 allocation callbacks passed in create chain");
            }
            break;
        }
        case FFX_API_QUERY_DESC_TYPE_GET_VERSIONS: {
            auto* versions = reinterpret_cast<FfxQueryDescGetVersions*>(node);
            orig_device = versions->device;
            versions->device = unwrap_ptr(versions->device);
            unwrapped_device = versions->device;
            break;
        }
        case FFX_API_QUERY_DESC_TYPE_UPSCALE_GPU_MEMORY_USAGE_V2: {
            auto* mem = reinterpret_cast<FfxQueryDescUpscaleGetGPUMemoryUsageV2*>(node);
            orig_device = mem->device;
            mem->device = unwrap_ptr(mem->device);
            unwrapped_device = mem->device;
            break;
        }
        case FFX_API_DISPATCH_DESC_TYPE_UPSCALE: {
            auto* disp = reinterpret_cast<FfxDispatchDescUpscale*>(node);
            disp->commandList = unwrap_ptr(disp->commandList);
            disp->color.resource = unwrap_ptr(disp->color.resource);
            disp->depth.resource = unwrap_ptr(disp->depth.resource);
            disp->motionVectors.resource = unwrap_ptr(disp->motionVectors.resource);
            disp->exposure.resource = unwrap_ptr(disp->exposure.resource);
            disp->reactive.resource = unwrap_ptr(disp->reactive.resource);
            disp->transparencyAndComposition.resource = unwrap_ptr(disp->transparencyAndComposition.resource);
            disp->output.resource = unwrap_ptr(disp->output.resource);
            break;
        }
        case FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK: {
            auto* mask = reinterpret_cast<FfxDispatchDescUpscaleGenerateReactiveMask*>(node);
            mask->commandList = unwrap_ptr(mask->commandList);
            mask->colorOpaqueOnly.resource = unwrap_ptr(mask->colorOpaqueOnly.resource);
            mask->colorPreUpscale.resource = unwrap_ptr(mask->colorPreUpscale.resource);
            mask->outReactive.resource = unwrap_ptr(mask->outReactive.resource);
            break;
        }
        default:
            break;
        }
    }
};

using PfnD3d12FfxSync = void(__stdcall*)(void* guest_list, const void* const* guest_resources, const std::uint32_t* states, std::uint32_t count);

std::uint32_t ffx_state_to_d3d12(std::uint32_t state)
{
    if (state & (1u << 6)) return 0x1u | 0x2u | 0x40u | 0x80u | 0x200u | 0x800u;  // GENERIC_READ
    std::uint32_t out = 0;
    if (state & (1u << 1)) out |= 0x8u;     // UNORDERED_ACCESS
    if (state & (1u << 2)) out |= 0x40u;    // NON_PIXEL_SHADER_RESOURCE
    if (state & (1u << 3)) out |= 0x80u;    // PIXEL_SHADER_RESOURCE
    if (state & (1u << 4)) out |= 0x800u;   // COPY_SOURCE
    if (state & (1u << 5)) out |= 0x400u;   // COPY_DEST
    if (state & (1u << 7)) out |= 0x200u;   // INDIRECT_ARGUMENT
    if (state & (1u << 9)) out |= 0x4u;     // RENDER_TARGET
    if (state & (1u << 10)) out |= 0x40u;   // DATA_GRAPH_READ
    if (state & (1u << 11)) out |= 0x8u;    // DATA_GRAPH_WRITE
    return out;
}

struct DispatchSyncInfo {
    void* guest_list = nullptr;
    const void* resources[7] = {};
    std::uint32_t states[7] = {};
    std::uint32_t count = 0;
};

DispatchSyncInfo collect_dispatch_sync(const FfxApiHeader* desc)
{
    DispatchSyncInfo info;
    for (const FfxApiHeader* node = desc; node; node = node->pNext) {
        if (node->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE) {
            const auto* d = reinterpret_cast<const FfxDispatchDescUpscale*>(node);
            info.guest_list = d->commandList;
            const FfxApiResource* res[] = {&d->color, &d->depth, &d->motionVectors, &d->exposure,
                                          &d->reactive, &d->transparencyAndComposition, &d->output};
            for (const FfxApiResource* r : res) {
                info.resources[info.count] = r->resource;
                info.states[info.count] = ffx_state_to_d3d12(r->state);
                ++info.count;
            }
            break;
        }
        if (node->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK) {
            const auto* m = reinterpret_cast<const FfxDispatchDescUpscaleGenerateReactiveMask*>(node);
            info.guest_list = m->commandList;
            const FfxApiResource* res[] = {&m->colorOpaqueOnly, &m->colorPreUpscale, &m->outReactive};
            for (const FfxApiResource* r : res) {
                info.resources[info.count] = r->resource;
                info.states[info.count] = ffx_state_to_d3d12(r->state);
                ++info.count;
            }
            break;
        }
    }
    return info;
}

}  // namespace

extern "C" ffxReturnCode_t ffxCreateContext(ffxContext* context, FfxApiHeader* desc, const void* memCb)
{
    if (!ensure_backend()) return FFX_API_RETURN_NO_PROVIDER;
    ClonedChain chain;
    FfxApiHeader* forwarded = nullptr;
    if (!chain.prepare(desc, forwarded)) return FFX_API_RETURN_ERROR_PARAMETER;
    const ffxReturnCode_t rc = backend.create_context(context, forwarded, memCb);
    x2w_local::logf(
        "x2w-ffx ffxCreateContext type=0x%llx backend_type=0x%llx->0x%llx device=%p->%p ctx=%p -> rc=%u",
        static_cast<unsigned long long>(desc ? desc->type : 0),
        static_cast<unsigned long long>(chain.rewritten_from), static_cast<unsigned long long>(chain.rewritten_to),
        chain.orig_device, chain.unwrapped_device, context ? *context : nullptr, static_cast<unsigned>(rc));
    return rc;
}

extern "C" ffxReturnCode_t ffxDestroyContext(ffxContext* context, const void* memCb)
{
    if (!ensure_backend()) return FFX_API_RETURN_NO_PROVIDER;
    const ffxContext ctx = context ? *context : nullptr;
    const ffxReturnCode_t rc = backend.destroy_context(context, memCb);
    if (rc != FFX_API_RETURN_OK) {
        x2w_local::logf("x2w-ffx ffxDestroyContext ctx=%p -> rc=%u", ctx, static_cast<unsigned>(rc));
    }
    return rc;
}

extern "C" ffxReturnCode_t ffxConfigure(ffxContext* context, const FfxApiHeader* desc)
{
    if (!ensure_backend()) return FFX_API_RETURN_NO_PROVIDER;
    ClonedChain chain;
    FfxApiHeader* forwarded = nullptr;
    if (!chain.prepare(desc, forwarded)) return FFX_API_RETURN_ERROR_PARAMETER;
    const ffxReturnCode_t rc = backend.configure(context, forwarded);
    if (rc != FFX_API_RETURN_OK) {
        x2w_local::logf("x2w-ffx ffxConfigure type=0x%llx ctx=%p -> rc=%u",
                        static_cast<unsigned long long>(desc ? desc->type : 0), context ? *context : nullptr,
                        static_cast<unsigned>(rc));
    }
    return rc;
}

extern "C" ffxReturnCode_t ffxQuery(ffxContext* context, FfxApiHeader* desc)
{
    if (!ensure_backend()) return FFX_API_RETURN_NO_PROVIDER;
    ClonedChain chain;
    FfxApiHeader* forwarded = nullptr;
    if (!chain.prepare(desc, forwarded)) return FFX_API_RETURN_ERROR_PARAMETER;
    const ffxReturnCode_t rc = backend.query(context, forwarded);
    chain.copy_back_outputs();
    if (rc != FFX_API_RETURN_OK) {
        x2w_local::logf("x2w-ffx ffxQuery type=0x%llx device=%p->%p ctx=%p -> rc=%u",
                        static_cast<unsigned long long>(desc ? desc->type : 0), chain.orig_device,
                        chain.unwrapped_device, context ? *context : nullptr, static_cast<unsigned>(rc));
    }
    return rc;
}

extern "C" ffxReturnCode_t ffxDispatch(ffxContext* context, const FfxApiHeader* desc)
{
    if (!ensure_backend()) return FFX_API_RETURN_NO_PROVIDER;
    if (!desc) return FFX_API_RETURN_ERROR_PARAMETER;
    ClonedChain chain;
    FfxApiHeader* forwarded = nullptr;
    if (!chain.prepare(desc, forwarded)) return FFX_API_RETURN_ERROR_PARAMETER;
    const DispatchSyncInfo sync = collect_dispatch_sync(desc);
    const HMODULE d3d12_xs = GetModuleHandleA("d3d12_xs.dll");
    const auto pre_sync = d3d12_xs
        ? reinterpret_cast<PfnD3d12FfxSync>(GetProcAddress(d3d12_xs, "x2w_d3d12_ffx_pre_dispatch"))
        : nullptr;
    const auto post_sync = d3d12_xs
        ? reinterpret_cast<PfnD3d12FfxSync>(GetProcAddress(d3d12_xs, "x2w_d3d12_ffx_post_dispatch"))
        : nullptr;
    if (pre_sync && sync.guest_list) {
        pre_sync(sync.guest_list, sync.resources, sync.states, sync.count);
    }
    const ffxReturnCode_t rc = backend.dispatch(context, forwarded);
    if (post_sync && sync.guest_list) {
        post_sync(sync.guest_list, sync.resources, sync.states, sync.count);
    }
    if (rc != FFX_API_RETURN_OK || x2w_local::first_calls(dispatch_log_count, 3)) {
        if (forwarded->type == FFX_API_DISPATCH_DESC_TYPE_UPSCALE) {
            const auto* d = reinterpret_cast<const FfxDispatchDescUpscale*>(forwarded);
            x2w_local::logf(
                "x2w-ffx ffxDispatch(upscale) ctx=%p cmd=%p color=%p depth=%p mv=%p out=%p %ux%u->%ux%u -> rc=%u",
                context ? *context : nullptr, d->commandList, d->color.resource, d->depth.resource,
                d->motionVectors.resource, d->output.resource, d->renderSize.width, d->renderSize.height,
                d->upscaleSize.width, d->upscaleSize.height, static_cast<unsigned>(rc));
        } else {
            x2w_local::logf("x2w-ffx ffxDispatch type=0x%llx ctx=%p -> rc=%u",
                            static_cast<unsigned long long>(forwarded->type), context ? *context : nullptr,
                            static_cast<unsigned>(rc));
        }
    }
    return rc;
}

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID reserved)
{
    (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
    }
    return TRUE;
}
