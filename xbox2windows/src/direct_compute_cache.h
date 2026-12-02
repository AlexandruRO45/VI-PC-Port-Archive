#pragma once

#include "gfx1013_compute_native.h"
#include <unordered_map>

// The result includes the emitted DXIL module and its exact desktop/guest binding layout.
namespace x2w {
namespace native_frontend_cache {
std::string encode(const NativeComputeShader &program);
NativeComputeShader decode(std::string_view bytes);
}

enum class ComputePackResult { miss, prepared, unsupported };
struct ComputePackCounts {
    size_t prepared{}, unsupported{}, internal{};
    std::vector<std::string> errors;
};
class ComputeFrontendPack {
    struct Record { std::string digest, payload; bool unsupported; };
    std::unordered_map<uint64_t, Record> records_;
    unsigned entry_{};
public:
    static ComputeFrontendPack load(const std::filesystem::path &file, unsigned entry);
    ComputePackResult lookup(const ComputeRequest &request, unsigned entry, NativeComputeShader &program,
                             std::string &diagnostic) const;
    size_t size() const { return records_.size(); }
};
// Every published file of a pack holds at most this many payload bytes (the cache lookup limit).
constexpr size_t compute_pack_part_limit = (256u << 20) - 128;
// Part 0 is CACHE/compute-<entry>.pack; a record that would cross part_limit starts compute-<entry>.<n>.pack.
// part_limit is lowered only by tests. Translates the requests on up to `jobs` threads; the pack is the same for
// every thread count.
ComputePackCounts build_compute_frontend_pack(const std::filesystem::path &requests, const std::filesystem::path &cache,
                                              unsigned entry, size_t part_limit = compute_pack_part_limit,
                                              unsigned jobs = 1);
// Part n of the pack whose part 0 is file: compute-0.pack -> compute-0.<n>.pack.
std::filesystem::path compute_pack_part(const std::filesystem::path &file, unsigned n);
// jobs: worker threads (1 = in this thread). The catalog does not depend on it.
size_t index_graphics_interfaces(const std::filesystem::path &source, const std::filesystem::path &cache,
                                 unsigned jobs = 1);
// A logical match identifies the source shader. Only exact matches establish
// the compiled entry ABI, instruction offsets, and resource register layout.
GuestShaderStage reviewed_graphics_stage(std::string_view raw, GpuStage kind,
                                        const std::filesystem::path &cache, bool &exact);
// Signature component (f32/u32/i32) for supported typed IA and RTV formats.
unsigned dxil_io_component(unsigned dxgi_format);
NativeComputeShader prepare_direct_compute(const std::filesystem::path &input, unsigned entry, bool container,
                                           const std::filesystem::path &cache, bool &cache_hit,
                                           HeapViewContract heap_view = HeapViewContract::none);
DirectGraphicsPair prepare_direct_graphics(std::string_view a, std::string_view b,
                                          const std::filesystem::path &cache, bool &cache_hit,
                                          std::string_view root = {}, std::string_view input_layout = {},
                                          std::string_view pixel_entry = {}, bool write_cache = true,
                                          const std::vector<unsigned> &rtv_formats = {});
// Without a manifest, reason (when given) receives a fixed refusal text: no register numbers, offsets or keys.
std::optional<std::string> format_compute_runtime_manifest(const NativeComputeShader &program,
                                                           std::string *reason = nullptr);
// rtv_request: the "rtv1 ..." text of an RTV variant, written as the manifest's last line for the runtime to match.
std::optional<std::string> format_graphics_runtime_manifest(const DirectGraphicsPair &pair,
                                                            std::string_view rtv_request = {});
}
