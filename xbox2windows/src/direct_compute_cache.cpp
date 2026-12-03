#include "direct_compute_cache.h"
#include "guest_shader_container.h"
#include "gfx1013_isa.h"
#include "native_graphics_bindings.h"
#include "shader_compute_request.h"
#include "native_compute_output.h"
#include "native_shader_revision.h"
#include "shader_dxil_compiler.h"
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <future>
#include <charconv>
#include <sstream>
#include <set>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <d3d12.h>
#include <wrl/client.h>

namespace x2w {
namespace {
namespace fs = std::filesystem;
using Bytes = std::string;
void word(Bytes &data, uint32_t value) { data.append(reinterpret_cast<const char *>(&value), sizeof(value)); }
bool embedded_graphics_id(std::string_view raw) {
    // Alternative compiler variants can share the embedded ID encoded in two
    // literal-bearing V_NOPs. A common executable prologue is not an ID.
    if (raw.size() < 24) return false;
    for (unsigned pc : {0u,12u}) {
        if (static_cast<uint8_t>(raw[pc+2]) != 0x80 || static_cast<uint8_t>(raw[pc+3]) != 0xd5) return false;
        const auto op = gfx1013::instruction(raw,pc);
        if (op.form != gfx1013::Form::vop3 || op.name != "v_nop" || op.size != 12) return false;
    }
    return true;
}
GuestShaderStage match_graphics_stage(std::string_view raw, const Bytes &blob, bool &exact,
                                      std::optional<GpuStage> required = {}) {
    auto stages = read_guest_shader_container(blob);
    int best = 0;
    size_t selected = 0;
    bool tie = false;
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto &stage = stages[i];
        if (required ? stage.stage != *required : (stage.stage != GpuStage::vs && stage.stage != GpuStage::ps))
            continue;
        // A pixel container can carry materialized export instructions in a
        // patch table. The running PS already contains the selected export.
        int rank = 0;
        if (raw == stage.code) rank = stage.exports.empty() ? 3 : 2;
        if (!stage.exports.empty() && raw == stage.full_precision_code()) rank = 3;
        if (!rank && raw.substr(0,24) == std::string_view(stage.code).substr(0,24) && embedded_graphics_id(raw) &&
            (!required || (stage.container_identifier && native_shader_identifier(raw) == stage.container_identifier)))
            rank = 1;
        if (rank > best) { best = rank; selected = i; tie = false; }
        else if (rank && rank == best) tie = true;
    }
    if (!best) throw UnsupportedComputeShader("raw stage and interface identity disagree");
    if (tie) throw UnsupportedComputeShader("ambiguous native stage in graphics interface");
    exact = best == 3;
    return std::move(stages[selected]);
}
struct Reader {
    std::string_view remaining;
    std::string_view take(size_t size) {
        if (size > remaining.size())
            throw std::runtime_error("short frontend cache");
        auto bytes = remaining.substr(0, size);
        remaining.remove_prefix(size);
        return bytes;
    }
    uint32_t word() {
        uint32_t n;
        std::memcpy(&n, take(sizeof n).data(), sizeof n);
        return n;
    }
    uint32_t count(uint32_t max) {
        auto n = word();
        if (n > max)
            throw std::runtime_error("invalid frontend cache count");
        return n;
    }
};

// Structured bindings force a schema update whenever a cached aggregate gains
// a member. Update this visitor, the round-trip fixture, and the cache revision.
template<class T>
constexpr auto cache_fields(T &value) {
    using Type = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<Type, NativeComputeShader>) {
        auto &[pixel_heap_spans, mesh_heap_reads, mesh_texture_heap_slot_map, mesh_texture_heap_d16, pixel_texture_heap_slot_map,
               pixel_quad_coverage_branch, pixel_descriptor_word_tables, pixel_descriptor_records,
               mesh_descriptor_word_table, mesh_heap_tokens,
               inputs, outputs, constants, stride_sources, image_fields, heap_token_word_count, hlsl, dxil_ir, bindings,
               samplers, sampler_heap, instruction_count, group, vertex_fetch, pixel_writes] = value;
        return std::tie(pixel_heap_spans, mesh_heap_reads, mesh_texture_heap_slot_map, mesh_texture_heap_d16, pixel_texture_heap_slot_map,
                        pixel_quad_coverage_branch, pixel_descriptor_word_tables, pixel_descriptor_records,
                        mesh_descriptor_word_table, mesh_heap_tokens,
                        inputs, outputs, constants, stride_sources, image_fields, heap_token_word_count, hlsl, dxil_ir,
                        bindings, samplers, sampler_heap, instruction_count, group, vertex_fetch, pixel_writes);
    } else if constexpr (std::is_same_v<Type, ComputeViewBinding>) {
        auto &[kind, root, offset, reg, bytes, count, position, dimension, table, identity, dynamic_scalar] = value;
        return std::tie(kind, root, offset, reg, bytes, count, position, dimension, table, identity, dynamic_scalar);
    } else if constexpr (std::is_same_v<Type, ComputeConstants>) {
        auto &[root, sgpr, count] = value;
        return std::tie(root, sgpr, count);
    } else if constexpr (std::is_same_v<Type, ComputeSampler>) {
        auto &[words, lod, comparison] = value;
        return std::tie(words, lod, comparison);
    } else if constexpr (std::is_same_v<Type, GraphicsLinkage>) {
        auto &[name, index, row, first, width, component, used, kind, interpolation] = value;
        return std::tie(name, index, row, first, width, component, used, kind, interpolation);
    } else if constexpr (std::is_same_v<Type, PixelHeapSpan>) {
        auto &[first, last, dimension, host_first] = value;
        return std::tie(first, last, dimension, host_first);
    } else if constexpr (std::is_same_v<Type, MeshHeapRead>) {
        auto &[root, dword, mask, shift, base] = value;
        return std::tie(root, dword, mask, shift, base);
    } else if constexpr (std::is_same_v<Type, MeshHeapTokens>) {
        auto &[token, kinds, miss, reads] = value;
        return std::tie(token, kinds, miss, reads);
    } else if constexpr (std::is_same_v<Type, ComputeStrideSource>) {
        auto &[reg, writable] = value;
        return std::tie(reg, writable);
    } else if constexpr (std::is_same_v<Type, std::pair<unsigned, unsigned>>) {
        return std::tie(value.first, value.second);
    }
}
static_assert(std::tuple_size_v<decltype(cache_fields(std::declval<NativeComputeShader &>()))> == 25,
              "Update the frontend cache visitor, round-trip fixture, and revision for new shader fields");

struct ShaderWriter {
    Bytes out;

    void operator()(const Bytes &text) {
        word(out, static_cast<uint32_t>(text.size()));
        out += text;
    }
    template<class T>
    void operator()(const T &value) {
        if constexpr (std::is_same_v<T, unsigned> || std::is_same_v<T, bool> || std::is_enum_v<T>)
            word(out, static_cast<uint32_t>(value));
        else
            std::apply([&](const auto &...fields) { ((*this)(fields), ...); }, cache_fields(value));
    }
    template<class T, size_t N>
    void operator()(const std::array<T, N> &array) {
        for (const auto &value : array) (*this)(value);
    }
    template<class T>
    void operator()(const std::vector<T> &vector) {
        word(out, static_cast<uint32_t>(vector.size()));
        for (const auto &value : vector) (*this)(value);
    }
    template<class T>
    void operator()(const std::optional<T> &value) {
        (*this)(value.has_value());
        if (value) (*this)(*value);
    }
};

template<class T> constexpr unsigned cached_vector_limit = 1u << 18;
template<> constexpr unsigned cached_vector_limit<ComputeViewBinding> = 1000000;
template<> constexpr unsigned cached_vector_limit<ComputeConstants> = 32;
template<> constexpr unsigned cached_vector_limit<ComputeSampler> = 2048;
template<> constexpr unsigned cached_vector_limit<GraphicsLinkage> = 128;
template<> constexpr unsigned cached_vector_limit<ComputeStrideSource> = 32;
// The pixel descriptor tables name root parameters.
template<> constexpr unsigned cached_vector_limit<unsigned> = 64;

struct ShaderReader {
    Reader in;

    void operator()(Bytes &text) { text = in.take(in.word()); }
    void operator()(unsigned &value) { value = in.word(); }
    void operator()(bool &value) { value = in.count(1) != 0; }
    void operator()(ComputeViewKind &kind) {
        kind = static_cast<ComputeViewKind>(in.count(static_cast<unsigned>(ComputeViewKind::d16_load_srv)));
    }
    void operator()(ComputeViewBinding::ScalarTable &table) {
        using Table = ComputeViewBinding::ScalarTable;
        table = static_cast<Table>(in.count(static_cast<unsigned>(Table::srv)));
    }
    void operator()(GraphicsLinkage &row) {
        std::apply([&](Bytes &name, auto &...fields) {
            name = in.take(in.count(4096));
            ((*this)(fields), ...);
        }, cache_fields(row));
    }
    template<class T>
    void operator()(T &value) {
        std::apply([&](auto &...fields) { ((*this)(fields), ...); }, cache_fields(value));
    }
    template<class T, size_t N>
    void operator()(std::array<T, N> &array) {
        for (auto &value : array) (*this)(value);
    }
    template<class T>
    void operator()(std::vector<T> &vector) {
        const auto count = in.count(cached_vector_limit<T>);
        if (count > in.remaining.size() / sizeof(uint32_t))
            throw std::runtime_error("short frontend cache vector");
        vector.resize(count);
        for (auto &value : vector) (*this)(value);
    }
    template<class T>
    void operator()(std::optional<T> &value) {
        if (in.count(1)) (*this)(value.emplace());
    }
};

struct ShaderEqual {
    template<class T>
    bool operator()(const T &left, const T &right) const {
        if constexpr (std::is_arithmetic_v<T> || std::is_enum_v<T> || std::is_same_v<T, Bytes>)
            return left == right;
        else
            return compare(cache_fields(left), cache_fields(right));
    }
    template<class T, size_t N>
    bool operator()(const std::array<T, N> &left, const std::array<T, N> &right) const {
        return left == right;
    }
    template<class T>
    bool operator()(const std::vector<T> &left, const std::vector<T> &right) const {
        return std::equal(left.begin(), left.end(), right.begin(), right.end(), *this);
    }
    template<class T>
    bool operator()(const std::optional<T> &left, const std::optional<T> &right) const {
        return left.has_value() == right.has_value() && (!left || (*this)(*left, *right));
    }

private:
    template<class Tuple, size_t... I>
    bool compare(const Tuple &left, const Tuple &right, std::index_sequence<I...>) const {
        return ((*this)(std::get<I>(left), std::get<I>(right)) && ...);
    }
    template<class... T>
    bool compare(const std::tuple<T...> &left, const std::tuple<T...> &right) const {
        return compare(left, right, std::index_sequence_for<T...>{});
    }
};

void validate_signature(const std::vector<GraphicsLinkage> &signature, bool output) {
    for (const auto &row : signature) {
        const bool unpacked = row.row == UINT_MAX && (output ||
            (row.name == "SV_Barycentrics" && row.kind == 28 && row.component == 9 &&
             row.width == 3 && !row.first && row.index < 2 && row.interpolation >= 2));
        if (row.row >= 32 && !unpacked)
            throw std::runtime_error("invalid cached signature register");
        if (row.name.empty() || row.first > 3 || !row.width || row.width > 4 ||
            row.first + row.width > 4 || row.used >= (1u << row.width) || row.kind > 31 || row.interpolation > 7)
            throw std::runtime_error("invalid cached signature");
    }
}
void validate_shader(const NativeComputeShader &shader) {
    if (shader.instruction_count > (1u << 18) || shader.group[0] > 1024 || shader.group[1] > 1024 ||
        shader.group[2] > 64 || shader.stride_sources.size() > 32 ||
        (shader.heap_token_word_count != 0 && shader.heap_token_word_count != 5 && shader.heap_token_word_count != 7) ||
        std::any_of(shader.stride_sources.begin(), shader.stride_sources.end(),
                    [](const ComputeStrideSource &source) { return source.shader_register > 31; }) ||
        shader.image_fields.size() > 32 ||
        std::any_of(shader.image_fields.begin(), shader.image_fields.end(),
                    [](const auto &field) { return field.first > 31 || field.second > 1; }) ||
        std::any_of(shader.pixel_writes.begin(), shader.pixel_writes.end(), [](unsigned mask) { return mask > 15; }))
        throw std::runtime_error("invalid frontend cache count");
    for (const auto &b : shader.bindings) {
        const bool sampler_heap = b.kind == ComputeViewKind::heap_sampler;
        const bool token = b.kind == ComputeViewKind::heap_token_srv || b.kind == ComputeViewKind::heap_token_dims_srv ||
                           b.kind == ComputeViewKind::heap_token_miss_uav;
        if (!b.array_count || b.array_position >= b.array_count || b.image_dimension > 7 ||
            (sampler_heap ? b.root_parameter != compute_sampler_heap
                          : token ? b.root_parameter != compute_heap_token
                                  : b.root_parameter >= 16 && b.root_parameter != compute_resource_heap))
            throw std::runtime_error("invalid cached binding");
    }
    for (const auto &c : shader.constants)
        if (c.root_parameter > 15 || c.first_sgpr > 105 || !c.count || c.count > 32 || c.count > 106 - c.first_sgpr)
            throw std::runtime_error("invalid cached constants");
    validate_signature(shader.inputs, false);
    validate_signature(shader.outputs, true);
    if (shader.dxil_ir.empty())
        throw std::runtime_error("missing cached DXIL IR");
}
} // namespace

bool operator==(const NativeComputeShader &left, const NativeComputeShader &right) {
    return ShaderEqual{}(left, right);
}

namespace native_frontend_cache {
Bytes encode(const NativeComputeShader &program) {
    ShaderWriter writer;
    writer(program);
    return std::move(writer.out);
}

NativeComputeShader decode(std::string_view bytes) {
    ShaderReader reader{{bytes}};
    NativeComputeShader shader{};
    reader(shader);
    if (!reader.in.remaining.empty())
        throw std::runtime_error("trailing frontend cache data");
    validate_shader(shader);
    return shader;
}
} // namespace native_frontend_cache

namespace {
using native_frontend_cache::decode;
using native_frontend_cache::encode;

bool lookup(const fs::path &path, const Bytes &key, Bytes &payload) {
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        return false;
    LARGE_INTEGER size{};
    bool ok = false;
    if (GetFileSizeEx(handle, &size) && size.QuadPart > 128 && size.QuadPart <= 256ll * 1024 * 1024) {
        Bytes id(64, 0), checksum(64, 0);
        payload.resize(static_cast<size_t>(size.QuadPart) - 128);
        DWORD got_id = 0, got_sum = 0, got_body = 0;
        ok = ReadFile(handle, id.data(), 64, &got_id, nullptr) && got_id == 64 && id == key &&
             ReadFile(handle, checksum.data(), 64, &got_sum, nullptr) && got_sum == 64 &&
             ReadFile(handle, payload.data(), static_cast<DWORD>(payload.size()), &got_body, nullptr) &&
             got_body == payload.size() && shader_digest(payload) == checksum;
    }
    CloseHandle(handle);
    return ok;
}
void publish(const fs::path &path, const Bytes &key, const Bytes &payload) {
    fs::create_directories(path.parent_path());
    static std::atomic<unsigned> serial{};
    auto temp = path;
    temp += L"." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(serial++) + L".tmp";
    try {
        std::ofstream file(temp, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << key << shader_digest(payload);
        file.write(payload.data(), payload.size());
        file.close();
        if (!MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            Bytes winner;
            if (!lookup(path, key, winner) || winner != payload)
                throw std::runtime_error("could not publish direct frontend cache");
            std::error_code ignored;
            fs::remove(temp, ignored);
        }
    } catch (...) {
        std::error_code ignored;
        fs::remove(temp, ignored);
        throw;
    }
}
using InterfaceMap = std::map<Bytes, Bytes>;
const Bytes &catalog_version() {
    static const Bytes version = shader_digest("x2w graphics interface catalog 1");
    return version;
}
bool digest_text(std::string_view s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == s.npos;
}
std::shared_ptr<const InterfaceMap> load_interfaces(const fs::path &dir) {
    auto marker = dir / "catalog";
    if (!fs::exists(marker)) return {};
    Bytes generation;
    if (!lookup(marker, catalog_version(), generation) || !digest_text(generation))
        throw std::runtime_error("invalid graphics interface catalog marker");
    static std::mutex lock;
    static Bytes resident_id;
    static std::shared_ptr<const InterfaceMap> resident;
    std::lock_guard guard(lock);
    if (resident && generation == resident_id) return resident;
    Bytes index;
    if (!lookup(dir / (generation + ".index"), generation, index) || shader_digest(index) != generation)
        throw std::runtime_error("invalid graphics interface catalog index");
    auto entries = std::make_shared<InterfaceMap>();
    Reader reader{index};
    while (!reader.remaining.empty()) {
        auto key = reader.take(65), value = reader.take(64);
        if (std::string_view("FIMN").find(key.front()) == std::string_view::npos || !digest_text(key.substr(1)) ||
            (!digest_text(value) && value != Bytes(64,'-')) || !entries->emplace(key,value).second)
            throw std::runtime_error("invalid graphics interface catalog entry");
    }
    resident_id = generation;
    resident = entries;
    return resident;
}
Bytes indexed_interface(const fs::path &dir, const InterfaceMap &entries, std::string_view raw, const Bytes &hash, bool mesh = false) {
    auto it = entries.find((mesh ? "M" : "F") + hash);
    if (it == entries.end() && embedded_graphics_id(raw))
        it = entries.find((mesh ? "N" : "I") + shader_digest(raw.substr(0,24)));
    if (it == entries.end()) return {};
    if (it->second.front() == '-') throw UnsupportedComputeShader("ambiguous reviewed graphics interfaces");
    Bytes container;
    if (!lookup(dir / (it->second + ".stage"), it->second, container) || shader_digest(container) != it->second)
        throw std::runtime_error("invalid indexed graphics interface container");
    return container;
}
} // namespace

GuestShaderStage reviewed_graphics_stage(std::string_view raw, GpuStage kind, const fs::path &cache, bool &exact) {
    const auto dir = cache / "interfaces" / "library";
    const auto entries = load_interfaces(dir);
    if (!entries) throw UnsupportedComputeShader("missing reviewed graphics interfaces");
    const auto blob = indexed_interface(dir, *entries, raw, shader_digest(raw), kind == GpuStage::ms);
    if (blob.empty()) throw UnsupportedComputeShader("stage absent from reviewed graphics interfaces");
    return match_graphics_stage(raw, blob, exact, kind);
}

size_t index_graphics_interfaces(const fs::path &source, const fs::path &cache, unsigned jobs) {
    const auto dir = cache / "interfaces" / "library";
    std::vector<fs::path> files;
    for (const auto &entry : fs::recursive_directory_iterator(source))
        if (entry.is_regular_file() && entry.path().extension() == L".cdxil") files.push_back(entry.path());
    std::sort(files.begin(), files.end());
    // Workers read and publish containers; keys are merged below in file order.
    struct Indexed { Bytes id; std::vector<Bytes> keys; std::exception_ptr error; };
    std::vector<Indexed> results(files.size());
    std::atomic<size_t> next{};
    auto work = [&] {
        for (size_t i = next++; i < files.size(); i = next++) {
            auto &out = results[i];
            try {
                const auto blob = read_shader_container_bytes(files[i]);
                const auto stages = read_guest_shader_container(blob);
                out.id = shader_digest(blob);
                for (const auto &stage : stages) {
                    const bool mesh = stage.stage == GpuStage::ms;
                    if (!mesh && stage.stage != GpuStage::vs && stage.stage != GpuStage::ps) continue;
                    out.keys.push_back((mesh ? "M" : "F") + shader_digest(stage.code));
                    if (!stage.exports.empty()) out.keys.push_back("F" + shader_digest(stage.full_precision_code()));
                    if (embedded_graphics_id(stage.code))
                        out.keys.push_back((mesh ? "N" : "I") + shader_digest(std::string_view(stage.code).substr(0,24)));
                }
                if (!out.keys.empty()) publish(dir / (out.id + ".stage"), out.id, blob);
            } catch (...) {
                out.error = std::current_exception();
            }
        }
    };
    const auto workers = (std::min)(static_cast<size_t>((std::max)(jobs, 1u)), files.size());
    if (workers <= 1) {
        work();
    } else {
        std::vector<std::thread> threads;
        for (size_t w = 0; w < workers; ++w) threads.emplace_back(work);
        for (auto &thread : threads) thread.join();
    }
    InterfaceMap index;
    size_t count = 0;
    for (const auto &result : results) {
        if (result.error) std::rethrow_exception(result.error);
        if (result.keys.empty()) continue;
        for (const auto &key : result.keys) {
            auto [it, fresh] = index.emplace(key, result.id);
            if (!fresh && it->second != result.id) it->second.assign(64,'-');
        }
        ++count;
    }
    if (!count) throw std::runtime_error("no graphics .cdxil containers in interface directory");
    Bytes encoded;
    for (const auto &[key,id] : index) { encoded += key; encoded += id; }
    const auto generation = shader_digest(encoded);
    publish(dir / (generation + ".index"), generation, encoded);
    publish(dir / "catalog", catalog_version(), generation);
    return count;
}
namespace {
// Frontend-3 stores the complete translated shader in both loose entries and packs.
Bytes frontend_identity(std::string_view profile) {
    Bytes identity = X2W_NATIVE_SHADER_REVISION "/frontend-3/";
    identity += profile;
    return identity;
}
Bytes slot67_digest(const ComputeRequest &request, unsigned entry) {
    Bytes identity = frontend_identity("slot67/cs_6_6");
    word(identity, entry);
    for (const auto *part : {&request.code, &request.data, &request.root, &request.description, &request.sa, &request.sb})
        identity += shader_digest(*part);
    return shader_digest(identity);
}
template<class Translate>
NativeComputeShader cached_compute_ir(const fs::path &cache, const Bytes &key, bool &hit, Translate translate) {
    const auto path = cache / (key + ".csir");
    Bytes payload;
    hit = lookup(path, key, payload);
    if (hit) {
        try { return decode(payload); }
        catch (const std::runtime_error &) { hit = false; }
    }
    auto program = translate();
    publish(path, key, encode(program));
    return program;
}
Bytes pack_version(unsigned entry) {
    Bytes version = frontend_identity("slot67/cs_6_6/prepared-2");
    word(version, entry);
    return shader_digest(version);
}
// Every part's payload starts with [part count][record count][64-byte id of the next part, zeros in the last].
// Part 0 is published under pack_version; part n > 0 under the digest of pack_version and its payload digest.
// The chain lets lookup refuse a missing, stale or swapped part without hashing a payload twice.
constexpr size_t pack_header = 72;
Bytes pack_part_id(const Bytes &version, const Bytes &payload) { return shader_digest(version + shader_digest(payload)); }
}
fs::path compute_pack_part(const fs::path &file, unsigned n) {
    auto part = file;
    return n ? part.replace_extension(L"." + std::to_wstring(n) + file.extension().wstring()) : part;
}
NativeComputeShader prepare_direct_compute(const fs::path &input, unsigned entry, bool container,
                                           const fs::path &cache, bool &cache_hit, HeapViewContract heap_view) {
    if (!container) {
        if (heap_view != HeapViewContract::none)
            throw std::runtime_error("a heap view contract needs a container request");
        const auto request = read_compute_request(input);
        return cached_compute_ir(cache, slot67_digest(request, entry), cache_hit,
                                 [&] { return translate_compute(request, entry, true); });
    }
    auto packed = read_compute_container(input);
    Bytes identity = frontend_identity("container/cs_6_6");
    word(identity, 0);
    if (heap_view != HeapViewContract::none)
        identity += heap_view == HeapViewContract::raw_buffer            ? "/heap-view/raw_buffer"
                    : heap_view == HeapViewContract::typed_dword         ? "/heap-view/typed_dword"
                    : heap_view == HeapViewContract::raw_and_typed_dword ? "/heap-view/raw_and_typed_dword"
                                                                         : "/heap-view/other";
    identity += shader_digest(packed.bytes) + shader_digest(packed.root);
    return cached_compute_ir(cache, shader_digest(identity), cache_hit,
                             [&] { return translate_compute_container(std::move(packed), heap_view); });
}

ComputePackCounts build_compute_frontend_pack(const fs::path &requests, const fs::path &cache, unsigned entry,
                                              size_t part_limit, unsigned jobs) {
    std::vector<fs::path> markers;
    for (const auto &file : fs::directory_iterator(requests))
        if (file.is_regular_file() && file.path().extension() == ".c67" && file.path().stem().wstring().rfind(L"req_",0) == 0)
            markers.push_back(file.path());
    if (markers.empty() || markers.size() > 100000)
        throw std::runtime_error("invalid compute pack request count");
    std::sort(markers.begin(), markers.end());
    // The requests are translated independently (the frontend keeps no state between them and the IR cache
    // publishes through unique temporary files), on up to `jobs` threads. Their records are placed in parts in
    // the sorted order afterwards, so the pack does not depend on the thread count.
    enum class RecordStatus { prepared, unsupported, internal };
    struct Record { Bytes bytes; RecordStatus status{}; std::string error; };  // status{} is prepared; MSVC rejects RecordStatus::prepared here
    std::vector<Record> records(markers.size());
    auto prepare = [&](size_t i) {
        Record &record = records[i];
        try {
            const auto request = read_compute_request(markers[i]);
            const auto digest = slot67_digest(request, entry);
            Bytes payload;
            bool hit = false;
            try {
                auto program = cached_compute_ir(cache, digest, hit, [&] { return translate_compute(request, entry, true); });
                payload = encode(program);
            } catch (const UnsupportedComputeShader &error) {
                payload = error.what();
                const bool internal = error.code &&
                    std::string_view(error.code) == UnsupportedComputeShader::internal_code;
                record.status = internal ? RecordStatus::internal : RecordStatus::unsupported;
            }
            if (payload.empty() || part_limit < pack_header + 80 || payload.size() > part_limit - pack_header - 80)
                throw std::runtime_error("invalid compute pack size");
            word(record.bytes, static_cast<uint32_t>(request.key));
            word(record.bytes, static_cast<uint32_t>(request.key >> 32));
            record.bytes += digest;
            word(record.bytes, record.status != RecordStatus::prepared);
            word(record.bytes, static_cast<uint32_t>(payload.size()));
            record.bytes += payload;
        } catch (const std::exception &e) {
            record.error = markers[i].filename().string() + ": " + e.what();
        }
    };
    const size_t threads = (std::min<size_t>)((std::max)(1u, jobs), markers.size());
    if (threads == 1) {
        for (size_t i = 0; i < markers.size(); ++i) prepare(i);
    } else {
        std::atomic<size_t> next{};
        std::vector<std::future<void>> workers;
        workers.reserve(threads);
        for (size_t t = 0; t < threads; ++t)
            workers.emplace_back(std::async(std::launch::async, [&] {
                for (size_t i = next++; i < markers.size(); i = next++) prepare(i);
            }));
        for (auto &worker : workers) worker.get();
    }
    std::vector<Bytes> parts;
    std::vector<uint32_t> part_counts;
    ComputePackCounts counts;
    for (auto &record : records) {
        if (!record.error.empty()) {
            counts.errors.push_back(std::move(record.error));
            continue;
        }
        // A record that would cross the limit starts the next part; the records stay in sorted order.
        if (parts.empty() || parts.back().size() + record.bytes.size() > part_limit) {
            parts.emplace_back(pack_header, '\0');
            part_counts.push_back(0);
        }
        parts.back() += record.bytes;
        Bytes().swap(record.bytes);  // the part holds it now
        ++part_counts.back();
        switch (record.status) {
        case RecordStatus::prepared: ++counts.prepared; break;
        case RecordStatus::unsupported: ++counts.unsupported; break;
        case RecordStatus::internal: ++counts.internal; break;
        }
    }
    if (parts.empty()) throw std::runtime_error(counts.errors.at(0));
    // Publish the last part first and part 0 last, so a reader never finds a new part 0 naming parts not yet written.
    const auto file = cache / ("compute-" + std::to_string(entry) + ".pack");
    const auto version = pack_version(entry);
    const uint32_t total = static_cast<uint32_t>(parts.size());
    Bytes next(64, '\0');
    for (uint32_t n = total; n-- > 0;) {
        auto &pack = parts[n];
        std::memcpy(pack.data(), &total, 4);
        std::memcpy(pack.data() + 4, &part_counts[n], 4);
        std::memcpy(pack.data() + 8, next.data(), 64);
        if (!n) {
            for (unsigned stale = total; fs::remove(compute_pack_part(file, stale)); ++stale) {}
            publish(file, version, pack);
        } else {
            next = pack_part_id(version, pack);
            publish(compute_pack_part(file, n), next, pack);
        }
        Bytes().swap(pack);
    }
    return counts;
}

ComputeFrontendPack ComputeFrontendPack::load(const fs::path &file, unsigned entry) {
    const auto version = pack_version(entry);
    ComputeFrontendPack pack;
    pack.entry_ = entry;
    Bytes id = version;
    uint32_t parts = 1;
    for (uint32_t n = 0; n < parts; ++n) {
        Bytes bytes;
        if (!x2w::lookup(compute_pack_part(file, n), id, bytes))
            throw std::runtime_error("missing, stale or damaged compute pack");
        Reader in{bytes};
        const auto total = in.count(100000);
        const auto count = in.count(100000);
        id = in.take(64);
        if (!total || (n && total != parts)) throw std::runtime_error("invalid compute pack part count");
        parts = total;
        if (!count) throw std::runtime_error("empty compute pack");
        if (pack.records_.size() + count > 100000) throw std::runtime_error("invalid compute pack record count");
        if (n + 1 < parts ? !digest_text(id) : id != Bytes(64, '\0'))
            throw std::runtime_error("invalid compute pack part");
        pack.records_.reserve(pack.records_.size() + count);
        for (unsigned j = 0; j < count; ++j) {
            uint64_t key = in.word();
            key |= uint64_t(in.word()) << 32;
            auto digest = in.take(64);
            bool unsupported = in.count(1) != 0;
            auto payload = in.take(in.word());
            if (!digest_text(digest) || payload.empty() || (unsupported && payload.size() > 4096) ||
                !pack.records_.emplace(key, Record{Bytes(digest), Bytes(payload), unsupported}).second)
                throw std::runtime_error("invalid compute pack record");
        }
        if (!in.remaining.empty()) throw std::runtime_error("trailing compute pack data");
    }
    // A part past the count is left from an earlier, larger pack; the writer removes it before publishing part 0.
    if (fs::exists(compute_pack_part(file, parts))) throw std::runtime_error("stale compute pack part");
    return pack;
}

ComputePackResult ComputeFrontendPack::lookup(const ComputeRequest &request, unsigned entry,
                                               NativeComputeShader &program, Bytes &diagnostic) const {
    auto it = records_.find(request.key);
    if (it == records_.end() || entry != entry_ || it->second.digest != slot67_digest(request, entry))
        return ComputePackResult::miss;
    if (it->second.unsupported) {
        diagnostic = it->second.payload;
        return ComputePackResult::unsupported;
    }
    try { program = decode(it->second.payload); }
    catch (const std::runtime_error &) { return ComputePackResult::miss; }
    return ComputePackResult::prepared;
}

unsigned dxil_io_component(unsigned format) {
    switch (format) {
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R16_FLOAT:
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16_UNORM:
    case DXGI_FORMAT_R16G16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16_SNORM:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R8_UNORM:
    case DXGI_FORMAT_R8G8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8_SNORM:
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8G8B8A8_SNORM:
    case DXGI_FORMAT_R10G10B10A2_UNORM:
        return 9;
    case DXGI_FORMAT_R8_UINT:
    case DXGI_FORMAT_R8G8_UINT:
    case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R16_UINT:
    case DXGI_FORMAT_R16G16_UINT:
    case DXGI_FORMAT_R16G16B16A16_UINT:
    case DXGI_FORMAT_R32_UINT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R10G10B10A2_UINT:
        return 5;
    case DXGI_FORMAT_R8_SINT:
    case DXGI_FORMAT_R8G8_SINT:
    case DXGI_FORMAT_R8G8B8A8_SINT:
    case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R16G16B16A16_SINT:
    case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R32G32_SINT:
    case DXGI_FORMAT_R32G32B32_SINT:
    case DXGI_FORMAT_R32G32B32A32_SINT:
        return 4;
    }
    return 0;
}

// The capture writer serializes the guest's D3D12_INPUT_ELEMENT_DESC array as ia1.
// Keep APPEND_ALIGNED_ELEMENT intact so D3D12 uses the preceding element of its slot.
static std::vector<NativeVertexElement> vertex_layout(std::string_view text, const NativeComputeShader &vs) {
    std::vector<NativeVertexElement> elements;
    std::set<std::pair<std::string, unsigned>> names;
    auto upper = [](std::string name) {
        for (char &c : name)
            if (c >= 'a' && c <= 'z')
                c -= 'a' - 'A';
        return name;
    };
    if (!text.empty()) {
        std::istringstream in{std::string(text)};
        std::string token;
        auto number = [&]() {
            unsigned value = 0;
            if (!(in >> token))
                throw UnsupportedComputeShader("truncated input layout");
            const auto end = token.data() + token.size();
            auto parsed = std::from_chars(token.data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw UnsupportedComputeShader("invalid input layout number");
            return value;
        };
        if (!(in >> token) || token != "ia1")
            throw UnsupportedComputeShader("invalid input layout version");
        const unsigned count = number();
        if (!count || count > 32)
            throw UnsupportedComputeShader("invalid input element count");
        for (unsigned i = 0; i < count; ++i) {
            NativeVertexElement e{};
            if (!(in >> e.semantic) || e.semantic.empty() || e.semantic.size() > 63 ||
                e.semantic.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
                    std::string::npos ||
                (e.semantic.front() >= '0' && e.semantic.front() <= '9'))
                throw UnsupportedComputeShader("invalid input semantic");
            e.semantic = upper(e.semantic);
            e.index = number();
            e.format = number();
            e.slot = number();
            e.offset = number();
            e.classification = number();
            e.step_rate = number();
            if (!dxil_io_component(e.format))
                throw UnsupportedComputeShader("unsupported vertex input format");
            if (e.slot >= 8 || e.classification > 1 || (!e.classification && e.step_rate) ||
                (e.offset != UINT_MAX && e.offset >= D3D12_REQ_MULTI_ELEMENT_STRUCTURE_SIZE_IN_BYTES))
                throw UnsupportedComputeShader("unsupported vertex input slot, offset or classification");
            if (!names.emplace(e.semantic, e.index).second)
                throw UnsupportedComputeShader("duplicate input semantic");
            for (const auto &prior : elements)
                if (e.slot == prior.slot &&
                    (e.classification != prior.classification || e.step_rate != prior.step_rate))
                    throw UnsupportedComputeShader("inconsistent input slot classification");
            elements.push_back(std::move(e));
        }
        if (in >> token)
            throw UnsupportedComputeShader("trailing input layout elements");
    }
    for (const auto &row : vs.inputs) {
        const auto name = upper(row.name);
        if (name.rfind("SV_", 0) == 0)
            continue;
        auto it = std::find_if(elements.begin(), elements.end(),
                               [&](const auto &e) { return e.semantic == name && e.index == row.index; });
        if (it == elements.end())
            throw UnsupportedComputeShader("missing vertex input element " + name);
        if (dxil_io_component(it->format) != row.component)
            throw UnsupportedComputeShader("vertex format disagrees with shader input " + name);
        it->used = true;
    }
    return elements;
}

DirectGraphicsPair prepare_direct_graphics(std::string_view a, std::string_view b, const fs::path &cache,
                                           bool &cache_hit, std::string_view root, std::string_view input_layout,
                                           std::string_view pixel_entry, bool write_cache,
                                           const std::vector<unsigned> &rtv_formats) {
    // An RTV variant types each color target by its format, as tools/startup/gfx2hlsl.py mrt_kind does: u32 or i32
    // for the integer formats, f32 for every other format.
    std::array<unsigned char, 8> targets{};
    if (rtv_formats.size() > targets.size()) throw UnsupportedComputeShader("invalid RTV variant values");
    for (size_t i = 0; i < rtv_formats.size(); ++i) {
        const unsigned component = dxil_io_component(rtv_formats[i]);
        targets[i] = static_cast<unsigned char>(component == 5 || component == 4 ? component : 9);
    }
    // The two three-channel 32-bit integer formats have no verified readback there. As there, one is refused by
    // name only when the pixel stage exports to its target; the stage's cached form does not depend on which
    // format of a type was asked for, so this is checked on a cache hit too.
    const auto verified = [&](DirectGraphicsPair pair) {
        for (size_t i = 0; i < rtv_formats.size(); ++i)
            if (pair.pixel.pixel_writes[i] &&
                (rtv_formats[i] == DXGI_FORMAT_R32G32B32_UINT || rtv_formats[i] == DXGI_FORMAT_R32G32B32_SINT))
                throw UnsupportedComputeShader(std::string("unverified ") + (targets[i] == 5 ? "UINT" : "SINT") +
                                               " RTV format " + std::to_string(rtv_formats[i]));
        return pair;
    };
    // A fixed PSO can expose a shorter serialized desktop root than the
    // guest's hardware descriptor table. An explicitly supplied companion
    // describes the guest ABI. Never use its executable code in the pair.
    std::array<Bytes, 2> companions;
    const std::array<std::string_view, 2> raw{a, b};
    const std::array<Bytes, 2> digests{shader_digest(a), shader_digest(b)};
    Bytes identity = frontend_identity("linked/vs_ps_6_6/");
    word(identity, translation_options().mesh_partial_zero);
    if (!cache.empty() && a.substr(0,4) != "DXBC" && b.substr(0,4) != "DXBC") {
        for (size_t i = 0; i < raw.size(); ++i) {
            auto file = cache / "interfaces" / (digests[i] + ".cdxil");
            if (std::filesystem::exists(file)) companions[i] = read_shader_container_bytes(file);
        }
        if (companions[0].empty() || companions[1].empty()) {
            const bool pinned = !companions[0].empty() || !companions[1].empty();
            const auto library = cache / "interfaces" / "library";
            if (auto index = load_interfaces(library)) {
                for (size_t i = 0; i < raw.size(); ++i)
                    if (companions[i].empty()) companions[i] = indexed_interface(library,*index,raw[i],digests[i]);
                // An incomplete library must still allow a self-describing raw pair.
                if (!pinned && (companions[0].empty() || companions[1].empty())) companions = {};
            }
        }
    }
    for (size_t i = 0; i < raw.size(); ++i) {
        identity += digests[i];
        identity += shader_digest(companions[i]);
    }
    const bool reflected = !companions[0].empty();
    if (reflected != !companions[1].empty()) throw UnsupportedComputeShader("incomplete raw graphics interface pair");
    if (reflected && root.empty()) throw UnsupportedComputeShader("missing captured root for reflected graphics");
    // A variant adds its target types, so formats of one type share an entry.
    const Bytes typed = rtv_formats.empty() ? Bytes{}
        : shader_digest(std::string_view(reinterpret_cast<const char *>(targets.data()), targets.size()));
    const auto key = shader_digest(identity + shader_digest(root) + shader_digest(input_layout) + shader_digest(pixel_entry) + typed);
    const auto path = cache / (key + ".pairir");
    Bytes payload;
    cache_hit = write_cache && !cache.empty() && lookup(path, key, payload);
    auto effective_layout = [&](const NativeComputeShader &vs) {
        if (!input_layout.empty() || !vs.vertex_fetch) return std::string(input_layout);
        unsigned count = 0;
        std::ostringstream elements;
        for (const auto &r : vs.inputs) {
            if (r.name != "X2W_RAW_VERTEX") continue;
            unsigned format = 0;
            if (r.component == 5 && r.width == 1) format = DXGI_FORMAT_R8_UINT;
            if (r.component == 5 && r.width == 2) format = DXGI_FORMAT_R32G32_UINT;
            if (r.component == 5 && r.width == 3) format = DXGI_FORMAT_R32G32B32_UINT;
            if (r.component == 5 && r.width == 4) format = DXGI_FORMAT_R32G32B32A32_UINT;
            if (r.component == 9 && r.width == 1) format = DXGI_FORMAT_R8_UNORM;
            if (r.component == 9 && r.width == 2) format = DXGI_FORMAT_R8G8_UNORM;
            if (r.component == 9 && r.width == 4) format = DXGI_FORMAT_R8G8B8A8_UNORM;
            if (!format) throw UnsupportedComputeShader("unsupported fixed vertex format");
            elements << " X2W_RAW_VERTEX " << r.index << ' ' << format << " 0 " << r.index << " 0 0";
            ++count;
        }
        return count ? "ia1 " + std::to_string(count) + elements.str() : std::string{};
    };
    if (cache_hit) {
        try {
            Reader in{payload};
            const auto physical_table_srvs = in.word();
            auto vertex = decode(in.take(in.word()));
            auto elements = vertex_layout(effective_layout(vertex), vertex);
            return verified({std::move(vertex), decode(in.remaining), std::move(elements), targets, physical_table_srvs});
        } catch (const UnsupportedComputeShader &) {
            throw;
        } catch (const std::runtime_error &) {
            cache_hit = false;
        }
    }
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC empty{};
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *desc = &empty;
    Microsoft::WRL::ComPtr<ID3D12VersionedRootSignatureDeserializer> sig;
    if (!root.empty()) {
        if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(root.data(), root.size(), IID_PPV_ARGS(&sig))) ||
            FAILED(sig->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &desc)))
            throw UnsupportedComputeShader("invalid captured graphics root signature");
    }
    const auto &layout = desc->Desc_1_1;
    std::map<GpuStage, GuestShaderStage> interfaces;
    std::optional<GpuStage> first_stage;
    bool exact_pair = reflected;
    bool exact_pixel_code = false;
    Bytes entry;
    const bool fixed_entry = pixel_entry.size() == 12 && pixel_entry.substr(0,4) == "PSI1";
    uint32_t address = 0, interpolants = 0;
    if (fixed_entry) {
        std::memcpy(&address, pixel_entry.data() + 4, 4);
        std::memcpy(&interpolants, pixel_entry.data() + 8, 4);
    }
    // Bit 7 allocates the VGPR before POS_FIXED_PT. The packed XY input is
    // consequently v1, while the existing 0x8002 layout places it at v2.
    const bool packed_position_only = fixed_entry && address == 0x8080 && interpolants == 0;
    bool packed_xy = false;
    bool float_position_only = false;
    std::optional<unsigned> captured_interp_count;
    std::optional<std::array<bool,2>> stage_wave32;
    if (fixed_entry && !reflected) {
        // Fixed slot 57 exposes SPI_PS_INPUT_ADDR and SPI_PS_IN_CONTROL but no .cdxil
        // sidecar. The raw frontend derives both stage interfaces from the programs;
        // hand it the same psin1 record the reflected path would build.
        if (!packed_position_only) {
            if (address != 2 && address != 0x8002)
                throw UnsupportedComputeShader("unsupported fixed pixel entry layout");
            if (!interpolants || interpolants > 7)
                throw UnsupportedComputeShader("unsupported fixed pixel entry control");
        }
        captured_interp_count = interpolants;
        packed_xy = address == 0x8002;
        entry = "psin1";
        word(entry, address);
        word(entry, address);
        pixel_entry = entry;
    }
    if (reflected) {
        for (size_t i = 0; i < companions.size(); ++i) {
            bool exact = false;
            auto matched = match_graphics_stage(raw[i],companions[i],exact);
            exact_pair &= exact;
            auto stage = matched.stage;
            if (stage == GpuStage::ps) exact_pixel_code = exact;
            if (i == 0) first_stage = stage;
            if (!interfaces.emplace(stage, std::move(matched)).second)
                throw UnsupportedComputeShader("duplicate reflected graphics stage");
        }
        if (!interfaces.count(GpuStage::vs) || !interfaces.count(GpuStage::ps))
            throw UnsupportedComputeShader("missing vertex or pixel interface");
        const auto &pixel_defaults = interfaces.at(GpuStage::ps);
        stage_wave32 = {{interfaces.at(GpuStage::vs).wave32, pixel_defaults.wave32}};
        if (fixed_entry) {
            // Fixed slot 57 supplies ADDR and NUM_INTERP, not ENA. Intersect
            // the observed ABI with the reviewed stage and the raw consumers.
            if (!packed_position_only) {
                const auto max_interpolants = std::min<size_t>(D3D12_VS_OUTPUT_REGISTER_COUNT, pixel_defaults.attributes.size());
                if ((!interpolants && !exact_pair) || interpolants > max_interpolants)
                    throw UnsupportedComputeShader("captured interpolation count disagrees with pixel interface");
                const bool matched_address = address == pixel_defaults.pixel_input_address;
                float_position_only = !interpolants && matched_address && address && !(address & ~0x0f00u);
                packed_xy = interpolants && address == 0x8002 && pixel_defaults.pixel_input_address == 0x302;
                if (!(matched_address && (address == 2 || (!interpolants && address == 0))) &&
                    !float_position_only && !packed_xy)
                    throw UnsupportedComputeShader("unsupported fixed pixel entry layout");
            }
            captured_interp_count = interpolants;
            entry = "psin1";
            word(entry, address);
            word(entry, address);
            pixel_entry = entry;
        }
        if (exact_pair && !pixel_entry.empty()) {
            auto &ps = interfaces.at(GpuStage::ps);
            uint32_t enable_mask = 0, address_mask = 0;
            if (pixel_entry.size() != 13 || pixel_entry.substr(0, 5) != "psin1")
                throw UnsupportedComputeShader("invalid raw pixel entry record");
            std::memcpy(&enable_mask, pixel_entry.data() + 5, 4);
            std::memcpy(&address_mask, pixel_entry.data() + 9, 4);
            if (enable_mask > 0xffff || address_mask > 0xffff || (enable_mask & ~address_mask))
                throw UnsupportedComputeShader("contradictory pixel input enable/address masks");
            exact_pair = ps.pixel_input_address == address_mask;
            if (exact_pair) {
                ps.pixel_input_enable = enable_mask;
                ps.pixel_interpolant_count = captured_interp_count;
            }
        }
        if (pixel_entry.empty() && !exact_pair) {
            const auto &ps = interfaces.at(GpuStage::ps);
            if (ps.pixel_input_address != 2 || ps.attributes.empty() || ps.attributes.size() > 7)
                throw UnsupportedComputeShader("raw graphics requires its captured pixel entry");
            entry = "psin1";
            word(entry, ps.pixel_input_address);
            word(entry, ps.pixel_input_address);
            pixel_entry = entry;
        }
    }
    DirectGraphicsPair pair;
    if (exact_pair) {
        for (size_t i = 0; i < raw.size(); ++i) {
            auto type = i == 0 ? *first_stage : *first_stage == GpuStage::vs ? GpuStage::ps : GpuStage::vs;
            auto &stage = interfaces.at(type);
            stage.code.assign(raw[i]);
            stage.exports.clear();
        }
        interfaces.at(GpuStage::ps).target_components = targets;
        pair = translate_reflected_graphics(interfaces.at(GpuStage::vs),interfaces.at(GpuStage::ps),layout);
    } else pair = translate_graphics_pair(a, b, layout, pixel_entry, first_stage, targets, stage_wave32,
                                         captured_interp_count && *captured_interp_count > 7);
    if (packed_position_only) {
        // The captured zero count describes the running program. A catalog
        // variant can still contain PARAM attributes that it has dropped.
        const auto &inputs = pair.pixel.inputs;
        if (inputs.size() != 1 || inputs.front().name != "SV_Position" || inputs.front().kind != 3 ||
            inputs.front().index != 0 || inputs.front().component != 9 || inputs.front().first != 0 ||
            (inputs.front().used & 3) != 3 || inputs.front().interpolation != 4)
            throw UnsupportedComputeShader("fixed packed pixel entry requires screen XY without interpolants");
    } else if (fixed_entry && !reflected && captured_interp_count) {
        for (const auto &r : pair.pixel.inputs) {
            if (r.kind == 28 || r.name == "SV_Position") continue;
            if (r.name != "TEXCOORD" || r.index / 4 >= *captured_interp_count)
                throw UnsupportedComputeShader("raw interpolation exceeds captured pixel entry");
        }
    }
    pair.target_components = targets;
    if (!packed_position_only && !entry.empty() && reflected) {
        const auto &attrs = interfaces.at(GpuStage::ps).attributes;
        std::vector<unsigned> channels(attrs.size());
        for (const auto &r : pair.pixel.inputs) {
            if (r.kind == 28 && r.interpolation == 2 && captured_interp_count != 0) continue;
            if (packed_xy && r.kind == 3 && r.name == "SV_Position" && r.first == 0 &&
                r.index == 0 && r.width == 4 && r.interpolation == 4) continue;
            if (float_position_only && r.kind == 3 && r.name == "SV_Position" && r.component == 9 &&
                r.index == 0 && r.interpolation == 4) continue;
            // Exact lowering checks the guest locations at each VINTRP and
            // links the reflected row and channels to their VS producer.
            // A desktop semantic index need not encode a guest PARAM index.
            if (fixed_entry && exact_pair && r.kind == 0 && r.name == "TEXCOORD" &&
                (r.interpolation == 2 || r.interpolation == 1)) continue;
            // Fixed pipelines may specialize individual components from
            // P1/P2 to VINTRP_MOV P0. The raw front end links each observed
            // component to a VS PARAM channel and emits flat mode only for
            // that P0 instruction. It may drop unused reflected rows, too.
            if (r.name != "TEXCOORD" || r.index / 4 >= channels.size() ||
                (captured_interp_count && r.index / 4 >= *captured_interp_count) ||
                (r.interpolation != 2 && !(fixed_entry && r.interpolation == 1)) ||
                r.width != 1 || r.first != r.index % 4)
                throw UnsupportedComputeShader("raw and reflected interpolation inputs disagree");
            channels[r.index / 4] |= 1u << r.first;
        }
        for (const auto &attr : attrs) {
            // A specialized raw PS can read more components of the same PARAM
            // than its library variant. The raw VS/PS link above has already
            // checked every consumed component against a matching VS export.
            const bool linked_raw_row = fixed_entry && !exact_pixel_code && attr.row == attr.location;
            if (attr.usage != 6 || attr.location >= channels.size() || attr.flags != 2 ||
                (!linked_raw_row && (channels[attr.location] & ~attr.mask)) || !attr.mask)
                throw UnsupportedComputeShader("raw and reflected interpolation channels disagree at location " +
                    std::to_string(attr.location) + " (usage " + std::to_string(attr.usage) + ", flags " +
                    std::to_string(attr.flags) + ", reflected mask " + std::to_string(attr.mask) +
                    ", raw mask " + std::to_string(attr.location < channels.size() ? channels[attr.location] : 0) + ")");
            channels[attr.location] = 0;
        }
        if (std::any_of(channels.begin(), channels.end(), [](unsigned bits) { return bits != 0; }))
            throw UnsupportedComputeShader("raw interpolation has no reflected attribute");
    }
    pair.input_layout = vertex_layout(effective_layout(pair.vertex), pair.vertex);
    if (!root.empty()) {
        const bool raw_fixed = fixed_entry && !reflected && a.substr(0, 4) != "DXBC" && b.substr(0, 4) != "DXBC";
        for (auto *stage : {&pair.vertex, &pair.pixel}) {
            const bool vertex = stage == &pair.vertex;
            const auto visibility = vertex ? D3D12_SHADER_VISIBILITY_VERTEX : D3D12_SHADER_VISIBILITY_PIXEL;
            auto parameter = [&](unsigned index) -> const D3D12_ROOT_PARAMETER1 & {
                if (index >= layout.NumParameters ||
                    layout.Flags & (vertex ? D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS
                                           : D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS))
                    throw UnsupportedComputeShader("graphics root parameter inaccessible");
                const auto &p = layout.pParameters[index];
                if (p.ShaderVisibility != D3D12_SHADER_VISIBILITY_ALL && p.ShaderVisibility != visibility)
                    throw UnsupportedComputeShader("graphics root parameter stage visibility mismatch");
                return p;
            };
            for (const auto &c : stage->constants) {
                const auto &p = parameter(c.root_parameter);
                if (p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ||
                    c.count > p.Constants.Num32BitValues)
                    throw UnsupportedComputeShader("graphics root constant span mismatch");
            }
            for (auto &binding : stage->bindings) {
                const auto &p = parameter(binding.root_parameter);
                if (binding.kind == ComputeViewKind::root_buffer_srv) {
                    if (p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_CBV && p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_SRV)
                        throw UnsupportedComputeShader("graphics scalar load requires a root CBV or SRV");
                    continue;
                }
                if (p.ParameterType != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE || binding.byte_offset % 32)
                    throw UnsupportedComputeShader("graphics binding is outside a descriptor table");
                const auto slot = binding.byte_offset / 32;
                const auto kind =
                    compute_uav(binding.kind) ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
                uint64_t next = 0, extent = 0;
                bool found = false;
                bool resource_table = false;
                bool in_cbv = false;
                for (unsigned i = 0; i < p.DescriptorTable.NumDescriptorRanges; ++i) {
                    const auto &range = p.DescriptorTable.pDescriptorRanges[i];
                    const uint64_t first =
                        range.OffsetInDescriptorsFromTableStart == D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND
                            ? next
                            : range.OffsetInDescriptorsFromTableStart;
                    next = first + range.NumDescriptors;
                    extent = (std::max)(extent, next);
                    resource_table |= range.RangeType != D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
                    in_cbv |= first <= slot && slot < next && range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
                    // Scalar buffer loads also consume CBV table records. The
                    // resolver supplies a raw SRV over the recorded CBV window.
                    if (first <= slot && slot < next && (kind == range.RangeType ||
                        (accepts_cbv_window(binding.kind) && range.RangeType == D3D12_DESCRIPTOR_RANGE_TYPE_CBV)))
                        found = true;
                }
                if (reflected && binding.array_count == 1) {
                    const auto &iface = interfaces.at(vertex ? GpuStage::vs : GpuStage::ps);
                    unsigned sgpr = 8;
                    for (unsigned k = 0; k < binding.root_parameter; ++k) {
                        const auto &prev = layout.pParameters[k];
                        sgpr += prev.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE ? 1 :
                                prev.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS ? prev.Constants.Num32BitValues : 2;
                    }
                    const bool used = apply_reflected_table_use(binding, iface,
                        exact_pair ? std::optional<unsigned>{} : std::optional<unsigned>{sgpr});
                    const bool needs_record = !found || (!exact_pair && (accepts_cbv_window(binding.kind) ||
                                                                         binding.kind == ComputeViewKind::texture_srv ||
                                                                         binding.kind == ComputeViewKind::d16_sample_srv));
                    if (!used && needs_record && binding.kind != ComputeViewKind::heap_stride_srv)
                        throw UnsupportedComputeShader(std::string("missing reflected resource: ") + (vertex ? "VS" : "PS") + " root " + std::to_string(binding.root_parameter) + " offset " + std::to_string(binding.byte_offset) + " kind " + std::to_string(static_cast<unsigned>(binding.kind)) + " user SGPR " + std::to_string(sgpr));
                    found |= used;
                }
                apply_scalar_table_layout(binding, p.DescriptorTable);
                // A raw fixed stage has the guest table address and uses physical
                // byte offsets. The runtime must prove an outlying read against
                // the bound heap record before using it. The declared range type
                // does not reach the shader, so a texture read from a CBV range
                // slot gets the same proof: the record must be a typed SRV.
                if (!found && raw_fixed && resource_table && extent && (slot >= extent || in_cbv) &&
                    binding.shader_register < 32 && binding.array_count == 1) {
                    const bool fixed_buffer = binding.kind == ComputeViewKind::buffer_srv && !binding.dynamic_scalar_load &&
                        binding.required_bytes && binding.required_bytes <= (16u << 20);
                    const bool texture = binding.kind == ComputeViewKind::texture_srv &&
                        (binding.image_dimension <= 2 || binding.image_dimension == 5);
                    if (fixed_buffer || texture) {
                        pair.physical_table_srvs |= std::uint32_t{1} << binding.shader_register;
                        found = true;
                    }
                }
                if (!found)
                    throw UnsupportedComputeShader(std::string("graphics descriptor range does not cover resource: ") +
                        (vertex ? "VS" : "PS") + " root " + std::to_string(binding.root_parameter) +
                        " byte offset " + std::to_string(binding.byte_offset) + " slot " + std::to_string(slot));
            }
        }
    }
    if (write_cache && !cache.empty()) {
        auto vertex = encode(pair.vertex);
        payload.clear();
        word(payload, pair.physical_table_srvs);
        word(payload, static_cast<uint32_t>(vertex.size()));
        payload += vertex;
        payload += encode(pair.pixel);
        publish(path, key, payload);
    }
    return verified(std::move(pair));
}

static const char *view_kind_name(ComputeViewKind kind) {
    static const char *const names[] = {
        "buffer_srv", "typed_buffer_srv", "texture_srv", "texture_uav", "raw_vector_srv", "half_scalar_uav",
        "heap_stride_srv", "raw_buffer_uav", "typed_buffer_uav", "half_buffer_uav", "root_buffer_srv",
        "comparison_texture_srv", "half2_texture_uav", "half4_texture_uav", "cube_sample_srv", "cube_comparison_srv",
        "indexed_atomic_uav", "d16_sample_srv", "byte_window_srv", "heap_buffer_srv", "heap_sampler",
        "uint_texture_uav", "float_texture_uav", "float2_texture_uav", "float3_texture_uav", "packed_d16_x_uav",
        "indexed_raw_srv", "heap_typed_srv", "root_buffer_uav", "heap_token_srv", "heap_token_dims_srv",
        "heap_token_miss_uav", "d16_load_srv"};
    // ponytail: catches a renamed last kind, not one appended after it; extend both together.
    static_assert(std::size(names) == static_cast<size_t>(ComputeViewKind::d16_load_srv) + 1);
    const auto index = static_cast<size_t>(kind);
    return index < std::size(names) ? names[index] : "unknown";
}

// "SRV kind texture_srv 3d": the binding kind, and for image kinds the ISA dimension and a descriptor array.
static std::string view_shape(const char *type, const ComputeViewBinding &b) {
    std::string out = std::string(type) + " kind " + view_kind_name(b.kind);
    if (std::string_view(out).find("texture") != std::string_view::npos ||
        std::string_view(out).find("sample") != std::string_view::npos ||
        std::string_view(out).find("cube") != std::string_view::npos) {
        static const char *const dims[] = {"1d", "2d", "3d", "cube", "1d-array", "2d-array", "2d-msaa", "2d-msaa-array"};
        out += ' ';
        out += b.image_dimension < std::size(dims) ? dims[b.image_dimension] : "unknown-dimension";
    }
    if (b.array_count != 1)
        out += " array";
    return out;
}

std::optional<std::string> format_compute_runtime_manifest(const NativeComputeShader &program, std::string *reason) {
    auto refuse = [&](std::string why) -> std::optional<std::string> {
        if (reason)
            *reason = std::move(why);
        return std::nullopt;
    };
    if (!program.group[0] || !program.group[1] || !program.group[2])
        return refuse("group size has a zero dimension");
    unsigned ud_count = 0;
    for (const auto &block : program.constants) {
        if (block.root_parameter >= 16)
            return refuse("root constants above root parameter 15");
        if (block.count > 8)
            return refuse("more than 8 root constants in one root parameter");
        ud_count += block.count;
    }
    ud_count += static_cast<unsigned>(program.stride_sources.size() + program.image_fields.size()) +
                program.heap_token_word_count;
    if (ud_count > 32)
        return refuse("more than 32 user data words");

    auto sorted = program.bindings;
    // The directly indexed sampler heap (#3076) is no SRV or UAV register and has no table: its one binding leaves the
    // view bookkeeping below and becomes the line `smpidx <bytes>`, the span the program reads (16 bytes per title entry,
    // whole entries below the fallback entry 2047 that the translator never reads). A binding the runtime cannot bind
    // keeps the reason this function always gave for the sampler heap.
    unsigned sampler_heap_bytes = 0;
    for (auto at = sorted.begin(); at != sorted.end();) {
        if (at->kind != ComputeViewKind::heap_sampler) {
            ++at;
            continue;
        }
        if (sampler_heap_bytes || at->root_parameter != compute_sampler_heap || at->shader_register != 0 ||
            at->array_count != 1 || !at->required_bytes || at->required_bytes % 16 || at->required_bytes > 16 * 2047)
            return refuse("sampler heap");
        sampler_heap_bytes = at->required_bytes;
        at = sorted.erase(at);
    }
    std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
        const bool ua = compute_uav(a.kind), ub = compute_uav(b.kind);
        if (ua != ub)
            return !ua;
        return a.shader_register < b.shader_register;
    });

    unsigned srv_count = 0, uav_count = 0, atomic_uav_count = 0;
    std::ostringstream srv_lines, uav_lines, sampler_lines;
    unsigned token_views[3]{};
    for (const auto &b : sorted) {
        // The runtime-provided views of GPU-selected heap textures: the view token memory, the dimension table and the
        // miss counter. They take table registers like any view; the runtime reader does not bind them yet.
        const bool token_view = b.kind == ComputeViewKind::heap_token_srv || b.kind == ComputeViewKind::heap_token_dims_srv ||
                                b.kind == ComputeViewKind::heap_token_miss_uav;
        if (token_view != (b.root_parameter == compute_heap_token))
            return refuse("heap token view with another root parameter");
        if (token_view) {
            if (!program.heap_token_word_count || b.array_count != 1)
                return refuse("heap token view without heap token words");
            const bool miss = b.kind == ComputeViewKind::heap_token_miss_uav;
            if (b.shader_register != (miss ? uav_count++ : srv_count++))
                return refuse(miss ? "UAV registers not contiguous" : "SRV registers not contiguous");
            ++token_views[b.kind == ComputeViewKind::heap_token_srv ? 0 : b.kind == ComputeViewKind::heap_token_dims_srv ? 1 : 2];
            (miss ? uav_lines : srv_lines) << (miss ? "uav " : "srv ") << b.shader_register
                << (miss ? " heaptokmiss" : b.kind == ComputeViewKind::heap_token_srv ? " heaptok" : " heaptokdims") << '\n';
            continue;
        }
        if (b.root_parameter == compute_resource_heap)
            return refuse("resource heap view");
        if (b.root_parameter == compute_sampler_heap)
            return refuse("sampler heap");
        if (b.root_parameter >= 16)
            return refuse("view above root parameter 15");
        if (!compute_uav(b.kind)) {
            if (b.shader_register != srv_count++)
                return refuse("SRV registers not contiguous");
            if (b.kind == ComputeViewKind::buffer_srv || b.kind == ComputeViewKind::raw_vector_srv ||
                b.kind == ComputeViewKind::byte_window_srv) {
                srv_lines << "srv " << b.shader_register << " buf table " << b.root_parameter << ' ' << b.byte_offset;
                if (b.requires_identity_dst_sel)
                    srv_lines << " identity_dst_sel";
                srv_lines << '\n';
            } else if (b.kind == ComputeViewKind::root_buffer_srv && b.byte_offset == 0 && b.array_count == 1 &&
                       !b.requires_identity_dst_sel &&
                       b.scalar_table != ComputeViewBinding::ScalarTable::declared_cbv &&
                       b.scalar_table != ComputeViewBinding::ScalarTable::reflected_cbv) {
                // One root SRV descriptor, read from the start: the same line format_graphics_runtime_manifest
                // publishes and the compute Dispatch reader parses (`srv <i> buf root <param>`). A root CBV
                // (declared or reflected) has no line: Dispatch refuses non-SRV root parameters, so it falls
                // through to the `SRV kind root_buffer_srv` refusal below instead of publishing a manifest
                // that never dispatches. Any other shape stays refused by name below, and stride words still
                // refuse it (not a raw vector SRV).
                srv_lines << "srv " << b.shader_register << " buf root " << b.root_parameter << '\n';
            } else if (b.kind == ComputeViewKind::typed_buffer_srv && b.array_count == 1 &&
                       typed_dword_view_bytes(b.required_bytes)) {
                // buffer_load_format_*: read as Buffer<uint4>; bytes is the widest load (4 per component).
                srv_lines << "srv " << b.shader_register << " typed table " << b.root_parameter << ' ' << b.byte_offset
                          << " bytes " << b.required_bytes << '\n';
            } else if ((b.kind == ComputeViewKind::texture_srv || b.kind == ComputeViewKind::d16_sample_srv) &&
                       b.array_count == 1 &&
                       (b.image_dimension == 0 || b.image_dimension == 1 || b.image_dimension == 2 ||
                        b.image_dimension == 5)) {
                const char *tex = b.image_dimension == 0   ? "tex1d"
                                  : b.image_dimension == 1 ? "tex2d"
                                  : b.image_dimension == 2 ? "tex3d"
                                                           : "tex2da";
                srv_lines << "srv " << b.shader_register << ' ' << tex << " table " << b.root_parameter << ' '
                          << b.byte_offset << '\n';
            } else if (b.kind == ComputeViewKind::comparison_texture_srv && b.array_count == 1 &&
                       (b.image_dimension == 1 || b.image_dimension == 5)) {
                // A comparison sample reads its texture through the same kind of view as a plain one; the
                // sampler line below carries the comparison. Only 2D and 2D-array comparisons can reach
                // here: the translator refuses a compare op unless the dimension is 1, 3 or 5
                // (src/gfx1013_direct_compute.inl), and dimension 3 is the cube kind
                // (cube_comparison_srv), which stays refused by name. A 1D or 3D comparison is refused
                // below, like the cube.
                srv_lines << "srv " << b.shader_register << ' '
                          << (b.image_dimension == 5 ? "tex2da" : "tex2d") << " table " << b.root_parameter << ' '
                          << b.byte_offset << '\n';
            } else if (b.kind == ComputeViewKind::cube_sample_srv && b.array_count == 1 && b.image_dimension == 3) {
                // The program declares a TextureCubeArray (resource kind 9); the runtime binds the title's cube view
                // as a one-cube array. `texcube` keeps its draw meaning (TextureCube).
                srv_lines << "srv " << b.shader_register << " texcubearr table " << b.root_parameter << ' '
                          << b.byte_offset << '\n';
            } else {
                return refuse(view_shape("SRV", b));
            }
        } else {
            if (b.shader_register != uav_count++)
                return refuse("UAV registers not contiguous");
            if (b.kind == ComputeViewKind::raw_buffer_uav) {
                uav_lines << "uav " << b.shader_register << " table " << b.root_parameter << ' ' << b.byte_offset
                          << '\n';
            } else if (runtime_root_buffer_uav(b)) {
                uav_lines << "uav " << b.shader_register << " root " << b.root_parameter << '\n';
            } else if (b.kind == ComputeViewKind::half_buffer_uav && b.array_count == 1 &&
                       (b.required_bytes == 2 || b.required_bytes == 4 || b.required_bytes == 8)) {
                uav_lines << "uav " << b.shader_register << " bufhalf table " << b.root_parameter << ' '
                          << b.byte_offset << " bytes " << b.required_bytes << '\n';
            } else if (b.kind == ComputeViewKind::typed_buffer_uav && b.array_count == 1 &&
                       typed_dword_view_bytes(b.required_bytes)) {
                // buffer_store_format_*: an RWBuffer<uint4>; bytes is the stored width (4 per component).
                uav_lines << "uav " << b.shader_register << " typed table " << b.root_parameter << ' ' << b.byte_offset
                          << " bytes " << b.required_bytes << '\n';
            } else if (b.kind == ComputeViewKind::packed_d16_x_uav && b.array_count == 1 && b.required_bytes == 2) {
                uav_lines << "uav " << b.shader_register << " packed_d16_x table " << b.root_parameter << ' '
                          << b.byte_offset << '\n';
            } else if (b.kind == ComputeViewKind::uint_texture_uav && b.array_count == 1 &&
                       (b.image_dimension == 1 || b.image_dimension == 2)) {
                uav_lines << "uav " << b.shader_register << (b.image_dimension == 2 ? " tex3d" : " tex2d")
                          << " uint table " << b.root_parameter << ' '
                          << b.byte_offset << " channels 1\n";
            } else if (const auto channels = exact_texture_uav_channels(b.kind); channels && b.array_count == 1 &&
                       (b.image_dimension == 1 || b.image_dimension == 2 || b.image_dimension == 5)) {
                const char *dimension = b.image_dimension == 2 ? "tex3d" : b.image_dimension == 5 ? "tex2da" : "tex2d";
                uav_lines << "uav " << b.shader_register << ' ' << dimension << " float table " << b.root_parameter
                          << ' ' << b.byte_offset << " channels " << channels << '\n';
            } else if (b.kind == ComputeViewKind::indexed_atomic_uav && b.array_count == 1 &&
                       b.required_bytes == 4) {
                // One indexed atomic UAV: the runtime binds it from a slot-19 token view and fills the
                // {stride, count} root constants the translated program reads at b(register + 1). Any other
                // shape stays refused by name below.
                ++atomic_uav_count;
                uav_lines << "uav " << b.shader_register << " atomic table " << b.root_parameter << ' '
                          << b.byte_offset << '\n';
            } else if ((b.kind == ComputeViewKind::texture_uav || b.kind == ComputeViewKind::half4_texture_uav) &&
                       b.array_count == 1) {
                const char *tex;
                switch (b.image_dimension) {
                case 0: tex = "tex1d"; break;
                case 1: tex = "tex2d"; break;
                case 2: tex = "tex3d"; break;
                case 5: tex = "tex2da"; break;
                default: return refuse(view_shape("UAV", b));
                }
                uav_lines << "uav " << b.shader_register << ' ' << tex
                          << " float table " << b.root_parameter << ' ' << b.byte_offset << " channels 4\n";
            } else {
                return refuse(view_shape("UAV", b));
            }
        }
    }
    if (srv_count > 32)
        return refuse("more than 32 SRVs");
    if (uav_count > 16)
        return refuse("more than 16 UAVs");
    // D3D12 caps a root signature at 64 DWORDs: parameter 0 takes max(1, ud_count), the view
    // descriptor table takes 1 when any SRV or UAV is bound, and each indexed atomic UAV adds a
    // 2-DWORD 32-bit-constants parameter.
    const unsigned root_dwords =
        (ud_count ? ud_count : 1u) + ((srv_count || uav_count) ? 1u : 0u) + 2u * atomic_uav_count;
    if (root_dwords > 64)
        return refuse("root signature exceeds 64 DWORDs");

    for (size_t i = 0; i < program.samplers.size(); ++i) {
        const auto &s = program.samplers[i];
        // A comparison sampler is its own static sampler (smpc), never an smpl: the comparison wins over
        // the LOD limits, as in format_graphics_runtime_manifest and the dispatch reader.
        const char *tag = s.comparison ? "smpc" : s.explicit_lod ? "smpl" : "smp";
        char line[64];
        std::snprintf(line, sizeof(line), "%s %zu %08x %08x %08x %08x\n", tag, i,
                      s.words[0], s.words[1], s.words[2], s.words[3]);
        sampler_lines << line;
    }

    std::ostringstream out;
    out << "x2w-manifest 2\nstage cs\ngroup " << program.group[0] << ' ' << program.group[1] << ' ' << program.group[2]
        << "\nud " << ud_count << '\n';
    unsigned ud_index = 0;
    for (const auto &block : program.constants)
        for (unsigned j = 0; j < block.count; ++j)
            out << "udsrc " << ud_index++ << " rootconst " << block.root_parameter << ' ' << j << '\n';
    for (const auto& source : program.stride_sources) {
        const auto reg = source.shader_register;
        const auto kind = source.writable ? ComputeViewKind::raw_buffer_uav : ComputeViewKind::raw_vector_srv;
        if (reg >= (source.writable ? uav_count : srv_count) ||
            sorted[(source.writable ? srv_count : 0) + reg].kind != kind ||
            sorted[(source.writable ? srv_count : 0) + reg].array_count != 1)
            return refuse(source.writable ? "stride words from a view that is not one raw buffer UAV"
                                          : "stride words from a view that is not one raw vector SRV");
        out << "udsrc " << ud_index++ << (source.writable ? " uav_stride " : " stride ") << reg << '\n';
    }
    for (const auto &[srv, field] : program.image_fields) {
        if (srv >= srv_count || sorted[srv].kind != ComputeViewKind::texture_srv || sorted[srv].array_count != 1 ||
            sorted[srv].image_dimension != 1 || field > 1)
            return refuse("image field words from a view that is not one 2D texture SRV");
        out << "udsrc " << ud_index++ << (field ? " imgbase " : " imgwidth ") << srv << '\n';
    }
    if (program.heap_token_word_count) {
        if (program.heap_token_word_count != 5 && program.heap_token_word_count != 7)
            return refuse("heap token words are five, or seven with a token buffer");
        if (token_views[0] != 1 || token_views[1] != 1 || token_views[2] != 1)
            return refuse("heap token words without the three heap token views");
        const char *const names[]{"base1d", "base2d", "base2da", "count", "null", "baseraw", "nullraw"};
        for (unsigned k = 0; k < program.heap_token_word_count; ++k)
            out << "udsrc " << ud_index++ << " heaptok " << names[k] << '\n';
    }
    out << srv_lines.str() << uav_lines.str() << sampler_lines.str();
    if (sampler_heap_bytes)
        out << "smpidx " << sampler_heap_bytes << '\n';
    out << "native " << native_compute_output_revision << '\n';
    return out.str();
}

std::optional<std::string> format_graphics_runtime_manifest(const DirectGraphicsPair &pair, std::string_view rtv_request) {
    const bool fixed_stream = pair.vertex.vertex_fetch && !pair.input_layout.empty();
    if (pair.vertex.vertex_fetch != !pair.input_layout.empty())
        return std::nullopt;
    for (const auto &e : pair.input_layout)
        if (e.semantic != "X2W_RAW_VERTEX" || e.slot || e.offset != e.index || e.classification || e.step_rate ||
            !e.used || (e.format != DXGI_FORMAT_R8_UNORM && e.format != DXGI_FORMAT_R8G8_UNORM &&
                        e.format != DXGI_FORMAT_R8G8B8A8_UNORM && e.format != DXGI_FORMAT_R32G32_UINT &&
                        e.format != DXGI_FORMAT_R32G32B32_UINT && e.format != DXGI_FORMAT_R32G32B32A32_UINT &&
                        e.format != DXGI_FORMAT_R8_UINT))
            return std::nullopt;
    for (const auto &in : pair.vertex.inputs)
        if (in.name != "SV_VertexID" && in.name != "SV_InstanceID" && !(fixed_stream && in.name == "X2W_RAW_VERTEX"))
            return std::nullopt;
    // An integer target is published only for the RTV variant whose format asked for that type.
    for (const auto &out : pair.pixel.outputs)
        if (out.name == "SV_Target" && out.component != 9 &&
            (out.index >= pair.target_components.size() || out.component != pair.target_components[out.index]))
            return std::nullopt;

    std::optional<NativeGraphicsBindings> maybe_bindings;
    GraphicsConstantLayout constants;
    try {
        maybe_bindings.emplace(pair);
        constants = pair.constant_layout();
    } catch (const std::exception &) {
        return std::nullopt;
    }
    const auto &bindings = *maybe_bindings;
    const unsigned uav_count = static_cast<unsigned>(bindings.views.size()) - bindings.srv_count;
    if (bindings.srv_count > 32 || uav_count > 8)
        return std::nullopt;
    for (unsigned count : constants.counts)
        if (count > 8)
            return std::nullopt;
    const unsigned total_constants = constants.offset(static_cast<unsigned>(constants.counts.size()));
    if (total_constants > 32)
        return std::nullopt;

    std::ostringstream srv_lines, uav_lines, sampler_lines;
    for (unsigned i = 0; i < bindings.srv_count; ++i) {
        const auto &b = bindings.views[i];
        if (b.root_parameter >= 16)
            return std::nullopt;
        if (b.kind == ComputeViewKind::buffer_srv || b.kind == ComputeViewKind::raw_vector_srv ||
            b.kind == ComputeViewKind::byte_window_srv) {
            srv_lines << "srv " << i << " buf table " << b.root_parameter << ' ' << b.byte_offset << '\n';
        } else if (b.kind == ComputeViewKind::indexed_raw_srv && b.array_count == 1 &&
                   b.required_bytes && !(b.required_bytes % 4) && b.required_bytes <= 2048) {
            srv_lines << "srv " << i << " idxbuf table " << b.root_parameter << ' ' << b.byte_offset << ' ' << b.required_bytes << '\n';
        } else if (b.kind == ComputeViewKind::root_buffer_srv && b.byte_offset == 0 && b.array_count == 1) {
            srv_lines << "srv " << i << " buf root " << b.root_parameter << '\n';
        } else if (b.kind == ComputeViewKind::texture_srv || b.kind == ComputeViewKind::comparison_texture_srv) {
            const char *tex = b.image_dimension == 0   ? "tex1d"
                              : b.image_dimension == 1 ? "tex2d"
                              : b.image_dimension == 2 ? "tex3d"
                              : b.image_dimension == 5 ? "tex2da"
                                                       : nullptr;
            if (!tex)
                return std::nullopt;
            srv_lines << "srv " << i << ' ' << tex << " table " << b.root_parameter << ' ' << b.byte_offset << '\n';
        } else {
            return std::nullopt;
        }
        if (pair.physical_table_srvs & (std::uint32_t{1} << i))
            srv_lines << "tablecheck " << i << ' ' << (b.kind == ComputeViewKind::buffer_srv ? b.required_bytes : 0) << '\n';
    }
    for (unsigned j = 0; j < uav_count; ++j) {
        const auto &b = bindings.views[bindings.srv_count + j];
        if (b.root_parameter >= 16 || b.array_count != 1)
            return std::nullopt;
        if (b.kind == ComputeViewKind::raw_buffer_uav) {
            // First slice: one pixel UAV with no other resource views. Vertex stores,
            // mixed views and aliases need their own runtime acceptance.
            if (uav_count != 1 || bindings.srv_count || !pair.vertex.bindings.empty())
                return std::nullopt;
            uav_lines << "uav " << j << " raw table " << b.root_parameter << ' ' << b.byte_offset << '\n';
            continue;
        }
        if (b.kind != ComputeViewKind::texture_uav && b.kind != ComputeViewKind::half4_texture_uav)
            return std::nullopt;
        if (b.image_dimension != 1 && b.image_dimension != 5)
            return std::nullopt;
        uav_lines << "uav " << j << (b.image_dimension == 5 ? " tex2da table " : " tex2d table ") << b.root_parameter
                  << ' ' << b.byte_offset << '\n';
    }
    if (bindings.samplers.heap) sampler_lines << "smpheap 2048 1 fallback 2047\n";
    for (size_t i = 0; i < bindings.samplers.statics.size(); ++i) {
        const auto &w = bindings.samplers.statics[i];
        const bool cmp = i < bindings.samplers.comparison.size() && bindings.samplers.comparison[i];
        const bool lod = !cmp && i < bindings.samplers.lod_limits.size() && bindings.samplers.lod_limits[i];
        char line[64];
        std::snprintf(line, sizeof(line), "%s %zu %08x %08x %08x %08x\n", cmp ? "smpc" : lod ? "smpl" : "smp", i, w[0],
                      w[1], w[2], w[3]);
        sampler_lines << line;
    }

    unsigned params = 0;
    for (const auto &out : pair.vertex.outputs)
        if (out.name == "TEXCOORD")
            params = (std::max)(params, out.index / 4 + 1);

    std::ostringstream out;
    const unsigned version = pair.physical_table_srvs ? 4 : fixed_stream ? 3 : uav_count ? 2 : 1;
    out << "x2w-manifest " << version << "\nud " << (total_constants ? total_constants : 1u) << '\n';
    for (const auto &e : pair.input_layout)
        out << "fixedvb " << e.offset << ' ' << e.format << '\n';
    if (!total_constants) {
        out << "udsrc 0 rect\n";
    } else {
        unsigned ud_index = 0;
        for (unsigned r = 0; r < constants.counts.size(); ++r)
            for (unsigned j = 0; j < constants.counts[r]; ++j)
                out << "udsrc " << ud_index++ << " rootconst " << r << ' ' << j << '\n';
    }
    out << srv_lines.str() << uav_lines.str() << sampler_lines.str() << "params " << params << "\ntargets";
    bool any_target = false;
    for (unsigned t = 0; t < pair.pixel.pixel_writes.size(); ++t) {
        if (!pair.pixel.pixel_writes[t])
            continue;
        out << ' ' << t;
        any_target = true;
    }
    if (!any_target)
        out << ' ';
    out << '\n';
    for (unsigned t = 0; t < pair.pixel.pixel_writes.size(); ++t) {
        const unsigned mask = pair.pixel.pixel_writes[t];
        if (mask > 0 && mask < 0xf) {
            char line[16];
            std::snprintf(line, sizeof(line), "wmask %u 0x%x\n", t, mask);
            out << line;
        }
    }
    if (!rtv_request.empty())
        out << rtv_request << '\n';
    return out.str();
}
} // namespace x2w
