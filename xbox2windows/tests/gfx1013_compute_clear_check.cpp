// Refusal and mutation tests for x2w::replay_group_clear
// (src/gfx1013_compute_clear.cpp, Refs #1149).
//
// The check calls replay_group_clear directly on synthetic
// req_<key>.c67 requests built in a per-case temporary directory: the
// code words, the 28-byte state block A, the 96-byte descriptor and the
// root signature are all written by this file, and the request key is
// the same FNV-1a key read_compute_request verifies, so a tampered part
// is refused before the clear replay runs. The root signature is
// serialized with D3D12SerializeVersionedRootSignature; no GPU, no
// device, and no dxc.exe is needed.
//
// Usage: gfx1013_compute_clear_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently. A refusal case pins the exact std::runtime_error
// substring replay_group_clear throws, including the byte offset for
// the "unsupported group-clear operand or instruction at byte N"
// refusals inside the instruction loop.

#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gfx1013_compute_clear.h"
#include "shader_compute_request.h"

namespace fs = std::filesystem;
namespace {

using Microsoft::WRL::ComPtr;

int g_failures = 0;

void fail(const char* name, const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", name, message.c_str());
    ++g_failures;
}

// ---------------------------------------------------------------------------
// Synthetic instruction words (gfx1013 encodings, as in
// tests/native_compute_clear_check.py).
// ---------------------------------------------------------------------------

std::uint32_t mov_word(unsigned dst, unsigned src) {
    return 0xbe800300u | (static_cast<std::uint32_t>(dst) << 16) |
           static_cast<std::uint32_t>(src);
}

std::vector<std::uint32_t> load_words(unsigned dst, unsigned base_half, std::uint32_t offset) {
    return {0xf4080000u | (static_cast<std::uint32_t>(dst) << 6) |
                static_cast<std::uint32_t>(base_half),
            0xfa000000u | offset};
}

std::vector<std::uint32_t> s_and_words(unsigned dst, unsigned src, std::uint32_t literal) {
    return {0x8700ff00u | (static_cast<std::uint32_t>(dst) << 16) |
                static_cast<std::uint32_t>(src),
            literal};
}

std::vector<std::uint32_t> lshr_words(unsigned dst, std::uint32_t immediate) {
    return {0xd7000000u | static_cast<std::uint32_t>(dst), immediate};
}

std::vector<std::uint32_t> mbcnt_lo_words(unsigned dst, unsigned src) {
    return {0xd7650000u | static_cast<std::uint32_t>(dst),
            193u | (static_cast<std::uint32_t>(src) << 9)};
}

std::vector<std::uint32_t> mbcnt_hi_words(unsigned dst, unsigned vec) {
    return {0xd7660000u | static_cast<std::uint32_t>(dst),
            193u | (static_cast<std::uint32_t>(256u + vec) << 9)};
}

// buffer_store_format_d16_x with resource index res, bin vector bin and
// zero vector zero (the store word itself is 0xe2102000).
std::vector<std::uint32_t> store_words(unsigned res, unsigned bin, unsigned zero) {
    return {0xe2102000u, 0x80000000u | (static_cast<std::uint32_t>(res) << 16) |
                             (static_cast<std::uint32_t>(zero) << 8) |
                             static_cast<std::uint32_t>(bin)};
}

std::vector<std::uint32_t> store_desc_words(unsigned descriptor) {
    return store_words(descriptor / 4, 8, 10);
}

void add(std::vector<std::uint32_t>& words, std::initializer_list<std::uint32_t> more) {
    words.insert(words.end(), more.begin(), more.end());
}

void add(std::vector<std::uint32_t>& words, const std::vector<std::uint32_t>& more) {
    words.insert(words.end(), more.begin(), more.end());
}

constexpr std::uint32_t kWaitcnt = 0xbf8cc07fu;
constexpr std::uint32_t kEndpgm = 0xbf810000u;

// The valid core: s20:21 is table 0, s32:35 and s36:39 are its descriptors
// at byte offsets 96 and 32, s24 is the wave base, v10:11 is zero,
// v7 is the low count and v8 is the bin. The first store is at byte 60.
std::vector<std::uint32_t> prefix_words() {
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, load_words(32, 10, 96));
    add(words, load_words(36, 10, 32));
    add(words, s_and_words(24, 6, 0xfc0));
    add(words, lshr_words(10, 0x10080));
    add(words, mbcnt_lo_words(7, 24));
    add(words, mbcnt_hi_words(8, 7));
    add(words, {kWaitcnt});
    return words;
}

std::vector<std::uint32_t> base_words() {
    std::vector<std::uint32_t> words = prefix_words();
    add(words, store_desc_words(32));
    add(words, store_desc_words(36));
    add(words, store_desc_words(32));
    add(words, {kEndpgm});
    return words;
}

std::vector<std::uint32_t> with_word(std::vector<std::uint32_t> words, std::size_t index,
                                     std::uint32_t value) {
    words[index] = value;
    return words;
}

// ---------------------------------------------------------------------------
// Synthetic req_<key>.c67 requests.
// ---------------------------------------------------------------------------

void hash_bytes(std::uint64_t& key, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) key = (key ^ bytes[i]) * 1099511628211ull;
}

void hash_u64(std::uint64_t& key, std::uint64_t value) {
    unsigned char bytes[8];
    for (int i = 0; i < 8; ++i) bytes[i] = static_cast<unsigned char>((value >> (8 * i)) & 0xff);
    hash_bytes(key, bytes, sizeof(bytes));
}

std::uint64_t compute_key(const std::string& code, const std::string& data, const std::string& root,
                          const std::string& desc, const std::string& sa, const std::string& sb) {
    // Mirrors x2w::compute_request_key with the current revision.
    std::uint64_t key = 1469598103934665603ull;
    const std::string_view revision("x2w-startup-shader-29cs");
    hash_bytes(key, revision.data(), revision.size());
    for (const std::string* part : {&code, &data, &root, &desc, &sa, &sb}) {
        hash_u64(key, static_cast<std::uint64_t>(part->size()));
        hash_bytes(key, part->data(), part->size());
    }
    return key;
}

std::string bytes_of(const std::vector<std::uint32_t>& words) {
    std::string out;
    out.reserve(words.size() * 4);
    for (std::uint32_t word : words) {
        for (int i = 0; i < 4; ++i)
            out.push_back(static_cast<char>((word >> (8 * i)) & 0xff));
    }
    return out;
}

void put_u64(std::string& bytes, std::size_t offset, std::uint64_t value) {
    for (int i = 0; i < 8; ++i)
        bytes[offset + static_cast<std::size_t>(i)] =
            static_cast<char>((value >> (8 * i)) & 0xff);
}

std::array<std::uint32_t, 7> default_sa() {
    return {0u, 0u, 0u, 32u | (8u << 16), 1u | (1u << 20), 0u, (6u << 1) | (1u << 10)};
}

void write_file(const fs::path& path, const std::string& bytes) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot write request part " + path.string());
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!file) throw std::runtime_error("short write of request part " + path.string());
}

// Writes the six parts of a compute request into dir and returns the
// req_<key>.c67 marker path. The directory is the caller's to clean up.
fs::path write_request(const fs::path& dir, const std::vector<std::uint32_t>& words,
                      const std::string& root, const std::array<std::uint32_t, 7>& sa) {
    const std::string code = bytes_of(words);
    const std::string data("synthetic");
    std::string desc(96, '\0');
    put_u64(desc, 16, sa.size() * 4);
    put_u64(desc, 32, 0);
    put_u64(desc, 48, code.size());
    put_u64(desc, 64, data.size());
    const std::string sa_bytes = bytes_of(std::vector<std::uint32_t>(sa.begin(), sa.end()));
    const std::string sb;
    const std::uint64_t key = compute_key(code, data, root, desc, sa_bytes, sb);
    char name[32];
    std::snprintf(name, sizeof(name), "req_%016llx.c67", static_cast<unsigned long long>(key));
    const fs::path marker = dir / name;
    write_file(marker, code);
    write_file(fs::path(marker).replace_extension(".data"), data);
    write_file(fs::path(marker).replace_extension(".root"), root);
    write_file(fs::path(marker).replace_extension(".desc"), desc);
    write_file(fs::path(marker).replace_extension(".sa"), sa_bytes);
    write_file(fs::path(marker).replace_extension(".sb"), sb);
    return marker;
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* name) {
        path = fs::temp_directory_path() / ("gfx1013_compute_clear_" + std::string(name));
        std::error_code ignored;
        fs::remove_all(path, ignored);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

// ---------------------------------------------------------------------------
// Root signatures, serialized with D3D12SerializeVersionedRootSignature.
// ---------------------------------------------------------------------------

enum class RootKind { table, cbv, srv };

struct RootParam {
    RootKind kind;
    unsigned reg;
};

std::string serialize_root(const std::vector<RootParam>& params) {
    std::vector<D3D12_DESCRIPTOR_RANGE1> ranges;
    ranges.reserve(params.size());
    for (const RootParam& param : params) {
        if (param.kind != RootKind::table) continue;
        D3D12_DESCRIPTOR_RANGE1 range{};
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        range.NumDescriptors = 8;
        range.BaseShaderRegister = param.reg;
        range.RegisterSpace = 0;
        range.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_NONE;
        range.OffsetInDescriptorsFromTableStart = 0;
        ranges.push_back(range);
    }
    std::vector<D3D12_ROOT_PARAMETER1> descriptors;
    descriptors.reserve(params.size());
    std::size_t table = 0;
    for (const RootParam& param : params) {
        D3D12_ROOT_PARAMETER1 descriptor{};
        descriptor.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        if (param.kind == RootKind::table) {
            descriptor.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            descriptor.DescriptorTable.NumDescriptorRanges = 1;
            descriptor.DescriptorTable.pDescriptorRanges = &ranges[table++];
        } else {
            descriptor.ParameterType = param.kind == RootKind::cbv
                                           ? D3D12_ROOT_PARAMETER_TYPE_CBV
                                           : D3D12_ROOT_PARAMETER_TYPE_SRV;
            descriptor.Descriptor.ShaderRegister = param.reg;
            descriptor.Descriptor.RegisterSpace = 0;
            descriptor.Descriptor.Flags = D3D12_ROOT_DESCRIPTOR_FLAG_NONE;
        }
        descriptors.push_back(descriptor);
    }
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC versioned{};
    versioned.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
    versioned.Desc_1_1.NumParameters = static_cast<UINT>(descriptors.size());
    versioned.Desc_1_1.pParameters = descriptors.data();
    versioned.Desc_1_1.NumStaticSamplers = 0;
    versioned.Desc_1_1.pStaticSamplers = nullptr;
    versioned.Desc_1_1.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    ComPtr<ID3DBlob> blob, errors;
    if (FAILED(D3D12SerializeVersionedRootSignature(&versioned, &blob, &errors)) || !blob)
        throw std::runtime_error("root signature serialization failed");
    return std::string(static_cast<const char*>(blob->GetBufferPointer()), blob->GetBufferSize());
}

std::string two_tables() {
    return serialize_root({{RootKind::table, 0}, {RootKind::table, 8}});
}

// ---------------------------------------------------------------------------
// Expectations.
// ---------------------------------------------------------------------------

struct ExpectedBinding {
    unsigned parameter;
    unsigned byte_offset;
};

const char* kHlslTwo =
    "RWBuffer<uint> out0 : register(u0);\n"
    "RWBuffer<uint> out1 : register(u1);\n"
    "[numthreads(32,8,1)]\n"
    "void main(uint bin:SV_GroupIndex){\n"
    "out0[bin]=0;\n"
    "out1[bin]=0;\n"
    "}\n";

const char* kHlslThree =
    "RWBuffer<uint> out0 : register(u0);\n"
    "RWBuffer<uint> out1 : register(u1);\n"
    "RWBuffer<uint> out2 : register(u2);\n"
    "[numthreads(32,8,1)]\n"
    "void main(uint bin:SV_GroupIndex){\n"
    "out0[bin]=0;\n"
    "out1[bin]=0;\n"
    "out2[bin]=0;\n"
    "}\n";

std::string describe(const x2w::ComputeClear& result) {
    std::string out;
    for (const x2w::ClearBinding& binding : result.bindings) {
        out += "(" + std::to_string(binding.parameter) + "," +
               std::to_string(binding.byte_offset) + ")";
    }
    return out;
}

void expect_valid(const char* name, const std::vector<std::uint32_t>& words, const std::string& root,
                  const std::array<std::uint32_t, 7>& sa, unsigned entry_offset,
                  const std::vector<ExpectedBinding>& expected, const char* expected_hlsl) {
    TempDir dir(name);
    const fs::path marker = write_request(dir.path, words, root, sa);
    x2w::ComputeClear result;
    try {
        result = x2w::replay_group_clear(marker, entry_offset);
    } catch (const std::runtime_error& error) {
        fail(name, std::string("unexpected refusal: ") + error.what());
        return;
    }
    if (result.bindings.size() != expected.size()) {
        fail(name, "bindings " + describe(result) + ", expected " +
                       std::to_string(expected.size()) + " binding(s)");
        return;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (result.bindings[i].parameter != expected[i].parameter ||
            result.bindings[i].byte_offset != expected[i].byte_offset) {
            fail(name, "bindings " + describe(result) + ", expected (" +
                           std::to_string(expected[i].parameter) + "," +
                           std::to_string(expected[i].byte_offset) + ") at index " +
                           std::to_string(i));
            return;
        }
    }
    if (result.hlsl != expected_hlsl) {
        fail(name, "HLSL mismatch:\n" + result.hlsl + "expected:\n" + expected_hlsl);
        return;
    }
}

void expect_refusal(const char* name, const std::vector<std::uint32_t>& words, const std::string& root,
                    const std::array<std::uint32_t, 7>& sa, unsigned entry_offset,
                    const char* expected) {
    TempDir dir(name);
    const fs::path marker = write_request(dir.path, words, root, sa);
    try {
        const x2w::ComputeClear result = x2w::replay_group_clear(marker, entry_offset);
        fail(name, std::string("expected refusal containing \"") + expected +
                       "\", but the replay succeeded with bindings " + describe(result));
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(expected) == std::string::npos)
            fail(name, std::string("refusal \"") + error.what() + "\" does not contain \"" +
                           expected + "\"");
    }
}

// ---------------------------------------------------------------------------
// Cases.
// ---------------------------------------------------------------------------

void run_valid_sorted_dedup() {
    // Stores arrive 96, 32, 96: the replay sorts by (parameter, offset)
    // and drops the duplicate, so the bindings are (0,32) then (0,96).
    expect_valid("valid_sorted_dedup", base_words(), two_tables(), default_sa(), 0,
                 {{0, 32}, {0, 96}}, kHlslTwo);
}

void run_valid_two_parameters() {
    // s22:23 is table 1, so the s40 descriptor binds parameter 1. Stores
    // arrive (0,32), (1,64), (0,96); sorting by (parameter, offset)
    // puts the parameter-1 binding last.
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128), mov_word(22, 5), mov_word(23, 128)});
    add(words, load_words(32, 10, 96));
    add(words, load_words(36, 10, 32));
    add(words, load_words(40, 11, 64));
    add(words, s_and_words(24, 6, 0xfc0));
    add(words, lshr_words(10, 0x10080));
    add(words, mbcnt_lo_words(7, 24));
    add(words, mbcnt_hi_words(8, 7));
    add(words, {kWaitcnt});
    add(words, store_desc_words(36));
    add(words, store_desc_words(40));
    add(words, store_desc_words(32));
    add(words, {kEndpgm});
    expect_valid("valid_two_parameters", words, two_tables(), default_sa(), 0,
                 {{0, 32}, {0, 96}, {1, 64}}, kHlslThree);
}

void run_valid_entry_offset() {
    // The word at byte 0 is s_endpgm, but the entry starts at byte 4,
    // so the replay skips it and clears exactly as the base program.
    std::vector<std::uint32_t> words{kEndpgm};
    add(words, base_words());
    expect_valid("valid_entry_offset", words, two_tables(), default_sa(), 4,
                 {{0, 32}, {0, 96}}, kHlslTwo);
}

void run_valid_noop_words() {
    // A prefetch (0xbfa0...), a clause (0xbfa1...) and extra waitcnt
    // words are no-ops: the bindings are the base program's.
    std::vector<std::uint32_t> words{0xbfa00000u, 0xbfa10000u};
    add(words, {mov_word(20, 4), mov_word(21, 128), kWaitcnt});
    add(words, load_words(32, 10, 96));
    add(words, load_words(36, 10, 32));
    add(words, s_and_words(24, 6, 0xfc0));
    add(words, lshr_words(10, 0x10080));
    add(words, mbcnt_lo_words(7, 24));
    add(words, mbcnt_hi_words(8, 7));
    add(words, {kWaitcnt});
    add(words, store_desc_words(32));
    add(words, store_desc_words(36));
    add(words, store_desc_words(32));
    add(words, {kEndpgm});
    expect_valid("valid_noop_words", words, two_tables(), default_sa(), 0,
                 {{0, 32}, {0, 96}}, kHlslTwo);
}

void run_valid_descriptor_rewrite() {
    // Writing s33 (zero) invalidates the s32:35 descriptor, so the store
    // after it would refuse; reloading s32:35 at offset 32 first makes
    // the same stores valid again with the rewritten offset.
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, load_words(32, 10, 96));
    add(words, {mov_word(33, 128)});
    add(words, load_words(32, 10, 32));
    add(words, load_words(36, 10, 96));
    add(words, s_and_words(24, 6, 0xfc0));
    add(words, lshr_words(10, 0x10080));
    add(words, mbcnt_lo_words(7, 24));
    add(words, mbcnt_hi_words(8, 7));
    add(words, {kWaitcnt});
    add(words, store_desc_words(32));
    add(words, store_desc_words(36));
    add(words, {kEndpgm});
    expect_valid("valid_descriptor_rewrite", words, two_tables(), default_sa(), 0,
                 {{0, 32}, {0, 96}}, kHlslTwo);
}

void run_refuse_entry_offset_unaligned() {
    expect_refusal("refuse_entry_offset_unaligned", base_words(), two_tables(), default_sa(), 2,
                   "unaligned entry offset");
}

void run_refuse_group_not_256() {
    auto sa = default_sa();
    sa[4] = 2u | (1u << 20);  // 32 * 8 * 2 = 512 threads, not 256.
    expect_refusal("refuse_group_not_256", base_words(), two_tables(), sa, 0,
                   "unsupported group-clear entry layout");
}

void run_refuse_group_zero_dim() {
    auto sa = default_sa();
    sa[3] = 0u | (8u << 16);  // x = 0.
    expect_refusal("refuse_group_zero_dim", base_words(), two_tables(), sa, 0,
                   "unsupported group-clear entry layout");
}

void run_refuse_sa24_wrong() {
    auto sa = default_sa();
    sa[6] = 0;  // Not (6<<1)|(1<<10).
    expect_refusal("refuse_sa24_wrong", base_words(), two_tables(), sa, 0,
                   "unsupported group-clear entry layout");
}

void run_refuse_root_invalid() {
    expect_refusal("refuse_root_invalid", base_words(), "not a root signature", default_sa(), 0,
                   "invalid compute root signature");
}

void run_refuse_root_one_param() {
    expect_refusal("refuse_root_one_param", base_words(),
                   serialize_root({{RootKind::table, 0}}), default_sa(), 0,
                   "expected two descriptor tables");
}

void run_refuse_root_three_params() {
    expect_refusal("refuse_root_three_params", base_words(),
                   serialize_root({{RootKind::table, 0}, {RootKind::table, 8}, {RootKind::table, 16}}),
                   default_sa(), 0, "expected two descriptor tables");
}

void run_refuse_root_cbv_param() {
    expect_refusal("refuse_root_cbv_param", base_words(),
                   serialize_root({{RootKind::cbv, 0}, {RootKind::table, 8}}), default_sa(), 0,
                   "compute parameter is not a descriptor table");
}

void run_refuse_root_srv_param() {
    expect_refusal("refuse_root_srv_param", base_words(),
                   serialize_root({{RootKind::table, 0}, {RootKind::srv, 0}}), default_sa(), 0,
                   "compute parameter is not a descriptor table");
}

void run_refuse_mov_bad_dst() {
    expect_refusal("refuse_mov_bad_dst", {mov_word(102, 4), kEndpgm}, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 0");
}

void run_refuse_mov_unknown_src() {
    expect_refusal("refuse_mov_unknown_src", {mov_word(20, 10), kEndpgm}, two_tables(), default_sa(),
                   0, "unsupported group-clear operand or instruction at byte 0");
}

void run_refuse_mov_descriptor_src() {
    // s32 holds a descriptor after the load, so reading it with s_mov
    // is refused at byte 16.
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, load_words(32, 10, 96));
    add(words, {mov_word(20, 32), kEndpgm});
    expect_refusal("refuse_mov_descriptor_src", words, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 16");
}

void run_refuse_load_unaligned_dst() {
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, load_words(33, 10, 96));
    add(words, {kEndpgm});
    expect_refusal("refuse_load_unaligned_dst", words, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 8");
}

void run_refuse_load_dst_too_high() {
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, load_words(100, 10, 96));
    add(words, {kEndpgm});
    expect_refusal("refuse_load_dst_too_high", words, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 8");
}

void run_refuse_load_bad_imm() {
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, {0xf4080000u | (32u << 6) | 10u, 0xfb000000u | 96u});
    add(words, {kEndpgm});
    expect_refusal("refuse_load_bad_imm", words, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 8");
}

void run_refuse_load_non_table() {
    // Base half 3 is s6:7, whose low half is tg_size, not a table.
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, load_words(32, 3, 96));
    add(words, {kEndpgm});
    expect_refusal("refuse_load_non_table", words, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 8");
}

void run_refuse_load_nonzero_hi() {
    // s21 is tg_size, not zero, so the s20:21 base pair is not a
    // table-plus-zero pair.
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 6)});
    add(words, load_words(32, 10, 96));
    add(words, {kEndpgm});
    expect_refusal("refuse_load_nonzero_hi", words, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 8");
}

void run_refuse_s_and_wrong_literal() {
    expect_refusal("refuse_s_and_wrong_literal", with_word(base_words(), 7, 0xfc1), two_tables(),
                   default_sa(), 0, "unsupported group-clear operand or instruction at byte 24");
}

void run_refuse_s_and_non_tg_size_src() {
    // s4 is a descriptor table, not tg_size.
    expect_refusal("refuse_s_and_non_tg_size_src",
                   with_word(base_words(), 6, 0x8700ff00u | (24u << 16) | 4u), two_tables(),
                   default_sa(), 0, "unsupported group-clear operand or instruction at byte 24");
}

void run_refuse_lshr_wrong_imm() {
    expect_refusal("refuse_lshr_wrong_imm", with_word(base_words(), 9, 0x10081), two_tables(),
                   default_sa(), 0, "unsupported group-clear operand or instruction at byte 32");
}

void run_refuse_lshr_dst_255() {
    expect_refusal("refuse_lshr_dst_255", with_word(base_words(), 8, 0xd70000ff), two_tables(),
                   default_sa(), 0, "unsupported group-clear operand or instruction at byte 32");
}

void run_refuse_mbcnt_lo_wrong_operands() {
    expect_refusal("refuse_mbcnt_lo_wrong_operands", with_word(base_words(), 11, 192), two_tables(),
                   default_sa(), 0, "unsupported group-clear operand or instruction at byte 40");
}

void run_refuse_mbcnt_lo_wrong_src() {
    // Source 6 is tg_size, not the wave base in s24.
    expect_refusal("refuse_mbcnt_lo_wrong_src", with_word(base_words(), 11, 193u | (6u << 9)),
                   two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 40");
}

void run_refuse_mbcnt_hi_wrong_operands() {
    expect_refusal("refuse_mbcnt_hi_wrong_operands", with_word(base_words(), 13, 192), two_tables(),
                   default_sa(), 0, "unsupported group-clear operand or instruction at byte 48");
}

void run_refuse_mbcnt_hi_wrong_src() {
    // Source v10 is zero, not the low count in v7.
    expect_refusal("refuse_mbcnt_hi_wrong_src",
                   with_word(base_words(), 13, 193u | ((256u + 10u) << 9)), two_tables(),
                   default_sa(), 0, "unsupported group-clear operand or instruction at byte 48");
}

std::vector<std::uint32_t> single_store_words(const std::vector<std::uint32_t>& store) {
    std::vector<std::uint32_t> words = prefix_words();
    add(words, store);
    add(words, {kEndpgm});
    return words;
}

void run_refuse_store_wrong_args() {
    // The store arguments do not start with the 0x80000000 tag.
    expect_refusal("refuse_store_wrong_args",
                   single_store_words({0xe2102000u, 0x40000000u | (8u << 16) | (10u << 8) | 8u}),
                   two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 60");
}

void run_refuse_store_offset_16() {
    // The s36 descriptor is at offset 16, which is not a multiple of 32.
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, load_words(32, 10, 96));
    add(words, load_words(36, 10, 16));
    add(words, s_and_words(24, 6, 0xfc0));
    add(words, lshr_words(10, 0x10080));
    add(words, mbcnt_lo_words(7, 24));
    add(words, mbcnt_hi_words(8, 7));
    add(words, {kWaitcnt});
    add(words, store_desc_words(36));
    add(words, {kEndpgm});
    expect_refusal("refuse_store_offset_16", words, two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 60");
}

void run_refuse_store_non_descriptor() {
    // Resource index 1 is s4, a descriptor table, not a descriptor.
    expect_refusal("refuse_store_non_descriptor",
                   single_store_words(store_words(1, 8, 10)), two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 60");
}

void run_refuse_store_wrong_bin() {
    // The bin vector is v7, the low count, not the bin in v8.
    expect_refusal("refuse_store_wrong_bin", single_store_words(store_words(8, 7, 10)),
                   two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 60");
}

void run_refuse_store_wrong_zero() {
    // The zero vector is v7, the low count, not the zero in v10.
    expect_refusal("refuse_store_wrong_zero", single_store_words(store_words(8, 8, 7)),
                   two_tables(), default_sa(), 0,
                   "unsupported group-clear operand or instruction at byte 60");
}

void run_refuse_zero_clears() {
    expect_refusal("refuse_zero_clears", {kEndpgm}, two_tables(), default_sa(), 0,
                   "compute program has no clears");
}

void run_refuse_truncated() {
    expect_refusal("refuse_truncated", {mov_word(20, 4)}, two_tables(), default_sa(), 0,
                   "truncated compute request");
}

void run_refuse_truncated_load_imm() {
    // The s_load_dwordx4 opcode has no immediate word after it.
    std::vector<std::uint32_t> words;
    add(words, {mov_word(20, 4), mov_word(21, 128)});
    add(words, {0xf4080000u | (32u << 6) | 10u});
    expect_refusal("refuse_truncated_load_imm", words, two_tables(), default_sa(), 0,
                   "truncated compute request");
}

struct Case {
    const char* name;
    void (*run)();
};

const Case kCases[] = {
    {"valid_sorted_dedup", run_valid_sorted_dedup},
    {"valid_two_parameters", run_valid_two_parameters},
    {"valid_entry_offset", run_valid_entry_offset},
    {"valid_noop_words", run_valid_noop_words},
    {"valid_descriptor_rewrite", run_valid_descriptor_rewrite},
    {"refuse_entry_offset_unaligned", run_refuse_entry_offset_unaligned},
    {"refuse_group_not_256", run_refuse_group_not_256},
    {"refuse_group_zero_dim", run_refuse_group_zero_dim},
    {"refuse_sa24_wrong", run_refuse_sa24_wrong},
    {"refuse_root_invalid", run_refuse_root_invalid},
    {"refuse_root_one_param", run_refuse_root_one_param},
    {"refuse_root_three_params", run_refuse_root_three_params},
    {"refuse_root_cbv_param", run_refuse_root_cbv_param},
    {"refuse_root_srv_param", run_refuse_root_srv_param},
    {"refuse_mov_bad_dst", run_refuse_mov_bad_dst},
    {"refuse_mov_unknown_src", run_refuse_mov_unknown_src},
    {"refuse_mov_descriptor_src", run_refuse_mov_descriptor_src},
    {"refuse_load_unaligned_dst", run_refuse_load_unaligned_dst},
    {"refuse_load_dst_too_high", run_refuse_load_dst_too_high},
    {"refuse_load_bad_imm", run_refuse_load_bad_imm},
    {"refuse_load_non_table", run_refuse_load_non_table},
    {"refuse_load_nonzero_hi", run_refuse_load_nonzero_hi},
    {"refuse_s_and_wrong_literal", run_refuse_s_and_wrong_literal},
    {"refuse_s_and_non_tg_size_src", run_refuse_s_and_non_tg_size_src},
    {"refuse_lshr_wrong_imm", run_refuse_lshr_wrong_imm},
    {"refuse_lshr_dst_255", run_refuse_lshr_dst_255},
    {"refuse_mbcnt_lo_wrong_operands", run_refuse_mbcnt_lo_wrong_operands},
    {"refuse_mbcnt_lo_wrong_src", run_refuse_mbcnt_lo_wrong_src},
    {"refuse_mbcnt_hi_wrong_operands", run_refuse_mbcnt_hi_wrong_operands},
    {"refuse_mbcnt_hi_wrong_src", run_refuse_mbcnt_hi_wrong_src},
    {"refuse_store_wrong_args", run_refuse_store_wrong_args},
    {"refuse_store_offset_16", run_refuse_store_offset_16},
    {"refuse_store_non_descriptor", run_refuse_store_non_descriptor},
    {"refuse_store_wrong_bin", run_refuse_store_wrong_bin},
    {"refuse_store_wrong_zero", run_refuse_store_wrong_zero},
    {"refuse_zero_clears", run_refuse_zero_clears},
    {"refuse_truncated", run_refuse_truncated},
    {"refuse_truncated_load_imm", run_refuse_truncated_load_imm},
};

}  // namespace

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: gfx1013_compute_clear_check [<case>]\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        try {
            c.run();
        } catch (const std::exception& error) {
            fail(c.name, std::string("unexpected exception: ") + error.what());
        } catch (...) {
            fail(c.name, "unexpected non-standard exception");
        }
        ++ran;
        if (g_failures == before) std::printf("PASS: gfx1013_compute_clear %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: gfx1013_compute_clear: %d failure(s) in %d case(s)\n", g_failures,
                     ran);
        return 1;
    }
    std::printf("PASS: gfx1013_compute_clear: %d/%d cases passed\n", ran, ran);
    return 0;
}
