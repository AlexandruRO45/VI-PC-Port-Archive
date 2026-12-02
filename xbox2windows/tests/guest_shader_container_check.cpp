// Unit, refusal, and mutation tests for x2w::read_guest_shader_container,
// x2w::native_shader_identifier, GuestShaderStage::physical_user_sgpr and
// GuestShaderStage::full_precision_code (src/guest_shader_container.cpp,
// Refs #1149).
//
// The check calls the entry points directly on synthetic DXBC containers
// built with the helpers below. No GPU, no device, no dxc.exe and no
// Windows header is needed: the check is portable C++17 and links only
// src/guest_shader_container.cpp (src/startup_stubs/inflate.h is
// header-only). The zlib streams are encoded as stored blocks with an
// Adler-32 trailer directly in C++, so there is no external zlib
// dependency.
//
// Usage: guest_shader_container_check [<case>]
//   (no case runs every case; --case <case> is accepted too)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead
// of passing silently. A valid case pins the exact parsed fields;
// a refusal case pins the exact std::runtime_error message.
//
// Container layout (see read_guest_shader_container() in
// src/guest_shader_container.cpp):
// - DXBC: "DXBC", total size at offset 24, part count at 28, part
//   offsets at 32, then per part a 4-byte kind, a 4-byte data size
//   and the data. A HASH part holds 4 unused bytes then the 16
//   identifier bytes; a PSV0 part holds its size at offset 0 and
//   the mesh thread count at offset 40.
// - DXIL part data: 24 header bytes, "XDAT" at 24, the entry count
//   at 28, then 12-byte entries (tag, chunk offset, chunk size) at
//   36. Only tag 13 entries are parsed as native stages.
// - XBCH: "XBCH", version 3 at 4, zlib payload size at 8, inflated
//   size at 16, then the zlib payload.
// - FSSM: "FSSM", version 0x101 at 4, body size at 8, then the
//   body: layout 6 at body offset 0, slot pointers at body offsets
//   8, 16, 24, 32, 40, 48, 72, 96 (0xdeadbeefdeadbeef means the slot
//   is empty). A slot record is 84 bytes: code offset at +0, code
//   size at +8, wave32 word at +20 (bit 32), input entries offset
//   at +40, resource entries offset at +48, input count at +56,
//   resource count at +60, lds bytes at +76, VGPR count at +80
//   (masked with 1023). Graphics I/O follows the record at +84;
//   compute I/O is 16 bytes at +84+36.
// - Signature part data: element count at 0, rows offset at 4,
//   then name strings, then rows (24 bytes, or 32 for ISG1/OSG1
//   with a stream word first): name offset, index, system,
//   component, row, mask, io mask.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "guest_shader_container.h"

namespace {

int g_failures = 0;
std::string g_case;

void fail(const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", g_case.c_str(), message.c_str());
    ++g_failures;
}

void check(bool condition, const std::string& message) {
    if (!condition)
        fail(message);
}

void expect_u32(std::uint32_t got, std::uint32_t want, const std::string& label) {
    if (got != want)
        fail(label + " is " + std::to_string(got) + ", expected " + std::to_string(want));
}

void expect_string(const std::string& got, const std::string& want,
                   const std::string& label) {
    if (got != want)
        fail(label + " differs");
}

void expect_throws(const std::function<void()>& fn, const char* expected) {
    try {
        fn();
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != expected)
            fail(std::string("refusal is \"") + error.what() + "\", expected \"" +
                 expected + "\"");
        return;
    } catch (...) {
        fail("threw a non-runtime_error");
        return;
    }
    fail(std::string("accepted input that must refuse \"") + expected + "\"");
}

// ---- byte helpers ----

void put16(std::string& out, std::uint16_t value) {
    out.push_back(static_cast<char>(value & 0xffu));
    out.push_back(static_cast<char>((value >> 8) & 0xffu));
}

void put32(std::string& out, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i)
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xffu));
}

void put64(std::string& out, std::uint64_t value) {
    for (unsigned i = 0; i < 8; ++i)
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xffu));
}

void set16(std::string& data, std::size_t offset, std::uint16_t value) {
    data[offset] = static_cast<char>(value & 0xffu);
    data[offset + 1] = static_cast<char>((value >> 8) & 0xffu);
}

void set32(std::string& data, std::size_t offset, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i)
        data[offset + i] = static_cast<char>((value >> (8 * i)) & 0xffu);
}

void set64(std::string& data, std::size_t offset, std::uint64_t value) {
    for (unsigned i = 0; i < 8; ++i)
        data[offset + i] = static_cast<char>((value >> (8 * i)) & 0xffu);
}

std::uint32_t get32(const std::string& data, std::size_t offset) {
    std::uint32_t value = 0;
    std::memcpy(&value, data.data() + offset, 4);
    return value;
}

std::uint32_t adler32(std::string_view data) {
    std::uint32_t a = 1, b = 0;
    std::size_t pos = 0;
    while (pos < data.size()) {
        const std::size_t chunk = data.size() - pos < 5552 ? data.size() - pos : 5552;
        for (std::size_t i = 0; i < chunk; ++i) {
            a += static_cast<unsigned char>(data[pos + i]);
            b += a;
        }
        pos += chunk;
        a %= 65521;
        b %= 65521;
    }
    return (b << 16) | a;
}

// zlib stream (RFC 1950) holding one or more stored deflate blocks.
std::string zlib_stored(std::string_view data) {
    std::string out;
    out.push_back(static_cast<char>(0x78));
    out.push_back(static_cast<char>(0x01));
    std::size_t pos = 0;
    do {
        const std::size_t chunk = data.size() - pos < 65535 ? data.size() - pos : 65535;
        const bool last = pos + chunk == data.size();
        out.push_back(last ? static_cast<char>(1) : static_cast<char>(0));
        put16(out, static_cast<std::uint16_t>(chunk));
        put16(out, static_cast<std::uint16_t>(~chunk));
        out.append(data.substr(pos, chunk));
        pos += chunk;
    } while (pos < data.size());
    const std::uint32_t sum = adler32(data);
    for (int i = 3; i >= 0; --i)
        out.push_back(static_cast<char>((sum >> (8 * i)) & 0xffu));
    return out;
}

// ---- signature parts ----

struct SigElem {
    std::string name;
    std::uint32_t index = 0, system = 0, component = 0, row = 0;
    std::uint8_t mask = 0, io_mask = 0;
    std::uint32_t stream = 0;
    std::int32_t name_offset_override = -1;
};

std::string make_signature(bool extended, const std::vector<SigElem>& elems,
                           std::int32_t count_override = -1,
                           std::uint32_t rows_offset_override = 0,
                           const std::string& trailing = "") {
    std::string data;
    put32(data, count_override >= 0 ? static_cast<std::uint32_t>(count_override)
                                    : static_cast<std::uint32_t>(elems.size()));
    std::vector<std::uint32_t> name_offsets;
    std::size_t name_pos = 8;
    for (const auto& elem : elems) {
        name_offsets.push_back(static_cast<std::uint32_t>(name_pos));
        name_pos += elem.name.size() + 1;
    }
    const std::uint32_t rows_offset =
        rows_offset_override != 0 ? rows_offset_override
                                  : static_cast<std::uint32_t>(name_pos);
    put32(data, rows_offset);
    for (const auto& elem : elems) {
        data += elem.name;
        data.push_back('\0');
    }
    for (std::size_t i = 0; i < elems.size(); ++i) {
        const auto& elem = elems[i];
        if (extended)
            put32(data, elem.stream);
        put32(data, elem.name_offset_override >= 0
                         ? static_cast<std::uint32_t>(elem.name_offset_override)
                         : name_offsets[i]);
        put32(data, elem.index);
        put32(data, elem.system);
        put32(data, elem.component);
        put32(data, elem.row);
        data.push_back(static_cast<char>(elem.mask));
        data.push_back(static_cast<char>(elem.io_mask));
        data.append(extended ? 6 : 2, '\0');
    }
    data += trailing;
    return data;
}

// ---- FSSM stages ----

struct FssmStage {
    int index = 4;  // 0 ls, 1 hs, 2 es, 3 gs, 4 vs, 5 ps, 6 ms, 7 cs
    std::uint32_t wave = 0;  // record word at +20; bit 32 selects wave32
    std::uint32_t vgprs = 4;
    std::uint32_t lds = 0;
    std::string code = std::string("\x11\x22\x33\x44\x55\x66\x77\x88", 8);
    // Inputs: type, offset_dwords, sgpr_count, base_register, user_data,
    // root_parameter. Resources: type, root_type, offset_dwords,
    // lower_bound, stride, dwords, user_data, root_parameter.
    std::vector<std::array<std::uint32_t, 6>> inputs;
    std::vector<std::array<std::uint32_t, 8>> resources;
    std::uint64_t code_offset_override = 0;
    std::int64_t code_size_override = -1;  // -1 means code.size()
    std::uint64_t input_offset_override = 0;
    std::uint64_t resource_offset_override = 0;
    std::int32_t input_count_override = -1;
    std::int32_t resource_count_override = -1;
    std::int32_t vgprs_raw_override = -1;
    // Graphics I/O (vs/ps/ms). Input attributes are 5 bytes for
    // vs/ms (usage, row, mask, location, last_component) and 8 bytes
    // for ps (usage, row, mask, location, unused, second_row,
    // unused, flags); output attributes are 6 bytes (usage, row,
    // location, unused, unused, flags).
    std::uint32_t in_count = 0, out_count = 0;
    std::vector<std::array<std::uint8_t, 8>> in_attrs, out_attrs;
    std::uint32_t pixel_address = 0, depth = 0, patch_words = 0;
    std::array<std::uint32_t, 8> patch_where{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX,
                                             UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    std::array<std::string, 8> patch_data;
    std::uint32_t cs_rsrc2 = 0;
    std::array<std::uint32_t, 3> cs_threads{};
    std::uint32_t ms_clip = 0;
    std::uint16_t ms_threads0 = 0, ms_max_v = 0, ms_max_p = 0;
    std::uint8_t ms_topo = 0;
};

constexpr std::size_t kRegion = 8192;
constexpr std::size_t kSlotOffsets[]{8, 16, 24, 32, 40, 48, 72, 96};

std::string make_fssm(const std::vector<FssmStage>& stages, std::uint64_t layout = 6,
                      std::uint32_t magic = 0x101, std::size_t body_size_override = 0) {
    const std::size_t body_size =
        body_size_override != 0 ? body_size_override
                                : (stages.empty() ? 128 : 256 + 8 * kRegion);
    std::string body(body_size, '\0');
    set64(body, 0, layout);
    for (const std::size_t offset : kSlotOffsets)
        set64(body, offset, 0xdeadbeefdeadbeefull);
    for (const auto& stage : stages) {
        const std::size_t base = 256 + static_cast<std::size_t>(stage.index) * kRegion;
        set64(body, kSlotOffsets[static_cast<std::size_t>(stage.index)], base);
        const std::uint64_t code_off =
            stage.code_offset_override != 0 ? stage.code_offset_override : base + 4096;
        const std::uint64_t code_size = stage.code_size_override >= 0
                                            ? static_cast<std::uint64_t>(stage.code_size_override)
                                            : stage.code.size();
        set64(body, base + 0, code_off);
        set64(body, base + 8, code_size);
        set32(body, base + 20, stage.wave);
        const std::uint64_t in_off =
            stage.input_offset_override != 0 ? stage.input_offset_override : base + 6144;
        const std::uint64_t res_off =
            stage.resource_offset_override != 0
                ? stage.resource_offset_override
                : base + 6144 + stage.inputs.size() * 20;
        set64(body, base + 40, in_off);
        set64(body, base + 48, res_off);
        set32(body, base + 56,
              stage.input_count_override >= 0
                  ? static_cast<std::uint32_t>(stage.input_count_override)
                  : static_cast<std::uint32_t>(stage.inputs.size()));
        set32(body, base + 60,
              stage.resource_count_override >= 0
                  ? static_cast<std::uint32_t>(stage.resource_count_override)
                  : static_cast<std::uint32_t>(stage.resources.size()));
        set32(body, base + 76, stage.lds);
        set32(body, base + 80,
              stage.vgprs_raw_override >= 0
                  ? static_cast<std::uint32_t>(stage.vgprs_raw_override)
                  : stage.vgprs);
        if (stage.code_size_override < 0 && code_off + stage.code.size() <= body_size)
            std::memcpy(&body[code_off], stage.code.data(), stage.code.size());
        for (std::size_t j = 0; j < stage.inputs.size(); ++j) {
            const std::size_t e = static_cast<std::size_t>(in_off) + j * 20;
            if (e + 20 > body_size)
                continue;
            const auto& in = stage.inputs[j];
            set32(body, e + 0, in[0]);
            set32(body, e + 4, in[1]);
            set32(body, e + 8, in[2]);
            set32(body, e + 12, in[3]);
            body[e + 16] = static_cast<char>(in[4]);
            body[e + 17] = static_cast<char>(in[5]);
        }
        for (std::size_t j = 0; j < stage.resources.size(); ++j) {
            const std::size_t e = static_cast<std::size_t>(res_off) + j * 20;
            if (e + 20 > body_size)
                continue;
            const auto& res = stage.resources[j];
            body[e + 0] = static_cast<char>(res[0]);
            body[e + 1] = static_cast<char>(res[1]);
            set32(body, e + 4, res[2]);
            set32(body, e + 8, res[3]);
            set32(body, e + 12, res[4]);
            body[e + 16] = static_cast<char>(res[5]);
            body[e + 17] = static_cast<char>(res[6]);
            body[e + 18] = static_cast<char>(res[7]);
        }
        const std::size_t io = base + 84;
        if (stage.index == 7) {
            set32(body, io + 36 + 0, stage.cs_rsrc2);
            for (unsigned j = 0; j < 3; ++j)
                set32(body, io + 36 + 4 + j * 4, stage.cs_threads[j]);
        } else if (stage.index == 5) {
            for (std::size_t j = 0; j < stage.in_attrs.size(); ++j) {
                const std::size_t e = io + 0x24 + j * 8;
                for (unsigned k = 0; k < 8; ++k)
                    body[e + k] = static_cast<char>(stage.in_attrs[j][k]);
            }
            set32(body, io + 0x124, stage.in_count);
            set32(body, io + 0x134, stage.pixel_address);
            set32(body, io + 0x138, stage.depth);
            set32(body, io + 0x148, stage.patch_words);
            for (unsigned mrt = 0; mrt < 8; ++mrt) {
                const std::size_t at = io + 0x14c + mrt * 404;
                set32(body, at, stage.patch_where[mrt]);
                const auto& patch = stage.patch_data[mrt];
                if (!patch.empty() && at + 364 + patch.size() <= body_size)
                    std::memcpy(&body[at + 364], patch.data(), patch.size());
            }
        } else if (stage.index == 4 || stage.index == 6) {
            for (std::size_t j = 0; j < stage.in_attrs.size(); ++j) {
                const std::size_t e = io + 0x24 + j * 5;
                for (unsigned k = 0; k < 5; ++k)
                    body[e + k] = static_cast<char>(stage.in_attrs[j][k]);
            }
            set32(body, io + 0xc4, stage.in_count);
            for (std::size_t j = 0; j < stage.out_attrs.size(); ++j) {
                const std::size_t e = io + 0xc8 + j * 6;
                for (unsigned k = 0; k < 6; ++k)
                    body[e + k] = static_cast<char>(stage.out_attrs[j][k]);
            }
            set32(body, io + 0x188, stage.out_count);
            if (stage.index == 6) {
                set32(body, io + 0x194, stage.ms_clip);
                set16(body, io + 0x448, stage.ms_threads0);
                set16(body, io + 0x44a, stage.ms_max_v);
                set16(body, io + 0x44c, stage.ms_max_p);
                body[io + 0x44f] = static_cast<char>(stage.ms_topo);
            }
        }
    }
    std::string fssm;
    fssm += "FSSM";
    put32(fssm, magic);
    put64(fssm, body_size);
    fssm += body;
    return fssm;
}

std::string make_xbch(const std::string& fssm, std::uint32_t version = 3,
                      std::int64_t size_override = -1, bool empty_payload = false) {
    const std::string payload = empty_payload ? std::string() : zlib_stored(fssm);
    std::string xbch;
    xbch += "XBCH";
    put32(xbch, version);
    put64(xbch, payload.size());
    put64(xbch, size_override >= 0 ? static_cast<std::uint64_t>(size_override)
                                   : fssm.size());
    xbch += payload;
    return xbch;
}

struct XdatEntry {
    std::uint32_t tag, offset, size;
};

// Pack tagged chunks into (entries, blob) with chunk offsets
// relative to the DXIL part data.
std::pair<std::vector<XdatEntry>, std::string> pack_xdat(
    const std::vector<std::pair<std::uint32_t, std::string>>& tagged) {
    std::vector<XdatEntry> entries;
    std::string blob;
    std::uint32_t offset = static_cast<std::uint32_t>(36 + 12 * tagged.size());
    for (const auto& [tag, chunk] : tagged) {
        entries.push_back({tag, offset, static_cast<std::uint32_t>(chunk.size())});
        offset += static_cast<std::uint32_t>(chunk.size());
        blob += chunk;
    }
    return {entries, blob};
}

std::string make_dxil(const std::vector<XdatEntry>& entries, const std::string& blob,
                      std::int32_t n_override = -1) {
    std::string data(24, '\0');
    data += "XDAT";
    put32(data, n_override >= 0 ? static_cast<std::uint32_t>(n_override)
                                : static_cast<std::uint32_t>(entries.size()));
    data.append(4, '\0');
    for (const auto& entry : entries) {
        put32(data, entry.tag);
        put32(data, entry.offset);
        put32(data, entry.size);
    }
    data += blob;
    return data;
}

std::string make_dxbc(const std::vector<std::pair<std::string, std::string>>& parts) {
    std::string out;
    out += "DXBC";
    out.append(20, '\0');
    std::size_t total = 32 + 4 * parts.size();
    for (const auto& part : parts)
        total += 8 + part.second.size();
    put32(out, static_cast<std::uint32_t>(total));
    put32(out, static_cast<std::uint32_t>(parts.size()));
    std::size_t offset = 32 + 4 * parts.size();
    for (const auto& part : parts) {
        put32(out, static_cast<std::uint32_t>(offset));
        offset += 8 + part.second.size();
    }
    for (const auto& part : parts) {
        out += part.first;
        put32(out, static_cast<std::uint32_t>(part.second.size()));
        out += part.second;
    }
    return out;
}

std::string hash_data(const std::array<std::uint8_t, 16>& id) {
    std::string data(4, '\0');
    for (const auto byte : id)
        data.push_back(static_cast<char>(byte));
    return data;
}

std::string psv0_data(std::uint32_t mesh_threads, std::size_t size = 52) {
    std::string data(size, '\0');
    set32(data, 0, 48);
    if (size >= 44)
        set32(data, 40, mesh_threads);
    return data;
}

std::string dxil_with_fssm(const std::string& fssm, std::uint32_t tag = 13) {
    const auto [entries, blob] = pack_xdat({{tag, make_xbch(fssm)}});
    return make_dxil(entries, blob);
}

x2w::ShaderIdentifier kHashId{0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                              0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f};

SigElem position_elem() {
    return {"POSITION", 0, 1, 0, 0, 15, 15};
}

SigElem target_elem() {
    return {"SV_Target", 0, 0, 0, 0, 15, 15};
}

FssmStage vs_stage() {
    FssmStage stage;
    stage.index = 4;
    stage.wave = 32;
    stage.vgprs = 8;
    stage.lds = 1024;
    stage.inputs = {{1, 0, 2, 4, 3, 2}};
    stage.resources = {{2, 1, 8, 16, 4, 1, 5, 6}};
    return stage;
}

std::string basic_container(const std::vector<FssmStage>& stages) {
    return make_dxbc({{"HASH", hash_data(kHashId)},
                      {"ISGN", make_signature(false, {position_elem()})},
                      {"OSGN", make_signature(false, {target_elem()})},
                      {"DXIL", dxil_with_fssm(make_fssm(stages))}});
}

std::vector<x2w::GuestShaderStage> parse_or_fail(const std::string& container) {
    try {
        return x2w::read_guest_shader_container(container);
    } catch (const std::runtime_error& error) {
        fail(std::string("unexpected refusal: ") + error.what());
        return {};
    }
}

void expect_parse_throws(const std::string& container, const char* expected) {
    expect_throws([&] { (void)x2w::read_guest_shader_container(container); }, expected);
}

// ---- identifier, SGPR and full-precision cases ----

std::string identifier_code() {
    std::string code;
    put32(code, 0xd5806677u);
    put32(code, 0x03ff695au);
    put32(code, 0x11223344u);
    put32(code, 0xd5802211u);
    put32(code, 0x03fe25a5u);
    put32(code, 0x55667788u);
    return code;
}

void valid_identifier_basic() {
    const auto id = x2w::native_shader_identifier(identifier_code());
    check(id.has_value(), "identifier is empty");
    if (!id.has_value())
        return;
    const x2w::ShaderIdentifier want{0x77, 0x66, 0x5a, 0xb4, 0x44, 0x33, 0x22, 0x11,
                                     0x11, 0x22, 0xa5, 0x12, 0x88, 0x77, 0x66, 0x55};
    check(*id == want, "identifier bytes differ");
}

void valid_identifier_short() {
    check(!x2w::native_shader_identifier("").has_value(), "empty code has an identifier");
    check(!x2w::native_shader_identifier(identifier_code().substr(0, 23)).has_value(),
          "23-byte code has an identifier");
    check(!x2w::native_shader_identifier(identifier_code().substr(0, 12)).has_value(),
          "one-half code has an identifier");
}

void valid_identifier_bad_first_half() {
    std::string code = identifier_code();
    set32(code, 0, 0xd5816677u);
    check(!x2w::native_shader_identifier(code).has_value(),
          "bad first-half opcode has an identifier");
}

void valid_identifier_bad_second_half() {
    std::string code = identifier_code();
    set32(code, 12, 0xd5812211u);
    check(!x2w::native_shader_identifier(code).has_value(),
          "bad second-half opcode has an identifier");
}

void valid_identifier_bad_operands_bit() {
    std::string code = identifier_code();
    set32(code, 4, 0x03ff685au);  // bit 8 cleared: the mask no longer matches
    check(!x2w::native_shader_identifier(code).has_value(),
          "operands with bit 8 clear have an identifier");
}

void valid_sgpr_merged() {
    for (const auto stage :
         {x2w::GpuStage::ls, x2w::GpuStage::hs, x2w::GpuStage::es, x2w::GpuStage::gs,
          x2w::GpuStage::ms}) {
        x2w::GuestShaderStage parsed{};
        parsed.stage = stage;
        expect_u32(parsed.physical_user_sgpr(0), 8, "merged stage sgpr(0)");
        expect_u32(parsed.physical_user_sgpr(5), 13, "merged stage sgpr(5)");
    }
}

void valid_sgpr_direct() {
    for (const auto stage : {x2w::GpuStage::vs, x2w::GpuStage::ps, x2w::GpuStage::cs}) {
        x2w::GuestShaderStage parsed{};
        parsed.stage = stage;
        expect_u32(parsed.physical_user_sgpr(0), 0, "direct stage sgpr(0)");
        expect_u32(parsed.physical_user_sgpr(7), 7, "direct stage sgpr(7)");
    }
}

void valid_full_precision_patched() {
    x2w::GuestShaderStage stage{};
    stage.stage = x2w::GpuStage::ps;
    stage.code = std::string("abcdefgh", 8);
    stage.exports = {{0, 0, "WXYZ"}, {1, 1, "1234"}};
    expect_string(stage.full_precision_code(), "WXYZ1234", "patched code");
}

void valid_full_precision_no_exports() {
    x2w::GuestShaderStage stage{};
    stage.stage = x2w::GpuStage::ps;
    stage.code = std::string("abcdefgh", 8);
    expect_string(stage.full_precision_code(), "abcdefgh", "unpatched code");
}

// ---- valid container cases ----

void valid_vs_basic() {
    const auto stages = parse_or_fail(basic_container({vs_stage()}));
    expect_u32(static_cast<std::uint32_t>(stages.size()), 1, "stage count");
    if (stages.size() != 1)
        return;
    const auto& stage = stages[0];
    check(stage.stage == x2w::GpuStage::vs, "stage is not vs");
    check(stage.wave32, "wave32 is clear");
    expect_u32(stage.vgprs, 8, "vgprs");
    expect_u32(stage.lds_bytes, 1024, "lds_bytes");
    expect_string(stage.code, std::string("\x11\x22\x33\x44\x55\x66\x77\x88", 8), "code");
    check(stage.container_identifier.has_value(), "container identifier is empty");
    if (stage.container_identifier.has_value())
        check(*stage.container_identifier == kHashId, "container identifier differs");
    expect_u32(static_cast<std::uint32_t>(stage.input_signature.size()), 1,
               "input signature size");
    if (stage.input_signature.size() == 1) {
        check(stage.input_signature[0].name == "POSITION", "input semantic name");
        expect_u32(stage.input_signature[0].index, 0, "input semantic index");
        expect_u32(stage.input_signature[0].system, 1, "input semantic system");
        expect_u32(stage.input_signature[0].component, 0, "input semantic component");
        expect_u32(stage.input_signature[0].row, 0, "input semantic row");
        expect_u32(stage.input_signature[0].mask, 15, "input semantic mask");
        expect_u32(stage.input_signature[0].io_mask, 15, "input semantic io mask");
    }
    expect_u32(static_cast<std::uint32_t>(stage.output_signature.size()), 1,
               "output signature size");
    if (stage.output_signature.size() == 1)
        check(stage.output_signature[0].name == "SV_Target", "output semantic name");
    expect_u32(static_cast<std::uint32_t>(stage.inputs.size()), 1, "input count");
    if (stage.inputs.size() == 1) {
        expect_u32(stage.inputs[0].type, 1, "input type");
        expect_u32(stage.inputs[0].offset_dwords, 0, "input offset");
        expect_u32(stage.inputs[0].sgpr_count, 2, "input sgpr count");
        expect_u32(stage.inputs[0].base_register, 4, "input base register");
        expect_u32(stage.inputs[0].user_data, 3, "input user data");
        expect_u32(stage.inputs[0].root_parameter, 2, "input root parameter");
    }
    expect_u32(static_cast<std::uint32_t>(stage.resources.size()), 1, "resource count");
    if (stage.resources.size() == 1) {
        expect_u32(stage.resources[0].type, 2, "resource type");
        expect_u32(stage.resources[0].root_type, 1, "resource root type");
        expect_u32(stage.resources[0].offset_dwords, 8, "resource offset");
        expect_u32(stage.resources[0].lower_bound, 16, "resource lower bound");
        expect_u32(stage.resources[0].stride, 4, "resource stride");
        expect_u32(stage.resources[0].dwords, 1, "resource dwords");
        expect_u32(stage.resources[0].user_data, 5, "resource user data");
        expect_u32(stage.resources[0].root_parameter, 6, "resource root parameter");
    }
    expect_u32(stage.physical_user_sgpr(2), 2, "vs physical_user_sgpr(2)");
}

void valid_ps_basic() {
    FssmStage stage;
    stage.index = 5;
    stage.wave = 0;
    stage.vgprs = 3;
    stage.code = std::string("\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f", 16);
    stage.in_count = 1;
    stage.in_attrs = {{2, 1, 0x1f, 3, 0, 1, 0, 0x80}};
    stage.pixel_address = 0x1000;
    stage.depth = 0x2000;
    stage.patch_words = 2;
    stage.patch_where[0] = 1;
    stage.patch_data[0] = std::string("ABCDEFGH", 8);
    const auto stages = parse_or_fail(basic_container({stage}));
    expect_u32(static_cast<std::uint32_t>(stages.size()), 1, "stage count");
    if (stages.size() != 1)
        return;
    const auto& parsed = stages[0];
    check(parsed.stage == x2w::GpuStage::ps, "stage is not ps");
    check(!parsed.wave32, "wave32 is set");
    expect_u32(parsed.pixel_input_address, 0x1000, "pixel input address");
    expect_u32(parsed.depth_control, 0x2000, "depth control");
    expect_u32(static_cast<std::uint32_t>(parsed.attributes.size()), 1, "attribute count");
    if (parsed.attributes.size() == 1) {
        expect_u32(parsed.attributes[0].usage, 2, "attribute usage");
        expect_u32(parsed.attributes[0].row, 1, "attribute row");
        expect_u32(parsed.attributes[0].mask, 15, "attribute mask is not masked to 15");
        expect_u32(parsed.attributes[0].location, 3, "attribute location");
        expect_u32(parsed.attributes[0].second_row, 1, "attribute second row");
        expect_u32(parsed.attributes[0].flags, 0x80, "attribute flags");
    }
    expect_u32(static_cast<std::uint32_t>(parsed.exports.size()), 1, "export count");
    if (parsed.exports.size() == 1) {
        expect_u32(parsed.exports[0].target, 0, "export target");
        expect_u32(parsed.exports[0].word_offset, 1, "export word offset");
        expect_string(parsed.exports[0].full_precision, "ABCDEFGH", "export patch");
    }
    expect_string(parsed.full_precision_code(),
                  std::string("\x00\x01\x02\x03" "ABCDEFGH\x0c\x0d\x0e\x0f", 16),
                  "full precision code");
}

FssmStage ms_stage() {
    FssmStage stage;
    stage.index = 6;
    stage.ms_clip = 0x55;
    stage.ms_threads0 = 24;
    stage.ms_max_v = 16;
    stage.ms_max_p = 8;
    stage.ms_topo = 3;
    return stage;
}

std::string ms_container(std::uint32_t mesh_threads, bool with_psv0) {
    std::vector<std::pair<std::string, std::string>> parts;
    if (with_psv0)
        parts.push_back({"PSV0", psv0_data(mesh_threads)});
    parts.push_back({"DXIL", dxil_with_fssm(make_fssm({ms_stage()}))});
    return make_dxbc(parts);
}

void valid_ms_stride_mesh_threads() {
    const auto stages = parse_or_fail(ms_container(48, true));
    expect_u32(static_cast<std::uint32_t>(stages.size()), 1, "stage count");
    if (stages.size() != 1)
        return;
    check(stages[0].stage == x2w::GpuStage::ms, "stage is not ms");
    expect_u32(stages[0].mesh_group_stride, 48, "mesh group stride");
    expect_u32(stages[0].mesh_clip_control, 0x55, "mesh clip control");
    expect_u32(stages[0].threads[0], 24, "mesh threads");
    expect_u32(stages[0].max_vertices, 16, "max vertices");
    expect_u32(stages[0].max_primitives, 8, "max primitives");
    expect_u32(stages[0].topology, 3, "topology");
    expect_u32(stages[0].physical_user_sgpr(1), 9, "ms physical_user_sgpr(1)");
}

void valid_ms_stride_max_vertices() {
    FssmStage stage = ms_stage();
    stage.ms_max_v = 32;
    const auto container = make_dxbc({{"PSV0", psv0_data(10)},
                                      {"DXIL", dxil_with_fssm(make_fssm({stage}))}});
    const auto stages = parse_or_fail(container);
    if (stages.size() != 1)
        return;
    expect_u32(stages[0].mesh_group_stride, 32, "mesh group stride is not max vertices");
}

void valid_ms_stride_max_primitives() {
    FssmStage stage = ms_stage();
    stage.ms_max_p = 64;
    const auto container = make_dxbc({{"PSV0", psv0_data(10)},
                                      {"DXIL", dxil_with_fssm(make_fssm({stage}))}});
    const auto stages = parse_or_fail(container);
    if (stages.size() != 1)
        return;
    expect_u32(stages[0].mesh_group_stride, 64,
               "mesh group stride is not max primitives");
}

void valid_ms_threads_fallback() {
    const auto stages = parse_or_fail(ms_container(0, false));
    if (stages.size() != 1)
        return;
    expect_u32(stages[0].mesh_group_stride, 24, "mesh group stride is not threads[0]");
}

void valid_cs_basic() {
    FssmStage stage;
    stage.index = 7;
    stage.cs_rsrc2 = 0x1234;
    stage.cs_threads = {1, 2, 3};
    stage.inputs = {{7, 4, 1, 9, 2, 1}};
    const auto stages = parse_or_fail(basic_container({stage}));
    expect_u32(static_cast<std::uint32_t>(stages.size()), 1, "stage count");
    if (stages.size() != 1)
        return;
    check(stages[0].stage == x2w::GpuStage::cs, "stage is not cs");
    expect_u32(stages[0].rsrc2, 0x1234, "rsrc2");
    expect_u32(stages[0].threads[0], 1, "threads[0]");
    expect_u32(stages[0].threads[1], 2, "threads[1]");
    expect_u32(stages[0].threads[2], 3, "threads[2]");
    expect_u32(static_cast<std::uint32_t>(stages[0].inputs.size()), 1, "input count");
    expect_u32(stages[0].physical_user_sgpr(4), 4, "cs physical_user_sgpr(4)");
}

void valid_graphics_stages() {
    std::vector<FssmStage> stages;
    for (int index = 0; index < 4; ++index) {
        FssmStage stage;
        stage.index = index;
        stage.vgprs = static_cast<std::uint32_t>(index + 1);
        stage.code = std::string(8, static_cast<char>(0x40 + index));
        stages.push_back(stage);
    }
    const auto parsed = parse_or_fail(basic_container(stages));
    expect_u32(static_cast<std::uint32_t>(parsed.size()), 4, "stage count");
    if (parsed.size() != 4)
        return;
    const x2w::GpuStage want[]{x2w::GpuStage::ls, x2w::GpuStage::hs, x2w::GpuStage::es,
                               x2w::GpuStage::gs};
    for (std::size_t i = 0; i < 4; ++i) {
        check(parsed[i].stage == want[i], "stage order differs");
        expect_u32(parsed[i].vgprs, static_cast<std::uint32_t>(i + 1), "stage vgprs");
        expect_u32(parsed[i].physical_user_sgpr(3), 11, "merged physical_user_sgpr(3)");
    }
}

void valid_empty_slots() {
    const auto stages = parse_or_fail(basic_container({}));
    expect_u32(static_cast<std::uint32_t>(stages.size()), 0, "stage count is not zero");
}

void valid_hash_wrong_size_ignored() {
    std::string short_hash(16, '\0');
    const auto stages = parse_or_fail(make_dxbc(
        {{"HASH", short_hash}, {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}));
    if (stages.size() != 1)
        return;
    check(!stages[0].container_identifier.has_value(),
          "short HASH part set a container identifier");
}

void valid_psv0_small_ignored() {
    // A 40-byte PSV0 part is ignored; the stride falls back to threads[0].
    const auto with_small = parse_or_fail(make_dxbc(
        {{"PSV0", psv0_data(48, 40)}, {"DXIL", dxil_with_fssm(make_fssm({ms_stage()}))}}));
    if (with_small.size() != 1)
        return;
    expect_u32(with_small[0].mesh_group_stride, 24,
               "small PSV0 part set the mesh group stride");
}

void valid_xdat_tag_filter() {
    const auto [entries, blob] = pack_xdat(
        {{7, make_xbch(make_fssm({vs_stage()}))},
         {13, make_xbch(make_fssm({[] {
                FssmStage stage;
                stage.index = 5;
                return stage;
            }()}))},
         {99, make_xbch(make_fssm({[] {
                FssmStage stage;
                stage.index = 7;
                return stage;
            }()}))}});
    const auto stages = parse_or_fail(make_dxbc({{"DXIL", make_dxil(entries, blob)}}));
    expect_u32(static_cast<std::uint32_t>(stages.size()), 1, "stage count");
    if (stages.size() == 1)
        check(stages[0].stage == x2w::GpuStage::ps, "non-13 XDAT entry was parsed");
}

void valid_signature_isg1() {
    SigElem first{"TEXCOORD", 1, 2, 3, 4, 0x0f, 0x07};
    SigElem second{"NORMAL", 0, 0, 1, 2, 0x03, 0x01};
    const auto stages = parse_or_fail(make_dxbc(
        {{"ISG1", make_signature(true, {first, second})},
         {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}));
    if (stages.size() != 1)
        return;
    expect_u32(static_cast<std::uint32_t>(stages[0].input_signature.size()), 2,
               "input signature size");
    if (stages[0].input_signature.size() == 2) {
        check(stages[0].input_signature[0].name == "TEXCOORD", "first semantic name");
        expect_u32(stages[0].input_signature[0].index, 1, "first semantic index");
        expect_u32(stages[0].input_signature[0].system, 2, "first semantic system");
        expect_u32(stages[0].input_signature[0].component, 3, "first semantic component");
        expect_u32(stages[0].input_signature[0].row, 4, "first semantic row");
        expect_u32(stages[0].input_signature[0].mask, 0x0f, "first semantic mask");
        expect_u32(stages[0].input_signature[0].io_mask, 0x07, "first semantic io mask");
        check(stages[0].input_signature[1].name == "NORMAL", "second semantic name");
        expect_u32(stages[0].input_signature[1].mask, 0x03, "second semantic mask");
    }
}

void valid_signature_osgn() {
    const auto stages = parse_or_fail(make_dxbc(
        {{"OSGN", make_signature(false, {target_elem()})},
         {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}));
    if (stages.size() != 1)
        return;
    expect_u32(static_cast<std::uint32_t>(stages[0].output_signature.size()), 1,
               "output signature size");
    if (stages[0].output_signature.size() == 1)
        check(stages[0].output_signature[0].name == "SV_Target", "output semantic name");
}

void valid_signature_empty() {
    const auto stages = parse_or_fail(make_dxbc(
        {{"ISGN", make_signature(false, {})},
         {"OSGN", make_signature(false, {})},
         {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}));
    if (stages.size() != 1)
        return;
    check(stages[0].input_signature.empty(), "input signature is not empty");
    check(stages[0].output_signature.empty(), "output signature is not empty");
}

void valid_hash_same_twice() {
    const auto stages = parse_or_fail(make_dxbc(
        {{"HASH", hash_data(kHashId)},
         {"HASH", hash_data(kHashId)},
         {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}));
    if (stages.size() != 1)
        return;
    check(stages[0].container_identifier.has_value(), "container identifier is empty");
    if (stages[0].container_identifier.has_value())
        check(*stages[0].container_identifier == kHashId, "container identifier differs");
}

void valid_ps_export_skip_max() {
    FssmStage stage;
    stage.index = 5;
    stage.patch_words = 2;
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    check(stages[0].exports.empty(), "UINT32_MAX export was not skipped");
}

void valid_ps_export_adjacent() {
    FssmStage stage;
    stage.index = 5;
    stage.code = std::string(16, '\0');
    stage.patch_words = 2;
    stage.patch_where[0] = 0;
    stage.patch_where[1] = 2;
    stage.patch_data[0] = std::string("AAAAAAAA", 8);
    stage.patch_data[1] = std::string("BBBBBBBB", 8);
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    expect_u32(static_cast<std::uint32_t>(stages[0].exports.size()), 2, "export count");
    if (stages[0].exports.size() == 2) {
        expect_u32(stages[0].exports[0].target, 0, "first export target");
        expect_u32(stages[0].exports[1].target, 1, "second export target");
        expect_u32(stages[0].exports[1].word_offset, 2, "second export word offset");
    }
    expect_string(stages[0].full_precision_code(), "AAAAAAAABBBBBBBB",
                  "adjacent patched code");
}

void valid_resource_arrays() {
    FssmStage stage = vs_stage();
    stage.inputs = {{1, 0, 2, 4, 3, 2}, {5, 8, 1, 10, 7, 0}};
    stage.resources = {{2, 1, 8, 16, 4, 1, 5, 6}, {4, 0, 32, 0, 8, 2, 1, 3}};
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    expect_u32(static_cast<std::uint32_t>(stages[0].inputs.size()), 2, "input count");
    expect_u32(static_cast<std::uint32_t>(stages[0].resources.size()), 2, "resource count");
    if (stages[0].inputs.size() == 2) {
        expect_u32(stages[0].inputs[1].type, 5, "second input type");
        expect_u32(stages[0].inputs[1].offset_dwords, 8, "second input offset");
        expect_u32(stages[0].inputs[1].base_register, 10, "second input base register");
    }
    if (stages[0].resources.size() == 2) {
        expect_u32(stages[0].resources[1].type, 4, "second resource type");
        expect_u32(stages[0].resources[1].offset_dwords, 32, "second resource offset");
        expect_u32(stages[0].resources[1].stride, 8, "second resource stride");
    }
}

void valid_vs_attributes() {
    FssmStage stage = vs_stage();
    stage.in_count = 1;
    stage.in_attrs = {{1, 2, 0x1f, 3, 4}};
    stage.out_count = 1;
    stage.out_attrs = {{5, 6, 7, 0, 0, 0x40}};
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    expect_u32(static_cast<std::uint32_t>(stages[0].attributes.size()), 1,
               "attribute count");
    if (stages[0].attributes.size() == 1) {
        expect_u32(stages[0].attributes[0].usage, 1, "attribute usage");
        expect_u32(stages[0].attributes[0].row, 2, "attribute row");
        expect_u32(stages[0].attributes[0].mask, 15, "attribute mask is not masked to 15");
        expect_u32(stages[0].attributes[0].location, 3, "attribute location");
        expect_u32(stages[0].attributes[0].last_component, 4, "attribute last component");
    }
    expect_u32(static_cast<std::uint32_t>(stages[0].outputs.size()), 1, "output count");
    if (stages[0].outputs.size() == 1) {
        expect_u32(stages[0].outputs[0].usage, 5, "output usage");
        expect_u32(stages[0].outputs[0].row, 6, "output row");
        expect_u32(stages[0].outputs[0].location, 7, "output location");
        expect_u32(stages[0].outputs[0].flags, 0x40, "output flags");
    }
}

void valid_ps_attributes() {
    FssmStage stage;
    stage.index = 5;
    stage.in_count = 1;
    stage.in_attrs = {{2, 1, 0x2f, 3, 0, 1, 0, 0x80}};
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    if (stages[0].attributes.size() == 1) {
        expect_u32(stages[0].attributes[0].mask, 15, "ps attribute mask is not masked to 15");
        expect_u32(stages[0].attributes[0].second_row, 1, "ps attribute second row");
        expect_u32(stages[0].attributes[0].flags, 0x80, "ps attribute flags");
    }
}

void valid_wave32_clear() {
    FssmStage stage = vs_stage();
    stage.wave = 0;
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    check(!stages[0].wave32, "wave32 is set");
}

void valid_vgprs_masked() {
    FssmStage stage = vs_stage();
    stage.vgprs_raw_override = 1031;  // 1024 + 7: the parser masks with 1023
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    expect_u32(stages[0].vgprs, 7, "vgprs is not masked with 1023");
}

void valid_multiple_dxil_parts() {
    const auto stages = parse_or_fail(make_dxbc(
        {{"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))},
         {"DXIL", dxil_with_fssm(make_fssm({[] {
                FssmStage stage;
                stage.index = 5;
                return stage;
            }()}))}}));
    expect_u32(static_cast<std::uint32_t>(stages.size()), 2, "stage count");
    if (stages.size() == 2) {
        check(stages[0].stage == x2w::GpuStage::vs, "first stage is not vs");
        check(stages[1].stage == x2w::GpuStage::ps, "second stage is not ps");
    }
}

void valid_ps_patch_zero_words() {
    FssmStage stage;
    stage.index = 5;
    stage.patch_words = 0;
    stage.patch_where[0] = 0;
    const auto stages = parse_or_fail(basic_container({stage}));
    if (stages.size() != 1)
        return;
    expect_u32(static_cast<std::uint32_t>(stages[0].exports.size()), 1, "export count");
    if (stages[0].exports.size() == 1)
        check(stages[0].exports[0].full_precision.empty(), "zero-word patch is not empty");
    expect_string(stages[0].full_precision_code(), stage.code, "patched code");
}

// ---- refusal cases ----

void refuse_dxbc_bad_magic() {
    std::string container = basic_container({vs_stage()});
    container[0] = 'X';
    container[1] = 'X';
    container[2] = 'X';
    container[3] = 'X';
    expect_parse_throws(container, "invalid DXBC length");
}

void refuse_dxbc_size_mismatch() {
    std::string container = basic_container({vs_stage()});
    set32(container, 24, static_cast<std::uint32_t>(container.size() + 4));
    expect_parse_throws(container, "invalid DXBC length");
}

void refuse_dxbc_empty() {
    expect_parse_throws("", "shader record outside its parent");
}

void refuse_dxbc_part_count() {
    std::string container = basic_container({vs_stage()});
    set32(container, 28, 4097);
    expect_parse_throws(container, "invalid DXBC part count");
}

void refuse_part_offset_outside() {
    std::string container = basic_container({vs_stage()});
    set32(container, 32, 0xffff0000u);
    expect_parse_throws(container, "shader record outside its parent");
}

void refuse_conflicting_identifiers() {
    const x2w::ShaderIdentifier other{0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
                                       0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f};
    expect_parse_throws(make_dxbc({{"HASH", hash_data(kHashId)},
                                   {"HASH", hash_data(other)},
                                   {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}),
                        "conflicting shader identifiers");
}

void refuse_signature_count() {
    expect_parse_throws(
        make_dxbc({{"ISGN", make_signature(false, {position_elem()}, 129)},
                   {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}),
        "invalid signature element count");
}

void refuse_signature_stream() {
    SigElem elem = position_elem();
    elem.stream = 1;
    expect_parse_throws(
        make_dxbc({{"ISG1", make_signature(true, {elem})},
                   {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}),
        "unsupported signature stream");
}

void refuse_signature_name_empty() {
    SigElem elem;
    elem.name = "";
    expect_parse_throws(
        make_dxbc({{"ISGN", make_signature(false, {elem})},
                   {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}),
        "invalid shader semantic name");
}

void refuse_signature_name_no_nul() {
    // The name offset points at the trailing 'A', past which the
    // part holds no NUL byte.
    std::string sig = make_signature(false, {position_elem()}, -1, 0, "A");
    const std::uint32_t rows_offset = get32(sig, 4);
    set32(sig, rows_offset, static_cast<std::uint32_t>(sig.size() - 1));
    expect_parse_throws(make_dxbc({{"ISGN", sig},
                                   {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}),
                        "invalid shader semantic name");
}

void refuse_signature_rows_outside() {
    expect_parse_throws(
        make_dxbc({{"ISGN", make_signature(false, {position_elem()}, -1, 100000)},
                   {"DXIL", dxil_with_fssm(make_fssm({vs_stage()}))}}),
        "shader record outside its parent");
}

void refuse_xdat_count() {
    const auto [entries, blob] = pack_xdat({{13, make_xbch(make_fssm({vs_stage()}))}});
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob, 65)}}),
                        "invalid XDAT entry count");
}

void refuse_xdat_chunk_outside() {
    expect_parse_throws(
        make_dxbc({{"DXIL", make_dxil({{13, 0xffff0000u, 100}}, "")}}),
        "shader record outside its parent");
}

void refuse_xbch_version_case() {
    const auto [entries, blob] =
        pack_xdat({{13, make_xbch(make_fssm({vs_stage()}), 2)}});
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob)}}),
                        "unsupported native blob version");
}

void refuse_xbch_magic() {
    std::string xbch = make_xbch(make_fssm({vs_stage()}));
    xbch[0] = 'X';
    xbch[1] = 'B';
    xbch[2] = 'C';
    xbch[3] = 'X';
    const auto [entries, blob] = pack_xdat({{13, xbch}});
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob)}}),
                        "unsupported native blob version");
}

void refuse_stage_size_small() {
    const auto [entries, blob] = pack_xdat(
        {{13, make_xbch(make_fssm({vs_stage()}), 3, 15)}});
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob)}}),
                        "native stage size out of range");
}

void refuse_stage_size_large() {
    const auto [entries, blob] = pack_xdat(
        {{13, make_xbch(make_fssm({vs_stage()}), 3, (16u << 20) + 1)}});
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob)}}),
                        "native stage size out of range");
}

void refuse_stage_size_cumulative() {
    // Four 16MiB stages fill the 64MiB budget exactly; a fifth
    // stage, however small, pushes the total over it. The first
    // four chunks are empty FSSM bodies (all slots deadbeef).
    std::vector<std::pair<std::uint32_t, std::string>> tagged;
    for (int i = 0; i < 4; ++i) {
        const std::string fssm = make_fssm({}, 6, 0x101, (16u << 20) - 16);
        tagged.push_back({13, make_xbch(fssm)});
    }
    tagged.push_back({13, make_xbch(make_fssm({}))});
    const auto [entries, blob] = pack_xdat(tagged);
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob)}}),
                        "native stage size out of range");
}

void refuse_inflation_bad_checksum() {
    std::string xbch = make_xbch(make_fssm({vs_stage()}));
    xbch.back() = static_cast<char>(xbch.back() ^ 0xff);
    const auto [entries, blob] = pack_xdat({{13, xbch}});
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob)}}),
                        "native stage inflation failed");
}

void refuse_inflation_empty_payload() {
    const std::string fssm = make_fssm({vs_stage()});
    const auto [entries, blob] =
        pack_xdat({{13, make_xbch(fssm, 3, -1, true)}});
    expect_parse_throws(make_dxbc({{"DXIL", make_dxil(entries, blob)}}),
                        "native stage inflation failed");
}

void refuse_fssm_magic() {
    std::string fssm = make_fssm({vs_stage()});
    fssm[0] = 'F';
    fssm[1] = 'S';
    fssm[2] = 'S';
    fssm[3] = 'X';
    expect_parse_throws(make_dxbc({{"DXIL", dxil_with_fssm(fssm)}}), "invalid FSSM header");
}

void refuse_fssm_version() {
    std::string fssm = make_fssm({vs_stage()});
    set32(fssm, 4, 0x100);
    expect_parse_throws(make_dxbc({{"DXIL", dxil_with_fssm(fssm)}}), "invalid FSSM header");
}

void refuse_fssm_size_field() {
    std::string fssm = make_fssm({vs_stage()});
    set64(fssm, 8, fssm.size() - 17);
    expect_parse_throws(make_dxbc({{"DXIL", dxil_with_fssm(fssm)}}), "invalid FSSM header");
}

void refuse_fssm_layout() {
    std::string fssm = make_fssm({vs_stage()}, 5);
    expect_parse_throws(make_dxbc({{"DXIL", dxil_with_fssm(fssm)}}),
                        "unknown FSSM slot layout");
}

void refuse_slot_record_outside() {
    std::string fssm = make_fssm({vs_stage()});
    // The vs slot pointer lives at body offset 32, FSSM offset 48.
    set64(fssm, 48, fssm.size() - 26);
    expect_parse_throws(make_dxbc({{"DXIL", dxil_with_fssm(fssm)}}),
                        "shader record outside its parent");
}

void refuse_register_count() {
    FssmStage stage = vs_stage();
    stage.vgprs_raw_override = 257;
    expect_parse_throws(basic_container({stage}), "invalid native register count");
}

void refuse_code_too_large() {
    FssmStage stage = vs_stage();
    stage.code_offset_override = 4096;
    stage.code_size_override = (1u << 20) + 4;
    // The body must hold the whole claimed stream so the size
    // check, not the record slice, refuses it.
    const std::string fssm = make_fssm({stage}, 6, 0x101, 4096 + (1u << 20) + 4);
    expect_parse_throws(make_dxbc({{"DXIL", dxil_with_fssm(fssm)}}),
                        "native instruction stream too large");
}

void refuse_code_empty() {
    FssmStage stage = vs_stage();
    stage.code_size_override = 0;
    expect_parse_throws(basic_container({stage}), "invalid native code size");
}

void refuse_code_unaligned() {
    FssmStage stage = vs_stage();
    stage.code_size_override = 6;
    expect_parse_throws(basic_container({stage}), "invalid native code size");
}

void refuse_resource_layout() {
    FssmStage stage = vs_stage();
    stage.input_count_override = 65537;
    expect_parse_throws(basic_container({stage}), "native resource layout too large");
}

void refuse_resource_entries_outside() {
    FssmStage stage = vs_stage();
    stage.input_count_override = 2;
    stage.input_offset_override = 100000;
    expect_parse_throws(basic_container({stage}), "shader record outside its parent");
}

void refuse_attributes_too_many() {
    FssmStage stage = vs_stage();
    stage.in_count = 33;
    expect_parse_throws(basic_container({stage}), "too many native shader attributes");
}

void refuse_pixel_patch_size() {
    FssmStage stage;
    stage.index = 5;
    stage.patch_words = 11;
    expect_parse_throws(basic_container({stage}), "invalid pixel export patch size");
}

void refuse_pixel_patch_overlap() {
    FssmStage stage;
    stage.index = 5;
    stage.code = std::string(16, '\0');
    stage.patch_words = 2;
    stage.patch_where[0] = 0;
    stage.patch_where[1] = 1;
    stage.patch_data[0] = std::string("AAAAAAAA", 8);
    stage.patch_data[1] = std::string("BBBBBBBB", 8);
    expect_parse_throws(basic_container({stage}), "overlapping pixel export patches");
}

void refuse_pixel_patch_code_outside() {
    FssmStage stage;
    stage.index = 5;
    stage.patch_words = 1;
    stage.patch_where[0] = 10;
    stage.patch_data[0] = std::string("AAAA", 4);
    expect_parse_throws(basic_container({stage}), "shader record outside its parent");
}

}  // namespace

struct Case {
    const char* name;
    void (*fn)();
};

std::vector<Case> cases() {
    return {
        {"valid_identifier_basic", valid_identifier_basic},
        {"valid_identifier_short", valid_identifier_short},
        {"valid_identifier_bad_first_half", valid_identifier_bad_first_half},
        {"valid_identifier_bad_second_half", valid_identifier_bad_second_half},
        {"valid_identifier_bad_operands_bit", valid_identifier_bad_operands_bit},
        {"valid_sgpr_merged", valid_sgpr_merged},
        {"valid_sgpr_direct", valid_sgpr_direct},
        {"valid_full_precision_patched", valid_full_precision_patched},
        {"valid_full_precision_no_exports", valid_full_precision_no_exports},
        {"valid_vs_basic", valid_vs_basic},
        {"valid_ps_basic", valid_ps_basic},
        {"valid_ms_stride_mesh_threads", valid_ms_stride_mesh_threads},
        {"valid_ms_stride_max_vertices", valid_ms_stride_max_vertices},
        {"valid_ms_stride_max_primitives", valid_ms_stride_max_primitives},
        {"valid_ms_threads_fallback", valid_ms_threads_fallback},
        {"valid_cs_basic", valid_cs_basic},
        {"valid_graphics_stages", valid_graphics_stages},
        {"valid_empty_slots", valid_empty_slots},
        {"valid_hash_wrong_size_ignored", valid_hash_wrong_size_ignored},
        {"valid_psv0_small_ignored", valid_psv0_small_ignored},
        {"valid_xdat_tag_filter", valid_xdat_tag_filter},
        {"valid_signature_isg1", valid_signature_isg1},
        {"valid_signature_osgn", valid_signature_osgn},
        {"valid_signature_empty", valid_signature_empty},
        {"valid_hash_same_twice", valid_hash_same_twice},
        {"valid_ps_export_skip_max", valid_ps_export_skip_max},
        {"valid_ps_export_adjacent", valid_ps_export_adjacent},
        {"valid_resource_arrays", valid_resource_arrays},
        {"valid_vs_attributes", valid_vs_attributes},
        {"valid_ps_attributes", valid_ps_attributes},
        {"valid_wave32_clear", valid_wave32_clear},
        {"valid_vgprs_masked", valid_vgprs_masked},
        {"valid_multiple_dxil_parts", valid_multiple_dxil_parts},
        {"valid_ps_patch_zero_words", valid_ps_patch_zero_words},
        {"refuse_dxbc_bad_magic", refuse_dxbc_bad_magic},
        {"refuse_dxbc_size_mismatch", refuse_dxbc_size_mismatch},
        {"refuse_dxbc_empty", refuse_dxbc_empty},
        {"refuse_dxbc_part_count", refuse_dxbc_part_count},
        {"refuse_part_offset_outside", refuse_part_offset_outside},
        {"refuse_conflicting_identifiers", refuse_conflicting_identifiers},
        {"refuse_signature_count", refuse_signature_count},
        {"refuse_signature_stream", refuse_signature_stream},
        {"refuse_signature_name_empty", refuse_signature_name_empty},
        {"refuse_signature_name_no_nul", refuse_signature_name_no_nul},
        {"refuse_signature_rows_outside", refuse_signature_rows_outside},
        {"refuse_xdat_count", refuse_xdat_count},
        {"refuse_xdat_chunk_outside", refuse_xdat_chunk_outside},
        {"refuse_xbch_version", refuse_xbch_version_case},
        {"refuse_xbch_magic", refuse_xbch_magic},
        {"refuse_stage_size_small", refuse_stage_size_small},
        {"refuse_stage_size_large", refuse_stage_size_large},
        {"refuse_stage_size_cumulative", refuse_stage_size_cumulative},
        {"refuse_inflation_bad_checksum", refuse_inflation_bad_checksum},
        {"refuse_inflation_empty_payload", refuse_inflation_empty_payload},
        {"refuse_fssm_magic", refuse_fssm_magic},
        {"refuse_fssm_version", refuse_fssm_version},
        {"refuse_fssm_size_field", refuse_fssm_size_field},
        {"refuse_fssm_layout", refuse_fssm_layout},
        {"refuse_slot_record_outside", refuse_slot_record_outside},
        {"refuse_register_count", refuse_register_count},
        {"refuse_code_too_large", refuse_code_too_large},
        {"refuse_code_empty", refuse_code_empty},
        {"refuse_code_unaligned", refuse_code_unaligned},
        {"refuse_resource_layout", refuse_resource_layout},
        {"refuse_resource_entries_outside", refuse_resource_entries_outside},
        {"refuse_attributes_too_many", refuse_attributes_too_many},
        {"refuse_pixel_patch_size", refuse_pixel_patch_size},
        {"refuse_pixel_patch_overlap", refuse_pixel_patch_overlap},
        {"refuse_pixel_patch_code_outside", refuse_pixel_patch_code_outside},
    };
}

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: guest_shader_container_check [<case>]\n");
        return 2;
    }
    const auto all = cases();
    unsigned total = 0;
    for (const Case& c : all) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0)
            continue;
        ++total;
        g_case = c.name;
        try {
            c.fn();
        } catch (const std::exception& error) {
            fail(std::string("unexpected exception: ") + error.what());
        } catch (...) {
            fail("unexpected non-standard exception");
        }
    }
    if (wanted != nullptr && total == 0) {
        std::fprintf(stderr, "FAIL: unknown case: %s\n", wanted);
        return 1;
    }
    if (g_failures != 0)
        return 1;
    if (wanted == nullptr)
        std::printf("PASS: guest_shader_container: %u/%u cases passed\n", total, total);
    return 0;
}
