// Portable C++17 unit, refusal, and mutation tests for
// x2w::fnv1a_64, the graphics/compute/mesh request keys, the pixel-input
// and RTV-variant text formats, and the file-backed request readers in
// src/shader_compute_request.cpp (Refs #1149).
//
// The check calls the entry points directly on synthetic request files
// built with the helpers below. No device, no graphics API and no title
// data is needed: every case is pure key arithmetic, text parsing, or
// reads of small synthetic files in a temporary directory, so it
// compiles and runs with any C++17 compiler.
//
// Usage: shader_compute_request_check [--case] <case>
//   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits
// non-zero, so a WILL_FAIL mutation control fails loudly instead of
// passing silently. A valid case pins the exact parsed fields and the
// exact key values (computed independently in Python from the FNV-1a
// definition in the source); a refusal case pins the exact
// std::runtime_error message.
//
// Request layouts (see src/shader_compute_request.cpp):
// - Graphics: req_<key>.a / .b / .root (+ optional .ia, .psin or
//   .ps57in). The key is FNV-1a over the revision string
//   "x2w-startup-shader-29" (or "x2w-startup-shader-28" for the
//   revision-28 fallback) followed by the raw a, b, root, input-layout
//   and pixel-entry bytes, with no length prefix.
// - Compute: req_<key>.c67 / .data / .root / .desc / .sa / .sb. The
//   .desc block is 96 bytes with the sa size at 16, the sb size at 32,
//   the code size at 48 and the data size at 64 (little-endian u64).
//   The key is FNV-1a over "x2w-startup-shader-29cs" (or
//   "...-28cs") followed by each of the six parts length-prefixed
//   with its u64 size. The state block A (.sa) must be 28 bytes;
//   wave32 is bit 20 of dword 4, i.e. byte 18 & 0x10.
// - Mesh: the key is FNV-1a over "x2w-startup-mesh-57-5" followed by
//   the length-prefixed code, ps57 and root parts.
// - Container: req_<key>.cdx / .root, or any other filename for a raw
//   container (empty root). The key is FNV-1a over
//   "native-container-1", the u64 root size, the root bytes and the
//   container bytes; containers are at least 32 bytes.
// - Pixel input: "psin1 <16 hex> ena=0x.... addr=0x...." (either
//   field order), at most 128 bytes on disk; the binary entry is
//   "psin1" followed by the ena and addr words, little-endian.
//   A slot-57 entry is 12 bytes starting with "PSI1".
// - RTV variant: "rtv1 <base key decimal> <format> ..." with 1..8
//   formats, at most 256 bytes, whose FNV-1a hash is the key in the
//   file name; formats are at most 0xffffffff.
#include "shader_compute_request.h"

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;
std::string g_case;

void fail(const std::string& message) {
    std::fprintf(stderr, "FAIL: %s: %s\n", g_case.c_str(), message.c_str());
    ++g_failures;
}

void check(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

void expect_u64(std::uint64_t got, std::uint64_t want, const std::string& label) {
    if (got != want) {
        char text[160];
        std::snprintf(text, sizeof(text), "%s is 0x%016llx, expected 0x%016llx", label.c_str(),
                      static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        fail(text);
    }
}

void expect_string(const std::string& got, const std::string& want, const std::string& label) {
    if (got != want) fail(label + " differs: got " + std::to_string(got.size()) + " bytes, expected " +
                          std::to_string(want.size()) + " bytes");
}

void expect_throws(const std::function<void()>& fn, const char* expected) {
    try {
        fn();
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != expected)
            fail(std::string("refusal is \"") + error.what() + "\", expected \"" + expected + "\"");
        return;
    } catch (...) {
        fail("threw a non-runtime_error");
        return;
    }
    fail(std::string("accepted input that must refuse \"") + expected + "\"");
}

// ---- byte helpers ----

void put32(std::string& out, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i)
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xffu));
}

void put64(std::string& out, std::uint64_t value) {
    for (unsigned i = 0; i < 8; ++i)
        out.push_back(static_cast<char>((value >> (8 * i)) & 0xffu));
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

std::string hex_name(std::uint64_t key, const char* extension) {
    char text[64];
    std::snprintf(text, sizeof(text), "req_%016llx.%s", static_cast<unsigned long long>(key), extension);
    return text;
}

void write_file(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

// One FNV-1a step, mirroring the hash_bytes loop in the source, for
// the container key, which the public API does not expose.
std::uint64_t fnv_step(std::uint64_t key, std::string_view bytes) {
    for (char c : bytes)
        key = (key ^ static_cast<unsigned char>(c)) * 1099511628211ull;
    return key;
}

std::uint64_t container_key(const std::string& root, const std::string& bytes) {
    std::uint64_t key = x2w::fnv1a_64("native-container-1");
    const std::uint64_t size = root.size();
    std::string size_bytes;
    put64(size_bytes, size);
    key = fnv_step(key, size_bytes);
    key = fnv_step(key, root);
    key = fnv_step(key, bytes);
    return key;
}

// A temporary directory, removed on destruction even when a case
// throws, so no case leaves files behind. Each instance gets a unique
// path (process id + steady-clock tick + a per-process counter) and is
// created atomically with create_directory, so parallel CTest runs
// never share -- or delete -- each other's fixtures. Setup never
// removes anything: only the destructor removes this instance's own
// directory.
std::uint64_t process_id() {
#ifdef _WIN32
    return static_cast<std::uint64_t>(_getpid());
#else
    return static_cast<std::uint64_t>(getpid());
#endif
}

struct TempDir {
    fs::path path;
    explicit TempDir(const char* name) {
        static std::atomic<std::uint64_t> counter{0};
        const fs::path base = fs::temp_directory_path();
        for (;;) {
            const std::uint64_t n = counter.fetch_add(1, std::memory_order_relaxed);
            char suffix[96];
            std::snprintf(suffix, sizeof(suffix), "%s_%llu_%llu_%llu", name,
                          static_cast<unsigned long long>(process_id()),
                          static_cast<unsigned long long>(
                              std::chrono::steady_clock::now().time_since_epoch().count()),
                          static_cast<unsigned long long>(n));
            const fs::path candidate = base / ("shader_compute_request_" + std::string(suffix));
            std::error_code ec;
            if (fs::create_directory(candidate, ec)) {
                path = candidate;
                return;
            }
            if (ec) throw std::runtime_error("could not create temporary directory");
            // Candidate already exists: retry with a fresh suffix.
        }
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
};

// 96-byte compute .desc: sa size at 16, sb size at 32, code size at
// 48, data size at 64.
std::string make_desc(std::uint64_t code, std::uint64_t data, std::uint64_t sa, std::uint64_t sb) {
    std::string desc(96, '\0');
    set64(desc, 16, sa);
    set64(desc, 32, sb);
    set64(desc, 48, code);
    set64(desc, 64, data);
    return desc;
}

std::string make_sa(std::uint8_t byte18) {
    std::string sa(28, '\0');
    sa[18] = static_cast<char>(byte18);
    return sa;
}

void write_graphics(const fs::path& dir, std::uint64_t key, const std::string& a, const std::string& b,
                    const std::string& root, const std::string& ia = "") {
    write_file(dir / hex_name(key, "a"), a);
    write_file(dir / hex_name(key, "b"), b);
    write_file(dir / hex_name(key, "root"), root);
    if (!ia.empty()) write_file(dir / hex_name(key, "ia"), ia);
}

void write_compute(const fs::path& dir, std::uint64_t key, const std::string& code, const std::string& data,
                   const std::string& root, const std::string& desc, const std::string& sa,
                   const std::string& sb) {
    write_file(dir / hex_name(key, "c67"), code);
    write_file(dir / hex_name(key, "data"), data);
    write_file(dir / hex_name(key, "root"), root);
    write_file(dir / hex_name(key, "desc"), desc);
    write_file(dir / hex_name(key, "sa"), sa);
    write_file(dir / hex_name(key, "sb"), sb);
}

// ---- fnv1a and request keys ----

bool fnv_and_keys() {
    expect_u64(x2w::fnv1a_64(""), 0x14650fb0739d0383ull, "fnv1a empty");
    expect_u64(x2w::fnv1a_64("a"), 0x44bd8ad473cd9906ull, "fnv1a a");
    expect_u64(x2w::fnv1a_64("hello"), 0x005a0d15131ec7a1ull, "fnv1a hello");
    check(x2w::fnv1a_64("a") == x2w::fnv1a_64("a"), "fnv1a is not deterministic");
    check(x2w::fnv1a_64("a") != x2w::fnv1a_64("b"), "fnv1a a equals fnv1a b");
    check(x2w::fnv1a_64(std::string_view("hello", 5)) == x2w::fnv1a_64("hello"),
          "fnv1a string_view differs");

    // Graphics: default revision x2w-startup-shader-29, pinned values.
    expect_u64(x2w::graphics_request_key("A", "B", "ROOT"), 0x68dd3dd5ec7937e1ull, "graphics base key");
    expect_u64(x2w::graphics_request_key("A", "B", "ROOT", "IA"), 0x681421e4cb1376dbull,
               "graphics key with .ia");
    expect_u64(x2w::graphics_request_key("A", "B", "ROOT", "", "", "x2w-startup-shader-28"),
               0xa8fae18eb3ea2786ull, "graphics revision-28 key");
    check(x2w::graphics_request_key("A", "B", "ROOT") !=
              x2w::graphics_request_key("A", "B", "ROOT", "", "", "x2w-startup-shader-28"),
          "graphics default key equals revision-28 key");
    check(x2w::graphics_request_key("A", "B", "ROOT") != x2w::graphics_request_key("X", "B", "ROOT"),
          "graphics key ignores a");
    check(x2w::graphics_request_key("A", "B", "ROOT") != x2w::graphics_request_key("A", "B", "ROO"),
          "graphics key ignores root");
    // No length prefix: "ab"+"c" hashes exactly like "a"+"bc".
    expect_u64(x2w::graphics_request_key("ab", "c", "R"), 0xb863c429258a6e34ull, "graphics ab+c key");
    expect_u64(x2w::graphics_request_key("a", "bc", "R"), 0xb863c429258a6e34ull, "graphics a+bc key");
    expect_u64(x2w::graphics_request_key("", "", ""), 0x2c7c0048e2be50daull, "graphics empty-parts key");

    // Compute: length-prefixed six parts, default x2w-startup-shader-29cs.
    const std::string desc = make_desc(8, 4, 28, 4);
    expect_u64(x2w::compute_request_key("CODE1234", "DATA", "ROOT", desc, make_sa(0), "SB12"),
               0xab2e2ac5e178f56full, "compute base key");
    expect_u64(x2w::compute_request_key("CODE1234", "DATA", "ROOT", desc, make_sa(0), "SB12",
                                        "x2w-startup-shader-28cs"),
               0x441791dd980c2b20ull, "compute revision-28cs key");
    check(x2w::compute_request_key("CODE1234", "DATA", "ROOT", desc, make_sa(0), "SB12") !=
              x2w::compute_request_key("CODE1234", "DATA", "ROOT", desc, make_sa(0), "SB12",
                                       "x2w-startup-shader-28cs"),
          "compute default key equals revision-28cs key");
    // The length prefix separates the parts: "ab"+"c" differs from "a"+"bc".
    expect_u64(x2w::compute_request_key("ab", "c", "R", "", "", ""), 0xe3497235e62c7fd6ull,
               "compute ab+c key");
    expect_u64(x2w::compute_request_key("a", "bc", "R", "", "", ""), 0xde551e26d6dbfad6ull,
               "compute a+bc key");
    check(x2w::compute_request_key("ab", "c", "R", "", "", "") !=
              x2w::compute_request_key("a", "bc", "R", "", "", ""),
          "compute key ignores the part boundary");
    check(x2w::compute_request_key("CODE1234", "DATA", "ROOT", desc, make_sa(0), "SB12") !=
              x2w::compute_request_key("DATA", "CODE1234", "ROOT", desc, make_sa(0), "SB12"),
          "compute key ignores part order");

    // Mesh: revision x2w-startup-mesh-57-5, length-prefixed parts.
    expect_u64(x2w::mesh57_request_key("CODE", "PS57", "ROOT"), 0x07e6b2fe8d1fb5a5ull, "mesh key");
    expect_u64(x2w::mesh57_request_key("", "", ""), 0x73813dabf7162a79ull, "mesh empty-parts key");
    check(x2w::mesh57_request_key("CODE", "PS57", "ROOT") !=
              x2w::mesh57_request_key("CODE", "PS58", "ROOT"),
          "mesh key ignores ps57");
    return true;
}

// ---- pixel input description ----

bool pixel_input_format_parse() {
    const std::uint64_t key = 0x0123456789abcdefull;
    expect_string(x2w::format_pixel_input_description(key, 0x000f, 0x00ff),
                  "psin1 0123456789abcdef ena=0x000f addr=0x00ff\n", "formatted pixel input");
    expect_string(x2w::format_pixel_input_description(key, 0, 0),
                  "psin1 0123456789abcdef ena=0x0000 addr=0x0000\n", "formatted zero masks");
    expect_string(x2w::format_pixel_input_description(key, 0xffff, 0xffff),
                  "psin1 0123456789abcdef ena=0xffff addr=0xffff\n", "formatted full masks");

    const auto parsed = x2w::parse_pixel_input_description(
        "psin1 0123456789abcdef ena=0x000f addr=0x00ff\n", key);
    check(parsed.ena == 0x000f, "parsed ena");
    check(parsed.addr == 0x00ff, "parsed addr");
    check(parsed.entry.size() == 13, "parsed entry size");
    check(parsed.entry.compare(0, 5, "psin1") == 0, "parsed entry prefix");
    check(get32(parsed.entry, 5) == 0x000f, "parsed entry ena word");
    check(get32(parsed.entry, 9) == 0x00ff, "parsed entry addr word");
    expect_string(parsed.canonical_text, "psin1 0123456789abcdef ena=0x000f addr=0x00ff\n",
                  "parsed canonical text");

    // No trailing newline, and addr before ena.
    const auto no_newline =
        x2w::parse_pixel_input_description("psin1 0123456789abcdef ena=0x000f addr=0x00ff", key);
    check(no_newline.ena == 0x000f && no_newline.addr == 0x00ff, "no-newline parse");
    const auto swapped =
        x2w::parse_pixel_input_description("psin1 0123456789abcdef addr=0x00ff ena=0x000f\n", key);
    check(swapped.ena == 0x000f && swapped.addr == 0x00ff, "swapped-field parse");
    check(swapped.entry == parsed.entry, "swapped-field entry differs");
    const auto zero = x2w::parse_pixel_input_description(
        "psin1 0123456789abcdef ena=0x0000 addr=0x0000\n", key);
    check(zero.ena == 0 && zero.addr == 0, "zero-mask parse");

    const std::string good = "psin1 0123456789abcdef ena=0x000f addr=0x00ff\n";
    expect_throws([&] { (void)x2w::parse_pixel_input_description("", key); },
                  "invalid pixel input description");
    expect_throws([&] { (void)x2w::parse_pixel_input_description("psin1 0123\n", key); },
                  "invalid pixel input description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin2 0123456789abcdef ena=0x000f addr=0x00ff\n", key);
        },
        "invalid pixel input description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789ABCDEF ena=0x000f addr=0x00ff\n", key);
        },
        "invalid pixel input description");
    expect_throws([&] { (void)x2w::parse_pixel_input_description(good, key + 1); },
                  "pixel input description names another pipeline");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description("psin1 0123456789abcdef addr=0x00ff\n", key);
        },
        "pixel input enable mask missing from the stream description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description("psin1 0123456789abcdef ena=0x000f\n", key);
        },
        "pixel input address mask missing from the stream description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x0003 addr=0x0002\n", key);
        },
        "contradictory pixel input enable/address masks");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x0001 addr=0x0002\n", key);
        },
        "contradictory pixel input enable/address masks");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x000f ena=0x0001 addr=0x00ff\n", key);
        },
        "invalid pixel input description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x000f foo=0x0001\n", key);
        },
        "invalid pixel input description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x10000 addr=0x00ff\n", key);
        },
        "invalid pixel input description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x000F addr=0x00ff\n", key);
        },
        "invalid pixel input description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x000f addr=0x00ff ena=0x0001\n", key);
        },
        "invalid pixel input description");
    expect_throws([&] { (void)x2w::parse_pixel_input_description(good + "\n", key); },
                  "invalid pixel input description");
    expect_throws(
        [&] {
            (void)x2w::parse_pixel_input_description(
                "psin1 0123456789abcdef ena=0x000f addr=0x00ff\r\n", key);
        },
        "invalid pixel input description");
    return true;
}

// ---- RTV variant text ----

bool rtv_variant() {
    expect_string(x2w::format_rtv_variant_text(123, {29, 87, 4294967295u}),
                  "rtv1 123 29 87 4294967295", "formatted RTV variant");
    expect_string(x2w::format_rtv_variant_text(7, {5}), "rtv1 7 5", "formatted single-format RTV");
    expect_string(x2w::format_rtv_variant_text(7, {}), "rtv1 7", "formatted zero-format RTV");

    const std::string text = "rtv1 123 29 87 4294967295";
    const auto parsed = x2w::parse_rtv_variant_text(text, x2w::fnv1a_64(text));
    check(parsed.base_key == 123, "RTV base key");
    check(parsed.formats == std::vector<unsigned>({29, 87, 4294967295u}), "RTV formats");
    const std::string one = "rtv1 7 5";
    const auto one_parsed = x2w::parse_rtv_variant_text(one, x2w::fnv1a_64(one));
    check(one_parsed.base_key == 7 && one_parsed.formats == std::vector<unsigned>({5}),
          "single-format RTV parse");
    const std::string eight = "rtv1 7 1 2 3 4 5 6 7 8";
    const auto eight_parsed = x2w::parse_rtv_variant_text(eight, x2w::fnv1a_64(eight));
    check(eight_parsed.formats == std::vector<unsigned>({1, 2, 3, 4, 5, 6, 7, 8}),
          "eight-format RTV parse");
    const std::string max_base = "rtv1 18446744073709551615 1";
    const auto max_parsed = x2w::parse_rtv_variant_text(max_base, x2w::fnv1a_64(max_base));
    check(max_parsed.base_key == 0xffffffffffffffffull, "max base key RTV parse");

    expect_throws([&] { (void)x2w::parse_rtv_variant_text(text, x2w::fnv1a_64(text) + 1); },
                  "invalid RTV variant request");
    expect_throws([&] { (void)x2w::parse_rtv_variant_text("", 0); }, "invalid RTV variant request");
    expect_throws([&] { (void)x2w::parse_rtv_variant_text("rtv2 123 1", x2w::fnv1a_64("rtv2 123 1")); },
                  "invalid RTV variant request");
    expect_throws([&] { (void)x2w::parse_rtv_variant_text("rtv1 123 abc", x2w::fnv1a_64("rtv1 123 abc")); },
                  "invalid RTV variant request");
    expect_throws([&] { (void)x2w::parse_rtv_variant_text("rtv1 123", x2w::fnv1a_64("rtv1 123")); },
                  "invalid RTV variant request");
    expect_throws(
        [&] {
            (void)x2w::parse_rtv_variant_text("rtv1 1 1 2 3 4 5 6 7 8 9",
                                              x2w::fnv1a_64("rtv1 1 1 2 3 4 5 6 7 8 9"));
        },
        "invalid RTV variant request");
    const std::string overlong = "rtv1 " + std::string(252, '1');
    check(overlong.size() > 256, "overlong RTV fixture is not over 256 bytes");
    expect_throws([&] { (void)x2w::parse_rtv_variant_text(overlong, 0); },
                  "invalid RTV variant request");
    const std::string first_token = "rtv1 123456789012345678901 1";
    expect_throws([&] { (void)x2w::parse_rtv_variant_text(first_token, x2w::fnv1a_64(first_token)); },
                  "invalid RTV variant request");
    const std::string second_token = "rtv1 123 12345678901";
    expect_throws(
        [&] { (void)x2w::parse_rtv_variant_text(second_token, x2w::fnv1a_64(second_token)); },
        "invalid RTV variant request");
    const std::string too_big = "rtv1 123 4294967296";
    expect_throws([&] { (void)x2w::parse_rtv_variant_text(too_big, x2w::fnv1a_64(too_big)); },
                  "invalid RTV variant values");
    return true;
}

// ---- read_pixel_input_description ----

bool read_pixel_input() {
    TempDir dir("read_pixel_input");
    const std::uint64_t key = 0x0123456789abcdefull;
    const fs::path marker = dir.path / hex_name(key, "a");

    check(x2w::read_pixel_input_description(marker).empty(), "absent pixel input is not empty");

    const std::string text = x2w::format_pixel_input_description(key, 0x000f, 0x00ff);
    write_file(dir.path / hex_name(key, "psin"), text);
    expect_string(x2w::read_pixel_input_description(marker), text, "psin description");

    write_file(dir.path / hex_name(key, "psin"), std::string(129, 'x'));
    expect_throws([&] { (void)x2w::read_pixel_input_description(marker); },
                  "invalid pixel input description");
    write_file(dir.path / hex_name(key, "psin"), "junk");
    expect_throws([&] { (void)x2w::read_pixel_input_description(marker); },
                  "invalid pixel input description");
    write_file(dir.path / hex_name(key, "psin"),
               x2w::format_pixel_input_description(key + 1, 0x000f, 0x00ff));
    expect_throws([&] { (void)x2w::read_pixel_input_description(marker); },
                  "pixel input description names another pipeline");

    fs::remove(dir.path / hex_name(key, "psin"));
    std::string ps57("PSI1", 4);
    ps57.append("\x01\x02\x03\x04\x05\x06\x07\x08", 8);
    write_file(dir.path / hex_name(key, "ps57in"), ps57);
    expect_string(x2w::read_pixel_input_description(marker), ps57, "ps57in description");

    write_file(dir.path / hex_name(key, "psin"), text);
    expect_throws([&] { (void)x2w::read_pixel_input_description(marker); },
                  "conflicting stream and slot-57 pixel entry records");

    fs::remove(dir.path / hex_name(key, "psin"));
    std::string bad57("XXXX", 4);
    bad57.append(8, '\0');
    write_file(dir.path / hex_name(key, "ps57in"), bad57);
    expect_throws([&] { (void)x2w::read_pixel_input_description(marker); },
                  "invalid slot-57 pixel entry record");
    write_file(dir.path / hex_name(key, "ps57in"), std::string("PSI1\x01\x02\x03\x04", 8));
    expect_throws([&] { (void)x2w::read_pixel_input_description(marker); },
                  "invalid slot-57 pixel entry record");

    expect_throws([&] { (void)x2w::read_pixel_input_description(dir.path / "req_0123456789abcdef.b"); },
                  "expected req_<16 hex digits>.a");
    expect_throws([&] { (void)x2w::read_pixel_input_description(dir.path / "req_123.a"); },
                  "expected req_<16 hex digits>.a");
    expect_throws(
        [&] { (void)x2w::read_pixel_input_description(dir.path / "req_0123456789abcdeZ.a"); },
        "invalid graphics request key");
    return true;
}

// ---- read_graphics_request ----

bool read_graphics() {
    TempDir dir("read_graphics");
    const std::uint64_t base_key = 0x68dd3dd5ec7937e1ull;
    write_graphics(dir.path, base_key, "A", "B", "ROOT");
    const auto base = x2w::read_graphics_request(dir.path / hex_name(base_key, "a"));
    check(base.key == base_key, "base graphics key");
    expect_string(base.a, "A", "base graphics a");
    expect_string(base.b, "B", "base graphics b");
    expect_string(base.root, "ROOT", "base graphics root");
    check(base.input_layout.empty(), "base graphics input layout is not empty");
    check(base.pixel_entry.empty(), "base graphics pixel entry is not empty");
    check(base.pixel_input_description.empty(), "base graphics pixel description is not empty");
    check(base.rtv_request.empty() && base.rtv_formats.empty(), "base graphics RTV is not empty");

    const std::uint64_t ia_key = 0x681421e4cb1376dbull;
    write_graphics(dir.path, ia_key, "A", "B", "ROOT", "IA");
    const auto with_ia = x2w::read_graphics_request(dir.path / hex_name(ia_key, "a"));
    expect_string(with_ia.input_layout, "IA", "graphics input layout");

    std::string entry("psin1", 5);
    put32(entry, 0x000f);
    put32(entry, 0x00ff);
    const std::uint64_t psin_key = x2w::graphics_request_key("A", "B", "ROOT", "", entry);
    write_graphics(dir.path, psin_key, "A", "B", "ROOT");
    const std::string psin_text = x2w::format_pixel_input_description(psin_key, 0x000f, 0x00ff);
    write_file(dir.path / hex_name(psin_key, "psin"), psin_text);
    const auto with_psin = x2w::read_graphics_request(dir.path / hex_name(psin_key, "a"));
    expect_string(with_psin.pixel_entry, entry, "graphics psin entry");
    expect_string(with_psin.pixel_input_description, psin_text, "graphics psin description");

    std::string entry57("PSI1", 4);
    entry57.append("\x01\x02\x03\x04\x05\x06\x07\x08", 8);
    const std::uint64_t ps57_key = x2w::graphics_request_key("A", "B", "ROOT", "", entry57);
    write_graphics(dir.path, ps57_key, "A", "B", "ROOT");
    write_file(dir.path / hex_name(ps57_key, "ps57in"), entry57);
    const auto with_ps57 = x2w::read_graphics_request(dir.path / hex_name(ps57_key, "a"));
    expect_string(with_ps57.pixel_entry, entry57, "graphics ps57in entry");
    expect_string(with_ps57.pixel_input_description, entry57, "graphics ps57in description");

    const std::uint64_t key28 = 0xa8fae18eb3ea2786ull;
    write_graphics(dir.path, key28, "A", "B", "ROOT");
    const auto rev28 = x2w::read_graphics_request(dir.path / hex_name(key28, "a"));
    check(rev28.key == key28, "revision-28 graphics key");

    const std::uint64_t wrong_key = base_key + 1;
    write_graphics(dir.path, wrong_key, "A", "B", "ROOT");
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / hex_name(wrong_key, "a")); },
                  "graphics request key mismatch or missing root");

    write_graphics(dir.path, psin_key, "X", "B", "ROOT");
    write_file(dir.path / hex_name(psin_key, "psin"), psin_text);
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / hex_name(psin_key, "a")); },
                  "stale pixel input description: graphics request key mismatch");

    const std::uint64_t empty_root_key = x2w::graphics_request_key("A", "B", "");
    write_graphics(dir.path, empty_root_key, "A", "B", "");
    expect_throws(
        [&] { (void)x2w::read_graphics_request(dir.path / hex_name(empty_root_key, "a")); },
        "graphics request key mismatch or missing root");

    expect_throws(
        [&] { (void)x2w::read_graphics_request(dir.path / "req_0123456789abcdef.a"); },
        "missing or oversized .a");
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / "req_0123456789abcdef.b"); },
                  "expected req_<16 hex digits>.a");
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / "req_0123456789abcdeZ.a"); },
                  "invalid graphics request key");
    return true;
}

// ---- read_graphics_request, RTV variant ----

bool read_graphics_rtv() {
    TempDir dir("read_graphics_rtv");
    const std::uint64_t base_key = 0x68dd3dd5ec7937e1ull;
    write_graphics(dir.path, base_key, "A", "B", "ROOT");
    const std::string text = x2w::format_rtv_variant_text(base_key, {29, 87});
    const std::uint64_t variant_key = x2w::fnv1a_64(text);
    write_file(dir.path / hex_name(variant_key, "rtv"), text);
    const auto variant = x2w::read_graphics_request(dir.path / hex_name(variant_key, "rtv"));
    check(variant.key == variant_key, "RTV variant key");
    expect_string(variant.a, "A", "RTV variant a");
    expect_string(variant.b, "B", "RTV variant b");
    expect_string(variant.root, "ROOT", "RTV variant root");
    expect_string(variant.rtv_request, text, "RTV variant request text");
    check(variant.rtv_formats == std::vector<unsigned>({29, 87}), "RTV variant formats");

    const std::string missing_text = x2w::format_rtv_variant_text(0x1111111111111111ull, {1});
    const std::uint64_t missing_key = x2w::fnv1a_64(missing_text);
    write_file(dir.path / hex_name(missing_key, "rtv"), missing_text);
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / hex_name(missing_key, "rtv")); },
                  "RTV variant source: missing or oversized .a");

    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / "req_123.rtv"); },
                  "expected req_<16 hex digits>.rtv");
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / "req_0123456789abcdeZ.rtv"); },
                  "invalid RTV variant request key");
    const std::uint64_t absent_key = x2w::fnv1a_64("rtv1 1 1");
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / hex_name(absent_key, "rtv")); },
                  "invalid RTV variant request");
    const std::uint64_t junk_key = x2w::fnv1a_64("junk");
    write_file(dir.path / hex_name(junk_key, "rtv"), "junk");
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / hex_name(junk_key, "rtv")); },
                  "invalid RTV variant request");

    write_file(dir.path / hex_name(base_key, "a"), "X");
    expect_throws([&] { (void)x2w::read_graphics_request(dir.path / hex_name(variant_key, "rtv")); },
                  "RTV variant source: graphics request key mismatch or missing root");
    return true;
}

// ---- read_compute_request ----

bool read_compute() {
    TempDir dir("read_compute");
    const std::string code = "CODE1234", data = "DATA", root = "ROOT", sb = "SB12";
    const std::string desc = make_desc(8, 4, 28, 4);
    const std::string sa = make_sa(0x10);
    const std::uint64_t key = 0xa8770504ec549e9full;
    write_compute(dir.path, key, code, data, root, desc, sa, sb);
    const auto request = x2w::read_compute_request(dir.path / hex_name(key, "c67"));
    check(request.key == key, "compute key");
    expect_string(request.code, code, "compute code");
    expect_string(request.data, data, "compute data");
    expect_string(request.root, root, "compute root");
    expect_string(request.description, desc, "compute description");
    expect_string(request.sa, sa, "compute sa");
    expect_string(request.sb, sb, "compute sb");
    check(request.wave32, "compute wave32 is clear");

    const std::string sa64 = make_sa(0);
    const std::uint64_t key64 =
        x2w::compute_request_key(code, data, root, desc, sa64, sb);
    write_compute(dir.path, key64, code, data, root, desc, sa64, sb);
    check(!x2w::read_compute_request(dir.path / hex_name(key64, "c67")).wave32,
          "compute wave64 is wave32");

    const std::uint64_t key28 = 0xedb43bc7329de070ull;
    write_compute(dir.path, key28, code, data, root, desc, sa, sb);
    check(x2w::read_compute_request(dir.path / hex_name(key28, "c67")).key == key28,
          "revision-28cs compute key");

    const std::uint64_t wrong_key = key + 1;
    write_compute(dir.path, wrong_key, code, data, root, desc, sa, sb);
    expect_throws([&] { (void)x2w::read_compute_request(dir.path / hex_name(wrong_key, "c67")); },
                  "compute request key mismatch");

    write_compute(dir.path, key, code, data, root, make_desc(7, 4, 28, 4), sa, sb);
    expect_throws([&] { (void)x2w::read_compute_request(dir.path / hex_name(key, "c67")); },
                  "inconsistent compute request");

    write_compute(dir.path, key, code, data, root, desc, sa, sb);
    fs::remove(dir.path / hex_name(key, "data"));
    expect_throws([&] { (void)x2w::read_compute_request(dir.path / hex_name(key, "c67")); },
                  "missing or oversized .data");

    write_compute(dir.path, key, code, data, root, desc, sa, sb);
    write_file(dir.path / hex_name(key, "desc"), std::string(97, '\0'));
    expect_throws([&] { (void)x2w::read_compute_request(dir.path / hex_name(key, "c67")); },
                  "missing or oversized .desc");

    write_file(dir.path / hex_name(key, "desc"), std::string(50, '\0'));
    expect_throws([&] { (void)x2w::read_compute_request(dir.path / hex_name(key, "c67")); },
                  "inconsistent compute request");

    expect_throws([&] { (void)x2w::read_compute_request(dir.path / "req_0123456789abcdef.c66"); },
                  "expected req_<16 hex digits>.c67");
    expect_throws([&] { (void)x2w::read_compute_request(dir.path / "req_0123456789abcdeZ.c67"); },
                  "invalid request key");

    const std::string sa27(27, '\0');
    const std::string desc27 = make_desc(8, 4, 27, 4);
    const std::uint64_t key27 = x2w::compute_request_key(code, data, root, desc27, sa27, sb);
    write_compute(dir.path, key27, code, data, root, desc27, sa27, sb);
    expect_throws([&] { (void)x2w::read_compute_request(dir.path / hex_name(key27, "c67")); },
                  "compute state block A is not 28 bytes");
    return true;
}

// ---- validate_compute_request_shape ----

bool validate_compute_shape() {
    auto make_request = [](const std::string& code, const std::string& data, const std::string& root,
                           const std::string& desc, const std::string& sa, const std::string& sb) {
        x2w::ComputeRequest request;
        request.code = code;
        request.data = data;
        request.root = root;
        request.description = desc;
        request.sa = sa;
        request.sb = sb;
        return request;
    };
    auto expect_validate_throws = [](const x2w::ComputeRequest& request, const char* expected) {
        expect_throws([&] { x2w::validate_compute_request_shape(request); }, expected);
    };
    const std::string desc = make_desc(8, 4, 28, 4);
    try {
        x2w::validate_compute_request_shape(
            make_request("CODE1234", "DATA", "ROOT", desc, make_sa(0x10), "SB12"));
    } catch (const std::exception& error) {
        fail(std::string("valid shape threw: ") + error.what());
    }

    expect_validate_throws(make_request("CODE1234", "DATA", "ROOT", make_desc(8, 4, 27, 4),
                                        std::string(27, '\0'), "SB12"),
                           "compute state block A is not 28 bytes");
    expect_validate_throws(make_request("CODE1234", "DATA", "ROOT", make_desc(8, 4, 29, 4),
                                        std::string(29, '\0'), "SB12"),
                           "compute state block A is not 28 bytes");
    expect_validate_throws(make_request("CODE12", "DATA", "ROOT", make_desc(6, 4, 28, 4),
                                        make_sa(0), "SB12"),
                           "inconsistent compute request");
    expect_validate_throws(make_request("", "DATA", "ROOT", make_desc(0, 4, 28, 4), make_sa(0),
                                        "SB12"),
                           "inconsistent compute request");
    expect_validate_throws(make_request("CODE1234", "", "ROOT", make_desc(8, 0, 28, 4), make_sa(0),
                                        "SB12"),
                           "inconsistent compute request");
    expect_validate_throws(make_request("CODE1234", "DATA", "", make_desc(8, 4, 28, 4), make_sa(0),
                                        "SB12"),
                           "inconsistent compute request");
    expect_validate_throws(make_request("CODE", "DATA", "ROOT", desc, make_sa(0), "SB12"),
                           "inconsistent compute request");
    expect_validate_throws(make_request("CODE1234", "DATA", "ROOT", std::string(50, '\0'),
                                        make_sa(0), "SB12"),
                           "inconsistent compute request");
    expect_validate_throws(make_request("CODE1234", "DATA", "ROOT", make_desc(8, 4, 4097, 4),
                                        std::string(4097, '\0'), "SB12"),
                           "inconsistent compute request");
    expect_validate_throws(make_request(std::string((1u << 20) + 4, '\0'), "DATA", "ROOT",
                                        make_desc((1u << 20) + 4, 4, 28, 4), make_sa(0), "SB12"),
                           "inconsistent compute request");
    return true;
}

// ---- compute_request_wave32 ----

bool compute_wave32() {
    check(x2w::compute_request_wave32(""), "empty state is not wave32");
    check(x2w::compute_request_wave32(std::string(27, '\0')), "27-byte state is not wave32");
    check(x2w::compute_request_wave32(std::string(29, '\0')), "29-byte state is not wave32");
    check(x2w::compute_request_wave32(make_sa(0x10)), "byte18 0x10 is not wave32");
    check(!x2w::compute_request_wave32(make_sa(0x00)), "byte18 0x00 is wave32");
    check(!x2w::compute_request_wave32(make_sa(0x20)), "byte18 0x20 is wave32");
    check(x2w::compute_request_wave32(make_sa(0x30)), "byte18 0x30 is not wave32");
    check(x2w::compute_request_wave32(make_sa(0x1f)), "byte18 0x1f is not wave32");
    check(!x2w::compute_request_wave32(make_sa(0x0f)), "byte18 0x0f is wave32");
    std::string other_byte(28, '\0');
    other_byte[17] = static_cast<char>(0x10);
    check(!x2w::compute_request_wave32(other_byte), "byte17 0x10 is wave32");
    return true;
}

// ---- read_shader_container_bytes / read_compute_container ----

bool read_container() {
    TempDir dir("read_container");
    const std::string bytes(32, 'X');
    write_file(dir.path / "shader.bin", bytes);
    expect_string(x2w::read_shader_container_bytes(dir.path / "shader.bin"), bytes,
                  "raw container bytes");
    const auto raw = x2w::read_compute_container(dir.path / "shader.bin");
    expect_string(raw.bytes, bytes, "raw container bytes via container reader");
    check(raw.root.empty(), "raw container root is not empty");

    write_file(dir.path / "short.bin", std::string(31, 'X'));
    expect_throws([&] { (void)x2w::read_shader_container_bytes(dir.path / "short.bin"); },
                  "missing or oversized shader container");
    expect_throws([&] { (void)x2w::read_compute_container(dir.path / "short.bin"); },
                  "missing or oversized shader container");
    expect_throws([&] { (void)x2w::read_shader_container_bytes(dir.path / "nope.bin"); },
                  "missing or oversized shader container");

    const std::string root = "ROOT";
    const std::uint64_t key = container_key(root, bytes);
    expect_u64(key, 0x89c8a333c8a41b38ull, "container key");
    write_file(dir.path / hex_name(key, "cdx"), bytes);
    write_file(dir.path / hex_name(key, "root"), root);
    const auto container = x2w::read_compute_container(dir.path / hex_name(key, "cdx"));
    expect_string(container.bytes, bytes, "container bytes");
    expect_string(container.root, root, "container root");

    write_file(dir.path / "req_123.cdx", bytes);
    expect_throws([&] { (void)x2w::read_compute_container(dir.path / "req_123.cdx"); },
                  "invalid container request filename");
    write_file(dir.path / hex_name(key, "bin"), bytes);
    expect_throws([&] { (void)x2w::read_compute_container(dir.path / hex_name(key, "bin")); },
                  "invalid container request filename");
    write_file(dir.path / "req_0123456789abcdeZ.cdx", bytes);
    expect_throws([&] { (void)x2w::read_compute_container(dir.path / "req_0123456789abcdeZ.cdx"); },
                  "invalid container request key");

    const std::uint64_t wrong_key = key + 1;
    write_file(dir.path / hex_name(wrong_key, "cdx"), bytes);
    write_file(dir.path / hex_name(wrong_key, "root"), root);
    expect_throws([&] { (void)x2w::read_compute_container(dir.path / hex_name(wrong_key, "cdx")); },
                  "container request key mismatch");

    const std::uint64_t empty_root_key = container_key("", bytes);
    write_file(dir.path / hex_name(empty_root_key, "cdx"), bytes);
    write_file(dir.path / hex_name(empty_root_key, "root"), "");
    expect_throws(
        [&] { (void)x2w::read_compute_container(dir.path / hex_name(empty_root_key, "cdx")); },
        "container request key mismatch");

    fs::remove(dir.path / hex_name(key, "root"));
    expect_throws([&] { (void)x2w::read_compute_container(dir.path / hex_name(key, "cdx")); },
                  "missing or oversized .root");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"fnv_and_keys", fnv_and_keys},
    {"pixel_input_format_parse", pixel_input_format_parse},
    {"rtv_variant", rtv_variant},
    {"read_pixel_input", read_pixel_input},
    {"read_graphics", read_graphics},
    {"read_graphics_rtv", read_graphics_rtv},
    {"read_compute", read_compute},
    {"validate_compute_shape", validate_compute_shape},
    {"compute_wave32", compute_wave32},
    {"read_container", read_container},
};

}  // namespace

int main(int argc, char** argv) {
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: shader_compute_request_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        g_case = c.name;
        const int before = g_failures;
        // A case that throws unexpectedly (for example a mutation that
        // breaks a valid path) is a failure of that case, not an abort
        // of the whole run: report it and let the TempDir guards in the
        // case clean up while the stack unwinds.
        try {
            c.run();
        } catch (const std::exception& error) {
            fail(std::string("threw unexpectedly: ") + error.what());
        } catch (...) {
            fail("threw a non-standard exception");
        }
        ++ran;
        if (g_failures == before) std::printf("PASS: shader_compute_request %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: shader_compute_request: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: shader_compute_request: %d/%d cases passed\n", ran, ran);
    return 0;
}
