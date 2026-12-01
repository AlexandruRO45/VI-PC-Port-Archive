// Portable C++17 unit, malformed-PE boundary, and header-mutation
// tests for x2w_runtime_patch (src/startup_stubs/runtime_gpa_patch.h,
// Refs #1149).
//
// The header lists which PE imports the gaming-runtime proxy notices:
// GetProcAddress from any module, QueryApiImpl only from
// xgameruntime.dll, on the regular import table and (flagged
// delay_import) on the delay-import table, with ordinal thunks
// ignored. It needs no device, no loader and no title data: every
// case below is pure string and range arithmetic over synthetic
// PE32+ byte buffers built directly in std::vector<unsigned char>,
// so it compiles and runs with any C++17 compiler. The buffers are
// written byte by byte (no reinterpret_cast of image data), and the
// packed header structs are only checked for size and offset.
//
// Usage: runtime_gpa_patch_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero,
// so a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/runtime_gpa_patch.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace patch = x2w_runtime_patch;

namespace {

int g_failures = 0;

// Synthetic PE32+ layout (image size 0x800). Import descriptors live
// at 0x200 (up to four slots, terminator included); thunk tables and
// strings start at 0x280, so a descriptor slot never overlaps a table
// it points at. Delay descriptors live at 0x400.
static constexpr std::size_t kImageSize = 0x800;
static constexpr std::uint32_t kNtRva = 0x80;
static constexpr std::uint32_t kImportDirRva = 0x200;
static constexpr std::uint32_t kDelayDirRva = 0x400;
static constexpr std::uint32_t kDesc0Oft = 0x280;
static constexpr std::uint32_t kDesc0Iat = 0x2B0;
static constexpr std::uint32_t kDesc0Name = 0x2E0;
static constexpr std::uint32_t kHintGpa = 0x300;
static constexpr std::uint32_t kHintQuery = 0x320;
static constexpr std::uint32_t kHintOther = 0x340;
static constexpr std::uint32_t kDesc1Oft = 0x360;
static constexpr std::uint32_t kDesc1Iat = 0x380;
static constexpr std::uint32_t kDesc1Name = 0x3A0;
static constexpr std::uint32_t kHintKernelQuery = 0x3C0;
static constexpr std::uint32_t kHintKernelGpa = 0x3E0;
static constexpr std::uint32_t kDelayName = 0x480;
static constexpr std::uint32_t kDelayOft = 0x4A0;
static constexpr std::uint32_t kDelayIat = 0x4C0;
static constexpr std::uint32_t kHintDelayQuery = 0x4E0;
static constexpr std::uint32_t kHintDelayGpa = 0x500;
static constexpr std::uint32_t kUnterminatedHint = 0x7F0;
static constexpr std::uint64_t kOrdinalBit = 0x8000000000000000ull;

static_assert(sizeof(patch::DosStub) == 64, "DosStub must stay 64 bytes");
static_assert(offsetof(patch::DosStub, e_lfanew) == 60, "DosStub::e_lfanew must stay at offset 60");
static_assert(sizeof(patch::DataDir) == 8, "DataDir must stay 8 bytes");
static_assert(sizeof(patch::ImportDesc) == 20, "ImportDesc must stay 20 bytes");
static_assert(sizeof(patch::DelayDesc) == 32, "DelayDesc must stay 32 bytes");
static_assert(sizeof(patch::Thunk64) == 8, "Thunk64 must stay 8 bytes");

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_hits(const char* name, int got, int expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %d hit(s), expected %d\n", name, what, got, expected);
        ++g_failures;
    }
}

// Little-endian byte writes into the synthetic image.
void put_u16(std::vector<unsigned char>& image, std::size_t at, std::uint16_t value)
{
    image[at] = static_cast<unsigned char>(value & 0xffu);
    image[at + 1] = static_cast<unsigned char>((value >> 8) & 0xffu);
}

void put_u32(std::vector<unsigned char>& image, std::size_t at, std::uint32_t value)
{
    for (int i = 0; i < 4; ++i)
        image[at + static_cast<std::size_t>(i)] =
            static_cast<unsigned char>((value >> (8 * i)) & 0xffu);
}

void put_u64(std::vector<unsigned char>& image, std::size_t at, std::uint64_t value)
{
    for (int i = 0; i < 8; ++i)
        image[at + static_cast<std::size_t>(i)] =
            static_cast<unsigned char>((value >> (8 * i)) & 0xffu);
}

void put_i32(std::vector<unsigned char>& image, std::size_t at, std::int32_t value)
{
    put_u32(image, at, static_cast<std::uint32_t>(value));
}

void put_str(std::vector<unsigned char>& image, std::size_t at, const char* text)
{
    const std::size_t len = std::strlen(text);
    std::memcpy(image.data() + at, text, len + 1);
}

void put_hint(std::vector<unsigned char>& image, std::size_t at, const char* name)
{
    put_u16(image, at, 0);
    put_str(image, at + 2, name);
}

void put_thunk(std::vector<unsigned char>& image, std::size_t at, std::uint64_t value)
{
    put_u64(image, at, value);
}

void put_import_desc(std::vector<unsigned char>& image, std::size_t at, std::uint32_t oft,
                     std::uint32_t first_thunk, std::uint32_t name)
{
    put_u32(image, at, oft);
    put_u32(image, at + 4, 0);  // time_date_stamp
    put_u32(image, at + 8, 0);  // forwarder_chain
    put_u32(image, at + 12, name);
    put_u32(image, at + 16, first_thunk);
}

void put_delay_desc(std::vector<unsigned char>& image, std::size_t at, std::uint32_t dll_name,
                    std::uint32_t first_thunk, std::uint32_t original_first_thunk)
{
    put_u32(image, at, 0);  // attributes
    put_u32(image, at + 4, dll_name);
    put_u32(image, at + 8, 0);  // module_handle
    put_u32(image, at + 12, first_thunk);
    put_u32(image, at + 16, original_first_thunk);
    put_u32(image, at + 20, 0);  // bound_iat
    put_u32(image, at + 24, 0);  // unload_iat
    put_u32(image, at + 28, 0);  // time_date_stamp
}

// Canonical valid image: xgameruntime.dll imports GetProcAddress,
// QueryApiImpl, an ordinal aliasing the GetProcAddress hint, and a
// second GetProcAddress; kernel32.dll imports QueryApiImpl (rejected)
// and GetProcAddress; the delay table imports QueryApiImpl and
// GetProcAddress from xgameruntime.dll. Expected visit_imports hits:
// 3 + 1 + 2 = 6. sparse_descriptor inserts a descriptor with a null
// name (but live thunk tables) between the two real descriptors:
// the walk must skip it without counting its thunks. unterminated_hint
// points the second xgameruntime thunk at a hint string with no NUL
// before the end of the image: the walk must skip it and still visit
// the named thunks after it.
std::vector<unsigned char> build_pe(bool include_delay, bool sparse_descriptor, bool unterminated_hint)
{
    std::vector<unsigned char> image(kImageSize, 0);
    put_u16(image, 0, 0x5A4D);
    put_i32(image, 0x3C, static_cast<std::int32_t>(kNtRva));
    put_u32(image, kNtRva, 0x00004550);
    put_u16(image, kNtRva + 24, 0x20B);
    const std::size_t dirs = kNtRva + 24 + 112;
    put_u32(image, dirs + 1 * 8, kImportDirRva);
    put_u32(image, dirs + 1 * 8 + 4, 4 * sizeof(patch::ImportDesc));
    if (include_delay) {
        put_u32(image, dirs + 13 * 8, kDelayDirRva);
        put_u32(image, dirs + 13 * 8 + 4, 2 * sizeof(patch::DelayDesc));
    }

    put_import_desc(image, kImportDirRva, kDesc0Oft, kDesc0Iat, kDesc0Name);
    if (sparse_descriptor) {
        put_import_desc(image, kImportDirRva + sizeof(patch::ImportDesc), kDesc0Oft, kDesc0Iat, 0);
        put_import_desc(image, kImportDirRva + 2 * sizeof(patch::ImportDesc), kDesc1Oft, kDesc1Iat,
                        kDesc1Name);
    } else {
        put_import_desc(image, kImportDirRva + sizeof(patch::ImportDesc), kDesc1Oft, kDesc1Iat,
                        kDesc1Name);
    }

    put_str(image, kDesc0Name, "xgameruntime.dll");
    put_str(image, kDesc1Name, "kernel32.dll");
    put_hint(image, kHintGpa, "GetProcAddress");
    put_hint(image, kHintQuery, "QueryApiImpl");
    put_hint(image, kHintOther, "SomethingElse");
    put_thunk(image, kDesc0Oft, kHintGpa);
    put_thunk(image, kDesc0Oft + 8, unterminated_hint ? kUnterminatedHint : kHintQuery);
    put_thunk(image, kDesc0Oft + 16, kOrdinalBit | kHintGpa);
    put_thunk(image, kDesc0Oft + 24, kHintGpa);
    put_thunk(image, kDesc0Oft + 32, 0);
    for (int i = 0; i < 5; ++i)
        put_thunk(image, kDesc0Iat + static_cast<std::size_t>(i) * 8, 0x1000u + static_cast<unsigned>(i));
    if (unterminated_hint) {
        // Two hint bytes, then "GetProcAddress" filling the image to
        // its last byte with no NUL anywhere after it.
        put_u16(image, kUnterminatedHint, 0);
        std::memcpy(image.data() + kUnterminatedHint + 2, "GetProcAddress", 14);
    }

    put_hint(image, kHintKernelQuery, "QueryApiImpl");
    put_hint(image, kHintKernelGpa, "GetProcAddress");
    put_thunk(image, kDesc1Oft, kHintKernelQuery);
    put_thunk(image, kDesc1Oft + 8, kHintKernelGpa);
    put_thunk(image, kDesc1Oft + 16, 0);
    for (int i = 0; i < 3; ++i)
        put_thunk(image, kDesc1Iat + static_cast<std::size_t>(i) * 8, 0x2000u + static_cast<unsigned>(i));

    if (include_delay) {
        put_delay_desc(image, kDelayDirRva, kDelayName, kDelayIat, kDelayOft);
        put_str(image, kDelayName, "xgameruntime.dll");
        put_hint(image, kHintDelayQuery, "QueryApiImpl");
        put_hint(image, kHintDelayGpa, "GetProcAddress");
        put_thunk(image, kDelayOft, kHintDelayQuery);
        put_thunk(image, kDelayOft + 8, kHintDelayGpa);
        put_thunk(image, kDelayOft + 16, 0);
        for (int i = 0; i < 3; ++i)
            put_thunk(image, kDelayIat + static_cast<std::size_t>(i) * 8,
                      0x3000u + static_cast<unsigned>(i));
    }
    return image;
}

std::vector<patch::Hit> collect(const std::vector<unsigned char>& image)
{
    std::vector<patch::Hit> hits;
    patch::visit_imports(image.data(), image.size(),
                         [&hits](const patch::Hit& hit) { hits.push_back(hit); });
    return hits;
}

// patch::Hit holds pointers into the image, so a temporary image would
// leave dangling pointers once the full expression ends (MSVC Debug
// overwrites freed memory, which failed visit_regular_imports and
// visit_delay_imports). Reject temporaries at compile time instead.
std::vector<patch::Hit> collect(const std::vector<unsigned char>&&) = delete;

bool has_hit(const std::vector<patch::Hit>& hits, std::uint32_t first_thunk_rva)
{
    for (const patch::Hit& hit : hits)
        if (hit.first_thunk_rva == first_thunk_rva)
            return true;
    return false;
}

void check_hit(const char* name, const patch::Hit& hit, patch::Kind kind, std::uint32_t first_thunk_rva,
               const char* dll_name, const char* import_name, bool delay_import, const char* what)
{
    if (hit.kind != kind || hit.first_thunk_rva != first_thunk_rva ||
        std::strcmp(hit.dll_name, dll_name) != 0 || std::strcmp(hit.import_name, import_name) != 0 ||
        hit.delay_import != delay_import) {
        std::fprintf(stderr,
                     "FAIL: %s: %s: got kind %u ft 0x%x dll %s import %s delay %d, expected kind %u "
                     "ft 0x%x dll %s import %s delay %d\n",
                     name, what, static_cast<unsigned>(hit.kind), hit.first_thunk_rva, hit.dll_name,
                     hit.import_name, hit.delay_import ? 1 : 0, static_cast<unsigned>(kind),
                     first_thunk_rva, dll_name, import_name, delay_import ? 1 : 0);
        ++g_failures;
    }
}

// ------------------------------------------------------- dll_is_xgameruntime

bool dll_exact_lower()
{
    const char* name = "dll_exact_lower";
    expect_true(name, patch::dll_is_xgameruntime("xgameruntime.dll"), "\"xgameruntime.dll\" to match");
    return true;
}

bool dll_mixed_case()
{
    const char* name = "dll_mixed_case";
    expect_true(name, patch::dll_is_xgameruntime("XGaMeRuNtImE.DlL"),
                "\"XGaMeRuNtImE.DlL\" to match case-insensitively");
    return true;
}

bool dll_upper_case()
{
    const char* name = "dll_upper_case";
    expect_true(name, patch::dll_is_xgameruntime("XGAMERUNTIME.DLL"),
                "\"XGAMERUNTIME.DLL\" to match case-insensitively");
    return true;
}

bool dll_nullptr()
{
    const char* name = "dll_nullptr";
    expect_true(name, !patch::dll_is_xgameruntime(nullptr), "a null name to be rejected");
    return true;
}

bool dll_empty()
{
    const char* name = "dll_empty";
    expect_true(name, !patch::dll_is_xgameruntime(""), "an empty name to be rejected");
    return true;
}

bool dll_short_prefix()
{
    const char* name = "dll_short_prefix";
    // Runtime strings, not literals: passing a short literal lets the
    // compiler prove name[17] is out of bounds for that literal and
    // warn (-Werror=array-bounds) on the header's own suffix check,
    // even though the loop returns false before reaching it.
    const std::string one_short = "xgameruntime.dl";
    const std::string no_extension = "xgameruntime";
    const std::string single = "x";
    expect_true(name, !patch::dll_is_xgameruntime(one_short.c_str()),
                "\"xgameruntime.dl\" (one char short) to be rejected");
    expect_true(name, !patch::dll_is_xgameruntime(no_extension.c_str()),
                "\"xgameruntime\" (no extension) to be rejected");
    expect_true(name, !patch::dll_is_xgameruntime(single.c_str()), "\"x\" to be rejected");
    return true;
}

bool dll_extra_suffix()
{
    const char* name = "dll_extra_suffix";
    expect_true(name, !patch::dll_is_xgameruntime("xgameruntime.dll2"),
                "\"xgameruntime.dll2\" to be rejected");
    expect_true(name, !patch::dll_is_xgameruntime("xgameruntime.dll "),
                "\"xgameruntime.dll \" (trailing space) to be rejected");
    expect_true(name, !patch::dll_is_xgameruntime("xgameruntime.dllx"),
                "\"xgameruntime.dllx\" to be rejected");
    return true;
}

// ------------------------------------------------- import names and classify

bool import_gpa_case_sensitive()
{
    const char* name = "import_gpa_case_sensitive";
    expect_true(name, patch::import_is_get_proc_address("GetProcAddress"),
                "\"GetProcAddress\" to match");
    expect_true(name, !patch::import_is_get_proc_address("getprocaddress"),
                "\"getprocaddress\" to be rejected (case-sensitive)");
    expect_true(name, !patch::import_is_get_proc_address("GetProcAddres"),
                "\"GetProcAddres\" to be rejected");
    expect_true(name, !patch::import_is_get_proc_address("GetProcAddress "),
                "\"GetProcAddress \" to be rejected");
    expect_true(name, !patch::import_is_get_proc_address(nullptr), "a null name to be rejected");
    expect_true(name, !patch::import_is_get_proc_address(""), "an empty name to be rejected");
    return true;
}

bool import_query_case_sensitive()
{
    const char* name = "import_query_case_sensitive";
    expect_true(name, patch::import_is_query_api_impl("QueryApiImpl"), "\"QueryApiImpl\" to match");
    expect_true(name, !patch::import_is_query_api_impl("queryapiimpl"),
                "\"queryapiimpl\" to be rejected (case-sensitive)");
    expect_true(name, !patch::import_is_query_api_impl("QueryApiImp"),
                "\"QueryApiImp\" to be rejected");
    expect_true(name, !patch::import_is_query_api_impl(nullptr), "a null name to be rejected");
    expect_true(name, !patch::import_is_query_api_impl(""), "an empty name to be rejected");
    return true;
}

bool classify_gpa_any_dll()
{
    const char* name = "classify_gpa_any_dll";
    patch::Kind kind{};
    expect_true(name, patch::classify("kernel32.dll", "GetProcAddress", &kind) &&
                         kind == patch::Kind::get_proc_address,
                "GetProcAddress from kernel32.dll to classify as get_proc_address");
    expect_true(name, patch::classify(nullptr, "GetProcAddress", &kind) &&
                         kind == patch::Kind::get_proc_address,
                "GetProcAddress from a null DLL name to classify as get_proc_address");
    expect_true(name, patch::classify("xgameruntime.dll", "GetProcAddress", &kind) &&
                         kind == patch::Kind::get_proc_address,
                "GetProcAddress from xgameruntime.dll to classify as get_proc_address");
    return true;
}

bool classify_query_only_xgameruntime()
{
    const char* name = "classify_query_only_xgameruntime";
    patch::Kind kind{};
    expect_true(name, patch::classify("xgameruntime.dll", "QueryApiImpl", &kind) &&
                         kind == patch::Kind::query_api_impl,
                "QueryApiImpl from xgameruntime.dll to classify as query_api_impl");
    expect_true(name, patch::classify("XGAMERUNTIME.DLL", "QueryApiImpl", &kind) &&
                         kind == patch::Kind::query_api_impl,
                "QueryApiImpl from XGAMERUNTIME.DLL to classify as query_api_impl");
    expect_true(name, !patch::classify("kernel32.dll", "QueryApiImpl", &kind),
                "QueryApiImpl from kernel32.dll to be rejected");
    expect_true(name, !patch::classify("other.dll", "QueryApiImpl", &kind),
                "QueryApiImpl from other.dll to be rejected");
    expect_true(name, !patch::classify(nullptr, "QueryApiImpl", &kind),
                "QueryApiImpl from a null DLL name to be rejected");
    return true;
}

bool classify_rejects()
{
    const char* name = "classify_rejects";
    patch::Kind kind = patch::Kind::registry;
    expect_true(name, !patch::classify("xgameruntime.dll", "SomethingElse", &kind),
                "\"SomethingElse\" to be rejected");
    expect_true(name, kind == patch::Kind::registry, "a rejection to leave kind unchanged");
    expect_true(name, !patch::classify("xgameruntime.dll", nullptr, &kind),
                "a null import name to be rejected");
    expect_true(name, !patch::classify("xgameruntime.dll", "GetProcAddress", nullptr),
                "a null kind pointer to be rejected");
    expect_true(name, !patch::classify(nullptr, nullptr, nullptr),
                "all-null inputs to be rejected");
    expect_true(name, !patch::classify("kernel32.dll", "QueryApiImpl", &kind),
                "QueryApiImpl from kernel32.dll to be rejected");
    return true;
}

// ------------------------------------------- readable_range and c_string_in_image

const unsigned char kDummy[64] = {};

bool readable_null_and_zero_bytes()
{
    const char* name = "readable_null_and_zero_bytes";
    expect_true(name, !patch::readable_range(nullptr, 100, 0, 1), "a null base to be rejected");
    expect_true(name, !patch::readable_range(kDummy, 100, 0, 0), "zero bytes to be rejected");
    expect_true(name, !patch::readable_range(nullptr, 100, 0, 0),
                "a null base with zero bytes to be rejected");
    expect_true(name, patch::readable_range(kDummy, 100, 0, 1), "one byte at RVA 0 to be readable");
    return true;
}

bool readable_rva_beyond()
{
    const char* name = "readable_rva_beyond";
    expect_true(name, !patch::readable_range(kDummy, 100, 101, 1), "RVA past the image to be rejected");
    expect_true(name, !patch::readable_range(kDummy, 100, 100, 1),
                "RVA at the image end with one byte to be rejected");
    expect_true(name, !patch::readable_range(kDummy, 100, 0xffffffffffffffffull, 1),
                "a huge RVA to be rejected");
    expect_true(name, !patch::readable_range(kDummy, 0, 0, 1), "an empty image to be rejected");
    return true;
}

bool readable_overflow_guard()
{
    const char* name = "readable_overflow_guard";
    expect_true(name, !patch::readable_range(kDummy, 100, 90, 20),
                "90 + 20 past a 100-byte image to be rejected");
    expect_true(name, !patch::readable_range(kDummy, 100, 90, 11),
                "90 + 11 past a 100-byte image to be rejected");
    expect_true(name, !patch::readable_range(kDummy, 100, 90, SIZE_MAX),
                "a SIZE_MAX byte range to be rejected");
    expect_true(name, patch::readable_range(kDummy, 100, 90, 10), "90 + 10 to fit exactly");
    return true;
}

bool readable_exact_end()
{
    const char* name = "readable_exact_end";
    expect_true(name, patch::readable_range(kDummy, 100, 0, 100), "the whole image to be readable");
    expect_true(name, patch::readable_range(kDummy, 100, 99, 1), "the last byte to be readable");
    expect_true(name, patch::readable_range(kDummy, 100, 50, 50), "rva + bytes == image_size to fit");
    return true;
}

bool c_string_nul_at_last_byte()
{
    const char* name = "c_string_nul_at_last_byte";
    std::vector<unsigned char> image(16, 0);
    image[14] = static_cast<unsigned char>('A');
    image[15] = 0;
    expect_true(name, patch::c_string_in_image(image.data(), image.size(), 14),
                "a string ending at the last byte to be accepted");
    expect_true(name, patch::c_string_in_image(image.data(), image.size(), 15),
                "an empty string at the last byte to be accepted");
    expect_true(name, patch::c_string_in_image(image.data(), image.size(), 0),
                "a string starting at a NUL byte to be accepted");
    return true;
}

bool c_string_unterminated()
{
    const char* name = "c_string_unterminated";
    std::vector<unsigned char> image(16, 0);
    image[13] = static_cast<unsigned char>('A');
    image[14] = static_cast<unsigned char>('B');
    image[15] = static_cast<unsigned char>('C');
    expect_true(name, !patch::c_string_in_image(image.data(), image.size(), 13),
                "a string with no NUL before the end to be rejected");
    expect_true(name, !patch::c_string_in_image(image.data(), image.size(), 16),
                "an RVA at the image end to be rejected");
    expect_true(name, !patch::c_string_in_image(image.data(), image.size(), 17),
                "an RVA past the image end to be rejected");
    expect_true(name, !patch::c_string_in_image(nullptr, image.size(), 0),
                "a null base to be rejected");
    return true;
}

// ------------------------------------------------------------------ layout

bool layout_structs()
{
    const char* name = "layout_structs";
    expect_true(name, sizeof(patch::DosStub) == 64, "sizeof(DosStub) to be 64");
    expect_true(name, offsetof(patch::DosStub, e_lfanew) == 60, "offsetof(DosStub, e_lfanew) to be 60");
    expect_true(name, offsetof(patch::DosStub, e_magic) == 0, "offsetof(DosStub, e_magic) to be 0");
    expect_true(name, sizeof(patch::DataDir) == 8, "sizeof(DataDir) to be 8");
    expect_true(name, sizeof(patch::ImportDesc) == 20, "sizeof(ImportDesc) to be 20");
    expect_true(name, sizeof(patch::DelayDesc) == 32, "sizeof(DelayDesc) to be 32");
    expect_true(name, sizeof(patch::Thunk64) == 8, "sizeof(Thunk64) to be 8");
    return true;
}

// ------------------------------------------------------------ visit_imports

bool visit_regular_imports()
{
    const char* name = "visit_regular_imports";
    const std::vector<unsigned char> image = build_pe(false, false, false);
    const std::vector<patch::Hit> hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 4, "the regular table to yield 4 hits");
    if (hits.size() != 4) return true;
    check_hit(name, hits[0], patch::Kind::get_proc_address, kDesc0Iat, "xgameruntime.dll",
              "GetProcAddress", false, "hit 0");
    check_hit(name, hits[1], patch::Kind::query_api_impl, kDesc0Iat + 8, "xgameruntime.dll",
              "QueryApiImpl", false, "hit 1");
    check_hit(name, hits[2], patch::Kind::get_proc_address, kDesc0Iat + 24, "xgameruntime.dll",
              "GetProcAddress", false, "hit 2 (after the ordinal thunk)");
    check_hit(name, hits[3], patch::Kind::get_proc_address, kDesc1Iat + 8, "kernel32.dll",
              "GetProcAddress", false, "hit 3");
    return true;
}

bool visit_delay_imports()
{
    const char* name = "visit_delay_imports";
    const std::vector<unsigned char> image = build_pe(true, false, false);
    const std::vector<patch::Hit> hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 6, "the full image to yield 6 hits");
    if (hits.size() != 6) return true;
    check_hit(name, hits[0], patch::Kind::get_proc_address, kDesc0Iat, "xgameruntime.dll",
              "GetProcAddress", false, "hit 0");
    check_hit(name, hits[1], patch::Kind::query_api_impl, kDesc0Iat + 8, "xgameruntime.dll",
              "QueryApiImpl", false, "hit 1");
    check_hit(name, hits[2], patch::Kind::get_proc_address, kDesc0Iat + 24, "xgameruntime.dll",
              "GetProcAddress", false, "hit 2");
    check_hit(name, hits[3], patch::Kind::get_proc_address, kDesc1Iat + 8, "kernel32.dll",
              "GetProcAddress", false, "hit 3");
    check_hit(name, hits[4], patch::Kind::query_api_impl, kDelayIat, "xgameruntime.dll",
              "QueryApiImpl", true, "hit 4 (delay QueryApiImpl)");
    check_hit(name, hits[5], patch::Kind::get_proc_address, kDelayIat + 8, "xgameruntime.dll",
              "GetProcAddress", true, "hit 5 (delay GetProcAddress)");
    return true;
}

bool visit_ordinal_skipped()
{
    const char* name = "visit_ordinal_skipped";
    std::vector<unsigned char> image = build_pe(true, false, false);
    put_thunk(image, kDesc0Oft, kOrdinalBit | kHintGpa);
    const std::vector<patch::Hit> hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 5,
                "an ordinal first thunk to drop the first hit only");
    expect_true(name, !has_hit(hits, kDesc0Iat),
                "the ordinal slot (ft 0x2B0) to report no hit");
    expect_true(name, has_hit(hits, kDesc0Iat + 8),
                "the named thunk after the ordinal to still be visited");
    expect_true(name, has_hit(hits, kDesc0Iat + 24),
                "the second GetProcAddress after the ordinal to still be visited");
    return true;
}

bool visit_bad_dos_magic()
{
    const char* name = "visit_bad_dos_magic";
    std::vector<unsigned char> image = build_pe(true, false, false);
    put_u16(image, 0, 0x5A4E);
    expect_hits(name, static_cast<int>(collect(image).size()), 0, "e_magic 0x5A4E to yield no hits");
    put_u16(image, 0, 0);
    expect_hits(name, static_cast<int>(collect(image).size()), 0, "e_magic 0 to yield no hits");
    return true;
}

bool visit_negative_lfanew()
{
    const char* name = "visit_negative_lfanew";
    std::vector<unsigned char> image = build_pe(true, false, false);
    put_i32(image, 0x3C, -1);
    expect_hits(name, static_cast<int>(collect(image).size()), 0, "e_lfanew -1 to yield no hits");
    put_i32(image, 0x3C, -64);
    expect_hits(name, static_cast<int>(collect(image).size()), 0, "e_lfanew -64 to yield no hits");
    return true;
}

bool visit_bad_pe_signature()
{
    const char* name = "visit_bad_pe_signature";
    std::vector<unsigned char> image = build_pe(true, false, false);
    put_u32(image, kNtRva, 0x00004551);
    expect_hits(name, static_cast<int>(collect(image).size()), 0,
                "a bad PE signature to yield no hits");
    put_u32(image, kNtRva, 0);
    expect_hits(name, static_cast<int>(collect(image).size()), 0,
                "a zero PE signature to yield no hits");
    return true;
}

bool visit_pe32_rejected()
{
    const char* name = "visit_pe32_rejected";
    std::vector<unsigned char> image = build_pe(true, false, false);
    put_u16(image, kNtRva + 24, 0x10B);
    expect_hits(name, static_cast<int>(collect(image).size()), 0, "PE32 magic 0x10B to yield no hits");
    put_u16(image, kNtRva + 24, 0x107);
    expect_hits(name, static_cast<int>(collect(image).size()), 0, "ROM magic 0x107 to yield no hits");
    return true;
}

bool visit_truncated_headers()
{
    const char* name = "visit_truncated_headers";
    std::vector<unsigned char> image = build_pe(true, false, false);
    image.resize(32);
    expect_hits(name, static_cast<int>(collect(image).size()), 0,
                "a 32-byte image (short DOS stub) to yield no hits");
    image = build_pe(true, false, false);
    image.resize(0x100);
    expect_hits(name, static_cast<int>(collect(image).size()), 0,
                "a 0x100-byte image (short NT headers) to yield no hits");
    image = build_pe(true, false, false);
    put_i32(image, 0x3C, 0x700);
    expect_hits(name, static_cast<int>(collect(image).size()), 0,
                "e_lfanew 0x700 (NT headers past the image) to yield no hits");
    return true;
}

bool visit_sparse_descriptor_skipped()
{
    const char* name = "visit_sparse_descriptor_skipped";
    const std::vector<unsigned char> image = build_pe(true, true, false);
    const std::vector<patch::Hit> hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 6,
                "a null-name descriptor to add no hits of its own");
    expect_true(name, has_hit(hits, kDesc0Iat) && has_hit(hits, kDesc0Iat + 8) &&
                         has_hit(hits, kDesc0Iat + 24) && has_hit(hits, kDesc1Iat + 8) &&
                         has_hit(hits, kDelayIat) && has_hit(hits, kDelayIat + 8),
                "the real descriptors around the sparse one to still be visited");
    return true;
}

bool visit_unterminated_hint_skipped()
{
    const char* name = "visit_unterminated_hint_skipped";
    const std::vector<unsigned char> image = build_pe(true, false, true);
    const std::vector<patch::Hit> hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 5,
                "an unterminated hint string to drop one hit only");
    expect_true(name, !has_hit(hits, kDesc0Iat + 8),
                "the unterminated-hint slot (ft 0x2B8) to report no hit");
    expect_true(name, has_hit(hits, kDesc0Iat) && has_hit(hits, kDesc0Iat + 24),
                "the named thunks around the unterminated hint to still be visited");
    return true;
}

bool visit_custom_classifier_registry()
{
    const char* name = "visit_custom_classifier_registry";
    std::vector<unsigned char> image = build_pe(true, false, false);
    // Point the ordinal slot at the "SomethingElse" hint instead, so
    // the custom classifier has a named import to accept as registry.
    put_thunk(image, kDesc0Oft + 16, kHintOther);
    std::vector<patch::Hit> hits;
    const int rejected = patch::visit_imports_with(
        image.data(), image.size(),
        [](const char*, const char*, patch::Kind*) { return false; },
        [&hits](const patch::Hit& hit) { hits.push_back(hit); });
    expect_hits(name, rejected, 0, "an always-false classifier to yield no hits");
    expect_hits(name, static_cast<int>(hits.size()), 0, "an always-false classifier to call back never");
    hits.clear();
    const int found = patch::visit_imports_with(
        image.data(), image.size(),
        [](const char*, const char* import_name, patch::Kind* kind) {
            if (std::strcmp(import_name, "SomethingElse") == 0) {
                *kind = patch::Kind::registry;
                return true;
            }
            return false;
        },
        [&hits](const patch::Hit& hit) { hits.push_back(hit); });
    expect_hits(name, found, 1, "the registry classifier to yield one hit");
    expect_hits(name, static_cast<int>(hits.size()), 1, "the registry classifier to call back once");
    if (hits.size() == 1)
        check_hit(name, hits[0], patch::Kind::registry, kDesc0Iat + 16, "xgameruntime.dll",
                  "SomethingElse", false, "the registry hit");
    return true;
}

bool visit_null_and_empty_image()
{
    const char* name = "visit_null_and_empty_image";
    std::vector<patch::Hit> hits;
    const auto on_hit = [&hits](const patch::Hit& hit) { hits.push_back(hit); };
    expect_hits(name, patch::visit_imports(nullptr, 0, on_hit), 0, "a null base to yield no hits");
    const std::vector<unsigned char> empty;
    expect_hits(name, patch::visit_imports(empty.data(), 0, on_hit), 0,
                "an empty image to yield no hits");
    const std::vector<unsigned char> zeros(32, 0);
    expect_hits(name, patch::visit_imports(zeros.data(), zeros.size(), on_hit), 0,
                "a 32-byte zero image to yield no hits");
    expect_hits(name, static_cast<int>(hits.size()), 0, "no callbacks to fire for empty images");
    return true;
}

bool visit_zero_descriptor_terminates()
{
    const char* name = "visit_zero_descriptor_terminates";
    std::vector<unsigned char> image = build_pe(true, false, false);
    for (std::size_t i = 0; i < sizeof(patch::ImportDesc); ++i) image[kImportDirRva + i] = 0;
    const std::vector<patch::Hit> hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 2,
                "an all-zero first descriptor to stop the regular walk");
    for (const patch::Hit& hit : hits)
        expect_true(name, hit.delay_import, "the remaining hits to be delay imports only");
    return true;
}

bool visit_import_dir_size_zero()
{
    const char* name = "visit_import_dir_size_zero";
    const std::size_t dirs = kNtRva + 24 + 112;
    std::vector<unsigned char> image = build_pe(true, false, false);
    put_u32(image, dirs + 1 * 8 + 4, 0);
    std::vector<patch::Hit> hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 2,
                "a zero-size import directory to yield delay hits only");
    for (const patch::Hit& hit : hits)
        expect_true(name, hit.delay_import, "the hits to be delay imports only");
    image = build_pe(true, false, false);
    put_u32(image, dirs + 13 * 8 + 4, 0);
    hits = collect(image);
    expect_hits(name, static_cast<int>(hits.size()), 4,
                "a zero-size delay directory to yield regular hits only");
    for (const patch::Hit& hit : hits)
        expect_true(name, !hit.delay_import, "the hits to be regular imports only");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"dll_exact_lower", dll_exact_lower},
    {"dll_mixed_case", dll_mixed_case},
    {"dll_upper_case", dll_upper_case},
    {"dll_nullptr", dll_nullptr},
    {"dll_empty", dll_empty},
    {"dll_short_prefix", dll_short_prefix},
    {"dll_extra_suffix", dll_extra_suffix},
    {"import_gpa_case_sensitive", import_gpa_case_sensitive},
    {"import_query_case_sensitive", import_query_case_sensitive},
    {"classify_gpa_any_dll", classify_gpa_any_dll},
    {"classify_query_only_xgameruntime", classify_query_only_xgameruntime},
    {"classify_rejects", classify_rejects},
    {"readable_null_and_zero_bytes", readable_null_and_zero_bytes},
    {"readable_rva_beyond", readable_rva_beyond},
    {"readable_overflow_guard", readable_overflow_guard},
    {"readable_exact_end", readable_exact_end},
    {"c_string_nul_at_last_byte", c_string_nul_at_last_byte},
    {"c_string_unterminated", c_string_unterminated},
    {"layout_structs", layout_structs},
    {"visit_regular_imports", visit_regular_imports},
    {"visit_delay_imports", visit_delay_imports},
    {"visit_ordinal_skipped", visit_ordinal_skipped},
    {"visit_bad_dos_magic", visit_bad_dos_magic},
    {"visit_negative_lfanew", visit_negative_lfanew},
    {"visit_bad_pe_signature", visit_bad_pe_signature},
    {"visit_pe32_rejected", visit_pe32_rejected},
    {"visit_truncated_headers", visit_truncated_headers},
    {"visit_sparse_descriptor_skipped", visit_sparse_descriptor_skipped},
    {"visit_unterminated_hint_skipped", visit_unterminated_hint_skipped},
    {"visit_custom_classifier_registry", visit_custom_classifier_registry},
    {"visit_null_and_empty_image", visit_null_and_empty_image},
    {"visit_zero_descriptor_terminates", visit_zero_descriptor_terminates},
    {"visit_import_dir_size_zero", visit_import_dir_size_zero},
};

}  // namespace

int main(int argc, char** argv)
{
    const char* wanted = nullptr;
    if (argc == 2) {
        wanted = argv[1];
    } else if (argc == 3 && std::strcmp(argv[1], "--case") == 0) {
        wanted = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr, "FAIL: usage: runtime_gpa_patch_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: runtime_gpa_patch_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: runtime_gpa_patch_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: runtime_gpa_patch_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
