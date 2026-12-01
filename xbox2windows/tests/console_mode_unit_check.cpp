// Portable C++17 unit and header-mutation tests for x2w_console_mode
// (src/startup_stubs/console_mode.h, Refs #1149).
//
// The header is pure helpers with no Windows calls: case folding and
// case-insensitive wide-string comparison, the OEM subkey and
// ConsoleMode value-name checks, the device-type answer, and the
// RegQueryValueExW / RegGetValueW output rules for one REG_DWORD.
// Every case below is pure arithmetic over those helpers, so it
// compiles and runs with any C++17 compiler.
//
// Usage: console_mode_unit_check [--case] <case>   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero,
// so a WILL_FAIL mutation control fails loudly instead of passing silently.
#include "startup_stubs/console_mode.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <cstdio>
#include <cstring>

namespace {

using namespace x2w_console_mode;

int g_failures = 0;

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_long(const char* name, long got, long expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s to be %ld, got %ld\n", name, what, expected, got);
        ++g_failures;
    }
}

void expect_ulong(const char* name, unsigned long got, unsigned long expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s to be %lu, got %lu\n", name, what, expected, got);
        ++g_failures;
    }
}

void expect_u32(const char* name, std::uint32_t got, std::uint32_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s to be 0x%x, got 0x%x\n", name, what, expected, got);
        ++g_failures;
    }
}

void expect_wchar(const char* name, wchar_t got, wchar_t expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s to be %d, got %d\n", name, what, static_cast<int>(expected),
                     static_cast<int>(got));
        ++g_failures;
    }
}

void expect_answer(const char* name, Answer got, Answer expected, const char* what)
{
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_bytes(const char* name, const unsigned char* got, const unsigned char* expected, std::size_t count,
                  const char* what)
{
    for (std::size_t i = 0; i < count; ++i) {
        if (got[i] != expected[i]) {
            std::fprintf(stderr, "FAIL: %s: expected %s byte %zu to be 0x%02x, got 0x%02x\n", name, what, i,
                         expected[i], got[i]);
            ++g_failures;
            return;
        }
    }
}

// ------------------------------------------------------------------- fold()

bool fold_upper_a()
{
    const char* name = "fold_upper_a";
    expect_wchar(name, fold(L'A'), L'a', "fold('A') to be 'a'");
    return true;
}

bool fold_upper_z()
{
    const char* name = "fold_upper_z";
    expect_wchar(name, fold(L'Z'), L'z', "fold('Z') to be 'z'");
    return true;
}

bool fold_upper_mid()
{
    const char* name = "fold_upper_mid";
    expect_wchar(name, fold(L'M'), L'm', "fold('M') to be 'm'");
    return true;
}

bool fold_neighbors()
{
    const char* name = "fold_neighbors";
    expect_wchar(name, fold(L'@'), L'@', "fold('@') to stay '@'");
    expect_wchar(name, fold(L'['), L'[', "fold('[') to stay '['");
    return true;
}

bool fold_lowercase()
{
    const char* name = "fold_lowercase";
    expect_wchar(name, fold(L'a'), L'a', "fold('a') to stay 'a'");
    expect_wchar(name, fold(L'z'), L'z', "fold('z') to stay 'z'");
    return true;
}

bool fold_other()
{
    const char* name = "fold_other";
    expect_wchar(name, fold(L'0'), L'0', "fold('0') to stay '0'");
    expect_wchar(name, fold(L' '), L' ', "fold(' ') to stay ' '");
    expect_wchar(name, fold(L'\\'), L'\\', "fold('\\\\') to stay '\\\\'");
    expect_wchar(name, fold(L'\0'), L'\0', "fold(0) to stay 0");
    return true;
}

// --------------------------------------------------------------- equal_ci()

bool equal_ci_exact()
{
    const char* name = "equal_ci_exact";
    expect_true(name, equal_ci(L"ConsoleMode", L"ConsoleMode"), "identical strings to compare equal");
    return true;
}

bool equal_ci_mixed_case()
{
    const char* name = "equal_ci_mixed_case";
    expect_true(name, equal_ci(L"consolemode", L"CONSOLEMODE"), "all-lowercase vs all-uppercase to compare equal");
    expect_true(name, equal_ci(L"cOnSoLeMoDe", L"ConsoleMode"), "mixed case to compare equal");
    return true;
}

bool equal_ci_nullptr()
{
    const char* name = "equal_ci_nullptr";
    expect_true(name, !equal_ci(nullptr, L"ConsoleMode"), "a null first string to compare unequal");
    expect_true(name, !equal_ci(L"ConsoleMode", nullptr), "a null second string to compare unequal");
    expect_true(name, !equal_ci(nullptr, nullptr), "two null strings to compare unequal");
    return true;
}

bool equal_ci_prefix()
{
    const char* name = "equal_ci_prefix";
    expect_true(name, !equal_ci(L"Console", L"ConsoleMode"), "a prefix to compare unequal");
    expect_true(name, !equal_ci(L"ConsoleMode", L"Console"), "a string to compare unequal to its prefix");
    return true;
}

bool equal_ci_longer()
{
    const char* name = "equal_ci_longer";
    expect_true(name, !equal_ci(L"ConsoleMode2", L"ConsoleMode"), "a longer string to compare unequal");
    expect_true(name, !equal_ci(L"ConsoleMode", L"ConsoleMode2"), "a string to compare unequal to a longer one");
    return true;
}

bool equal_ci_empty()
{
    const char* name = "equal_ci_empty";
    expect_true(name, equal_ci(L"", L""), "two empty strings to compare equal");
    expect_true(name, !equal_ci(L"", L"a"), "an empty string to compare unequal to a non-empty one");
    expect_true(name, !equal_ci(L"a", L""), "a non-empty string to compare unequal to an empty one");
    return true;
}

// ---------------------------------------------------------- is_oem_subkey()

bool subkey_canonical()
{
    const char* name = "subkey_canonical";
    expect_true(name, is_oem_subkey(L"Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM"),
                "the canonical subkey to be accepted");
    return true;
}

bool subkey_mixed_case()
{
    const char* name = "subkey_mixed_case";
    expect_true(name, is_oem_subkey(L"SOFTWARE\\MICROSOFT\\WINDOWS NT\\CURRENTVERSION\\OEM"),
                "the all-uppercase subkey to be accepted");
    expect_true(name, is_oem_subkey(L"sOfTwArE\\mIcRoSoFt\\WiNdOwS nT\\cUrReNtVeRsIoN\\oEm"),
                "the mixed-case subkey to be accepted");
    return true;
}

bool subkey_leading_backslash()
{
    const char* name = "subkey_leading_backslash";
    expect_true(name, is_oem_subkey(L"\\Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM"),
                "one leading backslash to be accepted");
    return true;
}

bool subkey_trailing_backslash()
{
    const char* name = "subkey_trailing_backslash";
    expect_true(name, is_oem_subkey(L"Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM\\"),
                "one trailing backslash to be accepted");
    return true;
}

bool subkey_both_backslashes()
{
    const char* name = "subkey_both_backslashes";
    expect_true(name, is_oem_subkey(L"\\Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM\\"),
                "one leading and one trailing backslash to be accepted");
    return true;
}

bool subkey_double_leading()
{
    const char* name = "subkey_double_leading";
    expect_true(name, !is_oem_subkey(L"\\\\Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM"),
                "two leading backslashes to be rejected");
    return true;
}

bool subkey_double_trailing()
{
    const char* name = "subkey_double_trailing";
    expect_true(name, !is_oem_subkey(L"Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM\\\\"),
                "two trailing backslashes to be rejected");
    return true;
}

bool subkey_nullptr()
{
    const char* name = "subkey_nullptr";
    expect_true(name, !is_oem_subkey(nullptr), "a null subkey to be rejected");
    return true;
}

bool subkey_shorter()
{
    const char* name = "subkey_shorter";
    expect_true(name, !is_oem_subkey(L"Software\\Microsoft\\Windows NT\\CurrentVersion"),
                "the parent subkey to be rejected");
    expect_true(name, !is_oem_subkey(L"Software\\Microsoft\\Windows NT\\CurrentVersion\\OE"),
                "a subkey missing its last character to be rejected");
    expect_true(name, !is_oem_subkey(L"Software"), "a short prefix to be rejected");
    return true;
}

bool subkey_longer_suffix()
{
    const char* name = "subkey_longer_suffix";
    expect_true(name, !is_oem_subkey(L"Software\\Microsoft\\Windows NT\\CurrentVersion\\OEMx"),
                "a subkey with a longer suffix to be rejected");
    return true;
}

bool subkey_child()
{
    const char* name = "subkey_child";
    expect_true(name, !is_oem_subkey(L"Software\\Microsoft\\Windows NT\\CurrentVersion\\OEM\\a"),
                "a child of the OEM key to be rejected");
    return true;
}

bool subkey_empty()
{
    const char* name = "subkey_empty";
    expect_true(name, !is_oem_subkey(L""), "an empty subkey to be rejected");
    return true;
}

// --------------------------------------------------- is_console_mode_value()

bool value_canonical()
{
    const char* name = "value_canonical";
    expect_true(name, is_console_mode_value(L"ConsoleMode"), "\"ConsoleMode\" to be accepted");
    return true;
}

bool value_lower()
{
    const char* name = "value_lower";
    expect_true(name, is_console_mode_value(L"consolemode"), "\"consolemode\" to be accepted");
    return true;
}

bool value_upper()
{
    const char* name = "value_upper";
    expect_true(name, is_console_mode_value(L"CONSOLEMODE"), "\"CONSOLEMODE\" to be accepted");
    return true;
}

bool value_nullptr()
{
    const char* name = "value_nullptr";
    expect_true(name, !is_console_mode_value(nullptr), "a null value name to be rejected");
    return true;
}

bool value_empty()
{
    const char* name = "value_empty";
    expect_true(name, !is_console_mode_value(L""), "an empty value name to be rejected");
    return true;
}

bool value_suffix()
{
    const char* name = "value_suffix";
    expect_true(name, !is_console_mode_value(L"ConsoleMode2"), "\"ConsoleMode2\" to be rejected");
    return true;
}

// -------------------------------------------------------------- answer_for()

bool answer_unset_pass()
{
    const char* name = "answer_unset_pass";
    std::uint32_t mode = 0xdeadbeef;
    for (unsigned long device : {1ul, 6ul, 7ul}) {
        expect_answer(name, answer_for(false, device, &mode), Answer::pass,
                      "an unset device type to pass the read through");
        expect_u32(name, mode, 0xdeadbeef, "the mode to be left untouched when passing through");
    }
    return true;
}

bool answer_missing_1()
{
    const char* name = "answer_missing_1";
    std::uint32_t mode = 0xdeadbeef;
    expect_answer(name, answer_for(true, 1, &mode), Answer::missing, "device type 1 to answer missing");
    expect_u32(name, mode, 0xdeadbeef, "the mode to be left untouched for a missing answer");
    return true;
}

bool answer_series_s_6()
{
    const char* name = "answer_series_s_6";
    std::uint32_t mode = 0;
    expect_answer(name, answer_for(true, 6, &mode), Answer::value, "device type 6 to answer a value");
    expect_u32(name, mode, 0x60, "device type 6 to answer 0x60");
    expect_u32(name, mode, series_s, "device type 6 to answer series_s");
    return true;
}

bool answer_series_x_7()
{
    const char* name = "answer_series_x_7";
    std::uint32_t mode = 0;
    expect_answer(name, answer_for(true, 7, &mode), Answer::value, "device type 7 to answer a value");
    expect_u32(name, mode, 0x64, "device type 7 to answer 0x64");
    expect_u32(name, mode, series_x, "device type 7 to answer series_x");
    return true;
}

bool answer_pass_0_2_8()
{
    const char* name = "answer_pass_0_2_8";
    std::uint32_t mode = 0xdeadbeef;
    for (unsigned long device : {0ul, 2ul, 8ul}) {
        expect_answer(name, answer_for(true, device, &mode), Answer::pass,
                      "an unknown device type to pass the read through");
        expect_u32(name, mode, 0xdeadbeef, "the mode to be left untouched when passing through");
    }
    return true;
}

bool answer_null_mode()
{
    const char* name = "answer_null_mode";
    expect_answer(name, answer_for(true, 6, nullptr), Answer::value,
                  "device type 6 with a null mode pointer to answer a value");
    expect_answer(name, answer_for(true, 7, nullptr), Answer::value,
                  "device type 7 with a null mode pointer to answer a value");
    expect_answer(name, answer_for(true, 1, nullptr), Answer::missing,
                  "device type 1 with a null mode pointer to answer missing");
    expect_answer(name, answer_for(false, 6, nullptr), Answer::pass,
                  "an unset device type with a null mode pointer to pass through");
    return true;
}

// -------------------------------------------------------------- fill_query()

bool fill_query_data_no_bytes()
{
    const char* name = "fill_query_data_no_bytes";
    unsigned long type = 0xdeadbeef;
    unsigned char data[4] = {0xaa, 0xaa, 0xaa, 0xaa};
    expect_long(name, fill_query(series_x, &type, data, nullptr), status_invalid,
                "data without a size pointer to return status_invalid (87)");
    expect_ulong(name, type, 0xdeadbeef, "the type to be left untouched on status_invalid");
    const unsigned char sentinel[4] = {0xaa, 0xaa, 0xaa, 0xaa};
    expect_bytes(name, data, sentinel, 4, "the data to be left untouched on status_invalid");
    return true;
}

bool fill_query_null_data()
{
    const char* name = "fill_query_null_data";
    unsigned long type = 0, bytes = 0;
    expect_long(name, fill_query(series_x, &type, nullptr, &bytes), status_ok,
                "a null data pointer to return status_ok (0)");
    expect_ulong(name, type, type_dword, "a null data pointer to set the type to type_dword");
    expect_ulong(name, bytes, 4, "a null data pointer to set the size to 4");
    // With no size pointer either, the call still succeeds and sets the type.
    type = 0;
    expect_long(name, fill_query(series_x, &type, nullptr, nullptr), status_ok,
                "a null data pointer with no size pointer to return status_ok (0)");
    expect_ulong(name, type, type_dword, "a null data pointer with no size pointer to set the type");
    // With no type pointer, the size is still reported.
    bytes = 0;
    expect_long(name, fill_query(series_x, nullptr, nullptr, &bytes), status_ok,
                "a null type pointer to return status_ok (0)");
    expect_ulong(name, bytes, 4, "a null type pointer to set the size to 4");
    return true;
}

bool fill_query_short_buffer()
{
    const char* name = "fill_query_short_buffer";
    unsigned long type = 0, bytes = 3;
    unsigned char data[4] = {0xaa, 0xaa, 0xaa, 0xaa};
    expect_long(name, fill_query(series_x, &type, data, &bytes), status_more_data,
                "a 3-byte buffer to return status_more_data (234)");
    expect_ulong(name, type, type_dword, "a short buffer to set the type to type_dword");
    expect_ulong(name, bytes, 4, "a short buffer to reset the size to 4");
    const unsigned char sentinel[4] = {0xaa, 0xaa, 0xaa, 0xaa};
    expect_bytes(name, data, sentinel, 4, "a short buffer to leave the data untouched");
    return true;
}

bool fill_query_exact()
{
    const char* name = "fill_query_exact";
    unsigned long type = 0, bytes = 4;
    unsigned char data[4] = {};
    expect_long(name, fill_query(series_x, &type, data, &bytes), status_ok,
                "an exact 4-byte buffer to return status_ok (0)");
    expect_ulong(name, type, type_dword, "an exact buffer to set the type to type_dword");
    expect_ulong(name, bytes, 4, "an exact buffer to reset the size to 4");
    const unsigned char expected[4] = {0x64, 0x00, 0x00, 0x00};
    expect_bytes(name, data, expected, 4, "an exact buffer to hold 0x64 little-endian");
    return true;
}

bool fill_query_larger()
{
    const char* name = "fill_query_larger";
    unsigned long type = 0, bytes = 16;
    unsigned char data[16];
    for (unsigned char& byte : data) byte = 0xaa;
    expect_long(name, fill_query(series_s, &type, data, &bytes), status_ok,
                "a 16-byte buffer to return status_ok (0)");
    expect_ulong(name, type, type_dword, "a larger buffer to set the type to type_dword");
    expect_ulong(name, bytes, 4, "a larger buffer to reset the size to 4");
    const unsigned char expected[4] = {0x60, 0x00, 0x00, 0x00};
    expect_bytes(name, data, expected, 4, "a larger buffer to hold 0x60 little-endian");
    for (std::size_t i = 4; i < 16; ++i)
        expect_true(name, data[i] == 0xaa, "a larger buffer to leave bytes past the value untouched");
    return true;
}

bool fill_query_null_type()
{
    const char* name = "fill_query_null_type";
    unsigned long bytes = 4;
    unsigned char data[4] = {};
    expect_long(name, fill_query(series_s, nullptr, data, &bytes), status_ok,
                "a null type pointer to return status_ok (0)");
    expect_ulong(name, bytes, 4, "a null type pointer to reset the size to 4");
    const unsigned char expected[4] = {0x60, 0x00, 0x00, 0x00};
    expect_bytes(name, data, expected, 4, "a null type pointer to hold 0x60 little-endian");
    return true;
}

bool fill_query_le_bytes()
{
    const char* name = "fill_query_le_bytes";
    unsigned long type = 0, bytes = 4;
    unsigned char data[4] = {};
    expect_long(name, fill_query(0x12345678, &type, data, &bytes), status_ok,
                "a multi-byte value to return status_ok (0)");
    const unsigned char expected[4] = {0x78, 0x56, 0x34, 0x12};
    expect_bytes(name, data, expected, 4, "a multi-byte value to serialize little-endian");
    return true;
}

// ---------------------------------------------------------------- fill_get()

bool fill_get_rejects_no_dword_flag()
{
    const char* name = "fill_get_rejects_no_dword_flag";
    for (unsigned long flags : {0ul, 0x02ul, 0x20ul}) {
        unsigned long type = 0xdeadbeef, bytes = 0xdeadbeef;
        unsigned char data[4] = {0xaa, 0xaa, 0xaa, 0xaa};
        expect_long(name, fill_get(flags, series_s, &type, data, &bytes), status_wrong_type,
                    "flags without rrf_rt_reg_dword to return status_wrong_type (1630)");
        expect_ulong(name, type, 0xdeadbeef, "the type to be left untouched on status_wrong_type");
        expect_ulong(name, bytes, 0xdeadbeef, "the size to be left untouched on status_wrong_type");
        const unsigned char sentinel[4] = {0xaa, 0xaa, 0xaa, 0xaa};
        expect_bytes(name, data, sentinel, 4, "the data to be left untouched on status_wrong_type");
    }
    return true;
}

bool fill_get_accepts_exact()
{
    const char* name = "fill_get_accepts_exact";
    unsigned long type = 0, bytes = 4;
    unsigned char data[4] = {};
    expect_long(name, fill_get(rrf_rt_reg_dword, series_s, &type, data, &bytes), status_ok,
                "the exact rrf_rt_reg_dword flag to return status_ok (0)");
    expect_ulong(name, type, type_dword, "the exact flag to set the type to type_dword");
    expect_ulong(name, bytes, 4, "the exact flag to reset the size to 4");
    const unsigned char expected[4] = {0x60, 0x00, 0x00, 0x00};
    expect_bytes(name, data, expected, 4, "the exact flag to hold 0x60 little-endian");
    return true;
}

bool fill_get_accepts_compound()
{
    const char* name = "fill_get_accepts_compound";
    unsigned long type = 0, bytes = 4;
    unsigned char data[4] = {};
    expect_long(name, fill_get(rrf_rt_reg_dword | 0x20, series_x, &type, data, &bytes), status_ok,
                "rrf_rt_reg_dword with another flag bit to return status_ok (0)");
    expect_ulong(name, type, type_dword, "the compound flag to set the type to type_dword");
    expect_ulong(name, bytes, 4, "the compound flag to reset the size to 4");
    const unsigned char expected[4] = {0x64, 0x00, 0x00, 0x00};
    expect_bytes(name, data, expected, 4, "the compound flag to hold 0x64 little-endian");
    return true;
}

// -------------------------------------------------------------- constants()

bool status_constants()
{
    const char* name = "status_constants";
    expect_long(name, status_ok, 0, "status_ok to be 0");
    expect_long(name, status_not_found, 2, "status_not_found to be 2");
    expect_long(name, status_invalid, 87, "status_invalid to be 87");
    expect_long(name, status_more_data, 234, "status_more_data to be 234");
    expect_long(name, status_wrong_type, 1630, "status_wrong_type to be 1630");
    expect_ulong(name, type_dword, 4, "type_dword to be 4");
    expect_ulong(name, rrf_rt_reg_dword, 0x10, "rrf_rt_reg_dword to be 0x10");
    expect_u32(name, series_s, 0x60, "series_s to be 0x60");
    expect_u32(name, series_x, 0x64, "series_x to be 0x64");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"fold_upper_a", fold_upper_a},
    {"fold_upper_z", fold_upper_z},
    {"fold_upper_mid", fold_upper_mid},
    {"fold_neighbors", fold_neighbors},
    {"fold_lowercase", fold_lowercase},
    {"fold_other", fold_other},
    {"equal_ci_exact", equal_ci_exact},
    {"equal_ci_mixed_case", equal_ci_mixed_case},
    {"equal_ci_nullptr", equal_ci_nullptr},
    {"equal_ci_prefix", equal_ci_prefix},
    {"equal_ci_longer", equal_ci_longer},
    {"equal_ci_empty", equal_ci_empty},
    {"subkey_canonical", subkey_canonical},
    {"subkey_mixed_case", subkey_mixed_case},
    {"subkey_leading_backslash", subkey_leading_backslash},
    {"subkey_trailing_backslash", subkey_trailing_backslash},
    {"subkey_both_backslashes", subkey_both_backslashes},
    {"subkey_double_leading", subkey_double_leading},
    {"subkey_double_trailing", subkey_double_trailing},
    {"subkey_nullptr", subkey_nullptr},
    {"subkey_shorter", subkey_shorter},
    {"subkey_longer_suffix", subkey_longer_suffix},
    {"subkey_child", subkey_child},
    {"subkey_empty", subkey_empty},
    {"value_canonical", value_canonical},
    {"value_lower", value_lower},
    {"value_upper", value_upper},
    {"value_nullptr", value_nullptr},
    {"value_empty", value_empty},
    {"value_suffix", value_suffix},
    {"answer_unset_pass", answer_unset_pass},
    {"answer_missing_1", answer_missing_1},
    {"answer_series_s_6", answer_series_s_6},
    {"answer_series_x_7", answer_series_x_7},
    {"answer_pass_0_2_8", answer_pass_0_2_8},
    {"answer_null_mode", answer_null_mode},
    {"fill_query_data_no_bytes", fill_query_data_no_bytes},
    {"fill_query_null_data", fill_query_null_data},
    {"fill_query_short_buffer", fill_query_short_buffer},
    {"fill_query_exact", fill_query_exact},
    {"fill_query_larger", fill_query_larger},
    {"fill_query_null_type", fill_query_null_type},
    {"fill_query_le_bytes", fill_query_le_bytes},
    {"fill_get_rejects_no_dword_flag", fill_get_rejects_no_dword_flag},
    {"fill_get_accepts_exact", fill_get_accepts_exact},
    {"fill_get_accepts_compound", fill_get_accepts_compound},
    {"status_constants", status_constants},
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
        std::fprintf(stderr, "FAIL: usage: console_mode_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: console_mode_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: console_mode_unit: %d failure(s) in %d case(s)\n", g_failures, ran);
        return 1;
    }
    std::printf("PASS: console_mode_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
