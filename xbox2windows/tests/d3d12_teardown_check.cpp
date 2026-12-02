// Unit tests for src/startup_stubs/d3d12_teardown.h.
#include "d3d12_teardown.h"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void expect(bool condition, const char* label)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++failures;
    }
}

std::string capture_stderr(void (*fn)())
{
    HANDLE read_end = nullptr;
    HANDLE write_end = nullptr;
    if (!CreatePipe(&read_end, &write_end, nullptr, 4096)) {
        expect(false, "CreatePipe for stderr capture");
        return {};
    }
    const HANDLE saved = GetStdHandle(STD_ERROR_HANDLE);
    SetStdHandle(STD_ERROR_HANDLE, write_end);
    fn();
    SetStdHandle(STD_ERROR_HANDLE, saved);
    CloseHandle(write_end);

    std::string out;
    char buffer[256];
    DWORD read = 0;
    while (ReadFile(read_end, buffer, sizeof(buffer), &read, nullptr) && read > 0)
        out.append(buffer, read);
    CloseHandle(read_end);
    return out;
}

void test_guard_disabled()
{
    expect(!x2w_startup::d3d12_process_terminating, "d3d12_process_terminating defaults to false");

    // Unset: returns false and preserves GetLastError() across ERROR_ENVVAR_NOT_FOUND.
    SetEnvironmentVariableA("X2W_TEARDOWN_NO_GUARD", nullptr);
    SetLastError(0x12345u);
    expect(!x2w_startup::teardown_guard_disabled("pages"), "unset returns false");
    expect(GetLastError() == 0x12345u, "unset preserves GetLastError()");

    // Exact cache match vs non-match vs prefix/superstring.
    SetEnvironmentVariableA("X2W_TEARDOWN_NO_GUARD", "pages");
    SetLastError(0x23456u);
    expect(x2w_startup::teardown_guard_disabled("pages"), "exact cache name matches");
    expect(GetLastError() == 0x23456u, "match preserves GetLastError()");
    expect(!x2w_startup::teardown_guard_disabled("readbacks"), "different cache name does not match");
    expect(!x2w_startup::teardown_guard_disabled("page"), "prefix does not match");
    expect(!x2w_startup::teardown_guard_disabled("pages2"), "superstring does not match");

    // "all" disables guard for every cache name.
    SetEnvironmentVariableA("X2W_TEARDOWN_NO_GUARD", "all");
    expect(x2w_startup::teardown_guard_disabled("pages"), "all matches pages");
    expect(x2w_startup::teardown_guard_disabled("readbacks"), "all matches readbacks");
    expect(x2w_startup::teardown_guard_disabled("anything"), "all matches arbitrary cache");

    // Overlong value (>= 64 bytes) is ignored and returns false.
    const std::string overlong(64, 'a');
    SetEnvironmentVariableA("X2W_TEARDOWN_NO_GUARD", overlong.c_str());
    expect(!x2w_startup::teardown_guard_disabled(overlong.c_str()), "64-byte env value rejected");

    SetEnvironmentVariableA("X2W_TEARDOWN_NO_GUARD", nullptr);
}

void test_teardown_report()
{
    // Disabled (unset): writes nothing and preserves GetLastError().
    SetEnvironmentVariableA("X2W_TEARDOWN_REPORT", nullptr);
    const std::string silent = capture_stderr([] {
        SetLastError(0x34567u);
        x2w_startup::teardown_report("pages", 3, 7);
        expect(GetLastError() == 0x34567u, "teardown_report disabled preserves GetLastError()");
    });
    expect(silent.empty(), "teardown_report writes nothing when unset");

    // Enabled: writes exact CRLF line to STD_ERROR_HANDLE and preserves GetLastError().
    SetEnvironmentVariableA("X2W_TEARDOWN_REPORT", "1");
    const std::string line = capture_stderr([] {
        SetLastError(0x45678u);
        x2w_startup::teardown_report("readbacks", 4, 12);
        expect(GetLastError() == 0x45678u, "teardown_report enabled preserves GetLastError()");
    });
    expect(line == "x2w-teardown readbacks detached=4 released=12\r\n", "teardown_report exact format");

    // Zero counts are formatted verbatim.
    const std::string zeros = capture_stderr([] {
        x2w_startup::teardown_report("pages", 0, 0);
    });
    expect(zeros == "x2w-teardown pages detached=0 released=0\r\n", "teardown_report zero counts");

    // Long cache name truncates safely at sizeof(line) - 1 (127 bytes).
    const std::string truncated = capture_stderr([] {
        const std::string long_name(140, 'x');
        x2w_startup::teardown_report(long_name.c_str(), 1, 2);
    });
    expect(truncated.size() == 127 && truncated.rfind("x2w-teardown xxxx", 0) == 0,
           "teardown_report truncates long names safely at 127 bytes");

    SetEnvironmentVariableA("X2W_TEARDOWN_REPORT", nullptr);
}

}  // namespace

int main()
{
    test_guard_disabled();
    test_teardown_report();
    if (failures) {
        std::fprintf(stderr, "d3d12_teardown_check: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("d3d12_teardown_check: PASS\n");
    return 0;
}
