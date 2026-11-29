// The present-path diagnostics (#3366): present_to_window logs why it refuses a present, and that
// line stops after four calls. log() appends each line to X2W_TRAP_LOG, so the fixture reads them
// back from the file instead of stderr.
//
// --control expects a five-line budget, one more than the code produces, and must print FAIL: that
// is the sensitivity check for the count. A missing message fails the plain run.
//
// The presenter is internal to d3d12_xs_device.cpp (startup_stubs/d3d12_present.inl is included
// there), so the fixture links the d3d12_xs_device object and calls it directly with a present it
// has to refuse. Going through the COM queue cannot reach the refusal: queue_present only calls
// present_to_window once a drawable plane has resolved.

#include <windows.h>
#include <d3d12.h>

#include <cstdio>
#include <cstring>
#include <string>

#include "startup_stubs/present_planes.h"

// Test seam in d3d12_xs_device.cpp: the presenter is internal to that translation unit, and a
// refusal needs no device, so the fixture enters through this function.
bool x2w_present_to_window_refusal_for_test();

namespace {

int failures;

void check(bool condition, const char* what)
{
    if (condition) return;
    std::printf("FAIL: %s\n", what);
    ++failures;
}

std::string read_all(const wchar_t* path)
{
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return {};
    std::string text;
    char buffer[1024];
    DWORD got = 0;
    while (ReadFile(file, buffer, sizeof(buffer), &got, nullptr) && got > 0) text.append(buffer, got);
    CloseHandle(file);
    return text;
}

std::size_t count_of(const std::string& text, const char* needle)
{
    std::size_t found = 0;
    for (std::size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++found;
    return found;
}

}  // namespace

int main(int argc, char** argv)
{
    const bool control = argc > 1 && std::strcmp(argv[1], "--control") == 0;

    wchar_t directory[MAX_PATH]{};
    if (!GetTempPathW(MAX_PATH, directory)) {
        std::printf("FAIL: no temporary directory\n");
        return 1;
    }
    wchar_t path[MAX_PATH]{};
    if (swprintf_s(path, L"%sx2w_present_log_check.log", directory) < 0) {
        std::printf("FAIL: no log path\n");
        return 1;
    }
    DeleteFileW(path);
    SetEnvironmentVariableW(L"X2W_TRAP_LOG", path);

    // Six refusals: no queue, no steps, no surfaces, and a zero count.
    bool refused = true;
    for (int call = 0; call < 6; ++call)
        if (x2w_present_to_window_refusal_for_test()) refused = false;

    const std::string text = read_all(path);
    SetEnvironmentVariableW(L"X2W_TRAP_LOG", nullptr);

    const std::size_t logged = count_of(text, "x2w-present present_to_window refused:");
    const std::size_t budget = control ? 5 : 4;  // the control reads a budget one line too long

    check(refused, "a present with no queue, steps or surfaces is refused");
    check(logged == budget, "the refusal line is logged up to four times");

    if (failures) {
        std::printf("%d failure(s); %zu refusal line(s) in the log\n", failures, logged);
        return 1;
    }
    std::printf("startup present log checks: ok (%zu refusal lines, capped at four)\n", logged);
    return 0;
}
