// Checks src/startup_stubs/agility_sdk.h (X2W_D3D12_AGILITY).
//   (a) agility_relative_path: relative paths from the executable's directory, case and separators, a drive root,
//       and none to another drive (an absolute SDKPath makes device creation fail, so none is passed);
//   (b) with X2W_D3D12_AGILITY set, select_agility_sdk() succeeds and the device then runs on the D3D12Core.dll of
//       that directory, and agility_sdk_version reads its D3D12SDKVersion;
//   (c) a second call in the process returns S_FALSE and leaves the device usable;
//   (d) agility_narrow_path refuses a character that has no exact ANSI form (unless the ANSI code page is UTF-8);
//   (e) a child process started after the selection selects for itself (the guard is not inherited).
// usage: startup_agility_sdk_check <Agility SDK directory> [--mutate no-select | --child]
//        startup_agility_sdk_check <Agility SDK directory> --entry shim|permissive|xg <stand-in DLL>
// --mutate no-select leaves X2W_D3D12_AGILITY unset, so (b) must fail. --child is (e)'s child. --entry creates the
// first device through that stand-in's own entry point (D3D12XboxCreateDevice without and with a parameter block, or
// an xg texture layout) and requires the selected D3D12Core.dll afterwards. Exit 77 (skip): no directory or no
// D3D12Core.dll in it, Windows Developer Mode off, no SDK configuration interface, no D3D12 device, or an in-box
// runtime that is already at least that version (SetSDKVersion then keeps the in-box one).
#include "startup_stubs/agility_sdk.h"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what)
{
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

bool developer_mode()
{
    DWORD value = 0, size = sizeof(value);
    return RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\AppModelUnlock",
                        L"AllowDevelopmentWithoutDevLicense", RRF_RT_REG_DWORD, nullptr, &value, &size) == ERROR_SUCCESS &&
           value == 1;
}

std::wstring backslashes(std::wstring path)
{
    for (auto& c : path)
        if (c == L'/') c = L'\\';
    return path;
}

std::wstring loaded_core()
{
    const HMODULE core = GetModuleHandleW(L"D3D12Core.dll");
    wchar_t path[MAX_PATH]{};
    return core && GetModuleFileNameW(core, path, MAX_PATH) ? path : L"";
}

bool runs_on(const std::wstring& core)
{
    const std::wstring loaded = loaded_core();
    std::printf("D3D12Core.dll from %ls\n", loaded.c_str());
    return _wcsicmp(backslashes(loaded).c_str(), backslashes(core).c_str()) == 0;
}

// (e): this executable again with --child; its exit code.
DWORD run_child(const std::wstring& dir)
{
    wchar_t exe[MAX_PATH]{};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    std::wstring command = L"\"" + std::wstring(exe) + L"\" \"" + dir + L"\" --child";
    STARTUPINFOW startup{sizeof(startup)};
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe, command.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &process)) return 2;
    WaitForSingleObject(process.hProcess, 60000);
    DWORD code = 2;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return code;
}

// --entry: the first device of the process comes from the stand-in's own entry point.
int entry(const std::wstring& kind, const std::wstring& dll, const std::wstring& core)
{
    if (kind != L"shim") SetEnvironmentVariableW(L"X2W_D3D12_PERMISSIVE", L"1");
    const HMODULE module = LoadLibraryW(dll.c_str());
    check(module != nullptr, "(entry) the stand-in DLL loads");
    if (!module) return 1;
    HRESULT hr = E_FAIL;
    if (kind == L"shim" || kind == L"permissive") {
        using Create = HRESULT(WINAPI*)(IUnknown*, const void*, REFIID, void**);
        const auto create = reinterpret_cast<Create>(GetProcAddress(module, "D3D12XboxCreateDevice"));
        unsigned char parameters[0x40]{};
        void* device = nullptr;
        if (create) hr = create(nullptr, kind == L"shim" ? nullptr : parameters, __uuidof(ID3D12Device), &device);
    } else if (kind == L"xg") {
        using Computer = long (*)(unsigned long long, unsigned long long, unsigned long long, unsigned long long);
        using Layout = long(__stdcall*)(void*, unsigned char*);
        const auto create = reinterpret_cast<Computer>(GetProcAddress(module, "XGCreateTextureComputer"));
        // Large enough for the desktop-footprint path, which is the one that creates the layout device.
        D3D12_RESOURCE_DESC desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 1024, 1024, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}};
        void* computer = nullptr;
        static unsigned char layout[0x18 + 4 * 0x6c8 + 8];
        if (create && create(reinterpret_cast<unsigned long long>(&desc), reinterpret_cast<unsigned long long>(&computer),
                             0, 0) == 0 && computer)
            hr = reinterpret_cast<Layout>((*reinterpret_cast<void***>(computer))[2])(computer, layout);
    }
    if (FAILED(hr)) {
        std::printf("skip: no device through the %ls entry (0x%08lx)\n", kind.c_str(), static_cast<unsigned long>(hr));
        return failures ? 1 : 77;
    }
    check(runs_on(core), "(entry) the stand-in's first device runs on the selected D3D12Core.dll");
    std::printf("startup_agility_sdk_check: %d failed\n", failures);
    return failures ? 1 : 0;
}
}  // namespace

int wmain(int argc, wchar_t** argv)
{
    using x2w_startup::agility_relative_path;
    const std::wstring mode = argc > 2 ? argv[2] : L"";
    if (mode.empty() || mode == L"--mutate") {
        // (a) pure path cases.
        check(agility_relative_path(L"C:\\a\\run", L"C:\\a\\run\\sdk") == L"sdk\\", "(a) subdirectory");
        check(agility_relative_path(L"C:\\a\\run", L"C:\\a\\deps\\sdk") == L"..\\deps\\sdk\\", "(a) sibling");
        check(agility_relative_path(L"C:\\a\\b\\c", L"C:\\x") == L"..\\..\\..\\x\\", "(a) up three");
        check(agility_relative_path(L"C:\\A\\Run\\", L"c:/a/run/SDK/") == L"SDK\\", "(a) case and separators");
        check(agility_relative_path(L"C:\\a", L"C:\\a") == L".\\", "(a) same directory");
        check(agility_relative_path(L"C:\\a", L"D:\\a").empty(), "(a) another drive has no relative path");
        check(agility_relative_path(L"G:", L"G:\\D3D12") == L"D3D12\\", "(a) a drive root (a substituted drive) to a directory under it");
        // (d) An emoji has no form in any single- or double-byte ANSI code page.
        char narrow[MAX_PATH * 2]{};
        check(x2w_startup::agility_narrow_path(L"..\\sdk\\", narrow) && std::string(narrow) == "..\\sdk\\",
              "(d) an ASCII path converts unchanged");
        check(x2w_startup::agility_narrow_path(L"..\\sdk\U0001F600\\", narrow) == (GetACP() == CP_UTF8),
              "(d) a character outside the ANSI code page is refused");
    }

    const bool no_select = mode == L"--mutate" && argc > 3 && std::wstring(argv[3]) == L"no-select";
    const std::wstring dir = argc > 1 ? argv[1] : L"";
    const std::wstring core = dir + L"\\D3D12Core.dll";
    if (dir.empty() || GetFileAttributesW(core.c_str()) == INVALID_FILE_ATTRIBUTES) {
        std::printf("skip: no D3D12Core.dll in the Agility SDK directory\n");
        return failures ? 1 : 77;
    }
    if (!developer_mode()) {
        std::printf("skip: Windows Developer Mode is off (SetSDKVersion needs it)\n");
        return failures ? 1 : 77;
    }
    const UINT version = x2w_startup::agility_sdk_version(core.c_str());
    check(version >= 600, "(b) D3D12SDKVersion read from the image");
    wchar_t system[MAX_PATH]{};
    GetSystemDirectoryW(system, MAX_PATH);
    const UINT inbox = x2w_startup::agility_sdk_version((std::wstring(system) + L"\\D3D12Core.dll").c_str());
    if (inbox >= version) {
        std::printf("skip: the in-box D3D12Core.dll (%u) is not older than %u\n", inbox, version);
        return failures ? 1 : 77;
    }

    if (!no_select) SetEnvironmentVariableW(L"X2W_D3D12_AGILITY", dir.c_str());
    if (mode == L"--entry") return argc > 4 ? entry(argv[3], argv[4], core) : 2;
    const HRESULT selected = x2w_startup::select_agility_sdk();
    if (selected == E_NOINTERFACE || selected == E_NOTIMPL) {
        std::printf("skip: no SDK configuration interface on this Windows (0x%08lx)\n", static_cast<unsigned long>(selected));
        return failures ? 1 : 77;
    }
    ID3D12Device* device = nullptr;
    const HRESULT created = D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device));
    if (FAILED(created)) {
        std::printf("skip: no D3D12 device (0x%08lx)\n", static_cast<unsigned long>(created));
        return failures ? 1 : 77;
    }
    std::printf("SetSDKVersion -> 0x%08lx (version %u, in-box %u)\n", static_cast<unsigned long>(selected), version, inbox);
    check(selected == S_OK, mode == L"--child" ? "(e) the child selects for itself" : "(b) select_agility_sdk succeeded");
    check(runs_on(core), mode == L"--child" ? "(e) the child's device runs on the selected D3D12Core.dll"
                                            : "(b) the device runs on the selected D3D12Core.dll");

    if (mode != L"--child") {
        // (c) A second stand-in calling again must not change the runtime under the existing device.
        const HRESULT again = x2w_startup::select_agility_sdk();
        check(again == S_FALSE, "(c) a second call is a no-op");
        check(device->GetDeviceRemovedReason() == S_OK, "(c) the device is not removed");
        // (e) The child inherits this environment, X2W_D3D12_AGILITY included, but not the guard.
        if (!no_select) check(run_child(dir) == 0, "(e) a child process selects for itself");
    }
    device->Release();
    std::printf("startup_agility_sdk_check: %d failed\n", failures);
    return failures ? 1 : 0;
}
