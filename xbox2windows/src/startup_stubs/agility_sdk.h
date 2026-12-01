// Experimental (docs/startup-runtime.md): X2W_D3D12_AGILITY=<directory of an Agility SDK D3D12Core.dll> selects
// that runtime before the first D3D12 device of the process, through ID3D12SDKConfiguration::SetSDKVersion. The
// title executable exports no D3D12SDKVersion, so the usual app-local route is not available. SetSDKVersion works
// only in Windows Developer Mode, only before the first device (later it removes the device), and takes a path
// relative to the process executable. Each stand-in that creates a device calls select_agility_sdk() first; the
// first call in the process decides, and a later call (another stand-in DLL, another thread) waits for that decision
// and then does nothing. A failure is logged and the in-box runtime stays in use. Unset, nothing is read or called.
#pragma once

#include "startup_stubs/local_log.h"

#include <windows.h>
#include <d3d12.h>

#include <cstring>
#include <cwchar>
#include <string>
#include <vector>

namespace x2w_startup {

// CLSID_D3D12SDKConfiguration (d3d12.h), defined here so the stand-ins need no dxguid.lib.
inline constexpr GUID agility_sdk_configuration_clsid = {0x7cda6aca, 0xa03e, 0x49c8, {0x94, 0x58, 0x03, 0x34, 0xd2, 0x0e, 0x07, 0xce}};

// The relative path from directory `from` to directory `to` (both absolute, no trailing separator needed), with a
// trailing backslash, as SetSDKVersion wants it. Components compare without case. Empty when the two have no common
// root (another drive or share).
inline std::wstring agility_relative_path(std::wstring from, std::wstring to)
{
    const auto split = [](std::wstring path) {
        for (auto& c : path)
            if (c == L'/') c = L'\\';
        std::vector<std::wstring> parts;
        std::size_t at = 0;
        while (at <= path.size()) {
            const std::size_t end = path.find(L'\\', at);
            const std::wstring part = path.substr(at, end == std::wstring::npos ? std::wstring::npos : end - at);
            if (!part.empty() && part != L".") parts.push_back(part);
            if (end == std::wstring::npos) break;
            at = end + 1;
        }
        return parts;
    };
    const auto a = split(std::move(from)), b = split(std::move(to));
    std::size_t common = 0;
    while (common < a.size() && common < b.size() && _wcsicmp(a[common].c_str(), b[common].c_str()) == 0) ++common;
    if (common == 0) return {};
    std::wstring relative;
    for (std::size_t i = common; i < a.size(); ++i) relative += L"..\\";
    for (std::size_t i = common; i < b.size(); ++i) relative += b[i] + L"\\";
    return relative.empty() ? L".\\" : relative;
}

// The D3D12SDKVersion export of a D3D12Core.dll, read from the image mapped as a resource (no code runs). 0 if absent.
inline UINT agility_sdk_version(const wchar_t* core) noexcept
{
    HMODULE mapped = LoadLibraryExW(core, nullptr, LOAD_LIBRARY_AS_IMAGE_RESOURCE | LOAD_LIBRARY_AS_DATAFILE);
    if (!mapped) return 0;
    const auto* base = reinterpret_cast<const unsigned char*>(reinterpret_cast<ULONG_PTR>(mapped) & ~ULONG_PTR{3});
    UINT version = 0;
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    // The headers are in the first page of a mapped image.
    if (dos->e_magic == IMAGE_DOS_SIGNATURE && dos->e_lfanew > 0 &&
        static_cast<std::size_t>(dos->e_lfanew) + sizeof(IMAGE_NT_HEADERS64) <= 4096) {
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
        const DWORD size = nt->OptionalHeader.SizeOfImage;
        const auto& dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
        if (nt->Signature == IMAGE_NT_SIGNATURE && nt->OptionalHeader.Magic == IMAGE_NT_OPTIONAL_HDR64_MAGIC &&
            dir.VirtualAddress && dir.VirtualAddress + sizeof(IMAGE_EXPORT_DIRECTORY) <= size) {
            const auto* exports = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + dir.VirtualAddress);
            const auto in_image = [size](DWORD rva, std::size_t bytes) { return rva && rva + bytes <= size; };
            if (in_image(exports->AddressOfNames, exports->NumberOfNames * 4ull) &&
                in_image(exports->AddressOfNameOrdinals, exports->NumberOfNames * 2ull) &&
                in_image(exports->AddressOfFunctions, exports->NumberOfFunctions * 4ull)) {
                const auto* names = reinterpret_cast<const DWORD*>(base + exports->AddressOfNames);
                const auto* ordinals = reinterpret_cast<const WORD*>(base + exports->AddressOfNameOrdinals);
                const auto* functions = reinterpret_cast<const DWORD*>(base + exports->AddressOfFunctions);
                for (DWORD i = 0; i < exports->NumberOfNames; ++i) {
                    if (!in_image(names[i], 16)) continue;
                    if (std::strcmp(reinterpret_cast<const char*>(base + names[i]), "D3D12SDKVersion") != 0) continue;
                    if (ordinals[i] < exports->NumberOfFunctions && in_image(functions[ordinals[i]], sizeof(UINT)))
                        std::memcpy(&version, base + functions[ordinals[i]], sizeof(UINT));
                    break;
                }
            }
        }
    }
    FreeLibrary(mapped);
    return version;
}

// `relative` in the ANSI code page, as SetSDKVersion takes it. False when a character has no exact form there (a
// best-fit or default character would name another directory). A UTF-8 ANSI code page converts every path exactly.
inline bool agility_narrow_path(const std::wstring& relative, char (&narrow)[MAX_PATH * 2]) noexcept
{
    const bool utf8 = GetACP() == CP_UTF8;  // WC_NO_BEST_FIT_CHARS and lpUsedDefaultChar are invalid for CP_UTF8
    BOOL lossy = FALSE;
    const int length = WideCharToMultiByte(CP_ACP, utf8 ? 0 : WC_NO_BEST_FIT_CHARS, relative.c_str(), -1, narrow,
                                           sizeof(narrow), nullptr, utf8 ? nullptr : &lossy);
    return length > 0 && !lossy;
}

// Call before every D3D12 device creation (and before D3D12GetDebugInterface). Returns S_FALSE when unset or already
// decided in this process, else the SetSDKVersion result (E_NOTIMPL or E_OUTOFMEMORY when it could not be called,
// E_FAIL without the process guard).
inline HRESULT select_agility_sdk() noexcept
{
    const DWORD saved = GetLastError();
    wchar_t directory[MAX_PATH];
    const DWORD length = GetEnvironmentVariableW(L"X2W_D3D12_AGILITY", directory, MAX_PATH);
    if (!length || length >= MAX_PATH) {
        SetLastError(saved);
        return S_FALSE;
    }
    // Process-wide once, across the stand-in DLLs and threads: a mutex named after this process (a child process
    // has another name). The first call creates it owned and releases it after the decision; a later call waits for
    // that and does nothing. The handle stays open, so the name lives as long as the process.
    wchar_t name[64];
    std::swprintf(name, sizeof(name) / sizeof(name[0]), L"Local\\x2w-d3d12-agility-%lu", GetCurrentProcessId());
    const HANDLE guard = CreateMutexW(nullptr, TRUE, name);
    const DWORD guard_error = GetLastError();
    if (!guard) {
        x2w_local::logf("x2w-d3d12 agility: no process guard (error %lu); the in-box runtime stays",
                        static_cast<unsigned long>(guard_error));
        SetLastError(saved);
        return E_FAIL;
    }
    if (guard_error == ERROR_ALREADY_EXISTS) {
        WaitForSingleObject(guard, INFINITE);  // the first call has decided once this returns
        ReleaseMutex(guard);
        CloseHandle(guard);
        static LONG logged;
        if (InterlockedExchange(&logged, 1) == 0)
            x2w_local::logf("x2w-d3d12 agility: already decided earlier in this process; nothing to do");
        SetLastError(saved);
        return S_FALSE;
    }
    HRESULT hr = E_NOTIMPL;
    try {
        std::wstring dir(directory, length);
        while (!dir.empty() && (dir.back() == L'\\' || dir.back() == L'/')) dir.pop_back();
        const std::wstring core = dir + L"\\D3D12Core.dll";
        const UINT version = agility_sdk_version(core.c_str());
        wchar_t exe[MAX_PATH];
        const DWORD exe_length = GetModuleFileNameW(nullptr, exe, MAX_PATH);
        std::wstring exe_dir(exe, exe_length && exe_length < MAX_PATH ? exe_length : 0);
        exe_dir.erase(exe_dir.find_last_of(L"\\/") == std::wstring::npos ? 0 : exe_dir.find_last_of(L"\\/"));
        // Only a path relative to the executable works: with an absolute one SetSDKVersion succeeds but device creation
        // then fails to load D3D12Core.dll. So the directory has to be on the executable's drive (a junction works
        // when the executable runs from a substituted drive).
        const std::wstring relative = agility_relative_path(exe_dir, dir);
        char narrow[MAX_PATH * 2]{};
        const bool narrowed = !relative.empty() && agility_narrow_path(relative, narrow);
        using GetInterface = HRESULT(WINAPI*)(REFCLSID, REFIID, void**);
        const HMODULE d3d12 = LoadLibraryW(L"d3d12.dll");
        const auto get_interface = d3d12 ? reinterpret_cast<GetInterface>(GetProcAddress(d3d12, "D3D12GetInterface")) : nullptr;
        if (!version) {
            x2w_local::logf("x2w-d3d12 agility: no D3D12SDKVersion in %ls; the in-box runtime stays", core.c_str());
        } else if (relative.empty()) {
            x2w_local::logf("x2w-d3d12 agility: %ls has no path relative to the executable (another drive?); the in-box "
                            "runtime stays", dir.c_str());
        } else if (!narrowed) {
            x2w_local::logf("x2w-d3d12 agility: the path to %ls has a character outside the ANSI code page; the in-box "
                            "runtime stays", dir.c_str());
        } else if (!get_interface) {
            x2w_local::logf("x2w-d3d12 agility: d3d12.dll has no D3D12GetInterface; the in-box runtime stays");
        } else {
            ID3D12SDKConfiguration* configuration = nullptr;
            hr = get_interface(agility_sdk_configuration_clsid, IID_PPV_ARGS(&configuration));
            if (SUCCEEDED(hr)) {
                hr = configuration->SetSDKVersion(version, narrow);
                configuration->Release();
            }
            // E_ACCESSDENIED / DXGI_ERROR_UNSUPPORTED: not in Developer Mode, or a device exists already.
            x2w_local::logf("x2w-d3d12 agility: SetSDKVersion(%u, \"%s\") -> 0x%08lx%s", version, narrow,
                            static_cast<unsigned long>(hr), SUCCEEDED(hr) ? "" : "; the in-box runtime stays");
        }
    } catch (...) {
        hr = E_OUTOFMEMORY;
        x2w_local::logf("x2w-d3d12 agility: out of memory; the in-box runtime stays");
    }
    ReleaseMutex(guard);  // the handle stays open (see above)
    SetLastError(saved);
    return hr;
}

}  // namespace x2w_startup
