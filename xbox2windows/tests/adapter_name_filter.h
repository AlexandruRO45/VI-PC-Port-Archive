#pragma once

#include <windows.h>
#include <cstdio>
#include <cwchar>
#include <iterator>

// Hardware fixtures match XBOX2WINDOWS_ADAPTER against the DXGI description.
class AdapterNameFilter {
public:
    static constexpr char overlong_message[] = "XBOX2WINDOWS_ADAPTER is longer than 127 characters\n";
    static constexpr char no_match_prefix[] = "No D3D12 hardware adapter matches XBOX2WINDOWS_ADAPTER=";

    // The CRT-free wave fixture uses these accessors with its own output and comparison routines.
    bool read_name()
    {
        length = GetEnvironmentVariableW(L"XBOX2WINDOWS_ADAPTER", name, static_cast<DWORD>(std::size(name)));
        return length < std::size(name);
    }

    const wchar_t* value() const { return length ? name : L""; }

    bool read()
    {
        if (read_name()) return true;
        std::fputs(overlong_message, stderr);
        return false;
    }

    bool matches(const wchar_t* description) const
    {
        if (!length) return true;
        for (const wchar_t* p = description; *p; ++p)
            if (_wcsnicmp(p, name, length) == 0) return true;
        return false;
    }

    int no_match() const
    {
        if (!length) return 77;
        std::fprintf(stderr, "%s%ls\n", no_match_prefix, name);
        return 4;
    }

private:
    wchar_t name[128]{};
    DWORD length = 0;
};
