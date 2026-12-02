// Unit and header-mutation tests for src/startup_stubs/mesh86_typed_vsharp.h: the V# word 3 checks that
// let slot 86 bind a buffer_load_format_x source from a descriptor table as an R32_UINT view.
//
// Usage: mesh86_typed_vsharp_check [<case>]   (no argument runs all cases)
// Every mismatch prints "FAIL: <case>: ..." to stderr and exits non-zero.
#include "startup_stubs/mesh86_typed_vsharp.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

using x2w_startup::mesh86_typed_dword_format;
using x2w_startup::mesh86_typed_identity_map;
using x2w_startup::mesh86_typed_linear;

namespace {
int failures = 0;

void expect(const char* name, bool ok, const char* what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s: %s\n", name, what);
        ++failures;
    }
}

std::uint32_t with_format(std::uint32_t format) { return 0xfacu | (format << 12); }

void identity_map(const char* n)
{
    expect(n, mesh86_typed_identity_map(0xfacu), "XYZW accepted");
    expect(n, mesh86_typed_identity_map(0xffffffacu), "upper bits ignored");
    expect(n, !mesh86_typed_identity_map(0xfadu), "DST_SEL_X = Y refused");
    expect(n, !mesh86_typed_identity_map(0x688u), "ZYX0 refused");
    expect(n, !mesh86_typed_identity_map(0u), "all-zero map refused");
}

void dword_formats(const char* n)
{
    for (std::uint32_t format : {20u, 21u, 22u})
        expect(n, mesh86_typed_dword_format(with_format(format)), "32-bit format accepted");
}

void other_formats(const char* n)
{
    for (std::uint32_t format : {0u, 1u, 19u, 23u, 56u, 77u, 127u})
        expect(n, !mesh86_typed_dword_format(with_format(format)), "non-32-bit format refused");
}

void linear_addressing(const char* n)
{
    expect(n, mesh86_typed_linear(0x00040000u, 0x31016facu), "stride 4, no swizzle, no thread ID accepted");
    expect(n, mesh86_typed_linear(0x7fffffffu, 0xff7fffffu), "other word 1 and word 3 bits ignored");
    expect(n, !mesh86_typed_linear(0x80040000u, 0x31016facu), "SWIZZLE_ENABLE refused");
    expect(n, !mesh86_typed_linear(0x00040000u, 0x31816facu), "ADD_TID_ENABLE refused");
}

void guest_words(const char* n)
{
    // Word 3 of the V#s the title synthesizes for root SRVs: 32_UINT and 32_FLOAT, identity map.
    for (std::uint32_t word3 : {0x11014facu, 0x31016facu}) {
        expect(n, mesh86_typed_identity_map(word3), "guest map accepted");
        expect(n, mesh86_typed_dword_format(word3), "guest format accepted");
        expect(n, mesh86_typed_linear(0u, word3), "guest word 3 adds no thread ID");
    }
}

struct Case {
    const char* name;
    void (*run)(const char*);
};

const Case cases[]{{"identity_map", identity_map},
                   {"dword_formats", dword_formats},
                   {"other_formats", other_formats},
                   {"linear_addressing", linear_addressing},
                   {"guest_words", guest_words}};
} // namespace

int main(int argc, char** argv)
{
    bool found = argc < 2;
    for (const auto& c : cases) {
        if (argc >= 2 && std::strcmp(argv[1], c.name)) continue;
        found = true;
        c.run(c.name);
    }
    if (!found) {
        std::fprintf(stderr, "FAIL: unknown case %s\n", argv[1]);
        return 2;
    }
    return failures ? 1 : 0;
}
