// The input view-token refusal table (src/startup_stubs/input_view_token.h), with no device.
// Every sentence is one row, and a complete buffer view or constant-buffer view is not refused.
// --mutate <name> expects one guard to be gone. Each mutated run must fail:
//   short-srv   a 39-byte shader-resource description binds
//   short-cbv   an 11-byte constant-buffer description binds
//   wrapper     a pointer that is not a wrapper is "not a resource"
//   placement   a copied resource with no desktop object is "no desktop resource"
//   depth       a depth view is an unrecognized slot
//   wrong-kind  a wrapper of another kind is "not a wrapper"
//   bind        a buffer view of a desktop resource keeps the historical sentence
#include "startup_stubs/input_view_token.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int failures = 0;
const char* mutation = "";

const char* NOT_WRAPPER = "an input view token's resource is not a wrapper";
const char* NOT_RESOURCE = "an input view token names an object that is not a resource";
const char* TRUNC_SRV = "an input view token has a truncated shader resource view";
const char* TRUNC_CBV = "an input view token has a truncated constant buffer view";
const char* PLACED = "an input view token's placed or copied resource has no desktop backing";
const char* NO_DESKTOP = "an input view token has no desktop resource";
const char* RENDER = "an input view token is a render or depth view";
const char* UNRECOGNIZED = "an input view token has an unrecognized slot";
const char* HISTORICAL = "an input view token is not a buffer view of a desktop resource";

bool mutated(const char* name)
{
    return std::strcmp(mutation, name) == 0;
}

bool same(const char* got, const char* expected)
{
    if (got == nullptr || expected == nullptr) return got == expected;
    return std::strcmp(got, expected) == 0;
}

void check(const char* name, const char* got, const char* expected)
{
    if (same(got, expected)) return;
    ++failures;
    std::printf("FAIL %s: got \"%s\", expected \"%s\"\n", name, got ? got : "(bind)", expected ? expected : "(bind)");
}

InputViewTokenSource buffer_source()
{
    InputViewTokenSource source;
    source.known = true;
    source.slot = 18;
    source.desc_bytes = 40;
    source.view_dimension = 1;
    source.resource_pointer = true;
    source.owner_is_wrapper = true;
    source.owner_is_resource = true;
    source.desktop = true;
    source.placement = 0;
    return source;
}

const char* decide(const InputViewTokenSource& source)
{
    return input_view_token_refusal(input_view_token_facts(source));
}

const char* buggy(const char* name, const char* reason)
{
    if (!mutated(name)) return reason;
    if (std::strcmp(name, "short-srv") == 0 || std::strcmp(name, "short-cbv") == 0) return nullptr;
    if (std::strcmp(name, "wrapper") == 0) return NOT_RESOURCE;
    if (std::strcmp(name, "placement") == 0) return NO_DESKTOP;
    if (std::strcmp(name, "depth") == 0) return UNRECOGNIZED;
    if (std::strcmp(name, "wrong-kind") == 0) return NOT_WRAPPER;
    if (std::strcmp(name, "bind") == 0) return HISTORICAL;
    return reason;
}

void row(const char* name, InputViewTokenSource source, const char* reason)
{
    check(name, decide(source), buggy(name, reason));
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--mutate") == 0 &&
        (std::strcmp(argv[2], "short-srv") == 0 || std::strcmp(argv[2], "short-cbv") == 0 ||
         std::strcmp(argv[2], "wrapper") == 0 || std::strcmp(argv[2], "placement") == 0 ||
         std::strcmp(argv[2], "depth") == 0 || std::strcmp(argv[2], "wrong-kind") == 0 ||
         std::strcmp(argv[2], "bind") == 0)) {
        mutation = argv[2];
    } else if (argc != 1) {
        std::printf("usage: startup_input_view_token_check [--mutate short-srv|short-cbv|wrapper|placement|depth|wrong-kind|bind]\n");
        return 2;
    }

    InputViewTokenSource unknown;
    row("unknown", unknown, "an input view token is unknown");

    InputViewTokenSource sampler = buffer_source();
    sampler.slot = 22;
    row("sampler", sampler, "an input view token is a sampler");

    InputViewTokenSource uav = buffer_source();
    uav.slot = 19;
    row("uav", uav, "an input view token is an unordered access view");

    InputViewTokenSource render = buffer_source();
    render.slot = 20;
    row("render", render, RENDER);

    InputViewTokenSource depth = buffer_source();
    depth.slot = 21;
    row("depth", depth, RENDER);

    InputViewTokenSource short_cbv = buffer_source();
    short_cbv.slot = 17;
    short_cbv.desc_bytes = 11;
    row("short-cbv", short_cbv, TRUNC_CBV);

    InputViewTokenSource cbv = short_cbv;
    cbv.desc_bytes = 12;
    row("cbv", cbv, nullptr);

    InputViewTokenSource other = buffer_source();
    other.slot = 16;
    row("other-slot", other, UNRECOGNIZED);

    InputViewTokenSource short_srv = buffer_source();
    short_srv.desc_bytes = 39;
    row("short-srv", short_srv, TRUNC_SRV);

    InputViewTokenSource texture = buffer_source();
    texture.view_dimension = 4;
    row("texture", texture, HISTORICAL);

    InputViewTokenSource bare = buffer_source();
    bare.resource_pointer = false;
    bare.owner_is_wrapper = false;
    bare.owner_is_resource = false;
    bare.desktop = false;
    row("null-resource", bare, NOT_WRAPPER);

    InputViewTokenSource not_wrapper = buffer_source();
    not_wrapper.owner_is_wrapper = false;
    not_wrapper.owner_is_resource = false;
    not_wrapper.desktop = false;
    row("wrapper", not_wrapper, NOT_WRAPPER);

    InputViewTokenSource wrong_kind = buffer_source();
    wrong_kind.owner_is_resource = false;
    wrong_kind.desktop = false;
    row("wrong-kind", wrong_kind, NOT_RESOURCE);

    InputViewTokenSource placed = buffer_source();
    placed.desktop = false;
    placed.placement = 1;
    row("placed", placed, PLACED);

    InputViewTokenSource copied = buffer_source();
    copied.desktop = false;
    copied.placement = 2;
    row("placement", copied, PLACED);

    InputViewTokenSource none = buffer_source();
    none.desktop = false;
    row("no-desktop", none, NO_DESKTOP);

    row("bind", buffer_source(), nullptr);

    InputViewTokenSource aliased = buffer_source();
    aliased.placement = 1;
    row("aliased-buffer", aliased, nullptr);

    InputViewTokenSource copied_desktop = buffer_source();
    copied_desktop.placement = 2;
    row("copied-buffer", copied_desktop, nullptr);

    if (failures) {
        std::printf("%d input view token checks failed\n", failures);
        return 1;
    }
    std::printf("input view token table: 12 refusals, buffer and constant-buffer views bind\n");
    return 0;
}
