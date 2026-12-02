// Portable C++17 unit and header-mutation tests for
// input_view_token_facts and input_view_token_refusal
// (src/startup_stubs/input_view_token.h, Refs #1149).
//
// The header decides what an input view token resolves to
// before a compute or indirect buffer bind: a constant-buffer
// view and a buffer shader-resource view of a desktop
// resource bind (refusal returns nullptr), and every other
// token is refused with the sentence for the shape that
// failed, in a fixed precedence order. It needs no device, no
// loader and no title data: every case below is pure integer
// and pointer-flag work over in-memory facts, so it compiles
// and runs with any C++17 compiler. No temporary files are
// used, and every constant the cases share is static
// constexpr, so no lambda-capture constant rule can bite
// under MSVC.
//
// Usage: input_view_token_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a
// WILL_FAIL mutation control fails loudly instead of passing
// silently.
#include "startup_stubs/input_view_token.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

int g_failures = 0;

static constexpr const char* kUnknown = "an input view token is unknown";
static constexpr const char* kSampler = "an input view token is a sampler";
static constexpr const char* kUav = "an input view token is an unordered access view";
static constexpr const char* kRenderDepth = "an input view token is a render or depth view";
static constexpr const char* kTruncCbv = "an input view token has a truncated constant buffer view";
static constexpr const char* kUnrecognized = "an input view token has an unrecognized slot";
static constexpr const char* kTruncSrv = "an input view token has a truncated shader resource view";
static constexpr const char* kNotBuffer =
    "an input view token is not a buffer view of a desktop resource";
static constexpr const char* kNotWrapper = "an input view token's resource is not a wrapper";
static constexpr const char* kNotResource = "an input view token names an object that is not a resource";
static constexpr const char* kPlaced = "an input view token's placed or copied resource has no desktop backing";
static constexpr const char* kNoDesktop = "an input view token has no desktop resource";

void expect_u32(const char* name, std::uint32_t got, std::uint32_t want, const char* what)
{
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: %s: got %u, expected %u\n", name, what, got, want);
        ++g_failures;
    }
}

void expect_bool(const char* name, bool got, bool want, const char* what)
{
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s: %s: got %d, expected %d\n", name, what,
                     static_cast<int>(got), static_cast<int>(want));
        ++g_failures;
    }
}

void expect_refusal(const char* name, const InputViewTokenSource& source, const char* want,
                    const char* what)
{
    const InputViewTokenFacts facts = input_view_token_facts(source);
    const char* got = input_view_token_refusal(facts);
    const bool same = (got == nullptr && want == nullptr) ||
                      (got != nullptr && want != nullptr && std::strcmp(got, want) == 0);
    if (!same) {
        std::fprintf(stderr, "FAIL: %s: %s: got \"%s\", expected \"%s\"\n", name, what,
                     got != nullptr ? got : "(bind)", want != nullptr ? want : "(bind)");
        ++g_failures;
    }
}

// A valid buffer shader-resource view of a desktop resource:
// known, slot 18, 40 descriptor bytes, buffer dimension,
// a resource pointer, a wrapper that is a resource, and a
// desktop object, with no placement.
InputViewTokenSource valid_srv_source()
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

// ------------------------------------------------------ facts_passthrough

bool facts_passthrough()
{
    const char* name = "facts_passthrough";
    // A default source gives default facts: nothing known,
    // no slot, no descriptor, no dimension, no pointer, no
    // wrapper, no resource, no desktop, no placement.
    const InputViewTokenSource blank;
    const InputViewTokenFacts blank_facts = input_view_token_facts(blank);
    expect_bool(name, blank_facts.known, false, "a default source to be unknown");
    expect_u32(name, blank_facts.slot, 0, "a default source to have slot 0");
    expect_u32(name, blank_facts.desc_bytes, 0, "a default source to have 0 descriptor bytes");
    expect_u32(name, blank_facts.view_dimension, 0, "a default source to have dimension 0");
    expect_bool(name, blank_facts.resource_pointer, false, "a default source to have no resource pointer");
    expect_bool(name, blank_facts.wrapper, false, "a default source to have no wrapper");
    expect_bool(name, blank_facts.resource, false, "a default source to have no resource");
    expect_bool(name, blank_facts.desktop, false, "a default source to have no desktop object");
    expect_u32(name, blank_facts.placement, 0, "a default source to have placement 0");
    // The plain fields pass through unchanged, even when the
    // combined fields stay false.
    InputViewTokenSource source;
    source.known = true;
    source.slot = 22;
    source.desc_bytes = 11;
    source.view_dimension = 4;
    source.resource_pointer = true;
    source.owner_is_wrapper = false;
    source.owner_is_resource = false;
    source.desktop = false;
    source.placement = 3;
    const InputViewTokenFacts facts = input_view_token_facts(source);
    expect_bool(name, facts.known, true, "known to pass through");
    expect_u32(name, facts.slot, 22, "slot to pass through");
    expect_u32(name, facts.desc_bytes, 11, "desc_bytes to pass through");
    expect_u32(name, facts.view_dimension, 4, "view_dimension to pass through");
    expect_bool(name, facts.resource_pointer, true, "resource_pointer to pass through");
    expect_bool(name, facts.wrapper, false, "wrapper to be false for a non-wrapper owner");
    expect_bool(name, facts.resource, false, "resource to be false for a non-wrapper owner");
    expect_bool(name, facts.desktop, false, "desktop to be false for a non-resource");
    expect_u32(name, facts.placement, 3, "placement to pass through");
    // Placement passes through for a desktop resource too,
    // and the combined fields follow the owner flags.
    InputViewTokenSource placed = valid_srv_source();
    placed.placement = 2;
    const InputViewTokenFacts placed_facts = input_view_token_facts(placed);
    expect_u32(name, placed_facts.placement, 2, "placement 2 to pass through for a valid view");
    expect_bool(name, placed_facts.wrapper, true, "wrapper to be true for a wrapper owner");
    expect_bool(name, placed_facts.resource, true, "resource to be true for a wrapper resource");
    expect_bool(name, placed_facts.desktop, true, "desktop to be true for a desktop resource");
    return true;
}

// ------------------------------------------------- facts_wrapper_resource

bool facts_wrapper_resource()
{
    const char* name = "facts_wrapper_resource";
    // resource is wrapper && owner_is_resource, and desktop
    // is resource && desktop: a desktop flag on its own, a
    // resource flag on a non-wrapper, and a wrapper of
    // another kind all give no resource and no desktop.
    struct Row {
        bool wrapper;
        bool owner_is_resource;
        bool desktop_source;
        bool want_resource;
        bool want_desktop;
    };
    static constexpr Row kRows[] = {
        {false, false, false, false, false},
        {false, false, true, false, false},
        {false, true, false, false, false},
        {false, true, true, false, false},
        {true, false, false, false, false},
        {true, false, true, false, false},
        {true, true, false, true, false},
        {true, true, true, true, true},
    };
    for (const Row& row : kRows) {
        InputViewTokenSource source;
        source.known = true;
        source.slot = 18;
        source.desc_bytes = 40;
        source.view_dimension = 1;
        source.resource_pointer = true;
        source.owner_is_wrapper = row.wrapper;
        source.owner_is_resource = row.owner_is_resource;
        source.desktop = row.desktop_source;
        source.placement = 0;
        const InputViewTokenFacts facts = input_view_token_facts(source);
        expect_bool(name, facts.wrapper, row.wrapper, "wrapper to follow owner_is_wrapper");
        expect_bool(name, facts.resource, row.want_resource,
                    "resource to be wrapper && owner_is_resource");
        expect_bool(name, facts.desktop, row.want_desktop, "desktop to be resource && desktop");
    }
    return true;
}

// ---------------------------------------------------- unknown_precedence

bool unknown_precedence()
{
    const char* name = "unknown_precedence";
    // !known is checked first: an unknown token is refused
    // as unknown no matter which slot, size, dimension or
    // ownership shape it also carries.
    expect_refusal(name, InputViewTokenSource(), kUnknown, "a default source to be unknown");
    InputViewTokenSource sampler = valid_srv_source();
    sampler.known = false;
    sampler.slot = 22;
    expect_refusal(name, sampler, kUnknown, "an unknown sampler to be unknown, not a sampler");
    InputViewTokenSource uav = valid_srv_source();
    uav.known = false;
    uav.slot = 19;
    expect_refusal(name, uav, kUnknown, "an unknown unordered access view to be unknown");
    InputViewTokenSource cbv = valid_srv_source();
    cbv.known = false;
    cbv.slot = 17;
    cbv.desc_bytes = 11;
    expect_refusal(name, cbv, kUnknown, "an unknown truncated constant-buffer view to be unknown");
    InputViewTokenSource srv = valid_srv_source();
    srv.known = false;
    srv.desc_bytes = 39;
    srv.view_dimension = 0;
    srv.resource_pointer = false;
    srv.owner_is_wrapper = false;
    srv.owner_is_resource = false;
    srv.desktop = false;
    srv.placement = 1;
    expect_refusal(name, srv, kUnknown,
                   "an unknown truncated non-buffer non-wrapper view to be unknown");
    return true;
}

// ------------------------------------------------------------ slot_kinds

bool slot_kinds()
{
    const char* name = "slot_kinds";
    // Slots 22, 19, 20 and 21 are refused with their own
    // sentence before any size, dimension or ownership
    // guard is reached, so a sampler with no descriptor
    // bytes and no dimension is still a sampler.
    InputViewTokenSource sampler = valid_srv_source();
    sampler.slot = 22;
    sampler.desc_bytes = 0;
    sampler.view_dimension = 0;
    sampler.resource_pointer = false;
    sampler.owner_is_wrapper = false;
    expect_refusal(name, sampler, kSampler, "slot 22 to be a sampler");
    InputViewTokenSource uav = valid_srv_source();
    uav.slot = 19;
    uav.desc_bytes = 0;
    uav.view_dimension = 0;
    expect_refusal(name, uav, kUav, "slot 19 to be an unordered access view");
    InputViewTokenSource render = valid_srv_source();
    render.slot = 20;
    render.desc_bytes = 0;
    render.view_dimension = 0;
    expect_refusal(name, render, kRenderDepth, "slot 20 to be a render or depth view");
    InputViewTokenSource depth = valid_srv_source();
    depth.slot = 21;
    depth.desc_bytes = 0;
    depth.view_dimension = 0;
    expect_refusal(name, depth, kRenderDepth, "slot 21 to be a render or depth view");
    return true;
}

// ---------------------------------------------------------- cbv_boundary

bool cbv_boundary()
{
    const char* name = "cbv_boundary";
    // Slot 17 is a constant-buffer view: fewer than 12
    // descriptor bytes is truncated, 12 bytes binds. The
    // constant-buffer branch returns before the dimension
    // and ownership guards, so a truncated view is refused
    // even with a non-buffer dimension and no wrapper, and
    // a 12-byte view binds even with a non-buffer dimension.
    InputViewTokenSource short_cbv = valid_srv_source();
    short_cbv.slot = 17;
    short_cbv.desc_bytes = 0;
    expect_refusal(name, short_cbv, kTruncCbv, "a 0-byte constant-buffer view to be truncated");
    short_cbv.desc_bytes = 11;
    short_cbv.view_dimension = 0;
    short_cbv.resource_pointer = false;
    short_cbv.owner_is_wrapper = false;
    expect_refusal(name, short_cbv, kTruncCbv,
                   "an 11-byte constant-buffer view to be truncated before the dimension guard");
    InputViewTokenSource cbv = valid_srv_source();
    cbv.slot = 17;
    cbv.desc_bytes = 12;
    expect_refusal(name, cbv, nullptr, "a 12-byte constant-buffer view to bind");
    cbv.desc_bytes = 13;
    expect_refusal(name, cbv, nullptr, "a 13-byte constant-buffer view to bind");
    cbv.desc_bytes = 40;
    cbv.view_dimension = 0;
    cbv.resource_pointer = false;
    cbv.owner_is_wrapper = false;
    expect_refusal(name, cbv, nullptr,
                   "a 40-byte constant-buffer view to bind without the dimension or wrapper guards");
    return true;
}

// ------------------------------------------------------- unrecognized_slot

bool unrecognized_slot()
{
    const char* name = "unrecognized_slot";
    // Any slot other than 17, 18, 19, 20, 21 or 22 is
    // unrecognized, with an otherwise valid shader-resource
    // shape. The slot check runs before the shader-resource
    // truncation guard, so a short description in slot 16
    // is unrecognized, not truncated, and before the
    // dimension guard, so slot 0 with dimension 0 is
    // unrecognized, not a non-buffer view.
    static constexpr std::uint32_t kSlots[] = {0, 1, 16, 23, 100};
    for (const std::uint32_t slot : kSlots) {
        InputViewTokenSource source = valid_srv_source();
        source.slot = slot;
        expect_refusal(name, source, kUnrecognized, "an unlisted slot to be unrecognized");
    }
    InputViewTokenSource max_slot = valid_srv_source();
    max_slot.slot = std::numeric_limits<std::uint32_t>::max();
    expect_refusal(name, max_slot, kUnrecognized, "the largest slot value to be unrecognized");
    InputViewTokenSource short_other = valid_srv_source();
    short_other.slot = 16;
    short_other.desc_bytes = 39;
    expect_refusal(name, short_other, kUnrecognized,
                   "slot 16 with 39 bytes to be unrecognized before the truncation guard");
    InputViewTokenSource flat = valid_srv_source();
    flat.slot = 0;
    flat.view_dimension = 0;
    expect_refusal(name, flat, kUnrecognized,
                   "slot 0 with dimension 0 to be unrecognized before the dimension guard");
    return true;
}

// --------------------------------------------------------- srv_truncation

bool srv_truncation()
{
    const char* name = "srv_truncation";
    // Slot 18 is a shader-resource view: fewer than 40
    // descriptor bytes is truncated, 40 bytes passes this
    // guard and reaches the next one. Truncation runs before
    // the dimension and wrapper guards, so a 39-byte view
    // with dimension 0 and no wrapper is truncated.
    InputViewTokenSource short_srv = valid_srv_source();
    short_srv.desc_bytes = 0;
    expect_refusal(name, short_srv, kTruncSrv, "a 0-byte shader-resource view to be truncated");
    short_srv.desc_bytes = 39;
    short_srv.view_dimension = 0;
    short_srv.resource_pointer = false;
    short_srv.owner_is_wrapper = false;
    expect_refusal(name, short_srv, kTruncSrv,
                   "a 39-byte shader-resource view to be truncated before the dimension guard");
    InputViewTokenSource boundary = valid_srv_source();
    boundary.desc_bytes = 40;
    boundary.view_dimension = 0;
    expect_refusal(name, boundary, kNotBuffer,
                   "a 40-byte shader-resource view to pass truncation and reach the dimension guard");
    boundary.desc_bytes = 41;
    expect_refusal(name, boundary, kNotBuffer,
                   "a 41-byte shader-resource view to pass truncation and reach the dimension guard");
    return true;
}

// --------------------------------------------------- non_buffer_dimension

bool non_buffer_dimension()
{
    const char* name = "non_buffer_dimension";
    // A shader-resource view whose dimension is not 1 (the
    // buffer dimension) keeps the historical sentence. The
    // dimension guard runs before the wrapper, resource and
    // desktop guards, so a non-buffer view with no wrapper,
    // no resource and no desktop backing is still refused
    // as a non-buffer view.
    static constexpr std::uint32_t kDimensions[] = {0, 2, 4};
    for (const std::uint32_t dimension : kDimensions) {
        InputViewTokenSource source = valid_srv_source();
        source.view_dimension = dimension;
        expect_refusal(name, source, kNotBuffer, "a non-buffer dimension to keep the historical sentence");
    }
    InputViewTokenSource max_dimension = valid_srv_source();
    max_dimension.view_dimension = std::numeric_limits<std::uint32_t>::max();
    expect_refusal(name, max_dimension, kNotBuffer, "the largest dimension to keep the historical sentence");
    InputViewTokenSource bare = valid_srv_source();
    bare.view_dimension = 0;
    bare.resource_pointer = false;
    bare.owner_is_wrapper = false;
    bare.owner_is_resource = false;
    bare.desktop = false;
    bare.placement = 1;
    expect_refusal(name, bare, kNotBuffer,
                   "a non-buffer view with no wrapper to be refused before the wrapper guard");
    return true;
}

// ---------------------------------------------------------- wrapper_guard

bool wrapper_guard()
{
    const char* name = "wrapper_guard";
    // A buffer view needs a resource pointer and a wrapper:
    // either one missing refuses the token as not a wrapper.
    // The wrapper guard runs before the resource guard, so
    // a view with a pointer but no wrapper is refused as
    // not a wrapper even when its owner is also not a
    // resource, and before the desktop guards, so a view
    // with neither is refused as not a wrapper even with
    // placement 1 and no desktop backing.
    InputViewTokenSource no_pointer = valid_srv_source();
    no_pointer.resource_pointer = false;
    expect_refusal(name, no_pointer, kNotWrapper, "a view with no resource pointer to be not a wrapper");
    InputViewTokenSource no_wrapper = valid_srv_source();
    no_wrapper.owner_is_wrapper = false;
    no_wrapper.owner_is_resource = true;
    expect_refusal(name, no_wrapper, kNotWrapper,
                   "a view whose owner is not a wrapper to be not a wrapper before the resource guard");
    InputViewTokenSource neither = valid_srv_source();
    neither.resource_pointer = false;
    neither.owner_is_wrapper = false;
    neither.owner_is_resource = false;
    neither.desktop = false;
    neither.placement = 1;
    expect_refusal(name, neither, kNotWrapper,
                   "a view with neither pointer nor wrapper to be not a wrapper before the desktop guard");
    return true;
}

// --------------------------------------------------------- resource_guard

bool resource_guard()
{
    const char* name = "resource_guard";
    // A wrapper of another kind is not a resource: the
    // pointer is present and the owner is a wrapper, but
    // owner_is_resource is false. The resource guard runs
    // before the desktop guards, so the token is refused as
    // not a resource even with a desktop flag in the source
    // and even with placement 1 or 2 and no desktop object.
    InputViewTokenSource wrong_kind = valid_srv_source();
    wrong_kind.owner_is_resource = false;
    wrong_kind.desktop = true;
    expect_refusal(name, wrong_kind, kNotResource,
                   "a wrapper of another kind to be not a resource");
    wrong_kind.desktop = false;
    wrong_kind.placement = 1;
    expect_refusal(name, wrong_kind, kNotResource,
                   "a wrapper of another kind with placement 1 to be not a resource before the desktop guard");
    wrong_kind.placement = 2;
    expect_refusal(name, wrong_kind, kNotResource,
                   "a wrapper of another kind with placement 2 to be not a resource before the desktop guard");
    return true;
}

// ------------------------------------------------------- desktop_placement

bool desktop_placement()
{
    const char* name = "desktop_placement";
    // A resource with no desktop object is refused, and the
    // sentence depends on placement: 1 (aliased buffer) and
    // 2 (copied buffer) name the placed or copied resource,
    // while 0 (none) and 3 (any other placement) use the
    // plain no-desktop sentence.
    InputViewTokenSource none = valid_srv_source();
    none.desktop = false;
    none.placement = 0;
    expect_refusal(name, none, kNoDesktop, "placement 0 with no desktop object to have no desktop resource");
    InputViewTokenSource aliased = valid_srv_source();
    aliased.desktop = false;
    aliased.placement = 1;
    expect_refusal(name, aliased, kPlaced, "placement 1 with no desktop object to have no desktop backing");
    InputViewTokenSource copied = valid_srv_source();
    copied.desktop = false;
    copied.placement = 2;
    expect_refusal(name, copied, kPlaced, "placement 2 with no desktop object to have no desktop backing");
    InputViewTokenSource other = valid_srv_source();
    other.desktop = false;
    other.placement = 3;
    expect_refusal(name, other, kNoDesktop, "placement 3 with no desktop object to have no desktop resource");
    InputViewTokenSource max_placement = valid_srv_source();
    max_placement.desktop = false;
    max_placement.placement = std::numeric_limits<std::uint32_t>::max();
    expect_refusal(name, max_placement, kNoDesktop,
                   "the largest placement with no desktop object to have no desktop resource");
    return true;
}

// ------------------------------------------------------------ valid_views

bool valid_views()
{
    const char* name = "valid_views";
    // A constant-buffer view of 12 bytes binds, and a
    // buffer shader-resource view of a desktop resource
    // binds: 40 bytes, buffer dimension, a resource pointer,
    // a wrapper that is a resource, and a desktop object.
    // Placement 1 or 2 binds too once the desktop object is
    // present.
    InputViewTokenSource cbv = valid_srv_source();
    cbv.slot = 17;
    cbv.desc_bytes = 12;
    expect_refusal(name, cbv, nullptr, "a 12-byte constant-buffer view to bind");
    cbv.desc_bytes = 100;
    expect_refusal(name, cbv, nullptr, "a 100-byte constant-buffer view to bind");
    expect_refusal(name, valid_srv_source(), nullptr, "a buffer view of a desktop resource to bind");
    InputViewTokenSource wide = valid_srv_source();
    wide.desc_bytes = 41;
    expect_refusal(name, wide, nullptr, "a 41-byte buffer view of a desktop resource to bind");
    InputViewTokenSource aliased = valid_srv_source();
    aliased.placement = 1;
    expect_refusal(name, aliased, nullptr, "an aliased buffer view with a desktop object to bind");
    InputViewTokenSource copied = valid_srv_source();
    copied.placement = 2;
    expect_refusal(name, copied, nullptr, "a copied buffer view with a desktop object to bind");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"facts_passthrough", facts_passthrough},
    {"facts_wrapper_resource", facts_wrapper_resource},
    {"unknown_precedence", unknown_precedence},
    {"slot_kinds", slot_kinds},
    {"cbv_boundary", cbv_boundary},
    {"unrecognized_slot", unrecognized_slot},
    {"srv_truncation", srv_truncation},
    {"non_buffer_dimension", non_buffer_dimension},
    {"wrapper_guard", wrapper_guard},
    {"resource_guard", resource_guard},
    {"desktop_placement", desktop_placement},
    {"valid_views", valid_views},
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
        std::fprintf(stderr, "FAIL: usage: input_view_token_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: input_view_token_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: input_view_token_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: input_view_token_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
