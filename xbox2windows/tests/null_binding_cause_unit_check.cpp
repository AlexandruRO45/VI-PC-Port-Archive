// Portable C++17 unit, truth-table, and header-mutation tests for
// x2w_local::classify_null_binding and NullCause
// (src/startup_stubs/null_binding_cause.h, Refs #1149).
//
// The header classifies why a translated draw bound a null
// descriptor, from nine boolean facts, with a strict precedence
// order: a buffer ring failure outranks a bound buffer, a bound
// buffer outranks an unreadable table entry and an unknown token,
// an unreadable table entry outranks an unknown token, an unknown
// token from a table outranks the texture wrapper and dimension
// checks, and only then do the texture and buffer paths decide.
// It needs no device, no loader and no title data: every case
// below is pure boolean arithmetic over in-memory facts, so it
// compiles and runs with any C++17 compiler. No temporary files
// are used, and no lambdas are used (so no lambda-capture constant
// rule can bite under MSVC).
//
// Usage: null_binding_cause_unit_check [--case] <case>
// (no argument runs all cases). Every mismatch prints
// "FAIL: <case>: ..." to stderr and exits non-zero, so a WILL_FAIL
// mutation control fails loudly instead of passing silently.
#include "startup_stubs/null_binding_cause.h"

#include <cstdio>
#include <cstring>

namespace {

using x2w_local::BindingFacts;
using x2w_local::NullCause;

int g_failures = 0;

const char* cause_name(NullCause cause)
{
    if (cause == NullCause::none) return "none";
    return x2w_local::null_cause_names[static_cast<int>(cause)];
}

void expect_true(const char* name, bool condition, const char* what)
{
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s: expected %s\n", name, what);
        ++g_failures;
    }
}

void expect_cause(const char* name, const BindingFacts& facts, NullCause expected,
                  const char* what)
{
    const NullCause got = x2w_local::classify_null_binding(facts);
    if (got != expected) {
        std::fprintf(stderr, "FAIL: %s: %s: got %s, expected %s\n", name, what,
                     cause_name(got), cause_name(expected));
        ++g_failures;
    }
}

// A valid texture binding: from a table, with a readable entry
// carrying a known view token for a resource wrapper of the
// shader's dimension.
BindingFacts valid_texture()
{
    BindingFacts f;
    f.texture = true;
    f.from_table = true;
    f.entry_readable = true;
    f.token_magic = true;
    f.token_known = true;
    f.resource_wrapper = true;
    f.dimension_matches = true;
    return f;
}

// A valid buffer binding: from a table, with a readable entry and
// a readable range bound.
BindingFacts valid_buffer()
{
    BindingFacts f;
    f.from_table = true;
    f.entry_readable = true;
    f.bound = true;
    return f;
}

// The precedence rules, written from the rule list in the header
// comment and the task (not by calling classify_null_binding):
// ring failure, then bound buffer, then unreadable table entry,
// then unknown token from a table, then the texture path, then
// the buffer path. The truth-table case compares this function
// against classify_null_binding over all 512 combinations of the
// nine boolean fields, and pins the per-cause totals below.
NullCause expected_null_binding(const BindingFacts& f)
{
    if (!f.texture && f.ring_failed) return NullCause::ring_full;
    if (!f.texture && f.bound) return NullCause::none;
    if (f.from_table && !f.entry_readable) return NullCause::table_entry;
    if (f.from_table && f.token_magic && !f.token_known) return NullCause::unknown_token;
    if (f.texture) {
        if (!f.token_magic) return NullCause::unknown_token;
        if (!f.resource_wrapper) return NullCause::texture_wrapper;
        if (f.dimension_matches) return NullCause::none;
        return NullCause::dimension_mismatch;
    }
    if (f.bound) return NullCause::none;
    return NullCause::buffer_unreadable;
}

// Build facts from a 9-bit mask. Bit order, lowest first:
// texture, from_table, entry_readable, token_magic, token_known,
// resource_wrapper, dimension_matches, bound, ring_failed.
BindingFacts facts_from_mask(int mask)
{
    BindingFacts f;
    f.texture = (mask & 1) != 0;
    f.from_table = (mask & 2) != 0;
    f.entry_readable = (mask & 4) != 0;
    f.token_magic = (mask & 8) != 0;
    f.token_known = (mask & 16) != 0;
    f.resource_wrapper = (mask & 32) != 0;
    f.dimension_matches = (mask & 64) != 0;
    f.bound = (mask & 128) != 0;
    f.ring_failed = (mask & 256) != 0;
    return f;
}

// ------------------------------------------------------- enum & labels

bool enum_label_contract()
{
    const char* name = "enum_label_contract";
    expect_true(name, static_cast<int>(NullCause::none) == -1, "none to be -1");
    expect_true(name, static_cast<int>(NullCause::table_entry) == 0, "table_entry to be 0");
    expect_true(name, static_cast<int>(NullCause::buffer_unreadable) == 1,
                "buffer_unreadable to be 1");
    expect_true(name, static_cast<int>(NullCause::unknown_token) == 2, "unknown_token to be 2");
    expect_true(name, static_cast<int>(NullCause::texture_wrapper) == 3,
                "texture_wrapper to be 3");
    expect_true(name, static_cast<int>(NullCause::dimension_mismatch) == 4,
                "dimension_mismatch to be 4");
    expect_true(name, static_cast<int>(NullCause::ring_full) == 5, "ring_full to be 5");
    expect_true(name, x2w_local::null_cause_count == 6, "null_cause_count to be 6");
    static constexpr const char* kNames[] = {"entry", "buffer", "token",
                                             "wrapper", "dimension", "ring_full"};
    for (int i = 0; i < x2w_local::null_cause_count; ++i) {
        char what[64];
        std::snprintf(what, sizeof(what), "cause %d to be named \"%s\"", i, kNames[i]);
        expect_true(name, std::strcmp(x2w_local::null_cause_names[i], kNames[i]) == 0, what);
    }
    // The dense 0..5 indices are exactly the slots the totals line
    // counts under, with none (-1) counted nowhere.
    expect_true(name, cause_name(NullCause::none) != nullptr, "none to have a name");
    return true;
}

// ------------------------------------------------------------ precedence

bool ring_full_precedence()
{
    const char* name = "ring_full_precedence";
    BindingFacts f;
    f.ring_failed = true;
    expect_cause(name, f, NullCause::ring_full, "a buffer ring failure alone to be ring_full");
    f = valid_buffer();
    f.ring_failed = true;
    expect_cause(name, f, NullCause::ring_full,
                 "a ring failure to beat a bound buffer (bound=true) to be ring_full");
    f = valid_buffer();
    f.ring_failed = true;
    f.entry_readable = false;
    expect_cause(name, f, NullCause::ring_full,
                 "a ring failure to beat from_table && !entry_readable to be ring_full");
    f = valid_buffer();
    f.ring_failed = true;
    f.token_magic = true;
    f.token_known = false;
    expect_cause(name, f, NullCause::ring_full,
                 "a ring failure to beat from_table && token_magic && !token_known to be ring_full");
    f = valid_buffer();
    f.ring_failed = true;
    f.entry_readable = false;
    f.token_magic = true;
    f.token_known = false;
    expect_cause(name, f, NullCause::ring_full,
                 "a ring failure to beat an unreadable entry and an unknown token together");
    f.ring_failed = false;
    expect_cause(name, f, NullCause::none,
                 "the same facts without the ring failure to be none");
    return true;
}

bool buffer_bound_precedence()
{
    const char* name = "buffer_bound_precedence";
    BindingFacts f = valid_buffer();
    f.entry_readable = false;
    expect_cause(name, f, NullCause::none,
                 "a bound buffer to beat from_table && !entry_readable to be none");
    f = valid_buffer();
    f.token_magic = true;
    f.token_known = false;
    expect_cause(name, f, NullCause::none,
                 "a bound buffer to beat from_table && token_magic && !token_known to be none");
    f = valid_buffer();
    f.token_known = false;
    expect_cause(name, f, NullCause::none,
                 "a bound buffer with an unknown token (no magic) to be none");
    f = valid_buffer();
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::none,
                 "a bound buffer to ignore a dimension mismatch to be none");
    f = valid_buffer();
    f.resource_wrapper = false;
    expect_cause(name, f, NullCause::none,
                 "a bound buffer to ignore a missing resource wrapper to be none");
    f = valid_buffer();
    expect_cause(name, f, NullCause::none, "a bound buffer with valid facts to be none");
    f.bound = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "the same facts unbound to be buffer_unreadable");
    return true;
}

bool table_entry_precedence()
{
    const char* name = "table_entry_precedence";
    BindingFacts f = valid_buffer();
    f.entry_readable = false;
    f.bound = false;
    expect_cause(name, f, NullCause::table_entry,
                 "a buffer from_table && !entry_readable (unbound) to be table_entry");
    f = valid_texture();
    f.entry_readable = false;
    expect_cause(name, f, NullCause::table_entry,
                 "a texture from_table && !entry_readable to be table_entry");
    f = valid_texture();
    f.entry_readable = false;
    f.bound = true;
    expect_cause(name, f, NullCause::table_entry,
                 "a texture from_table && !entry_readable to be table_entry even with bound=true");
    f = valid_texture();
    f.entry_readable = false;
    f.token_known = false;
    expect_cause(name, f, NullCause::table_entry,
                 "an unreadable entry to beat an unknown token to be table_entry");
    f = valid_texture();
    f.entry_readable = false;
    f.resource_wrapper = false;
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::table_entry,
                 "an unreadable entry to beat a missing wrapper and a dimension mismatch");
    f = valid_buffer();
    f.entry_readable = false;
    f.bound = false;
    f.token_magic = true;
    f.token_known = false;
    expect_cause(name, f, NullCause::table_entry,
                 "an unreadable buffer entry to beat an unknown token to be table_entry");
    // The entry rule needs a table: without from_table, an
    // unreadable entry is not a table entry at all.
    f = valid_buffer();
    f.from_table = false;
    f.entry_readable = false;
    f.bound = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a buffer with !from_table && !entry_readable to be buffer_unreadable, not table_entry");
    f = valid_texture();
    f.from_table = false;
    f.entry_readable = false;
    expect_cause(name, f, NullCause::none,
                 "a texture with !from_table && !entry_readable to be none, not table_entry");
    return true;
}

bool unknown_token_from_table_precedence()
{
    const char* name = "unknown_token_from_table_precedence";
    BindingFacts f = valid_buffer();
    f.token_magic = true;
    f.token_known = false;
    f.bound = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "a buffer from_table && token_magic && !token_known to beat !bound to be unknown_token");
    f = valid_texture();
    f.token_known = false;
    f.resource_wrapper = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "an unknown token to beat a missing resource wrapper to be unknown_token");
    f = valid_texture();
    f.token_known = false;
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "an unknown token to beat a dimension mismatch to be unknown_token");
    f = valid_texture();
    f.token_known = false;
    f.resource_wrapper = false;
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "an unknown token to beat a missing wrapper and a dimension mismatch together");
    // The token rule needs a known token to skip it: a known token
    // falls through to the buffer path.
    f = valid_buffer();
    f.token_magic = true;
    f.token_known = true;
    f.bound = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a buffer from_table with a known token to be buffer_unreadable, not unknown_token");
    // The token rule needs a table: a direct (non-table) unknown
    // token behaves cleanly, through the buffer or texture path.
    f = valid_buffer();
    f.from_table = false;
    f.token_magic = true;
    f.token_known = false;
    f.bound = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a direct buffer with token_magic && !token_known to be buffer_unreadable, not unknown_token");
    f = valid_texture();
    f.from_table = false;
    f.token_known = false;
    expect_cause(name, f, NullCause::none,
                 "a direct texture with token_magic && !token_known to be none, not unknown_token");
    // Without the magic word the table-token check is skipped: a
    // direct buffer with an unknown token id is still just unreadable.
    f = valid_buffer();
    f.token_magic = false;
    f.token_known = false;
    f.bound = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a buffer from_table with !token_magic && !token_known to skip the token check");
    return true;
}

bool texture_token_magic()
{
    const char* name = "texture_token_magic";
    BindingFacts f = valid_texture();
    f.token_magic = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "a texture with !token_magic to be unknown_token");
    f = valid_texture();
    f.token_magic = false;
    f.token_known = true;
    expect_cause(name, f, NullCause::unknown_token,
                 "a texture with !token_magic to be unknown_token even when token_known=true");
    f = valid_texture();
    f.token_magic = false;
    f.resource_wrapper = false;
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "a texture with !token_magic to beat a missing wrapper and a dimension mismatch");
    f = valid_texture();
    f.token_magic = false;
    f.from_table = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "a direct texture with !token_magic to be unknown_token");
    // A texture with the magic word and a known token is not an
    // unknown token, even when the token id alone is unknown: the
    // token_known field only matters through the table-token check.
    f = valid_texture();
    f.from_table = false;
    f.token_known = false;
    expect_cause(name, f, NullCause::none,
                 "a direct texture with token_magic && !token_known to be none");
    return true;
}

bool texture_wrapper_dimension()
{
    const char* name = "texture_wrapper_dimension";
    BindingFacts f = valid_texture();
    f.resource_wrapper = false;
    expect_cause(name, f, NullCause::texture_wrapper,
                 "a texture with !resource_wrapper to be texture_wrapper");
    f = valid_texture();
    f.resource_wrapper = false;
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::texture_wrapper,
                 "a missing wrapper to beat a dimension mismatch to be texture_wrapper");
    f = valid_texture();
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::dimension_mismatch,
                 "a texture with !dimension_matches to be dimension_mismatch");
    f = valid_texture();
    expect_cause(name, f, NullCause::none, "a texture with all facts valid to be none");
    f = valid_texture();
    f.bound = true;
    expect_cause(name, f, NullCause::none,
                 "a valid texture to ignore bound=true and be none");
    return true;
}

bool texture_ring_ignored()
{
    const char* name = "texture_ring_ignored";
    BindingFacts f = valid_texture();
    f.ring_failed = true;
    expect_cause(name, f, NullCause::none,
                 "ring_failed=true on a texture to NOT return ring_full, but none");
    f = valid_texture();
    f.ring_failed = true;
    f.resource_wrapper = false;
    expect_cause(name, f, NullCause::texture_wrapper,
                 "a texture ring failure with a missing wrapper to be texture_wrapper, not ring_full");
    f = valid_texture();
    f.ring_failed = true;
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::dimension_mismatch,
                 "a texture ring failure with a dimension mismatch to be dimension_mismatch, not ring_full");
    f = valid_texture();
    f.ring_failed = true;
    f.token_magic = false;
    expect_cause(name, f, NullCause::unknown_token,
                 "a texture ring failure without the magic word to be unknown_token, not ring_full");
    f = valid_texture();
    f.ring_failed = true;
    f.entry_readable = false;
    expect_cause(name, f, NullCause::table_entry,
                 "a texture ring failure with an unreadable entry to be table_entry, not ring_full");
    return true;
}

bool buffer_unreadable_default()
{
    const char* name = "buffer_unreadable_default";
    // The defaults: every field false except dimension_matches,
    // which defaults to true (a buffer has no dimension to match).
    BindingFacts d;
    expect_true(name, !d.texture && !d.from_table && !d.entry_readable && !d.token_magic &&
                         !d.token_known && !d.resource_wrapper && d.dimension_matches &&
                         !d.bound && !d.ring_failed,
                "BindingFacts{} to default every field false except dimension_matches=true");
    expect_cause(name, d, NullCause::buffer_unreadable,
                 "the default BindingFacts{} to be buffer_unreadable");
    BindingFacts f;
    f.bound = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a buffer with !bound to be buffer_unreadable");
    f = valid_buffer();
    f.bound = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a table buffer with a readable entry but !bound to be buffer_unreadable");
    f = valid_buffer();
    f.bound = false;
    f.token_magic = true;
    f.token_known = true;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a buffer with a known token but !bound to be buffer_unreadable");
    f = valid_buffer();
    f.bound = false;
    f.dimension_matches = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a buffer to ignore a dimension mismatch and be buffer_unreadable");
    f = valid_buffer();
    f.bound = false;
    f.from_table = false;
    expect_cause(name, f, NullCause::buffer_unreadable,
                 "a direct buffer with !bound to be buffer_unreadable");
    return true;
}

// ---------------------------------------------------------- truth table

bool truth_table_512()
{
    const char* name = "truth_table_512";
    // Per-cause totals over all 512 combinations, in cause order
    // none, table_entry, buffer_unreadable, unknown_token,
    // texture_wrapper, dimension_mismatch, ring_full (index =
    // static_cast<int>(cause) + 1). These are absolute totals,
    // computed independently of classify_null_binding, so a
    // systematic shift in the priority order changes them.
    static constexpr int kExpected[7] = {84, 80, 44, 116, 40, 20, 128};
    int counts[7] = {};
    for (int mask = 0; mask < 512; ++mask) {
        const BindingFacts facts = facts_from_mask(mask);
        const NullCause got = x2w_local::classify_null_binding(facts);
        const NullCause want = expected_null_binding(facts);
        if (got != want) {
            std::fprintf(stderr,
                         "FAIL: %s: mask %d (texture=%d from_table=%d entry_readable=%d "
                         "token_magic=%d token_known=%d resource_wrapper=%d dimension_matches=%d "
                         "bound=%d ring_failed=%d): got %s, expected %s\n",
                         name, mask, static_cast<int>(facts.texture),
                         static_cast<int>(facts.from_table),
                         static_cast<int>(facts.entry_readable),
                         static_cast<int>(facts.token_magic),
                         static_cast<int>(facts.token_known),
                         static_cast<int>(facts.resource_wrapper),
                         static_cast<int>(facts.dimension_matches), static_cast<int>(facts.bound),
                         static_cast<int>(facts.ring_failed), cause_name(got), cause_name(want));
            ++g_failures;
        }
        ++counts[static_cast<int>(got) + 1];
    }
    static constexpr const char* kCauseLabels[7] = {
        "none", "table_entry", "buffer_unreadable", "unknown_token",
        "texture_wrapper", "dimension_mismatch", "ring_full"};
    int total = 0;
    for (int i = 0; i < 7; ++i) {
        total += counts[i];
        char what[96];
        std::snprintf(what, sizeof(what), "%s to occur %d times over 512 combinations, got %d",
                      kCauseLabels[i], kExpected[i], counts[i]);
        expect_true(name, counts[i] == kExpected[i], what);
    }
    expect_true(name, total == 512, "the per-cause totals to add up to 512");
    return true;
}

struct Case {
    const char* name;
    bool (*run)();
};

const Case kCases[] = {
    {"enum_label_contract", enum_label_contract},
    {"ring_full_precedence", ring_full_precedence},
    {"buffer_bound_precedence", buffer_bound_precedence},
    {"table_entry_precedence", table_entry_precedence},
    {"unknown_token_from_table_precedence", unknown_token_from_table_precedence},
    {"texture_token_magic", texture_token_magic},
    {"texture_wrapper_dimension", texture_wrapper_dimension},
    {"texture_ring_ignored", texture_ring_ignored},
    {"buffer_unreadable_default", buffer_unreadable_default},
    {"truth_table_512", truth_table_512},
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
        std::fprintf(stderr, "FAIL: usage: null_binding_cause_unit_check [--case] <case>\n");
        return 1;
    }

    int ran = 0;
    for (const Case& c : kCases) {
        if (wanted != nullptr && std::strcmp(c.name, wanted) != 0) continue;
        const int before = g_failures;
        c.run();
        ++ran;
        if (g_failures == before) std::printf("PASS: null_binding_cause_unit %s\n", c.name);
    }
    if (wanted != nullptr && ran == 0) {
        std::fprintf(stderr, "FAIL: unknown case '%s'\n", wanted);
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: null_binding_cause_unit: %d failure(s) in %d case(s)\n",
                     g_failures, ran);
        return 1;
    }
    std::printf("PASS: null_binding_cause_unit: %d/%d cases passed\n", ran, ran);
    return 0;
}
