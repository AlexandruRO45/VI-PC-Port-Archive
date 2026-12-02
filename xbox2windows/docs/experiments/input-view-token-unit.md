# Unit and mutation tests for the input view token

`input_view_token_facts` and `input_view_token_refusal`
in
[`src/startup_stubs/input_view_token.h`](../../src/startup_stubs/input_view_token.h)
decide what an input view token resolves to before a
compute or indirect buffer bind: a constant-buffer view
and a buffer shader-resource view of a desktop resource
bind (the refusal returns `nullptr`), and every other
token is refused with the sentence for the shape that
failed, in a fixed precedence order. The source itself is
unchanged by this change; only tests are added. The
existing `tests/startup_input_view_token_check.cpp`
coverage is untouched, and the new check uses the disjoint
`input_view_token_unit` prefix so test names do not
collide.

[`tests/input_view_token_unit_check.cpp`](../../tests/input_view_token_unit_check.cpp)
includes only `startup_stubs/input_view_token.h` and
exercises the header directly. No GPU, no device, no loader
and no title data is needed: the check is portable C++17 and
header-only against `src`. Every case builds its facts
directly in memory (every shared constant `static
constexpr`, so no lambda-capture constant rule can bite
under MSVC). Every mismatch prints
`FAIL: <case>: ...` to stderr and exits non-zero, so a
`WILL_FAIL` mutation control fails loudly instead of passing
silently.
[`tests/input_view_token_unit_meta_check.py`](../../tests/input_view_token_unit_meta_check.py)
audits the contract, compiles and runs the real C++ check with
`g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror` on Linux (or
`cl` with `/W4` on a host without `g++`), and compiles each of
the six CMake mutation copies the same way.

## Cases

- `facts_passthrough`: a default source gives default facts;
  `known`, `slot`, `desc_bytes`, `view_dimension`,
  `resource_pointer` and `placement` pass through unchanged,
  while the combined fields stay false for a non-wrapper
  owner and follow the owner flags for a valid view.
- `facts_wrapper_resource`: the full truth table for
  `resource = wrapper && owner_is_resource` and
  `desktop = resource && desktop` over all eight
  combinations of wrapper, owner-is-resource and the source
  desktop flag; a desktop flag on its own, a resource flag
  on a non-wrapper, and a wrapper of another kind all give
  no resource and no desktop.
- `unknown_precedence`: `!known` is checked first, so an
  unknown token is refused as unknown whether it also
  carries a sampler slot, an unordered-access slot, a
  truncated constant-buffer view, or a truncated non-buffer
  non-wrapper shader-resource shape.
- `slot_kinds`: slots 22 (sampler), 19 (unordered access
  view), 20 and 21 (render or depth view) are refused with
  their own sentence before any size, dimension or
  ownership guard, even with 0 descriptor bytes and
  dimension 0.
- `cbv_boundary`: slot 17 with `desc_bytes` 0 and 11 is a
  truncated constant-buffer view, and 12, 13 and 40 bind;
  the truncated view is refused before the dimension guard,
  and a 12-byte view binds without the dimension or wrapper
  guards.
- `unrecognized_slot`: slots 0, 1, 16, 23, 100 and the
  largest `uint32_t` value are unrecognized with an
  otherwise valid shader-resource shape; slot 16 with 39
  bytes is unrecognized before the truncation guard, and
  slot 0 with dimension 0 is unrecognized before the
  dimension guard.
- `srv_truncation`: slot 18 with `desc_bytes` 0 and 39 is a
  truncated shader-resource view, and 40 and 41 pass this
  guard and reach the dimension guard; a 39-byte view is
  truncated before the dimension and wrapper guards.
- `non_buffer_dimension`: dimensions 0, 2, 4 and the largest
  `uint32_t` value keep the historical "not a buffer view of
  a desktop resource" sentence; a non-buffer view with no
  wrapper, no resource and no desktop backing is refused
  before the wrapper guard.
- `wrapper_guard`: a view with no resource pointer, a view
  whose owner is not a wrapper, and a view with neither are
  refused as not a wrapper; the guard runs before the
  resource guard and before the desktop guards.
- `resource_guard`: a wrapper of another kind
  (`owner_is_resource` false) is refused as not a resource,
  even with a desktop flag in the source and even with
  placement 1 or 2 and no desktop object.
- `desktop_placement`: a resource with no desktop object is
  refused as placed or copied when `placement` is 1 or 2,
  and as having no desktop resource when `placement` is 0,
  3 or the largest `uint32_t` value.
- `valid_views`: a 12-byte and a 100-byte constant-buffer
  view bind, and a 40-byte and a 41-byte buffer
  shader-resource view of a desktop resource bind,
  including with placement 1 or 2 once the desktop object
  is present.

## Mutation controls

[`tests/cmake/input_view_token_unit.cmake`](../../tests/cmake/input_view_token_unit.cmake)
registers one CTest test per case plus
`input_view_token_unit_all`, and six `WILL_FAIL TRUE`
controls, mirroring `era_gpu_alias_open_base_control` in
`CMakeLists.txt`. Each control builds the same check against a
configure-time copy of `src/startup_stubs/input_view_token.h`
with one guard dropped or weakened (the fragment fails
configure if the anchor is gone), and runs the case that guard
must catch. The edits keep the header compiling, so a control
fails because the result is wrong, not because the build fails.

- `input_view_token_unit_facts_resource_mut`: the resource
  combination drops `owner_is_resource`, so a wrapper of
  another kind reports a resource;
  `facts_wrapper_resource` then reports `resource` true for
  wrapper true and owner-is-resource false.
- `input_view_token_unit_facts_desktop_mut`: the desktop
  combination drops the resource requirement, so a desktop
  flag on a non-resource reports a desktop object;
  `facts_wrapper_resource` then reports `desktop` true for
  wrapper false and desktop true.
- `input_view_token_unit_cbv_boundary_mut`: the
  constant-buffer boundary is off by one (`desc_bytes < 12`
  becomes `desc_bytes <= 12`), so a 12-byte view is
  truncated; `cbv_boundary` then refuses a 12-byte
  constant-buffer view instead of binding it.
- `input_view_token_unit_srv_boundary_mut`: the
  shader-resource boundary is off by one (`desc_bytes < 40`
  becomes `desc_bytes <= 40`), so a 40-byte view is
  truncated; `srv_truncation` then refuses a 40-byte view
  with dimension 0 as truncated instead of reaching the
  dimension guard.
- `input_view_token_unit_sampler_slot_mut`: the sampler slot
  guard checks slot 23 instead of 22, so a sampler is no
  longer caught early; `slot_kinds` then refuses slot 22 as
  an unrecognized slot instead of as a sampler.
- `input_view_token_unit_desktop_placement_mut`: the
  placed-or-copied placement check drops placement 2, so a
  copied resource with no desktop object uses the plain
  sentence; `desktop_placement` then refuses placement 2 as
  having no desktop resource instead of as placed or copied.

## Verification

Linux (this host, `g++ -std=c++17`):

```text
./out/pe-env/bin/python -B tests/input_view_token_unit_meta_check.py
```

Windows execution (MSVC) awaits Windows verification:

```text
ctest --preset dev --no-tests=error -R '^input_view_token_unit' -V
```
