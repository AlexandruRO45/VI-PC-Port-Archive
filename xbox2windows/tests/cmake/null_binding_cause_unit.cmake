# Portable C++17 unit, truth-table, and mutation tests for
# x2w_local::classify_null_binding and NullCause
# (src/startup_stubs/null_binding_cause.h, Refs #1149): the enum and
# label contract (none == -1, dense 0..5, null_cause_count == 6,
# exact names "entry", "buffer", "token", "wrapper", "dimension",
# "ring_full"); the exact rule precedence (a buffer ring failure
# outranks a bound buffer, an unreadable table entry and an unknown
# token; a bound buffer outranks an unreadable entry and an unknown
# token; an unreadable table entry outranks an unknown token, for
# buffers and textures alike, and a texture with bound=true still
# reports the entry; an unknown token from a table outranks the
# texture wrapper and dimension checks and a buffer's !bound, while
# a direct non-table unknown token behaves cleanly; the texture
# path (!token_magic -> unknown_token, !resource_wrapper ->
# texture_wrapper, !dimension_matches -> dimension_mismatch, all
# valid -> none, and ring_failed on a texture is NOT ring_full);
# the buffer path (!bound -> buffer_unreadable, including the
# default BindingFacts{}); and an exhaustive 512-combination
# (2^9) truth table over every combination of the nine boolean
# fields of BindingFacts, compared against an independent priority
# specification with pinned per-cause totals. No device is needed:
# the check is header-only against src.
add_executable(null_binding_cause_unit_check tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_check PRIVATE src)
target_compile_features(null_binding_cause_unit_check PRIVATE cxx_std_17)
foreach(null_binding_cause_unit_case IN ITEMS
        enum_label_contract ring_full_precedence buffer_bound_precedence
        table_entry_precedence unknown_token_from_table_precedence
        texture_token_magic texture_wrapper_dimension texture_ring_ignored
        buffer_unreadable_default truth_table_512)
    add_test(NAME null_binding_cause_unit_${null_binding_cause_unit_case}
        COMMAND null_binding_cause_unit_check ${null_binding_cause_unit_case})
endforeach()
add_test(NAME null_binding_cause_unit_all COMMAND null_binding_cause_unit_check)
set_tests_properties(
    null_binding_cause_unit_enum_label_contract
    null_binding_cause_unit_ring_full_precedence
    null_binding_cause_unit_buffer_bound_precedence
    null_binding_cause_unit_table_entry_precedence
    null_binding_cause_unit_unknown_token_from_table_precedence
    null_binding_cause_unit_texture_token_magic
    null_binding_cause_unit_texture_wrapper_dimension
    null_binding_cause_unit_texture_ring_ignored
    null_binding_cause_unit_buffer_unreadable_default
    null_binding_cause_unit_truth_table_512
    null_binding_cause_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/null_binding_cause.h with one guard dropped
# or reordered, and runs the case that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/null_binding_cause.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/null_binding_cause.h"
    null_binding_cause_unit_text)

# (a) The ring-failure guard loses its !texture condition, so a
# texture ring failure reports ring_full: texture_ring_ignored
# expects a texture ring failure to report none (or the texture
# cause) and fails once it reports ring_full.
string(REPLACE "if (!f.texture && f.ring_failed) return NullCause::ring_full;"
    "if (f.ring_failed) return NullCause::ring_full;"
    null_binding_cause_unit_ring_full_texture_text "${null_binding_cause_unit_text}")
if(null_binding_cause_unit_ring_full_texture_text STREQUAL null_binding_cause_unit_text)
    message(FATAL_ERROR "null_binding_cause.h lost the anchor used by null_binding_cause_unit_ring_full_texture_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_ring_full_texture/startup_stubs/null_binding_cause.h"
    "${null_binding_cause_unit_ring_full_texture_text}")
add_executable(null_binding_cause_unit_ring_full_texture_mut tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_ring_full_texture_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_ring_full_texture" src)
target_compile_features(null_binding_cause_unit_ring_full_texture_mut PRIVATE cxx_std_17)
add_test(NAME null_binding_cause_unit_ring_full_texture_mut
    COMMAND null_binding_cause_unit_ring_full_texture_mut texture_ring_ignored)
set_tests_properties(null_binding_cause_unit_ring_full_texture_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) A bound buffer reports buffer_unreadable instead of none:
# buffer_bound_precedence expects a bound buffer to beat an
# unreadable table entry and an unknown token and fails once it
# reports buffer_unreadable.
string(REPLACE "if (!f.texture && f.bound) return NullCause::none;"
    "if (!f.texture && f.bound) return NullCause::buffer_unreadable;"
    null_binding_cause_unit_buffer_bound_precedence_text "${null_binding_cause_unit_text}")
if(null_binding_cause_unit_buffer_bound_precedence_text STREQUAL null_binding_cause_unit_text)
    message(FATAL_ERROR "null_binding_cause.h lost the anchor used by null_binding_cause_unit_buffer_bound_precedence_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_buffer_bound_precedence/startup_stubs/null_binding_cause.h"
    "${null_binding_cause_unit_buffer_bound_precedence_text}")
add_executable(null_binding_cause_unit_buffer_bound_precedence_mut tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_buffer_bound_precedence_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_buffer_bound_precedence" src)
target_compile_features(null_binding_cause_unit_buffer_bound_precedence_mut PRIVATE cxx_std_17)
add_test(NAME null_binding_cause_unit_buffer_bound_precedence_mut
    COMMAND null_binding_cause_unit_buffer_bound_precedence_mut buffer_bound_precedence)
set_tests_properties(null_binding_cause_unit_buffer_bound_precedence_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The table-entry guard is inverted, so a readable entry
# reports table_entry and an unreadable one falls through:
# table_entry_precedence expects an unreadable table entry to
# report table_entry and fails once it falls through.
string(REPLACE "if (f.from_table && !f.entry_readable) return NullCause::table_entry;"
    "if (f.from_table && f.entry_readable) return NullCause::table_entry;"
    null_binding_cause_unit_table_entry_readable_text "${null_binding_cause_unit_text}")
if(null_binding_cause_unit_table_entry_readable_text STREQUAL null_binding_cause_unit_text)
    message(FATAL_ERROR "null_binding_cause.h lost the anchor used by null_binding_cause_unit_table_entry_readable_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_table_entry_readable/startup_stubs/null_binding_cause.h"
    "${null_binding_cause_unit_table_entry_readable_text}")
add_executable(null_binding_cause_unit_table_entry_readable_mut tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_table_entry_readable_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_table_entry_readable" src)
target_compile_features(null_binding_cause_unit_table_entry_readable_mut PRIVATE cxx_std_17)
add_test(NAME null_binding_cause_unit_table_entry_readable_mut
    COMMAND null_binding_cause_unit_table_entry_readable_mut table_entry_precedence)
set_tests_properties(null_binding_cause_unit_table_entry_readable_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The unknown-token guard loses its from_table condition, so a
# direct (non-table) unknown token reports unknown_token:
# unknown_token_from_table_precedence expects a direct buffer with
# token_magic && !token_known to report buffer_unreadable and a
# direct texture with the same facts to report none, and fails
# once either reports unknown_token.
string(REPLACE "if (f.from_table && f.token_magic && !f.token_known) return NullCause::unknown_token;"
    "if (f.token_magic && !f.token_known) return NullCause::unknown_token;"
    null_binding_cause_unit_unknown_token_from_table_text "${null_binding_cause_unit_text}")
if(null_binding_cause_unit_unknown_token_from_table_text STREQUAL null_binding_cause_unit_text)
    message(FATAL_ERROR "null_binding_cause.h lost the anchor used by null_binding_cause_unit_unknown_token_from_table_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_unknown_token_from_table/startup_stubs/null_binding_cause.h"
    "${null_binding_cause_unit_unknown_token_from_table_text}")
add_executable(null_binding_cause_unit_unknown_token_from_table_mut tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_unknown_token_from_table_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_unknown_token_from_table" src)
target_compile_features(null_binding_cause_unit_unknown_token_from_table_mut PRIVATE cxx_std_17)
add_test(NAME null_binding_cause_unit_unknown_token_from_table_mut
    COMMAND null_binding_cause_unit_unknown_token_from_table_mut unknown_token_from_table_precedence)
set_tests_properties(null_binding_cause_unit_unknown_token_from_table_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The texture token-magic guard is inverted, so a texture with
# the magic word reports unknown_token and one without it falls
# through: texture_token_magic expects !token_magic to report
# unknown_token and fails once it reports texture_wrapper or none.
string(REPLACE "if (!f.token_magic) return NullCause::unknown_token;"
    "if (f.token_magic) return NullCause::unknown_token;"
    null_binding_cause_unit_texture_token_magic_text "${null_binding_cause_unit_text}")
if(null_binding_cause_unit_texture_token_magic_text STREQUAL null_binding_cause_unit_text)
    message(FATAL_ERROR "null_binding_cause.h lost the anchor used by null_binding_cause_unit_texture_token_magic_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_texture_token_magic/startup_stubs/null_binding_cause.h"
    "${null_binding_cause_unit_texture_token_magic_text}")
add_executable(null_binding_cause_unit_texture_token_magic_mut tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_texture_token_magic_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_texture_token_magic" src)
target_compile_features(null_binding_cause_unit_texture_token_magic_mut PRIVATE cxx_std_17)
add_test(NAME null_binding_cause_unit_texture_token_magic_mut
    COMMAND null_binding_cause_unit_texture_token_magic_mut texture_token_magic)
set_tests_properties(null_binding_cause_unit_texture_token_magic_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The texture dimension result is swapped, so a matching
# dimension reports dimension_mismatch and a mismatch reports
# none: texture_wrapper_dimension expects !dimension_matches to
# report dimension_mismatch and fails once it reports none.
string(REPLACE "return f.dimension_matches ? NullCause::none : NullCause::dimension_mismatch;"
    "return f.dimension_matches ? NullCause::dimension_mismatch : NullCause::none;"
    null_binding_cause_unit_texture_dimension_text "${null_binding_cause_unit_text}")
if(null_binding_cause_unit_texture_dimension_text STREQUAL null_binding_cause_unit_text)
    message(FATAL_ERROR "null_binding_cause.h lost the anchor used by null_binding_cause_unit_texture_dimension_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_texture_dimension/startup_stubs/null_binding_cause.h"
    "${null_binding_cause_unit_texture_dimension_text}")
add_executable(null_binding_cause_unit_texture_dimension_mut tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_texture_dimension_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_texture_dimension" src)
target_compile_features(null_binding_cause_unit_texture_dimension_mut PRIVATE cxx_std_17)
add_test(NAME null_binding_cause_unit_texture_dimension_mut
    COMMAND null_binding_cause_unit_texture_dimension_mut texture_wrapper_dimension)
set_tests_properties(null_binding_cause_unit_texture_dimension_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (g) The bound check effectively runs before the ring-failure
# check: the ring guard now requires !bound, which is exactly the
# observable effect of reordering "!texture && bound" above
# "ring_failed" (a ring failure with bound=true would report none
# instead of ring_full). ring_full_precedence expects a ring
# failure with bound=true to report ring_full and fails once it
# reports none.
string(REPLACE "if (!f.texture && f.ring_failed) return NullCause::ring_full;"
    "if (!f.texture && f.ring_failed && !f.bound) return NullCause::ring_full;"
    null_binding_cause_unit_buffer_ring_before_bound_text "${null_binding_cause_unit_text}")
if(null_binding_cause_unit_buffer_ring_before_bound_text STREQUAL null_binding_cause_unit_text)
    message(FATAL_ERROR "null_binding_cause.h lost the anchor used by null_binding_cause_unit_buffer_ring_before_bound_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_buffer_ring_before_bound/startup_stubs/null_binding_cause.h"
    "${null_binding_cause_unit_buffer_ring_before_bound_text}")
add_executable(null_binding_cause_unit_buffer_ring_before_bound_mut tests/null_binding_cause_unit_check.cpp)
target_include_directories(null_binding_cause_unit_buffer_ring_before_bound_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/null_binding_cause_unit_buffer_ring_before_bound" src)
target_compile_features(null_binding_cause_unit_buffer_ring_before_bound_mut PRIVATE cxx_std_17)
add_test(NAME null_binding_cause_unit_buffer_ring_before_bound_mut
    COMMAND null_binding_cause_unit_buffer_ring_before_bound_mut ring_full_precedence)
set_tests_properties(null_binding_cause_unit_buffer_ring_before_bound_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
