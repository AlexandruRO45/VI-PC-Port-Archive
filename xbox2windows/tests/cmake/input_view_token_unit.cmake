# Portable C++17 unit and mutation tests for
# input_view_token_facts and input_view_token_refusal
# (src/startup_stubs/input_view_token.h, Refs #1149):
# the facts combination (resource = wrapper && resource,
# desktop = resource && desktop) and every refusal guard
# in precedence order (!known, slots 22 / 19 / 20 / 21,
# slot 17 with desc_bytes 11 vs 12, unrecognized slots,
# slot 18 with desc_bytes 39 vs 40, view_dimension != 1,
# !resource_pointer || !wrapper, !resource, and !desktop
# with placement 1 / 2 vs 0 / 3), with valid constant-buffer
# and shader-resource views returning nullptr. No device is
# needed: the check is header-only against src.
add_executable(input_view_token_unit_check tests/input_view_token_unit_check.cpp)
target_include_directories(input_view_token_unit_check PRIVATE src)
target_compile_features(input_view_token_unit_check PRIVATE cxx_std_17)
foreach(input_view_token_unit_case IN ITEMS
        facts_passthrough facts_wrapper_resource unknown_precedence
        slot_kinds cbv_boundary unrecognized_slot srv_truncation
        non_buffer_dimension wrapper_guard resource_guard
        desktop_placement valid_views)
    add_test(NAME input_view_token_unit_${input_view_token_unit_case}
        COMMAND input_view_token_unit_check ${input_view_token_unit_case})
endforeach()
add_test(NAME input_view_token_unit_all COMMAND input_view_token_unit_check)
set_tests_properties(
    input_view_token_unit_facts_passthrough
    input_view_token_unit_facts_wrapper_resource
    input_view_token_unit_unknown_precedence
    input_view_token_unit_slot_kinds
    input_view_token_unit_cbv_boundary
    input_view_token_unit_unrecognized_slot
    input_view_token_unit_srv_truncation
    input_view_token_unit_non_buffer_dimension
    input_view_token_unit_wrapper_guard
    input_view_token_unit_resource_guard
    input_view_token_unit_desktop_placement
    input_view_token_unit_valid_views
    input_view_token_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/input_view_token.h with one guard dropped
# or weakened, and runs the case that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested. Each one fails because the result is wrong, not
# because the build fails.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/input_view_token.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/input_view_token.h"
    input_view_token_unit_text)

# (a) The resource combination drops owner_is_resource, so a
# wrapper of another kind reports a resource: facts_wrapper_resource
# expects wrapper=true, owner_is_resource=false to give
# resource=false and fails once it reports true.
string(REPLACE "facts.resource = source.owner_is_wrapper && source.owner_is_resource;"
    "facts.resource = source.owner_is_wrapper;"
    input_view_token_unit_facts_resource_text "${input_view_token_unit_text}")
if(input_view_token_unit_facts_resource_text STREQUAL input_view_token_unit_text)
    message(FATAL_ERROR "input_view_token.h lost the anchor used by input_view_token_unit_facts_resource_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_facts_resource/startup_stubs/input_view_token.h"
    "${input_view_token_unit_facts_resource_text}")
add_executable(input_view_token_unit_facts_resource_mut tests/input_view_token_unit_check.cpp)
target_include_directories(input_view_token_unit_facts_resource_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_facts_resource" src)
target_compile_features(input_view_token_unit_facts_resource_mut PRIVATE cxx_std_17)
add_test(NAME input_view_token_unit_facts_resource_mut
    COMMAND input_view_token_unit_facts_resource_mut facts_wrapper_resource)
set_tests_properties(input_view_token_unit_facts_resource_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The desktop combination drops the resource requirement,
# so a desktop flag on a non-resource reports a desktop object:
# facts_wrapper_resource expects wrapper=false, desktop=true
# to give desktop=false and fails once it reports true.
string(REPLACE "facts.desktop = facts.resource && source.desktop;"
    "facts.desktop = source.desktop;"
    input_view_token_unit_facts_desktop_text "${input_view_token_unit_text}")
if(input_view_token_unit_facts_desktop_text STREQUAL input_view_token_unit_text)
    message(FATAL_ERROR "input_view_token.h lost the anchor used by input_view_token_unit_facts_desktop_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_facts_desktop/startup_stubs/input_view_token.h"
    "${input_view_token_unit_facts_desktop_text}")
add_executable(input_view_token_unit_facts_desktop_mut tests/input_view_token_unit_check.cpp)
target_include_directories(input_view_token_unit_facts_desktop_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_facts_desktop" src)
target_compile_features(input_view_token_unit_facts_desktop_mut PRIVATE cxx_std_17)
add_test(NAME input_view_token_unit_facts_desktop_mut
    COMMAND input_view_token_unit_facts_desktop_mut facts_wrapper_resource)
set_tests_properties(input_view_token_unit_facts_desktop_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The constant-buffer boundary is off by one (desc_bytes <
# constant_buffer_bytes becomes desc_bytes <=
# constant_buffer_bytes), so a 12-byte view is truncated:
# cbv_boundary expects slot 17 with desc_bytes 12 to bind
# and fails once it is refused as truncated.
string(REPLACE "if (facts.desc_bytes < constant_buffer_bytes) return \"an input view token has a truncated constant buffer view\";"
    "if (facts.desc_bytes <= constant_buffer_bytes) return \"an input view token has a truncated constant buffer view\";"
    input_view_token_unit_cbv_boundary_text "${input_view_token_unit_text}")
if(input_view_token_unit_cbv_boundary_text STREQUAL input_view_token_unit_text)
    message(FATAL_ERROR "input_view_token.h lost the anchor used by input_view_token_unit_cbv_boundary_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_cbv_boundary/startup_stubs/input_view_token.h"
    "${input_view_token_unit_cbv_boundary_text}")
add_executable(input_view_token_unit_cbv_boundary_mut tests/input_view_token_unit_check.cpp)
target_include_directories(input_view_token_unit_cbv_boundary_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_cbv_boundary" src)
target_compile_features(input_view_token_unit_cbv_boundary_mut PRIVATE cxx_std_17)
add_test(NAME input_view_token_unit_cbv_boundary_mut
    COMMAND input_view_token_unit_cbv_boundary_mut cbv_boundary)
set_tests_properties(input_view_token_unit_cbv_boundary_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The shader-resource boundary is off by one (desc_bytes <
# shader_resource_bytes becomes desc_bytes <=
# shader_resource_bytes), so a 40-byte view is truncated:
# srv_truncation expects slot 18 with desc_bytes 40 and
# dimension 0 to reach the dimension guard and fails once it
# is refused as truncated.
string(REPLACE "if (facts.desc_bytes < shader_resource_bytes) return \"an input view token has a truncated shader resource view\";"
    "if (facts.desc_bytes <= shader_resource_bytes) return \"an input view token has a truncated shader resource view\";"
    input_view_token_unit_srv_boundary_text "${input_view_token_unit_text}")
if(input_view_token_unit_srv_boundary_text STREQUAL input_view_token_unit_text)
    message(FATAL_ERROR "input_view_token.h lost the anchor used by input_view_token_unit_srv_boundary_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_srv_boundary/startup_stubs/input_view_token.h"
    "${input_view_token_unit_srv_boundary_text}")
add_executable(input_view_token_unit_srv_boundary_mut tests/input_view_token_unit_check.cpp)
target_include_directories(input_view_token_unit_srv_boundary_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_srv_boundary" src)
target_compile_features(input_view_token_unit_srv_boundary_mut PRIVATE cxx_std_17)
add_test(NAME input_view_token_unit_srv_boundary_mut
    COMMAND input_view_token_unit_srv_boundary_mut srv_truncation)
set_tests_properties(input_view_token_unit_srv_boundary_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The sampler slot guard checks slot 23 instead of 22, so
# a sampler is no longer caught early: slot_kinds expects
# slot 22 to be refused as a sampler and fails once it is
# refused as an unrecognized slot instead.
string(REPLACE "if (facts.slot == 22) return \"an input view token is a sampler\";"
    "if (facts.slot == 23) return \"an input view token is a sampler\";"
    input_view_token_unit_sampler_slot_text "${input_view_token_unit_text}")
if(input_view_token_unit_sampler_slot_text STREQUAL input_view_token_unit_text)
    message(FATAL_ERROR "input_view_token.h lost the anchor used by input_view_token_unit_sampler_slot_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_sampler_slot/startup_stubs/input_view_token.h"
    "${input_view_token_unit_sampler_slot_text}")
add_executable(input_view_token_unit_sampler_slot_mut tests/input_view_token_unit_check.cpp)
target_include_directories(input_view_token_unit_sampler_slot_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_sampler_slot" src)
target_compile_features(input_view_token_unit_sampler_slot_mut PRIVATE cxx_std_17)
add_test(NAME input_view_token_unit_sampler_slot_mut
    COMMAND input_view_token_unit_sampler_slot_mut slot_kinds)
set_tests_properties(input_view_token_unit_sampler_slot_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The placed-or-copied placement check drops placement 2,
# so a copied resource with no desktop object uses the plain
# sentence: desktop_placement expects placement 2 to be
# refused as placed or copied and fails once it is refused
# as having no desktop resource.
string(REPLACE "if (facts.placement == 1 || facts.placement == 2)"
    "if (facts.placement == 1)"
    input_view_token_unit_desktop_placement_text "${input_view_token_unit_text}")
if(input_view_token_unit_desktop_placement_text STREQUAL input_view_token_unit_text)
    message(FATAL_ERROR "input_view_token.h lost the anchor used by input_view_token_unit_desktop_placement_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_desktop_placement/startup_stubs/input_view_token.h"
    "${input_view_token_unit_desktop_placement_text}")
add_executable(input_view_token_unit_desktop_placement_mut tests/input_view_token_unit_check.cpp)
target_include_directories(input_view_token_unit_desktop_placement_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/input_view_token_unit_desktop_placement" src)
target_compile_features(input_view_token_unit_desktop_placement_mut PRIVATE cxx_std_17)
add_test(NAME input_view_token_unit_desktop_placement_mut
    COMMAND input_view_token_unit_desktop_placement_mut desktop_placement)
set_tests_properties(input_view_token_unit_desktop_placement_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
