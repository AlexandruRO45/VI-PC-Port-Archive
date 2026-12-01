# Portable C++17 unit, boundary, and mutation tests for the
# x2w_startup presented-plane helpers in
# src/startup_stubs/present_planes.h (Refs #1149):
# present_plane_resource() (null planes, index >= count including
# 0 == 0 and index == count, an unreadable 0x18-byte record,
# resource_count == 0, a null resource array, an unreadable
# 8-byte resource array, the first entry when resource_count > 1,
# multi-plane indexing at the default 0x48 stride and at a custom
# stride, and the 0x18/8 readability sizes);
# select_presented_planes() (plane 0 alone by default, composite
# opt-in even for 1 or 0 planes, an explicit wanted plane
# overriding composite including wanted == 0 and wanted ==
# planes - 1, and the out-of-range fallback to only=0, all=false
# including wanted == planes and planes == 0, even with composite);
# and composite_steps() (null resources, count == 0, max_steps ==
# 0, the first drawn plane opaque with later planes blended even
# when plane 0 is null, adjacent and non-adjacent repeat surfaces
# deduplicated keeping the earliest plane index, and max_steps
# truncation mid-list after nulls and duplicates). No device is
# needed: the check is header-only against src.
add_executable(present_planes_unit_check tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_check PRIVATE src)
target_compile_features(present_planes_unit_check PRIVATE cxx_std_17)
foreach(present_planes_unit_case IN ITEMS
        resource_null_planes resource_index_zero_count
        resource_index_at_count resource_unreadable_record
        resource_zero_resource_count resource_null_resources
        resource_unreadable_resource_array resource_first_of_many
        resource_multi_plane_default_stride
        resource_multi_plane_custom_stride resource_readable_sizes
        select_default_plane0 select_composite_opt_in
        select_composite_single_plane select_composite_zero_planes
        select_wanted_overrides_composite
        select_wanted_zero_overrides_composite select_wanted_last_plane
        select_wanted_at_count_fallback select_wanted_past_count_fallback
        select_wanted_zero_planes_fallback
        composite_null_resources composite_zero_count
        composite_zero_max_steps composite_first_opaque_rest_blended
        composite_skip_null_first_plane_opaque composite_skip_null_middle
        composite_dedup_adjacent composite_dedup_nonadjacent
        composite_max_steps_truncation
        composite_max_steps_after_nulls_duplicates
        composite_single_plane composite_all_null)
    add_test(NAME present_planes_unit_${present_planes_unit_case}
        COMMAND present_planes_unit_check ${present_planes_unit_case})
endforeach()
add_test(NAME present_planes_unit_all COMMAND present_planes_unit_check)
set_tests_properties(
    present_planes_unit_resource_null_planes
    present_planes_unit_resource_index_zero_count
    present_planes_unit_resource_index_at_count
    present_planes_unit_resource_unreadable_record
    present_planes_unit_resource_zero_resource_count
    present_planes_unit_resource_null_resources
    present_planes_unit_resource_unreadable_resource_array
    present_planes_unit_resource_first_of_many
    present_planes_unit_resource_multi_plane_default_stride
    present_planes_unit_resource_multi_plane_custom_stride
    present_planes_unit_resource_readable_sizes
    present_planes_unit_select_default_plane0
    present_planes_unit_select_composite_opt_in
    present_planes_unit_select_composite_single_plane
    present_planes_unit_select_composite_zero_planes
    present_planes_unit_select_wanted_overrides_composite
    present_planes_unit_select_wanted_zero_overrides_composite
    present_planes_unit_select_wanted_last_plane
    present_planes_unit_select_wanted_at_count_fallback
    present_planes_unit_select_wanted_past_count_fallback
    present_planes_unit_select_wanted_zero_planes_fallback
    present_planes_unit_composite_null_resources
    present_planes_unit_composite_zero_count
    present_planes_unit_composite_zero_max_steps
    present_planes_unit_composite_first_opaque_rest_blended
    present_planes_unit_composite_skip_null_first_plane_opaque
    present_planes_unit_composite_skip_null_middle
    present_planes_unit_composite_dedup_adjacent
    present_planes_unit_composite_dedup_nonadjacent
    present_planes_unit_composite_max_steps_truncation
    present_planes_unit_composite_max_steps_after_nulls_duplicates
    present_planes_unit_composite_single_plane
    present_planes_unit_composite_all_null
    present_planes_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/present_planes.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/present_planes.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/present_planes.h"
    present_planes_unit_text)

# (a) The index bound admits index == count:
# resource_index_at_count expects no resource at index 2 of 2
# planes and fails once the record is read instead.
string(REPLACE "if (!planes || index >= count) return 0;"
    "if (!planes || index > count) return 0;"
    present_planes_unit_index_bounds_text "${present_planes_unit_text}")
if(present_planes_unit_index_bounds_text STREQUAL present_planes_unit_text)
    message(FATAL_ERROR "present_planes.h lost the anchor used by present_planes_unit_index_bounds_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_index_bounds/startup_stubs/present_planes.h"
    "${present_planes_unit_index_bounds_text}")
add_executable(present_planes_unit_index_bounds_mut tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_index_bounds_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_index_bounds" src)
target_compile_features(present_planes_unit_index_bounds_mut PRIVATE cxx_std_17)
add_test(NAME present_planes_unit_index_bounds_mut
    COMMAND present_planes_unit_index_bounds_mut resource_index_at_count)
set_tests_properties(present_planes_unit_index_bounds_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) A plane with resource_count == 0 returns its first resource:
# resource_zero_resource_count expects 0 and fails once the live
# array is read instead.
string(REPLACE "resource_count == 0"
    "(resource_count == 0 && false)"
    present_planes_unit_zero_res_count_text "${present_planes_unit_text}")
if(present_planes_unit_zero_res_count_text STREQUAL present_planes_unit_text)
    message(FATAL_ERROR "present_planes.h lost the anchor used by present_planes_unit_zero_res_count_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_zero_res_count/startup_stubs/present_planes.h"
    "${present_planes_unit_zero_res_count_text}")
add_executable(present_planes_unit_zero_res_count_mut tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_zero_res_count_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_zero_res_count" src)
target_compile_features(present_planes_unit_zero_res_count_mut PRIVATE cxx_std_17)
add_test(NAME present_planes_unit_zero_res_count_mut
    COMMAND present_planes_unit_zero_res_count_mut resource_zero_resource_count)
set_tests_properties(present_planes_unit_zero_res_count_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Composite no longer loses to an explicit wanted plane:
# select_wanted_overrides_composite expects all=false with
# wanted 1 and composite true, and fails once the independent
# composite branch also sets all=true.
string(REPLACE "else if (composite)"
    "if (composite)"
    present_planes_unit_select_composite_override_text "${present_planes_unit_text}")
if(present_planes_unit_select_composite_override_text STREQUAL present_planes_unit_text)
    message(FATAL_ERROR "present_planes.h lost the anchor used by present_planes_unit_select_composite_override_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_select_composite_override/startup_stubs/present_planes.h"
    "${present_planes_unit_select_composite_override_text}")
add_executable(present_planes_unit_select_composite_override_mut tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_select_composite_override_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_select_composite_override" src)
target_compile_features(present_planes_unit_select_composite_override_mut PRIVATE cxx_std_17)
add_test(NAME present_planes_unit_select_composite_override_mut
    COMMAND present_planes_unit_select_composite_override_mut select_wanted_overrides_composite)
set_tests_properties(present_planes_unit_select_composite_override_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The wanted-plane bound admits wanted == planes:
# select_wanted_at_count_fallback expects only=0 and fails once
# wanted 2 of 2 planes is kept as only=2.
string(REPLACE "static_cast<unsigned long>(wanted) < planes"
    "static_cast<unsigned long>(wanted) <= planes"
    present_planes_unit_select_wanted_upper_text "${present_planes_unit_text}")
if(present_planes_unit_select_wanted_upper_text STREQUAL present_planes_unit_text)
    message(FATAL_ERROR "present_planes.h lost the anchor used by present_planes_unit_select_wanted_upper_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_select_wanted_upper/startup_stubs/present_planes.h"
    "${present_planes_unit_select_wanted_upper_text}")
add_executable(present_planes_unit_select_wanted_upper_mut tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_select_wanted_upper_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_select_wanted_upper" src)
target_compile_features(present_planes_unit_select_wanted_upper_mut PRIVATE cxx_std_17)
add_test(NAME present_planes_unit_select_wanted_upper_mut
    COMMAND present_planes_unit_select_wanted_upper_mut select_wanted_at_count_fallback)
set_tests_properties(present_planes_unit_select_wanted_upper_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) Opacity follows the plane index, not the first drawn plane:
# composite_skip_null_first_plane_opaque expects plane 1 drawn
# opaque and fails once it is blended because i != 0.
string(REPLACE "PlaneStep{i, written != 0}"
    "PlaneStep{i, i != 0}"
    present_planes_unit_composite_first_opaque_text "${present_planes_unit_text}")
if(present_planes_unit_composite_first_opaque_text STREQUAL present_planes_unit_text)
    message(FATAL_ERROR "present_planes.h lost the anchor used by present_planes_unit_composite_first_opaque_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_composite_first_opaque/startup_stubs/present_planes.h"
    "${present_planes_unit_composite_first_opaque_text}")
add_executable(present_planes_unit_composite_first_opaque_mut tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_composite_first_opaque_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_composite_first_opaque" src)
target_compile_features(present_planes_unit_composite_first_opaque_mut PRIVATE cxx_std_17)
add_test(NAME present_planes_unit_composite_first_opaque_mut
    COMMAND present_planes_unit_composite_first_opaque_mut composite_skip_null_first_plane_opaque)
set_tests_properties(present_planes_unit_composite_first_opaque_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) Repeat surfaces are drawn again instead of deduplicated:
# composite_dedup_nonadjacent expects three steps for
# {0x1111, 0x2222, 0x1111, 0x3333} and fails once the repeat at
# plane 2 is drawn a second time.
string(REPLACE "if (repeat) continue;"
    "if (repeat && false) continue;"
    present_planes_unit_composite_dedup_text "${present_planes_unit_text}")
if(present_planes_unit_composite_dedup_text STREQUAL present_planes_unit_text)
    message(FATAL_ERROR "present_planes.h lost the anchor used by present_planes_unit_composite_dedup_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_composite_dedup/startup_stubs/present_planes.h"
    "${present_planes_unit_composite_dedup_text}")
add_executable(present_planes_unit_composite_dedup_mut tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_composite_dedup_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_composite_dedup" src)
target_compile_features(present_planes_unit_composite_dedup_mut PRIVATE cxx_std_17)
add_test(NAME present_planes_unit_composite_dedup_mut
    COMMAND present_planes_unit_composite_dedup_mut composite_dedup_nonadjacent)
set_tests_properties(present_planes_unit_composite_dedup_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (g) max_steps no longer truncates the composite:
# composite_max_steps_truncation expects two steps for four
# distinct planes with max_steps 2 and fails once all four are
# written. The replacement keeps max_steps referenced via
# (void)max_steps, so the mutant still compiles under
# -Werror=unused-parameter.
string(REPLACE "written < max_steps"
    "((void)max_steps, true)"
    present_planes_unit_composite_max_steps_text "${present_planes_unit_text}")
if(present_planes_unit_composite_max_steps_text STREQUAL present_planes_unit_text)
    message(FATAL_ERROR "present_planes.h lost the anchor used by present_planes_unit_composite_max_steps_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_composite_max_steps/startup_stubs/present_planes.h"
    "${present_planes_unit_composite_max_steps_text}")
add_executable(present_planes_unit_composite_max_steps_mut tests/present_planes_unit_check.cpp)
target_include_directories(present_planes_unit_composite_max_steps_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/present_planes_unit_composite_max_steps" src)
target_compile_features(present_planes_unit_composite_max_steps_mut PRIVATE cxx_std_17)
add_test(NAME present_planes_unit_composite_max_steps_mut
    COMMAND present_planes_unit_composite_max_steps_mut composite_max_steps_truncation)
set_tests_properties(present_planes_unit_composite_max_steps_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
