# Portable C++17 unit, boundary, and mutation tests for
# x2w_startup::ViewHeapSelection and x2w_startup::ComputeTables in
# src/startup_stubs/list_compute_root.h (Refs #1149):
# ViewHeapSelection::note() (defaults; logical == desktop vs
# logical == desktop + 1 for the graphics heap; a shader-visible
# note updating compute without clobbering graphics and vice
# versa; both sides from one note; a later note replacing the
# selected heaps); and ComputeTables (initial signature nullptr
# with empty slots 0..15; valid sets at 0 and 15 and an overwrite
# at 7; the same signature or heap, and nullptr over an unset
# signature, keeping the tables; a different signature, nullptr
# over a set signature, or a different view heap clearing all 16
# slots while keeping out_of_range_count() and the active
# signature; set_table at 16 and UINT_MAX refused and counted,
# with table() past the range returning an empty table, and the
# refusal count surviving a signature change). No device is
# needed: the check is header-only against src.
add_executable(list_compute_root_unit_check tests/list_compute_root_unit_check.cpp)
target_include_directories(list_compute_root_unit_check PRIVATE src)
target_compile_features(list_compute_root_unit_check PRIVATE cxx_std_17)
foreach(list_compute_root_unit_case IN ITEMS
        selection_defaults selection_equal_counts
        selection_logical_plus_one
        selection_shader_visible_updates_compute
        selection_shader_visible_false_keeps_compute
        selection_shader_visible_keeps_graphics
        selection_graphics_keeps_compute
        selection_both_flags_one_call selection_later_note_replaces
        tables_initial_empty tables_set_table_ends
        tables_set_table_middle_overwrite
        tables_same_signature_keeps_tables
        tables_null_signature_when_unset_keeps_tables
        tables_signature_change_clears
        tables_null_signature_from_set_clears
        tables_same_heap_keeps_tables tables_heap_change_clears
        tables_set_table_bounds tables_out_of_range_count_preserved)
    add_test(NAME list_compute_root_unit_${list_compute_root_unit_case}
        COMMAND list_compute_root_unit_check ${list_compute_root_unit_case})
endforeach()
add_test(NAME list_compute_root_unit_all COMMAND list_compute_root_unit_check)
set_tests_properties(
    list_compute_root_unit_selection_defaults
    list_compute_root_unit_selection_equal_counts
    list_compute_root_unit_selection_logical_plus_one
    list_compute_root_unit_selection_shader_visible_updates_compute
    list_compute_root_unit_selection_shader_visible_false_keeps_compute
    list_compute_root_unit_selection_shader_visible_keeps_graphics
    list_compute_root_unit_selection_graphics_keeps_compute
    list_compute_root_unit_selection_both_flags_one_call
    list_compute_root_unit_selection_later_note_replaces
    list_compute_root_unit_tables_initial_empty
    list_compute_root_unit_tables_set_table_ends
    list_compute_root_unit_tables_set_table_middle_overwrite
    list_compute_root_unit_tables_same_signature_keeps_tables
    list_compute_root_unit_tables_null_signature_when_unset_keeps_tables
    list_compute_root_unit_tables_signature_change_clears
    list_compute_root_unit_tables_null_signature_from_set_clears
    list_compute_root_unit_tables_same_heap_keeps_tables
    list_compute_root_unit_tables_heap_change_clears
    list_compute_root_unit_tables_set_table_bounds
    list_compute_root_unit_tables_out_of_range_count_preserved
    list_compute_root_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/list_compute_root.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/list_compute_root.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/list_compute_root.h"
    list_compute_root_unit_text)

# (a) The graphics bound admits logical == desktop:
# selection_equal_counts expects no heap selected at 5 == 5 and
# fails once the wrapper is taken for graphics instead.
string(REPLACE "if (logical_count > desktop_count) graphics = wrapper;"
    "if (logical_count >= desktop_count) graphics = wrapper;"
    list_compute_root_unit_heap_strict_gt_text "${list_compute_root_unit_text}")
if(list_compute_root_unit_heap_strict_gt_text STREQUAL list_compute_root_unit_text)
    message(FATAL_ERROR "list_compute_root.h lost the anchor used by list_compute_root_unit_heap_strict_gt_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_heap_strict_gt/startup_stubs/list_compute_root.h"
    "${list_compute_root_unit_heap_strict_gt_text}")
add_executable(list_compute_root_unit_heap_strict_gt_mut tests/list_compute_root_unit_check.cpp)
target_include_directories(list_compute_root_unit_heap_strict_gt_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_heap_strict_gt" src)
target_compile_features(list_compute_root_unit_heap_strict_gt_mut PRIVATE cxx_std_17)
add_test(NAME list_compute_root_unit_heap_strict_gt_mut
    COMMAND list_compute_root_unit_heap_strict_gt_mut selection_equal_counts)
set_tests_properties(list_compute_root_unit_heap_strict_gt_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) Compute is selected even for a CPU-only heap:
# selection_shader_visible_false_keeps_compute expects the compute
# heap to survive a shader_visible=false note and fails once the
# note overwrites it unconditionally. The replacement keeps
# shader_visible referenced via (void)shader_visible, so the mutant
# still compiles under -Werror=unused-parameter.
string(REPLACE "if (shader_visible) compute = wrapper;"
    "compute = wrapper; (void)shader_visible;"
    list_compute_root_unit_compute_shader_visible_text "${list_compute_root_unit_text}")
if(list_compute_root_unit_compute_shader_visible_text STREQUAL list_compute_root_unit_text)
    message(FATAL_ERROR "list_compute_root.h lost the anchor used by list_compute_root_unit_compute_shader_visible_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_compute_shader_visible/startup_stubs/list_compute_root.h"
    "${list_compute_root_unit_compute_shader_visible_text}")
add_executable(list_compute_root_unit_compute_shader_visible_mut tests/list_compute_root_unit_check.cpp)
target_include_directories(list_compute_root_unit_compute_shader_visible_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_compute_shader_visible" src)
target_compile_features(list_compute_root_unit_compute_shader_visible_mut PRIVATE cxx_std_17)
add_test(NAME list_compute_root_unit_compute_shader_visible_mut
    COMMAND list_compute_root_unit_compute_shader_visible_mut selection_shader_visible_false_keeps_compute)
set_tests_properties(list_compute_root_unit_compute_shader_visible_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) A different signature no longer clears the tables:
# tables_signature_change_clears expects all 16 slots empty after
# the change and fails once the old tables survive.
string(REPLACE "if (signature != signature_) clear();"
    "if (signature != signature_) (void)signature_;"
    list_compute_root_unit_sig_change_clear_text "${list_compute_root_unit_text}")
if(list_compute_root_unit_sig_change_clear_text STREQUAL list_compute_root_unit_text)
    message(FATAL_ERROR "list_compute_root.h lost the anchor used by list_compute_root_unit_sig_change_clear_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_sig_change_clear/startup_stubs/list_compute_root.h"
    "${list_compute_root_unit_sig_change_clear_text}")
add_executable(list_compute_root_unit_sig_change_clear_mut tests/list_compute_root_unit_check.cpp)
target_include_directories(list_compute_root_unit_sig_change_clear_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_sig_change_clear" src)
target_compile_features(list_compute_root_unit_sig_change_clear_mut PRIVATE cxx_std_17)
add_test(NAME list_compute_root_unit_sig_change_clear_mut
    COMMAND list_compute_root_unit_sig_change_clear_mut tables_signature_change_clears)
set_tests_properties(list_compute_root_unit_sig_change_clear_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) A different view heap no longer clears the tables:
# tables_heap_change_clears expects all 16 slots empty after the
# change and fails once the old tables survive.
string(REPLACE "if (heap != view_heap_) clear();"
    "if (heap != view_heap_) (void)view_heap_;"
    list_compute_root_unit_heap_change_clear_text "${list_compute_root_unit_text}")
if(list_compute_root_unit_heap_change_clear_text STREQUAL list_compute_root_unit_text)
    message(FATAL_ERROR "list_compute_root.h lost the anchor used by list_compute_root_unit_heap_change_clear_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_heap_change_clear/startup_stubs/list_compute_root.h"
    "${list_compute_root_unit_heap_change_clear_text}")
add_executable(list_compute_root_unit_heap_change_clear_mut tests/list_compute_root_unit_check.cpp)
target_include_directories(list_compute_root_unit_heap_change_clear_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_heap_change_clear" src)
target_compile_features(list_compute_root_unit_heap_change_clear_mut PRIVATE cxx_std_17)
add_test(NAME list_compute_root_unit_heap_change_clear_mut
    COMMAND list_compute_root_unit_heap_change_clear_mut tables_heap_change_clears)
set_tests_properties(list_compute_root_unit_heap_change_clear_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The parameter bound is tightened by one, so the last valid
# parameter is refused: tables_set_table_ends expects slot 15 to
# accept its table and fails once it is refused. Loosening the
# bound instead would let set_table(16) write one table past the
# 16-entry array, tripping the stack protector and aborting the
# control instead of failing it by value (CTest does not invert a
# subprocess abort for WILL_FAIL), so the bound is mutated from
# the valid side.
string(REPLACE "if (parameter >= max_parameters) {"
    "if (parameter >= max_parameters - 1) {"
    list_compute_root_unit_param_upper_bound_text "${list_compute_root_unit_text}")
if(list_compute_root_unit_param_upper_bound_text STREQUAL list_compute_root_unit_text)
    message(FATAL_ERROR "list_compute_root.h lost the anchor used by list_compute_root_unit_param_upper_bound_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_param_upper_bound/startup_stubs/list_compute_root.h"
    "${list_compute_root_unit_param_upper_bound_text}")
add_executable(list_compute_root_unit_param_upper_bound_mut tests/list_compute_root_unit_check.cpp)
target_include_directories(list_compute_root_unit_param_upper_bound_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_param_upper_bound" src)
target_compile_features(list_compute_root_unit_param_upper_bound_mut PRIVATE cxx_std_17)
add_test(NAME list_compute_root_unit_param_upper_bound_mut
    COMMAND list_compute_root_unit_param_upper_bound_mut tables_set_table_ends)
set_tests_properties(list_compute_root_unit_param_upper_bound_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) Out-of-range sets are no longer counted:
# tables_out_of_range_count_preserved expects the count to reach
# 2 before a signature change and 3 after, and fails once the
# count stays 0. The replacement keeps out_of_range_ referenced
# via (void)out_of_range_, so the mutant still compiles under
# -Werror=unused-variable.
string(REPLACE "++out_of_range_;"
    "(void)out_of_range_;"
    list_compute_root_unit_out_of_range_counter_text "${list_compute_root_unit_text}")
if(list_compute_root_unit_out_of_range_counter_text STREQUAL list_compute_root_unit_text)
    message(FATAL_ERROR "list_compute_root.h lost the anchor used by list_compute_root_unit_out_of_range_counter_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_out_of_range_counter/startup_stubs/list_compute_root.h"
    "${list_compute_root_unit_out_of_range_counter_text}")
add_executable(list_compute_root_unit_out_of_range_counter_mut tests/list_compute_root_unit_check.cpp)
target_include_directories(list_compute_root_unit_out_of_range_counter_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_compute_root_unit_out_of_range_counter" src)
target_compile_features(list_compute_root_unit_out_of_range_counter_mut PRIVATE cxx_std_17)
add_test(NAME list_compute_root_unit_out_of_range_counter_mut
    COMMAND list_compute_root_unit_out_of_range_counter_mut tables_out_of_range_count_preserved)
set_tests_properties(list_compute_root_unit_out_of_range_counter_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
