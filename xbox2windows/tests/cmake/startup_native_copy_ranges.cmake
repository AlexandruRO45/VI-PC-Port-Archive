# Portable C++17 unit, differential-fuzz and mutation tests for
# x2w_startup::NativeCopyRanges (src/startup_stubs/native_copy_ranges.h,
# Refs #1149): empty and inverted ranges are no-ops, adjacent spans
# coalesce, one add bridges several spans, cpu_write splits and trims,
# coverage reports none/partial/full across exact edges and the
# UINT64_MAX endpoint, and a deterministic 1500-step fuzz run matches an
# independent reference model at every step. No device is needed.
add_executable(startup_native_copy_ranges_check tests/startup_native_copy_ranges_check.cpp)
target_include_directories(startup_native_copy_ranges_check PRIVATE src)
target_compile_features(startup_native_copy_ranges_check PRIVATE cxx_std_17)
foreach(copy_ranges_case IN ITEMS
        empty_and_inverted adjacent_coalesce bridge_multi_spans split_middle
        boundary_coverage diff_fuzz)
    add_test(NAME startup_native_copy_ranges_${copy_ranges_case} COMMAND startup_native_copy_ranges_check ${copy_ranges_case})
endforeach()
add_test(NAME startup_native_copy_ranges_all COMMAND startup_native_copy_ranges_check)
set_tests_properties(startup_native_copy_ranges_empty_and_inverted startup_native_copy_ranges_adjacent_coalesce
    startup_native_copy_ranges_bridge_multi_spans startup_native_copy_ranges_split_middle
    startup_native_copy_ranges_boundary_coverage startup_native_copy_ranges_diff_fuzz
    startup_native_copy_ranges_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_physical_owns_last_page_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of native_copy_ranges.h with one guard dropped, and runs the case
# that guard must catch. Each control must fail (WILL_FAIL TRUE); a control
# that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/native_copy_ranges.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/native_copy_ranges.h" native_copy_ranges_text)

# (a) The add() lower_bound skips a span ending exactly at the new begin:
# an adjacent left span is no longer merged, so adjacent_coalesce fails.
string(REPLACE "row.end < start" "row.end <= start" native_copy_ranges_add_left_text
    "${native_copy_ranges_text}")
if(native_copy_ranges_add_left_text STREQUAL native_copy_ranges_text)
    message(FATAL_ERROR "native_copy_ranges.h lost the anchor used by startup_native_copy_ranges_add_left_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_add_left/startup_stubs/native_copy_ranges.h"
    "${native_copy_ranges_add_left_text}")
add_executable(startup_native_copy_ranges_add_left_mut tests/startup_native_copy_ranges_check.cpp)
target_include_directories(startup_native_copy_ranges_add_left_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_add_left")
target_include_directories(startup_native_copy_ranges_add_left_mut PRIVATE src)
target_compile_features(startup_native_copy_ranges_add_left_mut PRIVATE cxx_std_17)
add_test(NAME startup_native_copy_ranges_add_left_mut COMMAND startup_native_copy_ranges_add_left_mut adjacent_coalesce)
set_tests_properties(startup_native_copy_ranges_add_left_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The add() merge loop stops before a span beginning exactly at the
# new end: the rightmost bridged span is no longer merged, so
# bridge_multi_spans fails.
string(REPLACE "last->begin <= end" "last->begin < end" native_copy_ranges_add_right_text
    "${native_copy_ranges_text}")
if(native_copy_ranges_add_right_text STREQUAL native_copy_ranges_text)
    message(FATAL_ERROR "native_copy_ranges.h lost the anchor used by startup_native_copy_ranges_add_right_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_add_right/startup_stubs/native_copy_ranges.h"
    "${native_copy_ranges_add_right_text}")
add_executable(startup_native_copy_ranges_add_right_mut tests/startup_native_copy_ranges_check.cpp)
target_include_directories(startup_native_copy_ranges_add_right_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_add_right")
target_include_directories(startup_native_copy_ranges_add_right_mut PRIVATE src)
target_compile_features(startup_native_copy_ranges_add_right_mut PRIVATE cxx_std_17)
add_test(NAME startup_native_copy_ranges_add_right_mut COMMAND startup_native_copy_ranges_add_right_mut bridge_multi_spans)
set_tests_properties(startup_native_copy_ranges_add_right_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Dropping the split insert in cpu_write(): clearing the middle of a
# span keeps only its left half, so split_middle fails.
string(REPLACE "spans.insert(it, {end, old.end}); return;" "return;"
    native_copy_ranges_cpu_write_split_text "${native_copy_ranges_text}")
if(native_copy_ranges_cpu_write_split_text STREQUAL native_copy_ranges_text)
    message(FATAL_ERROR "native_copy_ranges.h lost the anchor used by startup_native_copy_ranges_cpu_write_split_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_cpu_write_split/startup_stubs/native_copy_ranges.h"
    "${native_copy_ranges_cpu_write_split_text}")
add_executable(startup_native_copy_ranges_cpu_write_split_mut tests/startup_native_copy_ranges_check.cpp)
target_include_directories(startup_native_copy_ranges_cpu_write_split_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_cpu_write_split")
target_include_directories(startup_native_copy_ranges_cpu_write_split_mut PRIVATE src)
target_compile_features(startup_native_copy_ranges_cpu_write_split_mut PRIVATE cxx_std_17)
add_test(NAME startup_native_copy_ranges_cpu_write_split_mut COMMAND startup_native_copy_ranges_cpu_write_split_mut split_middle)
set_tests_properties(startup_native_copy_ranges_cpu_write_split_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The coverage() lower_bound treats a span ending exactly at the query
# begin as overlapping: a query starting in the gap reports partial
# instead of none, so boundary_coverage fails.
string(REPLACE "s.end <= start" "s.end < start" native_copy_ranges_coverage_gap_text
    "${native_copy_ranges_text}")
if(native_copy_ranges_coverage_gap_text STREQUAL native_copy_ranges_text)
    message(FATAL_ERROR "native_copy_ranges.h lost the anchor used by startup_native_copy_ranges_coverage_gap_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_coverage_gap/startup_stubs/native_copy_ranges.h"
    "${native_copy_ranges_coverage_gap_text}")
add_executable(startup_native_copy_ranges_coverage_gap_mut tests/startup_native_copy_ranges_check.cpp)
target_include_directories(startup_native_copy_ranges_coverage_gap_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_coverage_gap")
target_include_directories(startup_native_copy_ranges_coverage_gap_mut PRIVATE src)
target_compile_features(startup_native_copy_ranges_coverage_gap_mut PRIVATE cxx_std_17)
add_test(NAME startup_native_copy_ranges_coverage_gap_mut COMMAND startup_native_copy_ranges_coverage_gap_mut boundary_coverage)
set_tests_properties(startup_native_copy_ranges_coverage_gap_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The coverage() full test requires a strictly earlier span begin: a
# query aligned exactly with its span reports partial instead of full,
# so boundary_coverage fails.
string(REPLACE "row->begin <= begin" "row->begin < begin" native_copy_ranges_coverage_left_text
    "${native_copy_ranges_text}")
if(native_copy_ranges_coverage_left_text STREQUAL native_copy_ranges_text)
    message(FATAL_ERROR "native_copy_ranges.h lost the anchor used by startup_native_copy_ranges_coverage_left_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_coverage_left/startup_stubs/native_copy_ranges.h"
    "${native_copy_ranges_coverage_left_text}")
add_executable(startup_native_copy_ranges_coverage_left_mut tests/startup_native_copy_ranges_check.cpp)
target_include_directories(startup_native_copy_ranges_coverage_left_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_coverage_left")
target_include_directories(startup_native_copy_ranges_coverage_left_mut PRIVATE src)
target_compile_features(startup_native_copy_ranges_coverage_left_mut PRIVATE cxx_std_17)
add_test(NAME startup_native_copy_ranges_coverage_left_mut COMMAND startup_native_copy_ranges_coverage_left_mut boundary_coverage)
set_tests_properties(startup_native_copy_ranges_coverage_left_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The coverage() empty guard accepts begin == end: an empty query
# inside a span reports full instead of none, so empty_and_inverted fails.
string(REPLACE "if (begin >= end) return CopyCoverage::none;" "if (begin > end) return CopyCoverage::none;"
    native_copy_ranges_coverage_empty_text "${native_copy_ranges_text}")
if(native_copy_ranges_coverage_empty_text STREQUAL native_copy_ranges_text)
    message(FATAL_ERROR "native_copy_ranges.h lost the anchor used by startup_native_copy_ranges_coverage_empty_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_coverage_empty/startup_stubs/native_copy_ranges.h"
    "${native_copy_ranges_coverage_empty_text}")
add_executable(startup_native_copy_ranges_coverage_empty_mut tests/startup_native_copy_ranges_check.cpp)
target_include_directories(startup_native_copy_ranges_coverage_empty_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/native_copy_ranges_coverage_empty")
target_include_directories(startup_native_copy_ranges_coverage_empty_mut PRIVATE src)
target_compile_features(startup_native_copy_ranges_coverage_empty_mut PRIVATE cxx_std_17)
add_test(NAME startup_native_copy_ranges_coverage_empty_mut COMMAND startup_native_copy_ranges_coverage_empty_mut empty_and_inverted)
set_tests_properties(startup_native_copy_ranges_coverage_empty_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
