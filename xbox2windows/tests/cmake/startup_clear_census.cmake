# Portable C++17 device-free unit and mutation tests for
# x2w_startup::clear_size_class and x2w_startup::ClearCensus
# (src/startup_stubs/clear_census.h, Refs #1149): size-class boundaries
# from 0 to UINT64_MAX, dedup by every ClearKey field with first-seen
# frame and call counts, the exact "x2w-render clear ..." line format,
# the 128-shape capacity with overflow counting, and periodic-delta
# versus forced-report semantics. No device is needed.
add_executable(startup_clear_census_check tests/startup_clear_census_check.cpp)
target_include_directories(startup_clear_census_check PRIVATE src)
target_compile_features(startup_clear_census_check PRIVATE cxx_std_17)
foreach(clear_census_case IN ITEMS
        size_class_bounds dedup_and_fields capacity_overflow periodic_vs_forced)
    add_test(NAME startup_clear_census_${clear_census_case} COMMAND startup_clear_census_check ${clear_census_case})
endforeach()
add_test(NAME startup_clear_census_all COMMAND startup_clear_census_check)
set_tests_properties(startup_clear_census_size_class_bounds startup_clear_census_dedup_and_fields
    startup_clear_census_capacity_overflow startup_clear_census_periodic_vs_forced
    startup_clear_census_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_physical_owns_last_page_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of clear_census.h with one guard dropped, and runs the case that
# guard must catch. Each control must fail (WILL_FAIL TRUE); a control
# that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/clear_census.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/clear_census.h" clear_census_text)

# (a) The size-class loop counts the bits of size - 1: without the - 1,
# every non-zero size lands one class too high, so size_class_bounds fails.
string(REPLACE "size ? size - 1 : 0" "size ? size : 0" clear_census_size_class_text
    "${clear_census_text}")
if(clear_census_size_class_text STREQUAL clear_census_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by startup_clear_census_size_class_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_size_class/startup_stubs/clear_census.h"
    "${clear_census_size_class_text}")
add_executable(startup_clear_census_size_class_mut tests/startup_clear_census_check.cpp)
target_include_directories(startup_clear_census_size_class_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_size_class")
target_include_directories(startup_clear_census_size_class_mut PRIVATE src)
target_compile_features(startup_clear_census_size_class_mut PRIVATE cxx_std_17)
add_test(NAME startup_clear_census_size_class_mut COMMAND startup_clear_census_size_class_mut size_class_bounds)
set_tests_properties(startup_clear_census_size_class_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) ClearKey equality drops the value-bits comparison: keys differing
# only in bits dedup into one entry, so dedup_and_fields fails.
string(REPLACE " && bits == other.bits" "" clear_census_dedup_bits_text "${clear_census_text}")
if(clear_census_dedup_bits_text STREQUAL clear_census_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by startup_clear_census_dedup_bits_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_dedup_bits/startup_stubs/clear_census.h"
    "${clear_census_dedup_bits_text}")
add_executable(startup_clear_census_dedup_bits_mut tests/startup_clear_census_check.cpp)
target_include_directories(startup_clear_census_dedup_bits_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_dedup_bits")
target_include_directories(startup_clear_census_dedup_bits_mut PRIVATE src)
target_compile_features(startup_clear_census_dedup_bits_mut PRIVATE cxx_std_17)
add_test(NAME startup_clear_census_dedup_bits_mut COMMAND startup_clear_census_dedup_bits_mut dedup_and_fields)
set_tests_properties(startup_clear_census_dedup_bits_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) note() stores a new shape without advancing used_: every shape
# overwrites slot 0, so capacity_overflow fails at the capacity check.
string(REPLACE "entries_[used_++] = {key, frame};" "entries_[used_] = {key, frame};"
    clear_census_capacity_no_advance_text "${clear_census_text}")
if(clear_census_capacity_no_advance_text STREQUAL clear_census_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by startup_clear_census_capacity_no_advance_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_capacity_no_advance/startup_stubs/clear_census.h"
    "${clear_census_capacity_no_advance_text}")
add_executable(startup_clear_census_capacity_no_advance_mut tests/startup_clear_census_check.cpp)
target_include_directories(startup_clear_census_capacity_no_advance_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_capacity_no_advance")
target_include_directories(startup_clear_census_capacity_no_advance_mut PRIVATE src)
target_compile_features(startup_clear_census_capacity_no_advance_mut PRIVATE cxx_std_17)
add_test(NAME startup_clear_census_capacity_no_advance_mut COMMAND startup_clear_census_capacity_no_advance_mut capacity_overflow)
set_tests_properties(startup_clear_census_capacity_no_advance_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) note() counts an overflow shape against total_ instead of
# overflow_: the header reports the wrong totals, so capacity_overflow fails.
string(REPLACE "++overflow_" "++total_" clear_census_overflow_count_text "${clear_census_text}")
if(clear_census_overflow_count_text STREQUAL clear_census_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by startup_clear_census_overflow_count_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_overflow_count/startup_stubs/clear_census.h"
    "${clear_census_overflow_count_text}")
add_executable(startup_clear_census_overflow_count_mut tests/startup_clear_census_check.cpp)
target_include_directories(startup_clear_census_overflow_count_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_overflow_count")
target_include_directories(startup_clear_census_overflow_count_mut PRIVATE src)
target_compile_features(startup_clear_census_overflow_count_mut PRIVATE cxx_std_17)
add_test(NAME startup_clear_census_overflow_count_mut COMMAND startup_clear_census_overflow_count_mut capacity_overflow)
set_tests_properties(startup_clear_census_overflow_count_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The periodic report's unchanged gate is inverted: the first
# periodic report returns without emitting, so periodic_vs_forced fails.
string(REPLACE "total_ == reported_" "total_ != reported_" clear_census_periodic_gate_text
    "${clear_census_text}")
if(clear_census_periodic_gate_text STREQUAL clear_census_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by startup_clear_census_periodic_gate_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_periodic_gate/startup_stubs/clear_census.h"
    "${clear_census_periodic_gate_text}")
add_executable(startup_clear_census_periodic_gate_mut tests/startup_clear_census_check.cpp)
target_include_directories(startup_clear_census_periodic_gate_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_periodic_gate")
target_include_directories(startup_clear_census_periodic_gate_mut PRIVATE src)
target_compile_features(startup_clear_census_periodic_gate_mut PRIVATE cxx_std_17)
add_test(NAME startup_clear_census_periodic_gate_mut COMMAND startup_clear_census_periodic_gate_mut periodic_vs_forced)
set_tests_properties(startup_clear_census_periodic_gate_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The periodic report's per-entry delta test is inverted: the changed
# entry is skipped and the unchanged ones are emitted, so
# periodic_vs_forced fails.
string(REPLACE "entry.calls == entry.reported" "entry.calls != entry.reported"
    clear_census_entry_delta_text "${clear_census_text}")
if(clear_census_entry_delta_text STREQUAL clear_census_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by startup_clear_census_entry_delta_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_entry_delta/startup_stubs/clear_census.h"
    "${clear_census_entry_delta_text}")
add_executable(startup_clear_census_entry_delta_mut tests/startup_clear_census_check.cpp)
target_include_directories(startup_clear_census_entry_delta_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_entry_delta")
target_include_directories(startup_clear_census_entry_delta_mut PRIVATE src)
target_compile_features(startup_clear_census_entry_delta_mut PRIVATE cxx_std_17)
add_test(NAME startup_clear_census_entry_delta_mut COMMAND startup_clear_census_entry_delta_mut periodic_vs_forced)
set_tests_properties(startup_clear_census_entry_delta_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
