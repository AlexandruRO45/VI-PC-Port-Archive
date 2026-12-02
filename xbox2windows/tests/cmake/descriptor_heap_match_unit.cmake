# Portable C++17 unit and mutation tests for
# x2w_startup::match_descriptor_heap
# (src/startup_stubs/descriptor_heap_match.h, Refs #1149):
# heap_count == 0 (including a count that truncates the
# search), a span callback that returns false, a zero
# increment, a handle below a heap start, the count boundary
# (offset / increment == count - 1 hits, == count does not),
# exact boundary hits (boundary_matches, newest heap wins),
# off-boundary fallback (off_boundary, newest heap wins, index
# rounded down), a boundary beating a newer fallback, large
# uint64_t handles near the top of the address space, and
# found() / none. No device is needed: the check is
# header-only against src.
add_executable(descriptor_heap_match_unit_check tests/descriptor_heap_match_unit_check.cpp)
target_include_directories(descriptor_heap_match_unit_check PRIVATE src)
target_compile_features(descriptor_heap_match_unit_check PRIVATE cxx_std_17)
foreach(descriptor_heap_match_unit_case IN ITEMS
        empty_count span_false zero_increment handle_below_start
        count_boundary exact_newest_boundary off_boundary_newest
        boundary_beats_fallback large_uint64 found_none)
    add_test(NAME descriptor_heap_match_unit_${descriptor_heap_match_unit_case}
        COMMAND descriptor_heap_match_unit_check ${descriptor_heap_match_unit_case})
endforeach()
add_test(NAME descriptor_heap_match_unit_all COMMAND descriptor_heap_match_unit_check)
set_tests_properties(
    descriptor_heap_match_unit_empty_count
    descriptor_heap_match_unit_span_false
    descriptor_heap_match_unit_zero_increment
    descriptor_heap_match_unit_handle_below_start
    descriptor_heap_match_unit_count_boundary
    descriptor_heap_match_unit_exact_newest_boundary
    descriptor_heap_match_unit_off_boundary_newest
    descriptor_heap_match_unit_boundary_beats_fallback
    descriptor_heap_match_unit_large_uint64
    descriptor_heap_match_unit_found_none
    descriptor_heap_match_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/descriptor_heap_match.h with one guard dropped
# or weakened, and runs the case that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested. Each one fails because the result is wrong, not
# because the build fails. There is no control for the increment
# guard: dropping it divides by zero, which CTest reports as a
# crash rather than an expected failure, so it has no clean
# WILL_FAIL control; zero_increment still exercises it directly.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/descriptor_heap_match.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/descriptor_heap_match.h"
    descriptor_heap_match_unit_text)

# (a) The span guard is weakened so a false return never
# skips the heap (the callback is still called, so the header
# still compiles): span_false expects a heap with no span to
# match nothing and fails once it returns heap 0 index 0 for
# the handle at its start.
string(REPLACE "if (!span(i, s) || !s.increment || handle < s.start) continue;"
    "if ((!span(i, s) && false) || !s.increment || handle < s.start) continue;"
    descriptor_heap_match_unit_span_guard_text "${descriptor_heap_match_unit_text}")
if(descriptor_heap_match_unit_span_guard_text STREQUAL descriptor_heap_match_unit_text)
    message(FATAL_ERROR "descriptor_heap_match.h lost the anchor used by descriptor_heap_match_unit_span_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_span_guard/startup_stubs/descriptor_heap_match.h"
    "${descriptor_heap_match_unit_span_guard_text}")
add_executable(descriptor_heap_match_unit_span_guard_mut tests/descriptor_heap_match_unit_check.cpp)
target_include_directories(descriptor_heap_match_unit_span_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_span_guard" src)
target_compile_features(descriptor_heap_match_unit_span_guard_mut PRIVATE cxx_std_17)
add_test(NAME descriptor_heap_match_unit_span_guard_mut
    COMMAND descriptor_heap_match_unit_span_guard_mut span_false)
set_tests_properties(descriptor_heap_match_unit_span_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The count guard is off by one (offset / increment >=
# count becomes > count), so a handle one increment past the
# last descriptor is admitted: count_boundary expects offset
# / increment == count to match nothing and fails once it
# returns heap 0 index count.
string(REPLACE "if (offset / s.increment >= s.count) continue;"
    "if (offset / s.increment > s.count) continue;"
    descriptor_heap_match_unit_count_guard_text "${descriptor_heap_match_unit_text}")
if(descriptor_heap_match_unit_count_guard_text STREQUAL descriptor_heap_match_unit_text)
    message(FATAL_ERROR "descriptor_heap_match.h lost the anchor used by descriptor_heap_match_unit_count_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_count_guard/startup_stubs/descriptor_heap_match.h"
    "${descriptor_heap_match_unit_count_guard_text}")
add_executable(descriptor_heap_match_unit_count_guard_mut tests/descriptor_heap_match_unit_check.cpp)
target_include_directories(descriptor_heap_match_unit_count_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_count_guard" src)
target_compile_features(descriptor_heap_match_unit_count_guard_mut PRIVATE cxx_std_17)
add_test(NAME descriptor_heap_match_unit_count_guard_mut
    COMMAND descriptor_heap_match_unit_count_guard_mut count_boundary)
set_tests_properties(descriptor_heap_match_unit_count_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The boundary test is dropped (offset % increment == 0
# becomes true), so the first off-boundary heap is reported
# as an exact hit: off_boundary_newest expects a handle off
# every boundary to take the newest heap with off_boundary
# true and fails once it returns boundary_matches 1 and
# off_boundary false.
string(REPLACE "if (offset % s.increment == 0) {"
    "if (true) {"
    descriptor_heap_match_unit_boundary_mod_text "${descriptor_heap_match_unit_text}")
if(descriptor_heap_match_unit_boundary_mod_text STREQUAL descriptor_heap_match_unit_text)
    message(FATAL_ERROR "descriptor_heap_match.h lost the anchor used by descriptor_heap_match_unit_boundary_mod_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_boundary_mod/startup_stubs/descriptor_heap_match.h"
    "${descriptor_heap_match_unit_boundary_mod_text}")
add_executable(descriptor_heap_match_unit_boundary_mod_mut tests/descriptor_heap_match_unit_check.cpp)
target_include_directories(descriptor_heap_match_unit_boundary_mod_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_boundary_mod" src)
target_compile_features(descriptor_heap_match_unit_boundary_mod_mut PRIVATE cxx_std_17)
add_test(NAME descriptor_heap_match_unit_boundary_mod_mut
    COMMAND descriptor_heap_match_unit_boundary_mod_mut off_boundary_newest)
set_tests_properties(descriptor_heap_match_unit_boundary_mod_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The search runs oldest first instead of newest first, so
# the oldest heap on a shared boundary is taken: exact_newest_boundary
# expects a handle on two heaps' boundaries to take the newest
# heap and fails once it returns heap 0.
string(REPLACE "for (std::size_t i = heap_count; i-- > 0;)"
    "for (std::size_t i = 0; i < heap_count; ++i)"
    descriptor_heap_match_unit_search_order_text "${descriptor_heap_match_unit_text}")
if(descriptor_heap_match_unit_search_order_text STREQUAL descriptor_heap_match_unit_text)
    message(FATAL_ERROR "descriptor_heap_match.h lost the anchor used by descriptor_heap_match_unit_search_order_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_search_order/startup_stubs/descriptor_heap_match.h"
    "${descriptor_heap_match_unit_search_order_text}")
add_executable(descriptor_heap_match_unit_search_order_mut tests/descriptor_heap_match_unit_check.cpp)
target_include_directories(descriptor_heap_match_unit_search_order_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_search_order" src)
target_compile_features(descriptor_heap_match_unit_search_order_mut PRIVATE cxx_std_17)
add_test(NAME descriptor_heap_match_unit_search_order_mut
    COMMAND descriptor_heap_match_unit_search_order_mut exact_newest_boundary)
set_tests_properties(descriptor_heap_match_unit_search_order_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The fallback is applied even when a boundary matched, so
# it overwrites the exact hit: boundary_beats_fallback expects
# an older exact boundary to beat a newer off-boundary fallback
# and fails once it returns the fallback heap with
# off_boundary true.
string(REPLACE "if (!match.found() && fallback != DescriptorHeapMatch::none) {"
    "if (fallback != DescriptorHeapMatch::none) {"
    descriptor_heap_match_unit_fallback_override_text "${descriptor_heap_match_unit_text}")
if(descriptor_heap_match_unit_fallback_override_text STREQUAL descriptor_heap_match_unit_text)
    message(FATAL_ERROR "descriptor_heap_match.h lost the anchor used by descriptor_heap_match_unit_fallback_override_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_fallback_override/startup_stubs/descriptor_heap_match.h"
    "${descriptor_heap_match_unit_fallback_override_text}")
add_executable(descriptor_heap_match_unit_fallback_override_mut tests/descriptor_heap_match_unit_check.cpp)
target_include_directories(descriptor_heap_match_unit_fallback_override_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/descriptor_heap_match_unit_fallback_override" src)
target_compile_features(descriptor_heap_match_unit_fallback_override_mut PRIVATE cxx_std_17)
add_test(NAME descriptor_heap_match_unit_fallback_override_mut
    COMMAND descriptor_heap_match_unit_fallback_override_mut boundary_beats_fallback)
set_tests_properties(descriptor_heap_match_unit_fallback_override_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
