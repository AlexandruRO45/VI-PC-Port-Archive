# Device-free tests for x2w_local::resident_read_write
# (src/startup_stubs/resident_pages.h, Refs #1149): valid PAGE_READWRITE and
# PAGE_EXECUTE_READWRITE pages, an unaligned range spanning a page boundary,
# a 520-page range crossing the 512-page QueryWorkingSetEx batch loop, and
# refusals for reserved, untouched, read-only, no-access, guarded and mixed
# pages, plus the empty and inverted range edges. No device is needed.
add_executable(startup_resident_pages_check tests/startup_resident_pages_check.cpp)
target_include_directories(startup_resident_pages_check PRIVATE src)
target_compile_features(startup_resident_pages_check PRIVATE cxx_std_17)
target_link_libraries(startup_resident_pages_check PRIVATE psapi)
foreach(resident_case IN ITEMS
        valid_rw valid_exec_rw unaligned_span unaligned_span_first_corrupt unaligned_span_second_corrupt
        large_valid large_last_corrupt reserve_refused untouched_refused readonly_refused noaccess_refused
        guard_refused mixed_boundary_refused empty_range inverted_range)
    add_test(NAME startup_resident_pages_${resident_case} COMMAND startup_resident_pages_check ${resident_case})
endforeach()
add_test(NAME startup_resident_pages_all COMMAND startup_resident_pages_check)
set_tests_properties(startup_resident_pages_valid_rw startup_resident_pages_valid_exec_rw
    startup_resident_pages_unaligned_span startup_resident_pages_unaligned_span_first_corrupt
    startup_resident_pages_unaligned_span_second_corrupt startup_resident_pages_large_valid
    startup_resident_pages_large_last_corrupt startup_resident_pages_reserve_refused
    startup_resident_pages_untouched_refused startup_resident_pages_readonly_refused
    startup_resident_pages_noaccess_refused startup_resident_pages_guard_refused
    startup_resident_pages_mixed_boundary_refused startup_resident_pages_empty_range
    startup_resident_pages_inverted_range startup_resident_pages_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_physical_owns_last_page_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of resident_pages.h with one targeted edit, and runs the case that
# edit must flip. Each control must fail (WILL_FAIL TRUE); a control that
# passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/resident_pages.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/resident_pages.h" resident_pages_text)

# (a) Dropping the PAGE_EXECUTE_READWRITE arm: an EXECUTE_READWRITE page
# must be refused, so valid_exec_rw fails.
string(REPLACE " && (protect & 0xFF) != PAGE_EXECUTE_READWRITE" "" resident_pages_exec_rw_text "${resident_pages_text}")
if(resident_pages_exec_rw_text STREQUAL resident_pages_text)
    message(FATAL_ERROR "resident_pages.h lost the anchor used by startup_resident_pages_exec_rw_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_exec_rw/startup_stubs/resident_pages.h"
    "${resident_pages_exec_rw_text}")
add_executable(startup_resident_pages_exec_rw_mut tests/startup_resident_pages_check.cpp)
target_include_directories(startup_resident_pages_exec_rw_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_exec_rw")
target_include_directories(startup_resident_pages_exec_rw_mut PRIVATE src)
target_compile_features(startup_resident_pages_exec_rw_mut PRIVATE cxx_std_17)
target_link_libraries(startup_resident_pages_exec_rw_mut PRIVATE psapi)
add_test(NAME startup_resident_pages_exec_rw_mut COMMAND startup_resident_pages_exec_rw_mut valid_exec_rw)
set_tests_properties(startup_resident_pages_exec_rw_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) Stepping 0x2000 instead of 0x1000: every second page is skipped, so
# the read-only second page in mixed_boundary_refused is never looked at
# and the range is accepted.
string(REPLACE "page += 0x1000" "page += 0x2000" resident_pages_step_text "${resident_pages_text}")
if(resident_pages_step_text STREQUAL resident_pages_text)
    message(FATAL_ERROR "resident_pages.h lost the anchor used by startup_resident_pages_step_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_step/startup_stubs/resident_pages.h"
    "${resident_pages_step_text}")
add_executable(startup_resident_pages_step_mut tests/startup_resident_pages_check.cpp)
target_include_directories(startup_resident_pages_step_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_step")
target_include_directories(startup_resident_pages_step_mut PRIVATE src)
target_compile_features(startup_resident_pages_step_mut PRIVATE cxx_std_17)
target_link_libraries(startup_resident_pages_step_mut PRIVATE psapi)
add_test(NAME startup_resident_pages_step_mut COMMAND startup_resident_pages_step_mut mixed_boundary_refused)
set_tests_properties(startup_resident_pages_step_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Accepting PAGE_READONLY: a read-only page must be accepted, so readonly_refused fails.
string(REPLACE "(protect & 0xFF) != PAGE_READWRITE" "(protect & 0xFF) != PAGE_READWRITE && (protect & 0xFF) != PAGE_READONLY" resident_pages_readonly_text "${resident_pages_text}")
if(resident_pages_readonly_text STREQUAL resident_pages_text)
    message(FATAL_ERROR "resident_pages.h lost the anchor used by startup_resident_pages_readonly_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_readonly/startup_stubs/resident_pages.h"
    "${resident_pages_readonly_text}")
add_executable(startup_resident_pages_readonly_mut tests/startup_resident_pages_check.cpp)
target_include_directories(startup_resident_pages_readonly_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_readonly")
target_include_directories(startup_resident_pages_readonly_mut PRIVATE src)
target_compile_features(startup_resident_pages_readonly_mut PRIVATE cxx_std_17)
target_link_libraries(startup_resident_pages_readonly_mut PRIVATE psapi)
add_test(NAME startup_resident_pages_readonly_mut COMMAND startup_resident_pages_readonly_mut readonly_refused)
set_tests_properties(startup_resident_pages_readonly_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Single-batch break before page 512: only the first batch is checked, so the corrupted page 519
# in large_last_corrupt is never looked at and the range is accepted.
string(REPLACE "while (page < end) {" "if (page < end) {" resident_pages_batch_text "${resident_pages_text}")
if(resident_pages_batch_text STREQUAL resident_pages_text)
    message(FATAL_ERROR "resident_pages.h lost the anchor used by startup_resident_pages_batch_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_batch/startup_stubs/resident_pages.h"
    "${resident_pages_batch_text}")
add_executable(startup_resident_pages_batch_mut tests/startup_resident_pages_check.cpp)
target_include_directories(startup_resident_pages_batch_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_batch")
target_include_directories(startup_resident_pages_batch_mut PRIVATE src)
target_compile_features(startup_resident_pages_batch_mut PRIVATE cxx_std_17)
target_link_libraries(startup_resident_pages_batch_mut PRIVATE psapi)
add_test(NAME startup_resident_pages_batch_mut COMMAND startup_resident_pages_batch_mut large_last_corrupt)
set_tests_properties(startup_resident_pages_batch_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) Dropping the & ~0xFFF start alignment: QueryWorkingSetEx page-aligns
# the queried address internally, so the valid unaligned_span range still
# passes; but the walk then steps 0x1000 from 0x...FFE and skips page 1, so
# the read-only second page in unaligned_span_second_corrupt is never
# looked at and the range is accepted.
string(REPLACE "start & ~std::uintptr_t{0xFFF}" "start" resident_pages_align_text "${resident_pages_text}")
if(resident_pages_align_text STREQUAL resident_pages_text)
    message(FATAL_ERROR "resident_pages.h lost the anchor used by startup_resident_pages_align_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_align/startup_stubs/resident_pages.h"
    "${resident_pages_align_text}")
add_executable(startup_resident_pages_align_mut tests/startup_resident_pages_check.cpp)
target_include_directories(startup_resident_pages_align_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resident_pages_align")
target_include_directories(startup_resident_pages_align_mut PRIVATE src)
target_compile_features(startup_resident_pages_align_mut PRIVATE cxx_std_17)
target_link_libraries(startup_resident_pages_align_mut PRIVATE psapi)
add_test(NAME startup_resident_pages_align_mut COMMAND startup_resident_pages_align_mut unaligned_span_second_corrupt)
set_tests_properties(startup_resident_pages_align_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
