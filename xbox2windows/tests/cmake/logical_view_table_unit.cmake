# Portable C++17 unit and mutation tests for
# x2w_startup::ViewTable, sampled_table_neighbor, and
# resolve_view_table (src/startup_stubs/logical_view_table.h,
# Refs #1149): ViewTable::record bounds (zero address, offset
# past the end, an empty record at the exact end, exact-end
# records, and size > bytes - offset overflow safety including
# SIZE_MAX / UINT64_MAX); sampled_table_neighbor guards
# (increment == 0, backward underflow with offset == increment
# as the first valid step, forward overflow past UINT64_MAX,
# a 12-byte record out of bounds without invoking readable,
# readable == false with the exact pointer and 12 bytes, and
# valid prev/next decoding of three uint32_t words); and
# resolve_view_table (zero gpu / cpu / stride / count, the cpu
# overflow guard against the exact top-of-address boundary,
# handle < gpu, offset >= bytes including offset == bytes,
# offset % stride != 0, valid base and mid-table narrowing to
# {cpu + offset, bytes - offset}, and a 64-bit count * stride
# product above 4 GiB). No device is needed: the check is
# header-only against src.
add_executable(logical_view_table_unit_check tests/logical_view_table_unit_check.cpp)
target_include_directories(logical_view_table_unit_check PRIVATE src)
target_compile_features(logical_view_table_unit_check PRIVATE cxx_std_17)
foreach(logical_view_table_unit_case IN ITEMS
        record_zero_address record_bounds record_overflow
        neighbor_zero_increment neighbor_underflow_overflow
        neighbor_bounds_readable neighbor_valid_words
        resolve_zero_fields resolve_cpu_overflow
        resolve_handle_offset resolve_valid_narrowing)
    add_test(NAME logical_view_table_unit_${logical_view_table_unit_case}
        COMMAND logical_view_table_unit_check ${logical_view_table_unit_case})
endforeach()
add_test(NAME logical_view_table_unit_all COMMAND logical_view_table_unit_check)
set_tests_properties(
    logical_view_table_unit_record_zero_address
    logical_view_table_unit_record_bounds
    logical_view_table_unit_record_overflow
    logical_view_table_unit_neighbor_zero_increment
    logical_view_table_unit_neighbor_underflow_overflow
    logical_view_table_unit_neighbor_bounds_readable
    logical_view_table_unit_neighbor_valid_words
    logical_view_table_unit_resolve_zero_fields
    logical_view_table_unit_resolve_cpu_overflow
    logical_view_table_unit_resolve_handle_offset
    logical_view_table_unit_resolve_valid_narrowing
    logical_view_table_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/logical_view_table.h with one guard dropped
# or weakened, and runs the case that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/logical_view_table.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/logical_view_table.h"
    logical_view_table_unit_text)

# (a) The record size guard compares against bytes instead of
# bytes - offset, so a record that runs past the end is admitted:
# record_overflow expects offset 96 size 64 in a 128-byte window
# to give no record and fails once it returns address + 96.
string(REPLACE "return address && offset <= bytes && size <= bytes - offset ? address + offset : 0;"
    "return address && offset <= bytes && size <= bytes ? address + offset : 0;"
    logical_view_table_unit_record_overflow_text "${logical_view_table_unit_text}")
if(logical_view_table_unit_record_overflow_text STREQUAL logical_view_table_unit_text)
    message(FATAL_ERROR "logical_view_table.h lost the anchor used by logical_view_table_unit_record_overflow_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_record_overflow/startup_stubs/logical_view_table.h"
    "${logical_view_table_unit_record_overflow_text}")
add_executable(logical_view_table_unit_record_overflow_mut tests/logical_view_table_unit_check.cpp)
target_include_directories(logical_view_table_unit_record_overflow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_record_overflow" src)
target_compile_features(logical_view_table_unit_record_overflow_mut PRIVATE cxx_std_17)
add_test(NAME logical_view_table_unit_record_overflow_mut
    COMMAND logical_view_table_unit_record_overflow_mut record_overflow)
set_tests_properties(logical_view_table_unit_record_overflow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The backward-underflow guard is off by one (offset < increment
# becomes offset <= increment), so offset == increment is refused:
# neighbor_underflow_overflow expects the previous record at
# offset zero to decode and fails once it reports absent.
string(REPLACE "if (!increment || (!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;"
    "if (!increment || (!next && offset <= increment) || (next && offset > UINT64_MAX - increment)) return result;"
    logical_view_table_unit_neighbor_underflow_text "${logical_view_table_unit_text}")
if(logical_view_table_unit_neighbor_underflow_text STREQUAL logical_view_table_unit_text)
    message(FATAL_ERROR "logical_view_table.h lost the anchor used by logical_view_table_unit_neighbor_underflow_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_neighbor_underflow/startup_stubs/logical_view_table.h"
    "${logical_view_table_unit_neighbor_underflow_text}")
add_executable(logical_view_table_unit_neighbor_underflow_mut tests/logical_view_table_unit_check.cpp)
target_include_directories(logical_view_table_unit_neighbor_underflow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_neighbor_underflow" src)
target_compile_features(logical_view_table_unit_neighbor_underflow_mut PRIVATE cxx_std_17)
add_test(NAME logical_view_table_unit_neighbor_underflow_mut
    COMMAND logical_view_table_unit_neighbor_underflow_mut neighbor_underflow_overflow)
set_tests_properties(logical_view_table_unit_neighbor_underflow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The increment == 0 guard is dropped, so a zero increment
# returns the record at the offset itself: neighbor_zero_increment
# expects increment 0 to be absent without invoking readable and
# fails once it decodes the record at the offset.
string(REPLACE "if (!increment || (!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;"
    "if ((!next && offset < increment) || (next && offset > UINT64_MAX - increment)) return result;"
    logical_view_table_unit_neighbor_zero_inc_text "${logical_view_table_unit_text}")
if(logical_view_table_unit_neighbor_zero_inc_text STREQUAL logical_view_table_unit_text)
    message(FATAL_ERROR "logical_view_table.h lost the anchor used by logical_view_table_unit_neighbor_zero_inc_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_neighbor_zero_inc/startup_stubs/logical_view_table.h"
    "${logical_view_table_unit_neighbor_zero_inc_text}")
add_executable(logical_view_table_unit_neighbor_zero_inc_mut tests/logical_view_table_unit_check.cpp)
target_include_directories(logical_view_table_unit_neighbor_zero_inc_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_neighbor_zero_inc" src)
target_compile_features(logical_view_table_unit_neighbor_zero_inc_mut PRIVATE cxx_std_17)
add_test(NAME logical_view_table_unit_neighbor_zero_inc_mut
    COMMAND logical_view_table_unit_neighbor_zero_inc_mut neighbor_zero_increment)
set_tests_properties(logical_view_table_unit_neighbor_zero_inc_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The cpu overflow guard is dropped, so a table that would run
# past the top of the address space is admitted: resolve_cpu_overflow
# expects cpu == UINT64_MAX - bytes + 1 to resolve to nothing and
# fails once it returns that cpu address with the full byte count.
string(REPLACE "if (!gpu || !cpu || !stride || cpu > UINT64_MAX - bytes || handle < gpu) return {};"
    "if (!gpu || !cpu || !stride || handle < gpu) return {};"
    logical_view_table_unit_resolve_cpu_overflow_text "${logical_view_table_unit_text}")
if(logical_view_table_unit_resolve_cpu_overflow_text STREQUAL logical_view_table_unit_text)
    message(FATAL_ERROR "logical_view_table.h lost the anchor used by logical_view_table_unit_resolve_cpu_overflow_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_resolve_cpu_overflow/startup_stubs/logical_view_table.h"
    "${logical_view_table_unit_resolve_cpu_overflow_text}")
add_executable(logical_view_table_unit_resolve_cpu_overflow_mut tests/logical_view_table_unit_check.cpp)
target_include_directories(logical_view_table_unit_resolve_cpu_overflow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_resolve_cpu_overflow" src)
target_compile_features(logical_view_table_unit_resolve_cpu_overflow_mut PRIVATE cxx_std_17)
add_test(NAME logical_view_table_unit_resolve_cpu_overflow_mut
    COMMAND logical_view_table_unit_resolve_cpu_overflow_mut resolve_cpu_overflow)
set_tests_properties(logical_view_table_unit_resolve_cpu_overflow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The alignment guard is dropped, so a handle inside a record
# is admitted: resolve_handle_offset expects offset stride + 8 to
# resolve to nothing and fails once it returns a narrowed window.
string(REPLACE "if (offset >= bytes || offset % stride) return {};"
    "if (offset >= bytes) return {};"
    logical_view_table_unit_resolve_align_mod_text "${logical_view_table_unit_text}")
if(logical_view_table_unit_resolve_align_mod_text STREQUAL logical_view_table_unit_text)
    message(FATAL_ERROR "logical_view_table.h lost the anchor used by logical_view_table_unit_resolve_align_mod_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_resolve_align_mod/startup_stubs/logical_view_table.h"
    "${logical_view_table_unit_resolve_align_mod_text}")
add_executable(logical_view_table_unit_resolve_align_mod_mut tests/logical_view_table_unit_check.cpp)
target_include_directories(logical_view_table_unit_resolve_align_mod_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_resolve_align_mod" src)
target_compile_features(logical_view_table_unit_resolve_align_mod_mut PRIVATE cxx_std_17)
add_test(NAME logical_view_table_unit_resolve_align_mod_mut
    COMMAND logical_view_table_unit_resolve_align_mod_mut resolve_handle_offset)
set_tests_properties(logical_view_table_unit_resolve_align_mod_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The resolved window is not narrowed: it keeps the full byte
# count instead of bytes - offset. resolve_valid_narrowing expects
# the second record to resolve to {cpu + stride, bytes - stride}
# and fails once it returns the full byte count.
string(REPLACE "return {cpu + offset, bytes - offset};"
    "return {cpu + offset, bytes};"
    logical_view_table_unit_resolve_narrow_bytes_text "${logical_view_table_unit_text}")
if(logical_view_table_unit_resolve_narrow_bytes_text STREQUAL logical_view_table_unit_text)
    message(FATAL_ERROR "logical_view_table.h lost the anchor used by logical_view_table_unit_resolve_narrow_bytes_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_resolve_narrow_bytes/startup_stubs/logical_view_table.h"
    "${logical_view_table_unit_resolve_narrow_bytes_text}")
add_executable(logical_view_table_unit_resolve_narrow_bytes_mut tests/logical_view_table_unit_check.cpp)
target_include_directories(logical_view_table_unit_resolve_narrow_bytes_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/logical_view_table_unit_resolve_narrow_bytes" src)
target_compile_features(logical_view_table_unit_resolve_narrow_bytes_mut PRIVATE cxx_std_17)
add_test(NAME logical_view_table_unit_resolve_narrow_bytes_mut
    COMMAND logical_view_table_unit_resolve_narrow_bytes_mut resolve_valid_narrowing)
set_tests_properties(logical_view_table_unit_resolve_narrow_bytes_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
