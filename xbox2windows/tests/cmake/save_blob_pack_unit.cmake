# Portable C++17 unit, overflow-boundary, layout, and mutation tests for
# x2w_save_pack (src/startup_stubs/save_blob_pack.h, Refs #1149): the Blob
# and BlobInfo layout (sizeof(Blob) == 24, offsetof(Blob, data) == 16);
# both bytes_needed overloads (empty inputs setting out to 0, the exact
# byte formula count * 24 + sum(name.size() + 1 + bytes.size()), the
# record-table count overflow, a null sizes pointer, the UINT32_MAX
# payload cap and its +1 refusal, the name_bytes >= SIZE_MAX - data_bytes
# NUL-room boundary and the exact SIZE_MAX fit one below it, the extra
# overflow by one, a SIZE_MAX payload, and a two-piece cumulative
# overflow, each refusal leaving out unchanged); and write()
# serialization (an empty write leaving the buffer untouched, a single
# empty name with a zero-byte payload, a binary payload with embedded
# NULs, a three-piece mix, and a name with an embedded NUL), verifying
# exact NUL-terminated strings, pointer offsets inside dest, info.size,
# guard bytes, and an end cursor equal to bytes_needed. No device is
# needed: the check is header-only against src.
add_executable(save_blob_pack_unit_check tests/save_blob_pack_unit_check.cpp)
target_include_directories(save_blob_pack_unit_check PRIVATE src)
target_compile_features(save_blob_pack_unit_check PRIVATE cxx_std_17)
foreach(save_blob_pack_unit_case IN ITEMS
        layout_blob layout_blob_info sizes_empty_null
        sizes_empty_pointer sizes_exact_formula sizes_count_overflow
        sizes_null_nonzero sizes_data_u32_max_accepted
        sizes_data_u32_plus_one_refused sizes_name_boundary_rejected
        sizes_name_boundary_exact_fit sizes_extra_overflow_by_one
        sizes_data_size_max_refused
        sizes_multi_piece_cumulative_overflow sizes_vector_empty
        sizes_vector_exact_formula sizes_vector_matches_piece_sizes
        write_empty write_single_empty_name_zero_payload
        write_single_binary_payload write_multi_piece
        write_name_embedded_nul)
    add_test(NAME save_blob_pack_unit_${save_blob_pack_unit_case}
        COMMAND save_blob_pack_unit_check ${save_blob_pack_unit_case})
endforeach()
add_test(NAME save_blob_pack_unit_all COMMAND save_blob_pack_unit_check)
set_tests_properties(
    save_blob_pack_unit_layout_blob save_blob_pack_unit_layout_blob_info
    save_blob_pack_unit_sizes_empty_null
    save_blob_pack_unit_sizes_empty_pointer
    save_blob_pack_unit_sizes_exact_formula
    save_blob_pack_unit_sizes_count_overflow
    save_blob_pack_unit_sizes_null_nonzero
    save_blob_pack_unit_sizes_data_u32_max_accepted
    save_blob_pack_unit_sizes_data_u32_plus_one_refused
    save_blob_pack_unit_sizes_name_boundary_rejected
    save_blob_pack_unit_sizes_name_boundary_exact_fit
    save_blob_pack_unit_sizes_extra_overflow_by_one
    save_blob_pack_unit_sizes_data_size_max_refused
    save_blob_pack_unit_sizes_multi_piece_cumulative_overflow
    save_blob_pack_unit_sizes_vector_empty
    save_blob_pack_unit_sizes_vector_exact_formula
    save_blob_pack_unit_sizes_vector_matches_piece_sizes
    save_blob_pack_unit_write_empty
    save_blob_pack_unit_write_single_empty_name_zero_payload
    save_blob_pack_unit_write_single_binary_payload
    save_blob_pack_unit_write_multi_piece
    save_blob_pack_unit_write_name_embedded_nul
    save_blob_pack_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/save_blob_pack.h with one guard dropped, and
# runs the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/save_blob_pack.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/save_blob_pack.h"
    save_blob_pack_unit_text)

# (a) The uint32_t payload cap is gone: sizes_data_u32_plus_one_refused
# expects a refusal and fails once the oversized payload is accepted.
string(REPLACE "if (data_bytes > UINT32_MAX) return false;"
    "if (data_bytes > SIZE_MAX) return false;"
    save_blob_pack_unit_u32_cap_text "${save_blob_pack_unit_text}")
if(save_blob_pack_unit_u32_cap_text STREQUAL save_blob_pack_unit_text)
    message(FATAL_ERROR "save_blob_pack.h lost the anchor used by save_blob_pack_unit_u32_cap_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_u32_cap/startup_stubs/save_blob_pack.h"
    "${save_blob_pack_unit_u32_cap_text}")
add_executable(save_blob_pack_unit_u32_cap_mut tests/save_blob_pack_unit_check.cpp)
target_include_directories(save_blob_pack_unit_u32_cap_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_u32_cap" src)
target_compile_features(save_blob_pack_unit_u32_cap_mut PRIVATE cxx_std_17)
add_test(NAME save_blob_pack_unit_u32_cap_mut
    COMMAND save_blob_pack_unit_u32_cap_mut sizes_data_u32_plus_one_refused)
set_tests_properties(save_blob_pack_unit_u32_cap_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The NUL-room guard admits name_bytes == SIZE_MAX - data_bytes:
# sizes_name_boundary_rejected expects a refusal and fails once the
# wrapped extra is accepted.
string(REPLACE "if (name_bytes >= SIZE_MAX - data_bytes) return false;"
    "if (name_bytes > SIZE_MAX - data_bytes) return false;"
    save_blob_pack_unit_name_nul_guard_text "${save_blob_pack_unit_text}")
if(save_blob_pack_unit_name_nul_guard_text STREQUAL save_blob_pack_unit_text)
    message(FATAL_ERROR "save_blob_pack.h lost the anchor used by save_blob_pack_unit_name_nul_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_name_nul_guard/startup_stubs/save_blob_pack.h"
    "${save_blob_pack_unit_name_nul_guard_text}")
add_executable(save_blob_pack_unit_name_nul_guard_mut tests/save_blob_pack_unit_check.cpp)
target_include_directories(save_blob_pack_unit_name_nul_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_name_nul_guard" src)
target_compile_features(save_blob_pack_unit_name_nul_guard_mut PRIVATE cxx_std_17)
add_test(NAME save_blob_pack_unit_name_nul_guard_mut
    COMMAND save_blob_pack_unit_name_nul_guard_mut sizes_name_boundary_rejected)
set_tests_properties(save_blob_pack_unit_name_nul_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The cumulative-overflow guard rejects the exact fit too:
# sizes_name_boundary_exact_fit expects out == SIZE_MAX and fails once
# the fitting total is refused.
string(REPLACE "if (extra > SIZE_MAX - bytes) return false;"
    "if (extra >= SIZE_MAX - bytes) return false;"
    save_blob_pack_unit_extra_overflow_guard_text "${save_blob_pack_unit_text}")
if(save_blob_pack_unit_extra_overflow_guard_text STREQUAL save_blob_pack_unit_text)
    message(FATAL_ERROR "save_blob_pack.h lost the anchor used by save_blob_pack_unit_extra_overflow_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_extra_overflow_guard/startup_stubs/save_blob_pack.h"
    "${save_blob_pack_unit_extra_overflow_guard_text}")
add_executable(save_blob_pack_unit_extra_overflow_guard_mut tests/save_blob_pack_unit_check.cpp)
target_include_directories(save_blob_pack_unit_extra_overflow_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_extra_overflow_guard" src)
target_compile_features(save_blob_pack_unit_extra_overflow_guard_mut PRIVATE cxx_std_17)
add_test(NAME save_blob_pack_unit_extra_overflow_guard_mut
    COMMAND save_blob_pack_unit_extra_overflow_guard_mut sizes_name_boundary_exact_fit)
set_tests_properties(save_blob_pack_unit_extra_overflow_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) write() terminates names with 1 instead of 0:
# write_single_binary_payload expects a NUL terminator and fails on 1.
string(REPLACE "cursor[piece.name.size()] = 0;"
    "cursor[piece.name.size()] = 1;"
    save_blob_pack_unit_write_nul_text "${save_blob_pack_unit_text}")
if(save_blob_pack_unit_write_nul_text STREQUAL save_blob_pack_unit_text)
    message(FATAL_ERROR "save_blob_pack.h lost the anchor used by save_blob_pack_unit_write_nul_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_write_nul/startup_stubs/save_blob_pack.h"
    "${save_blob_pack_unit_write_nul_text}")
add_executable(save_blob_pack_unit_write_nul_mut tests/save_blob_pack_unit_check.cpp)
target_include_directories(save_blob_pack_unit_write_nul_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_write_nul" src)
target_compile_features(save_blob_pack_unit_write_nul_mut PRIVATE cxx_std_17)
add_test(NAME save_blob_pack_unit_write_nul_mut
    COMMAND save_blob_pack_unit_write_nul_mut write_single_binary_payload)
set_tests_properties(save_blob_pack_unit_write_nul_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) write() records a payload size one too large:
# write_single_binary_payload expects info.size 5 and fails on 6.
string(REPLACE "records[i].info = {name, static_cast<std::uint32_t>(piece.bytes.size())};"
    "records[i].info = {name, static_cast<std::uint32_t>(piece.bytes.size() + 1)};"
    save_blob_pack_unit_write_info_size_text "${save_blob_pack_unit_text}")
if(save_blob_pack_unit_write_info_size_text STREQUAL save_blob_pack_unit_text)
    message(FATAL_ERROR "save_blob_pack.h lost the anchor used by save_blob_pack_unit_write_info_size_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_write_info_size/startup_stubs/save_blob_pack.h"
    "${save_blob_pack_unit_write_info_size_text}")
add_executable(save_blob_pack_unit_write_info_size_mut tests/save_blob_pack_unit_check.cpp)
target_include_directories(save_blob_pack_unit_write_info_size_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_write_info_size" src)
target_compile_features(save_blob_pack_unit_write_info_size_mut PRIVATE cxx_std_17)
add_test(NAME save_blob_pack_unit_write_info_size_mut
    COMMAND save_blob_pack_unit_write_info_size_mut write_single_binary_payload)
set_tests_properties(save_blob_pack_unit_write_info_size_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) add_piece_size() replaces the running total instead of adding to
# it: sizes_exact_formula expects 92 and fails on the last extra alone.
string(REPLACE "bytes += extra;"
    "bytes = extra;"
    save_blob_pack_unit_add_accumulate_text "${save_blob_pack_unit_text}")
if(save_blob_pack_unit_add_accumulate_text STREQUAL save_blob_pack_unit_text)
    message(FATAL_ERROR "save_blob_pack.h lost the anchor used by save_blob_pack_unit_add_accumulate_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_add_accumulate/startup_stubs/save_blob_pack.h"
    "${save_blob_pack_unit_add_accumulate_text}")
add_executable(save_blob_pack_unit_add_accumulate_mut tests/save_blob_pack_unit_check.cpp)
target_include_directories(save_blob_pack_unit_add_accumulate_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/save_blob_pack_unit_add_accumulate" src)
target_compile_features(save_blob_pack_unit_add_accumulate_mut PRIVATE cxx_std_17)
add_test(NAME save_blob_pack_unit_add_accumulate_mut
    COMMAND save_blob_pack_unit_add_accumulate_mut sizes_exact_formula)
set_tests_properties(save_blob_pack_unit_add_accumulate_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
