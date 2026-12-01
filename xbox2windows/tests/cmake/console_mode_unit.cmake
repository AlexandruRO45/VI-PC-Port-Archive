# Portable C++17 unit and mutation tests for x2w_console_mode
# (src/startup_stubs/console_mode.h, Refs #1149): case folding and
# case-insensitive comparison (uppercase endpoints and neighbours,
# lowercase, other characters, nullptrs, prefix vs exact length
# mismatches, empty strings), the OEM subkey check (canonical
# mixed-case subkey, one optional leading or trailing backslash,
# double backslashes, nullptrs, shorter and longer rejections),
# the ConsoleMode value-name check, the device-type answer
# (unset passes through, 1 is missing, 6 is 0x60, 7 is 0x64,
# other types pass through, a null mode pointer is never
# dereferenced), the RegQueryValueExW output rules for one
# REG_DWORD (data without a size is status_invalid, a null data
# pointer reports the size, a short buffer reports
# status_more_data without touching the data, exact and larger
# buffers serialize little-endian and reset the size, a null
# type pointer works), the RegGetValueW flag rule (flags without
# rrf_rt_reg_dword are status_wrong_type without touching the
# output, the exact and compound flags are accepted), and the
# status, type and series constants. No device is needed: the
# check is header-only against src. The test names use the
# console_mode_unit prefix so they stay disjoint from the
# Windows-only startup_console_mode check.
add_executable(console_mode_unit_check tests/console_mode_unit_check.cpp)
target_include_directories(console_mode_unit_check PRIVATE src)
target_compile_features(console_mode_unit_check PRIVATE cxx_std_17)
foreach(console_mode_unit_case IN ITEMS
        fold_upper_a fold_upper_z fold_upper_mid fold_neighbors
        fold_lowercase fold_other equal_ci_exact equal_ci_mixed_case
        equal_ci_nullptr equal_ci_prefix equal_ci_longer equal_ci_empty
        subkey_canonical subkey_mixed_case subkey_leading_backslash
        subkey_trailing_backslash subkey_both_backslashes
        subkey_double_leading subkey_double_trailing subkey_nullptr
        subkey_shorter subkey_longer_suffix subkey_child subkey_empty
        value_canonical value_lower value_upper value_nullptr
        value_empty value_suffix answer_unset_pass answer_missing_1
        answer_series_s_6 answer_series_x_7 answer_pass_0_2_8
        answer_null_mode fill_query_data_no_bytes fill_query_null_data
        fill_query_short_buffer fill_query_exact fill_query_larger
        fill_query_null_type fill_query_le_bytes
        fill_get_rejects_no_dword_flag fill_get_accepts_exact
        fill_get_accepts_compound status_constants)
    add_test(NAME console_mode_unit_${console_mode_unit_case}
        COMMAND console_mode_unit_check ${console_mode_unit_case})
endforeach()
add_test(NAME console_mode_unit_all COMMAND console_mode_unit_check)
set_tests_properties(
    console_mode_unit_fold_upper_a console_mode_unit_fold_upper_z
    console_mode_unit_fold_upper_mid console_mode_unit_fold_neighbors
    console_mode_unit_fold_lowercase console_mode_unit_fold_other
    console_mode_unit_equal_ci_exact
    console_mode_unit_equal_ci_mixed_case
    console_mode_unit_equal_ci_nullptr console_mode_unit_equal_ci_prefix
    console_mode_unit_equal_ci_longer console_mode_unit_equal_ci_empty
    console_mode_unit_subkey_canonical
    console_mode_unit_subkey_mixed_case
    console_mode_unit_subkey_leading_backslash
    console_mode_unit_subkey_trailing_backslash
    console_mode_unit_subkey_both_backslashes
    console_mode_unit_subkey_double_leading
    console_mode_unit_subkey_double_trailing
    console_mode_unit_subkey_nullptr console_mode_unit_subkey_shorter
    console_mode_unit_subkey_longer_suffix console_mode_unit_subkey_child
    console_mode_unit_subkey_empty console_mode_unit_value_canonical
    console_mode_unit_value_lower console_mode_unit_value_upper
    console_mode_unit_value_nullptr console_mode_unit_value_empty
    console_mode_unit_value_suffix console_mode_unit_answer_unset_pass
    console_mode_unit_answer_missing_1
    console_mode_unit_answer_series_s_6
    console_mode_unit_answer_series_x_7
    console_mode_unit_answer_pass_0_2_8
    console_mode_unit_answer_null_mode
    console_mode_unit_fill_query_data_no_bytes
    console_mode_unit_fill_query_null_data
    console_mode_unit_fill_query_short_buffer
    console_mode_unit_fill_query_exact console_mode_unit_fill_query_larger
    console_mode_unit_fill_query_null_type
    console_mode_unit_fill_query_le_bytes
    console_mode_unit_fill_get_rejects_no_dword_flag
    console_mode_unit_fill_get_accepts_exact
    console_mode_unit_fill_get_accepts_compound
    console_mode_unit_status_constants console_mode_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/console_mode.h with one guard dropped, and runs
# the case that guard must catch. Each control must fail (WILL_FAIL TRUE);
# a control that passes means its guard is untested. The mutated copy
# lives in its own directory so the #include
# "startup_stubs/console_mode.h" resolves to it before src.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/console_mode.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/console_mode.h" console_mode_unit_text)

# (a) fold stops one short of 'Z': fold_upper_z expects 'z' and fails on 'Z'.
string(REPLACE "(c >= L'A' && c <= L'Z')" "(c >= L'A' && c < L'Z')"
    console_mode_unit_fold_z_text "${console_mode_unit_text}")
if(console_mode_unit_fold_z_text STREQUAL console_mode_unit_text)
    message(FATAL_ERROR "console_mode.h lost the anchor used by console_mode_unit_fold_z_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fold_z/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fold_z/startup_stubs/console_mode.h"
    "${console_mode_unit_fold_z_text}")
add_executable(console_mode_unit_fold_z_mut tests/console_mode_unit_check.cpp)
target_include_directories(console_mode_unit_fold_z_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fold_z" src)
target_compile_features(console_mode_unit_fold_z_mut PRIVATE cxx_std_17)
add_test(NAME console_mode_unit_fold_z_mut
    COMMAND console_mode_unit_fold_z_mut fold_upper_z)
set_tests_properties(console_mode_unit_fold_z_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) Device type 1 passes through instead of answering missing:
# answer_missing_1 expects Answer::missing and fails on Answer::pass.
string(REPLACE "case 1: return Answer::missing;" "case 1: return Answer::pass;"
    console_mode_unit_answer_missing_text "${console_mode_unit_text}")
if(console_mode_unit_answer_missing_text STREQUAL console_mode_unit_text)
    message(FATAL_ERROR "console_mode.h lost the anchor used by console_mode_unit_answer_missing_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_answer_missing/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_answer_missing/startup_stubs/console_mode.h"
    "${console_mode_unit_answer_missing_text}")
add_executable(console_mode_unit_answer_missing_mut tests/console_mode_unit_check.cpp)
target_include_directories(console_mode_unit_answer_missing_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_answer_missing" src)
target_compile_features(console_mode_unit_answer_missing_mut PRIVATE cxx_std_17)
add_test(NAME console_mode_unit_answer_missing_mut
    COMMAND console_mode_unit_answer_missing_mut answer_missing_1)
set_tests_properties(console_mode_unit_answer_missing_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Device type 6 answers the Series X value instead of Series S:
# answer_series_s_6 expects 0x60 and fails on 0x64.
string(REPLACE "case 6: if (mode) *mode = series_s; return Answer::value;"
    "case 6: if (mode) *mode = series_x; return Answer::value;"
    console_mode_unit_answer_series_s_text "${console_mode_unit_text}")
if(console_mode_unit_answer_series_s_text STREQUAL console_mode_unit_text)
    message(FATAL_ERROR "console_mode.h lost the anchor used by console_mode_unit_answer_series_s_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_answer_series_s/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_answer_series_s/startup_stubs/console_mode.h"
    "${console_mode_unit_answer_series_s_text}")
add_executable(console_mode_unit_answer_series_s_mut tests/console_mode_unit_check.cpp)
target_include_directories(console_mode_unit_answer_series_s_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_answer_series_s" src)
target_compile_features(console_mode_unit_answer_series_s_mut PRIVATE cxx_std_17)
add_test(NAME console_mode_unit_answer_series_s_mut
    COMMAND console_mode_unit_answer_series_s_mut answer_series_s_6)
set_tests_properties(console_mode_unit_answer_series_s_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Data without a size pointer succeeds instead of returning
# status_invalid: fill_query_data_no_bytes expects 87 and fails on 0.
string(REPLACE "if (data && !bytes) return status_invalid;" "if (data && !bytes) return status_ok;"
    console_mode_unit_fill_query_invalid_text "${console_mode_unit_text}")
if(console_mode_unit_fill_query_invalid_text STREQUAL console_mode_unit_text)
    message(FATAL_ERROR "console_mode.h lost the anchor used by console_mode_unit_fill_query_invalid_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_query_invalid/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_query_invalid/startup_stubs/console_mode.h"
    "${console_mode_unit_fill_query_invalid_text}")
add_executable(console_mode_unit_fill_query_invalid_mut tests/console_mode_unit_check.cpp)
target_include_directories(console_mode_unit_fill_query_invalid_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_query_invalid" src)
target_compile_features(console_mode_unit_fill_query_invalid_mut PRIVATE cxx_std_17)
add_test(NAME console_mode_unit_fill_query_invalid_mut
    COMMAND console_mode_unit_fill_query_invalid_mut fill_query_data_no_bytes)
set_tests_properties(console_mode_unit_fill_query_invalid_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) A 3-byte buffer is accepted instead of reporting more data:
# fill_query_short_buffer expects status_more_data (234) and fails
# on status_ok with the value written.
string(REPLACE "if (*bytes < sizeof(value)) {" "if (*bytes < 3) {"
    console_mode_unit_fill_query_short_text "${console_mode_unit_text}")
if(console_mode_unit_fill_query_short_text STREQUAL console_mode_unit_text)
    message(FATAL_ERROR "console_mode.h lost the anchor used by console_mode_unit_fill_query_short_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_query_short/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_query_short/startup_stubs/console_mode.h"
    "${console_mode_unit_fill_query_short_text}")
add_executable(console_mode_unit_fill_query_short_mut tests/console_mode_unit_check.cpp)
target_include_directories(console_mode_unit_fill_query_short_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_query_short" src)
target_compile_features(console_mode_unit_fill_query_short_mut PRIVATE cxx_std_17)
add_test(NAME console_mode_unit_fill_query_short_mut
    COMMAND console_mode_unit_fill_query_short_mut fill_query_short_buffer)
set_tests_properties(console_mode_unit_fill_query_short_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) Flags without rrf_rt_reg_dword succeed instead of returning
# status_wrong_type: fill_get_rejects_no_dword_flag expects 1630
# and fails on 0.
string(REPLACE "if (!(flags & rrf_rt_reg_dword)) return status_wrong_type;"
    "if (!(flags & rrf_rt_reg_dword)) return status_ok;"
    console_mode_unit_fill_get_flag_text "${console_mode_unit_text}")
if(console_mode_unit_fill_get_flag_text STREQUAL console_mode_unit_text)
    message(FATAL_ERROR "console_mode.h lost the anchor used by console_mode_unit_fill_get_flag_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_get_flag/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_get_flag/startup_stubs/console_mode.h"
    "${console_mode_unit_fill_get_flag_text}")
add_executable(console_mode_unit_fill_get_flag_mut tests/console_mode_unit_check.cpp)
target_include_directories(console_mode_unit_fill_get_flag_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/console_mode_unit_fill_get_flag" src)
target_compile_features(console_mode_unit_fill_get_flag_mut PRIVATE cxx_std_17)
add_test(NAME console_mode_unit_fill_get_flag_mut
    COMMAND console_mode_unit_fill_get_flag_mut fill_get_rejects_no_dword_flag)
set_tests_properties(console_mode_unit_fill_get_flag_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
