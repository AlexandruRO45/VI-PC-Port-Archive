# Portable C++17 unit and mutation tests for
# x2w_root_constants::Store
# (src/startup_stubs/root_constant_store.h, Refs #1149):
# the 16-by-8 root-constant limits, clear, set / set_one /
# is_bound / word, bad and edge parameters (-1, 0, 15, 16)
# and offsets (-1, 0, 7, 8), zero-count writes, partial
# truncation (stored / truncated / dropped), a null data
# pointer, and out-of-range word() reads returning 0. No
# device is needed: the check is header-only against src.
add_executable(root_constant_store_unit_check tests/root_constant_store_unit_check.cpp)
target_include_directories(root_constant_store_unit_check PRIVATE src)
target_compile_features(root_constant_store_unit_check PRIVATE cxx_std_17)
foreach(root_constant_store_unit_case IN ITEMS
        constants clear set_stored set_one bad_param
        bad_offset zero_count truncation null_data word_oob)
    add_test(NAME root_constant_store_unit_${root_constant_store_unit_case}
        COMMAND root_constant_store_unit_check ${root_constant_store_unit_case})
endforeach()
add_test(NAME root_constant_store_unit_all COMMAND root_constant_store_unit_check)
set_tests_properties(
    root_constant_store_unit_constants
    root_constant_store_unit_clear
    root_constant_store_unit_set_stored
    root_constant_store_unit_set_one
    root_constant_store_unit_bad_param
    root_constant_store_unit_bad_offset
    root_constant_store_unit_zero_count
    root_constant_store_unit_truncation
    root_constant_store_unit_null_data
    root_constant_store_unit_word_oob
    root_constant_store_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/root_constant_store.h with one guard dropped
# or weakened, and runs the case that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested. Each one fails because the result is wrong, not
# because the build fails. There is no control for the data == nullptr
# guard: dropping it dereferences a null pointer, which CTest reports
# as a crash rather than an expected failure, so it has no clean
# WILL_FAIL control; null_data still exercises it directly. There is
# likewise no control for the parameter / offset guards in set():
# weakening one lets a write index past the kept words, which is
# undefined behaviour rather than a wrong result; bad_param and
# bad_offset still exercise those guards directly.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/root_constant_store.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/root_constant_store.h"
    root_constant_store_unit_text)

# (a) The count == 0 guard in set() is dropped, so an empty write
# is stored instead of dropped: zero_count expects set(0, 0, data, 0)
# to return dropped and fails once it returns stored.
string(REPLACE "if (!count || !data || parameter >= parameter_count || offset >= words_per_parameter) return Result::dropped;"
    "if (!data || parameter >= parameter_count || offset >= words_per_parameter) return Result::dropped;"
    root_constant_store_unit_count_guard_text "${root_constant_store_unit_text}")
if(root_constant_store_unit_count_guard_text STREQUAL root_constant_store_unit_text)
    message(FATAL_ERROR "root_constant_store.h lost the anchor used by root_constant_store_unit_count_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_count_guard/startup_stubs/root_constant_store.h"
    "${root_constant_store_unit_count_guard_text}")
add_executable(root_constant_store_unit_count_guard_mut tests/root_constant_store_unit_check.cpp)
target_include_directories(root_constant_store_unit_count_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_count_guard" src)
target_compile_features(root_constant_store_unit_count_guard_mut PRIVATE cxx_std_17)
add_test(NAME root_constant_store_unit_count_guard_mut
    COMMAND root_constant_store_unit_count_guard_mut zero_count)
set_tests_properties(root_constant_store_unit_count_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The truncation cut is off by one (count > words - offset
# becomes count >= words - offset), so a write that exactly fits
# the row is reported truncated: set_stored expects set(0, 8, data, 0)
# to return stored and fails once it returns truncated.
string(REPLACE "const bool cut = count > words_per_parameter - offset;"
    "const bool cut = count >= words_per_parameter - offset;"
    root_constant_store_unit_trunc_cut_text "${root_constant_store_unit_text}")
if(root_constant_store_unit_trunc_cut_text STREQUAL root_constant_store_unit_text)
    message(FATAL_ERROR "root_constant_store.h lost the anchor used by root_constant_store_unit_trunc_cut_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_trunc_cut/startup_stubs/root_constant_store.h"
    "${root_constant_store_unit_trunc_cut_text}")
add_executable(root_constant_store_unit_trunc_cut_mut tests/root_constant_store_unit_check.cpp)
target_include_directories(root_constant_store_unit_trunc_cut_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_trunc_cut" src)
target_compile_features(root_constant_store_unit_trunc_cut_mut PRIVATE cxx_std_17)
add_test(NAME root_constant_store_unit_trunc_cut_mut
    COMMAND root_constant_store_unit_trunc_cut_mut set_stored)
set_tests_properties(root_constant_store_unit_trunc_cut_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The bound mask is not shifted to the write offset, so a
# write at a nonzero offset marks the wrong words: set_stored
# expects is_bound(3, 2, 4) after set(3, 4, data, 2) and fails
# once it reports the range unbound.
string(REPLACE "bound[parameter] |= static_cast<std::uint8_t>(((1u << n) - 1) << offset);"
    "bound[parameter] |= static_cast<std::uint8_t>(((1u << n) - 1));"
    root_constant_store_unit_bound_mask_text "${root_constant_store_unit_text}")
if(root_constant_store_unit_bound_mask_text STREQUAL root_constant_store_unit_text)
    message(FATAL_ERROR "root_constant_store.h lost the anchor used by root_constant_store_unit_bound_mask_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_bound_mask/startup_stubs/root_constant_store.h"
    "${root_constant_store_unit_bound_mask_text}")
add_executable(root_constant_store_unit_bound_mask_mut tests/root_constant_store_unit_check.cpp)
target_include_directories(root_constant_store_unit_bound_mask_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_bound_mask" src)
target_compile_features(root_constant_store_unit_bound_mask_mut PRIVATE cxx_std_17)
add_test(NAME root_constant_store_unit_bound_mask_mut
    COMMAND root_constant_store_unit_bound_mask_mut set_stored)
set_tests_properties(root_constant_store_unit_bound_mask_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The count == 0 guard in is_bound() is dropped, so an empty
# range reports bound (its mask is zero, and zero always matches):
# zero_count expects is_bound(0, 0, 0) after a full row is written
# to be false and fails once it reports true.
string(REPLACE "if (!count || parameter >= parameter_count || offset >= words_per_parameter || count > words_per_parameter - offset)"
    "if (parameter >= parameter_count || offset >= words_per_parameter || count > words_per_parameter - offset)"
    root_constant_store_unit_is_bound_zero_text "${root_constant_store_unit_text}")
if(root_constant_store_unit_is_bound_zero_text STREQUAL root_constant_store_unit_text)
    message(FATAL_ERROR "root_constant_store.h lost the anchor used by root_constant_store_unit_is_bound_zero_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_is_bound_zero/startup_stubs/root_constant_store.h"
    "${root_constant_store_unit_is_bound_zero_text}")
add_executable(root_constant_store_unit_is_bound_zero_mut tests/root_constant_store_unit_check.cpp)
target_include_directories(root_constant_store_unit_is_bound_zero_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_is_bound_zero" src)
target_compile_features(root_constant_store_unit_is_bound_zero_mut PRIVATE cxx_std_17)
add_test(NAME root_constant_store_unit_is_bound_zero_mut
    COMMAND root_constant_store_unit_is_bound_zero_mut zero_count)
set_tests_properties(root_constant_store_unit_is_bound_zero_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) clear() no longer forgets the bound bits, so words cleared
# to zero still report bound: clear expects is_bound(0, 0, 8) to be
# false after clear and fails once it reports true.
string(REPLACE "for (auto& mask : bound) mask = 0;"
    "for (auto& mask : bound) (void)mask;"
    root_constant_store_unit_clear_bound_text "${root_constant_store_unit_text}")
if(root_constant_store_unit_clear_bound_text STREQUAL root_constant_store_unit_text)
    message(FATAL_ERROR "root_constant_store.h lost the anchor used by root_constant_store_unit_clear_bound_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_clear_bound/startup_stubs/root_constant_store.h"
    "${root_constant_store_unit_clear_bound_text}")
add_executable(root_constant_store_unit_clear_bound_mut tests/root_constant_store_unit_check.cpp)
target_include_directories(root_constant_store_unit_clear_bound_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_clear_bound" src)
target_compile_features(root_constant_store_unit_clear_bound_mut PRIVATE cxx_std_17)
add_test(NAME root_constant_store_unit_clear_bound_mut
    COMMAND root_constant_store_unit_clear_bound_mut clear)
set_tests_properties(root_constant_store_unit_clear_bound_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The stored / truncated results are swapped, so a write that
# fits reports truncated and one that runs past the row reports
# stored: set_stored expects set(3, 4, data, 2) to return stored
# and fails once it returns truncated.
string(REPLACE "return cut ? Result::truncated : Result::stored;"
    "return cut ? Result::stored : Result::truncated;"
    root_constant_store_unit_result_swap_text "${root_constant_store_unit_text}")
if(root_constant_store_unit_result_swap_text STREQUAL root_constant_store_unit_text)
    message(FATAL_ERROR "root_constant_store.h lost the anchor used by root_constant_store_unit_result_swap_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_result_swap/startup_stubs/root_constant_store.h"
    "${root_constant_store_unit_result_swap_text}")
add_executable(root_constant_store_unit_result_swap_mut tests/root_constant_store_unit_check.cpp)
target_include_directories(root_constant_store_unit_result_swap_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/root_constant_store_unit_result_swap" src)
target_compile_features(root_constant_store_unit_result_swap_mut PRIVATE cxx_std_17)
add_test(NAME root_constant_store_unit_result_swap_mut
    COMMAND root_constant_store_unit_result_swap_mut set_stored)
set_tests_properties(root_constant_store_unit_result_swap_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
