# Portable C++17 unit and mutation tests for
# x2w_startup::clear_size_class, ClearKey, and ClearCensus
# (src/startup_stubs/clear_census.h, Refs #1149): size-class
# boundaries from 0 to UINT64_MAX (0/1, small, exact powers of
# two, powers of two plus one), ClearKey equality across every
# field, note() merging keeping first_frame, the 128-shape cap
# with overflow counting (including a re-note of an overflowed
# shape), and report() (empty no-op, only_if_changed delta
# suppression and re-emit of only modified entries,
# only_if_changed=false always emitting, all four ClearKind
# names, and exact line formats). No device is needed: the
# check is header-only against src.
add_executable(clear_census_unit_check tests/clear_census_unit_check.cpp)
target_include_directories(clear_census_unit_check PRIVATE src)
target_compile_features(clear_census_unit_check PRIVATE cxx_std_17)
foreach(clear_census_unit_case IN ITEMS
        size_class_zero_one size_class_small size_class_pow2 size_class_pow2_plus1 size_class_max
        key_equality note_merge_first_frame note_cap_overflow report_empty
        report_delta_only_if_changed report_always report_kind_names_formats)
    add_test(NAME clear_census_unit_${clear_census_unit_case}
        COMMAND clear_census_unit_check ${clear_census_unit_case})
endforeach()
add_test(NAME clear_census_unit_all COMMAND clear_census_unit_check)
set_tests_properties(
    clear_census_unit_size_class_zero_one
    clear_census_unit_size_class_small
    clear_census_unit_size_class_pow2
    clear_census_unit_size_class_pow2_plus1
    clear_census_unit_size_class_max
    clear_census_unit_key_equality
    clear_census_unit_note_merge_first_frame
    clear_census_unit_note_cap_overflow
    clear_census_unit_report_empty
    clear_census_unit_report_delta_only_if_changed
    clear_census_unit_report_always
    clear_census_unit_report_kind_names_formats
    clear_census_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/clear_census.h with one guard dropped
# or weakened, and runs the case that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/clear_census.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/clear_census.h"
    clear_census_unit_text)

# (a) The size-class loop counts the bits of size - 1: without
# the - 1, every non-zero size lands one class too high, so
# size_class_zero_one fails (1 lands in class 1, not class 0).
string(REPLACE "size ? size - 1 : 0" "size ? size : 0" clear_census_unit_size_class_text
    "${clear_census_unit_text}")
if(clear_census_unit_size_class_text STREQUAL clear_census_unit_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by clear_census_unit_size_class_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_size_class/startup_stubs/clear_census.h"
    "${clear_census_unit_size_class_text}")
add_executable(clear_census_unit_size_class_mut tests/clear_census_unit_check.cpp)
target_include_directories(clear_census_unit_size_class_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_size_class" src)
target_compile_features(clear_census_unit_size_class_mut PRIVATE cxx_std_17)
add_test(NAME clear_census_unit_size_class_mut
    COMMAND clear_census_unit_size_class_mut size_class_zero_one)
set_tests_properties(clear_census_unit_size_class_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) ClearKey equality drops the value-bits comparison: keys
# differing only in bits compare equal, so key_equality fails.
string(REPLACE " && bits == other.bits" "" clear_census_unit_key_bits_text
    "${clear_census_unit_text}")
if(clear_census_unit_key_bits_text STREQUAL clear_census_unit_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by clear_census_unit_key_bits_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_key_bits/startup_stubs/clear_census.h"
    "${clear_census_unit_key_bits_text}")
add_executable(clear_census_unit_key_bits_mut tests/clear_census_unit_check.cpp)
target_include_directories(clear_census_unit_key_bits_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_key_bits" src)
target_compile_features(clear_census_unit_key_bits_mut PRIVATE cxx_std_17)
add_test(NAME clear_census_unit_key_bits_mut
    COMMAND clear_census_unit_key_bits_mut key_equality)
set_tests_properties(clear_census_unit_key_bits_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) note() resets the call count instead of incrementing it
# on a merge: a key noted three times still reports calls=1,
# so note_merge_first_frame fails.
string(REPLACE "++entries_[i].calls;" "entries_[i].calls = 1;"
    clear_census_unit_note_merge_text "${clear_census_unit_text}")
if(clear_census_unit_note_merge_text STREQUAL clear_census_unit_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by clear_census_unit_note_merge_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_note_merge/startup_stubs/clear_census.h"
    "${clear_census_unit_note_merge_text}")
add_executable(clear_census_unit_note_merge_mut tests/clear_census_unit_check.cpp)
target_include_directories(clear_census_unit_note_merge_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_note_merge" src)
target_compile_features(clear_census_unit_note_merge_mut PRIVATE cxx_std_17)
add_test(NAME clear_census_unit_note_merge_mut
    COMMAND clear_census_unit_note_merge_mut note_merge_first_frame)
set_tests_properties(clear_census_unit_note_merge_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) note() stops counting overflow: a 129th distinct shape
# leaves overflow_ at 0, so note_cap_overflow fails on the
# header (overflow calls 0 instead of 1).
string(REPLACE "if (used_ == entries_.size()) ++overflow_;" "if (used_ == entries_.size()) {}"
    clear_census_unit_overflow_text "${clear_census_unit_text}")
if(clear_census_unit_overflow_text STREQUAL clear_census_unit_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by clear_census_unit_overflow_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_overflow/startup_stubs/clear_census.h"
    "${clear_census_unit_overflow_text}")
add_executable(clear_census_unit_overflow_mut tests/clear_census_unit_check.cpp)
target_include_directories(clear_census_unit_overflow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_overflow" src)
target_compile_features(clear_census_unit_overflow_mut PRIVATE cxx_std_17)
add_test(NAME clear_census_unit_overflow_mut
    COMMAND clear_census_unit_overflow_mut note_cap_overflow)
set_tests_properties(clear_census_unit_overflow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The periodic report's total watermark is updated on
# forced reports instead of periodic ones: the first periodic
# report never advances reported_, so the second periodic
# report still emits its header and
# report_delta_only_if_changed fails.
string(REPLACE "if (only_if_changed) reported_ = total_;" "if (!only_if_changed) reported_ = total_;"
    clear_census_unit_report_watermark_text "${clear_census_unit_text}")
if(clear_census_unit_report_watermark_text STREQUAL clear_census_unit_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by clear_census_unit_report_watermark_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_report_watermark/startup_stubs/clear_census.h"
    "${clear_census_unit_report_watermark_text}")
add_executable(clear_census_unit_report_watermark_mut tests/clear_census_unit_check.cpp)
target_include_directories(clear_census_unit_report_watermark_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_report_watermark" src)
target_compile_features(clear_census_unit_report_watermark_mut PRIVATE cxx_std_17)
add_test(NAME clear_census_unit_report_watermark_mut
    COMMAND clear_census_unit_report_watermark_mut report_delta_only_if_changed)
set_tests_properties(clear_census_unit_report_watermark_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The periodic report's per-entry delta test is dropped:
# every entry is skipped on a periodic report, so the first
# periodic report emits the header only and
# report_delta_only_if_changed fails.
string(REPLACE "if (only_if_changed && entry.calls == entry.reported) continue;"
    "if (only_if_changed) continue;" clear_census_unit_report_entry_skip_text
    "${clear_census_unit_text}")
if(clear_census_unit_report_entry_skip_text STREQUAL clear_census_unit_text)
    message(FATAL_ERROR "clear_census.h lost the anchor used by clear_census_unit_report_entry_skip_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_report_entry_skip/startup_stubs/clear_census.h"
    "${clear_census_unit_report_entry_skip_text}")
add_executable(clear_census_unit_report_entry_skip_mut tests/clear_census_unit_check.cpp)
target_include_directories(clear_census_unit_report_entry_skip_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/clear_census_unit_report_entry_skip" src)
target_compile_features(clear_census_unit_report_entry_skip_mut PRIVATE cxx_std_17)
add_test(NAME clear_census_unit_report_entry_skip_mut
    COMMAND clear_census_unit_report_entry_skip_mut report_delta_only_if_changed)
set_tests_properties(clear_census_unit_report_entry_skip_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
