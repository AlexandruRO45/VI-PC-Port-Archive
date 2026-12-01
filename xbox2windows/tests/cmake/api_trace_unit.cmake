# Portable C++17 unit and mutation tests for x2w_api_trace
# (src/startup_stubs/api_trace.h, Refs #1149): declared() over all 15
# contracts in the table (exact argument indices, first_bytes,
# size_argument, second, second_bytes), unknown providers and slots,
# and cross-provider slot mismatches; decide() (null contract, all
# outputs unreadable, 1-output Same and Changed, 2-output Same,
# first-only, second-only and both changed, partial Same and Changed,
# zero-byte outputs skipped even when their buffer bytes differ, and
# a difference at the last byte of max_snapshot); and format() ("?",
# "unreadable", "same", "same,partial", "changed:<arg>" including
# argument index 0, "changed:<arg>,partial", "changed:<a0>,<a1>",
# "changed:<a0>,<a1>,partial", the exact slot-to-argument mapping,
# the null-contract fallback, and small output buffer truncation).
# No device is needed: the check is header-only against src.
add_executable(api_trace_unit_check tests/api_trace_unit_check.cpp)
target_include_directories(api_trace_unit_check PRIVATE src)
target_compile_features(api_trace_unit_check PRIVATE cxx_std_17)
foreach(api_trace_unit_case IN ITEMS
        declared_all_15 declared_unknown_provider declared_unknown_slot
        declared_cross_provider_mismatch decide_null_contract
        decide_all_unreadable decide_one_output_same
        decide_one_output_changed decide_two_output_same
        decide_two_output_first_changed decide_two_output_second_changed
        decide_two_output_both_changed decide_partial_same
        decide_partial_changed decide_zero_bytes_skipped
        decide_diff_at_last_byte format_unknown format_unreadable
        format_same format_same_partial format_changed_arg
        format_changed_arg_partial format_changed_two_args
        format_changed_two_args_partial format_slot_argument_mapping
        format_null_contract_fallback format_small_buffer_truncation)
    add_test(NAME api_trace_unit_${api_trace_unit_case}
        COMMAND api_trace_unit_check ${api_trace_unit_case})
endforeach()
add_test(NAME api_trace_unit_all COMMAND api_trace_unit_check)
set_tests_properties(
    api_trace_unit_declared_all_15 api_trace_unit_declared_unknown_provider
    api_trace_unit_declared_unknown_slot
    api_trace_unit_declared_cross_provider_mismatch
    api_trace_unit_decide_null_contract api_trace_unit_decide_all_unreadable
    api_trace_unit_decide_one_output_same api_trace_unit_decide_one_output_changed
    api_trace_unit_decide_two_output_same
    api_trace_unit_decide_two_output_first_changed
    api_trace_unit_decide_two_output_second_changed
    api_trace_unit_decide_two_output_both_changed
    api_trace_unit_decide_partial_same api_trace_unit_decide_partial_changed
    api_trace_unit_decide_zero_bytes_skipped api_trace_unit_decide_diff_at_last_byte
    api_trace_unit_format_unknown api_trace_unit_format_unreadable
    api_trace_unit_format_same api_trace_unit_format_same_partial
    api_trace_unit_format_changed_arg api_trace_unit_format_changed_arg_partial
    api_trace_unit_format_changed_two_args
    api_trace_unit_format_changed_two_args_partial
    api_trace_unit_format_slot_argument_mapping
    api_trace_unit_format_null_contract_fallback
    api_trace_unit_format_small_buffer_truncation
    api_trace_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/api_trace.h with one guard dropped, and
# runs the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/api_trace.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/api_trace.h"
    api_trace_unit_text)

# (a) An unreadable decision is reported as Same instead:
# decide_all_unreadable expects Unreadable when no declared output
# could be compared and fails once it is reported as Same.
string(REPLACE "if (!checked) report.outcome = Outcome::Unreadable;"
    "if (!checked) report.outcome = Outcome::Same;"
    api_trace_unit_unreadable_same_text "${api_trace_unit_text}")
if(api_trace_unit_unreadable_same_text STREQUAL api_trace_unit_text)
    message(FATAL_ERROR "api_trace.h lost the anchor used by api_trace_unit_unreadable_same_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_unreadable_same/startup_stubs/api_trace.h"
    "${api_trace_unit_unreadable_same_text}")
add_executable(api_trace_unit_unreadable_same_mut tests/api_trace_unit_check.cpp)
target_include_directories(api_trace_unit_unreadable_same_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_unreadable_same" src)
target_compile_features(api_trace_unit_unreadable_same_mut PRIVATE cxx_std_17)
add_test(NAME api_trace_unit_unreadable_same_mut
    COMMAND api_trace_unit_unreadable_same_mut decide_all_unreadable)
set_tests_properties(api_trace_unit_unreadable_same_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The partial flag is never set: decide_partial_same expects a
# Same decision with one output uncompared to be partial and fails
# once partial is always false.
string(REPLACE "report.partial = checked != declared_count;"
    "report.partial = false;"
    api_trace_unit_partial_flag_text "${api_trace_unit_text}")
if(api_trace_unit_partial_flag_text STREQUAL api_trace_unit_text)
    message(FATAL_ERROR "api_trace.h lost the anchor used by api_trace_unit_partial_flag_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_partial_flag/startup_stubs/api_trace.h"
    "${api_trace_unit_partial_flag_text}")
add_executable(api_trace_unit_partial_flag_mut tests/api_trace_unit_check.cpp)
target_include_directories(api_trace_unit_partial_flag_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_partial_flag" src)
target_compile_features(api_trace_unit_partial_flag_mut PRIVATE cxx_std_17)
add_test(NAME api_trace_unit_partial_flag_mut
    COMMAND api_trace_unit_partial_flag_mut decide_partial_same)
set_tests_properties(api_trace_unit_partial_flag_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) A zero-byte output is no longer skipped: decide_zero_bytes_skipped
# expects a zero-width output with differing buffer bytes to be
# skipped (Unreadable for a single output, Same and partial for two)
# and fails once the zero-width comparison counts as checked.
string(REPLACE "if (!compared[i] || !bytes[i]) continue;"
    "if (!compared[i]) continue;"
    api_trace_unit_zero_bytes_skip_text "${api_trace_unit_text}")
if(api_trace_unit_zero_bytes_skip_text STREQUAL api_trace_unit_text)
    message(FATAL_ERROR "api_trace.h lost the anchor used by api_trace_unit_zero_bytes_skip_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_zero_bytes_skip/startup_stubs/api_trace.h"
    "${api_trace_unit_zero_bytes_skip_text}")
add_executable(api_trace_unit_zero_bytes_skip_mut tests/api_trace_unit_check.cpp)
target_include_directories(api_trace_unit_zero_bytes_skip_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_zero_bytes_skip" src)
target_compile_features(api_trace_unit_zero_bytes_skip_mut PRIVATE cxx_std_17)
add_test(NAME api_trace_unit_zero_bytes_skip_mut
    COMMAND api_trace_unit_zero_bytes_skip_mut decide_zero_bytes_skipped)
set_tests_properties(api_trace_unit_zero_bytes_skip_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The second output formats as the first argument:
# format_slot_argument_mapping expects a changed second output to
# list the contract's second argument and fails once it lists the
# first argument instead.
string(REPLACE "const int second = contract && contract->second != no_argument ? contract->second : -1;"
    "const int second = contract && contract->second != no_argument ? contract->first : -1;"
    api_trace_unit_second_arg_map_text "${api_trace_unit_text}")
if(api_trace_unit_second_arg_map_text STREQUAL api_trace_unit_text)
    message(FATAL_ERROR "api_trace.h lost the anchor used by api_trace_unit_second_arg_map_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_second_arg_map/startup_stubs/api_trace.h"
    "${api_trace_unit_second_arg_map_text}")
add_executable(api_trace_unit_second_arg_map_mut tests/api_trace_unit_check.cpp)
target_include_directories(api_trace_unit_second_arg_map_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_second_arg_map" src)
target_compile_features(api_trace_unit_second_arg_map_mut PRIVATE cxx_std_17)
add_test(NAME api_trace_unit_second_arg_map_mut
    COMMAND api_trace_unit_second_arg_map_mut format_slot_argument_mapping)
set_tests_properties(api_trace_unit_second_arg_map_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The contract lookup keys on the slot alone:
# declared_cross_provider_mismatch expects a slot declared for one
# provider to have no contract for another and fails once the first
# provider in table order that declares that slot answers for every
# provider.
string(REPLACE "if (entry.provider == provider && entry.slot == slot) return &entry;"
    "if ((void)provider, entry.slot == slot) return &entry;"
    api_trace_unit_slot_lookup_text "${api_trace_unit_text}")
if(api_trace_unit_slot_lookup_text STREQUAL api_trace_unit_text)
    message(FATAL_ERROR "api_trace.h lost the anchor used by api_trace_unit_slot_lookup_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_slot_lookup/startup_stubs/api_trace.h"
    "${api_trace_unit_slot_lookup_text}")
add_executable(api_trace_unit_slot_lookup_mut tests/api_trace_unit_check.cpp)
target_include_directories(api_trace_unit_slot_lookup_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_slot_lookup" src)
target_compile_features(api_trace_unit_slot_lookup_mut PRIVATE cxx_std_17)
add_test(NAME api_trace_unit_slot_lookup_mut
    COMMAND api_trace_unit_slot_lookup_mut declared_cross_provider_mismatch)
set_tests_properties(api_trace_unit_slot_lookup_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The ",partial" suffix is dropped from "same":
# format_same_partial expects a partial Same decision to format as
# "same,partial" and fails once it formats as "same".
string(REPLACE "std::snprintf(out, size, \"same%s\", report.partial ? \",partial\" : \"\");"
    "std::snprintf(out, size, \"same%s\", report.partial ? \"\" : \"\");"
    api_trace_unit_format_partial_suffix_text "${api_trace_unit_text}")
if(api_trace_unit_format_partial_suffix_text STREQUAL api_trace_unit_text)
    message(FATAL_ERROR "api_trace.h lost the anchor used by api_trace_unit_format_partial_suffix_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_format_partial_suffix/startup_stubs/api_trace.h"
    "${api_trace_unit_format_partial_suffix_text}")
add_executable(api_trace_unit_format_partial_suffix_mut tests/api_trace_unit_check.cpp)
target_include_directories(api_trace_unit_format_partial_suffix_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/api_trace_unit_format_partial_suffix" src)
target_compile_features(api_trace_unit_format_partial_suffix_mut PRIVATE cxx_std_17)
add_test(NAME api_trace_unit_format_partial_suffix_mut
    COMMAND api_trace_unit_format_partial_suffix_mut format_same_partial)
set_tests_properties(api_trace_unit_format_partial_suffix_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
