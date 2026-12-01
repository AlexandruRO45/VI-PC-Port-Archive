# Portable C++17 unit, boundary, ranking, delta-report, and mutation
# tests for x2w_startup::PerReasonRefusalCensus
# (src/startup_stubs/per_reason_refusal_census.h, Refs #1149): the
# constructor and note() sanitization (nullptr/"" labels and reasons
# falling back to "per-reason"/"unknown", CR/LF becoming spaces, the
# label truncated to 31 chars and the reason to 63); distinct
# (key, reason) tracking versus duplicate increments (first_frame
# preserved, frame < 0 omitted versus frame == 0 emitted); the
# detail_entries == 8 budget boundary; the max_entries == 128
# saturation (overflow_calls_, total_, distinct_keys_, and per-key
# totals still updating past the pair cap up to max_keys == 1024,
# with unstored_key_calls_ past 1024); key == 0 handling
# (unkeyed_calls_, the no-pipeline-key line, and pair tracking up to
# the cap); report(emit, only_if_changed) (false when unchanged on a
# delta, a forced report leaving delta state intact for the next
# delta, the top_keys == 32 sort order of calls descending with the
# smaller key winning ties, and the key-overflow omission versus
# emission rules); and multi-threaded note() + report() stress
# (disjoint totals intact, bounded counts). No device is needed: the
# check is header-only against src.
add_executable(per_reason_refusal_unit_check tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_check PRIVATE src)
target_compile_features(per_reason_refusal_unit_check PRIVATE cxx_std_17)
foreach(per_reason_refusal_unit_case IN ITEMS
        ctor_default_label ctor_null_label ctor_empty_label
        ctor_long_label_truncated ctor_label_newlines
        reason_null_empty_merge reason_newlines_sanitized
        reason_long_truncated distinct_pairs_first_frame
        duplicate_preserves_first_frame
        frame_negative_omitted_zero_emitted detail_budget_boundary
        max_entries_saturation keys_past_pair_cap
        max_keys_saturation_unstored key_zero_ranked_excluded
        key_zero_entry_cap report_empty_and_forced
        report_forced_leaves_delta report_periodic_delta_only_changed
        report_top_keys_sort_tie_break report_top_keys_cutoff_32
        report_key_overflow_omission_emission
        report_key_overflow_delta_change report_unkeyed_delta
        multithreaded_note_report)
    add_test(NAME per_reason_refusal_unit_${per_reason_refusal_unit_case}
        COMMAND per_reason_refusal_unit_check ${per_reason_refusal_unit_case})
endforeach()
add_test(NAME per_reason_refusal_unit_all COMMAND per_reason_refusal_unit_check)
set_tests_properties(
    per_reason_refusal_unit_ctor_default_label
    per_reason_refusal_unit_ctor_null_label
    per_reason_refusal_unit_ctor_empty_label
    per_reason_refusal_unit_ctor_long_label_truncated
    per_reason_refusal_unit_ctor_label_newlines
    per_reason_refusal_unit_reason_null_empty_merge
    per_reason_refusal_unit_reason_newlines_sanitized
    per_reason_refusal_unit_reason_long_truncated
    per_reason_refusal_unit_distinct_pairs_first_frame
    per_reason_refusal_unit_duplicate_preserves_first_frame
    per_reason_refusal_unit_frame_negative_omitted_zero_emitted
    per_reason_refusal_unit_detail_budget_boundary
    per_reason_refusal_unit_max_entries_saturation
    per_reason_refusal_unit_keys_past_pair_cap
    per_reason_refusal_unit_max_keys_saturation_unstored
    per_reason_refusal_unit_key_zero_ranked_excluded
    per_reason_refusal_unit_key_zero_entry_cap
    per_reason_refusal_unit_report_empty_and_forced
    per_reason_refusal_unit_report_forced_leaves_delta
    per_reason_refusal_unit_report_periodic_delta_only_changed
    per_reason_refusal_unit_report_top_keys_sort_tie_break
    per_reason_refusal_unit_report_top_keys_cutoff_32
    per_reason_refusal_unit_report_key_overflow_omission_emission
    per_reason_refusal_unit_report_key_overflow_delta_change
    per_reason_refusal_unit_report_unkeyed_delta
    per_reason_refusal_unit_multithreaded_note_report
    per_reason_refusal_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/per_reason_refusal_census.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/per_reason_refusal_census.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/per_reason_refusal_census.h"
    per_reason_refusal_unit_text)

# (a) A note matches on key alone, so a second reason on the same key
# overwrites it in effect: distinct_pairs_first_frame expects the
# second reason to be a new detailed pair and fails once it merges.
string(REPLACE "if (entries_[i].key == key && std::strcmp(entries_[i].reason, reason) == 0) {"
    "if (entries_[i].key == key) {"
    per_reason_refusal_unit_reason_overwrite_text "${per_reason_refusal_unit_text}")
if(per_reason_refusal_unit_reason_overwrite_text STREQUAL per_reason_refusal_unit_text)
    message(FATAL_ERROR "per_reason_refusal_census.h lost the anchor used by per_reason_refusal_unit_reason_overwrite_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_reason_overwrite/startup_stubs/per_reason_refusal_census.h"
    "${per_reason_refusal_unit_reason_overwrite_text}")
add_executable(per_reason_refusal_unit_reason_overwrite_mut tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_reason_overwrite_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_reason_overwrite" src)
target_compile_features(per_reason_refusal_unit_reason_overwrite_mut PRIVATE cxx_std_17)
add_test(NAME per_reason_refusal_unit_reason_overwrite_mut
    COMMAND per_reason_refusal_unit_reason_overwrite_mut distinct_pairs_first_frame)
set_tests_properties(per_reason_refusal_unit_reason_overwrite_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The detail budget admits the ninth distinct pair:
# detail_budget_boundary expects the ninth pair to not be detailed
# and fails once it is.
string(REPLACE "const bool detail = entry_count_ < detail_entries;"
    "const bool detail = entry_count_ <= detail_entries;"
    per_reason_refusal_unit_detail_budget_text "${per_reason_refusal_unit_text}")
if(per_reason_refusal_unit_detail_budget_text STREQUAL per_reason_refusal_unit_text)
    message(FATAL_ERROR "per_reason_refusal_census.h lost the anchor used by per_reason_refusal_unit_detail_budget_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_detail_budget/startup_stubs/per_reason_refusal_census.h"
    "${per_reason_refusal_unit_detail_budget_text}")
add_executable(per_reason_refusal_unit_detail_budget_mut tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_detail_budget_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_detail_budget" src)
target_compile_features(per_reason_refusal_unit_detail_budget_mut PRIVATE cxx_std_17)
add_test(NAME per_reason_refusal_unit_detail_budget_mut
    COMMAND per_reason_refusal_unit_detail_budget_mut detail_budget_boundary)
set_tests_properties(per_reason_refusal_unit_detail_budget_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Equal key totals rank the larger key first:
# report_top_keys_sort_tie_break expects the smaller key to win ties
# and fails once the order reverses.
string(REPLACE "(keys_[i].calls == keys_[best].calls && keys_[i].key < keys_[best].key)"
    "(keys_[i].calls == keys_[best].calls && keys_[i].key > keys_[best].key)"
    per_reason_refusal_unit_key_tie_order_text "${per_reason_refusal_unit_text}")
if(per_reason_refusal_unit_key_tie_order_text STREQUAL per_reason_refusal_unit_text)
    message(FATAL_ERROR "per_reason_refusal_census.h lost the anchor used by per_reason_refusal_unit_key_tie_order_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_key_tie_order/startup_stubs/per_reason_refusal_census.h"
    "${per_reason_refusal_unit_key_tie_order_text}")
add_executable(per_reason_refusal_unit_key_tie_order_mut tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_key_tie_order_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_key_tie_order" src)
target_compile_features(per_reason_refusal_unit_key_tie_order_mut PRIVATE cxx_std_17)
add_test(NAME per_reason_refusal_unit_key_tie_order_mut
    COMMAND per_reason_refusal_unit_key_tie_order_mut report_top_keys_sort_tie_break)
set_tests_properties(per_reason_refusal_unit_key_tie_order_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Key 0 enters the ranked key totals: key_zero_ranked_excluded
# expects no key-total line for key 0 and fails once one appears.
string(REPLACE "if (key == 0) {"
    "if (key == 0 && false) {"
    per_reason_refusal_unit_key_zero_ranked_text "${per_reason_refusal_unit_text}")
if(per_reason_refusal_unit_key_zero_ranked_text STREQUAL per_reason_refusal_unit_text)
    message(FATAL_ERROR "per_reason_refusal_census.h lost the anchor used by per_reason_refusal_unit_key_zero_ranked_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_key_zero_ranked/startup_stubs/per_reason_refusal_census.h"
    "${per_reason_refusal_unit_key_zero_ranked_text}")
add_executable(per_reason_refusal_unit_key_zero_ranked_mut tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_key_zero_ranked_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_key_zero_ranked" src)
target_compile_features(per_reason_refusal_unit_key_zero_ranked_mut PRIVATE cxx_std_17)
add_test(NAME per_reason_refusal_unit_key_zero_ranked_mut
    COMMAND per_reason_refusal_unit_key_zero_ranked_mut key_zero_ranked_excluded)
set_tests_properties(per_reason_refusal_unit_key_zero_ranked_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) A forced report clears the periodic delta state:
# report_forced_leaves_delta expects the next periodic report to
# still see the duplicate as a change and fails once it returns
# false with no lines.
string(REPLACE "if (only_if_changed) reported_ = total_;  // a forced report leaves periodic deltas intact"
    "reported_ = total_;"
    per_reason_refusal_unit_forced_report_delta_text "${per_reason_refusal_unit_text}")
if(per_reason_refusal_unit_forced_report_delta_text STREQUAL per_reason_refusal_unit_text)
    message(FATAL_ERROR "per_reason_refusal_census.h lost the anchor used by per_reason_refusal_unit_forced_report_delta_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_forced_report_delta/startup_stubs/per_reason_refusal_census.h"
    "${per_reason_refusal_unit_forced_report_delta_text}")
add_executable(per_reason_refusal_unit_forced_report_delta_mut tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_forced_report_delta_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_forced_report_delta" src)
target_compile_features(per_reason_refusal_unit_forced_report_delta_mut PRIVATE cxx_std_17)
add_test(NAME per_reason_refusal_unit_forced_report_delta_mut
    COMMAND per_reason_refusal_unit_forced_report_delta_mut report_forced_leaves_delta)
set_tests_properties(per_reason_refusal_unit_forced_report_delta_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) CR/LF are preserved instead of becoming spaces:
# reason_newlines_sanitized expects "line1 line2 line3" and fails
# once the newlines survive into the report.
string(REPLACE " ' ' : c;"
    " c : c;"
    per_reason_refusal_unit_sanitize_newline_text "${per_reason_refusal_unit_text}")
if(per_reason_refusal_unit_sanitize_newline_text STREQUAL per_reason_refusal_unit_text)
    message(FATAL_ERROR "per_reason_refusal_census.h lost the anchor used by per_reason_refusal_unit_sanitize_newline_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_sanitize_newline/startup_stubs/per_reason_refusal_census.h"
    "${per_reason_refusal_unit_sanitize_newline_text}")
add_executable(per_reason_refusal_unit_sanitize_newline_mut tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_sanitize_newline_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_sanitize_newline" src)
target_compile_features(per_reason_refusal_unit_sanitize_newline_mut PRIVATE cxx_std_17)
add_test(NAME per_reason_refusal_unit_sanitize_newline_mut
    COMMAND per_reason_refusal_unit_sanitize_newline_mut reason_newlines_sanitized)
set_tests_properties(per_reason_refusal_unit_sanitize_newline_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (g) Calls past the pair cap no longer count as overflow:
# max_entries_saturation expects overflow_calls() == 2 and fails
# once it stays 0.
string(REPLACE "++overflow_calls_;"
    "overflow_calls_ += 0;"
    per_reason_refusal_unit_overflow_account_text "${per_reason_refusal_unit_text}")
if(per_reason_refusal_unit_overflow_account_text STREQUAL per_reason_refusal_unit_text)
    message(FATAL_ERROR "per_reason_refusal_census.h lost the anchor used by per_reason_refusal_unit_overflow_account_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_overflow_account/startup_stubs/per_reason_refusal_census.h"
    "${per_reason_refusal_unit_overflow_account_text}")
add_executable(per_reason_refusal_unit_overflow_account_mut tests/per_reason_refusal_unit_check.cpp)
target_include_directories(per_reason_refusal_unit_overflow_account_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/per_reason_refusal_unit_overflow_account" src)
target_compile_features(per_reason_refusal_unit_overflow_account_mut PRIVATE cxx_std_17)
add_test(NAME per_reason_refusal_unit_overflow_account_mut
    COMMAND per_reason_refusal_unit_overflow_account_mut max_entries_saturation)
set_tests_properties(per_reason_refusal_unit_overflow_account_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
