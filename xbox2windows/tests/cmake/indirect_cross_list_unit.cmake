# Portable C++17 unit, boundary, concurrency, and mutation tests for
# x2w_startup::IndirectCrossListCopy
# (src/startup_stubs/indirect_cross_list_copy.h, Refs #1149): record()
# ignoring a zero resource, zero bytes and overflowing ranges, the
# exact-fit record at the top of the address space, and coalescing of
# adjacent, overlapping, contained, reverse-order, separated and
# bridging intervals; reset() dropping only one list's pending ranges
# while other lists' pending ranges and committed ranges survive;
# submit() merging a list's pending ranges into the committed set and
# leaving other lists pending; recording_covers() sweeping pending and
# committed ranges together (including a gap, a short end, zero bytes,
# overflow, the wrong resource or list, and overlapping ranges across
# the two stores); covers() reading only the committed set (including
# spans that need coalescing, zero bytes, overflow and a short end);
# forget_resource() erasing a resource from both stores, a reused key
# starting clean, and an older recording not repopulating the
# committed set; the indirect_cross_list_enabled truth table; and
# multi-threaded contention across all six operations. No device is
# needed: the check is header-only against src.
add_executable(indirect_cross_list_unit_check tests/indirect_cross_list_unit_check.cpp)
target_include_directories(indirect_cross_list_unit_check PRIVATE src)
target_compile_features(indirect_cross_list_unit_check PRIVATE cxx_std_17)
foreach(indirect_cross_list_unit_case IN ITEMS
        record_ignored_zero_resource record_ignored_zero_bytes
        record_overflow_refused record_exact_fit_max
        record_adjacent_coalesce record_overlap_coalesce
        record_contained_coalesce record_reverse_order_coalesce
        record_separated_gap record_bridging_coalesce
        record_duplicate reset_drops_only_list
        submit_merges_pending submit_leaves_other_pending
        submit_unknown_list_noop submit_after_reset_noop
        recording_covers_pending_committed_sweep
        recording_covers_gap_and_short_end
        recording_covers_zero_bytes_and_overflow
        recording_covers_wrong_resource_or_list
        recording_covers_committed_only
        recording_covers_overlap_across_stores
        covers_committed_only covers_span_needs_coalescing
        covers_zero_bytes_overflow_and_short_end
        forget_resource_both_stores forget_resource_reuse_clean
        forget_resource_pending_not_resubmitted
        enabled_truth_table concurrency_contention)
    add_test(NAME indirect_cross_list_unit_${indirect_cross_list_unit_case}
        COMMAND indirect_cross_list_unit_check ${indirect_cross_list_unit_case})
endforeach()
add_test(NAME indirect_cross_list_unit_all COMMAND indirect_cross_list_unit_check)
set_tests_properties(
    indirect_cross_list_unit_record_ignored_zero_resource
    indirect_cross_list_unit_record_ignored_zero_bytes
    indirect_cross_list_unit_record_overflow_refused
    indirect_cross_list_unit_record_exact_fit_max
    indirect_cross_list_unit_record_adjacent_coalesce
    indirect_cross_list_unit_record_overlap_coalesce
    indirect_cross_list_unit_record_contained_coalesce
    indirect_cross_list_unit_record_reverse_order_coalesce
    indirect_cross_list_unit_record_separated_gap
    indirect_cross_list_unit_record_bridging_coalesce
    indirect_cross_list_unit_record_duplicate
    indirect_cross_list_unit_reset_drops_only_list
    indirect_cross_list_unit_submit_merges_pending
    indirect_cross_list_unit_submit_leaves_other_pending
    indirect_cross_list_unit_submit_unknown_list_noop
    indirect_cross_list_unit_submit_after_reset_noop
    indirect_cross_list_unit_recording_covers_pending_committed_sweep
    indirect_cross_list_unit_recording_covers_gap_and_short_end
    indirect_cross_list_unit_recording_covers_zero_bytes_and_overflow
    indirect_cross_list_unit_recording_covers_wrong_resource_or_list
    indirect_cross_list_unit_recording_covers_committed_only
    indirect_cross_list_unit_recording_covers_overlap_across_stores
    indirect_cross_list_unit_covers_committed_only
    indirect_cross_list_unit_covers_span_needs_coalescing
    indirect_cross_list_unit_covers_zero_bytes_overflow_and_short_end
    indirect_cross_list_unit_forget_resource_both_stores
    indirect_cross_list_unit_forget_resource_reuse_clean
    indirect_cross_list_unit_forget_resource_pending_not_resubmitted
    indirect_cross_list_unit_enabled_truth_table
    indirect_cross_list_unit_concurrency_contention
    indirect_cross_list_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/indirect_cross_list_copy.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/indirect_cross_list_copy.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/indirect_cross_list_copy.h"
    indirect_cross_list_unit_text)

# (a) record() no longer ignores a zero resource:
# record_ignored_zero_resource expects resource 0 to stay uncovered
# and fails once the zero resource is recorded.
string(REPLACE "if (!resource || !bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return;"
    "if (false || !bytes || bytes > std::numeric_limits<std::uint64_t>::max() - offset) return;"
    indirect_cross_list_unit_record_zero_resource_text "${indirect_cross_list_unit_text}")
if(indirect_cross_list_unit_record_zero_resource_text STREQUAL indirect_cross_list_unit_text)
    message(FATAL_ERROR "indirect_cross_list_copy.h lost the anchor used by indirect_cross_list_unit_record_zero_resource_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_record_zero_resource/startup_stubs/indirect_cross_list_copy.h"
    "${indirect_cross_list_unit_record_zero_resource_text}")
add_executable(indirect_cross_list_unit_record_zero_resource_mut tests/indirect_cross_list_unit_check.cpp)
target_include_directories(indirect_cross_list_unit_record_zero_resource_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_record_zero_resource" src)
target_compile_features(indirect_cross_list_unit_record_zero_resource_mut PRIVATE cxx_std_17)
add_test(NAME indirect_cross_list_unit_record_zero_resource_mut
    COMMAND indirect_cross_list_unit_record_zero_resource_mut record_ignored_zero_resource)
set_tests_properties(indirect_cross_list_unit_record_zero_resource_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) insert() skips an interval that ends exactly where the new one
# begins: record_adjacent_coalesce expects [0,8) covered and fails
# when touching intervals stay separate.
string(REPLACE "while (it != ranges.end() && it->end < value.begin) ++it;"
    "while (it != ranges.end() && it->end <= value.begin) ++it;"
    indirect_cross_list_unit_insert_adjacent_text "${indirect_cross_list_unit_text}")
if(indirect_cross_list_unit_insert_adjacent_text STREQUAL indirect_cross_list_unit_text)
    message(FATAL_ERROR "indirect_cross_list_copy.h lost the anchor used by indirect_cross_list_unit_insert_adjacent_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_insert_adjacent/startup_stubs/indirect_cross_list_copy.h"
    "${indirect_cross_list_unit_insert_adjacent_text}")
add_executable(indirect_cross_list_unit_insert_adjacent_mut tests/indirect_cross_list_unit_check.cpp)
target_include_directories(indirect_cross_list_unit_insert_adjacent_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_insert_adjacent" src)
target_compile_features(indirect_cross_list_unit_insert_adjacent_mut PRIVATE cxx_std_17)
add_test(NAME indirect_cross_list_unit_insert_adjacent_mut
    COMMAND indirect_cross_list_unit_insert_adjacent_mut record_adjacent_coalesce)
set_tests_properties(indirect_cross_list_unit_insert_adjacent_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) insert() keeps the existing interval's begin instead of the
# merged minimum: record_contained_coalesce records the inner interval
# first and expects [0,16) covered, and fails on [4,16).
string(REPLACE "value.begin = std::min(value.begin, it->begin);"
    "value.begin = it->begin;"
    indirect_cross_list_unit_insert_min_begin_text "${indirect_cross_list_unit_text}")
if(indirect_cross_list_unit_insert_min_begin_text STREQUAL indirect_cross_list_unit_text)
    message(FATAL_ERROR "indirect_cross_list_copy.h lost the anchor used by indirect_cross_list_unit_insert_min_begin_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_insert_min_begin/startup_stubs/indirect_cross_list_copy.h"
    "${indirect_cross_list_unit_insert_min_begin_text}")
add_executable(indirect_cross_list_unit_insert_min_begin_mut tests/indirect_cross_list_unit_check.cpp)
target_include_directories(indirect_cross_list_unit_insert_min_begin_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_insert_min_begin" src)
target_compile_features(indirect_cross_list_unit_insert_min_begin_mut PRIVATE cxx_std_17)
add_test(NAME indirect_cross_list_unit_insert_min_begin_mut
    COMMAND indirect_cross_list_unit_insert_min_begin_mut record_contained_coalesce)
set_tests_properties(indirect_cross_list_unit_insert_min_begin_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) reset() clears every list's pending ranges instead of one list's:
# reset_drops_only_list expects another list's pending intervals to
# survive and fails once they are gone.
string(REPLACE "void reset(List list) { std::lock_guard<std::mutex> lock(mutex_); pending_.erase(list); }"
    "void reset(List list) { std::lock_guard<std::mutex> lock(mutex_); (void)list; pending_.clear(); }"
    indirect_cross_list_unit_reset_clears_all_text "${indirect_cross_list_unit_text}")
if(indirect_cross_list_unit_reset_clears_all_text STREQUAL indirect_cross_list_unit_text)
    message(FATAL_ERROR "indirect_cross_list_copy.h lost the anchor used by indirect_cross_list_unit_reset_clears_all_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_reset_clears_all/startup_stubs/indirect_cross_list_copy.h"
    "${indirect_cross_list_unit_reset_clears_all_text}")
add_executable(indirect_cross_list_unit_reset_clears_all_mut tests/indirect_cross_list_unit_check.cpp)
target_include_directories(indirect_cross_list_unit_reset_clears_all_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_reset_clears_all" src)
target_compile_features(indirect_cross_list_unit_reset_clears_all_mut PRIVATE cxx_std_17)
add_test(NAME indirect_cross_list_unit_reset_clears_all_mut
    COMMAND indirect_cross_list_unit_reset_clears_all_mut reset_drops_only_list)
set_tests_properties(indirect_cross_list_unit_reset_clears_all_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) submit() no longer merges a list's pending ranges into the
# committed set: submit_merges_pending expects covers() true and
# fails when nothing is committed.
string(REPLACE "for (const auto& range : resource.second) insert(committed_[resource.first], range);"
    "for (const auto& range : resource.second) static_cast<void>(range);"
    indirect_cross_list_unit_submit_no_merge_text "${indirect_cross_list_unit_text}")
if(indirect_cross_list_unit_submit_no_merge_text STREQUAL indirect_cross_list_unit_text)
    message(FATAL_ERROR "indirect_cross_list_copy.h lost the anchor used by indirect_cross_list_unit_submit_no_merge_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_submit_no_merge/startup_stubs/indirect_cross_list_copy.h"
    "${indirect_cross_list_unit_submit_no_merge_text}")
add_executable(indirect_cross_list_unit_submit_no_merge_mut tests/indirect_cross_list_unit_check.cpp)
target_include_directories(indirect_cross_list_unit_submit_no_merge_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_submit_no_merge" src)
target_compile_features(indirect_cross_list_unit_submit_no_merge_mut PRIVATE cxx_std_17)
add_test(NAME indirect_cross_list_unit_submit_no_merge_mut
    COMMAND indirect_cross_list_unit_submit_no_merge_mut submit_merges_pending)
set_tests_properties(indirect_cross_list_unit_submit_no_merge_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) covers() needs a range ending strictly past the query instead of
# at its end: covers_committed_only expects an exact-fit range to
# cover and fails when it does not.
string(REPLACE "if (range.begin <= offset && range.end >= offset + bytes) return true;"
    "if (range.begin <= offset && range.end > offset + bytes) return true;"
    indirect_cross_list_unit_covers_exact_end_text "${indirect_cross_list_unit_text}")
if(indirect_cross_list_unit_covers_exact_end_text STREQUAL indirect_cross_list_unit_text)
    message(FATAL_ERROR "indirect_cross_list_copy.h lost the anchor used by indirect_cross_list_unit_covers_exact_end_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_covers_exact_end/startup_stubs/indirect_cross_list_copy.h"
    "${indirect_cross_list_unit_covers_exact_end_text}")
add_executable(indirect_cross_list_unit_covers_exact_end_mut tests/indirect_cross_list_unit_check.cpp)
target_include_directories(indirect_cross_list_unit_covers_exact_end_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indirect_cross_list_unit_covers_exact_end" src)
target_compile_features(indirect_cross_list_unit_covers_exact_end_mut PRIVATE cxx_std_17)
add_test(NAME indirect_cross_list_unit_covers_exact_end_mut
    COMMAND indirect_cross_list_unit_covers_exact_end_mut covers_committed_only)
set_tests_properties(indirect_cross_list_unit_covers_exact_end_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
