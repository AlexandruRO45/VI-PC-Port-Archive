# Portable C++17 unit, boundary, exception-safety, and mutation tests for
# x2w_startup::AddressIndex, address_span_touches, and store_indexed
# (src/startup_stubs/resource_address_index.h, Refs #1149): the span-touch
# predicate (a null base never touches, unknown-size resources touch only
# at their base, and the exact span-end edges on both sides), insert and
# erase (duplicate no-ops, extent upgrades across the 64 KiB group
# boundary in both directions, same-group extent replacement, and exact
# (base, key) erasure leaving other pairs intact), for_each_reaching (the
# forward [from, to) edges, entries before from spanning from, entries
# ending exactly at from, the backward scan finding an older larger
# entry behind a shorter one in both the small and the large group, the
# max_extent cutoff, the UINT64_MAX overflow clamp, early stop, and
# several keys at one base), and store_indexed (base 0 writes the record
# without indexing, and a throwing record insert rolls the index back
# for a new key while leaving a known key indexed). No device is needed:
# the check is header-only against src.
add_executable(resource_address_index_unit_check tests/resource_address_index_unit_check.cpp)
target_include_directories(resource_address_index_unit_check PRIVATE src)
target_compile_features(resource_address_index_unit_check PRIVATE cxx_std_17)
foreach(resource_address_index_unit_case IN ITEMS
        touches_null_base_rejected touches_unknown_size_zero_bytes
        touches_span_end_edges touches_inside_before_after
        insert_duplicate_noop insert_upgrade_across_bucket_boundary
        insert_replace_same_group_extent erase_exact_pair
        erase_missing_noop reaching_forward_range_edges
        reaching_entry_before_from_spanning
        reaching_backward_over_shorter_to_older_larger_small_group
        reaching_backward_over_shorter_to_older_larger_large_group
        reaching_max_extent_cutoff reaching_overflow_span_clamps
        reaching_early_stop reaching_multiple_keys_same_base
        reaching_empty_index store_indexed_base_zero_not_indexed
        store_indexed_success_and_replace
        store_indexed_throw_new_key_rolls_back
        store_indexed_throw_known_key_keeps_index
        store_indexed_throw_base_zero_records_unchanged)
    add_test(NAME resource_address_index_unit_${resource_address_index_unit_case}
        COMMAND resource_address_index_unit_check ${resource_address_index_unit_case})
endforeach()
add_test(NAME resource_address_index_unit_all COMMAND resource_address_index_unit_check)
set_tests_properties(
    resource_address_index_unit_touches_null_base_rejected
    resource_address_index_unit_touches_unknown_size_zero_bytes
    resource_address_index_unit_touches_span_end_edges
    resource_address_index_unit_touches_inside_before_after
    resource_address_index_unit_insert_duplicate_noop
    resource_address_index_unit_insert_upgrade_across_bucket_boundary
    resource_address_index_unit_insert_replace_same_group_extent
    resource_address_index_unit_erase_exact_pair
    resource_address_index_unit_erase_missing_noop
    resource_address_index_unit_reaching_forward_range_edges
    resource_address_index_unit_reaching_entry_before_from_spanning
    resource_address_index_unit_reaching_backward_over_shorter_to_older_larger_small_group
    resource_address_index_unit_reaching_backward_over_shorter_to_older_larger_large_group
    resource_address_index_unit_reaching_max_extent_cutoff
    resource_address_index_unit_reaching_overflow_span_clamps
    resource_address_index_unit_reaching_early_stop
    resource_address_index_unit_reaching_multiple_keys_same_base
    resource_address_index_unit_reaching_empty_index
    resource_address_index_unit_store_indexed_base_zero_not_indexed
    resource_address_index_unit_store_indexed_success_and_replace
    resource_address_index_unit_store_indexed_throw_new_key_rolls_back
    resource_address_index_unit_store_indexed_throw_known_key_keeps_index
    resource_address_index_unit_store_indexed_throw_base_zero_records_unchanged
    resource_address_index_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/resource_address_index.h with one guard dropped,
# and runs the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/resource_address_index.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/resource_address_index.h"
    resource_address_index_unit_text)

# (a) A null base touches again: touches_null_base_rejected expects no
# touch and fails once base 0 is accepted.
string(REPLACE "return base &&" "return true &&"
    resource_address_index_unit_null_base_text "${resource_address_index_unit_text}")
if(resource_address_index_unit_null_base_text STREQUAL resource_address_index_unit_text)
    message(FATAL_ERROR "resource_address_index.h lost the anchor used by resource_address_index_unit_null_base_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_null_base/startup_stubs/resource_address_index.h"
    "${resource_address_index_unit_null_base_text}")
add_executable(resource_address_index_unit_null_base_mut tests/resource_address_index_unit_check.cpp)
target_include_directories(resource_address_index_unit_null_base_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_null_base" src)
target_compile_features(resource_address_index_unit_null_base_mut PRIVATE cxx_std_17)
add_test(NAME resource_address_index_unit_null_base_mut
    COMMAND resource_address_index_unit_null_base_mut touches_null_base_rejected)
set_tests_properties(resource_address_index_unit_null_base_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The span end is inclusive: touches_span_end_edges expects
# address + span == base to miss and fails once it touches.
string(REPLACE "base - address < span" "base - address <= span"
    resource_address_index_unit_span_end_text "${resource_address_index_unit_text}")
if(resource_address_index_unit_span_end_text STREQUAL resource_address_index_unit_text)
    message(FATAL_ERROR "resource_address_index.h lost the anchor used by resource_address_index_unit_span_end_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_span_end/startup_stubs/resource_address_index.h"
    "${resource_address_index_unit_span_end_text}")
add_executable(resource_address_index_unit_span_end_mut tests/resource_address_index_unit_check.cpp)
target_include_directories(resource_address_index_unit_span_end_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_span_end" src)
target_compile_features(resource_address_index_unit_span_end_mut PRIVATE cxx_std_17)
add_test(NAME resource_address_index_unit_span_end_mut
    COMMAND resource_address_index_unit_span_end_mut touches_span_end_edges)
set_tests_properties(resource_address_index_unit_span_end_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) max_extent keeps only the latest insert's extent: the backward
# scan stops at the shorter, newer entry, so
# reaching_backward_over_shorter_to_older_larger_small_group expects
# the older larger entry and fails without it.
string(REPLACE "group.max_extent = (std::max)(group.max_extent, extent);"
    "group.max_extent = extent;"
    resource_address_index_unit_max_extent_text "${resource_address_index_unit_text}")
if(resource_address_index_unit_max_extent_text STREQUAL resource_address_index_unit_text)
    message(FATAL_ERROR "resource_address_index.h lost the anchor used by resource_address_index_unit_max_extent_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_max_extent/startup_stubs/resource_address_index.h"
    "${resource_address_index_unit_max_extent_text}")
add_executable(resource_address_index_unit_max_extent_mut tests/resource_address_index_unit_check.cpp)
target_include_directories(resource_address_index_unit_max_extent_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_max_extent" src)
target_compile_features(resource_address_index_unit_max_extent_mut PRIVATE cxx_std_17)
add_test(NAME resource_address_index_unit_max_extent_mut
    COMMAND resource_address_index_unit_max_extent_mut reaching_backward_over_shorter_to_older_larger_small_group)
set_tests_properties(resource_address_index_unit_max_extent_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The backward scan no longer checks the entry's own extent: an
# entry ending exactly at from is returned, so
# reaching_entry_before_from_spanning expects no visit and fails.
string(REPLACE "if (from - it->first < it->second.extent && f(it->second.key)) return;"
    "if (f(it->second.key)) return;"
    resource_address_index_unit_backward_extent_text "${resource_address_index_unit_text}")
if(resource_address_index_unit_backward_extent_text STREQUAL resource_address_index_unit_text)
    message(FATAL_ERROR "resource_address_index.h lost the anchor used by resource_address_index_unit_backward_extent_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_backward_extent/startup_stubs/resource_address_index.h"
    "${resource_address_index_unit_backward_extent_text}")
add_executable(resource_address_index_unit_backward_extent_mut tests/resource_address_index_unit_check.cpp)
target_include_directories(resource_address_index_unit_backward_extent_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_backward_extent" src)
target_compile_features(resource_address_index_unit_backward_extent_mut PRIVATE cxx_std_17)
add_test(NAME resource_address_index_unit_backward_extent_mut
    COMMAND resource_address_index_unit_backward_extent_mut reaching_entry_before_from_spanning)
set_tests_properties(resource_address_index_unit_backward_extent_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The overflow clamp is gone: from + span wraps instead of stopping
# at UINT64_MAX, so reaching_overflow_span_clamps expects the top
# entries and fails once the wrapped end misses them.
string(REPLACE "span > (std::numeric_limits<std::uint64_t>::max)() - from"
    "span > (std::numeric_limits<std::uint64_t>::max)()"
    resource_address_index_unit_overflow_clamp_text "${resource_address_index_unit_text}")
if(resource_address_index_unit_overflow_clamp_text STREQUAL resource_address_index_unit_text)
    message(FATAL_ERROR "resource_address_index.h lost the anchor used by resource_address_index_unit_overflow_clamp_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_overflow_clamp/startup_stubs/resource_address_index.h"
    "${resource_address_index_unit_overflow_clamp_text}")
add_executable(resource_address_index_unit_overflow_clamp_mut tests/resource_address_index_unit_check.cpp)
target_include_directories(resource_address_index_unit_overflow_clamp_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_overflow_clamp" src)
target_compile_features(resource_address_index_unit_overflow_clamp_mut PRIVATE cxx_std_17)
add_test(NAME resource_address_index_unit_overflow_clamp_mut
    COMMAND resource_address_index_unit_overflow_clamp_mut reaching_overflow_span_clamps)
set_tests_properties(resource_address_index_unit_overflow_clamp_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The rollback erases the index entry only for a known key, so a
# failed insert of a new key leaves it indexed:
# store_indexed_throw_new_key_rolls_back expects the key to be gone
# and fails once it stays.
string(REPLACE "if (base && !known) index.erase(base, key);"
    "if (base && known) index.erase(base, key);"
    resource_address_index_unit_rollback_text "${resource_address_index_unit_text}")
if(resource_address_index_unit_rollback_text STREQUAL resource_address_index_unit_text)
    message(FATAL_ERROR "resource_address_index.h lost the anchor used by resource_address_index_unit_rollback_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_rollback/startup_stubs/resource_address_index.h"
    "${resource_address_index_unit_rollback_text}")
add_executable(resource_address_index_unit_rollback_mut tests/resource_address_index_unit_check.cpp)
target_include_directories(resource_address_index_unit_rollback_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/resource_address_index_unit_rollback" src)
target_compile_features(resource_address_index_unit_rollback_mut PRIVATE cxx_std_17)
add_test(NAME resource_address_index_unit_rollback_mut
    COMMAND resource_address_index_unit_rollback_mut store_indexed_throw_new_key_rolls_back)
set_tests_properties(resource_address_index_unit_rollback_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
