# Portable C++17 unit, boundary, and mutation tests for the
# upload reservation queues, recycling, snapshot pools, and
# totals in src/startup_stubs/upload_reservation.h (Refs #1149):
# UploadQueue (the sticky UINT64_MAX unsignalled bit, completed()
# with target 0 / UINT64_MAX / a UINT64_MAX fence, and < vs ==
# vs >); UploadRingChunk::hold() (a duplicate hold counts once)
# and discard_upload_chunks() (clears the mask and decrements
# both pools, indices 32..39); release_upload_chunks_at_submit()
# + resubmitted_upload_chunks() (the intact vs recycled split,
# including the 31 / 39 boundary); SnapshotPoolTotals
# (note_reserved() used - recycled + rounded and the high water,
# note_refusal() skipping invalid_size and stopping at eight
# logged refusals while counting all, and report()); and
# reserve_upload_chunk() (exact capacity, overflow-safe
# subtraction), reuse_upload_chunk() (blocks on recordings or
# an incomplete queue, bumps the generation, increments
# totals->reservations once), and
# reserve_existing_upload_chunk() (prefers an unused tail
# anywhere before recycling, then recycles the first completed
# chunk). No device is needed: the check is header-only
# against src, with a pure in-memory fake fence.
add_executable(upload_reservation_unit_check tests/upload_reservation_unit_check.cpp)
target_include_directories(upload_reservation_unit_check PRIVATE src)
target_compile_features(upload_reservation_unit_check PRIVATE cxx_std_17)
foreach(upload_reservation_unit_case IN ITEMS
        queue_unsignaled_sticky queue_completed_zero_null_fence
        queue_completed_max_target queue_completed_bounds
        queue_signaled_value_and_mask
        hold_duplicate_no_double_count discard_clears_both_pools
        release_and_resubmit_split release_snapshot_boundary
        totals_note_reserved totals_note_refusal_budget totals_report
        reserve_exact_capacity reserve_overflow_safe
        reuse_blocks_on_recordings reuse_blocks_on_incomplete_queue
        reuse_success_bumps_generation
        reserve_existing_prefers_tail
        reserve_existing_recycles_first_completed
        reserve_existing_refuses_when_blocked
        snapshot_pool_numbering)
    add_test(NAME upload_reservation_unit_${upload_reservation_unit_case}
        COMMAND upload_reservation_unit_check ${upload_reservation_unit_case})
endforeach()
add_test(NAME upload_reservation_unit_all COMMAND upload_reservation_unit_check)
set_tests_properties(
    upload_reservation_unit_queue_unsignaled_sticky
    upload_reservation_unit_queue_completed_zero_null_fence
    upload_reservation_unit_queue_completed_max_target
    upload_reservation_unit_queue_completed_bounds
    upload_reservation_unit_queue_signaled_value_and_mask
    upload_reservation_unit_hold_duplicate_no_double_count
    upload_reservation_unit_discard_clears_both_pools
    upload_reservation_unit_release_and_resubmit_split
    upload_reservation_unit_release_snapshot_boundary
    upload_reservation_unit_totals_note_reserved
    upload_reservation_unit_totals_note_refusal_budget
    upload_reservation_unit_totals_report
    upload_reservation_unit_reserve_exact_capacity
    upload_reservation_unit_reserve_overflow_safe
    upload_reservation_unit_reuse_blocks_on_recordings
    upload_reservation_unit_reuse_blocks_on_incomplete_queue
    upload_reservation_unit_reuse_success_bumps_generation
    upload_reservation_unit_reserve_existing_prefers_tail
    upload_reservation_unit_reserve_existing_recycles_first_completed
    upload_reservation_unit_reserve_existing_refuses_when_blocked
    upload_reservation_unit_snapshot_pool_numbering
    upload_reservation_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/upload_reservation.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/upload_reservation.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/upload_reservation.h"
    upload_reservation_unit_text)

# (a) An unsignalled submit is not sticky: a later signalled
# submit overwrites UINT64_MAX with the queue value, so
# queue_unsignaled_sticky expects the chunk to stay incomplete
# and fails once it completes at the signalled fence value.
string(REPLACE "if ((chunks & 1) && last_use[i] != UINT64_MAX)"
    "if (chunks & 1)"
    upload_reservation_unit_unsignaled_sticky_text "${upload_reservation_unit_text}")
if(upload_reservation_unit_unsignaled_sticky_text STREQUAL upload_reservation_unit_text)
    message(FATAL_ERROR "upload_reservation.h lost the anchor used by upload_reservation_unit_unsignaled_sticky_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_unsignaled_sticky/startup_stubs/upload_reservation.h"
    "${upload_reservation_unit_unsignaled_sticky_text}")
add_executable(upload_reservation_unit_unsignaled_sticky_mut tests/upload_reservation_unit_check.cpp)
target_include_directories(upload_reservation_unit_unsignaled_sticky_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_unsignaled_sticky" src)
target_compile_features(upload_reservation_unit_unsignaled_sticky_mut PRIVATE cxx_std_17)
add_test(NAME upload_reservation_unit_unsignaled_sticky_mut
    COMMAND upload_reservation_unit_unsignaled_sticky_mut queue_unsignaled_sticky)
set_tests_properties(upload_reservation_unit_unsignaled_sticky_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) A fence of UINT64_MAX counts as completion (device removal
# is not completion): queue_completed_bounds expects a fence of
# UINT64_MAX to stay incomplete at target 5 and fails once it
# completes.
string(REPLACE "return completed != UINT64_MAX && completed >= target;"
    "return completed >= target;"
    upload_reservation_unit_fence_max_complete_text "${upload_reservation_unit_text}")
if(upload_reservation_unit_fence_max_complete_text STREQUAL upload_reservation_unit_text)
    message(FATAL_ERROR "upload_reservation.h lost the anchor used by upload_reservation_unit_fence_max_complete_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_fence_max_complete/startup_stubs/upload_reservation.h"
    "${upload_reservation_unit_fence_max_complete_text}")
add_executable(upload_reservation_unit_fence_max_complete_mut tests/upload_reservation_unit_check.cpp)
target_include_directories(upload_reservation_unit_fence_max_complete_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_fence_max_complete" src)
target_compile_features(upload_reservation_unit_fence_max_complete_mut PRIVATE cxx_std_17)
add_test(NAME upload_reservation_unit_fence_max_complete_mut
    COMMAND upload_reservation_unit_fence_max_complete_mut queue_completed_bounds)
set_tests_properties(upload_reservation_unit_fence_max_complete_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The resubmit split is inverted: chunks whose generation
# changed are reported intact and unchanged ones recycled, so
# release_and_resubmit_split expects chunk 1 intact and chunk 0
# recycled and fails once the two are swapped.
string(REPLACE "(upload_chunk_at(i, chunks, snapshot_chunks).generation == released.generation[i] ? intact : recycled) |= bit;"
    "(upload_chunk_at(i, chunks, snapshot_chunks).generation != released.generation[i] ? intact : recycled) |= bit;"
    upload_reservation_unit_resubmit_gen_check_text "${upload_reservation_unit_text}")
if(upload_reservation_unit_resubmit_gen_check_text STREQUAL upload_reservation_unit_text)
    message(FATAL_ERROR "upload_reservation.h lost the anchor used by upload_reservation_unit_resubmit_gen_check_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_resubmit_gen_check/startup_stubs/upload_reservation.h"
    "${upload_reservation_unit_resubmit_gen_check_text}")
add_executable(upload_reservation_unit_resubmit_gen_check_mut tests/upload_reservation_unit_check.cpp)
target_include_directories(upload_reservation_unit_resubmit_gen_check_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_resubmit_gen_check" src)
target_compile_features(upload_reservation_unit_resubmit_gen_check_mut PRIVATE cxx_std_17)
add_test(NAME upload_reservation_unit_resubmit_gen_check_mut
    COMMAND upload_reservation_unit_resubmit_gen_check_mut release_and_resubmit_split)
set_tests_properties(upload_reservation_unit_resubmit_gen_check_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The refusal log budget is nine instead of eight:
# totals_note_refusal_budget expects the ninth capacity refusal
# not to log and fails once it does.
string(REPLACE "if (reason == SnapshotRefusal::invalid_size || logged_refusals == 8) return false;"
    "if (reason == SnapshotRefusal::invalid_size || logged_refusals == 9) return false;"
    upload_reservation_unit_refusal_log_budget_text "${upload_reservation_unit_text}")
if(upload_reservation_unit_refusal_log_budget_text STREQUAL upload_reservation_unit_text)
    message(FATAL_ERROR "upload_reservation.h lost the anchor used by upload_reservation_unit_refusal_log_budget_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_refusal_log_budget/startup_stubs/upload_reservation.h"
    "${upload_reservation_unit_refusal_log_budget_text}")
add_executable(upload_reservation_unit_refusal_log_budget_mut tests/upload_reservation_unit_check.cpp)
target_include_directories(upload_reservation_unit_refusal_log_budget_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_refusal_log_budget" src)
target_compile_features(upload_reservation_unit_refusal_log_budget_mut PRIVATE cxx_std_17)
add_test(NAME upload_reservation_unit_refusal_log_budget_mut
    COMMAND upload_reservation_unit_refusal_log_budget_mut totals_note_refusal_budget)
set_tests_properties(upload_reservation_unit_refusal_log_budget_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) reuse_upload_chunk() drops its recordings guard: a held
# chunk is recycled while a recording can still submit it, so
# reuse_blocks_on_recordings expects a chunk with recordings 1
# to block and fails once it is reused.
string(REPLACE "if (rounded > chunk.capacity || chunk.recordings) return {};"
    "if (rounded > chunk.capacity) return {};"
    upload_reservation_unit_reuse_rec_guard_text "${upload_reservation_unit_text}")
if(upload_reservation_unit_reuse_rec_guard_text STREQUAL upload_reservation_unit_text)
    message(FATAL_ERROR "upload_reservation.h lost the anchor used by upload_reservation_unit_reuse_rec_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_reuse_rec_guard/startup_stubs/upload_reservation.h"
    "${upload_reservation_unit_reuse_rec_guard_text}")
add_executable(upload_reservation_unit_reuse_rec_guard_mut tests/upload_reservation_unit_check.cpp)
target_include_directories(upload_reservation_unit_reuse_rec_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_reuse_rec_guard" src)
target_compile_features(upload_reservation_unit_reuse_rec_guard_mut PRIVATE cxx_std_17)
add_test(NAME upload_reservation_unit_reuse_rec_guard_mut
    COMMAND upload_reservation_unit_reuse_rec_guard_mut reuse_blocks_on_recordings)
set_tests_properties(upload_reservation_unit_reuse_rec_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) reuse_upload_chunk() counts the reservation twice: it
# passes totals into reserve_upload_chunk() as well as noting
# the recycled reservation itself, so reuse_success_bumps_generation
# expects totals->reservations to rise by exactly one (1 -> 2)
# and fails once it rises by two (1 -> 3), with used and reserved
# bytes inflated by the second note.
string(REPLACE "return reserve_upload_chunk(chunk, rounded);"
    "return reserve_upload_chunk(chunk, rounded, totals);"
    upload_reservation_unit_reuse_double_count_text "${upload_reservation_unit_text}")
if(upload_reservation_unit_reuse_double_count_text STREQUAL upload_reservation_unit_text)
    message(FATAL_ERROR "upload_reservation.h lost the anchor used by upload_reservation_unit_reuse_double_count_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_reuse_double_count/startup_stubs/upload_reservation.h"
    "${upload_reservation_unit_reuse_double_count_text}")
add_executable(upload_reservation_unit_reuse_double_count_mut tests/upload_reservation_unit_check.cpp)
target_include_directories(upload_reservation_unit_reuse_double_count_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/upload_reservation_unit_reuse_double_count" src)
target_compile_features(upload_reservation_unit_reuse_double_count_mut PRIVATE cxx_std_17)
add_test(NAME upload_reservation_unit_reuse_double_count_mut
    COMMAND upload_reservation_unit_reuse_double_count_mut reuse_success_bumps_generation)
set_tests_properties(upload_reservation_unit_reuse_double_count_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
