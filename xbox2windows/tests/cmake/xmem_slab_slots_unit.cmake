# Portable C++17 unit, exception-safety, and mutation tests for
# x2w_xmem::SlabSlots in src/xmem_slab_slots.h (Refs #1149):
# fresh_rollover (slots_per_slab == 4096, slab_bytes, and the
# 4096 -> new slab rollover); make_false (make() returning false
# leaves the state unchanged, on an empty SlabSlots and on the
# second slab); throw_discard (a throwing Handle copy in
# take_fresh() calls discard() once and leaves slab_count,
# slots_in_use and slabs intact, on the first and second slabs);
# unwind_fresh (undoing the last slot, versus a mismatched index,
# offset or zero-slot no-op, and versus a slot from an older slab);
# release_validation (bad slab index, a tombstone slab, a
# misaligned offset, offset >= slab_bytes, an unallocated fresh
# slot, and a duplicate release); lowest_free (lowest-first reuse
# across two slabs, with counters, and the empty case);
# reclaim_tombstone (a non-trailing empty slab becomes a Handle{}
# tombstone preserving later indices, and the next acquire skips
# it); reclaim_trailing (a trailing empty slab pops, consecutive
# tombstones pop together, and fresh_used_ resets to 4096 with a
# live earlier slab or to 0 when every slab is reclaimed); and
# reclaim_free_entries (reclaim frees the reclaimed slab's free_
# entries, and slots_free holds throughout). No device is needed:
# the check is header-only against src.
add_executable(xmem_slab_slots_unit_check tests/xmem_slab_slots_unit_check.cpp)
target_include_directories(xmem_slab_slots_unit_check PRIVATE src)
target_compile_features(xmem_slab_slots_unit_check PRIVATE cxx_std_17)
foreach(xmem_slab_slots_unit_case IN ITEMS
        fresh_rollover make_false throw_discard unwind_fresh
        release_validation lowest_free reclaim_tombstone
        reclaim_trailing reclaim_free_entries)
    add_test(NAME xmem_slab_slots_unit_${xmem_slab_slots_unit_case}
        COMMAND xmem_slab_slots_unit_check ${xmem_slab_slots_unit_case})
endforeach()
add_test(NAME xmem_slab_slots_unit_all COMMAND xmem_slab_slots_unit_check)
set_tests_properties(
    xmem_slab_slots_unit_fresh_rollover
    xmem_slab_slots_unit_make_false
    xmem_slab_slots_unit_throw_discard
    xmem_slab_slots_unit_unwind_fresh
    xmem_slab_slots_unit_release_validation
    xmem_slab_slots_unit_lowest_free
    xmem_slab_slots_unit_reclaim_tombstone
    xmem_slab_slots_unit_reclaim_trailing
    xmem_slab_slots_unit_reclaim_free_entries
    xmem_slab_slots_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/xmem_slab_slots.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/xmem_slab_slots.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/xmem_slab_slots.h"
    xmem_slab_slots_unit_text)

# (a) The discard() call in take_fresh()'s catch is dropped:
# throw_discard expects the discarded count to be 1 after a
# throwing Handle copy and fails once it stays 0. The
# replacement still references discard, so the mutant compiles
# under -Werror=unused-parameter.
string(REPLACE "discard(slab);"
    "(void)discard;"
    xmem_slab_slots_unit_throw_discard_text "${xmem_slab_slots_unit_text}")
if(xmem_slab_slots_unit_throw_discard_text STREQUAL xmem_slab_slots_unit_text)
    message(FATAL_ERROR "xmem_slab_slots.h lost the anchor used by xmem_slab_slots_unit_throw_discard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_throw_discard/xmem_slab_slots.h"
    "${xmem_slab_slots_unit_throw_discard_text}")
add_executable(xmem_slab_slots_unit_throw_discard_mut tests/xmem_slab_slots_unit_check.cpp)
target_include_directories(xmem_slab_slots_unit_throw_discard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_throw_discard" src)
target_compile_features(xmem_slab_slots_unit_throw_discard_mut PRIVATE cxx_std_17)
add_test(NAME xmem_slab_slots_unit_throw_discard_mut
    COMMAND xmem_slab_slots_unit_throw_discard_mut throw_discard)
set_tests_properties(xmem_slab_slots_unit_throw_discard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The unwind_fresh() offset match is inverted: the last slot
# no longer unwinds, and a non-last slot unwinds instead.
# unwind_fresh expects the last slot to be given back and fails
# once its counters stay unchanged.
string(REPLACE "slot.offset == (fresh_used_ - 1) * slot_bytes_"
    "slot.offset != (fresh_used_ - 1) * slot_bytes_"
    xmem_slab_slots_unit_unwind_match_text "${xmem_slab_slots_unit_text}")
if(xmem_slab_slots_unit_unwind_match_text STREQUAL xmem_slab_slots_unit_text)
    message(FATAL_ERROR "xmem_slab_slots.h lost the anchor used by xmem_slab_slots_unit_unwind_match_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_unwind_match/xmem_slab_slots.h"
    "${xmem_slab_slots_unit_unwind_match_text}")
add_executable(xmem_slab_slots_unit_unwind_match_mut tests/xmem_slab_slots_unit_check.cpp)
target_include_directories(xmem_slab_slots_unit_unwind_match_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_unwind_match" src)
target_compile_features(xmem_slab_slots_unit_unwind_match_mut PRIVATE cxx_std_17)
add_test(NAME xmem_slab_slots_unit_unwind_match_mut
    COMMAND xmem_slab_slots_unit_unwind_match_mut unwind_fresh)
set_tests_properties(xmem_slab_slots_unit_unwind_match_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The duplicate-release check in release() is dropped:
# release_validation expects the second release of a slot to be
# refused with the counters unchanged and fails once it succeeds
# and decrements them again.
string(REPLACE "if (!free_.emplace(slab_index, offset).second) return false;"
    "free_.emplace(slab_index, offset);"
    xmem_slab_slots_unit_dup_release_text "${xmem_slab_slots_unit_text}")
if(xmem_slab_slots_unit_dup_release_text STREQUAL xmem_slab_slots_unit_text)
    message(FATAL_ERROR "xmem_slab_slots.h lost the anchor used by xmem_slab_slots_unit_dup_release_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_dup_release/xmem_slab_slots.h"
    "${xmem_slab_slots_unit_dup_release_text}")
add_executable(xmem_slab_slots_unit_dup_release_mut tests/xmem_slab_slots_unit_check.cpp)
target_include_directories(xmem_slab_slots_unit_dup_release_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_dup_release" src)
target_compile_features(xmem_slab_slots_unit_dup_release_mut PRIVATE cxx_std_17)
add_test(NAME xmem_slab_slots_unit_dup_release_mut
    COMMAND xmem_slab_slots_unit_dup_release_mut release_validation)
set_tests_properties(xmem_slab_slots_unit_dup_release_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The tombstone write in reclaim_empty_slabs() is dropped:
# reclaim_tombstone expects slabs()[0] to be Handle{} after a
# non-trailing reclaim and fails once it still carries handle
# 100. The replacement still references slabs_[i], so the mutant
# compiles under -Werror=unused-variable.
string(REPLACE "slabs_[i] = Handle{};"
    "(void)slabs_[i];"
    xmem_slab_slots_unit_tombstone_index_text "${xmem_slab_slots_unit_text}")
if(xmem_slab_slots_unit_tombstone_index_text STREQUAL xmem_slab_slots_unit_text)
    message(FATAL_ERROR "xmem_slab_slots.h lost the anchor used by xmem_slab_slots_unit_tombstone_index_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_tombstone_index/xmem_slab_slots.h"
    "${xmem_slab_slots_unit_tombstone_index_text}")
add_executable(xmem_slab_slots_unit_tombstone_index_mut tests/xmem_slab_slots_unit_check.cpp)
target_include_directories(xmem_slab_slots_unit_tombstone_index_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_tombstone_index" src)
target_compile_features(xmem_slab_slots_unit_tombstone_index_mut PRIVATE cxx_std_17)
add_test(NAME xmem_slab_slots_unit_tombstone_index_mut
    COMMAND xmem_slab_slots_unit_tombstone_index_mut reclaim_tombstone)
set_tests_properties(xmem_slab_slots_unit_tombstone_index_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The trailing-pop fresh_used_ reset always becomes 0:
# reclaim_trailing expects the next fresh slot after popping a
# trailing slab beside a live full slab to open a new slab, and
# fails once it reuses the live slab's offset 0 instead.
string(REPLACE "fresh_used_ = slabs_.empty() ? 0 : slots_per_slab;"
    "fresh_used_ = 0;"
    xmem_slab_slots_unit_trailing_pop_reset_text "${xmem_slab_slots_unit_text}")
if(xmem_slab_slots_unit_trailing_pop_reset_text STREQUAL xmem_slab_slots_unit_text)
    message(FATAL_ERROR "xmem_slab_slots.h lost the anchor used by xmem_slab_slots_unit_trailing_pop_reset_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_trailing_pop_reset/xmem_slab_slots.h"
    "${xmem_slab_slots_unit_trailing_pop_reset_text}")
add_executable(xmem_slab_slots_unit_trailing_pop_reset_mut tests/xmem_slab_slots_unit_check.cpp)
target_include_directories(xmem_slab_slots_unit_trailing_pop_reset_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_trailing_pop_reset" src)
target_compile_features(xmem_slab_slots_unit_trailing_pop_reset_mut PRIVATE cxx_std_17)
add_test(NAME xmem_slab_slots_unit_trailing_pop_reset_mut
    COMMAND xmem_slab_slots_unit_trailing_pop_reset_mut reclaim_trailing)
set_tests_properties(xmem_slab_slots_unit_trailing_pop_reset_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) The free_ erase loop in reclaim_empty_slabs() is dropped:
# reclaim_free_entries expects the lowest free slot after
# reclaiming slab 0 to be slab 1's offset 0 and fails once it
# still returns slab 0's offset 0. The replacement still
# references it, so the mutant compiles under
# -Werror=unused-variable.
string(REPLACE "while (it != free_.end() && it->first == i) it = free_.erase(it);"
    "(void)it;"
    xmem_slab_slots_unit_reclaim_free_erase_text "${xmem_slab_slots_unit_text}")
if(xmem_slab_slots_unit_reclaim_free_erase_text STREQUAL xmem_slab_slots_unit_text)
    message(FATAL_ERROR "xmem_slab_slots.h lost the anchor used by xmem_slab_slots_unit_reclaim_free_erase_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_reclaim_free_erase/xmem_slab_slots.h"
    "${xmem_slab_slots_unit_reclaim_free_erase_text}")
add_executable(xmem_slab_slots_unit_reclaim_free_erase_mut tests/xmem_slab_slots_unit_check.cpp)
target_include_directories(xmem_slab_slots_unit_reclaim_free_erase_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_slab_slots_unit_reclaim_free_erase" src)
target_compile_features(xmem_slab_slots_unit_reclaim_free_erase_mut PRIVATE cxx_std_17)
add_test(NAME xmem_slab_slots_unit_reclaim_free_erase_mut
    COMMAND xmem_slab_slots_unit_reclaim_free_erase_mut reclaim_free_entries)
set_tests_properties(xmem_slab_slots_unit_reclaim_free_erase_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
