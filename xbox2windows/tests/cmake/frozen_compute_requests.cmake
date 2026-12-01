# Portable C++17 unit, boundary, concurrency, and mutation tests for
# x2w::FrozenComputeRequests (src/frozen_compute_requests.h, Refs
# #1149): enabled() for zero byte/entry budgets and the defaults,
# the exact byte budget (a request charging exactly max_bytes fits,
# one byte over is refused without evicting), FIFO entry eviction
# and single/multi-entry byte eviction, a duplicate key returning
# before eviction (under entry and byte pressure) versus re-insert
# after take(), caller-mutation isolation and stats() accounting
# (hits, misses, evicted, bytes, entries), take() restoring byte
# headroom, wave32 detection from state block A byte 18 (set, clear,
# bit variants, and short blocks), and multi-threaded contention
# (distinct keys, same-key puts, same-key takes). No device is
# needed: the check links only tests/frozen_compute_requests_check.cpp
# and src/shader_compute_request.cpp against src.
add_executable(frozen_compute_requests_check tests/frozen_compute_requests_check.cpp src/shader_compute_request.cpp)
target_include_directories(frozen_compute_requests_check PRIVATE src)
target_compile_features(frozen_compute_requests_check PRIVATE cxx_std_17)
foreach(frozen_compute_requests_case IN ITEMS
        enabled_defaults exact_byte_fit byte_over_by_one_refused
        oversized_no_evict fifo_entry_eviction byte_eviction_single
        byte_eviction_multi duplicate_before_eviction_entries
        duplicate_before_eviction_bytes duplicate_after_take_reinsert
        caller_mutation_isolation stats_accounting
        take_restores_headroom wave32_set wave32_clear
        wave32_bit_variants wave32_short_sa concurrency_distinct
        concurrency_same_key_put concurrency_same_key_take)
    add_test(NAME frozen_compute_requests_${frozen_compute_requests_case}
        COMMAND frozen_compute_requests_check ${frozen_compute_requests_case})
endforeach()
add_test(NAME frozen_compute_requests_all COMMAND frozen_compute_requests_check)
set_tests_properties(
    frozen_compute_requests_enabled_defaults
    frozen_compute_requests_exact_byte_fit
    frozen_compute_requests_byte_over_by_one_refused
    frozen_compute_requests_oversized_no_evict
    frozen_compute_requests_fifo_entry_eviction
    frozen_compute_requests_byte_eviction_single
    frozen_compute_requests_byte_eviction_multi
    frozen_compute_requests_duplicate_before_eviction_entries
    frozen_compute_requests_duplicate_before_eviction_bytes
    frozen_compute_requests_duplicate_after_take_reinsert
    frozen_compute_requests_caller_mutation_isolation
    frozen_compute_requests_stats_accounting
    frozen_compute_requests_take_restores_headroom
    frozen_compute_requests_wave32_set frozen_compute_requests_wave32_clear
    frozen_compute_requests_wave32_bit_variants
    frozen_compute_requests_wave32_short_sa
    frozen_compute_requests_concurrency_distinct
    frozen_compute_requests_concurrency_same_key_put
    frozen_compute_requests_concurrency_same_key_take
    frozen_compute_requests_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/frozen_compute_requests.h with one guard changed, and runs
# the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/frozen_compute_requests.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/frozen_compute_requests.h" frozen_compute_requests_text)

# (a) enabled() ignores the byte budget: a pool with max_bytes 0
# reports enabled, so enabled_defaults fails.
string(REPLACE "return max_entries_ && max_bytes_;" "return max_entries_;"
    frozen_compute_requests_enabled_bytes_text "${frozen_compute_requests_text}")
if(frozen_compute_requests_enabled_bytes_text STREQUAL frozen_compute_requests_text)
    message(FATAL_ERROR "frozen_compute_requests.h lost the anchor used by frozen_compute_requests_enabled_bytes_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_enabled_bytes/frozen_compute_requests.h"
    "${frozen_compute_requests_enabled_bytes_text}")
add_executable(frozen_compute_requests_enabled_bytes_mut tests/frozen_compute_requests_check.cpp src/shader_compute_request.cpp)
target_include_directories(frozen_compute_requests_enabled_bytes_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_enabled_bytes")
target_include_directories(frozen_compute_requests_enabled_bytes_mut PRIVATE src)
target_compile_features(frozen_compute_requests_enabled_bytes_mut PRIVATE cxx_std_17)
add_test(NAME frozen_compute_requests_enabled_bytes_mut
    COMMAND frozen_compute_requests_enabled_bytes_mut enabled_defaults)
set_tests_properties(frozen_compute_requests_enabled_bytes_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) Byte eviction compares against the whole budget instead of the
# remaining headroom, so a put never evicts for bytes:
# byte_eviction_single keeps all three requests and fails.
string(REPLACE "while (requests_.size() >= max_entries_ || bytes_ > max_bytes_ - bytes) {"
    "while (requests_.size() >= max_entries_ || bytes_ > max_bytes_) {"
    frozen_compute_requests_byte_guard_text "${frozen_compute_requests_text}")
if(frozen_compute_requests_byte_guard_text STREQUAL frozen_compute_requests_text)
    message(FATAL_ERROR "frozen_compute_requests.h lost the anchor used by frozen_compute_requests_byte_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_byte_guard/frozen_compute_requests.h"
    "${frozen_compute_requests_byte_guard_text}")
add_executable(frozen_compute_requests_byte_guard_mut tests/frozen_compute_requests_check.cpp src/shader_compute_request.cpp)
target_include_directories(frozen_compute_requests_byte_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_byte_guard")
target_include_directories(frozen_compute_requests_byte_guard_mut PRIVATE src)
target_compile_features(frozen_compute_requests_byte_guard_mut PRIVATE cxx_std_17)
add_test(NAME frozen_compute_requests_byte_guard_mut
    COMMAND frozen_compute_requests_byte_guard_mut byte_eviction_single)
set_tests_properties(frozen_compute_requests_byte_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The duplicate-key early return is dropped: a duplicate put
# under entry pressure evicts the oldest request instead of leaving
# the pool alone, so duplicate_before_eviction_entries fails.
string(REPLACE "if (index_.count(request.key)) return;" "if (false) return;"
    frozen_compute_requests_duplicate_text "${frozen_compute_requests_text}")
if(frozen_compute_requests_duplicate_text STREQUAL frozen_compute_requests_text)
    message(FATAL_ERROR "frozen_compute_requests.h lost the anchor used by frozen_compute_requests_duplicate_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_duplicate/frozen_compute_requests.h"
    "${frozen_compute_requests_duplicate_text}")
add_executable(frozen_compute_requests_duplicate_mut tests/frozen_compute_requests_check.cpp src/shader_compute_request.cpp)
target_include_directories(frozen_compute_requests_duplicate_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_duplicate")
target_include_directories(frozen_compute_requests_duplicate_mut PRIVATE src)
target_compile_features(frozen_compute_requests_duplicate_mut PRIVATE cxx_std_17)
add_test(NAME frozen_compute_requests_duplicate_mut
    COMMAND frozen_compute_requests_duplicate_mut duplicate_before_eviction_entries)
set_tests_properties(frozen_compute_requests_duplicate_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Evictions are no longer counted: stats_accounting expects one
# eviction and fails on zero.
string(REPLACE "++evicted_;" "evicted_ += 0;"
    frozen_compute_requests_evicted_counter_text "${frozen_compute_requests_text}")
if(frozen_compute_requests_evicted_counter_text STREQUAL frozen_compute_requests_text)
    message(FATAL_ERROR "frozen_compute_requests.h lost the anchor used by frozen_compute_requests_evicted_counter_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_evicted_counter/frozen_compute_requests.h"
    "${frozen_compute_requests_evicted_counter_text}")
add_executable(frozen_compute_requests_evicted_counter_mut tests/frozen_compute_requests_check.cpp src/shader_compute_request.cpp)
target_include_directories(frozen_compute_requests_evicted_counter_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_evicted_counter")
target_include_directories(frozen_compute_requests_evicted_counter_mut PRIVATE src)
target_compile_features(frozen_compute_requests_evicted_counter_mut PRIVATE cxx_std_17)
add_test(NAME frozen_compute_requests_evicted_counter_mut
    COMMAND frozen_compute_requests_evicted_counter_mut stats_accounting)
set_tests_properties(frozen_compute_requests_evicted_counter_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) put() forces wave32 instead of reading state block A: a wave64
# request is stored as wave32, so wave32_clear fails.
string(REPLACE "request.wave32 = compute_request_wave32(request.sa);" "request.wave32 = true;"
    frozen_compute_requests_wave32_assign_text "${frozen_compute_requests_text}")
if(frozen_compute_requests_wave32_assign_text STREQUAL frozen_compute_requests_text)
    message(FATAL_ERROR "frozen_compute_requests.h lost the anchor used by frozen_compute_requests_wave32_assign_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_wave32_assign/frozen_compute_requests.h"
    "${frozen_compute_requests_wave32_assign_text}")
add_executable(frozen_compute_requests_wave32_assign_mut tests/frozen_compute_requests_check.cpp src/shader_compute_request.cpp)
target_include_directories(frozen_compute_requests_wave32_assign_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_wave32_assign")
target_include_directories(frozen_compute_requests_wave32_assign_mut PRIVATE src)
target_compile_features(frozen_compute_requests_wave32_assign_mut PRIVATE cxx_std_17)
add_test(NAME frozen_compute_requests_wave32_assign_mut
    COMMAND frozen_compute_requests_wave32_assign_mut wave32_clear)
set_tests_properties(frozen_compute_requests_wave32_assign_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) take() no longer returns the taken bytes to the budget: after a
# take, the next put evicts instead of fitting, so
# take_restores_headroom fails.
string(REPLACE "bytes_ -= size(*node);" "bytes_ -= 0;"
    frozen_compute_requests_take_bytes_text "${frozen_compute_requests_text}")
if(frozen_compute_requests_take_bytes_text STREQUAL frozen_compute_requests_text)
    message(FATAL_ERROR "frozen_compute_requests.h lost the anchor used by frozen_compute_requests_take_bytes_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_take_bytes/frozen_compute_requests.h"
    "${frozen_compute_requests_take_bytes_text}")
add_executable(frozen_compute_requests_take_bytes_mut tests/frozen_compute_requests_check.cpp src/shader_compute_request.cpp)
target_include_directories(frozen_compute_requests_take_bytes_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/frozen_compute_requests_take_bytes")
target_include_directories(frozen_compute_requests_take_bytes_mut PRIVATE src)
target_compile_features(frozen_compute_requests_take_bytes_mut PRIVATE cxx_std_17)
add_test(NAME frozen_compute_requests_take_bytes_mut
    COMMAND frozen_compute_requests_take_bytes_mut take_restores_headroom)
set_tests_properties(frozen_compute_requests_take_bytes_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
