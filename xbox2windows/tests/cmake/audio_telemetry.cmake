# Portable C++17 unit, boundary, thread-saturation, and mutation tests
# for x2w_audio (src/startup_stubs/audio_telemetry.h, Refs #1149):
# saturating_add (a zero amount on zero and on UINT64_MAX, the default
# amount of 1, an exact fit at UINT64_MAX, an overflow by one that must
# clamp instead of wrapping, adding UINT64_MAX to a non-zero counter,
# and multi-threaded concurrent increments, both an exact sum and
# saturation near UINT64_MAX), OpusCounters and snapshot (zero
# initialization of all eleven fields, and eleven distinct prime
# values read back field by field without swaps), saturating_total
# (in-place mutation with a matching return value, an exact fit, and
# an overflow by one that must clamp), and refused_total (sums only
# the eight refused_* fields, single-field isolation for each of
# them, their sum, and cross-field overflow clamping at UINT64_MAX).
# No device is needed: the check is header-only against src.
add_executable(audio_telemetry_check tests/audio_telemetry_check.cpp)
target_include_directories(audio_telemetry_check PRIVATE src)
target_compile_features(audio_telemetry_check PRIVATE cxx_std_17)
foreach(audio_telemetry_case IN ITEMS
        saturating_add_zero_amount_zero saturating_add_zero_amount_max
        saturating_add_default_one saturating_add_exact_fit
        saturating_add_overflow_by_one saturating_add_max_to_nonzero
        saturating_add_concurrent_exact saturating_add_concurrent_saturation
        snapshot_zero_init snapshot_distinct_primes saturating_total_basic
        saturating_total_exact_fit saturating_total_overflow_by_one
        refused_total_ignores_non_refused refused_total_single_header
        refused_total_single_short_command
        refused_total_single_unknown_handle refused_total_single_queue_full
        refused_total_single_invalid_argument refused_total_single_opus_error
        refused_total_single_capacity refused_total_single_out_of_memory
        refused_total_sum_all_refused refused_total_cross_field_overflow)
    add_test(NAME audio_telemetry_${audio_telemetry_case}
        COMMAND audio_telemetry_check ${audio_telemetry_case})
endforeach()
add_test(NAME audio_telemetry_all COMMAND audio_telemetry_check)
set_tests_properties(
    audio_telemetry_saturating_add_zero_amount_zero
    audio_telemetry_saturating_add_zero_amount_max
    audio_telemetry_saturating_add_default_one
    audio_telemetry_saturating_add_exact_fit
    audio_telemetry_saturating_add_overflow_by_one
    audio_telemetry_saturating_add_max_to_nonzero
    audio_telemetry_saturating_add_concurrent_exact
    audio_telemetry_saturating_add_concurrent_saturation
    audio_telemetry_snapshot_zero_init
    audio_telemetry_snapshot_distinct_primes
    audio_telemetry_saturating_total_basic
    audio_telemetry_saturating_total_exact_fit
    audio_telemetry_saturating_total_overflow_by_one
    audio_telemetry_refused_total_ignores_non_refused
    audio_telemetry_refused_total_single_header
    audio_telemetry_refused_total_single_short_command
    audio_telemetry_refused_total_single_unknown_handle
    audio_telemetry_refused_total_single_queue_full
    audio_telemetry_refused_total_single_invalid_argument
    audio_telemetry_refused_total_single_opus_error
    audio_telemetry_refused_total_single_capacity
    audio_telemetry_refused_total_single_out_of_memory
    audio_telemetry_refused_total_sum_all_refused
    audio_telemetry_refused_total_cross_field_overflow
    audio_telemetry_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/audio_telemetry.h with one guard dropped, and
# runs the case that guard must catch. Each control must fail
# (WILL_FAIL TRUE); a control that passes means its guard is untested.
# The mutated copy lives in its own directory so the #include
# "startup_stubs/audio_telemetry.h" resolves to it before src.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/audio_telemetry.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/audio_telemetry.h" audio_telemetry_text)

# (a) saturating_add no longer clamps on overflow: the overflow test
# flips to a wrap, so saturating_add_overflow_by_one expects
# UINT64_MAX and gets 0.
string(REPLACE "amount > (std::numeric_limits<std::uint64_t>::max)() - seen"
    "amount < (std::numeric_limits<std::uint64_t>::max)() - seen"
    audio_telemetry_add_overflow_text "${audio_telemetry_text}")
if(audio_telemetry_add_overflow_text STREQUAL audio_telemetry_text)
    message(FATAL_ERROR "audio_telemetry.h lost the anchor used by audio_telemetry_add_overflow_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_add_overflow/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_add_overflow/startup_stubs/audio_telemetry.h"
    "${audio_telemetry_add_overflow_text}")
add_executable(audio_telemetry_add_overflow_mut tests/audio_telemetry_check.cpp)
target_include_directories(audio_telemetry_add_overflow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_add_overflow" src)
target_compile_features(audio_telemetry_add_overflow_mut PRIVATE cxx_std_17)
add_test(NAME audio_telemetry_add_overflow_mut
    COMMAND audio_telemetry_add_overflow_mut saturating_add_overflow_by_one)
set_tests_properties(audio_telemetry_add_overflow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The default increment is 2 instead of 1:
# saturating_add_default_one expects 1 and gets 2.
string(REPLACE "std::uint64_t amount = 1" "std::uint64_t amount = 2"
    audio_telemetry_add_default_text "${audio_telemetry_text}")
if(audio_telemetry_add_default_text STREQUAL audio_telemetry_text)
    message(FATAL_ERROR "audio_telemetry.h lost the anchor used by audio_telemetry_add_default_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_add_default/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_add_default/startup_stubs/audio_telemetry.h"
    "${audio_telemetry_add_default_text}")
add_executable(audio_telemetry_add_default_mut tests/audio_telemetry_check.cpp)
target_include_directories(audio_telemetry_add_default_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_add_default" src)
target_compile_features(audio_telemetry_add_default_mut PRIVATE cxx_std_17)
add_test(NAME audio_telemetry_add_default_mut
    COMMAND audio_telemetry_add_default_mut saturating_add_default_one)
set_tests_properties(audio_telemetry_add_default_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) snapshot swaps packets_decoded and decoded_completions:
# snapshot_distinct_primes expects 3 and 5 and gets 5 and 3.
string(REPLACE "counters.packets_decoded.load(std::memory_order_relaxed),"
    "counters.decoded_completions.load(std::memory_order_relaxed),"
    audio_telemetry_snapshot_swap_text "${audio_telemetry_text}")
if(audio_telemetry_snapshot_swap_text STREQUAL audio_telemetry_text)
    message(FATAL_ERROR "audio_telemetry.h lost the anchor used by audio_telemetry_snapshot_swap_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_snapshot_swap/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_snapshot_swap/startup_stubs/audio_telemetry.h"
    "${audio_telemetry_snapshot_swap_text}")
add_executable(audio_telemetry_snapshot_swap_mut tests/audio_telemetry_check.cpp)
target_include_directories(audio_telemetry_snapshot_swap_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_snapshot_swap" src)
target_compile_features(audio_telemetry_snapshot_swap_mut PRIVATE cxx_std_17)
add_test(NAME audio_telemetry_snapshot_swap_mut
    COMMAND audio_telemetry_snapshot_swap_mut snapshot_distinct_primes)
set_tests_properties(audio_telemetry_snapshot_swap_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) saturating_total no longer clamps on overflow: the overflow
# test flips to a wrap, so saturating_total_overflow_by_one expects
# UINT64_MAX and gets 0.
string(REPLACE "value > (std::numeric_limits<std::uint64_t>::max)() - total"
    "value < (std::numeric_limits<std::uint64_t>::max)() - total"
    audio_telemetry_total_overflow_text "${audio_telemetry_text}")
if(audio_telemetry_total_overflow_text STREQUAL audio_telemetry_text)
    message(FATAL_ERROR "audio_telemetry.h lost the anchor used by audio_telemetry_total_overflow_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_total_overflow/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_total_overflow/startup_stubs/audio_telemetry.h"
    "${audio_telemetry_total_overflow_text}")
add_executable(audio_telemetry_total_overflow_mut tests/audio_telemetry_check.cpp)
target_include_directories(audio_telemetry_total_overflow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_total_overflow" src)
target_compile_features(audio_telemetry_total_overflow_mut PRIVATE cxx_std_17)
add_test(NAME audio_telemetry_total_overflow_mut
    COMMAND audio_telemetry_total_overflow_mut saturating_total_overflow_by_one)
set_tests_properties(audio_telemetry_total_overflow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) refused_total counts type3_commands instead of refused_header:
# refused_total_ignores_non_refused expects 0 with only non-refusal
# fields set and gets 100.
string(REPLACE "saturating_total(total, s.refused_header);"
    "saturating_total(total, s.type3_commands);"
    audio_telemetry_refused_includes_type3_text "${audio_telemetry_text}")
if(audio_telemetry_refused_includes_type3_text STREQUAL audio_telemetry_text)
    message(FATAL_ERROR "audio_telemetry.h lost the anchor used by audio_telemetry_refused_includes_type3_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_refused_includes_type3/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_refused_includes_type3/startup_stubs/audio_telemetry.h"
    "${audio_telemetry_refused_includes_type3_text}")
add_executable(audio_telemetry_refused_includes_type3_mut tests/audio_telemetry_check.cpp)
target_include_directories(audio_telemetry_refused_includes_type3_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_refused_includes_type3" src)
target_compile_features(audio_telemetry_refused_includes_type3_mut PRIVATE cxx_std_17)
add_test(NAME audio_telemetry_refused_includes_type3_mut
    COMMAND audio_telemetry_refused_includes_type3_mut refused_total_ignores_non_refused)
set_tests_properties(audio_telemetry_refused_includes_type3_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) refused_total drops refused_capacity: refused_total_single_capacity
# expects 29 and gets 0.
string(REPLACE "saturating_total(total, s.refused_capacity);"
    "saturating_total(total, 0);"
    audio_telemetry_refused_capacity_text "${audio_telemetry_text}")
if(audio_telemetry_refused_capacity_text STREQUAL audio_telemetry_text)
    message(FATAL_ERROR "audio_telemetry.h lost the anchor used by audio_telemetry_refused_capacity_mut")
endif()
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_refused_capacity/startup_stubs")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_refused_capacity/startup_stubs/audio_telemetry.h"
    "${audio_telemetry_refused_capacity_text}")
add_executable(audio_telemetry_refused_capacity_mut tests/audio_telemetry_check.cpp)
target_include_directories(audio_telemetry_refused_capacity_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/audio_telemetry_refused_capacity" src)
target_compile_features(audio_telemetry_refused_capacity_mut PRIVATE cxx_std_17)
add_test(NAME audio_telemetry_refused_capacity_mut
    COMMAND audio_telemetry_refused_capacity_mut refused_total_single_capacity)
set_tests_properties(audio_telemetry_refused_capacity_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
