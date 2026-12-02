# Portable C++17 unit and mutation tests for
# x2w_bcpack::inspect_layout, inspect_class,
# inspect_class_name and inspect_bcpack
# (src/startup_stubs/bcpack_inspect.h, Refs #1149, #1198):
# the BC1 through BC7 layouts (lanes, block size, symbols
# per block and alphabet indices, with formats 0 and 8
# refused), the LaneFailure to InspectClass mapping and
# every class name, the bad-arguments guards (null or empty
# input, zero or over-cap output, with the cap at exactly
# 16 MiB), the unsupported-format and
# destination-misaligned refusals, the BC1 and BC7 lane
# failure classes from the repository's synthetic vectors
# (ok counts, request shorter/longer than the stream,
# truncated in a fragment, trailing input, fragment not
# home, end state invalid and the cycle limit), the BC3/BC4/
# BC5 encoder streams, the BC2/BC6/BC7 fixtures including
# an undefined BC6 mode and an unmapped BC7 control code,
# and the lane report behind header_invalid. No device is
# needed: the check is header-only against src plus the
# test-only encoder and fixtures in tests.
add_executable(bcpack_inspect_unit_check tests/bcpack_inspect_unit_check.cpp)
target_include_directories(bcpack_inspect_unit_check PRIVATE src)
target_compile_features(bcpack_inspect_unit_check PRIVATE cxx_std_17)
foreach(bcpack_inspect_unit_case IN ITEMS
        layout_formats class_and_names bad_arguments
        unsupported_format destination_misaligned
        bc1_ok_counts bc1_lane_failures bc7_ok_failures
        bc345_encoder_streams bc2_bc6_bc7_fixtures
        lane_report inspection_cap_boundary)
    add_test(NAME bcpack_inspect_unit_${bcpack_inspect_unit_case}
        COMMAND bcpack_inspect_unit_check ${bcpack_inspect_unit_case})
endforeach()
add_test(NAME bcpack_inspect_unit_all COMMAND bcpack_inspect_unit_check)
set_tests_properties(
    bcpack_inspect_unit_layout_formats
    bcpack_inspect_unit_class_and_names
    bcpack_inspect_unit_bad_arguments
    bcpack_inspect_unit_unsupported_format
    bcpack_inspect_unit_destination_misaligned
    bcpack_inspect_unit_bc1_ok_counts
    bcpack_inspect_unit_bc1_lane_failures
    bcpack_inspect_unit_bc7_ok_failures
    bcpack_inspect_unit_bc345_encoder_streams
    bcpack_inspect_unit_bc2_bc6_bc7_fixtures
    bcpack_inspect_unit_lane_report
    bcpack_inspect_unit_inspection_cap_boundary
    bcpack_inspect_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/bcpack_inspect.h with one guard dropped
# or weakened, and runs the case that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested. Each one fails because the result is wrong, not
# because the build fails. The mutant targets also add
# src/startup_stubs to the include path, mirroring
# d3d12_teardown: the mutated copy lives outside src, so the
# header's sibling include of bcpack_decoder.h would not
# resolve without it. There is no control for the
# destination-misaligned guard being dropped outright, or for the
# BC7 control-code assignment: dropping the misaligned guard is
# covered by weakening its remainder test instead, and the BC7
# assignment is the mirror of the BC6 one below.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/bcpack_inspect.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/bcpack_inspect.h"
    bcpack_inspect_unit_text)

# (a) The layout lookup never reports a missing layout: it
# returns the BC1 layout instead of null, so an unsupported
# format is decoded as BC1: unsupported_format expects
# format 8 to be refused and fails once it decodes as BC1.
string(REPLACE "return nullptr;"
    "return &INSPECT_LAYOUTS[0];"
    bcpack_inspect_unit_layout_null_text "${bcpack_inspect_unit_text}")
if(bcpack_inspect_unit_layout_null_text STREQUAL bcpack_inspect_unit_text)
    message(FATAL_ERROR "bcpack_inspect.h lost the anchor used by bcpack_inspect_unit_layout_null_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_layout_null/startup_stubs/bcpack_inspect.h"
    "${bcpack_inspect_unit_layout_null_text}")
add_executable(bcpack_inspect_unit_layout_null_mut tests/bcpack_inspect_unit_check.cpp)
target_include_directories(bcpack_inspect_unit_layout_null_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_layout_null" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
target_compile_features(bcpack_inspect_unit_layout_null_mut PRIVATE cxx_std_17)
add_test(NAME bcpack_inspect_unit_layout_null_mut
    COMMAND bcpack_inspect_unit_layout_null_mut unsupported_format)
set_tests_properties(bcpack_inspect_unit_layout_null_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The class mapping reports a bad fragment header as ok,
# so a header_invalid lane failure is named ok:
# class_and_names expects inspect_class to map
# header_invalid to header_invalid and fails once it maps
# it to ok.
string(REPLACE "case LaneFailure::header_invalid: return InspectClass::header_invalid;"
    "case LaneFailure::header_invalid: return InspectClass::ok;"
    bcpack_inspect_unit_class_map_text "${bcpack_inspect_unit_text}")
if(bcpack_inspect_unit_class_map_text STREQUAL bcpack_inspect_unit_text)
    message(FATAL_ERROR "bcpack_inspect.h lost the anchor used by bcpack_inspect_unit_class_map_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_class_map/startup_stubs/bcpack_inspect.h"
    "${bcpack_inspect_unit_class_map_text}")
add_executable(bcpack_inspect_unit_class_map_mut tests/bcpack_inspect_unit_check.cpp)
target_include_directories(bcpack_inspect_unit_class_map_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_class_map" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
target_compile_features(bcpack_inspect_unit_class_map_mut PRIVATE cxx_std_17)
add_test(NAME bcpack_inspect_unit_class_map_mut
    COMMAND bcpack_inspect_unit_class_map_mut class_and_names)
set_tests_properties(bcpack_inspect_unit_class_map_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The ok class is named bad_arguments, so the name table
# no longer names every class: class_and_names expects
# inspect_class_name(ok) to be "ok" and fails once it is
# "bad_arguments".
string(REPLACE "case InspectClass::ok: return \"ok\";"
    "case InspectClass::ok: return \"bad_arguments\";"
    bcpack_inspect_unit_class_name_text "${bcpack_inspect_unit_text}")
if(bcpack_inspect_unit_class_name_text STREQUAL bcpack_inspect_unit_text)
    message(FATAL_ERROR "bcpack_inspect.h lost the anchor used by bcpack_inspect_unit_class_name_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_class_name/startup_stubs/bcpack_inspect.h"
    "${bcpack_inspect_unit_class_name_text}")
add_executable(bcpack_inspect_unit_class_name_mut tests/bcpack_inspect_unit_check.cpp)
target_include_directories(bcpack_inspect_unit_class_name_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_class_name" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
target_compile_features(bcpack_inspect_unit_class_name_mut PRIVATE cxx_std_17)
add_test(NAME bcpack_inspect_unit_class_name_mut
    COMMAND bcpack_inspect_unit_class_name_mut class_and_names)
set_tests_properties(bcpack_inspect_unit_class_name_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The inspection cap is eight bytes too high, so a
# destination one byte over the cap is inspected instead of
# refused: bad_arguments expects inspect_max_output + 1 to
# be bad_arguments and fails once it is
# destination_misaligned (and inspect_max_output + 8 is
# request_longer_than_stream).
string(REPLACE "output_size > inspect_max_output"
    "output_size > inspect_max_output + 8"
    bcpack_inspect_unit_cap_guard_text "${bcpack_inspect_unit_text}")
if(bcpack_inspect_unit_cap_guard_text STREQUAL bcpack_inspect_unit_text)
    message(FATAL_ERROR "bcpack_inspect.h lost the anchor used by bcpack_inspect_unit_cap_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_cap_guard/startup_stubs/bcpack_inspect.h"
    "${bcpack_inspect_unit_cap_guard_text}")
add_executable(bcpack_inspect_unit_cap_guard_mut tests/bcpack_inspect_unit_check.cpp)
target_include_directories(bcpack_inspect_unit_cap_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_cap_guard" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
target_compile_features(bcpack_inspect_unit_cap_guard_mut PRIVATE cxx_std_17)
add_test(NAME bcpack_inspect_unit_cap_guard_mut
    COMMAND bcpack_inspect_unit_cap_guard_mut bad_arguments)
set_tests_properties(bcpack_inspect_unit_cap_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The misaligned-destination test is weakened to a
# remainder above 1, so a destination whose size leaves a
# remainder of 6 is inspected instead of refused:
# destination_misaligned expects a 510-byte BC1 request to
# be destination_misaligned and fails once it is
# request_shorter_than_stream.
string(REPLACE "if (output_size % layout->block_bytes != 0) {"
    "if (output_size % layout->block_bytes > 1) {"
    bcpack_inspect_unit_misaligned_guard_text "${bcpack_inspect_unit_text}")
if(bcpack_inspect_unit_misaligned_guard_text STREQUAL bcpack_inspect_unit_text)
    message(FATAL_ERROR "bcpack_inspect.h lost the anchor used by bcpack_inspect_unit_misaligned_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_misaligned_guard/startup_stubs/bcpack_inspect.h"
    "${bcpack_inspect_unit_misaligned_guard_text}")
add_executable(bcpack_inspect_unit_misaligned_guard_mut tests/bcpack_inspect_unit_check.cpp)
target_include_directories(bcpack_inspect_unit_misaligned_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_misaligned_guard" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
target_compile_features(bcpack_inspect_unit_misaligned_guard_mut PRIVATE cxx_std_17)
add_test(NAME bcpack_inspect_unit_misaligned_guard_mut
    COMMAND bcpack_inspect_unit_misaligned_guard_mut destination_misaligned)
set_tests_properties(bcpack_inspect_unit_misaligned_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) A BC6 block with an undefined mode is reported as ok
# instead of bc6_mode_invalid: bc2_bc6_bc7_fixtures expects
# the mode-14 fixture to be bc6_mode_invalid and fails once
# it is ok.
string(REPLACE "result.cls = InspectClass::bc6_mode_invalid;"
    "result.cls = InspectClass::ok;"
    bcpack_inspect_unit_bc6_result_text "${bcpack_inspect_unit_text}")
if(bcpack_inspect_unit_bc6_result_text STREQUAL bcpack_inspect_unit_text)
    message(FATAL_ERROR "bcpack_inspect.h lost the anchor used by bcpack_inspect_unit_bc6_result_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_bc6_result/startup_stubs/bcpack_inspect.h"
    "${bcpack_inspect_unit_bc6_result_text}")
add_executable(bcpack_inspect_unit_bc6_result_mut tests/bcpack_inspect_unit_check.cpp)
target_include_directories(bcpack_inspect_unit_bc6_result_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/bcpack_inspect_unit_bc6_result" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
target_compile_features(bcpack_inspect_unit_bc6_result_mut PRIVATE cxx_std_17)
add_test(NAME bcpack_inspect_unit_bc6_result_mut
    COMMAND bcpack_inspect_unit_bc6_result_mut bc2_bc6_bc7_fixtures)
set_tests_properties(bcpack_inspect_unit_bc6_result_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
