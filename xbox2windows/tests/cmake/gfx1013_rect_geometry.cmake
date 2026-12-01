# Unit and mutation tests for x2w::native_rectangle_geometry
# (src/gfx1013_rect_geometry.cpp, Refs #1149): the check calls
# native_rectangle_geometry() directly on synthetic stage
# linkages. No GPU, no device, no dxc.exe and no Windows header
# is needed: the check is portable C++17 and links only
# src/gfx1013_rect_geometry.cpp. 19 cases: 8 valid paths pinning
# structural DXIL IR invariants (load/store counts, the exact
# viewIdState dependency matrix, the axis and right-angle corner
# guards, flat promotion, the sparse used mask with a nonzero
# first offset, and the emitStream/cutStream/gs finish) and 11
# refusals pinning the exact UnsupportedComputeShader message
# (numeric barycentrics, the four unsupported-interface
# conditions, the five incomplete-position conditions, and the
# missing position).
add_executable(gfx1013_rect_geometry_check tests/gfx1013_rect_geometry_check.cpp
    src/gfx1013_rect_geometry.cpp)
target_include_directories(gfx1013_rect_geometry_check PRIVATE src)
target_compile_features(gfx1013_rect_geometry_check PRIVATE cxx_std_17)
foreach(rect_geometry_case IN ITEMS
        valid_position_only valid_position_and_color valid_axis_corners valid_rotated_corners
        valid_flat_interpolation valid_flat_integer_component valid_sparse_used_first_offset
        valid_stream_and_finish refuse_numeric_barycentrics refuse_interface_bad_kind
        refuse_interface_row refuse_interface_zero_width refuse_interface_first_width
        refuse_position_duplicate refuse_position_component refuse_position_first
        refuse_position_used refuse_position_width refuse_missing_position)
    add_test(NAME gfx1013_rect_geometry_${rect_geometry_case}
        COMMAND gfx1013_rect_geometry_check ${rect_geometry_case})
endforeach()
add_test(NAME gfx1013_rect_geometry_all COMMAND gfx1013_rect_geometry_check)
set_tests_properties(
    gfx1013_rect_geometry_valid_position_only gfx1013_rect_geometry_valid_position_and_color
    gfx1013_rect_geometry_valid_axis_corners gfx1013_rect_geometry_valid_rotated_corners
    gfx1013_rect_geometry_valid_flat_interpolation gfx1013_rect_geometry_valid_flat_integer_component
    gfx1013_rect_geometry_valid_sparse_used_first_offset gfx1013_rect_geometry_valid_stream_and_finish
    gfx1013_rect_geometry_refuse_numeric_barycentrics gfx1013_rect_geometry_refuse_interface_bad_kind
    gfx1013_rect_geometry_refuse_interface_row gfx1013_rect_geometry_refuse_interface_zero_width
    gfx1013_rect_geometry_refuse_interface_first_width gfx1013_rect_geometry_refuse_position_duplicate
    gfx1013_rect_geometry_refuse_position_component gfx1013_rect_geometry_refuse_position_first
    gfx1013_rect_geometry_refuse_position_used gfx1013_rect_geometry_refuse_position_width
    gfx1013_rect_geometry_refuse_missing_position gfx1013_rect_geometry_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/gfx1013_rect_geometry.cpp with one guard dropped, and runs the
# case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gfx1013_rect_geometry.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx1013_rect_geometry.cpp" gfx1013_rect_geometry_text)

# (a) The numeric-barycentrics guard is dropped: a pixel input
# with kind 28 is accepted instead of refused, so
# refuse_numeric_barycentrics fails on acceptance.
string(REPLACE "std::any_of(pixel_inputs.begin(), pixel_inputs.end(), [](const auto &input) { return input.kind == 28; })" "false"
    gfx1013_rect_geometry_barycentrics_text "${gfx1013_rect_geometry_text}")
if(gfx1013_rect_geometry_barycentrics_text STREQUAL gfx1013_rect_geometry_text)
    message(FATAL_ERROR "gfx1013_rect_geometry.cpp lost the anchor used by gfx1013_rect_geometry_barycentrics_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_barycentrics/gfx1013_rect_geometry.cpp"
    "${gfx1013_rect_geometry_barycentrics_text}")
add_executable(gfx1013_rect_geometry_barycentrics_mut tests/gfx1013_rect_geometry_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_barycentrics/gfx1013_rect_geometry.cpp")
target_include_directories(gfx1013_rect_geometry_barycentrics_mut PRIVATE src)
target_compile_features(gfx1013_rect_geometry_barycentrics_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_rect_geometry_barycentrics_mut
    COMMAND gfx1013_rect_geometry_barycentrics_mut refuse_numeric_barycentrics)
set_tests_properties(gfx1013_rect_geometry_barycentrics_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The stage-interface guard is dropped: a non-position
# linkage with kind 1 is accepted instead of refused, so
# refuse_interface_bad_kind fails on acceptance.
string(REPLACE "r.row >= 32 || !r.width || r.first + r.width > 4 || (!pos && r.kind != 0 && r.kind != 6 && r.kind != 7)" "false"
    gfx1013_rect_geometry_interface_text "${gfx1013_rect_geometry_text}")
if(gfx1013_rect_geometry_interface_text STREQUAL gfx1013_rect_geometry_text)
    message(FATAL_ERROR "gfx1013_rect_geometry.cpp lost the anchor used by gfx1013_rect_geometry_interface_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_interface/gfx1013_rect_geometry.cpp"
    "${gfx1013_rect_geometry_interface_text}")
add_executable(gfx1013_rect_geometry_interface_mut tests/gfx1013_rect_geometry_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_interface/gfx1013_rect_geometry.cpp")
target_include_directories(gfx1013_rect_geometry_interface_mut PRIVATE src)
target_compile_features(gfx1013_rect_geometry_interface_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_rect_geometry_interface_mut
    COMMAND gfx1013_rect_geometry_interface_mut refuse_interface_bad_kind)
set_tests_properties(gfx1013_rect_geometry_interface_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The complete-position guard is dropped: a position with
# used 7 is accepted instead of refused, so
# refuse_position_used fails on acceptance.
string(REPLACE "pos && (has_position || r.component != 9 || r.first || r.used != 15 || r.width != 4)" "false"
    gfx1013_rect_geometry_position_text "${gfx1013_rect_geometry_text}")
if(gfx1013_rect_geometry_position_text STREQUAL gfx1013_rect_geometry_text)
    message(FATAL_ERROR "gfx1013_rect_geometry.cpp lost the anchor used by gfx1013_rect_geometry_position_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_position/gfx1013_rect_geometry.cpp"
    "${gfx1013_rect_geometry_position_text}")
add_executable(gfx1013_rect_geometry_position_mut tests/gfx1013_rect_geometry_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_position/gfx1013_rect_geometry.cpp")
target_include_directories(gfx1013_rect_geometry_position_mut PRIVATE src)
target_compile_features(gfx1013_rect_geometry_position_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_rect_geometry_position_mut
    COMMAND gfx1013_rect_geometry_position_mut refuse_position_used)
set_tests_properties(gfx1013_rect_geometry_position_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The missing-position guard is dropped: a stage with no
# position at all is accepted instead of refused, so
# refuse_missing_position fails on acceptance.
string(REPLACE "if (!has_position)" "if (false)"
    gfx1013_rect_geometry_missing_position_text "${gfx1013_rect_geometry_text}")
if(gfx1013_rect_geometry_missing_position_text STREQUAL gfx1013_rect_geometry_text)
    message(FATAL_ERROR "gfx1013_rect_geometry.cpp lost the anchor used by gfx1013_rect_geometry_missing_position_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_missing_position/gfx1013_rect_geometry.cpp"
    "${gfx1013_rect_geometry_missing_position_text}")
add_executable(gfx1013_rect_geometry_missing_position_mut tests/gfx1013_rect_geometry_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_missing_position/gfx1013_rect_geometry.cpp")
target_include_directories(gfx1013_rect_geometry_missing_position_mut PRIVATE src)
target_compile_features(gfx1013_rect_geometry_missing_position_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_rect_geometry_missing_position_mut
    COMMAND gfx1013_rect_geometry_missing_position_mut refuse_missing_position)
set_tests_properties(gfx1013_rect_geometry_missing_position_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The flat-promotion guard is dropped: a colour channel
# whose matching pixel input has interpolation 1 loads all
# three vertices instead of only vertex 0, so
# valid_flat_interpolation fails on its load counts.
string(REPLACE "!pos && (r.component != 9 || (consumer != pixel_inputs.end() && consumer->interpolation == 1))" "false"
    gfx1013_rect_geometry_flat_text "${gfx1013_rect_geometry_text}")
if(gfx1013_rect_geometry_flat_text STREQUAL gfx1013_rect_geometry_text)
    message(FATAL_ERROR "gfx1013_rect_geometry.cpp lost the anchor used by gfx1013_rect_geometry_flat_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_flat/gfx1013_rect_geometry.cpp"
    "${gfx1013_rect_geometry_flat_text}")
add_executable(gfx1013_rect_geometry_flat_mut tests/gfx1013_rect_geometry_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_rect_geometry_flat/gfx1013_rect_geometry.cpp")
target_include_directories(gfx1013_rect_geometry_flat_mut PRIVATE src)
target_compile_features(gfx1013_rect_geometry_flat_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_rect_geometry_flat_mut
    COMMAND gfx1013_rect_geometry_flat_mut valid_flat_interpolation)
set_tests_properties(gfx1013_rect_geometry_flat_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
