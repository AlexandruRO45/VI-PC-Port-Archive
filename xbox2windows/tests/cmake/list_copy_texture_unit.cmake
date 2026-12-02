# Portable C++17 unit, boundary, and mutation tests for the
# x2w_list_copy_texture argument checks in
# src/startup_stubs/list_copy_texture.h (Refs #1149):
# decode_subresource() (zero counts, index >= per_plane * planes,
# and the valid (mip, slice, plane) decomposition);
# checked_mul() / checked_add() (the exact UINT64_MAX boundary
# against wrap overflow); footprint_end() (zero w/h/d ending at
# the offset, the unpadded last row, 4x4 block-compressed
# rounding, the s.height slice pitch, End::over_pitch, and
# End::overflow); and check() + name() (all 14 Verdict values:
# ok, buffer_to_buffer, bad_subresource on either side,
# sample_mismatch, format_mismatch, bad_box, source_overflow,
# bad_alignment on the start coords and on the box end of a 2x2
# mip against box == nullptr, partial_multisample and
# partial_depth_stencil even with a full-size explicit box or a
# non-zero origin, dest_overflow, bad_pitch on a 0 / non-256 /
# over-pitch row, bad_offset on a non-512 offset, and
# footprint_overflow with the exact end == resource_bytes fit
# against a one-byte shortfall). No device is needed: the check
# is header-only against src.
add_executable(list_copy_texture_unit_check tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_check PRIVATE src)
target_compile_features(list_copy_texture_unit_check PRIVATE cxx_std_17)
foreach(list_copy_texture_unit_case IN ITEMS
        decode_zero_counts decode_index_at_total decode_decomposition
        checked_mul_boundary checked_add_boundary
        footprint_end_zero_dims footprint_end_last_row_unpadded
        footprint_end_block_compressed footprint_end_slice_pitch
        footprint_end_over_pitch footprint_end_overflow
        name_all_verdicts
        check_ok check_buffer_to_buffer check_bad_subresource
        check_sample_mismatch check_format_mismatch check_bad_box
        check_source_overflow check_bad_alignment_start
        check_bad_alignment_box_end check_partial_multisample
        check_partial_depth_stencil check_dest_overflow check_bad_pitch
        check_bad_offset check_footprint_overflow)
    add_test(NAME list_copy_texture_unit_${list_copy_texture_unit_case}
        COMMAND list_copy_texture_unit_check ${list_copy_texture_unit_case})
endforeach()
add_test(NAME list_copy_texture_unit_all COMMAND list_copy_texture_unit_check)
set_tests_properties(
    list_copy_texture_unit_decode_zero_counts
    list_copy_texture_unit_decode_index_at_total
    list_copy_texture_unit_decode_decomposition
    list_copy_texture_unit_checked_mul_boundary
    list_copy_texture_unit_checked_add_boundary
    list_copy_texture_unit_footprint_end_zero_dims
    list_copy_texture_unit_footprint_end_last_row_unpadded
    list_copy_texture_unit_footprint_end_block_compressed
    list_copy_texture_unit_footprint_end_slice_pitch
    list_copy_texture_unit_footprint_end_over_pitch
    list_copy_texture_unit_footprint_end_overflow
    list_copy_texture_unit_name_all_verdicts
    list_copy_texture_unit_check_ok
    list_copy_texture_unit_check_buffer_to_buffer
    list_copy_texture_unit_check_bad_subresource
    list_copy_texture_unit_check_sample_mismatch
    list_copy_texture_unit_check_format_mismatch
    list_copy_texture_unit_check_bad_box
    list_copy_texture_unit_check_source_overflow
    list_copy_texture_unit_check_bad_alignment_start
    list_copy_texture_unit_check_bad_alignment_box_end
    list_copy_texture_unit_check_partial_multisample
    list_copy_texture_unit_check_partial_depth_stencil
    list_copy_texture_unit_check_dest_overflow
    list_copy_texture_unit_check_bad_pitch
    list_copy_texture_unit_check_bad_offset
    list_copy_texture_unit_check_footprint_overflow
    list_copy_texture_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/list_copy_texture.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/list_copy_texture.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/list_copy_texture.h"
    list_copy_texture_unit_text)

# (a) The subresource bound admits index == per_plane * planes:
# decode_index_at_total expects index 12 of 3 x 2 x 2 to be
# refused and fails once it decodes as mip 0, slice 0, plane 2.
string(REPLACE "if (index >= per_plane * planes) return false;"
    "if (index > per_plane * planes) return false;"
    list_copy_texture_unit_decode_bound_text "${list_copy_texture_unit_text}")
if(list_copy_texture_unit_decode_bound_text STREQUAL list_copy_texture_unit_text)
    message(FATAL_ERROR "list_copy_texture.h lost the anchor used by list_copy_texture_unit_decode_bound_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_decode_bound/startup_stubs/list_copy_texture.h"
    "${list_copy_texture_unit_decode_bound_text}")
add_executable(list_copy_texture_unit_decode_bound_mut tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_decode_bound_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_decode_bound" src)
target_compile_features(list_copy_texture_unit_decode_bound_mut PRIVATE cxx_std_17)
add_test(NAME list_copy_texture_unit_decode_bound_mut
    COMMAND list_copy_texture_unit_decode_bound_mut decode_index_at_total)
set_tests_properties(list_copy_texture_unit_decode_bound_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The box-end alignment needs both ends unaligned to fire:
# check_bad_alignment_box_end expects a 6x8 box on a 6x6 mip to
# be bad_alignment and fails once the box is accepted because
# only its right edge is off-block.
string(REPLACE "if (use.right % tex.block_w || use.bottom % tex.block_h) return Verdict::bad_alignment;"
    "if (use.right % tex.block_w && use.bottom % tex.block_h) return Verdict::bad_alignment;"
    list_copy_texture_unit_box_end_align_text "${list_copy_texture_unit_text}")
if(list_copy_texture_unit_box_end_align_text STREQUAL list_copy_texture_unit_text)
    message(FATAL_ERROR "list_copy_texture.h lost the anchor used by list_copy_texture_unit_box_end_align_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_box_end_align/startup_stubs/list_copy_texture.h"
    "${list_copy_texture_unit_box_end_align_text}")
add_executable(list_copy_texture_unit_box_end_align_mut tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_box_end_align_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_box_end_align" src)
target_compile_features(list_copy_texture_unit_box_end_align_mut PRIVATE cxx_std_17)
add_test(NAME list_copy_texture_unit_box_end_align_mut
    COMMAND list_copy_texture_unit_box_end_align_mut check_bad_alignment_box_end)
set_tests_properties(list_copy_texture_unit_box_end_align_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) A partial multisample copy is accepted instead of refused:
# check_partial_multisample expects an explicit full box on a 4x
# subresource to be partial_multisample and fails once the check
# returns ok for it. The depth-stencil verdict is untouched.
string(REPLACE "return src.samples > 1 ? Verdict::partial_multisample : Verdict::partial_depth_stencil;"
    "return src.samples > 1 ? Verdict::ok : Verdict::partial_depth_stencil;"
    list_copy_texture_unit_partial_msaa_text "${list_copy_texture_unit_text}")
if(list_copy_texture_unit_partial_msaa_text STREQUAL list_copy_texture_unit_text)
    message(FATAL_ERROR "list_copy_texture.h lost the anchor used by list_copy_texture_unit_partial_msaa_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_partial_msaa/startup_stubs/list_copy_texture.h"
    "${list_copy_texture_unit_partial_msaa_text}")
add_executable(list_copy_texture_unit_partial_msaa_mut tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_partial_msaa_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_partial_msaa" src)
target_compile_features(list_copy_texture_unit_partial_msaa_mut PRIVATE cxx_std_17)
add_test(NAME list_copy_texture_unit_partial_msaa_mut
    COMMAND list_copy_texture_unit_partial_msaa_mut check_partial_multisample)
set_tests_properties(list_copy_texture_unit_partial_msaa_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The row pitch only needs 64-byte alignment:
# check_bad_pitch expects a 64-byte pitch to be bad_pitch and
# fails once it is accepted (a 16-texel row of 4 bytes fits a
# 64-byte pitch exactly, so the copy then succeeds).
string(REPLACE "if (!s->row_pitch || s->row_pitch % 256) return Verdict::bad_pitch;"
    "if (!s->row_pitch || s->row_pitch % 64) return Verdict::bad_pitch;"
    list_copy_texture_unit_pitch_align_text "${list_copy_texture_unit_text}")
if(list_copy_texture_unit_pitch_align_text STREQUAL list_copy_texture_unit_text)
    message(FATAL_ERROR "list_copy_texture.h lost the anchor used by list_copy_texture_unit_pitch_align_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_pitch_align/startup_stubs/list_copy_texture.h"
    "${list_copy_texture_unit_pitch_align_text}")
add_executable(list_copy_texture_unit_pitch_align_mut tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_pitch_align_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_pitch_align" src)
target_compile_features(list_copy_texture_unit_pitch_align_mut PRIVATE cxx_std_17)
add_test(NAME list_copy_texture_unit_pitch_align_mut
    COMMAND list_copy_texture_unit_pitch_align_mut check_bad_pitch)
set_tests_properties(list_copy_texture_unit_pitch_align_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The footprint offset only needs 256-byte alignment:
# check_bad_offset expects an offset of 256 to be bad_offset and
# fails once it is accepted (the 4416-byte footprint then fits
# the 1 MiB buffer).
string(REPLACE "if (s->offset % 512) return Verdict::bad_offset;"
    "if (s->offset % 256) return Verdict::bad_offset;"
    list_copy_texture_unit_offset_align_text "${list_copy_texture_unit_text}")
if(list_copy_texture_unit_offset_align_text STREQUAL list_copy_texture_unit_text)
    message(FATAL_ERROR "list_copy_texture.h lost the anchor used by list_copy_texture_unit_offset_align_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_offset_align/startup_stubs/list_copy_texture.h"
    "${list_copy_texture_unit_offset_align_text}")
add_executable(list_copy_texture_unit_offset_align_mut tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_offset_align_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_offset_align" src)
target_compile_features(list_copy_texture_unit_offset_align_mut PRIVATE cxx_std_17)
add_test(NAME list_copy_texture_unit_offset_align_mut
    COMMAND list_copy_texture_unit_offset_align_mut check_bad_offset)
set_tests_properties(list_copy_texture_unit_offset_align_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) A slice is as tall as the copy, not the footprint:
# footprint_end_slice_pitch expects a 1x1x2 copy of a 64-row
# footprint to end at 16388 and fails once the slice stride uses
# the 1-row copy height and the end becomes 260.
string(REPLACE "const std::uint64_t slice_rows = (std::uint64_t{s.height} + s.block_h - 1) / s.block_h;"
    "const std::uint64_t slice_rows = (std::uint64_t{h} + s.block_h - 1) / s.block_h;"
    list_copy_texture_unit_slice_rows_height_text "${list_copy_texture_unit_text}")
if(list_copy_texture_unit_slice_rows_height_text STREQUAL list_copy_texture_unit_text)
    message(FATAL_ERROR "list_copy_texture.h lost the anchor used by list_copy_texture_unit_slice_rows_height_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_slice_rows_height/startup_stubs/list_copy_texture.h"
    "${list_copy_texture_unit_slice_rows_height_text}")
add_executable(list_copy_texture_unit_slice_rows_height_mut tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_slice_rows_height_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_slice_rows_height" src)
target_compile_features(list_copy_texture_unit_slice_rows_height_mut PRIVATE cxx_std_17)
add_test(NAME list_copy_texture_unit_slice_rows_height_mut
    COMMAND list_copy_texture_unit_slice_rows_height_mut footprint_end_slice_pitch)
set_tests_properties(list_copy_texture_unit_slice_rows_height_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (g) The footprint bound admits one byte past the buffer:
# check_footprint_overflow expects a buffer one byte short of the
# 4416-byte end to overflow and fails once the end is accepted
# because the bound is off by one.
string(REPLACE "if (end > s->resource_bytes) return Verdict::footprint_overflow;"
    "if (end > s->resource_bytes + 1) return Verdict::footprint_overflow;"
    list_copy_texture_unit_footprint_bound_text "${list_copy_texture_unit_text}")
if(list_copy_texture_unit_footprint_bound_text STREQUAL list_copy_texture_unit_text)
    message(FATAL_ERROR "list_copy_texture.h lost the anchor used by list_copy_texture_unit_footprint_bound_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_footprint_bound/startup_stubs/list_copy_texture.h"
    "${list_copy_texture_unit_footprint_bound_text}")
add_executable(list_copy_texture_unit_footprint_bound_mut tests/list_copy_texture_unit_check.cpp)
target_include_directories(list_copy_texture_unit_footprint_bound_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/list_copy_texture_unit_footprint_bound" src)
target_compile_features(list_copy_texture_unit_footprint_bound_mut PRIVATE cxx_std_17)
add_test(NAME list_copy_texture_unit_footprint_bound_mut
    COMMAND list_copy_texture_unit_footprint_bound_mut check_footprint_overflow)
set_tests_properties(list_copy_texture_unit_footprint_bound_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
