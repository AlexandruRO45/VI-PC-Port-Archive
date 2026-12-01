# Unit and mutation tests for x2w::translate_gfx1013_sampled_pixel
# (src/gfx1013_sampled_pixel.cpp, Refs #1149): the check calls
# translate_gfx1013_sampled_pixel() directly on synthetic programs
# built after the packet() program in
# tests/native_sampled_pixel_gpu.cpp. No GPU, no device, no dxc.exe
# and no Windows header is needed: the check is portable C++17 and
# links only src/gfx1013_sampled_pixel.cpp. 57 cases: 13 valid
# paths pinning the exact hlsl and bindings (SampleLevel, Sample
# with mip filter 1 and 2, SampleBias at -4096, -128, 256 and
# 4093, mask 15, sampler/resource reuse, dead scalar moves,
# prefetch/clause/waitcnt no-ops, interpolation of xyzw, and VOP2
# sub/mad) and 44 refusals pinning the exact runtime_error
# substring "<reason> at pixel byte <addr>" (every refusal the
# translator can throw, including the three primary-bias bounds
# and the three s_mov_b64 pair refusals).
add_executable(gfx1013_sampled_pixel_check tests/gfx1013_sampled_pixel_check.cpp
    src/gfx1013_sampled_pixel.cpp)
target_include_directories(gfx1013_sampled_pixel_check PRIVATE src)
target_compile_features(gfx1013_sampled_pixel_check PRIVATE cxx_std_17)
foreach(sampled_pixel_case IN ITEMS
        valid_sample_level valid_sample_implicit_mip1 valid_sample_implicit_mip2 valid_sample_bias_neg128
        valid_sample_bias_neg_min valid_sample_bias_pos_max valid_sample_bias_pos256 valid_sample_mask15
        valid_sample_reuse valid_scalar_moves valid_noop_instructions valid_interp_xyzw valid_vop2_sub_mad
        refuse_truncated_instruction refuse_unsupported_scalar_operand refuse_undefined_float_vgpr
        refuse_expected_float_operand refuse_invalid_descriptor_sgpr_range
        refuse_unresolved_descriptor_base refuse_incomplete_descriptor refuse_conflicting_descriptor_type
        refuse_invalid_sampler_sgpr_range refuse_unresolved_sampler refuse_unsupported_scalar_byte_offset
        refuse_invalid_buffer_load refuse_invalid_descriptor_load refuse_expected_descriptor_table
        refuse_invalid_image_sample_lz refuse_unsupported_secondary_sampler_bias
        refuse_unsupported_implicit_mip_filter refuse_unsupported_primary_bias_neg4097
        refuse_unsupported_primary_bias_pos4094 refuse_unsupported_primary_bias_nonimplicit
        refuse_inverted_sampler_lod_limits refuse_sample_dst_overflow
        refuse_unexpected_render_target_export refuse_unsupported_compressed_export_mask
        refuse_undefined_live_rt_channel refuse_unsupported_m0_write refuse_invalid_scalar_move
        refuse_invalid_movk_destination refuse_unresolved_bfm_operands refuse_invalid_bfm_scalar_pair
        refuse_unsupported_interpolation_interface refuse_overwritten_ij_input
        refuse_interpolation_phase_mismatch refuse_unsupported_fma_modifiers
        refuse_expected_negated_zero_half_addend refuse_instruction_after_final_export
        refuse_incomplete_pixel_exports refuse_trailing_after_endpgm
        refuse_unsupported_sampled_pixel_instruction refuse_missing_endpgm
        refuse_invalid_scalar_pair_destination refuse_undefined_scalar_pair_source
        refuse_unsupported_64bit_scalar_constant refuse_truncated_sample_args)
    add_test(NAME gfx1013_sampled_pixel_${sampled_pixel_case}
        COMMAND gfx1013_sampled_pixel_check ${sampled_pixel_case})
endforeach()
add_test(NAME gfx1013_sampled_pixel_all COMMAND gfx1013_sampled_pixel_check)
set_tests_properties(
    gfx1013_sampled_pixel_valid_sample_level gfx1013_sampled_pixel_valid_sample_implicit_mip1
    gfx1013_sampled_pixel_valid_sample_implicit_mip2 gfx1013_sampled_pixel_valid_sample_bias_neg128
    gfx1013_sampled_pixel_valid_sample_bias_neg_min gfx1013_sampled_pixel_valid_sample_bias_pos_max
    gfx1013_sampled_pixel_valid_sample_bias_pos256 gfx1013_sampled_pixel_valid_sample_mask15
    gfx1013_sampled_pixel_valid_sample_reuse gfx1013_sampled_pixel_valid_scalar_moves
    gfx1013_sampled_pixel_valid_noop_instructions gfx1013_sampled_pixel_valid_interp_xyzw
    gfx1013_sampled_pixel_valid_vop2_sub_mad gfx1013_sampled_pixel_refuse_truncated_instruction
    gfx1013_sampled_pixel_refuse_unsupported_scalar_operand
    gfx1013_sampled_pixel_refuse_undefined_float_vgpr
    gfx1013_sampled_pixel_refuse_expected_float_operand
    gfx1013_sampled_pixel_refuse_invalid_descriptor_sgpr_range
    gfx1013_sampled_pixel_refuse_unresolved_descriptor_base
    gfx1013_sampled_pixel_refuse_incomplete_descriptor
    gfx1013_sampled_pixel_refuse_conflicting_descriptor_type
    gfx1013_sampled_pixel_refuse_invalid_sampler_sgpr_range
    gfx1013_sampled_pixel_refuse_unresolved_sampler
    gfx1013_sampled_pixel_refuse_unsupported_scalar_byte_offset
    gfx1013_sampled_pixel_refuse_invalid_buffer_load
    gfx1013_sampled_pixel_refuse_invalid_descriptor_load
    gfx1013_sampled_pixel_refuse_expected_descriptor_table
    gfx1013_sampled_pixel_refuse_invalid_image_sample_lz
    gfx1013_sampled_pixel_refuse_unsupported_secondary_sampler_bias
    gfx1013_sampled_pixel_refuse_unsupported_implicit_mip_filter
    gfx1013_sampled_pixel_refuse_unsupported_primary_bias_neg4097
    gfx1013_sampled_pixel_refuse_unsupported_primary_bias_pos4094
    gfx1013_sampled_pixel_refuse_unsupported_primary_bias_nonimplicit
    gfx1013_sampled_pixel_refuse_inverted_sampler_lod_limits
    gfx1013_sampled_pixel_refuse_sample_dst_overflow
    gfx1013_sampled_pixel_refuse_unexpected_render_target_export
    gfx1013_sampled_pixel_refuse_unsupported_compressed_export_mask
    gfx1013_sampled_pixel_refuse_undefined_live_rt_channel
    gfx1013_sampled_pixel_refuse_unsupported_m0_write gfx1013_sampled_pixel_refuse_invalid_scalar_move
    gfx1013_sampled_pixel_refuse_invalid_movk_destination
    gfx1013_sampled_pixel_refuse_unresolved_bfm_operands
    gfx1013_sampled_pixel_refuse_invalid_bfm_scalar_pair
    gfx1013_sampled_pixel_refuse_unsupported_interpolation_interface
    gfx1013_sampled_pixel_refuse_overwritten_ij_input
    gfx1013_sampled_pixel_refuse_interpolation_phase_mismatch
    gfx1013_sampled_pixel_refuse_unsupported_fma_modifiers
    gfx1013_sampled_pixel_refuse_expected_negated_zero_half_addend
    gfx1013_sampled_pixel_refuse_instruction_after_final_export
    gfx1013_sampled_pixel_refuse_incomplete_pixel_exports
    gfx1013_sampled_pixel_refuse_trailing_after_endpgm
    gfx1013_sampled_pixel_refuse_unsupported_sampled_pixel_instruction
    gfx1013_sampled_pixel_refuse_missing_endpgm
    gfx1013_sampled_pixel_refuse_invalid_scalar_pair_destination
    gfx1013_sampled_pixel_refuse_undefined_scalar_pair_source
    gfx1013_sampled_pixel_refuse_unsupported_64bit_scalar_constant
    gfx1013_sampled_pixel_refuse_truncated_sample_args gfx1013_sampled_pixel_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/gfx1013_sampled_pixel.cpp with one guard dropped, and runs the
# case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gfx1013_sampled_pixel.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx1013_sampled_pixel.cpp" gfx1013_sampled_pixel_text)

# (a) The primary-bias upper bound is dropped: a SampleBias with
# bias 4094 is accepted instead of refused, so
# refuse_unsupported_primary_bias_pos4094 fails on acceptance.
string(REPLACE "bias >= -4096 && bias <= 4093" "bias >= -4096"
    gfx1013_sampled_pixel_bias_range_text "${gfx1013_sampled_pixel_text}")
if(gfx1013_sampled_pixel_bias_range_text STREQUAL gfx1013_sampled_pixel_text)
    message(FATAL_ERROR "gfx1013_sampled_pixel.cpp lost the anchor used by gfx1013_sampled_pixel_bias_range_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_bias_range/gfx1013_sampled_pixel.cpp"
    "${gfx1013_sampled_pixel_bias_range_text}")
add_executable(gfx1013_sampled_pixel_bias_range_mut tests/gfx1013_sampled_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_bias_range/gfx1013_sampled_pixel.cpp")
target_include_directories(gfx1013_sampled_pixel_bias_range_mut PRIVATE src)
target_compile_features(gfx1013_sampled_pixel_bias_range_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_sampled_pixel_bias_range_mut
    COMMAND gfx1013_sampled_pixel_bias_range_mut refuse_unsupported_primary_bias_pos4094)
set_tests_properties(gfx1013_sampled_pixel_bias_range_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The secondary-bias guard is dropped: a sampler whose word 2
# has bits 0xfc000 set is accepted instead of refused, so
# refuse_unsupported_secondary_sampler_bias fails on acceptance.
string(REPLACE "require(!(bits[2] & 0xfc000), \"unsupported secondary sampler bias\");" ""
    gfx1013_sampled_pixel_secondary_bias_text "${gfx1013_sampled_pixel_text}")
if(gfx1013_sampled_pixel_secondary_bias_text STREQUAL gfx1013_sampled_pixel_text)
    message(FATAL_ERROR "gfx1013_sampled_pixel.cpp lost the anchor used by gfx1013_sampled_pixel_secondary_bias_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_secondary_bias/gfx1013_sampled_pixel.cpp"
    "${gfx1013_sampled_pixel_secondary_bias_text}")
add_executable(gfx1013_sampled_pixel_secondary_bias_mut tests/gfx1013_sampled_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_secondary_bias/gfx1013_sampled_pixel.cpp")
target_include_directories(gfx1013_sampled_pixel_secondary_bias_mut PRIVATE src)
target_compile_features(gfx1013_sampled_pixel_secondary_bias_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_sampled_pixel_secondary_bias_mut
    COMMAND gfx1013_sampled_pixel_secondary_bias_mut refuse_unsupported_secondary_sampler_bias)
set_tests_properties(gfx1013_sampled_pixel_secondary_bias_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The incomplete-descriptor guard is dropped: a texture
# descriptor whose words do not agree is accepted instead of
# refused, so refuse_incomplete_descriptor fails on acceptance.
string(REPLACE "require(s.type==first.type && s.number==first.number && s.offset==first.offset+4*i,\"incomplete descriptor\");" ""
    gfx1013_sampled_pixel_incomplete_descriptor_text "${gfx1013_sampled_pixel_text}")
if(gfx1013_sampled_pixel_incomplete_descriptor_text STREQUAL gfx1013_sampled_pixel_text)
    message(FATAL_ERROR "gfx1013_sampled_pixel.cpp lost the anchor used by gfx1013_sampled_pixel_incomplete_descriptor_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_incomplete_descriptor/gfx1013_sampled_pixel.cpp"
    "${gfx1013_sampled_pixel_incomplete_descriptor_text}")
add_executable(gfx1013_sampled_pixel_incomplete_descriptor_mut tests/gfx1013_sampled_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_incomplete_descriptor/gfx1013_sampled_pixel.cpp")
target_include_directories(gfx1013_sampled_pixel_incomplete_descriptor_mut PRIVATE src)
target_compile_features(gfx1013_sampled_pixel_incomplete_descriptor_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_sampled_pixel_incomplete_descriptor_mut
    COMMAND gfx1013_sampled_pixel_incomplete_descriptor_mut refuse_incomplete_descriptor)
set_tests_properties(gfx1013_sampled_pixel_incomplete_descriptor_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The inverted-LOD guard is dropped: a sampler whose low LOD
# limit exceeds its high one is accepted instead of refused, so
# refuse_inverted_sampler_lod_limits fails on acceptance.
string(REPLACE "require((bits[1]&0xfff) <= ((bits[1]>>12)&0xfff), \"inverted sampler LOD limits\");" ""
    gfx1013_sampled_pixel_inverted_lod_text "${gfx1013_sampled_pixel_text}")
if(gfx1013_sampled_pixel_inverted_lod_text STREQUAL gfx1013_sampled_pixel_text)
    message(FATAL_ERROR "gfx1013_sampled_pixel.cpp lost the anchor used by gfx1013_sampled_pixel_inverted_lod_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_inverted_lod/gfx1013_sampled_pixel.cpp"
    "${gfx1013_sampled_pixel_inverted_lod_text}")
add_executable(gfx1013_sampled_pixel_inverted_lod_mut tests/gfx1013_sampled_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_inverted_lod/gfx1013_sampled_pixel.cpp")
target_include_directories(gfx1013_sampled_pixel_inverted_lod_mut PRIVATE src)
target_compile_features(gfx1013_sampled_pixel_inverted_lod_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_sampled_pixel_inverted_lod_mut
    COMMAND gfx1013_sampled_pixel_inverted_lod_mut refuse_inverted_sampler_lod_limits)
set_tests_properties(gfx1013_sampled_pixel_inverted_lod_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The after-final-export guard is dropped: an instruction
# after the MRT1 export is accepted instead of refused, so
# refuse_instruction_after_final_export fails on acceptance
# (the program then reaches s_endpgm with both exports done).
string(REPLACE "require(!done,\"instruction after final export\");" ""
    gfx1013_sampled_pixel_after_final_export_text "${gfx1013_sampled_pixel_text}")
if(gfx1013_sampled_pixel_after_final_export_text STREQUAL gfx1013_sampled_pixel_text)
    message(FATAL_ERROR "gfx1013_sampled_pixel.cpp lost the anchor used by gfx1013_sampled_pixel_after_final_export_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_after_final_export/gfx1013_sampled_pixel.cpp"
    "${gfx1013_sampled_pixel_after_final_export_text}")
add_executable(gfx1013_sampled_pixel_after_final_export_mut tests/gfx1013_sampled_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_sampled_pixel_after_final_export/gfx1013_sampled_pixel.cpp")
target_include_directories(gfx1013_sampled_pixel_after_final_export_mut PRIVATE src)
target_compile_features(gfx1013_sampled_pixel_after_final_export_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_sampled_pixel_after_final_export_mut
    COMMAND gfx1013_sampled_pixel_after_final_export_mut refuse_instruction_after_final_export)
set_tests_properties(gfx1013_sampled_pixel_after_final_export_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
