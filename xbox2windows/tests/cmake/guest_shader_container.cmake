# Unit, refusal, and mutation tests for x2w::read_guest_shader_container,
# x2w::native_shader_identifier, GuestShaderStage::physical_user_sgpr and
# GuestShaderStage::full_precision_code (src/guest_shader_container.cpp,
# Refs #1149): the check calls the entry points directly on synthetic
# DXBC containers built in the check itself. No GPU, no device, no dxc.exe
# and no Windows header is needed: the check is portable C++17 and links
# only src/guest_shader_container.cpp (src/startup_stubs/inflate.h is
# header-only; the zlib streams are encoded as stored blocks with an
# Adler-32 trailer directly in C++, so there is no external zlib
# dependency). 69 cases: 34 valid paths pinning the exact parsed fields
# (the two V_NOP identifier halves, merged vs direct SGPR offsets,
# full-precision patching, vs/ps/ms/cs stages, HASH, PSV0 mesh stride
# max vs threads[0] fallback, ISGN/ISG1/OSGN/OSG1 signatures, XDAT tag
# 13 filtering, 0xdeadbeefdeadbeef empty FSSM slots, resource and input
# arrays, ps export patching with UINT32_MAX skipped and adjacent
# non-overlapping patches accepted) and 35 refusals pinning the exact
# std::runtime_error message (invalid DXBC length, invalid DXBC part
# count, shader record outside its parent, conflicting shader
# identifiers, invalid signature element count, unsupported signature
# stream, invalid shader semantic name, invalid XDAT entry count,
# unsupported native blob version, native stage size out of range for
# <16 bytes, >16MiB and cumulative >64MiB, native stage inflation
# failed, invalid FSSM header, unknown FSSM slot layout, invalid
# native register count, native instruction stream too large, invalid
# native code size, native resource layout too large, too many native
# shader attributes, invalid pixel export patch size and overlapping
# pixel export patches).
add_executable(guest_shader_container_check tests/guest_shader_container_check.cpp
    src/guest_shader_container.cpp)
target_include_directories(guest_shader_container_check PRIVATE src)
target_compile_features(guest_shader_container_check PRIVATE cxx_std_17)
foreach(guest_shader_container_case IN ITEMS
        valid_identifier_basic valid_identifier_short valid_identifier_bad_first_half
        valid_identifier_bad_second_half valid_identifier_bad_operands_bit valid_sgpr_merged
        valid_sgpr_direct valid_full_precision_patched valid_full_precision_no_exports
        valid_vs_basic valid_ps_basic valid_ms_stride_mesh_threads
        valid_ms_stride_max_vertices valid_ms_stride_max_primitives
        valid_ms_threads_fallback valid_cs_basic valid_graphics_stages valid_empty_slots
        valid_hash_wrong_size_ignored valid_psv0_small_ignored valid_xdat_tag_filter
        valid_signature_isg1 valid_signature_osgn valid_signature_empty valid_hash_same_twice
        valid_ps_export_skip_max valid_ps_export_adjacent valid_resource_arrays
        valid_vs_attributes valid_ps_attributes valid_wave32_clear valid_vgprs_masked
        valid_multiple_dxil_parts valid_ps_patch_zero_words refuse_dxbc_bad_magic
        refuse_dxbc_size_mismatch refuse_dxbc_empty refuse_dxbc_part_count
        refuse_part_offset_outside refuse_conflicting_identifiers refuse_signature_count
        refuse_signature_stream refuse_signature_name_empty refuse_signature_name_no_nul
        refuse_signature_rows_outside refuse_xdat_count refuse_xdat_chunk_outside
        refuse_xbch_version refuse_xbch_magic refuse_stage_size_small refuse_stage_size_large
        refuse_stage_size_cumulative refuse_inflation_bad_checksum
        refuse_inflation_empty_payload refuse_fssm_magic refuse_fssm_version
        refuse_fssm_size_field refuse_fssm_layout refuse_slot_record_outside
        refuse_register_count refuse_code_too_large refuse_code_empty refuse_code_unaligned
        refuse_resource_layout refuse_resource_entries_outside refuse_attributes_too_many
        refuse_pixel_patch_size refuse_pixel_patch_overlap refuse_pixel_patch_code_outside)
    add_test(NAME guest_shader_container_${guest_shader_container_case}
        COMMAND guest_shader_container_check ${guest_shader_container_case})
endforeach()
add_test(NAME guest_shader_container_all COMMAND guest_shader_container_check)
set_tests_properties(
    guest_shader_container_valid_identifier_basic guest_shader_container_valid_identifier_short
    guest_shader_container_valid_identifier_bad_first_half
    guest_shader_container_valid_identifier_bad_second_half
    guest_shader_container_valid_identifier_bad_operands_bit
    guest_shader_container_valid_sgpr_merged guest_shader_container_valid_sgpr_direct
    guest_shader_container_valid_full_precision_patched
    guest_shader_container_valid_full_precision_no_exports
    guest_shader_container_valid_vs_basic guest_shader_container_valid_ps_basic
    guest_shader_container_valid_ms_stride_mesh_threads
    guest_shader_container_valid_ms_stride_max_vertices
    guest_shader_container_valid_ms_stride_max_primitives
    guest_shader_container_valid_ms_threads_fallback guest_shader_container_valid_cs_basic
    guest_shader_container_valid_graphics_stages guest_shader_container_valid_empty_slots
    guest_shader_container_valid_hash_wrong_size_ignored
    guest_shader_container_valid_psv0_small_ignored
    guest_shader_container_valid_xdat_tag_filter guest_shader_container_valid_signature_isg1
    guest_shader_container_valid_signature_osgn guest_shader_container_valid_signature_empty
    guest_shader_container_valid_hash_same_twice
    guest_shader_container_valid_ps_export_skip_max
    guest_shader_container_valid_ps_export_adjacent
    guest_shader_container_valid_resource_arrays guest_shader_container_valid_vs_attributes
    guest_shader_container_valid_ps_attributes guest_shader_container_valid_wave32_clear
    guest_shader_container_valid_vgprs_masked
    guest_shader_container_valid_multiple_dxil_parts
    guest_shader_container_valid_ps_patch_zero_words
    guest_shader_container_refuse_dxbc_bad_magic
    guest_shader_container_refuse_dxbc_size_mismatch guest_shader_container_refuse_dxbc_empty
    guest_shader_container_refuse_dxbc_part_count
    guest_shader_container_refuse_part_offset_outside
    guest_shader_container_refuse_conflicting_identifiers
    guest_shader_container_refuse_signature_count
    guest_shader_container_refuse_signature_stream
    guest_shader_container_refuse_signature_name_empty
    guest_shader_container_refuse_signature_name_no_nul
    guest_shader_container_refuse_signature_rows_outside
    guest_shader_container_refuse_xdat_count guest_shader_container_refuse_xdat_chunk_outside
    guest_shader_container_refuse_xbch_version guest_shader_container_refuse_xbch_magic
    guest_shader_container_refuse_stage_size_small
    guest_shader_container_refuse_stage_size_large
    guest_shader_container_refuse_stage_size_cumulative
    guest_shader_container_refuse_inflation_bad_checksum
    guest_shader_container_refuse_inflation_empty_payload
    guest_shader_container_refuse_fssm_magic guest_shader_container_refuse_fssm_version
    guest_shader_container_refuse_fssm_size_field guest_shader_container_refuse_fssm_layout
    guest_shader_container_refuse_slot_record_outside
    guest_shader_container_refuse_register_count guest_shader_container_refuse_code_too_large
    guest_shader_container_refuse_code_empty guest_shader_container_refuse_code_unaligned
    guest_shader_container_refuse_resource_layout
    guest_shader_container_refuse_resource_entries_outside
    guest_shader_container_refuse_attributes_too_many
    guest_shader_container_refuse_pixel_patch_size
    guest_shader_container_refuse_pixel_patch_overlap
    guest_shader_container_refuse_pixel_patch_code_outside guest_shader_container_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/guest_shader_container.cpp with one guard dropped, and runs
# the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/guest_shader_container.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/guest_shader_container.cpp" guest_shader_container_text)

# (a) The merged-stage SGPR offset is dropped by one: ls/hs/es/gs/ms
# map logical 0 to physical 7 instead of 8, so valid_sgpr_merged
# fails on its physical_user_sgpr values.
string(REPLACE "return logical + 8;" "return logical + 7;"
    guest_shader_container_sgpr_offset_text "${guest_shader_container_text}")
if(guest_shader_container_sgpr_offset_text STREQUAL guest_shader_container_text)
    message(FATAL_ERROR "guest_shader_container.cpp lost the anchor used by guest_shader_container_sgpr_offset_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_sgpr_offset/guest_shader_container.cpp"
    "${guest_shader_container_sgpr_offset_text}")
add_executable(guest_shader_container_sgpr_offset_mut tests/guest_shader_container_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_sgpr_offset/guest_shader_container.cpp")
target_include_directories(guest_shader_container_sgpr_offset_mut PRIVATE src)
target_compile_features(guest_shader_container_sgpr_offset_mut PRIVATE cxx_std_17)
add_test(NAME guest_shader_container_sgpr_offset_mut
    COMMAND guest_shader_container_sgpr_offset_mut valid_sgpr_merged)
set_tests_properties(guest_shader_container_sgpr_offset_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The HASH identifier is read one byte late: the parsed
# identifier shifts by one byte, so valid_vs_basic fails on its
# container identifier.
string(REPLACE "std::memcpy(parsed.data(), data.data() + 4, parsed.size());" "std::memcpy(parsed.data(), data.data() + 5, parsed.size());"
    guest_shader_container_identifier_offset_text "${guest_shader_container_text}")
if(guest_shader_container_identifier_offset_text STREQUAL guest_shader_container_text)
    message(FATAL_ERROR "guest_shader_container.cpp lost the anchor used by guest_shader_container_identifier_offset_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_identifier_offset/guest_shader_container.cpp"
    "${guest_shader_container_identifier_offset_text}")
add_executable(guest_shader_container_identifier_offset_mut tests/guest_shader_container_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_identifier_offset/guest_shader_container.cpp")
target_include_directories(guest_shader_container_identifier_offset_mut PRIVATE src)
target_compile_features(guest_shader_container_identifier_offset_mut PRIVATE cxx_std_17)
add_test(NAME guest_shader_container_identifier_offset_mut
    COMMAND guest_shader_container_identifier_offset_mut valid_vs_basic)
set_tests_properties(guest_shader_container_identifier_offset_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The mesh group stride takes the minimum instead of the
# maximum: with a PSV0 thread count of 48 over 16 vertices and 8
# primitives the stride becomes 8 instead of 48, so
# valid_ms_stride_mesh_threads fails.
string(REPLACE "std::max({*mesh_threads, stage.max_vertices, stage.max_primitives})" "std::min({*mesh_threads, stage.max_vertices, stage.max_primitives})"
    guest_shader_container_mesh_stride_text "${guest_shader_container_text}")
if(guest_shader_container_mesh_stride_text STREQUAL guest_shader_container_text)
    message(FATAL_ERROR "guest_shader_container.cpp lost the anchor used by guest_shader_container_mesh_stride_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_mesh_stride/guest_shader_container.cpp"
    "${guest_shader_container_mesh_stride_text}")
add_executable(guest_shader_container_mesh_stride_mut tests/guest_shader_container_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_mesh_stride/guest_shader_container.cpp")
target_include_directories(guest_shader_container_mesh_stride_mut PRIVATE src)
target_compile_features(guest_shader_container_mesh_stride_mut PRIVATE cxx_std_17)
add_test(NAME guest_shader_container_mesh_stride_mut
    COMMAND guest_shader_container_mesh_stride_mut valid_ms_stride_mesh_threads)
set_tests_properties(guest_shader_container_mesh_stride_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The XDAT tag filter moves from 13 to 12: the tag-13 chunk
# holding the ps stage is skipped, so valid_xdat_tag_filter
# finds no stage at all.
string(REPLACE "if (u32(row, 0) == 13)" "if (u32(row, 0) == 12)"
    guest_shader_container_xdat_tag_text "${guest_shader_container_text}")
if(guest_shader_container_xdat_tag_text STREQUAL guest_shader_container_text)
    message(FATAL_ERROR "guest_shader_container.cpp lost the anchor used by guest_shader_container_xdat_tag_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_xdat_tag/guest_shader_container.cpp"
    "${guest_shader_container_xdat_tag_text}")
add_executable(guest_shader_container_xdat_tag_mut tests/guest_shader_container_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_xdat_tag/guest_shader_container.cpp")
target_include_directories(guest_shader_container_xdat_tag_mut PRIVATE src)
target_compile_features(guest_shader_container_xdat_tag_mut PRIVATE cxx_std_17)
add_test(NAME guest_shader_container_xdat_tag_mut
    COMMAND guest_shader_container_xdat_tag_mut valid_xdat_tag_filter)
set_tests_properties(guest_shader_container_xdat_tag_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The FSSM slot-layout check expects 5 instead of 6: every
# valid container now throws "unknown FSSM slot layout", so
# valid_ps_basic fails on acceptance.
string(REPLACE "if (u64(body, 0) != 6)" "if (u64(body, 0) != 5)"
    guest_shader_container_fssm_layout_text "${guest_shader_container_text}")
if(guest_shader_container_fssm_layout_text STREQUAL guest_shader_container_text)
    message(FATAL_ERROR "guest_shader_container.cpp lost the anchor used by guest_shader_container_fssm_layout_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_fssm_layout/guest_shader_container.cpp"
    "${guest_shader_container_fssm_layout_text}")
add_executable(guest_shader_container_fssm_layout_mut tests/guest_shader_container_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/guest_shader_container_fssm_layout/guest_shader_container.cpp")
target_include_directories(guest_shader_container_fssm_layout_mut PRIVATE src)
target_compile_features(guest_shader_container_fssm_layout_mut PRIVATE cxx_std_17)
add_test(NAME guest_shader_container_fssm_layout_mut
    COMMAND guest_shader_container_fssm_layout_mut valid_ps_basic)
set_tests_properties(guest_shader_container_fssm_layout_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
