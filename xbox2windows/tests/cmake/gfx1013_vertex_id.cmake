# Unit and mutation tests for x2w::translate_gfx1013_vertex_id and
# x2w::translate_gfx1013_buffered_vertex (src/gfx1013_vertex_id.cpp,
# Refs #1149): the check calls both functions directly on synthetic
# gfx1013 vertex programs built word by word. No GPU, no device, no
# dxc.exe and no Windows header is needed: the check is portable
# C++17 and links only src/gfx1013_vertex_id.cpp. 54 cases: 11 valid
# unbuffered programs (inline ints 128..192, negative ints 193..208,
# float constants 240..247, literal 255, v_mov / v_cvt_f32_i32 /
# v_lshlrev / v_and / d54b FMA, export masks with disabled lanes as
# 0.0, prefetch/priority skips, param1 absent), 15 valid buffered
# programs (ud3, s_mov_b32 / s_mov_b64, s_or_b32 vertex high,
# s_load_dwordx4 on the vb table and root tables 0/1,
# s_load_dwordx16, 2- and 3-dword vertex loads, v_rsqrt_f32, d503
# add modifiers, VOP2 opcodes 3, 4, 5, 8, 37 and 43, param1 export
# with exact bindings, buffered FMA negation, clause/waitcnt skips)
# and 28 refusals, each pinning the exact "<reason> at vertex byte
# <addr>" text. Selector 248 and 254 are both refused as unsupported
# input selectors, and the FMA modifier refusal is pinned in both
# its buffered (0x18000000) and unbuffered (0xf8000000) forms.
add_executable(gfx1013_vertex_id_check tests/gfx1013_vertex_id_check.cpp
    src/gfx1013_vertex_id.cpp)
target_include_directories(gfx1013_vertex_id_check PRIVATE src)
target_compile_features(gfx1013_vertex_id_check PRIVATE cxx_std_17)
foreach(vertex_case IN ITEMS
        valid_unbuffered_minimal valid_inline_ints valid_negative_ints
        valid_float_constants valid_v_mov_cvt valid_v_lshl_and
        valid_fma_unbuffered valid_export_disabled_lanes
        valid_prefetch_priority valid_param1_absent
        valid_export_param0_mask1
        valid_buffered_ud3_cbuffer valid_s_mov_b32_ud1 valid_s_mov_b64_pair
        valid_s_or_vertex_high valid_s_load_table0
        valid_s_load_table1_offset32 valid_s_load_dwordx16
        valid_vertex_tbuffer_2dword valid_vertex_buffer_3dword valid_v_rsqrt
        valid_d503_add_neg valid_vop2_all valid_param1_present
        valid_buffered_fma_neg valid_clause_waitcnt
        refuse_truncated_instruction refuse_undefined_vgpr
        refuse_unresolved_scalar_input
        refuse_unsupported_input_selector_248
        refuse_unsupported_input_selector_254
        refuse_invalid_buffer_descriptor_range
        refuse_unexpected_buffer_descriptor
        refuse_overwritten_buffer_descriptor
        refuse_unsupported_scalar_load_offset
        refuse_scalar_load_register_range
        refuse_expected_vertex_stream_zero refuse_unresolved_root_table
        refuse_unsupported_vertex_load_operands
        refuse_vertex_load_destination_range
        refuse_invalid_scalar_destination refuse_unsupported_scalar_pair
        refuse_unsupported_scalar_move
        refuse_unsupported_vertex_address_high_word
        refuse_unsupported_add_modifiers
        refuse_unsupported_fma_modifiers_buffered
        refuse_unsupported_fma_modifiers_unbuffered
        refuse_duplicate_vertex_export
        refuse_unexpected_disabled_export_operand refuse_incomplete_exports
        refuse_trailing_instructions refuse_unsupported_vertex_instruction
        refuse_missing_endpgm refuse_param1_unbuffered)
    add_test(NAME gfx1013_vertex_id_${vertex_case}
        COMMAND gfx1013_vertex_id_check ${vertex_case})
endforeach()
add_test(NAME gfx1013_vertex_id_all COMMAND gfx1013_vertex_id_check)
set_tests_properties(gfx1013_vertex_id_valid_unbuffered_minimal
    gfx1013_vertex_id_valid_inline_ints gfx1013_vertex_id_valid_negative_ints
    gfx1013_vertex_id_valid_float_constants gfx1013_vertex_id_valid_v_mov_cvt
    gfx1013_vertex_id_valid_v_lshl_and gfx1013_vertex_id_valid_fma_unbuffered
    gfx1013_vertex_id_valid_export_disabled_lanes
    gfx1013_vertex_id_valid_prefetch_priority gfx1013_vertex_id_valid_param1_absent
    gfx1013_vertex_id_valid_export_param0_mask1
    gfx1013_vertex_id_valid_buffered_ud3_cbuffer
    gfx1013_vertex_id_valid_s_mov_b32_ud1 gfx1013_vertex_id_valid_s_mov_b64_pair
    gfx1013_vertex_id_valid_s_or_vertex_high gfx1013_vertex_id_valid_s_load_table0
    gfx1013_vertex_id_valid_s_load_table1_offset32
    gfx1013_vertex_id_valid_s_load_dwordx16
    gfx1013_vertex_id_valid_vertex_tbuffer_2dword
    gfx1013_vertex_id_valid_vertex_buffer_3dword gfx1013_vertex_id_valid_v_rsqrt
    gfx1013_vertex_id_valid_d503_add_neg gfx1013_vertex_id_valid_vop2_all
    gfx1013_vertex_id_valid_param1_present gfx1013_vertex_id_valid_buffered_fma_neg
    gfx1013_vertex_id_valid_clause_waitcnt
    gfx1013_vertex_id_refuse_truncated_instruction
    gfx1013_vertex_id_refuse_undefined_vgpr
    gfx1013_vertex_id_refuse_unresolved_scalar_input
    gfx1013_vertex_id_refuse_unsupported_input_selector_248
    gfx1013_vertex_id_refuse_unsupported_input_selector_254
    gfx1013_vertex_id_refuse_invalid_buffer_descriptor_range
    gfx1013_vertex_id_refuse_unexpected_buffer_descriptor
    gfx1013_vertex_id_refuse_overwritten_buffer_descriptor
    gfx1013_vertex_id_refuse_unsupported_scalar_load_offset
    gfx1013_vertex_id_refuse_scalar_load_register_range
    gfx1013_vertex_id_refuse_expected_vertex_stream_zero
    gfx1013_vertex_id_refuse_unresolved_root_table
    gfx1013_vertex_id_refuse_unsupported_vertex_load_operands
    gfx1013_vertex_id_refuse_vertex_load_destination_range
    gfx1013_vertex_id_refuse_invalid_scalar_destination
    gfx1013_vertex_id_refuse_unsupported_scalar_pair
    gfx1013_vertex_id_refuse_unsupported_scalar_move
    gfx1013_vertex_id_refuse_unsupported_vertex_address_high_word
    gfx1013_vertex_id_refuse_unsupported_add_modifiers
    gfx1013_vertex_id_refuse_unsupported_fma_modifiers_buffered
    gfx1013_vertex_id_refuse_unsupported_fma_modifiers_unbuffered
    gfx1013_vertex_id_refuse_duplicate_vertex_export
    gfx1013_vertex_id_refuse_unexpected_disabled_export_operand
    gfx1013_vertex_id_refuse_incomplete_exports
    gfx1013_vertex_id_refuse_trailing_instructions
    gfx1013_vertex_id_refuse_unsupported_vertex_instruction
    gfx1013_vertex_id_refuse_missing_endpgm gfx1013_vertex_id_refuse_param1_unbuffered
    gfx1013_vertex_id_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/gfx1013_vertex_id.cpp with one guard dropped, and runs
# the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gfx1013_vertex_id.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx1013_vertex_id.cpp" gfx1013_vertex_id_text)

# (a) The overwritten-descriptor check never fires: a descriptor
# whose second word was overwritten with the ud1 value still loads,
# so refuse_overwritten_buffer_descriptor fails on acceptance.
string(REPLACE "if (part.kind != Kind::desc || part.table != first.table || part.offset != first.offset + 4 * i)"
    "if (false)"
    gfx1013_vertex_id_overwritten_buffer_descriptor_text "${gfx1013_vertex_id_text}")
if(gfx1013_vertex_id_overwritten_buffer_descriptor_text STREQUAL gfx1013_vertex_id_text)
    message(FATAL_ERROR "gfx1013_vertex_id.cpp lost the anchor used by gfx1013_vertex_id_overwritten_buffer_descriptor_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_overwritten_buffer_descriptor/gfx1013_vertex_id.cpp"
    "${gfx1013_vertex_id_overwritten_buffer_descriptor_text}")
add_executable(gfx1013_vertex_id_overwritten_buffer_descriptor_mut tests/gfx1013_vertex_id_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_overwritten_buffer_descriptor/gfx1013_vertex_id.cpp")
target_include_directories(gfx1013_vertex_id_overwritten_buffer_descriptor_mut PRIVATE src)
target_compile_features(gfx1013_vertex_id_overwritten_buffer_descriptor_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_vertex_id_overwritten_buffer_descriptor_mut
    COMMAND gfx1013_vertex_id_overwritten_buffer_descriptor_mut refuse_overwritten_buffer_descriptor)
set_tests_properties(gfx1013_vertex_id_overwritten_buffer_descriptor_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The root-table offset check never fires: a root-table load
# with offset 16 (16 % 32 != 0) is accepted, so
# refuse_unresolved_root_table fails on acceptance.
string(REPLACE " || offset % 32" ""
    gfx1013_vertex_id_unresolved_root_table_text "${gfx1013_vertex_id_text}")
if(gfx1013_vertex_id_unresolved_root_table_text STREQUAL gfx1013_vertex_id_text)
    message(FATAL_ERROR "gfx1013_vertex_id.cpp lost the anchor used by gfx1013_vertex_id_unresolved_root_table_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_unresolved_root_table/gfx1013_vertex_id.cpp"
    "${gfx1013_vertex_id_unresolved_root_table_text}")
add_executable(gfx1013_vertex_id_unresolved_root_table_mut tests/gfx1013_vertex_id_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_unresolved_root_table/gfx1013_vertex_id.cpp")
target_include_directories(gfx1013_vertex_id_unresolved_root_table_mut PRIVATE src)
target_compile_features(gfx1013_vertex_id_unresolved_root_table_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_vertex_id_unresolved_root_table_mut
    COMMAND gfx1013_vertex_id_unresolved_root_table_mut refuse_unresolved_root_table)
set_tests_properties(gfx1013_vertex_id_unresolved_root_table_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The unbuffered FMA mask widens to the buffered mask: an
# unbuffered FMA with negation bit 29 set is accepted, so
# refuse_unsupported_fma_modifiers_unbuffered fails on acceptance.
string(REPLACE "args & (buffered ? 0x18000000u : 0xf8000000u)" "args & 0x18000000u"
    gfx1013_vertex_id_fma_modifiers_text "${gfx1013_vertex_id_text}")
if(gfx1013_vertex_id_fma_modifiers_text STREQUAL gfx1013_vertex_id_text)
    message(FATAL_ERROR "gfx1013_vertex_id.cpp lost the anchor used by gfx1013_vertex_id_fma_modifiers_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_fma_modifiers/gfx1013_vertex_id.cpp"
    "${gfx1013_vertex_id_fma_modifiers_text}")
add_executable(gfx1013_vertex_id_fma_modifiers_mut tests/gfx1013_vertex_id_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_fma_modifiers/gfx1013_vertex_id.cpp")
target_include_directories(gfx1013_vertex_id_fma_modifiers_mut PRIVATE src)
target_compile_features(gfx1013_vertex_id_fma_modifiers_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_vertex_id_fma_modifiers_mut
    COMMAND gfx1013_vertex_id_fma_modifiers_mut refuse_unsupported_fma_modifiers_unbuffered)
set_tests_properties(gfx1013_vertex_id_fma_modifiers_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The disabled-export-operand check never fires: a param0
# export with a disabled lane naming v1 instead of 128 is accepted,
# so refuse_unexpected_disabled_export_operand fails on acceptance.
string(REPLACE "if (reg != 128) fail(\"unexpected disabled export operand\");" "if (false) fail(\"unexpected disabled export operand\");"
    gfx1013_vertex_id_disabled_export_text "${gfx1013_vertex_id_text}")
if(gfx1013_vertex_id_disabled_export_text STREQUAL gfx1013_vertex_id_text)
    message(FATAL_ERROR "gfx1013_vertex_id.cpp lost the anchor used by gfx1013_vertex_id_disabled_export_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_disabled_export/gfx1013_vertex_id.cpp"
    "${gfx1013_vertex_id_disabled_export_text}")
add_executable(gfx1013_vertex_id_disabled_export_mut tests/gfx1013_vertex_id_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_disabled_export/gfx1013_vertex_id.cpp")
target_include_directories(gfx1013_vertex_id_disabled_export_mut PRIVATE src)
target_compile_features(gfx1013_vertex_id_disabled_export_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_vertex_id_disabled_export_mut
    COMMAND gfx1013_vertex_id_disabled_export_mut refuse_unexpected_disabled_export_operand)
set_tests_properties(gfx1013_vertex_id_disabled_export_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The trailing-instructions check never fires: a word after
# s_endpgm is accepted, so refuse_trailing_instructions fails on
# acceptance.
string(REPLACE "if (!position || !parameters[0] || pc != code.size())" "if (!position || !parameters[0])"
    gfx1013_vertex_id_trailing_instructions_text "${gfx1013_vertex_id_text}")
if(gfx1013_vertex_id_trailing_instructions_text STREQUAL gfx1013_vertex_id_text)
    message(FATAL_ERROR "gfx1013_vertex_id.cpp lost the anchor used by gfx1013_vertex_id_trailing_instructions_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_trailing_instructions/gfx1013_vertex_id.cpp"
    "${gfx1013_vertex_id_trailing_instructions_text}")
add_executable(gfx1013_vertex_id_trailing_instructions_mut tests/gfx1013_vertex_id_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_vertex_id_trailing_instructions/gfx1013_vertex_id.cpp")
target_include_directories(gfx1013_vertex_id_trailing_instructions_mut PRIVATE src)
target_compile_features(gfx1013_vertex_id_trailing_instructions_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_vertex_id_trailing_instructions_mut
    COMMAND gfx1013_vertex_id_trailing_instructions_mut refuse_trailing_instructions)
set_tests_properties(gfx1013_vertex_id_trailing_instructions_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
