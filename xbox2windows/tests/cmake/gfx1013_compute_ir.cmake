# Unit and mutation tests for x2w::decode_local_data and
# x2w::expand_gfx1013_compute (src/gfx1013_compute_ir.cpp, Refs
# #1149): the check calls both functions directly on synthetic DS
# instruction/operand words and synthetic HLSL text with #pragma
# x2w_lds / #pragma x2w_vop2 lines. No GPU, no device, no dxc.exe
# and no Windows header is needed: the check is portable C++17 and
# links only src/gfx1013_compute_ir.cpp. 83 cases: 40 valid decodes
# (16 RMW atomics, 10 reads, 6 writes, 8 read2/write2 pairs with
# exact byte_offset and data_register values), 11 decode refusals
# (GDS/mask, unsupported opcode 0x3e, and every register-tuple bound),
# 20 valid expansions (lower/uppercase hex, CRLF and missing
# trailing newline, halfword odd-address guards, d16/d16_hi
# bitfields, VOP2 literal and inline-constant forms, all 7 VOP2
# opcodes) and 12 expansion refusals (every refusal substring the
# expander throws). Opcode 0xff is a valid read_b128, not a refusal.
add_executable(gfx1013_compute_ir_check tests/gfx1013_compute_ir_check.cpp
    src/gfx1013_compute_ir.cpp)
target_include_directories(gfx1013_compute_ir_check PRIVATE src)
target_compile_features(gfx1013_compute_ir_check PRIVATE cxx_std_17)
foreach(ir_case IN ITEMS
        valid_atomic_add valid_atomic_add_return_old valid_atomic_sub
        valid_atomic_sub_return_old valid_atomic_umin valid_atomic_umin_return_old
        valid_atomic_umax valid_atomic_umax_return_old valid_atomic_and
        valid_atomic_and_return_old valid_atomic_or valid_atomic_or_return_old
        valid_atomic_xor valid_atomic_xor_return_old valid_atomic_xchg
        valid_atomic_cmp_xchg
        valid_read_b32 valid_read_i8 valid_read_u8 valid_read_i16 valid_read_u16
        valid_read_u16_d16 valid_read_u16_d16_hi valid_read_b64 valid_read_b96
        valid_read_b128
        valid_write_b32 valid_write_b8 valid_write_b16 valid_write_b64
        valid_write_b96 valid_write_b128
        valid_write2_pair1 valid_write2_pair1_stride64 valid_read2_pair1
        valid_read2_pair1_stride64 valid_write2_pair2 valid_write2_pair2_stride64
        valid_read2_pair2 valid_read2_pair2_stride64
        refuse_gds_bit_set refuse_bad_mask refuse_unsupported_opcode_3e
        refuse_read_b64_dst_overflow refuse_read_nonzero_data0 refuse_read_nonzero_data1
        refuse_write_unexpected_dst refuse_atomic_unexpected_dst
        refuse_write_unexpected_data1 refuse_write_b64_data0_overflow
        refuse_write2_pair2_data1_overflow
        expand_lds_lowercase expand_lds_uppercase expand_lds_crlf_no_trailing_newline
        expand_store_b16_odd_guard expand_store_b8_no_guard expand_read_u16_odd_guard
        expand_read_i8_sign_extend expand_read_u16_d16 expand_read_u16_d16_hi
        expand_vop2_8digit expand_vop2_literal expand_vop2_literal_uppercase
        expand_vop2_inline_constants expand_vop2_inline_negative expand_vop2_opcodes
        expand_vop2_leading_space expand_atomic_add_return_old expand_cmp_xchg
        expand_write2_pair1 expand_passthrough
        refuse_unknown_pragma refuse_lds_bad_length refuse_vop2_bad_length
        refuse_vop2_bad_separator refuse_invalid_compute_word_vop2
        refuse_invalid_compute_word_lds refuse_vop2_literal_missing
        refuse_vop2_literal_unexpected refuse_vop2_word31 refuse_vop2_source_zero
        refuse_vop2_source_209 refuse_vop2_unsupported_opcode)
    add_test(NAME gfx1013_compute_ir_${ir_case}
        COMMAND gfx1013_compute_ir_check ${ir_case})
endforeach()
add_test(NAME gfx1013_compute_ir_all COMMAND gfx1013_compute_ir_check)
set_tests_properties(gfx1013_compute_ir_valid_atomic_add
    gfx1013_compute_ir_valid_atomic_add_return_old gfx1013_compute_ir_valid_atomic_sub
    gfx1013_compute_ir_valid_atomic_sub_return_old gfx1013_compute_ir_valid_atomic_umin
    gfx1013_compute_ir_valid_atomic_umin_return_old gfx1013_compute_ir_valid_atomic_umax
    gfx1013_compute_ir_valid_atomic_umax_return_old gfx1013_compute_ir_valid_atomic_and
    gfx1013_compute_ir_valid_atomic_and_return_old gfx1013_compute_ir_valid_atomic_or
    gfx1013_compute_ir_valid_atomic_or_return_old gfx1013_compute_ir_valid_atomic_xor
    gfx1013_compute_ir_valid_atomic_xor_return_old gfx1013_compute_ir_valid_atomic_xchg
    gfx1013_compute_ir_valid_atomic_cmp_xchg
    gfx1013_compute_ir_valid_read_b32 gfx1013_compute_ir_valid_read_i8
    gfx1013_compute_ir_valid_read_u8 gfx1013_compute_ir_valid_read_i16
    gfx1013_compute_ir_valid_read_u16 gfx1013_compute_ir_valid_read_u16_d16
    gfx1013_compute_ir_valid_read_u16_d16_hi gfx1013_compute_ir_valid_read_b64
    gfx1013_compute_ir_valid_read_b96 gfx1013_compute_ir_valid_read_b128
    gfx1013_compute_ir_valid_write_b32 gfx1013_compute_ir_valid_write_b8
    gfx1013_compute_ir_valid_write_b16 gfx1013_compute_ir_valid_write_b64
    gfx1013_compute_ir_valid_write_b96 gfx1013_compute_ir_valid_write_b128
    gfx1013_compute_ir_valid_write2_pair1 gfx1013_compute_ir_valid_write2_pair1_stride64
    gfx1013_compute_ir_valid_read2_pair1 gfx1013_compute_ir_valid_read2_pair1_stride64
    gfx1013_compute_ir_valid_write2_pair2 gfx1013_compute_ir_valid_write2_pair2_stride64
    gfx1013_compute_ir_valid_read2_pair2 gfx1013_compute_ir_valid_read2_pair2_stride64
    gfx1013_compute_ir_refuse_gds_bit_set gfx1013_compute_ir_refuse_bad_mask
    gfx1013_compute_ir_refuse_unsupported_opcode_3e
    gfx1013_compute_ir_refuse_read_b64_dst_overflow
    gfx1013_compute_ir_refuse_read_nonzero_data0 gfx1013_compute_ir_refuse_read_nonzero_data1
    gfx1013_compute_ir_refuse_write_unexpected_dst
    gfx1013_compute_ir_refuse_atomic_unexpected_dst
    gfx1013_compute_ir_refuse_write_unexpected_data1
    gfx1013_compute_ir_refuse_write_b64_data0_overflow
    gfx1013_compute_ir_refuse_write2_pair2_data1_overflow
    gfx1013_compute_ir_expand_lds_lowercase gfx1013_compute_ir_expand_lds_uppercase
    gfx1013_compute_ir_expand_lds_crlf_no_trailing_newline
    gfx1013_compute_ir_expand_store_b16_odd_guard gfx1013_compute_ir_expand_store_b8_no_guard
    gfx1013_compute_ir_expand_read_u16_odd_guard gfx1013_compute_ir_expand_read_i8_sign_extend
    gfx1013_compute_ir_expand_read_u16_d16 gfx1013_compute_ir_expand_read_u16_d16_hi
    gfx1013_compute_ir_expand_vop2_8digit gfx1013_compute_ir_expand_vop2_literal
    gfx1013_compute_ir_expand_vop2_literal_uppercase
    gfx1013_compute_ir_expand_vop2_inline_constants
    gfx1013_compute_ir_expand_vop2_inline_negative gfx1013_compute_ir_expand_vop2_opcodes
    gfx1013_compute_ir_expand_vop2_leading_space
    gfx1013_compute_ir_expand_atomic_add_return_old gfx1013_compute_ir_expand_cmp_xchg
    gfx1013_compute_ir_expand_write2_pair1 gfx1013_compute_ir_expand_passthrough
    gfx1013_compute_ir_refuse_unknown_pragma gfx1013_compute_ir_refuse_lds_bad_length
    gfx1013_compute_ir_refuse_vop2_bad_length gfx1013_compute_ir_refuse_vop2_bad_separator
    gfx1013_compute_ir_refuse_invalid_compute_word_vop2
    gfx1013_compute_ir_refuse_invalid_compute_word_lds
    gfx1013_compute_ir_refuse_vop2_literal_missing
    gfx1013_compute_ir_refuse_vop2_literal_unexpected gfx1013_compute_ir_refuse_vop2_word31
    gfx1013_compute_ir_refuse_vop2_source_zero gfx1013_compute_ir_refuse_vop2_source_209
    gfx1013_compute_ir_refuse_vop2_unsupported_opcode
    gfx1013_compute_ir_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/gfx1013_compute_ir.cpp with one guard dropped, and runs
# the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gfx1013_compute_ir.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx1013_compute_ir.cpp" gfx1013_compute_ir_text)

# (a) The GDS/mask check never fires: an instruction with a GDS bit
# set decodes as a plain read_b32, so refuse_gds_bit_set fails on
# acceptance.
string(REPLACE "if ((instruction & 0xfc030000u) != 0xd8000000u)" "if (false)"
    gfx1013_compute_ir_gds_mask_text "${gfx1013_compute_ir_text}")
if(gfx1013_compute_ir_gds_mask_text STREQUAL gfx1013_compute_ir_text)
    message(FATAL_ERROR "gfx1013_compute_ir.cpp lost the anchor used by gfx1013_compute_ir_gds_mask_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_gds_mask/gfx1013_compute_ir.cpp"
    "${gfx1013_compute_ir_gds_mask_text}")
add_executable(gfx1013_compute_ir_gds_mask_mut tests/gfx1013_compute_ir_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_gds_mask/gfx1013_compute_ir.cpp")
target_include_directories(gfx1013_compute_ir_gds_mask_mut PRIVATE src)
target_compile_features(gfx1013_compute_ir_gds_mask_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_compute_ir_gds_mask_mut
    COMMAND gfx1013_compute_ir_gds_mask_mut refuse_gds_bit_set)
set_tests_properties(gfx1013_compute_ir_gds_mask_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The unsupported-opcode throw becomes a break: opcode 0x3e
# decodes as a plain one-word access, so refuse_unsupported_opcode_3e
# fails on acceptance.
string(REPLACE "throw UnsupportedComputeShader(\"unsupported local DS opcode \" + std::to_string(op));" "break;"
    gfx1013_compute_ir_unsupported_opcode_text "${gfx1013_compute_ir_text}")
if(gfx1013_compute_ir_unsupported_opcode_text STREQUAL gfx1013_compute_ir_text)
    message(FATAL_ERROR "gfx1013_compute_ir.cpp lost the anchor used by gfx1013_compute_ir_unsupported_opcode_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_unsupported_opcode/gfx1013_compute_ir.cpp"
    "${gfx1013_compute_ir_unsupported_opcode_text}")
add_executable(gfx1013_compute_ir_unsupported_opcode_mut tests/gfx1013_compute_ir_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_unsupported_opcode/gfx1013_compute_ir.cpp")
target_include_directories(gfx1013_compute_ir_unsupported_opcode_mut PRIVATE src)
target_compile_features(gfx1013_compute_ir_unsupported_opcode_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_compute_ir_unsupported_opcode_mut
    COMMAND gfx1013_compute_ir_unsupported_opcode_mut refuse_unsupported_opcode_3e)
set_tests_properties(gfx1013_compute_ir_unsupported_opcode_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The read destination bound is off by one: a read_b64 into v255
# (255 + 2 > 257 is false) is accepted, so
# refuse_read_b64_dst_overflow fails on acceptance.
string(REPLACE "dst + access.count > 256" "dst + access.count > 257"
    gfx1013_compute_ir_register_tuple_text "${gfx1013_compute_ir_text}")
if(gfx1013_compute_ir_register_tuple_text STREQUAL gfx1013_compute_ir_text)
    message(FATAL_ERROR "gfx1013_compute_ir.cpp lost the anchor used by gfx1013_compute_ir_register_tuple_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_register_tuple/gfx1013_compute_ir.cpp"
    "${gfx1013_compute_ir_register_tuple_text}")
add_executable(gfx1013_compute_ir_register_tuple_mut tests/gfx1013_compute_ir_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_register_tuple/gfx1013_compute_ir.cpp")
target_include_directories(gfx1013_compute_ir_register_tuple_mut PRIVATE src)
target_compile_features(gfx1013_compute_ir_register_tuple_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_compute_ir_register_tuple_mut
    COMMAND gfx1013_compute_ir_register_tuple_mut refuse_read_b64_dst_overflow)
set_tests_properties(gfx1013_compute_ir_register_tuple_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The unsupported-VOP2-opcode throw becomes a zero expression:
# opcode 0 expands to "v5 = 0u" instead of refusing, so
# refuse_vop2_unsupported_opcode fails on acceptance.
string(REPLACE "throw std::runtime_error(\"unsupported VOP2 opcode\");" "expr = \"0u\";"
    gfx1013_compute_ir_vop2_opcode_text "${gfx1013_compute_ir_text}")
if(gfx1013_compute_ir_vop2_opcode_text STREQUAL gfx1013_compute_ir_text)
    message(FATAL_ERROR "gfx1013_compute_ir.cpp lost the anchor used by gfx1013_compute_ir_vop2_opcode_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_vop2_opcode/gfx1013_compute_ir.cpp"
    "${gfx1013_compute_ir_vop2_opcode_text}")
add_executable(gfx1013_compute_ir_vop2_opcode_mut tests/gfx1013_compute_ir_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_vop2_opcode/gfx1013_compute_ir.cpp")
target_include_directories(gfx1013_compute_ir_vop2_opcode_mut PRIVATE src)
target_compile_features(gfx1013_compute_ir_vop2_opcode_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_compute_ir_vop2_opcode_mut
    COMMAND gfx1013_compute_ir_vop2_opcode_mut refuse_vop2_unsupported_opcode)
set_tests_properties(gfx1013_compute_ir_vop2_opcode_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The negative inline-constant mapping is reversed: 193..208 map
# to src0 - 192u (1..16) instead of 192u - src0 (the two's-complement
# bit patterns), so expand_vop2_inline_negative fails on the wrong
# literal.
string(REPLACE "192u - src0" "src0 - 192u"
    gfx1013_compute_ir_inline_negative_text "${gfx1013_compute_ir_text}")
if(gfx1013_compute_ir_inline_negative_text STREQUAL gfx1013_compute_ir_text)
    message(FATAL_ERROR "gfx1013_compute_ir.cpp lost the anchor used by gfx1013_compute_ir_inline_negative_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_inline_negative/gfx1013_compute_ir.cpp"
    "${gfx1013_compute_ir_inline_negative_text}")
add_executable(gfx1013_compute_ir_inline_negative_mut tests/gfx1013_compute_ir_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_ir_inline_negative/gfx1013_compute_ir.cpp")
target_include_directories(gfx1013_compute_ir_inline_negative_mut PRIVATE src)
target_compile_features(gfx1013_compute_ir_inline_negative_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_compute_ir_inline_negative_mut
    COMMAND gfx1013_compute_ir_inline_negative_mut expand_vop2_inline_negative)
set_tests_properties(gfx1013_compute_ir_inline_negative_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
