# Unit and mutation tests for x2w::gfx1013::instruction
# (src/gfx1013_isa.cpp, Refs #1149): the check calls instruction()
# directly on synthetic words. No GPU, no device, no dxc.exe and no
# Windows header is needed: the check is portable C++17 and links
# only src/gfx1013_isa.cpp. The cases cover all 20 forms with exact opcode,
# size and name (including the three VOP3 fallbacks to VOPC, VOP2 and VOP1), the
# word-count extensions (VOP1/VOP2/VOPC on 233, 234, 249, 250 and
# 255; VOP2 madmk/madak/fmamk/fmaak even without src 255; SOP1/SOP2/
# SOPC on 255, including src1; SOPK s_setreg_imm32_b32; VOP3/VOP3P
# literal 255 in src0, src1 and src2), three non-zero pc slicings,
# and refusals pinning the reason code and diagnostic,
# including the pc (misaligned pc, empty/short code, truncated
# extension words, the reserved FLAT segment, and unknown 6-bit
# formats 0x39, 0x3b and 0x3f). Two-word forms (ds, flat, mubuf,
# mtbuf, mimg, smem, exp, vop3, vop3p) are supplied with a second
# word: MTBUF reads opcode bit 3 from it, MIMG NSA counts add
# further words, and a missing second word is a truncation refusal.
add_executable(gfx1013_isa_check tests/gfx1013_isa_check.cpp
    src/gfx1013_isa.cpp)
target_include_directories(gfx1013_isa_check PRIVATE src)
target_compile_features(gfx1013_isa_check PRIVATE cxx_std_17)
foreach(isa_case IN ITEMS
        valid_vop1_mov valid_vop2_add valid_vopc_cmp valid_sop1_mov valid_sop2_add valid_sopc_cmp
        valid_sopp_endpgm valid_sopk_movk valid_vintrp_p1 valid_vop3p_pk_add valid_vop3_native valid_vop3_fallback_vopc
        valid_vop3_fallback_vop2 valid_vop3_fallback_vop1 valid_ds_add valid_flat_load valid_scratch_load
        valid_global_load valid_mubuf_load valid_mtbuf_load valid_mtbuf_bit3 valid_mimg_load valid_mimg_bit7
        valid_mimg_nsa1 valid_mimg_nsa2 valid_mimg_nsa3 valid_smem_load valid_exp valid_vop1_ext_233
        valid_vop1_ext_234 valid_vop1_ext_249 valid_vop1_ext_250 valid_vop1_ext_255 valid_vop2_ext_233 valid_vop2_ext_234
        valid_vop2_ext_249 valid_vop2_ext_250 valid_vop2_ext_255 valid_vopc_ext_233 valid_vopc_ext_234 valid_vopc_ext_249
        valid_vopc_ext_250 valid_vopc_ext_255 valid_vop2_madmk valid_vop2_madak valid_vop2_fmamk valid_vop2_fmaak
        valid_sop1_src255 valid_sop2_src0_255 valid_sop2_src1_255 valid_sopc_src0_255 valid_sopc_src1_255 valid_sopk_setreg_imm32
        valid_vop3_literal_src0 valid_vop3_literal_src1 valid_vop3_literal_src2 valid_vop3p_literal_src0 valid_vop3p_literal_src1 valid_vop3p_literal_src2
        valid_pc_offset_vop1 valid_pc_offset_mimg_nsa2 valid_pc_offset_vop3_literal refuse_pc_misaligned_1 refuse_pc_misaligned_2 refuse_pc_misaligned_6
        refuse_empty_code refuse_short_code refuse_truncated_vop3 refuse_truncated_vop2_src255 refuse_truncated_vop1_src255 refuse_truncated_sop1_src255
        refuse_truncated_mimg_nsa1 refuse_truncated_mtbuf refuse_flat_reserved_segment refuse_flat_reserved_segment_pc8 refuse_unknown_format_39 refuse_unknown_format_3b
        refuse_unknown_format_3f refuse_unknown_format_30_pc4 refuse_unknown_vop3 refuse_unknown_vopc_sdwa)
    add_test(NAME gfx1013_isa_${isa_case}
        COMMAND gfx1013_isa_check ${isa_case})
endforeach()
add_test(NAME gfx1013_isa_all COMMAND gfx1013_isa_check)
set_tests_properties(gfx1013_isa_valid_vop1_mov gfx1013_isa_valid_vop2_add
    gfx1013_isa_valid_vopc_cmp gfx1013_isa_valid_sop1_mov gfx1013_isa_valid_sop2_add
    gfx1013_isa_valid_sopc_cmp gfx1013_isa_valid_sopp_endpgm gfx1013_isa_valid_sopk_movk
    gfx1013_isa_valid_vintrp_p1 gfx1013_isa_valid_vop3p_pk_add gfx1013_isa_valid_vop3_native
    gfx1013_isa_valid_vop3_fallback_vopc gfx1013_isa_valid_vop3_fallback_vop2
    gfx1013_isa_valid_vop3_fallback_vop1
    gfx1013_isa_valid_ds_add gfx1013_isa_valid_flat_load gfx1013_isa_valid_scratch_load
    gfx1013_isa_valid_global_load gfx1013_isa_valid_mubuf_load gfx1013_isa_valid_mtbuf_load
    gfx1013_isa_valid_mtbuf_bit3 gfx1013_isa_valid_mimg_load gfx1013_isa_valid_mimg_bit7
    gfx1013_isa_valid_mimg_nsa1 gfx1013_isa_valid_mimg_nsa2 gfx1013_isa_valid_mimg_nsa3
    gfx1013_isa_valid_smem_load gfx1013_isa_valid_exp gfx1013_isa_valid_vop1_ext_233
    gfx1013_isa_valid_vop1_ext_234 gfx1013_isa_valid_vop1_ext_249 gfx1013_isa_valid_vop1_ext_250
    gfx1013_isa_valid_vop1_ext_255 gfx1013_isa_valid_vop2_ext_233 gfx1013_isa_valid_vop2_ext_234
    gfx1013_isa_valid_vop2_ext_249 gfx1013_isa_valid_vop2_ext_250 gfx1013_isa_valid_vop2_ext_255
    gfx1013_isa_valid_vopc_ext_233 gfx1013_isa_valid_vopc_ext_234 gfx1013_isa_valid_vopc_ext_249
    gfx1013_isa_valid_vopc_ext_250 gfx1013_isa_valid_vopc_ext_255 gfx1013_isa_valid_vop2_madmk
    gfx1013_isa_valid_vop2_madak gfx1013_isa_valid_vop2_fmamk gfx1013_isa_valid_vop2_fmaak
    gfx1013_isa_valid_sop1_src255 gfx1013_isa_valid_sop2_src0_255 gfx1013_isa_valid_sop2_src1_255
    gfx1013_isa_valid_sopc_src0_255 gfx1013_isa_valid_sopc_src1_255
    gfx1013_isa_valid_sopk_setreg_imm32 gfx1013_isa_valid_vop3_literal_src0
    gfx1013_isa_valid_vop3_literal_src1 gfx1013_isa_valid_vop3_literal_src2
    gfx1013_isa_valid_vop3p_literal_src0 gfx1013_isa_valid_vop3p_literal_src1
    gfx1013_isa_valid_vop3p_literal_src2 gfx1013_isa_valid_pc_offset_vop1
    gfx1013_isa_valid_pc_offset_mimg_nsa2 gfx1013_isa_valid_pc_offset_vop3_literal
    gfx1013_isa_refuse_pc_misaligned_1 gfx1013_isa_refuse_pc_misaligned_2
    gfx1013_isa_refuse_pc_misaligned_6 gfx1013_isa_refuse_empty_code
    gfx1013_isa_refuse_short_code gfx1013_isa_refuse_truncated_vop3
    gfx1013_isa_refuse_truncated_vop2_src255 gfx1013_isa_refuse_truncated_vop1_src255
    gfx1013_isa_refuse_truncated_sop1_src255 gfx1013_isa_refuse_truncated_mimg_nsa1
    gfx1013_isa_refuse_truncated_mtbuf gfx1013_isa_refuse_flat_reserved_segment
    gfx1013_isa_refuse_flat_reserved_segment_pc8 gfx1013_isa_refuse_unknown_format_39
    gfx1013_isa_refuse_unknown_format_3b gfx1013_isa_refuse_unknown_format_3f
    gfx1013_isa_refuse_unknown_format_30_pc4 gfx1013_isa_refuse_unknown_vop3 gfx1013_isa_refuse_unknown_vopc_sdwa
    gfx1013_isa_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/gfx1013_isa.cpp with one guard dropped, and runs the
# case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gfx1013_isa.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx1013_isa.cpp" gfx1013_isa_text)

# (a) MTBUF opcode bit 3 is dropped: an MTBUF whose second word has
# bit 21 set decodes as opcode 0 (tbuffer_load_format_x) instead of
# opcode 8 (tbuffer_load_format_d16_x), so valid_mtbuf_bit3 fails on
# the wrong name.
string(REPLACE " | ((word(1) >> 18) & 8)" "" gfx1013_isa_mtbuf_bit3_text
    "${gfx1013_isa_text}")
if(gfx1013_isa_mtbuf_bit3_text STREQUAL gfx1013_isa_text)
    message(FATAL_ERROR "gfx1013_isa.cpp lost the anchor used by gfx1013_isa_mtbuf_bit3_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_mtbuf_bit3/gfx1013_isa.cpp"
    "${gfx1013_isa_mtbuf_bit3_text}")
add_executable(gfx1013_isa_mtbuf_bit3_mut tests/gfx1013_isa_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_mtbuf_bit3/gfx1013_isa.cpp")
target_include_directories(gfx1013_isa_mtbuf_bit3_mut PRIVATE src)
target_compile_features(gfx1013_isa_mtbuf_bit3_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_isa_mtbuf_bit3_mut
    COMMAND gfx1013_isa_mtbuf_bit3_mut valid_mtbuf_bit3)
set_tests_properties(gfx1013_isa_mtbuf_bit3_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The MIMG NSA extra words are dropped: an MIMG with NSA 3
# decodes as 8 bytes instead of 20, so valid_mimg_nsa3 fails on the
# wrong size.
string(REPLACE "count += (a >> 1) & 3;" "count += 0;" gfx1013_isa_mimg_nsa_text
    "${gfx1013_isa_text}")
if(gfx1013_isa_mimg_nsa_text STREQUAL gfx1013_isa_text)
    message(FATAL_ERROR "gfx1013_isa.cpp lost the anchor used by gfx1013_isa_mimg_nsa_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_mimg_nsa/gfx1013_isa.cpp"
    "${gfx1013_isa_mimg_nsa_text}")
add_executable(gfx1013_isa_mimg_nsa_mut tests/gfx1013_isa_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_mimg_nsa/gfx1013_isa.cpp")
target_include_directories(gfx1013_isa_mimg_nsa_mut PRIVATE src)
target_compile_features(gfx1013_isa_mimg_nsa_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_isa_mimg_nsa_mut
    COMMAND gfx1013_isa_mimg_nsa_mut valid_mimg_nsa3)
set_tests_properties(gfx1013_isa_mimg_nsa_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The VOP3 name fallbacks are dropped: a VOP3 opcode below 0x100
# no longer falls back to VOPC, one in 0x100..0x13f no longer falls
# back to VOP2, and one in 0x180..0x1ff no longer falls back to
# VOP1, so valid_vop3_fallback_vop2 fails with an unknown opcode.
string(REPLACE "if (form == Form::vop3 && name.empty()) {" "if (false) {"
    gfx1013_isa_vop3_fallback_text "${gfx1013_isa_text}")
if(gfx1013_isa_vop3_fallback_text STREQUAL gfx1013_isa_text)
    message(FATAL_ERROR "gfx1013_isa.cpp lost the anchor used by gfx1013_isa_vop3_fallback_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_vop3_fallback/gfx1013_isa.cpp"
    "${gfx1013_isa_vop3_fallback_text}")
add_executable(gfx1013_isa_vop3_fallback_mut tests/gfx1013_isa_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_vop3_fallback/gfx1013_isa.cpp")
target_include_directories(gfx1013_isa_vop3_fallback_mut PRIVATE src)
target_compile_features(gfx1013_isa_vop3_fallback_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_isa_vop3_fallback_mut
    COMMAND gfx1013_isa_vop3_fallback_mut valid_vop3_fallback_vop2)
set_tests_properties(gfx1013_isa_vop3_fallback_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The VOP2 madmk extension is dropped: v_madmk_f32 with src 0
# decodes as 4 bytes instead of 8, so valid_vop2_madmk fails on the
# wrong size.
string(REPLACE "name.find(\"madmk\") != name.npos || " "" gfx1013_isa_vop2_madmk_text
    "${gfx1013_isa_text}")
if(gfx1013_isa_vop2_madmk_text STREQUAL gfx1013_isa_text)
    message(FATAL_ERROR "gfx1013_isa.cpp lost the anchor used by gfx1013_isa_vop2_madmk_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_vop2_madmk/gfx1013_isa.cpp"
    "${gfx1013_isa_vop2_madmk_text}")
add_executable(gfx1013_isa_vop2_madmk_mut tests/gfx1013_isa_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_vop2_madmk/gfx1013_isa.cpp")
target_include_directories(gfx1013_isa_vop2_madmk_mut PRIVATE src)
target_compile_features(gfx1013_isa_vop2_madmk_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_isa_vop2_madmk_mut
    COMMAND gfx1013_isa_vop2_madmk_mut valid_vop2_madmk)
set_tests_properties(gfx1013_isa_vop2_madmk_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The reserved FLAT segment throw is dropped: a FLAT word with
# segment 3 decodes as flat instead of refusing, so
# refuse_flat_reserved_segment fails on acceptance.
string(REPLACE "if (segment == 3)" "if (false)" gfx1013_isa_flat_segment_text
    "${gfx1013_isa_text}")
if(gfx1013_isa_flat_segment_text STREQUAL gfx1013_isa_text)
    message(FATAL_ERROR "gfx1013_isa.cpp lost the anchor used by gfx1013_isa_flat_segment_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_flat_segment/gfx1013_isa.cpp"
    "${gfx1013_isa_flat_segment_text}")
add_executable(gfx1013_isa_flat_segment_mut tests/gfx1013_isa_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_isa_flat_segment/gfx1013_isa.cpp")
target_include_directories(gfx1013_isa_flat_segment_mut PRIVATE src)
target_compile_features(gfx1013_isa_flat_segment_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_isa_flat_segment_mut
    COMMAND gfx1013_isa_flat_segment_mut refuse_flat_reserved_segment)
set_tests_properties(gfx1013_isa_flat_segment_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
