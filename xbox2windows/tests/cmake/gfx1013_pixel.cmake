# Unit and mutation tests for x2w::translate_gfx1013_constant_pixel
# and x2w::direct_gfx1013_constant_pixel (src/gfx1013_pixel.cpp,
# Refs #1149): the check calls both entry points directly on
# synthetic programs. No GPU, no device, no dxc.exe and no Windows
# header is needed: the check is portable C++17 and links only
# src/gfx1013_pixel.cpp. 136 cases: 108 valid paths pinning the
# exact HLSL string and the exact DXIL 1.0 module (every inline
# integer 128..192, every negative inline integer 193..208, every
# inline float 240..247, twelve 32-bit literals including the
# infinities and NaN bits, VGPR copy chains and overwrites, and
# MRT0 exports selecting distinct, repeated, reversed and
# high-VGPR channels) and 28 refusals pinning the exact
# runtime_error substring "<reason> at <pc>" (the six refusals
# the translator can throw, including the truncated-program,
# unsupported-instruction, expected-final-s_endpgm, unresolved
# v_mov source, uninitialized export VGPR and missing-final
# export refusals).
add_executable(gfx1013_pixel_check tests/gfx1013_pixel_check.cpp
    src/gfx1013_pixel.cpp)
target_include_directories(gfx1013_pixel_check PRIVATE src)
target_compile_features(gfx1013_pixel_check PRIVATE cxx_std_17)
foreach(pixel_case IN ITEMS
        valid_inline_int_128 valid_inline_int_129 valid_inline_int_130 valid_inline_int_131 valid_inline_int_132
        valid_inline_int_133 valid_inline_int_134 valid_inline_int_135 valid_inline_int_136 valid_inline_int_137
        valid_inline_int_138 valid_inline_int_139 valid_inline_int_140 valid_inline_int_141 valid_inline_int_142
        valid_inline_int_143 valid_inline_int_144 valid_inline_int_145 valid_inline_int_146 valid_inline_int_147
        valid_inline_int_148 valid_inline_int_149 valid_inline_int_150 valid_inline_int_151 valid_inline_int_152
        valid_inline_int_153 valid_inline_int_154 valid_inline_int_155 valid_inline_int_156 valid_inline_int_157
        valid_inline_int_158 valid_inline_int_159 valid_inline_int_160 valid_inline_int_161 valid_inline_int_162
        valid_inline_int_163 valid_inline_int_164 valid_inline_int_165 valid_inline_int_166 valid_inline_int_167
        valid_inline_int_168 valid_inline_int_169 valid_inline_int_170 valid_inline_int_171 valid_inline_int_172
        valid_inline_int_173 valid_inline_int_174 valid_inline_int_175 valid_inline_int_176 valid_inline_int_177
        valid_inline_int_178 valid_inline_int_179 valid_inline_int_180 valid_inline_int_181 valid_inline_int_182
        valid_inline_int_183 valid_inline_int_184 valid_inline_int_185 valid_inline_int_186 valid_inline_int_187
        valid_inline_int_188 valid_inline_int_189 valid_inline_int_190 valid_inline_int_191 valid_inline_int_192
        valid_inline_neg_193 valid_inline_neg_194 valid_inline_neg_195 valid_inline_neg_196 valid_inline_neg_197
        valid_inline_neg_198 valid_inline_neg_199 valid_inline_neg_200 valid_inline_neg_201 valid_inline_neg_202
        valid_inline_neg_203 valid_inline_neg_204 valid_inline_neg_205 valid_inline_neg_206 valid_inline_neg_207
        valid_inline_neg_208 valid_inline_float_240 valid_inline_float_241 valid_inline_float_242
        valid_inline_float_243 valid_inline_float_244 valid_inline_float_245 valid_inline_float_246
        valid_inline_float_247 valid_literal_00000000 valid_literal_00000001 valid_literal_12345678
        valid_literal_3f800000 valid_literal_bf800000 valid_literal_7f800000 valid_literal_ff800000
        valid_literal_7fc00000 valid_literal_7f800001 valid_literal_80000000 valid_literal_deadbeef
        valid_literal_ffffffff valid_base_distinct valid_vgpr_copy_chain valid_vgpr_overwrite valid_export_repeated
        valid_export_swizzle valid_export_high_vgpr valid_mixed_sources refuse_truncated_single_byte
        refuse_truncated_tail_1byte refuse_truncated_tail_2byte refuse_truncated_tail_3byte
        refuse_truncated_missing_literal refuse_truncated_missing_export_sources refuse_unsupported_bad_opcode
        refuse_unsupported_endpgm_before_export refuse_unsupported_bad_opcode_after_mov
        refuse_expected_final_bad_opcode_after_export refuse_expected_final_mov_after_export
        refuse_expected_final_trailing_after_endpgm refuse_unresolved_src_0 refuse_unresolved_src_105
        refuse_unresolved_src_106 refuse_unresolved_src_127 refuse_unresolved_src_209 refuse_unresolved_src_239
        refuse_unresolved_src_248 refuse_unresolved_src_254 refuse_unresolved_src_at_4
        refuse_unresolved_uninitialized_vgpr refuse_uninitialized_export_v0 refuse_uninitialized_export_v1
        refuse_uninitialized_export_v3 refuse_missing_empty refuse_missing_mov_only refuse_missing_export_only)
    add_test(NAME gfx1013_pixel_${pixel_case}
        COMMAND gfx1013_pixel_check ${pixel_case})
endforeach()
add_test(NAME gfx1013_pixel_all COMMAND gfx1013_pixel_check)
set_tests_properties(
    gfx1013_pixel_valid_inline_int_128 gfx1013_pixel_valid_inline_int_129 gfx1013_pixel_valid_inline_int_130
    gfx1013_pixel_valid_inline_int_131 gfx1013_pixel_valid_inline_int_132 gfx1013_pixel_valid_inline_int_133
    gfx1013_pixel_valid_inline_int_134 gfx1013_pixel_valid_inline_int_135 gfx1013_pixel_valid_inline_int_136
    gfx1013_pixel_valid_inline_int_137 gfx1013_pixel_valid_inline_int_138 gfx1013_pixel_valid_inline_int_139
    gfx1013_pixel_valid_inline_int_140 gfx1013_pixel_valid_inline_int_141 gfx1013_pixel_valid_inline_int_142
    gfx1013_pixel_valid_inline_int_143 gfx1013_pixel_valid_inline_int_144 gfx1013_pixel_valid_inline_int_145
    gfx1013_pixel_valid_inline_int_146 gfx1013_pixel_valid_inline_int_147 gfx1013_pixel_valid_inline_int_148
    gfx1013_pixel_valid_inline_int_149 gfx1013_pixel_valid_inline_int_150 gfx1013_pixel_valid_inline_int_151
    gfx1013_pixel_valid_inline_int_152 gfx1013_pixel_valid_inline_int_153 gfx1013_pixel_valid_inline_int_154
    gfx1013_pixel_valid_inline_int_155 gfx1013_pixel_valid_inline_int_156 gfx1013_pixel_valid_inline_int_157
    gfx1013_pixel_valid_inline_int_158 gfx1013_pixel_valid_inline_int_159 gfx1013_pixel_valid_inline_int_160
    gfx1013_pixel_valid_inline_int_161 gfx1013_pixel_valid_inline_int_162 gfx1013_pixel_valid_inline_int_163
    gfx1013_pixel_valid_inline_int_164 gfx1013_pixel_valid_inline_int_165 gfx1013_pixel_valid_inline_int_166
    gfx1013_pixel_valid_inline_int_167 gfx1013_pixel_valid_inline_int_168 gfx1013_pixel_valid_inline_int_169
    gfx1013_pixel_valid_inline_int_170 gfx1013_pixel_valid_inline_int_171 gfx1013_pixel_valid_inline_int_172
    gfx1013_pixel_valid_inline_int_173 gfx1013_pixel_valid_inline_int_174 gfx1013_pixel_valid_inline_int_175
    gfx1013_pixel_valid_inline_int_176 gfx1013_pixel_valid_inline_int_177 gfx1013_pixel_valid_inline_int_178
    gfx1013_pixel_valid_inline_int_179 gfx1013_pixel_valid_inline_int_180 gfx1013_pixel_valid_inline_int_181
    gfx1013_pixel_valid_inline_int_182 gfx1013_pixel_valid_inline_int_183 gfx1013_pixel_valid_inline_int_184
    gfx1013_pixel_valid_inline_int_185 gfx1013_pixel_valid_inline_int_186 gfx1013_pixel_valid_inline_int_187
    gfx1013_pixel_valid_inline_int_188 gfx1013_pixel_valid_inline_int_189 gfx1013_pixel_valid_inline_int_190
    gfx1013_pixel_valid_inline_int_191 gfx1013_pixel_valid_inline_int_192 gfx1013_pixel_valid_inline_neg_193
    gfx1013_pixel_valid_inline_neg_194 gfx1013_pixel_valid_inline_neg_195 gfx1013_pixel_valid_inline_neg_196
    gfx1013_pixel_valid_inline_neg_197 gfx1013_pixel_valid_inline_neg_198 gfx1013_pixel_valid_inline_neg_199
    gfx1013_pixel_valid_inline_neg_200 gfx1013_pixel_valid_inline_neg_201 gfx1013_pixel_valid_inline_neg_202
    gfx1013_pixel_valid_inline_neg_203 gfx1013_pixel_valid_inline_neg_204 gfx1013_pixel_valid_inline_neg_205
    gfx1013_pixel_valid_inline_neg_206 gfx1013_pixel_valid_inline_neg_207 gfx1013_pixel_valid_inline_neg_208
    gfx1013_pixel_valid_inline_float_240 gfx1013_pixel_valid_inline_float_241 gfx1013_pixel_valid_inline_float_242
    gfx1013_pixel_valid_inline_float_243 gfx1013_pixel_valid_inline_float_244 gfx1013_pixel_valid_inline_float_245
    gfx1013_pixel_valid_inline_float_246 gfx1013_pixel_valid_inline_float_247 gfx1013_pixel_valid_literal_00000000
    gfx1013_pixel_valid_literal_00000001 gfx1013_pixel_valid_literal_12345678 gfx1013_pixel_valid_literal_3f800000
    gfx1013_pixel_valid_literal_bf800000 gfx1013_pixel_valid_literal_7f800000 gfx1013_pixel_valid_literal_ff800000
    gfx1013_pixel_valid_literal_7fc00000 gfx1013_pixel_valid_literal_7f800001 gfx1013_pixel_valid_literal_80000000
    gfx1013_pixel_valid_literal_deadbeef gfx1013_pixel_valid_literal_ffffffff gfx1013_pixel_valid_base_distinct
    gfx1013_pixel_valid_vgpr_copy_chain gfx1013_pixel_valid_vgpr_overwrite gfx1013_pixel_valid_export_repeated
    gfx1013_pixel_valid_export_swizzle gfx1013_pixel_valid_export_high_vgpr gfx1013_pixel_valid_mixed_sources
    gfx1013_pixel_refuse_truncated_single_byte gfx1013_pixel_refuse_truncated_tail_1byte
    gfx1013_pixel_refuse_truncated_tail_2byte gfx1013_pixel_refuse_truncated_tail_3byte
    gfx1013_pixel_refuse_truncated_missing_literal gfx1013_pixel_refuse_truncated_missing_export_sources
    gfx1013_pixel_refuse_unsupported_bad_opcode gfx1013_pixel_refuse_unsupported_endpgm_before_export
    gfx1013_pixel_refuse_unsupported_bad_opcode_after_mov gfx1013_pixel_refuse_expected_final_bad_opcode_after_export
    gfx1013_pixel_refuse_expected_final_mov_after_export gfx1013_pixel_refuse_expected_final_trailing_after_endpgm
    gfx1013_pixel_refuse_unresolved_src_0 gfx1013_pixel_refuse_unresolved_src_105
    gfx1013_pixel_refuse_unresolved_src_106 gfx1013_pixel_refuse_unresolved_src_127
    gfx1013_pixel_refuse_unresolved_src_209 gfx1013_pixel_refuse_unresolved_src_239
    gfx1013_pixel_refuse_unresolved_src_248 gfx1013_pixel_refuse_unresolved_src_254
    gfx1013_pixel_refuse_unresolved_src_at_4 gfx1013_pixel_refuse_unresolved_uninitialized_vgpr
    gfx1013_pixel_refuse_uninitialized_export_v0 gfx1013_pixel_refuse_uninitialized_export_v1
    gfx1013_pixel_refuse_uninitialized_export_v3 gfx1013_pixel_refuse_missing_empty
    gfx1013_pixel_refuse_missing_mov_only gfx1013_pixel_refuse_missing_export_only gfx1013_pixel_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/gfx1013_pixel.cpp with one guard dropped, and runs the
# case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gfx1013_pixel.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx1013_pixel.cpp" gfx1013_pixel_text)

# (a) The inline-integer offset is dropped by one: v_mov_b32 with
# src 128 decodes to 1 instead of 0, so valid_inline_int_128
# fails on its HLSL/DXIL values.
string(REPLACE "dst = src - 128;" "dst = src - 127;"
    gfx1013_pixel_inline_int_text "${gfx1013_pixel_text}")
if(gfx1013_pixel_inline_int_text STREQUAL gfx1013_pixel_text)
    message(FATAL_ERROR "gfx1013_pixel.cpp lost the anchor used by gfx1013_pixel_inline_int_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_inline_int/gfx1013_pixel.cpp"
    "${gfx1013_pixel_inline_int_text}")
add_executable(gfx1013_pixel_inline_int_mut tests/gfx1013_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_inline_int/gfx1013_pixel.cpp")
target_include_directories(gfx1013_pixel_inline_int_mut PRIVATE src)
target_compile_features(gfx1013_pixel_inline_int_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_pixel_inline_int_mut
    COMMAND gfx1013_pixel_inline_int_mut valid_inline_int_128)
set_tests_properties(gfx1013_pixel_inline_int_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The negative inline-integer offset is dropped by one:
# v_mov_b32 with src 193 decodes to 0 instead of -1, so
# valid_inline_neg_193 fails on its HLSL/DXIL values.
string(REPLACE "dst = 192u - src;" "dst = 193u - src;"
    gfx1013_pixel_inline_neg_text "${gfx1013_pixel_text}")
if(gfx1013_pixel_inline_neg_text STREQUAL gfx1013_pixel_text)
    message(FATAL_ERROR "gfx1013_pixel.cpp lost the anchor used by gfx1013_pixel_inline_neg_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_inline_neg/gfx1013_pixel.cpp"
    "${gfx1013_pixel_inline_neg_text}")
add_executable(gfx1013_pixel_inline_neg_mut tests/gfx1013_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_inline_neg/gfx1013_pixel.cpp")
target_include_directories(gfx1013_pixel_inline_neg_mut PRIVATE src)
target_compile_features(gfx1013_pixel_inline_neg_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_pixel_inline_neg_mut
    COMMAND gfx1013_pixel_inline_neg_mut valid_inline_neg_193)
set_tests_properties(gfx1013_pixel_inline_neg_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The inline-float table entry for 1.0 is replaced by 0.5:
# v_mov_b32 with src 242 decodes to 0x3f000000 instead of
# 0x3f800000, so valid_inline_float_242 fails on its HLSL/DXIL
# values.
string(REPLACE "0x3f800000, 0xbf800000," "0x3f000000, 0xbf800000,"
    gfx1013_pixel_inline_float_text "${gfx1013_pixel_text}")
if(gfx1013_pixel_inline_float_text STREQUAL gfx1013_pixel_text)
    message(FATAL_ERROR "gfx1013_pixel.cpp lost the anchor used by gfx1013_pixel_inline_float_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_inline_float/gfx1013_pixel.cpp"
    "${gfx1013_pixel_inline_float_text}")
add_executable(gfx1013_pixel_inline_float_mut tests/gfx1013_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_inline_float/gfx1013_pixel.cpp")
target_include_directories(gfx1013_pixel_inline_float_mut PRIVATE src)
target_compile_features(gfx1013_pixel_inline_float_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_pixel_inline_float_mut
    COMMAND gfx1013_pixel_inline_float_mut valid_inline_float_242)
set_tests_properties(gfx1013_pixel_inline_float_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The VGPR-copy lower bound is raised by one: v_mov_b32 with
# src 256 (copy v0) no longer copies and instead throws
# "unresolved v_mov source", so valid_vgpr_copy_chain fails.
string(REPLACE "src >= 256 && vgpr[src - 256]" "src > 256 && vgpr[src - 256]"
    gfx1013_pixel_vgpr_copy_text "${gfx1013_pixel_text}")
if(gfx1013_pixel_vgpr_copy_text STREQUAL gfx1013_pixel_text)
    message(FATAL_ERROR "gfx1013_pixel.cpp lost the anchor used by gfx1013_pixel_vgpr_copy_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_vgpr_copy/gfx1013_pixel.cpp"
    "${gfx1013_pixel_vgpr_copy_text}")
add_executable(gfx1013_pixel_vgpr_copy_mut tests/gfx1013_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_vgpr_copy/gfx1013_pixel.cpp")
target_include_directories(gfx1013_pixel_vgpr_copy_mut PRIVATE src)
target_compile_features(gfx1013_pixel_vgpr_copy_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_pixel_vgpr_copy_mut
    COMMAND gfx1013_pixel_vgpr_copy_mut valid_vgpr_copy_chain)
set_tests_properties(gfx1013_pixel_vgpr_copy_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The trailing-bytes check on s_endpgm is dropped: a program
# with words after s_endpgm returns its color instead of
# throwing "expected final s_endpgm", so
# refuse_expected_final_trailing_after_endpgm fails on acceptance.
string(REPLACE "if (op == 0xbf810000 && result.has_value() && pc == code.size())" "if (op == 0xbf810000 && result.has_value())"
    gfx1013_pixel_endpgm_trailing_text "${gfx1013_pixel_text}")
if(gfx1013_pixel_endpgm_trailing_text STREQUAL gfx1013_pixel_text)
    message(FATAL_ERROR "gfx1013_pixel.cpp lost the anchor used by gfx1013_pixel_endpgm_trailing_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_endpgm_trailing/gfx1013_pixel.cpp"
    "${gfx1013_pixel_endpgm_trailing_text}")
add_executable(gfx1013_pixel_endpgm_trailing_mut tests/gfx1013_pixel_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_pixel_endpgm_trailing/gfx1013_pixel.cpp")
target_include_directories(gfx1013_pixel_endpgm_trailing_mut PRIVATE src)
target_compile_features(gfx1013_pixel_endpgm_trailing_mut PRIVATE cxx_std_17)
add_test(NAME gfx1013_pixel_endpgm_trailing_mut
    COMMAND gfx1013_pixel_endpgm_trailing_mut refuse_expected_final_trailing_after_endpgm)
set_tests_properties(gfx1013_pixel_endpgm_trailing_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
