# Refusal and mutation tests for x2w::replay_group_clear
# (src/gfx1013_compute_clear.cpp, Refs #1149): the check calls the replay
# directly on synthetic req_<key>.c67 requests built in per-case
# temporary directories, with the root signature serialized by
# D3D12SerializeVersionedRootSignature. No GPU, no device and no dxc.exe
# is needed. Five valid programs (sorted/deduped clears, two descriptor
# tables, a non-zero entry offset, prefetch/clause/waitcnt no-ops, and a
# descriptor invalidation followed by a valid rewrite) and 33 refusals
# (entry layout, root signature shape, and every instruction guard in
# the replay loop, each pinning its exact runtime_error substring).
# The check links only d3d12: gfx1013_compute_clear.cpp needs
# D3D12CreateVersionedRootSignatureDeserializer and the check itself
# needs D3D12SerializeVersionedRootSignature, both in d3d12.lib, and
# shader_compute_request.cpp needs no Windows library.
add_executable(gfx1013_compute_clear_check tests/gfx1013_compute_clear_check.cpp
    src/gfx1013_compute_clear.cpp src/shader_compute_request.cpp)
target_include_directories(gfx1013_compute_clear_check PRIVATE src)
target_compile_features(gfx1013_compute_clear_check PRIVATE cxx_std_17)
target_link_libraries(gfx1013_compute_clear_check PRIVATE d3d12)
foreach(clear_case IN ITEMS
        valid_sorted_dedup valid_two_parameters valid_entry_offset valid_noop_words
        valid_descriptor_rewrite
        refuse_entry_offset_unaligned refuse_group_not_256 refuse_group_zero_dim
        refuse_sa24_wrong refuse_root_invalid refuse_root_one_param refuse_root_three_params
        refuse_root_cbv_param refuse_root_srv_param refuse_mov_bad_dst refuse_mov_unknown_src
        refuse_mov_descriptor_src refuse_load_unaligned_dst refuse_load_dst_too_high
        refuse_load_bad_imm refuse_load_non_table refuse_load_nonzero_hi
        refuse_s_and_wrong_literal refuse_s_and_non_tg_size_src refuse_lshr_wrong_imm
        refuse_lshr_dst_255 refuse_mbcnt_lo_wrong_operands refuse_mbcnt_lo_wrong_src
        refuse_mbcnt_hi_wrong_operands refuse_mbcnt_hi_wrong_src refuse_store_wrong_args
        refuse_store_offset_16 refuse_store_non_descriptor refuse_store_wrong_bin
        refuse_store_wrong_zero refuse_zero_clears refuse_truncated refuse_truncated_load_imm)
    add_test(NAME gfx1013_compute_clear_${clear_case}
        COMMAND gfx1013_compute_clear_check ${clear_case})
endforeach()
add_test(NAME gfx1013_compute_clear_all COMMAND gfx1013_compute_clear_check)
set_tests_properties(gfx1013_compute_clear_valid_sorted_dedup gfx1013_compute_clear_valid_two_parameters
    gfx1013_compute_clear_valid_entry_offset gfx1013_compute_clear_valid_noop_words
    gfx1013_compute_clear_valid_descriptor_rewrite gfx1013_compute_clear_refuse_entry_offset_unaligned
    gfx1013_compute_clear_refuse_group_not_256 gfx1013_compute_clear_refuse_group_zero_dim
    gfx1013_compute_clear_refuse_sa24_wrong gfx1013_compute_clear_refuse_root_invalid
    gfx1013_compute_clear_refuse_root_one_param gfx1013_compute_clear_refuse_root_three_params
    gfx1013_compute_clear_refuse_root_cbv_param gfx1013_compute_clear_refuse_root_srv_param
    gfx1013_compute_clear_refuse_mov_bad_dst gfx1013_compute_clear_refuse_mov_unknown_src
    gfx1013_compute_clear_refuse_mov_descriptor_src gfx1013_compute_clear_refuse_load_unaligned_dst
    gfx1013_compute_clear_refuse_load_dst_too_high gfx1013_compute_clear_refuse_load_bad_imm
    gfx1013_compute_clear_refuse_load_non_table gfx1013_compute_clear_refuse_load_nonzero_hi
    gfx1013_compute_clear_refuse_s_and_wrong_literal gfx1013_compute_clear_refuse_s_and_non_tg_size_src
    gfx1013_compute_clear_refuse_lshr_wrong_imm gfx1013_compute_clear_refuse_lshr_dst_255
    gfx1013_compute_clear_refuse_mbcnt_lo_wrong_operands gfx1013_compute_clear_refuse_mbcnt_lo_wrong_src
    gfx1013_compute_clear_refuse_mbcnt_hi_wrong_operands gfx1013_compute_clear_refuse_mbcnt_hi_wrong_src
    gfx1013_compute_clear_refuse_store_wrong_args gfx1013_compute_clear_refuse_store_offset_16
    gfx1013_compute_clear_refuse_store_non_descriptor gfx1013_compute_clear_refuse_store_wrong_bin
    gfx1013_compute_clear_refuse_store_wrong_zero gfx1013_compute_clear_refuse_zero_clears
    gfx1013_compute_clear_refuse_truncated gfx1013_compute_clear_refuse_truncated_load_imm
    gfx1013_compute_clear_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/gfx1013_compute_clear.cpp with one guard dropped, and runs
# the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested. The edits
# keep the replay compiling and the request well-formed, so a control
# fails because the replay accepts (or mis-refuses) the bad program, not
# because the build or the request key fails: the entry-offset mutant
# still throws for odd offsets but accepts offset 2, whose misaligned
# first word refuses at byte 2 instead of "unaligned entry offset".
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/gfx1013_compute_clear.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/gfx1013_compute_clear.cpp" gfx1013_compute_clear_text)

# (a) The entry-offset alignment check accepts even offsets: offset 2
# no longer throws "unaligned entry offset", so
# refuse_entry_offset_unaligned fails on the wrong refusal.
string(REPLACE "if(entry_offset%4)" "if(entry_offset%2)" gfx1013_compute_clear_entry_offset_text
    "${gfx1013_compute_clear_text}")
if(gfx1013_compute_clear_entry_offset_text STREQUAL gfx1013_compute_clear_text)
    message(FATAL_ERROR "gfx1013_compute_clear.cpp lost the anchor used by gfx1013_compute_clear_entry_offset_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_entry_offset/gfx1013_compute_clear.cpp"
    "${gfx1013_compute_clear_entry_offset_text}")
add_executable(gfx1013_compute_clear_entry_offset_mut tests/gfx1013_compute_clear_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_entry_offset/gfx1013_compute_clear.cpp"
    src/shader_compute_request.cpp)
target_include_directories(gfx1013_compute_clear_entry_offset_mut PRIVATE src)
target_compile_features(gfx1013_compute_clear_entry_offset_mut PRIVATE cxx_std_17)
target_link_libraries(gfx1013_compute_clear_entry_offset_mut PRIVATE d3d12)
add_test(NAME gfx1013_compute_clear_entry_offset_mut
    COMMAND gfx1013_compute_clear_entry_offset_mut refuse_entry_offset_unaligned)
set_tests_properties(gfx1013_compute_clear_entry_offset_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The sa[24] layout check is dropped: a state block with dword 6
# equal to 0 is accepted, so refuse_sa24_wrong fails on acceptance.
string(REPLACE " || read<uint32_t>(sa,24)!=((6u<<1)|(1u<<10))" "" gfx1013_compute_clear_sa24_text
    "${gfx1013_compute_clear_text}")
if(gfx1013_compute_clear_sa24_text STREQUAL gfx1013_compute_clear_text)
    message(FATAL_ERROR "gfx1013_compute_clear.cpp lost the anchor used by gfx1013_compute_clear_sa24_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_sa24/gfx1013_compute_clear.cpp"
    "${gfx1013_compute_clear_sa24_text}")
add_executable(gfx1013_compute_clear_sa24_mut tests/gfx1013_compute_clear_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_sa24/gfx1013_compute_clear.cpp"
    src/shader_compute_request.cpp)
target_include_directories(gfx1013_compute_clear_sa24_mut PRIVATE src)
target_compile_features(gfx1013_compute_clear_sa24_mut PRIVATE cxx_std_17)
target_link_libraries(gfx1013_compute_clear_sa24_mut PRIVATE d3d12)
add_test(NAME gfx1013_compute_clear_sa24_mut
    COMMAND gfx1013_compute_clear_sa24_mut refuse_sa24_wrong)
set_tests_properties(gfx1013_compute_clear_sa24_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The s_and_b32 literal check is inverted: a literal of 0xfc1 is
# accepted and the program clears, so refuse_s_and_wrong_literal fails
# on acceptance.
string(REPLACE "word()==0xfc0" "word()!=0xfc0" gfx1013_compute_clear_s_and_literal_text
    "${gfx1013_compute_clear_text}")
if(gfx1013_compute_clear_s_and_literal_text STREQUAL gfx1013_compute_clear_text)
    message(FATAL_ERROR "gfx1013_compute_clear.cpp lost the anchor used by gfx1013_compute_clear_s_and_literal_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_s_and_literal/gfx1013_compute_clear.cpp"
    "${gfx1013_compute_clear_s_and_literal_text}")
add_executable(gfx1013_compute_clear_s_and_literal_mut tests/gfx1013_compute_clear_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_s_and_literal/gfx1013_compute_clear.cpp"
    src/shader_compute_request.cpp)
target_include_directories(gfx1013_compute_clear_s_and_literal_mut PRIVATE src)
target_compile_features(gfx1013_compute_clear_s_and_literal_mut PRIVATE cxx_std_17)
target_link_libraries(gfx1013_compute_clear_s_and_literal_mut PRIVATE d3d12)
add_test(NAME gfx1013_compute_clear_s_and_literal_mut
    COMMAND gfx1013_compute_clear_s_and_literal_mut refuse_s_and_wrong_literal)
set_tests_properties(gfx1013_compute_clear_s_and_literal_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The buffer-store offset alignment check is inverted: a descriptor
# at offset 16 is accepted and stored, so refuse_store_offset_16 fails
# on acceptance.
string(REPLACE " && !(resource.offset%32)" " && (resource.offset%32)"
    gfx1013_compute_clear_store_offset_text "${gfx1013_compute_clear_text}")
if(gfx1013_compute_clear_store_offset_text STREQUAL gfx1013_compute_clear_text)
    message(FATAL_ERROR "gfx1013_compute_clear.cpp lost the anchor used by gfx1013_compute_clear_store_offset_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_store_offset/gfx1013_compute_clear.cpp"
    "${gfx1013_compute_clear_store_offset_text}")
add_executable(gfx1013_compute_clear_store_offset_mut tests/gfx1013_compute_clear_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_store_offset/gfx1013_compute_clear.cpp"
    src/shader_compute_request.cpp)
target_include_directories(gfx1013_compute_clear_store_offset_mut PRIVATE src)
target_compile_features(gfx1013_compute_clear_store_offset_mut PRIVATE cxx_std_17)
target_link_libraries(gfx1013_compute_clear_store_offset_mut PRIVATE d3d12)
add_test(NAME gfx1013_compute_clear_store_offset_mut
    COMMAND gfx1013_compute_clear_store_offset_mut refuse_store_offset_16)
set_tests_properties(gfx1013_compute_clear_store_offset_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The empty-stores check only fires for more than one store: a
# program with no clears returns empty bindings instead of throwing
# "compute program has no clears", so refuse_zero_clears fails.
string(REPLACE "if(stores.empty())" "if(stores.size()>1)" gfx1013_compute_clear_empty_stores_text
    "${gfx1013_compute_clear_text}")
if(gfx1013_compute_clear_empty_stores_text STREQUAL gfx1013_compute_clear_text)
    message(FATAL_ERROR "gfx1013_compute_clear.cpp lost the anchor used by gfx1013_compute_clear_empty_stores_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_empty_stores/gfx1013_compute_clear.cpp"
    "${gfx1013_compute_clear_empty_stores_text}")
add_executable(gfx1013_compute_clear_empty_stores_mut tests/gfx1013_compute_clear_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/gfx1013_compute_clear_empty_stores/gfx1013_compute_clear.cpp"
    src/shader_compute_request.cpp)
target_include_directories(gfx1013_compute_clear_empty_stores_mut PRIVATE src)
target_compile_features(gfx1013_compute_clear_empty_stores_mut PRIVATE cxx_std_17)
target_link_libraries(gfx1013_compute_clear_empty_stores_mut PRIVATE d3d12)
add_test(NAME gfx1013_compute_clear_empty_stores_mut
    COMMAND gfx1013_compute_clear_empty_stores_mut refuse_zero_clears)
set_tests_properties(gfx1013_compute_clear_empty_stores_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
