# Portable C++17 unit and mutation tests for x2w::DxilModule
# (src/dxil_module.h, Refs #1149): resource handles (sorting,
# static-handle deduplication, distinct spaces, indexed offsets,
# cbuffer/component props, the +4096 UAV and +32768 comparison
# kind adjustments, and all six incompatible-binding mismatches),
# descriptor-heap and sampler-heap handles, loop-dependency
# convergence (cyclic multi-hop, the rasterizer bit 128, and
# merging two sources), finish_compute entry properties (the
# >8 UAV slot 0x8000 flag, uses_wave, features, validator_minor
# and llvm.ident), and graphics signatures with the ViewID
# bit matrix (UINT_MAX rows, used == 0 vs != 0, multi-word
# stride, gs/ms trailing zeros, and all five invalid-signature
# refusals). No device is needed: the check is header-only
# against src.
add_executable(dxil_module_check tests/dxil_module_check.cpp)
target_include_directories(dxil_module_check PRIVATE src)
target_compile_features(dxil_module_check PRIVATE cxx_std_17)
foreach(dxil_module_case IN ITEMS
        handle_sorting handle_dedup_static handle_distinct_spaces
        handle_offset_reg_nonzero handle_offset_reg_zero
        handle_offset_track_inputs handle_cbuffer_props
        handle_component_width_props handle_uav_4096
        handle_comparison_32768 handle_mismatch_kind
        handle_mismatch_width handle_mismatch_component
        handle_mismatch_bytes handle_mismatch_count
        handle_mismatch_comparison handle_same_reg_diff_cls
        handle_count_range heap_handle_basic
        heap_handle_uav_nonuniform_false heap_handle_track_inputs
        heap_handle_annotate_even_empty_resources sampler_heap_handle
        loop_dependencies_cyclic_multihop loop_dependencies_rasterizer_bit
        loop_dependencies_merge_two_sources
        loop_dependencies_value_consumers finish_uav_8_clear
        finish_uav_9_set finish_uav_single_range_count9
        finish_uav_count_clamped finish_uses_wave finish_features
        finish_validator_minor finish_llvm_ident
        finish_compute_properties finish_mesh_properties
        finish_gs_properties signature_row_uint_max
        signature_used_zero_vs_nonzero signature_multiword_stride
        signature_gs_trailing signature_ms_trailing
        signature_viewid_bit refuse_signature_empty_name
        refuse_signature_invalid_char refuse_signature_row_32
        refuse_signature_width_zero
        refuse_signature_first_width_overflow)
    add_test(NAME dxil_module_${dxil_module_case}
        COMMAND dxil_module_check ${dxil_module_case})
endforeach()
add_test(NAME dxil_module_all COMMAND dxil_module_check)
set_tests_properties(
    dxil_module_handle_sorting dxil_module_handle_dedup_static
    dxil_module_handle_distinct_spaces
    dxil_module_handle_offset_reg_nonzero
    dxil_module_handle_offset_reg_zero
    dxil_module_handle_offset_track_inputs
    dxil_module_handle_cbuffer_props
    dxil_module_handle_component_width_props dxil_module_handle_uav_4096
    dxil_module_handle_comparison_32768 dxil_module_handle_mismatch_kind
    dxil_module_handle_mismatch_width dxil_module_handle_mismatch_component
    dxil_module_handle_mismatch_bytes dxil_module_handle_mismatch_count
    dxil_module_handle_mismatch_comparison
    dxil_module_handle_same_reg_diff_cls dxil_module_handle_count_range
    dxil_module_heap_handle_basic
    dxil_module_heap_handle_uav_nonuniform_false
    dxil_module_heap_handle_track_inputs
    dxil_module_heap_handle_annotate_even_empty_resources
    dxil_module_sampler_heap_handle
    dxil_module_loop_dependencies_cyclic_multihop
    dxil_module_loop_dependencies_rasterizer_bit
    dxil_module_loop_dependencies_merge_two_sources
    dxil_module_loop_dependencies_value_consumers
    dxil_module_finish_uav_8_clear dxil_module_finish_uav_9_set
    dxil_module_finish_uav_single_range_count9
    dxil_module_finish_uav_count_clamped dxil_module_finish_uses_wave
    dxil_module_finish_features dxil_module_finish_validator_minor
    dxil_module_finish_llvm_ident dxil_module_finish_compute_properties
    dxil_module_finish_mesh_properties dxil_module_finish_gs_properties
    dxil_module_signature_row_uint_max
    dxil_module_signature_used_zero_vs_nonzero
    dxil_module_signature_multiword_stride
    dxil_module_signature_gs_trailing dxil_module_signature_ms_trailing
    dxil_module_signature_viewid_bit
    dxil_module_refuse_signature_empty_name
    dxil_module_refuse_signature_invalid_char
    dxil_module_refuse_signature_row_32
    dxil_module_refuse_signature_width_zero
    dxil_module_refuse_signature_first_width_overflow dxil_module_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/dxil_module.h with one guard dropped, and runs the case
# that guard must catch. Each control must fail (WILL_FAIL TRUE); a control
# that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/dxil_module.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/dxil_module.h" dxil_module_text)

# (a) A cbuffer takes its props from component + width * 256 instead of
# bytes: handle_cbuffer_props expects props 64 and fails on 257.
string(REPLACE "const unsigned props = r.cls == 2 ? r.bytes : r.component + r.width * 256;"
    "const unsigned props = r.component + r.width * 256;"
    dxil_module_props_cbuffer_text "${dxil_module_text}")
if(dxil_module_props_cbuffer_text STREQUAL dxil_module_text)
    message(FATAL_ERROR "dxil_module.h lost the anchor used by dxil_module_props_cbuffer_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_props_cbuffer/dxil_module.h"
    "${dxil_module_props_cbuffer_text}")
add_executable(dxil_module_props_cbuffer_mut tests/dxil_module_check.cpp)
target_include_directories(dxil_module_props_cbuffer_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_props_cbuffer")
target_include_directories(dxil_module_props_cbuffer_mut PRIVATE src)
target_compile_features(dxil_module_props_cbuffer_mut PRIVATE cxx_std_17)
add_test(NAME dxil_module_props_cbuffer_mut
    COMMAND dxil_module_props_cbuffer_mut handle_cbuffer_props)
set_tests_properties(dxil_module_props_cbuffer_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) A UAV handle no longer adds 4096 to the resource kind:
# handle_uav_4096 expects kind 4107 and fails on 11.
string(REPLACE "(r.cls == 1 ? 4096 : 0)" "(r.cls == 1 ? 0 : 0)"
    dxil_module_uav_4096_text "${dxil_module_text}")
if(dxil_module_uav_4096_text STREQUAL dxil_module_text)
    message(FATAL_ERROR "dxil_module.h lost the anchor used by dxil_module_uav_4096_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_uav_4096/dxil_module.h"
    "${dxil_module_uav_4096_text}")
add_executable(dxil_module_uav_4096_mut tests/dxil_module_check.cpp)
target_include_directories(dxil_module_uav_4096_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_uav_4096")
target_include_directories(dxil_module_uav_4096_mut PRIVATE src)
target_compile_features(dxil_module_uav_4096_mut PRIVATE cxx_std_17)
add_test(NAME dxil_module_uav_4096_mut
    COMMAND dxil_module_uav_4096_mut handle_uav_4096)
set_tests_properties(dxil_module_uav_4096_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Loop-dependency propagation overwrites the destination mask
# instead of merging into it: loop_dependencies_merge_two_sources
# expects %c to hold bits 0 and 1 and fails holding only bit 1.
string(REPLACE "dest |= mask;" "dest = mask;"
    dxil_module_loop_merge_text "${dxil_module_text}")
if(dxil_module_loop_merge_text STREQUAL dxil_module_text)
    message(FATAL_ERROR "dxil_module.h lost the anchor used by dxil_module_loop_merge_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_loop_merge/dxil_module.h"
    "${dxil_module_loop_merge_text}")
add_executable(dxil_module_loop_merge_mut tests/dxil_module_check.cpp)
target_include_directories(dxil_module_loop_merge_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_loop_merge")
target_include_directories(dxil_module_loop_merge_mut PRIVATE src)
target_compile_features(dxil_module_loop_merge_mut PRIVATE cxx_std_17)
add_test(NAME dxil_module_loop_merge_mut
    COMMAND dxil_module_loop_merge_mut loop_dependencies_merge_two_sources)
set_tests_properties(dxil_module_loop_merge_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The UAV slot count clamps at 8 instead of 9: a single 9-wide
# UAV range counts 8 slots, so finish_uav_single_range_count9
# expects the 0x8000 flag and fails without it.
string(REPLACE "(std::min)(r.count, 9u)" "(std::min)(r.count, 8u)"
    dxil_module_uav_min_text "${dxil_module_text}")
if(dxil_module_uav_min_text STREQUAL dxil_module_text)
    message(FATAL_ERROR "dxil_module.h lost the anchor used by dxil_module_uav_min_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_uav_min/dxil_module.h"
    "${dxil_module_uav_min_text}")
add_executable(dxil_module_uav_min_mut tests/dxil_module_check.cpp)
target_include_directories(dxil_module_uav_min_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_uav_min")
target_include_directories(dxil_module_uav_min_mut PRIVATE src)
target_compile_features(dxil_module_uav_min_mut PRIVATE cxx_std_17)
add_test(NAME dxil_module_uav_min_mut
    COMMAND dxil_module_uav_min_mut finish_uav_single_range_count9)
set_tests_properties(dxil_module_uav_min_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) A signature row of exactly 32 is accepted instead of refused:
# refuse_signature_row_32 expects "invalid graphics signature"
# and fails when finish_compute returns a module.
string(REPLACE "(r.row >= 32 && r.row != UINT_MAX)" "(r.row > 32 && r.row != UINT_MAX)"
    dxil_module_signature_row_text "${dxil_module_text}")
if(dxil_module_signature_row_text STREQUAL dxil_module_text)
    message(FATAL_ERROR "dxil_module.h lost the anchor used by dxil_module_signature_row_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_signature_row/dxil_module.h"
    "${dxil_module_signature_row_text}")
add_executable(dxil_module_signature_row_mut tests/dxil_module_check.cpp)
target_include_directories(dxil_module_signature_row_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/dxil_module_signature_row")
target_include_directories(dxil_module_signature_row_mut PRIVATE src)
target_compile_features(dxil_module_signature_row_mut PRIVATE cxx_std_17)
add_test(NAME dxil_module_signature_row_mut
    COMMAND dxil_module_signature_row_mut refuse_signature_row_32)
set_tests_properties(dxil_module_signature_row_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
