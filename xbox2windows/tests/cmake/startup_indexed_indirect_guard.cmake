# D3D12 cs_5_0 dispatch + boundary tests for x2w_startup::indexed_indirect_guard
# (src/startup_stubs/indexed_indirect_guard.h, Refs #1149, #2252): two valid draws
# (u16 high/low halves, u32 negative base) and ten refusals (argument
# alignment/size, element size, index alignment, count bounds, instance
# count, start instance, negative-base underflow, positive-base overflow,
# vertex out of bounds). The verified buffer is cleared to a sentinel before
# each dispatch; a valid draw writes exact words 0..6, a refusal writes only
# word 0 (0).
add_executable(startup_indexed_indirect_guard_check tests/startup_indexed_indirect_guard_check.cpp
    tests/xmem_test_device.h)
target_include_directories(startup_indexed_indirect_guard_check PRIVATE src)
target_compile_features(startup_indexed_indirect_guard_check PRIVATE cxx_std_17)
target_link_libraries(startup_indexed_indirect_guard_check PRIVATE d3d12 dxgi d3dcompiler)
foreach(guard_adapter IN ITEMS warp hardware)
    add_test(NAME startup_indexed_indirect_guard_${guard_adapter}
        COMMAND startup_indexed_indirect_guard_check ${guard_adapter})
endforeach()
set_tests_properties(startup_indexed_indirect_guard_warp startup_indexed_indirect_guard_hardware
    PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)

# Mutation controls, mirroring era_physical_owns_last_page_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of indexed_indirect_guard.h with one targeted edit, and runs the case
# that edit must flip. Each control must fail (WILL_FAIL TRUE); a control
# that passes means its guard is untested. The edits keep the shader
# compiling, so a control fails because the guard accepts the bad draw, not
# because D3DCompile fails: dropping "(arg_offset & 3)" takes its "|| " with
# it, and the other drops take their separator too.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/indexed_indirect_guard.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/indexed_indirect_guard.h" indexed_indirect_guard_text)

# (a) Dropping the argument-alignment clause: an arg_offset of 2 must be
# accepted, so refuse_arg_align fails.
string(REPLACE "(arg_offset & 3) || " "" indexed_indirect_guard_arg_align_text
    "${indexed_indirect_guard_text}")
if(indexed_indirect_guard_arg_align_text STREQUAL indexed_indirect_guard_text)
    message(FATAL_ERROR "indexed_indirect_guard.h lost the anchor used by startup_indexed_indirect_guard_arg_align_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_arg_align/startup_stubs/indexed_indirect_guard.h"
    "${indexed_indirect_guard_arg_align_text}")
add_executable(startup_indexed_indirect_guard_arg_align_mut tests/startup_indexed_indirect_guard_check.cpp
    tests/xmem_test_device.h)
target_include_directories(startup_indexed_indirect_guard_arg_align_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_arg_align")
target_include_directories(startup_indexed_indirect_guard_arg_align_mut PRIVATE src)
target_compile_features(startup_indexed_indirect_guard_arg_align_mut PRIVATE cxx_std_17)
target_link_libraries(startup_indexed_indirect_guard_arg_align_mut PRIVATE d3d12 dxgi d3dcompiler)
add_test(NAME startup_indexed_indirect_guard_arg_align_mut
    COMMAND startup_indexed_indirect_guard_arg_align_mut warp refuse_arg_align)
set_tests_properties(startup_indexed_indirect_guard_arg_align_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) Dropping the start-instance clause: a start instance of 1 must be
# accepted, so refuse_start_instance fails.
string(REPLACE "|| start_instance" "" indexed_indirect_guard_start_inst_text
    "${indexed_indirect_guard_text}")
if(indexed_indirect_guard_start_inst_text STREQUAL indexed_indirect_guard_text)
    message(FATAL_ERROR "indexed_indirect_guard.h lost the anchor used by startup_indexed_indirect_guard_start_inst_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_start_inst/startup_stubs/indexed_indirect_guard.h"
    "${indexed_indirect_guard_start_inst_text}")
add_executable(startup_indexed_indirect_guard_start_inst_mut tests/startup_indexed_indirect_guard_check.cpp
    tests/xmem_test_device.h)
target_include_directories(startup_indexed_indirect_guard_start_inst_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_start_inst")
target_include_directories(startup_indexed_indirect_guard_start_inst_mut PRIVATE src)
target_compile_features(startup_indexed_indirect_guard_start_inst_mut PRIVATE cxx_std_17)
target_link_libraries(startup_indexed_indirect_guard_start_inst_mut PRIVATE d3d12 dxgi d3dcompiler)
add_test(NAME startup_indexed_indirect_guard_start_inst_mut
    COMMAND startup_indexed_indirect_guard_start_inst_mut warp refuse_start_instance)
set_tests_properties(startup_indexed_indirect_guard_start_inst_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Dropping the negative-base underflow clause: base -5 with index 2
# wraps to 0xFFFFFFFD, which is below the UINT_MAX vertex count, so only
# the dropped clause refuses it and refuse_neg_base_underflow fails.
string(REPLACE "(base < 0 && adjusted > idx) || " "" indexed_indirect_guard_neg_underflow_text
    "${indexed_indirect_guard_text}")
if(indexed_indirect_guard_neg_underflow_text STREQUAL indexed_indirect_guard_text)
    message(FATAL_ERROR "indexed_indirect_guard.h lost the anchor used by startup_indexed_indirect_guard_neg_underflow_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_neg_underflow/startup_stubs/indexed_indirect_guard.h"
    "${indexed_indirect_guard_neg_underflow_text}")
add_executable(startup_indexed_indirect_guard_neg_underflow_mut tests/startup_indexed_indirect_guard_check.cpp
    tests/xmem_test_device.h)
target_include_directories(startup_indexed_indirect_guard_neg_underflow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_neg_underflow")
target_include_directories(startup_indexed_indirect_guard_neg_underflow_mut PRIVATE src)
target_compile_features(startup_indexed_indirect_guard_neg_underflow_mut PRIVATE cxx_std_17)
target_link_libraries(startup_indexed_indirect_guard_neg_underflow_mut PRIVATE d3d12 dxgi d3dcompiler)
add_test(NAME startup_indexed_indirect_guard_neg_underflow_mut
    COMMAND startup_indexed_indirect_guard_neg_underflow_mut warp refuse_neg_base_underflow)
set_tests_properties(startup_indexed_indirect_guard_neg_underflow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Reading the low half always: the first index of valid_u16_high_low
# lives in the high half of word 0, whose low half is 0xBEEF (>= vertices),
# so the valid draw is refused and valid_u16_high_low fails.
string(REPLACE "(idx >> ((at & 2) * 8)) & 65535" "(idx & 65535)" indexed_indirect_guard_u16_shift_text
    "${indexed_indirect_guard_text}")
if(indexed_indirect_guard_u16_shift_text STREQUAL indexed_indirect_guard_text)
    message(FATAL_ERROR "indexed_indirect_guard.h lost the anchor used by startup_indexed_indirect_guard_u16_shift_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_u16_shift/startup_stubs/indexed_indirect_guard.h"
    "${indexed_indirect_guard_u16_shift_text}")
add_executable(startup_indexed_indirect_guard_u16_shift_mut tests/startup_indexed_indirect_guard_check.cpp
    tests/xmem_test_device.h)
target_include_directories(startup_indexed_indirect_guard_u16_shift_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_u16_shift")
target_include_directories(startup_indexed_indirect_guard_u16_shift_mut PRIVATE src)
target_compile_features(startup_indexed_indirect_guard_u16_shift_mut PRIVATE cxx_std_17)
target_link_libraries(startup_indexed_indirect_guard_u16_shift_mut PRIVATE d3d12 dxgi d3dcompiler)
add_test(NAME startup_indexed_indirect_guard_u16_shift_mut
    COMMAND startup_indexed_indirect_guard_u16_shift_mut warp valid_u16_high_low)
set_tests_properties(startup_indexed_indirect_guard_u16_shift_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) Dropping the vertices clause: adjusted indices 2, 3, 4 with 3 vertices
# must be accepted, so refuse_vertex_oob fails.
string(REPLACE "|| adjusted >= vertices" "" indexed_indirect_guard_vertex_oob_text
    "${indexed_indirect_guard_text}")
if(indexed_indirect_guard_vertex_oob_text STREQUAL indexed_indirect_guard_text)
    message(FATAL_ERROR "indexed_indirect_guard.h lost the anchor used by startup_indexed_indirect_guard_vertex_oob_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_vertex_oob/startup_stubs/indexed_indirect_guard.h"
    "${indexed_indirect_guard_vertex_oob_text}")
add_executable(startup_indexed_indirect_guard_vertex_oob_mut tests/startup_indexed_indirect_guard_check.cpp
    tests/xmem_test_device.h)
target_include_directories(startup_indexed_indirect_guard_vertex_oob_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/indexed_indirect_guard_vertex_oob")
target_include_directories(startup_indexed_indirect_guard_vertex_oob_mut PRIVATE src)
target_compile_features(startup_indexed_indirect_guard_vertex_oob_mut PRIVATE cxx_std_17)
target_link_libraries(startup_indexed_indirect_guard_vertex_oob_mut PRIVATE d3d12 dxgi d3dcompiler)
add_test(NAME startup_indexed_indirect_guard_vertex_oob_mut
    COMMAND startup_indexed_indirect_guard_vertex_oob_mut warp refuse_vertex_oob)
set_tests_properties(startup_indexed_indirect_guard_vertex_oob_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
