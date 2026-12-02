# Mesh small ALU forms (v_cmpx_*_f32, s_cmpk_*, s_bcnt*_i32_b32, v_min_f32, v_bfi_b32) and v_pack_b32_f16
# constant sources in the direct C++ DXIL path: IR checks and fail-closed refusals (no GPU).
if(EXISTS "${INTAKE_PYTHON}" AND TARGET compile_dxil)
    add_test(NAME native_mesh_small_alu_pack_ir
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/native_mesh_small_alu_pack_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_mesh_small_alu_pack_ir PROPERTIES TIMEOUT 600)
endif()
