if(EXISTS "${INTAKE_PYTHON}" AND TARGET compile_dxil)
    add_test(NAME native_mesh_cmpx_lt_u32_ir
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_mesh_cmpx_lt_u32_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_mesh_cmpx_lt_u32_ir PROPERTIES TIMEOUT 60)
endif()
