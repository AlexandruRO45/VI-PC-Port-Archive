if(EXISTS "${INTAKE_PYTHON}" AND TARGET compile_dxil AND EXISTS "${DXC_BIN_DIR}/dxc.exe"
        AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME native_mesh_buffer_load_format_ir
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/native_mesh_buffer_load_format_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_mesh_buffer_load_format_ir PROPERTIES TIMEOUT 120)
endif()
