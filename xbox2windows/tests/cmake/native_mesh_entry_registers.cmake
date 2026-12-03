if(EXISTS "${INTAKE_PYTHON}" AND TARGET compile_dxil AND DXC_EXECUTABLE)
    add_test(NAME native_mesh_entry_registers_ir
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/native_mesh_entry_registers_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_mesh_entry_registers_ir PROPERTIES TIMEOUT 60)
endif()
