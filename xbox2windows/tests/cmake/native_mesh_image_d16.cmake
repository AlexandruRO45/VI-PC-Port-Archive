if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_BIN_DIR}/dxc.exe"
        AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME native_mesh_image_d16_ir COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_mesh_image_d16_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" "${CMAKE_CURRENT_BINARY_DIR}")
    set_tests_properties(native_mesh_image_d16_ir PROPERTIES TIMEOUT 90)
endif()
