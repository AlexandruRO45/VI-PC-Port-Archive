if(TARGET compile_dxil AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME native_mesh_packed_rows_vcc_ir COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_mesh_packed_rows_vcc_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_mesh_packed_rows_vcc_ir PROPERTIES TIMEOUT 60)
    add_test(NAME native_mesh_packed_order_dxil COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_mesh_packed_rows_vcc_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" --order)
    set_tests_properties(native_mesh_packed_order_dxil PROPERTIES TIMEOUT 60)
endif()
