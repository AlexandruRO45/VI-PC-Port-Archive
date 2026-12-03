if(EXISTS "${INTAKE_PYTHON}" AND TARGET compile_dxil)
    add_test(NAME native_mesh_heap_provenance_smem_ir COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_mesh_heap_provenance_smem_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
endif()
