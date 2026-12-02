if(EXISTS "${INTAKE_PYTHON}" AND TARGET compile_dxil AND TARGET startup_indirect_draw_indexed
   AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME startup_mesh86_indexed_raw_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/startup_mesh86_indexed_raw_check.py"
            "$<TARGET_FILE:startup_indirect_draw_indexed>" "${DXC_BIN_DIR}" ${adapter})
        set_tests_properties(startup_mesh86_indexed_raw_${adapter} PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
    endforeach()
endif()
