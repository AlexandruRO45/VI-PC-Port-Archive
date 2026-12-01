if(TARGET compile_dxil AND TARGET native_store_replay AND EXISTS "${INTAKE_PYTHON}" AND
   EXISTS "${DXC_BIN_DIR}/dxc.exe" AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND
   EXISTS "${DXC_BIN_DIR}/dxil.dll")
    foreach(mode IN ITEMS controls warp hardware)
        add_test(NAME native_execz_join_mask_${mode} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_execz_join_mask_check.py" ${mode}
            "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:native_store_replay>" "${DXC_BIN_DIR}")
    endforeach()
    set_tests_properties(native_execz_join_mask_controls PROPERTIES TIMEOUT 120)
    set_tests_properties(native_execz_join_mask_warp native_execz_join_mask_hardware
        PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
