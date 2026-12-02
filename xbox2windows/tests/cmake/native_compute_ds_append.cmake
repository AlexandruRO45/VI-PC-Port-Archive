if(TARGET compile_dxil AND TARGET native_store_replay AND TARGET offscreen_check AND
   EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME native_compute_ds_append_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_compute_ds_append_check.py" controls
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_compute_ds_append_controls PROPERTIES TIMEOUT 60)
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME native_compute_ds_append_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/native_compute_ds_append_check.py" ${adapter}
            "$<TARGET_FILE:native_store_replay>" "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}")
        set_tests_properties(native_compute_ds_append_${adapter} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    endforeach()
endif()
