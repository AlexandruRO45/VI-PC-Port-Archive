if(TARGET compile_dxil AND TARGET native_pixel_ir_dump AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_w5_wqm_reentry_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_w5_wqm_reentry_check.py" "$<TARGET_FILE:compile_dxil>"
        "$<TARGET_FILE:native_pixel_ir_dump>" - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_w5_wqm_reentry_controls PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend warp hardware)
            add_test(NAME native_pixel_w5_wqm_reentry_${backend} COMMAND "${INTAKE_PYTHON}" -B
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_w5_wqm_reentry_check.py" "$<TARGET_FILE:compile_dxil>"
                "$<TARGET_FILE:native_pixel_ir_dump>" "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
            set_tests_properties(native_pixel_w5_wqm_reentry_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
        endforeach()
    endif()
endif()
