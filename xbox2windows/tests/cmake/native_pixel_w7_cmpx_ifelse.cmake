# Source-built wave64 CMPX arms with SALU, read-only memory and nested lane masks.
if(TARGET compile_dxil AND TARGET native_pixel_ir_dump AND EXISTS "${INTAKE_PYTHON}")
    set(w7_script "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_w7_cmpx_ifelse_check.py")
    add_test(NAME native_pixel_w7_cmpx_ifelse_controls COMMAND "${INTAKE_PYTHON}" -B "${w7_script}"
        "$<TARGET_FILE:compile_dxil>" - "${DXC_BIN_DIR}" "$<TARGET_FILE:native_pixel_ir_dump>" controls)
    set_tests_properties(native_pixel_w7_cmpx_ifelse_controls PROPERTIES TIMEOUT 90)
    if(TARGET offscreen_check)
        foreach(backend IN ITEMS warp hardware)
            add_test(NAME native_pixel_w7_cmpx_ifelse_${backend} COMMAND "${INTAKE_PYTHON}" -B "${w7_script}"
                "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}"
                "$<TARGET_FILE:native_pixel_ir_dump>" ${backend})
            set_tests_properties(native_pixel_w7_cmpx_ifelse_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
        endforeach()
    endif()
    unset(w7_script)
endif()
