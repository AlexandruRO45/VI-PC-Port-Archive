if(TARGET compile_dxil AND TARGET native_pixel_ir_dump AND EXISTS "${INTAKE_PYTHON}")
    set(masked_region_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_masked_region_alu_check.py")
    add_test(NAME native_pixel_masked_region_alu_controls COMMAND "${INTAKE_PYTHON}" -B "${masked_region_check}"
        "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:native_pixel_ir_dump>" "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_masked_region_alu_controls PROPERTIES TIMEOUT 90)
    if(TARGET offscreen_check)
        foreach(backend warp hardware)
            add_test(NAME native_pixel_masked_region_alu_${backend} COMMAND "${INTAKE_PYTHON}" -B "${masked_region_check}"
                "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:native_pixel_ir_dump>" "${DXC_BIN_DIR}"
                ${backend} "$<TARGET_FILE:offscreen_check>")
            set_tests_properties(native_pixel_masked_region_alu_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
        endforeach()
    endif()
endif()
