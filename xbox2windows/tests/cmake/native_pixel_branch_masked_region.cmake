if(TARGET compile_dxil AND TARGET native_pixel_ir_dump AND EXISTS "${INTAKE_PYTHON}"
   AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    set(pixel_branch_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_branch_masked_region_check.py")
    add_test(NAME native_pixel_branch_masked_region_controls COMMAND "${INTAKE_PYTHON}" -B
        "${pixel_branch_check}" controls "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" "$<TARGET_FILE:native_pixel_ir_dump>")
    set_tests_properties(native_pixel_branch_masked_region_controls PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend warp hardware)
            add_test(NAME native_pixel_branch_masked_region_${backend} COMMAND "${INTAKE_PYTHON}" -B
                "${pixel_branch_check}" ${backend} "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" "$<TARGET_FILE:offscreen_check>")
            set_tests_properties(native_pixel_branch_masked_region_${backend} PROPERTIES
                SKIP_RETURN_CODE 77 TIMEOUT 90 RUN_SERIAL TRUE)
        endforeach()
    endif()
    unset(pixel_branch_check)
endif()
