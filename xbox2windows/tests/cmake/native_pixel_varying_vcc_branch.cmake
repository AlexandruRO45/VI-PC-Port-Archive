if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    set(vcc_branch_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_varying_vcc_branch_check.py")
    add_test(NAME native_pixel_varying_vcc_branch_controls COMMAND "${INTAKE_PYTHON}" -B
        "${vcc_branch_check}" "$<TARGET_FILE:compile_dxil>" - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_varying_vcc_branch_controls PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend IN ITEMS warp hardware)
            add_test(NAME native_pixel_varying_vcc_branch_${backend} COMMAND "${INTAKE_PYTHON}" -B
                "${vcc_branch_check}" "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:offscreen_check>"
                "${DXC_BIN_DIR}" ${backend})
            set_tests_properties(native_pixel_varying_vcc_branch_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        endforeach()
    endif()
endif()
