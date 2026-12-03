if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    set(acyclic_exec_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_acyclic_exec_masks_check.py")
    add_test(NAME native_pixel_acyclic_exec_masks_controls COMMAND "${INTAKE_PYTHON}" -B
        "${acyclic_exec_check}" "$<TARGET_FILE:compile_dxil>" - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_acyclic_exec_masks_controls PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend warp hardware)
            add_test(NAME native_pixel_acyclic_exec_masks_${backend} COMMAND "${INTAKE_PYTHON}" -B
                "${acyclic_exec_check}" "$<TARGET_FILE:compile_dxil>"
                "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
            set_tests_properties(native_pixel_acyclic_exec_masks_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 90)
        endforeach()
    endif()
    unset(acyclic_exec_check)
endif()
