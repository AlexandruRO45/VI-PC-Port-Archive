# Compile the loop readfirstlane cases and draw them on both raster backends.
if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    set(loop_readfirstlane_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_loop_readfirstlane_check.py")
    add_test(NAME native_pixel_loop_readfirstlane_controls COMMAND "${INTAKE_PYTHON}" -B
        "${loop_readfirstlane_check}" "$<TARGET_FILE:compile_dxil>" - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_loop_readfirstlane_controls PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend warp hardware)
            add_test(NAME native_pixel_loop_readfirstlane_${backend} COMMAND "${INTAKE_PYTHON}" -B
                "${loop_readfirstlane_check}" "$<TARGET_FILE:compile_dxil>"
                "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
            set_tests_properties(native_pixel_loop_readfirstlane_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        endforeach()
    endif()
    unset(loop_readfirstlane_check)
endif()
