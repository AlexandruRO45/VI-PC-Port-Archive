# Compile the loop interpolation cases and draw them on both raster backends.
if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    set(loop_inputs_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_loop_entry_inputs_check.py")
    add_test(NAME native_pixel_loop_entry_inputs_controls COMMAND "${INTAKE_PYTHON}" -B
        "${loop_inputs_check}" "$<TARGET_FILE:compile_dxil>" - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_loop_entry_inputs_controls PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend warp hardware)
            add_test(NAME native_pixel_loop_entry_inputs_${backend} COMMAND "${INTAKE_PYTHON}" -B
                "${loop_inputs_check}" "$<TARGET_FILE:compile_dxil>"
                "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
            set_tests_properties(native_pixel_loop_entry_inputs_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        endforeach()
    endif()
    unset(loop_inputs_check)
endif()
