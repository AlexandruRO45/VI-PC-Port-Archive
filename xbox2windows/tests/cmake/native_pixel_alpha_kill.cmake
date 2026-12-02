# Wave64 pixel alpha-test kills (a CMPX with no saved EXEC), coverage re-application (s_and_b64 exec, exec, sN)
# and one-armed CMPX skips followed by it, alone and combined (Part of #3814).
# _controls checks the DXIL and the refusals; _warp and _hardware draw every accepted shape and check each pixel.
if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_alpha_kill_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_alpha_kill_check.py" "$<TARGET_FILE:compile_dxil>"
        - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_alpha_kill_controls PROPERTIES TIMEOUT 60)
endif()
if(TARGET compile_dxil AND TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_pixel_alpha_kill_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_alpha_kill_check.py" "$<TARGET_FILE:compile_dxil>"
            "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
        set_tests_properties(native_pixel_alpha_kill_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    endforeach()
endif()
