# A pixel discard written as a compare that writes EXEC, followed by the wave-empty skip to EXP_NULL (Refs #3541).
# The WARP draw checks which pixels survive; a tail that reads the narrowed EXEC stays refused.
if(TARGET compile_dxil AND TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_cmpx_discard_warp COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_cmpx_discard_check.py" "$<TARGET_FILE:compile_dxil>"
        "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" warp)
    set_tests_properties(native_pixel_cmpx_discard_warp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
