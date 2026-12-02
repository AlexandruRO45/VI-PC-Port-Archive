# A wave64 pixel if/else on a compare that writes EXEC, each arm behind its own EXECZ skip.
# _controls compiles the accepted shapes and the refusals; _warp draws them and checks every pixel's arm.
if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_cmpx_if_else_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_cmpx_if_else_check.py" "$<TARGET_FILE:compile_dxil>"
        - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_cmpx_if_else_controls PROPERTIES TIMEOUT 60)
endif()
if(TARGET compile_dxil AND TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_cmpx_if_else_warp COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_cmpx_if_else_check.py" "$<TARGET_FILE:compile_dxil>"
        "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" warp)
    set_tests_properties(native_pixel_cmpx_if_else_warp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
endif()
