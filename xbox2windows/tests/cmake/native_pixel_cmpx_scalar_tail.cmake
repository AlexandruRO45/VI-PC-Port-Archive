# A wave64 pixel CMPX skip over one arm, with scalar loads and SALU in the arm, before the restore and after it.
# _controls compiles the accepted shapes and the refusals; _warp and _hardware draw them with a root SRV at t0 and
# check every pixel's arm and the tail's scalar results.
if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_cmpx_scalar_tail_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_cmpx_scalar_tail_check.py" "$<TARGET_FILE:compile_dxil>"
        - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_cmpx_scalar_tail_controls PROPERTIES TIMEOUT 60)
endif()
if(TARGET compile_dxil AND TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_pixel_cmpx_scalar_tail_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_cmpx_scalar_tail_check.py" "$<TARGET_FILE:compile_dxil>"
            "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
        set_tests_properties(native_pixel_cmpx_scalar_tail_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    endforeach()
endif()
