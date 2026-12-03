# EXEC masks and dedicated scalar lane spills in direct pixel lowering.
if(TARGET native_pixel_ir_dump AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_exec_writelane_vcc_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_exec_writelane_vcc_check.py" controls
        "$<TARGET_FILE:native_pixel_ir_dump>")
endif()
if(TARGET compile_dxil AND TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_pixel_exec_writelane_vcc_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_exec_writelane_vcc_check.py" ${backend}
            "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}")
        set_tests_properties(native_pixel_exec_writelane_vcc_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    endforeach()
endif()
