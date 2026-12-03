if(TARGET compile_dxil AND TARGET native_pixel_ir_dump AND TARGET offscreen_check
   AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_EXECUTABLE}"
   AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    set(live_mask_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_live_mask_kill_check.py")
    add_test(NAME native_pixel_live_mask_kill_controls COMMAND "${INTAKE_PYTHON}" -B
        "${live_mask_check}" controls "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}"
        "$<TARGET_FILE:native_pixel_ir_dump>" "${CMAKE_CURRENT_BINARY_DIR}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_pixel_live_mask_kill_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${live_mask_check}" ${backend} "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}"
            "$<TARGET_FILE:offscreen_check>" "${CMAKE_CURRENT_BINARY_DIR}")
        set_tests_properties(native_pixel_live_mask_kill_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    endforeach()
endif()
