if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll"
        AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    set(w6_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_waterfall_w6_check.py")
    add_test(NAME native_pixel_waterfall_w6_controls COMMAND "${INTAKE_PYTHON}" -B
        "${w6_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_pixel_waterfall_w6_controls PROPERTIES TIMEOUT 60)
    if(TARGET native_sampled_pixel_gpu)
        foreach(adapter IN ITEMS warp hardware)
            add_test(NAME native_pixel_waterfall_w6_${adapter} COMMAND "${INTAKE_PYTHON}" -B
                "${w6_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}"
                "$<TARGET_FILE:native_sampled_pixel_gpu>" ${adapter})
            set_tests_properties(native_pixel_waterfall_w6_${adapter} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        endforeach()
    endif()
endif()
