if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}" AND
   EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    set(partial_wave_check "${CMAKE_SOURCE_DIR}/tests/native_partial_final_wave_check.py")
    add_test(NAME native_partial_final_wave_ir COMMAND "${INTAKE_PYTHON}" -B
        "${partial_wave_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_partial_final_wave_ir PROPERTIES TIMEOUT 120)
    if(TARGET offscreen_check)
        foreach(adapter IN ITEMS warp hardware)
            add_test(NAME native_partial_final_wave_${adapter} COMMAND "${INTAKE_PYTHON}" -B
                "${partial_wave_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}"
                "$<TARGET_FILE:offscreen_check>" ${adapter})
            set_tests_properties(native_partial_final_wave_${adapter} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
        endforeach()
    endif()
endif()
