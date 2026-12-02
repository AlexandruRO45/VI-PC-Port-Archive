if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}" AND
   EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    set(native_compute_tg_size_check "${CMAKE_SOURCE_DIR}/tests/native_compute_tg_size_check.py")
    add_test(NAME native_compute_tg_size_ir COMMAND "${INTAKE_PYTHON}" -B
        "${native_compute_tg_size_check}" ir "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_compute_tg_size_ir PROPERTIES TIMEOUT 120)
    if(TARGET offscreen_check)
        foreach(adapter IN ITEMS warp hardware)
            add_test(NAME native_compute_tg_size_${adapter} COMMAND "${INTAKE_PYTHON}" -B
                "${native_compute_tg_size_check}" ${adapter} "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}"
                "$<TARGET_FILE:offscreen_check>")
            set_tests_properties(native_compute_tg_size_${adapter} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
        endforeach()
    endif()
endif()
