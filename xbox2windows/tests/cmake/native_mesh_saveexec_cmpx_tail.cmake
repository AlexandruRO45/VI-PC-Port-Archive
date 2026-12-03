if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_BIN_DIR}/dxc.exe")
    set(cmpx_tail_check "${CMAKE_SOURCE_DIR}/tests/native_mesh_saveexec_cmpx_tail_check.py")
    add_test(NAME native_mesh_saveexec_cmpx_tail_ir
        COMMAND "${INTAKE_PYTHON}" -B "${cmpx_tail_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_mesh_saveexec_cmpx_tail_ir PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend IN ITEMS warp hardware)
            add_test(NAME native_mesh_saveexec_cmpx_tail_${backend}
                COMMAND "${INTAKE_PYTHON}" -B "${cmpx_tail_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}"
                "$<TARGET_FILE:offscreen_check>" ${backend})
            set_tests_properties(native_mesh_saveexec_cmpx_tail_${backend} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
        endforeach()
    endif()
endif()
