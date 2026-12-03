if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_BIN_DIR}/dxc.exe")
    set(mesh_check "${CMAKE_SOURCE_DIR}/tests/native_mesh_inverse_check.py")
    add_test(NAME native_mesh_inverse_ir
        COMMAND "${INTAKE_PYTHON}" -B "${mesh_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_mesh_inverse_ir PROPERTIES TIMEOUT 60)
    if(TARGET offscreen_check)
        foreach(backend IN ITEMS warp hardware)
            add_test(NAME native_mesh_inverse_${backend}
                COMMAND "${INTAKE_PYTHON}" -B "${mesh_check}" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}"
                "$<TARGET_FILE:offscreen_check>" ${backend})
            set_tests_properties(native_mesh_inverse_${backend} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
        endforeach()
    endif()
endif()
