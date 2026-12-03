if(EXISTS "${INTAKE_PYTHON}" AND TARGET compile_dxil AND TARGET offscreen_check)
    add_test(NAME native_mesh_readfirstlane_active_controls
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/native_mesh_readfirstlane_active_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_mesh_readfirstlane_active_${backend}
            COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/native_mesh_readfirstlane_active_check.py"
            "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" "$<TARGET_FILE:offscreen_check>" ${backend})
        set_tests_properties(native_mesh_readfirstlane_active_${backend} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()
endif()
