# Live in-process native compute translation of 1D, 2D-array, 3D and cube texture SRVs.
if(EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME startup_compute_dispatch_cube_native_hardware
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/startup_compute_dispatch_cube_check.py"
            "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:startup_stream_consumer>"
            "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" hardware native)
    set_tests_properties(startup_compute_dispatch_cube_native_hardware PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)

    add_test(NAME startup_compute_dispatch_texture_dims_native_hardware
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/startup_compute_dispatch_texture_dims_check.py"
            "$<TARGET_FILE:startup_stream_consumer>" "${DXC_BIN_DIR}" hardware native)
    set_tests_properties(startup_compute_dispatch_texture_dims_native_hardware PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
