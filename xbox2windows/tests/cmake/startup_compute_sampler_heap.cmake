# A native compute program that reads the directly indexed sampler heap runs with the title's sampler heap (#3076,
# stage 2a): the stand-in's Dispatch path against a published manifest with an `smpidx` line. The _warp test runs the
# reader refusals and exits 77 (WARP has no 32-lane waves); the _hardware test runs the dispatch and its controls.
if(TARGET startup_stream_consumer AND TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}"
        AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll" AND EXISTS "${DXC_BIN_DIR}/dxc.exe")
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME startup_compute_dispatch_sampler_heap_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_sampler_heap_check.py" "$<TARGET_FILE:startup_stream_consumer>"
            "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" ${adapter})
        set_tests_properties(startup_compute_dispatch_sampler_heap_${adapter} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()
endif()
# The same program translated in-process (X2W_NATIVE_SHADERS, X2W_NATIVE_SHADERS_ONLY=1), as a default run does (#3076).
if(TARGET startup_stream_consumer AND TARGET compile_dxil AND TARGET x2w_shader_compiler AND EXISTS "${INTAKE_PYTHON}"
        AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll" AND EXISTS "${DXC_BIN_DIR}/dxc.exe")
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME startup_compute_dispatch_sampler_heap_native_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_sampler_heap_check.py" "$<TARGET_FILE:startup_stream_consumer>"
            "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" ${adapter} native)
        set_tests_properties(startup_compute_dispatch_sampler_heap_native_${adapter} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()
endif()
