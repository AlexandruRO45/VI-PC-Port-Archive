# #3451: a Dispatch does not wait for the in-process compute translation (X2W_NATIVE_SHADERS). The control makes the
# Dispatch wait for the worker, as before, and must fail the timing check.
if(TARGET x2w_shader_compiler AND TARGET startup_stream_consumer AND EXISTS "${INTAKE_PYTHON}"
        AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME startup_compute_native_worker_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_native_worker_check.py"
            "$<TARGET_FILE:startup_stream_consumer>" "${DXC_BIN_DIR}" ${adapter})
        set_tests_properties(startup_compute_native_worker_${adapter} PROPERTIES TIMEOUT 120)
        add_test(NAME startup_compute_native_worker_wait_control_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_native_worker_check.py"
            "$<TARGET_FILE:startup_stream_consumer>" "${DXC_BIN_DIR}" ${adapter} --control)
        set_tests_properties(startup_compute_native_worker_wait_control_${adapter} PROPERTIES TIMEOUT 120
            PASS_REGULAR_EXPRESSION "FAIL: \\(a\\) the Dispatch returned before the slow translation.*native_worker_check: [1-9]")
    endforeach()
endif()

if(TARGET x2w_shader_compiler AND TARGET startup_stream_consumer AND EXISTS "${INTAKE_PYTHON}"
        AND EXISTS "${DXC_BIN_DIR}/dxc.exe" AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll"
        AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME startup_compute_native_worker_transition_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_native_transition_check.py"
            "$<TARGET_FILE:startup_stream_consumer>" "${DXC_BIN_DIR}" ${adapter})
        set_tests_properties(startup_compute_native_worker_transition_${adapter} PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
        add_test(NAME startup_compute_published_load_unlock_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_native_transition_check.py"
            "$<TARGET_FILE:startup_stream_consumer>" "${DXC_BIN_DIR}" ${adapter} --published-lock)
        set_tests_properties(startup_compute_published_load_unlock_${adapter} PROPERTIES TIMEOUT 90 SKIP_RETURN_CODE 77)
        add_test(NAME startup_compute_published_load_native_wins_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_native_transition_check.py"
            "$<TARGET_FILE:startup_stream_consumer>" "${DXC_BIN_DIR}" ${adapter} --published-native)
        set_tests_properties(startup_compute_published_load_native_wins_${adapter} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
        add_test(NAME startup_compute_published_load_concurrent_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_native_transition_check.py"
            "$<TARGET_FILE:startup_stream_consumer>" "${DXC_BIN_DIR}" ${adapter} --published-concurrent)
        set_tests_properties(startup_compute_published_load_concurrent_${adapter} PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endforeach()
endif()
