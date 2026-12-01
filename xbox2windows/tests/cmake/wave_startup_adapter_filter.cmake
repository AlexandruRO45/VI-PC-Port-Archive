if(TARGET wave_startup_0_hardware AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME wave_startup_adapter_filter COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/hardware_adapter_filter_check.py"
        --exit-code 1 --output stdout "$<TARGET_FILE:wave_startup_0_hardware>")
    set_tests_properties(wave_startup_adapter_filter PROPERTIES TIMEOUT 30)
endif()
