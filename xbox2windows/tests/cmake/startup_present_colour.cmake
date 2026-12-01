if(TARGET startup_present_producer)
    add_test(NAME startup_present_colour_warp COMMAND "${INTAKE_PYTHON}" -B
             "${CMAKE_SOURCE_DIR}/tests/startup_present_producer_check.py" warp "$<TARGET_FILE:startup_present_producer>" colour)
    set_tests_properties(startup_present_colour_warp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 105)
endif()
