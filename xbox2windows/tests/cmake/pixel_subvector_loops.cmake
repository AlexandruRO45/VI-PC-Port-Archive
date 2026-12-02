if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME pixel_aot_subvector_loops_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/pixel_aot_check.py" subvector-controls)
    set_tests_properties(pixel_aot_subvector_loops_controls PROPERTIES TIMEOUT 60)
endif()

if(TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME pixel_aot_subvector_loops_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/pixel_aot_check.py" draw-subvector-loops "${DXC_EXECUTABLE}"
            "$<TARGET_FILE:offscreen_check>" ${adapter})
        set_tests_properties(pixel_aot_subvector_loops_${adapter} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
            ENVIRONMENT "FORM_COVERAGE_RECORD=${CMAKE_BINARY_DIR}/form_coverage/pixel_aot_subvector_loops_${adapter}.txt")
    endforeach()
endif()
