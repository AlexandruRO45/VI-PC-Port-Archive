if(TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_EXECUTABLE}")
    foreach(adapter IN ITEMS hardware warp)
        add_test(NAME pixel_aot_sopp_denorm_mode_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/pixel_aot_check.py" draw-sopp-denorm-mode "${DXC_EXECUTABLE}"
            "$<TARGET_FILE:offscreen_check>" ${adapter})
        set_tests_properties(pixel_aot_sopp_denorm_mode_${adapter} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
            ENVIRONMENT "FORM_COVERAGE_RECORD=${CMAKE_BINARY_DIR}/form_coverage/pixel_aot_sopp_denorm_mode_${adapter}.txt")
    endforeach()
endif()
