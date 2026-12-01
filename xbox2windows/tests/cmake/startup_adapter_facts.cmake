# One adapter-facts line per adapter at device creation (#3676 d): unified memory, existing heaps and the video
# memory budgets, through the runtime's permissive D3D12XboxCreateDevice path of startup_descriptor_increment.
if(TARGET startup_descriptor_increment AND EXISTS "${INTAKE_PYTHON}")
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME startup_adapter_facts_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/startup_adapter_facts_check.py" "$<TARGET_FILE:startup_descriptor_increment>"
            ${adapter})
        set_tests_properties(startup_adapter_facts_${adapter} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
    endforeach()
endif()
