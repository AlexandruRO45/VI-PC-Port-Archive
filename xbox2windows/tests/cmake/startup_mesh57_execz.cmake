if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME startup_mesh57_execz_diagnostics COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_mesh57_skeleton_check.py" execz)
endif()
