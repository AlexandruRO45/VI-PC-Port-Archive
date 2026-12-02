# CI regression guard for the startup_stubs test (Refs #1149).
# Auto-globbed by CMakeLists.txt (tests/cmake/*.cmake); no existing file
# is edited to register it.
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME startup_stubs_ci_check COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_stubs_ci_check.py")
    set_tests_properties(startup_stubs_ci_check PROPERTIES TIMEOUT 60)
endif()
