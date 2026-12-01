# Unit, error-path and mutation tests for tools/standin_exports.py
# (Refs #1149): tests/standin_exports_check.py runs the catalog
# builders against the real repository and synthetic temporary
# repository trees, and runs its own six copy-mutations in a
# temporary sandbox. No GPU, no device, no Windows header is needed.
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME standin_exports_check
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/standin_exports_check.py")
    set_tests_properties(standin_exports_check PROPERTIES TIMEOUT 60)
endif()
