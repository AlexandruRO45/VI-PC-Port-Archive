# Unit, boundary, error/refusal and mutation tests for
# tools/ffx_recurrent.py (Refs #1149):
# tests/ffx_recurrent_py_check.py builds a minimal synthetic AMD64
# PE32+ image in memory (NOP-filled .text, the recurrent name and
# UUID in .rdata, the format/state/view jump tables) and covers
# generate_recurrent() end to end: the deterministic C++ output
# structure, the exact recurrent resource identity, the enum-switch
# jump table resolution, every bound call site and every exit block,
# plus the identity, truncation, range, view and unbound refusals
# pinned by exact exception type and message. Each --mutate control
# must fail (WILL_FAIL TRUE); a control that passes means its guard
# is untested. No GPU, no device and no external DLL are needed.
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME ffx_recurrent_py
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_recurrent_py_check.py")
    set_tests_properties(ffx_recurrent_py PROPERTIES TIMEOUT 60)
    foreach(ffx_recurrent_py_mut IN ITEMS
            identity_name identity_uuid format_code state_code view_format)
        add_test(NAME ffx_recurrent_py_${ffx_recurrent_py_mut}_mut
            COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_recurrent_py_check.py"
            --mutate ${ffx_recurrent_py_mut})
        set_tests_properties(ffx_recurrent_py_${ffx_recurrent_py_mut}_mut
            PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
    endforeach()
endif()
