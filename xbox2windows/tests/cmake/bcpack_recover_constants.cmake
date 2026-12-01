# Unit, boundary, CLI/refusal and mutation tests for
# tools/bcpack_recover_constants.py (Refs #1149):
# tests/bcpack_recover_constants_check.py loads the script in
# isolation (its top level parses arguments and loads the oracle
# DLLs, and its BC6H reference is unbundled), covers its constants,
# lane helpers, colour/unpack6 decoding, the wire-descriptor parser
# with its pinned SHA-256 gate, the table emitters, the oracle query
# path, the real CLI and a full main() pipeline run, and kills seven
# single-fault mutations. Each --mutate control must fail
# (WILL_FAIL TRUE); a control that passes means its guard is
# untested. No GPU, no device, no oracle DLL and no BC6HBC7.cpp are
# needed.
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME bcpack_recover_constants
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/bcpack_recover_constants_check.py")
    set_tests_properties(bcpack_recover_constants PROPERTIES TIMEOUT 60)
    foreach(bcpack_recover_constants_mut IN ITEMS
            sha_gate_inverted interleave_swapped line_order_changed
            unpack6_bias_dropped wire_sort_dropped bc6_wire_field_scaled
            query_sentinel_dropped)
        add_test(NAME bcpack_recover_constants_${bcpack_recover_constants_mut}_mut
            COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/bcpack_recover_constants_check.py"
            --mutate ${bcpack_recover_constants_mut})
        set_tests_properties(bcpack_recover_constants_${bcpack_recover_constants_mut}_mut
            PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
    endforeach()
endif()
