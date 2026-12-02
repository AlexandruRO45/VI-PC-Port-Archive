if(EXISTS "${INTAKE_PYTHON}")
    # The two scalar data-cache discards are no-ops in the cacheless compute model, with their pair
    # and offset still parsed. The wave ID is local.x / 32 for a declared wave32 group and 0 for a
    # one-wave group. The CLI round trip needs LLVM 15 AMDGPU tools and skips (77) without them.
    add_test(NAME compute_store_aot_smem_misc_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/compute_store_check.py" smem-misc-controls)
    set_tests_properties(compute_store_aot_smem_misc_controls PROPERTIES TIMEOUT 60
        ENVIRONMENT "FORM_COVERAGE_RECORD=${CMAKE_BINARY_DIR}/form_coverage/compute_store_aot_smem_misc_controls.txt")
    add_test(NAME compute_store_aot_smem_misc_cli COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/compute_store_check.py" smem-misc-cli)
    set_tests_properties(compute_store_aot_smem_misc_cli PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endif()
