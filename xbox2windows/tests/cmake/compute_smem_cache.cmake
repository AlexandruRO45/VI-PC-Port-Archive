if(EXISTS "${INTAKE_PYTHON}")
    # The five SMEM cache-control forms are no-ops in the cacheless compute model; their probe operands
    # are still parsed. The CLI round trip needs LLVM 15 AMDGPU tools and skips (77) without them.
    add_test(NAME compute_store_aot_smem_cache_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/compute_store_check.py" smem-cache-controls)
    set_tests_properties(compute_store_aot_smem_cache_controls PROPERTIES TIMEOUT 60
        ENVIRONMENT "FORM_COVERAGE_RECORD=${CMAKE_BINARY_DIR}/form_coverage/compute_store_aot_smem_cache_controls.txt")
    add_test(NAME compute_store_aot_smem_cache_cli COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/compute_store_check.py" smem-cache-cli)
    set_tests_properties(compute_store_aot_smem_cache_cli PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endif()
