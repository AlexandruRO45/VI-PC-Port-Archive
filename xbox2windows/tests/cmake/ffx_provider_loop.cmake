# Synthetic AMD64 PE32+ unit, boundary, error/refusal and mutation
# tests for tools/ffx_provider_loop.py (Refs #1149):
# tests/ffx_provider_loop_check.py runs generate_loop() on a synthetic
# PE32+ image built in memory, with no external binary or DLL, and
# covers the device-init CLI paths through tools/ffx_device_init.py.
# Each mutation control runs the same check against a copy of
# tools/ffx_provider_loop.py with one guard dropped, and must fail
# (WILL_FAIL TRUE); a control that passes means its guard is untested.
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME ffx_provider_loop
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_provider_loop_check.py")
    set_tests_properties(ffx_provider_loop PROPERTIES TIMEOUT 60)
    add_test(NAME ffx_provider_loop_b79d0_count_2_mut
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_provider_loop_check.py"
        --mutate b79d0_count_2)
    set_tests_properties(ffx_provider_loop_b79d0_count_2_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
    add_test(NAME ffx_provider_loop_resource_name_validation_dropped_mut
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_provider_loop_check.py"
        --mutate resource_name_validation_dropped)
    set_tests_properties(ffx_provider_loop_resource_name_validation_dropped_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
    add_test(NAME ffx_provider_loop_helper_size_zeroed_mut
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_provider_loop_check.py"
        --mutate helper_size_zeroed)
    set_tests_properties(ffx_provider_loop_helper_size_zeroed_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
    add_test(NAME ffx_provider_loop_scratch_size_call_replaced_mut
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_provider_loop_check.py"
        --mutate scratch_size_call_replaced)
    set_tests_properties(ffx_provider_loop_scratch_size_call_replaced_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
    add_test(NAME ffx_provider_loop_loop_callback_binding_zeroed_mut
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/ffx_provider_loop_check.py"
        --mutate loop_callback_binding_zeroed)
    set_tests_properties(ffx_provider_loop_loop_callback_binding_zeroed_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
endif()
