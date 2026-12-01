# When tools/startup/debug_launch.py's X2W_DUMP_ON_STALL dumps threads (tools/startup/stall_watch.py). The two
# controls are wrong decisions the check must catch, so they must fail.
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME startup_stall_watch COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tests/startup_stall_watch_check.py")
    add_test(NAME startup_stall_watch_no_reset_control COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/startup_stall_watch_check.py" --mutate no-reset)
    add_test(NAME startup_stall_watch_early_control COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/startup_stall_watch_check.py" --mutate early)
    set_tests_properties(startup_stall_watch_no_reset_control startup_stall_watch_early_control PROPERTIES WILL_FAIL TRUE)
endif()
