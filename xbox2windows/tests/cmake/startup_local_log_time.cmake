# X2W_LOG_TIME=1 (src/startup_stubs/local_log.h): logf writes an "x2w-time <seconds> s" line before a line when the
# module wrote none in the last 100 ms, and leaves every other line unchanged. The control runs the same phase with
# the switch off, so no x2w-time line is written: it passes only on the phase's FAIL line for the first logged line.
if(TARGET startup_local_log_check)
    add_test(NAME startup_local_log_time COMMAND startup_local_log_check --phase log-time)
    set_tests_properties(startup_local_log_time PROPERTIES ENVIRONMENT "X2W_LOG_TIME=1" TIMEOUT 60)
    add_test(NAME startup_local_log_time_control COMMAND startup_local_log_check --phase log-time)
    set_tests_properties(startup_local_log_time_control PROPERTIES ENVIRONMENT "X2W_LOG_TIME=0" TIMEOUT 60
                         PASS_REGULAR_EXPRESSION "FAIL the first logged line follows an x2w-time line")
endif()
