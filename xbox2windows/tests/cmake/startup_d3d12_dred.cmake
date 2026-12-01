# X2W_D3D12_DRED=1 (src/startup_stubs/d3d12_dred_report.h): the breadcrumb and page fault lines, the node and line
# caps with their skipped counts and X2W_STOP_AFTER_DEVICE_REMOVED parsing, from DRED structures filled by the test,
# without a device. The switch phases read the variable: on writes x2w-d3d12-dred lines, off writes none. The control
# runs the on phase with the switch off, so it passes only on that phase's FAIL line.
add_executable(startup_d3d12_dred_check tests/startup_d3d12_dred_check.cpp)
target_include_directories(startup_d3d12_dred_check PRIVATE src)
target_compile_features(startup_d3d12_dred_check PRIVATE cxx_std_17)
add_test(NAME startup_d3d12_dred COMMAND startup_d3d12_dred_check)
add_test(NAME startup_d3d12_dred_switch COMMAND startup_d3d12_dred_check --phase switch-on)
set_tests_properties(startup_d3d12_dred_switch PROPERTIES ENVIRONMENT "X2W_D3D12_DRED=1" TIMEOUT 60)
add_test(NAME startup_d3d12_dred_switch_off COMMAND startup_d3d12_dred_check --phase switch-off)
set_tests_properties(startup_d3d12_dred_switch_off PROPERTIES ENVIRONMENT "X2W_D3D12_DRED=0" TIMEOUT 60)
add_test(NAME startup_d3d12_dred_switch_control COMMAND startup_d3d12_dred_check --phase switch-on)
set_tests_properties(startup_d3d12_dred_switch_control PROPERTIES ENVIRONMENT "X2W_D3D12_DRED=0" TIMEOUT 60
                     PASS_REGULAR_EXPRESSION "FAIL the switch on writes x2w-d3d12-dred lines")
