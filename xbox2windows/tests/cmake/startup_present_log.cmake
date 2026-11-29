# The present-path diagnostics (#3366): present_to_window's refusal line, and its four-call budget.
# The fixture links the d3d12_xs_device object because the presenter is internal to that translation
# unit; the same object target offscreen_check uses.
add_executable(startup_present_log tests/startup_present_log_check.cpp)
target_include_directories(startup_present_log PRIVATE src)
target_compile_features(startup_present_log PRIVATE cxx_std_17)
if(NOT OFFSCREEN_AGILITY_620_DIR)
    target_sources(startup_present_log PRIVATE $<TARGET_OBJECTS:d3d12_xs_device_obj>)
else()
    target_sources(startup_present_log PRIVATE src/startup_stubs/d3d12_xs_device.cpp)
endif()
target_link_libraries(startup_present_log PRIVATE d3d12 dxgi dxguid d3dcompiler user32 gdi32 x2w_build_rev)
add_test(NAME startup_present_log COMMAND startup_present_log)
# The control reads a five-line budget, one more than the code produces, and must print FAIL.
add_test(NAME startup_present_log_control COMMAND startup_present_log --control)
set_tests_properties(startup_present_log_control PROPERTIES PASS_REGULAR_EXPRESSION "FAIL: ")
