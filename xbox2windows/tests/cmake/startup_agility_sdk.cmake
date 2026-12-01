# X2W_D3D12_AGILITY (src/startup_stubs/agility_sdk.h): the stand-ins select an Agility SDK D3D12Core.dll before the
# first device. Needs OFFSCREEN_AGILITY_620_DIR and Windows Developer Mode; otherwise the check exits 77. The control
# leaves the switch unset and must fail on the selected-runtime check.
add_executable(startup_agility_sdk_check tests/startup_agility_sdk_check.cpp)
target_include_directories(startup_agility_sdk_check PRIVATE src)
target_compile_features(startup_agility_sdk_check PRIVATE cxx_std_17)
target_link_libraries(startup_agility_sdk_check PRIVATE d3d12)
add_test(NAME startup_agility_sdk COMMAND startup_agility_sdk_check "${OFFSCREEN_AGILITY_620_DIR}")
set_tests_properties(startup_agility_sdk PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
add_test(NAME startup_agility_sdk_no_select_control COMMAND startup_agility_sdk_check "${OFFSCREEN_AGILITY_620_DIR}"
    --mutate no-select)
set_tests_properties(startup_agility_sdk_no_select_control PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
    PASS_REGULAR_EXPRESSION "FAIL: \\(b\\) the device runs on the selected D3D12Core\\.dll.*startup_agility_sdk_check: [1-9]")
# Each stand-in's own entry creates the first device of a fresh process: d3d12_xs.dll's D3D12XboxCreateDevice without
# a parameter block (src/d3d12_xs_shim.cpp) and with one under X2W_D3D12_PERMISSIVE (d3d12_xs_device.cpp), and the
# xg_xs.dll layout device (xg_xs.cpp). Removing that stand-in's select_agility_sdk() call fails its test.
foreach(entry shim permissive xg)
    if(entry STREQUAL "xg")
        set(agility_entry_dll "$<TARGET_FILE:startup_stub_xg_xs>")
    else()
        set(agility_entry_dll "$<TARGET_FILE:d3d12_xs_shim>")
    endif()
    add_test(NAME startup_agility_sdk_entry_${entry} COMMAND startup_agility_sdk_check "${OFFSCREEN_AGILITY_620_DIR}"
        --entry ${entry} "${agility_entry_dll}")
    set_tests_properties(startup_agility_sdk_entry_${entry} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
