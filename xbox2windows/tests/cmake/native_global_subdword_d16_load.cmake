# Sub-DWORD D16 GLOBAL loads (ubyte/sbyte/short _d16/_d16_hi) through a root SRV or root UAV in the direct C++ path.
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_global_subdword_d16_load_encodings COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_global_subdword_d16_load_check.py" encodings)
endif()
if(TARGET compile_dxil AND TARGET native_store_replay AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_BIN_DIR}/dxc.exe")
    add_test(NAME native_global_subdword_d16_load_hardware COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_global_subdword_d16_load_check.py" "$<TARGET_FILE:compile_dxil>"
        "$<TARGET_FILE:native_store_replay>" "${DXC_BIN_DIR}")
    set_tests_properties(native_global_subdword_d16_load_hardware PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
