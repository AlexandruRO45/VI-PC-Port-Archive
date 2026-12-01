# Compute pack parts (#3473): a request set over a lowered part limit publishes every record across numbered
# parts; missing, stale, swapped, duplicated, trailing and prepared-1 files are refused or rebuilt.
if(TARGET compile_dxil AND TARGET native_compute_pack_check)
    # The prepared-1 control names the frontend revision, which the shader library generates here.
    target_include_directories(native_compute_pack_check PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    add_test(NAME native_compute_pack_parts COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_compute_pack_check.py" parts "$<TARGET_FILE:compile_dxil>"
        "$<TARGET_FILE:native_compute_pack_check>" "${DXC_BIN_DIR}")
    set_tests_properties(native_compute_pack_parts PROPERTIES TIMEOUT 120)
endif()
