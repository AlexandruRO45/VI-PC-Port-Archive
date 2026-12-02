if(TARGET x2w_shader_compiler)
    add_executable(native_direct_cache_check tests/native_direct_cache_check.cpp)
    target_link_libraries(native_direct_cache_check PRIVATE x2w_shader_compiler)
    set_property(TARGET native_direct_cache_check PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_test(NAME native_direct_cache_controls COMMAND native_direct_cache_check)
endif()

if(TARGET compile_dxil AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll"
        AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_direct_cache_key_controls
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_direct_container_check.py"
        --cache-options "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_direct_cache_key_controls PROPERTIES TIMEOUT 60)
endif()
