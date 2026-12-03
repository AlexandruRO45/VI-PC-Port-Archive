# GPU-to-CPU census (#3676 item f): Map on a READBACK heap, forwarded copies and resolves whose
# destination has title memory, and ResolveQueryData refusals of that destination. Counters only.
add_executable(startup_gpu_to_cpu_line_check tests/startup_gpu_to_cpu_line_check.cpp)
target_include_directories(startup_gpu_to_cpu_line_check PRIVATE src)
target_compile_features(startup_gpu_to_cpu_line_check PRIVATE cxx_std_17)
add_test(NAME startup_gpu_to_cpu_line COMMAND startup_gpu_to_cpu_line_check)
add_test(NAME startup_gpu_to_cpu_line_misattribute_control COMMAND startup_gpu_to_cpu_line_check --mutate readback)
set_tests_properties(startup_gpu_to_cpu_line_misattribute_control PROPERTIES
    PASS_REGULAR_EXPRESSION "FAIL: misattribute")

if(WIN32)
    add_executable(startup_gpu_to_cpu_check tests/startup_gpu_to_cpu_check.cpp)
    target_include_directories(startup_gpu_to_cpu_check PRIVATE src)
    target_compile_features(startup_gpu_to_cpu_check PRIVATE cxx_std_17)
    target_link_libraries(startup_gpu_to_cpu_check PRIVATE d3d12_xs_shim d3d12 dxgi)
    foreach(backend IN ITEMS warp hardware)
        foreach(mode IN ITEMS map-readback map-other copy-dest resolve-refusal)
            set(case startup_gpu_to_cpu_${mode}_${backend})
            string(REPLACE "-" "_" case "${case}")
            add_test(NAME ${case} COMMAND startup_gpu_to_cpu_check ${backend} ${mode})
            set_tests_properties(${case} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
                ENVIRONMENT "X2W_D3D12_PERMISSIVE=1;X2W_D3D12_LIST_NOOP=1;X2W_D3D12_RENDER=1;X2W_D3D12_QUERY_SLOTS=1")
        endforeach()
        set(control startup_gpu_to_cpu_misattribute_${backend}_control)
        add_test(NAME ${control} COMMAND startup_gpu_to_cpu_check ${backend} misattribute)
        set_tests_properties(${control} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
            PASS_REGULAR_EXPRESSION "FAIL: misattribute map_readback"
            ENVIRONMENT "X2W_D3D12_PERMISSIVE=1;X2W_D3D12_LIST_NOOP=1;X2W_D3D12_RENDER=1;X2W_D3D12_QUERY_SLOTS=1")
    endforeach()
endif()
