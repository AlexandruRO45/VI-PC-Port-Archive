# Unit and mutation tests for src/startup_stubs/d3d12_teardown.h.
add_executable(d3d12_teardown_check tests/d3d12_teardown_check.cpp)
target_compile_features(d3d12_teardown_check PRIVATE cxx_std_17)
target_include_directories(d3d12_teardown_check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
add_test(NAME d3d12_teardown_unit COMMAND d3d12_teardown_check)
set_tests_properties(d3d12_teardown_unit PROPERTIES TIMEOUT 30)

function(add_d3d12_teardown_mutant mutant_name find_text replace_text)
    set(mut_dir "${CMAKE_CURRENT_BINARY_DIR}/d3d12_teardown_mut_${mutant_name}")
    file(MAKE_DIRECTORY "${mut_dir}")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/d3d12_teardown.h" header_content)
    string(FIND "${header_content}" "${find_text}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "d3d12_teardown mutant ${mutant_name}: anchor not found")
    endif()
    string(REPLACE "${find_text}" "${replace_text}" mutated_content "${header_content}")
    file(WRITE "${mut_dir}/d3d12_teardown.h" "${mutated_content}")
    set(target_name "d3d12_teardown_${mutant_name}_mut")
    add_executable(${target_name} tests/d3d12_teardown_check.cpp)
    target_compile_features(${target_name} PRIVATE cxx_std_17)
    target_include_directories(${target_name} PRIVATE "${mut_dir}" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES WILL_FAIL TRUE TIMEOUT 30)
endfunction()

add_d3d12_teardown_mutant(no_guard_all
    "std::strcmp(value, \"all\") == 0"
    "false")
add_d3d12_teardown_mutant(no_guard_cache
    "std::strcmp(value, cache) == 0"
    "false")
add_d3d12_teardown_mutant(last_error
    "SetLastError(saved);"
    "(void)saved;")
add_d3d12_teardown_mutant(report_gate
    "if (wanted)"
    "if (true)")
add_d3d12_teardown_mutant(report_format
    "\"x2w-teardown %s detached=%u released=%u\\r\\n\""
    "\"x2w-teardown %s detached=%u released=0\\r\\n\"")
