# Unit and mutation tests for src/startup_stubs/fence_completion.h and src/startup_stubs/presenter_fence.h.
add_executable(presenter_fence_check tests/presenter_fence_check.cpp)
target_include_directories(presenter_fence_check PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
add_test(NAME presenter_fence_unit COMMAND presenter_fence_check)
set_tests_properties(presenter_fence_unit PROPERTIES TIMEOUT 30)

function(add_presenter_fence_mutant mutant_name header_name find_text replace_text)
    set(mut_dir "${CMAKE_CURRENT_BINARY_DIR}/presenter_fence_mut_${mutant_name}")
    file(MAKE_DIRECTORY "${mut_dir}")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/${header_name}" header_content)
    string(FIND "${header_content}" "${find_text}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "presenter_fence mutant ${mutant_name}: anchor not found in ${header_name}")
    endif()
    string(REPLACE "${find_text}" "${replace_text}" mutated_content "${header_content}")
    file(WRITE "${mut_dir}/${header_name}" "${mutated_content}")
    set(target_name "presenter_fence_${mutant_name}_mut")
    add_executable(${target_name} tests/presenter_fence_check.cpp)
    target_include_directories(${target_name} PRIVATE "${mut_dir}" "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs")
    add_test(NAME ${target_name} COMMAND ${target_name})
    set_tests_properties(${target_name} PROPERTIES WILL_FAIL TRUE TIMEOUT 30)
endfunction()

add_presenter_fence_mutant(removed_guard fence_completion.h
    "if (observed == UINT64_MAX) return FenceCompletion::removed;"
    "if (false) return FenceCompletion::removed;")
add_presenter_fence_mutant(ge_boundary fence_completion.h
    "observed >= target"
    "observed > target")
add_presenter_fence_mutant(rearm_on_signaled presenter_fence.h
    "if (result == FenceSlice::signaled) armed = false;"
    "if (false) armed = false;")
add_presenter_fence_mutant(slow_boundary presenter_fence.h
    "ops.now() - start > 2000"
    "ops.now() - start >= 2000")
add_presenter_fence_mutant(warned_once presenter_fence.h
    "warned = true;"
    "(void)warned;")
