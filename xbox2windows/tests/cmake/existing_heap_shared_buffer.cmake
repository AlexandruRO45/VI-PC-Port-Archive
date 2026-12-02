# One placed buffer over a VirtualAlloc allocation, with two overlapping logical placements (#3676 e).
add_executable(existing_heap_shared_buffer_check tests/existing_heap_shared_buffer_check.cpp)
target_compile_features(existing_heap_shared_buffer_check PRIVATE cxx_std_17)
target_link_libraries(existing_heap_shared_buffer_check PRIVATE d3d12 dxgi d3dcompiler)

foreach(adapter IN ITEMS warp hardware)
    add_test(NAME existing_heap_shared_buffer_${adapter} COMMAND existing_heap_shared_buffer_check --${adapter})
    add_test(NAME existing_heap_shared_buffer_offset_control_${adapter}
        COMMAND existing_heap_shared_buffer_check --${adapter} --offset-control)
    set_tests_properties(existing_heap_shared_buffer_${adapter} existing_heap_shared_buffer_offset_control_${adapter}
        PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
