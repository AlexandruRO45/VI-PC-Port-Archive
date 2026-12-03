# Fence-timed targeted GPU-to-CPU readback prototype. The fixture verifies the transfer primitive
# and its wrong-offset control; it does not yet wire a writeback into the runtime.
if(WIN32)
    add_executable(startup_targeted_readback tests/startup_targeted_readback.cpp)
    target_compile_features(startup_targeted_readback PRIVATE cxx_std_17)
    target_link_libraries(startup_targeted_readback PRIVATE d3d12 dxgi)
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME startup_targeted_readback_${backend}
            COMMAND startup_targeted_readback ${backend})
        set_tests_properties(startup_targeted_readback_${backend} PROPERTIES
            TIMEOUT 60 SKIP_RETURN_CODE 77)
        add_test(NAME startup_targeted_readback_wrong_offset_${backend}
            COMMAND startup_targeted_readback ${backend} wrong-offset)
        set_tests_properties(startup_targeted_readback_wrong_offset_${backend} PROPERTIES
            TIMEOUT 60 SKIP_RETURN_CODE 77)
    endforeach()
endif()
