add_executable(startup_coherent_placed_srv tests/startup_coherent_placed_srv.cpp)
target_compile_features(startup_coherent_placed_srv PRIVATE cxx_std_17)
target_include_directories(startup_coherent_placed_srv PRIVATE src)
target_link_libraries(startup_coherent_placed_srv PRIVATE d3d12 dxgi)

# The refresh is opt-in (X2W_COHERENT_PLACED_REFRESH=1); the fixtures exercise it with the switch on.
foreach(backend warp hardware)
    add_test(NAME startup_coherent_placed_srv_${backend}
        COMMAND startup_coherent_placed_srv ${backend})
    set_tests_properties(startup_coherent_placed_srv_${backend} PROPERTIES
        ENVIRONMENT "X2W_COHERENT_PLACED_REFRESH=1")
endforeach()

set_tests_properties(startup_coherent_placed_srv_hardware PROPERTIES SKIP_RETURN_CODE 77)

# With the switch at 0 the gate the draw and compute callers check reads off.
add_test(NAME startup_coherent_placed_srv_switch_off
    COMMAND startup_coherent_placed_srv warp switch-off)
set_tests_properties(startup_coherent_placed_srv_switch_off PROPERTIES
    ENVIRONMENT "X2W_COHERENT_PLACED_REFRESH=0")
