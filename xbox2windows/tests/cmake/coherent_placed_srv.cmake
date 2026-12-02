add_executable(startup_coherent_placed_srv tests/startup_coherent_placed_srv.cpp)
target_compile_features(startup_coherent_placed_srv PRIVATE cxx_std_17)
target_include_directories(startup_coherent_placed_srv PRIVATE src)
target_link_libraries(startup_coherent_placed_srv PRIVATE d3d12 dxgi)

foreach(backend warp hardware)
    add_test(NAME startup_coherent_placed_srv_${backend}
        COMMAND startup_coherent_placed_srv ${backend})
endforeach()

set_tests_properties(startup_coherent_placed_srv_hardware PROPERTIES SKIP_RETURN_CODE 77)
