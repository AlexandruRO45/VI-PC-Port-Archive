# Slot 133 placement census by backing (#3676 item b): one buffer of each class, counted by
# x2w_d3d12_placed_backing_snapshot. Logging and counters only; the backing chosen is unchanged.
add_executable(startup_placed_backing_census_check tests/startup_placed_backing_census_check.cpp)
target_include_directories(startup_placed_backing_census_check PRIVATE src)
target_compile_features(startup_placed_backing_census_check PRIVATE cxx_std_17)
target_link_libraries(startup_placed_backing_census_check PRIVATE d3d12 dxgi)
add_dependencies(startup_placed_backing_census_check xmem_shim d3d12_xs_shim)

foreach(backend IN ITEMS warp hardware)
    set(case startup_placed_backing_census_${backend})
    add_test(NAME ${case} COMMAND startup_placed_backing_census_check ${backend})
    set_tests_properties(${case} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
