add_executable(ffx_upscaler_sync_warp tests/ffx_upscaler_sync_warp.cpp)
target_link_libraries(ffx_upscaler_sync_warp PRIVATE d3d12 dxgi)
add_test(NAME ffx_upscaler_sync_warp COMMAND ffx_upscaler_sync_warp)
set_tests_properties(ffx_upscaler_sync_warp PROPERTIES
    ENVIRONMENT "PATH=$<TARGET_FILE_DIR:ffx_upscaler_sync_warp>;$ENV{PATH}"
)
