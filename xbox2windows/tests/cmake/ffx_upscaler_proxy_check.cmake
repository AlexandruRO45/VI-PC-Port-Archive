add_library(ffx_upscaler_mock_provider SHARED tests/ffx_upscaler_mock_provider.cpp)
set_target_properties(ffx_upscaler_mock_provider PROPERTIES
    OUTPUT_NAME "amd_fidelityfx_upscaler_dx12"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ffx_mock_provider"
)

add_executable(ffx_upscaler_proxy_check tests/ffx_upscaler_proxy_check.cpp)
target_link_libraries(ffx_upscaler_proxy_check PRIVATE d3d12 dxgi)
set_target_properties(ffx_upscaler_proxy_check PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/ffx_mock_provider"
)
add_dependencies(ffx_upscaler_proxy_check startup_stub_ffx_upscaler ffx_upscaler_mock_provider)
add_custom_command(TARGET ffx_upscaler_proxy_check POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:startup_stub_ffx_upscaler>"
        "$<TARGET_FILE_DIR:ffx_upscaler_proxy_check>/amd_fidelityfx_upscaler_xbox.dll"
)
add_test(NAME ffx_upscaler_proxy_check COMMAND ffx_upscaler_proxy_check)
set_tests_properties(ffx_upscaler_proxy_check PROPERTIES
    ENVIRONMENT "PATH=$<TARGET_FILE_DIR:ffx_upscaler_proxy_check>;$<TARGET_FILE_DIR:startup_stub_ffx_upscaler>;$ENV{PATH}"
)
