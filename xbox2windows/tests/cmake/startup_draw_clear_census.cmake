add_test(NAME startup_draw_clear_census_warp COMMAND startup_clear_depth_stencil warp census)
set_tests_properties(startup_draw_clear_census_warp PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
    ENVIRONMENT "X2W_D3D12_PERMISSIVE=1;X2W_D3D12_LIST_NOOP=1;X2W_D3D12_RENDER=1;X2W_D3D12_DEBUG=1;X2W_PIPELINE_COLOUR=0")
