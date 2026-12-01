# Descriptor copies out of a shader-visible heap read its CPU-only mirror (#3558). The shim drains the debug layer's
# messages into its log, so the debug-layer variants fail on message 654 (a copy source in a CPU-write-only heap)
# by output on any adapter, including WARP. The control turns the mirror off and passes only when that message appears.
foreach(backend IN ITEMS warp hardware)
    set_tests_properties(startup_resource_retire_views_${backend}_debug1 PROPERTIES
        FAIL_REGULAR_EXPRESSION "x2w-d3d12-debug .* id=654 ")
endforeach()
add_test(NAME startup_resource_retire_views_no_mirror_control_warp COMMAND startup_resource_retire_views warp)
set_tests_properties(startup_resource_retire_views_no_mirror_control_warp PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
    ENVIRONMENT "X2W_D3D12_BUDGET=1;X2W_D3D12_PERMISSIVE=1;X2W_D3D12_LIST_NOOP=1;X2W_D3D12_RENDER=1;X2W_D3D12_DEBUG=1;X2W_D3D12_RELEASE_RETIRED=1;X2W_D3D12_RELEASE_RETIRED_VIEWS=1;X2W_D3D12_NO_VISIBLE_HEAP_MIRROR=1"
    PASS_REGULAR_EXPRESSION "x2w-d3d12-debug .* id=654 ")
