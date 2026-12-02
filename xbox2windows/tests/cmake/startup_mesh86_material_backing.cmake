# A placed buffer whose desktop backing does not alias title memory: the Mesh86 material path adopts
# the existing backing, refreshes it at submit, and two GPU SRVs read distinct offsets. The mutant
# test keeps the bytes visible at adoption, so a stale second read must fail.
add_executable(startup_mesh86_material_backing tests/startup_mesh86_material_backing.cpp)
target_compile_features(startup_mesh86_material_backing PRIVATE cxx_std_17)
target_include_directories(startup_mesh86_material_backing PRIVATE src)
target_link_libraries(startup_mesh86_material_backing PRIVATE d3d12_xs_shim d3d12 dxgi d3dcompiler)

foreach(backend IN ITEMS warp hardware)
    add_test(NAME startup_mesh86_material_backing_${backend} COMMAND startup_mesh86_material_backing ${backend})
    set_tests_properties(startup_mesh86_material_backing_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
        ENVIRONMENT "X2W_D3D12_PERMISSIVE=1;X2W_D3D12_LIST_NOOP=1;X2W_D3D12_RENDER=1")
    add_test(NAME startup_mesh86_material_backing_mutant_${backend} COMMAND startup_mesh86_material_backing ${backend})
    set_tests_properties(startup_mesh86_material_backing_mutant_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
        WILL_FAIL TRUE
        ENVIRONMENT "X2W_D3D12_PERMISSIVE=1;X2W_D3D12_LIST_NOOP=1;X2W_D3D12_RENDER=1;X2W_TEST_LINEAR_BUFFER_MUTANT=skip-refresh")
    add_test(NAME startup_mesh86_material_backing_provenance_${backend} COMMAND startup_mesh86_material_backing ${backend})
    set_tests_properties(startup_mesh86_material_backing_provenance_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
        ENVIRONMENT "X2W_D3D12_PERMISSIVE=1;X2W_D3D12_LIST_NOOP=1;X2W_D3D12_RENDER=1;X2W_TEST_LINEAR_BUFFER_PROVENANCE=1")
endforeach()
