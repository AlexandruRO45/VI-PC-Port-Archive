foreach(backend IN ITEMS warp hardware)
    add_test(NAME startup_mesh_title_snapshot_${backend}
        COMMAND startup_indirect_draw_indexed ${backend} mesh-lease-writer)
    set_tests_properties(startup_mesh_title_snapshot_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
        ENVIRONMENT "X2W_MESH86_FIXTURE_XMEM=$<TARGET_FILE:xmem_shim>;X2W_D3D12_TITLE_COPY_SNAPSHOT=1;X2W_TEST_MESH_TITLE_SNAPSHOT=1")
endforeach()
