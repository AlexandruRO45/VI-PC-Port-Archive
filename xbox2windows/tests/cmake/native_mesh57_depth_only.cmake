if(TARGET compile_dxil AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    foreach(backend warp hardware)
        add_test(NAME native_fixed_mesh57_depth_only_${backend} COMMAND startup_indirect_draw_indexed ${backend} mesh)
        set_tests_properties(native_fixed_mesh57_depth_only_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
            ENVIRONMENT "X2W_TEST_NATIVE_MESH57=1;X2W_TEST_NATIVE_MESH57_DEPTH_ONLY=1;X2W_NATIVE_SHADERS=${DXC_BIN_DIR}")
    endforeach()
endif()
