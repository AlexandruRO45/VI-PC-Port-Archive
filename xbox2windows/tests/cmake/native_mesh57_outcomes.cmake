if(TARGET compile_dxil AND TARGET startup_indirect_draw_indexed
        AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_mesh57_outcomes_${backend} COMMAND startup_indirect_draw_indexed ${backend} mesh)
        set_tests_properties(native_mesh57_outcomes_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
            ENVIRONMENT "X2W_TEST_NATIVE_MESH57=1;X2W_TEST_NATIVE_MESH57_OUTCOMES=1;X2W_NATIVE_SHADERS=${DXC_BIN_DIR}")
    endforeach()
endif()
