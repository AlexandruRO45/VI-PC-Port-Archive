# A pending slot 86 request translated and published by gfx2hlsl.py --pending.
if(TARGET compile_dxil AND TARGET startup_indirect_draw_indexed AND EXISTS "${INTAKE_PYTHON}" AND
   EXISTS "${DXC_EXECUTABLE}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME startup_mesh86_translate_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/startup_mesh86_translate_check.py"
            "$<TARGET_FILE:compile_dxil>" "${DXC_EXECUTABLE}"
            "$<TARGET_FILE:startup_indirect_draw_indexed>" ${backend})
        set_tests_properties(startup_mesh86_translate_${backend} PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    endforeach()
endif()
