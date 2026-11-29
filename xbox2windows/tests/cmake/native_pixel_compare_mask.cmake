# Pixel compare mask composed with VCC after whole-quad entry.
# native_pixel_compare_mask_ir checks the DXIL text. The container entry validates it through DXC.
# The draw entries read back the four combine results on WARP and on a physical GPU.
if(TARGET compile_dxil AND TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_pixel_compare_mask_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_compare_mask_check.py"
            "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
        set_tests_properties(native_pixel_compare_mask_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    endforeach()
    add_test(NAME native_pixel_compare_mask_container COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_compare_mask_check.py" container
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
endif()
if(TARGET native_pixel_ir_dump AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_compare_mask_ir COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_compare_mask_check.py" ir
        "$<TARGET_FILE:native_pixel_ir_dump>")
endif()
