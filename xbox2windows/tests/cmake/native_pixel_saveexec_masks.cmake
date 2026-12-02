# A wave64 pixel SAVEEXEC whose mask inverts or combines lane compares, with one or two EXECZ arms.
# _controls compiles the accepted shapes and the refusals and checks the DXIL; _warp and _hardware draw
# them and check every pixel's arm against the reference and its negative references.
if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_pixel_saveexec_masks_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_saveexec_masks_check.py" "$<TARGET_FILE:compile_dxil>"
        - "${DXC_BIN_DIR}" controls)
    set_tests_properties(native_pixel_saveexec_masks_controls PROPERTIES TIMEOUT 120)
endif()
if(TARGET compile_dxil AND TARGET offscreen_check AND EXISTS "${INTAKE_PYTHON}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME native_pixel_saveexec_masks_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_pixel_saveexec_masks_check.py" "$<TARGET_FILE:compile_dxil>"
            "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}" ${backend})
        set_tests_properties(native_pixel_saveexec_masks_${backend} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endforeach()
endif()
