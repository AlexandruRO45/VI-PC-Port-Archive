# Use the same guard as the IR dump targets in the other test fragments.
if(TARGET compile_dxil AND TARGET native_store_replay AND EXISTS "${INTAKE_PYTHON}")
    set(smem_check "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_graphics_smem_addressing_check.py")
    add_test(NAME native_graphics_smem_addressing_controls
        COMMAND "${INTAKE_PYTHON}" -B "${smem_check}" controls "$<TARGET_FILE:native_pixel_ir_dump>"
            "$<TARGET_FILE:native_compute_ir_dump>")
    if(TARGET offscreen_check AND
       EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
        foreach(adapter warp hardware)
            add_test(NAME native_graphics_smem_addressing_${adapter}
                COMMAND "${INTAKE_PYTHON}" -B "${smem_check}" ${adapter} "$<TARGET_FILE:compile_dxil>"
                    "$<TARGET_FILE:offscreen_check>" "${DXC_BIN_DIR}")
            set_tests_properties(native_graphics_smem_addressing_${adapter} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
        endforeach()
    endif()
endif()
