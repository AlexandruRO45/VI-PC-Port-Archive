# v_readfirstlane_b32 under an empty EXEC in split-halves guest wave64s (docs/experiments/native-wave64-readfirstlane-empty.md).
if(TARGET compile_dxil AND TARGET native_store_replay AND
   EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    foreach(mode controls hardware warp)
        add_test(NAME native_wave64_readfirstlane_empty_${mode} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_wave64_readfirstlane_empty_check.py" ${mode}
            "$<TARGET_FILE:compile_dxil>" "$<TARGET_FILE:native_store_replay>" "${DXC_BIN_DIR}")
    endforeach()
    set_tests_properties(native_wave64_readfirstlane_empty_controls PROPERTIES TIMEOUT 60)
    set_tests_properties(native_wave64_readfirstlane_empty_hardware native_wave64_readfirstlane_empty_warp
        PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
