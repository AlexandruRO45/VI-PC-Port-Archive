# Direct C++ compute: v_ceil_f64, v_floor_f64, v_trunc_f64 and v_rndne_f64 (#3518 follow-up). The ir mode
# runs the boundary values, a seeded sweep and the e64 forms through the IR interpreter; the controls
# compile and check every refusal guard; the readback needs shader model 6.6 with wave32 and otherwise
# reports a skip (77). Named to sort after native_f16_alu.cmake so native_compute_ir_dump is defined.
if(TARGET native_compute_ir_dump AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_round_f64_ir COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_round_f64_check.py" ir "$<TARGET_FILE:native_compute_ir_dump>")
    set_tests_properties(native_round_f64_ir PROPERTIES TIMEOUT 120)
endif()
if(TARGET compile_dxil AND TARGET native_store_replay AND
   EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME native_round_f64_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_round_f64_check.py" controls
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_round_f64_controls PROPERTIES TIMEOUT 120)
    add_test(NAME native_round_f64_hardware COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_round_f64_check.py" hardware
        "$<TARGET_FILE:native_store_replay>" "${DXC_BIN_DIR}")
    set_tests_properties(native_round_f64_hardware PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
