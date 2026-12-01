# Direct C++ compute: v_cmp_*/v_cmpx_*_f64 and v_cmp/cmpx_class_f64 (#3518 follow-up). The ir mode
# dumps every form and checks the store addresses; the controls compile and check every refusal guard;
# the readback needs shader model 6.6 with wave32 and otherwise reports a skip (77). This fragment
# sorts before native_f16_alu.cmake, which defines native_compute_ir_dump, so the ir test is gated
# on the same conditions that define that target and refers to it through a generator expression.
if(TARGET compile_dxil AND TARGET native_store_replay AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_cmp_f64_ir COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_cmp_f64_check.py" ir "$<TARGET_FILE:native_compute_ir_dump>")
    set_tests_properties(native_cmp_f64_ir PROPERTIES TIMEOUT 120)
endif()
if(TARGET compile_dxil AND TARGET native_store_replay AND
   EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME native_cmp_f64_controls COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_cmp_f64_check.py" controls
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
    set_tests_properties(native_cmp_f64_controls PROPERTIES TIMEOUT 180)
    add_test(NAME native_cmp_f64_hardware COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_cmp_f64_check.py" hardware
        "$<TARGET_FILE:native_store_replay>" "${DXC_BIN_DIR}")
    set_tests_properties(native_cmp_f64_hardware PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
