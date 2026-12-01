# Source-built slot 57 shapes: the real MS/PS pair, the partial-EXEC opt-in refused by default
# and accepted with X2W_MESH57_PARTIAL_ZERO=1, the exact wrong-zero-VGPR refusal, the count clamp,
# the widened integer ALU subset and a byte-count root V# with an OFFEN offset.
if(EXISTS "${DXC_EXECUTABLE}" AND TARGET compile_dxil)
    add_test(NAME startup_mesh57_real_shape COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/startup_mesh57_real_shape_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_EXECUTABLE}")
    set_tests_properties(startup_mesh57_real_shape PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endif()
