# A raw fixed VS/PS pair whose pixel stage exports depth alone (Refs #3541): the raw front end gives it SV_Depth;
# stencil, coverage, a compressed export and depth next to colour stay refused.
if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}")
    add_test(NAME native_raw_depth_export COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_raw_depth_export_check.py" "$<TARGET_FILE:compile_dxil>"
        "${DXC_BIN_DIR}")
endif()
