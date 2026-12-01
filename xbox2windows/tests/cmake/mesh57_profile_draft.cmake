# Source-built slot 57 profile authoring: depth-stencil and blend decoding, the .t57
# attachment tuple, the color/depth stage classification, the reviewed-profile check
# that names every unresolved field, capture disagreement refusals, and an optional
# offline compile of the reviewed pixel entry.
if(TARGET compile_dxil AND EXISTS "${DXC_EXECUTABLE}")
    add_test(NAME mesh57_profile_draft COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/mesh57_profile_draft_check.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}")
else()
    add_test(NAME mesh57_profile_draft COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/mesh57_profile_draft_check.py")
endif()
set_tests_properties(mesh57_profile_draft PROPERTIES TIMEOUT 60)
