# Slot 57 runtime acceptance (#3094 loader path): the consumer creates a fixed slot 57 pipeline from a mesh and
# pixel request, an earlier GPU compute dispatch writes the DispatchMesh arguments, and the draw reads that record,
# waits on a fence and renders 1024 pixels compared with the CPU rasteriser. Missing and truncated mesh or pixel
# bytecode must each leave the target cleared. The same published pair must keep the native refusal without
# X2W_ALLOW_PUBLISHED_MESH57_PAIR and draw only with that explicit opt-in. The publisher half reuses the mesh
# request exchange fixture.
if(EXISTS "${INTAKE_PYTHON}" AND TARGET startup_indirect_draw_indexed)
    foreach(adapter IN ITEMS warp hardware)
        add_test(NAME startup_mesh57_runtime_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/startup_mesh57_runtime_check.py"
            "$<TARGET_FILE:startup_indirect_draw_indexed>" "${DXC_EXECUTABLE}" ${adapter})
        set_tests_properties(startup_mesh57_runtime_${adapter} PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    endforeach()
endif()
