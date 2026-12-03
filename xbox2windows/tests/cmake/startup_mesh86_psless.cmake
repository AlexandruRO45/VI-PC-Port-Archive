# A mesh-only slot 86 fixture whose root is one mesh-visible root SRV.  The
# translator publishes profile 6 from the mesh stage alone; the second run
# creates the desktop PSO, reads the SRV word and writes depth 0.5.  A missing
# proof, an unproven SRV and a pixel-stage profile are negative controls.
if(EXISTS "${INTAKE_PYTHON}" AND TARGET startup_indirect_draw_indexed AND EXISTS "${DXC_EXECUTABLE}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME startup_mesh86_psless_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/startup_mesh86_psless_check.py"
            "${DXC_EXECUTABLE}" "$<TARGET_FILE:startup_indirect_draw_indexed>" ${backend})
        set_tests_properties(startup_mesh86_psless_${backend} PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    endforeach()
endif()
