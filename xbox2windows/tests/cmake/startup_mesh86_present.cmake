# Issue #3641: one source-built slot 86 DrawMesh through the target and the presented frame.
# The fixture publishes the constants-only request of tests/startup_indirect_mesh.hlsl, records one
# DispatchMesh with groups (1,1,1), reads the target back before composition, composites the target as
# plane 0 with the window's plane selection and compositor, and reads the presented frame back. The
# skipped-draw control and the sampled root SRV shape's first refusal must leave both frames clear. With
# X2W_MESH86_PRESENT_TRACE=1, the record, close and submit rows must name one list pointer and recording.
if(EXISTS "${INTAKE_PYTHON}" AND TARGET startup_indirect_draw_indexed AND EXISTS "${DXC_EXECUTABLE}")
    foreach(backend IN ITEMS warp hardware)
        add_test(NAME startup_mesh86_present_${backend} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_SOURCE_DIR}/tests/startup_mesh86_present_check.py"
            "${DXC_EXECUTABLE}" "$<TARGET_FILE:startup_indirect_draw_indexed>" ${backend})
        set_tests_properties(startup_mesh86_present_${backend} PROPERTIES TIMEOUT 180 SKIP_RETURN_CODE 77)
    endforeach()
endif()
