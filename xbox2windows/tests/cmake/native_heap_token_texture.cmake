# GPU-selected heap textures in compute through view tokens, translated natively (#3023 stage 3, PR 1).
# _controls compiles source-written requests (manifest lines, refusals); the fixture runs the translated programs on a host
# heap with one range per dimension. _warp skips (77): WARP has no 32-lane waves.
if(TARGET compile_dxil AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll" AND EXISTS "${INTAKE_PYTHON}")
    add_executable(native_heap_token_texture tests/native_heap_token_texture.cpp tests/desktop_gpu.cpp)
    target_include_directories(native_heap_token_texture PRIVATE src tests)
    target_link_libraries(native_heap_token_texture PRIVATE x2w_shader_compiler d3d12 dxgi d3dcompiler)
    set_property(TARGET native_heap_token_texture PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    foreach(adapter IN ITEMS controls warp hardware)
        add_test(NAME native_heap_token_texture_${adapter} COMMAND "${INTAKE_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_heap_token_texture_check.py"
            "$<TARGET_FILE:native_heap_token_texture>" "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" ${adapter})
        set_tests_properties(native_heap_token_texture_${adapter} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endforeach()
endif()
