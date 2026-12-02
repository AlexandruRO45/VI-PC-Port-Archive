if(TARGET native_compute_pack_check)
    # Inject a fault at each of two boundaries in frontend sources built for this test.
    set(pack_fault_dir "${CMAKE_CURRENT_BINARY_DIR}/native_compute_pack_refusals")
    file(MAKE_DIRECTORY "${pack_fault_dir}")
    foreach(source IN ITEMS gfx1013_compute_native.cpp direct_compute_cache.cpp)
        set(pack_fault_source "${CMAKE_CURRENT_SOURCE_DIR}/src/${source}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${pack_fault_source}")
        file(READ "${pack_fault_source}" source_text)
        if(source STREQUAL "gfx1013_compute_native.cpp")
            set(anchor "    return translate_program(request, entry, direct_dxil, nullptr, HeapViewContract::none);")
            set(fault [=[    if (request.code.compare(0, 4, "\x01\x00\x80\xbf", 4) == 0)
        throw std::logic_error("forced translation failure");
]=])
        else()
            set(anchor "                auto program = cached_compute_ir(cache, digest, hit, [&] { return translate_compute(request, entry, true); });")
            set(fault [=[                if (request.code.compare(0, 4, "\x02\x00\x80\xbf", 4) == 0)
                    throw std::logic_error("forced pack record failure");
]=])
        endif()
        string(FIND "${source_text}" "${anchor}" fault_at)
        if(fault_at EQUAL -1)
            message(FATAL_ERROR "${source} lost the native compute pack refusal test anchor")
        endif()
        string(REPLACE "${anchor}" "${fault}${anchor}" source_text "${source_text}")
        file(CONFIGURE OUTPUT "${pack_fault_dir}/${source}" CONTENT "${source_text}" @ONLY)
    endforeach()
    add_executable(native_compute_pack_refusal_check tests/native_compute_pack_check.cpp
        "${pack_fault_dir}/gfx1013_compute_native.cpp" "${pack_fault_dir}/direct_compute_cache.cpp")
    target_include_directories(native_compute_pack_refusal_check PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(native_compute_pack_refusal_check PRIVATE x2w_shader_compiler)
    set_property(TARGET native_compute_pack_refusal_check PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

    add_test(NAME native_compute_pack_refusals COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/native_compute_pack_check.py" refusals "$<TARGET_FILE:native_compute_pack_check>"
        "$<TARGET_FILE:native_compute_pack_refusal_check>" "${DXC_BIN_DIR}")
    set_tests_properties(native_compute_pack_refusals PROPERTIES TIMEOUT 120)
endif()
