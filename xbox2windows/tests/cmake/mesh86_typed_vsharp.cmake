# Unit tests for src/startup_stubs/mesh86_typed_vsharp.h: the V# word 3 checks slot 86 applies before it binds
# a buffer_load_format_x source from a descriptor table as an R32_UINT view. Header-only, no device.
add_executable(mesh86_typed_vsharp_check tests/mesh86_typed_vsharp_check.cpp)
target_include_directories(mesh86_typed_vsharp_check PRIVATE src)
target_compile_features(mesh86_typed_vsharp_check PRIVATE cxx_std_17)
foreach(mesh86_typed_vsharp_case IN ITEMS identity_map dword_formats other_formats linear_addressing guest_words)
    add_test(NAME mesh86_typed_vsharp_${mesh86_typed_vsharp_case}
        COMMAND mesh86_typed_vsharp_check ${mesh86_typed_vsharp_case})
    set_tests_properties(mesh86_typed_vsharp_${mesh86_typed_vsharp_case} PROPERTIES TIMEOUT 60)
endforeach()

# Mutation controls: each builds the check against a copy of the header with one guard changed and runs the
# case that guard must catch. Each control must fail (WILL_FAIL TRUE).
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/mesh86_typed_vsharp.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/mesh86_typed_vsharp.h" mesh86_typed_vsharp_text)
foreach(mesh86_typed_vsharp_mut IN ITEMS wide_format any_map any_swizzle any_tid)
    if(mesh86_typed_vsharp_mut STREQUAL "wide_format")
        # The 32-bit formats widened by one: other_formats sees 23 accepted.
        set(mesh86_typed_vsharp_from "format <= 22u")
        set(mesh86_typed_vsharp_to "format <= 23u")
        set(mesh86_typed_vsharp_case other_formats)
    elseif(mesh86_typed_vsharp_mut STREQUAL "any_swizzle")
        # SWIZZLE_ENABLE is no longer checked: linear_addressing sees a swizzled V# accepted.
        set(mesh86_typed_vsharp_from "!(word1 & 0x80000000u)")
        set(mesh86_typed_vsharp_to "(word1 == word1)")
        set(mesh86_typed_vsharp_case linear_addressing)
    elseif(mesh86_typed_vsharp_mut STREQUAL "any_tid")
        # ADD_TID_ENABLE is no longer checked: linear_addressing sees a thread-ID V# accepted.
        set(mesh86_typed_vsharp_from "!(word3 & 0x00800000u)")
        set(mesh86_typed_vsharp_to "(word3 == word3)")
        set(mesh86_typed_vsharp_case linear_addressing)
    else()
        # The component map is no longer checked: identity_map sees a swizzle accepted.
        set(mesh86_typed_vsharp_from "return (word3 & 0xfffu) == 0xfacu;")
        set(mesh86_typed_vsharp_to "return word3 == word3;")
        set(mesh86_typed_vsharp_case identity_map)
    endif()
    string(REPLACE "${mesh86_typed_vsharp_from}" "${mesh86_typed_vsharp_to}"
        mesh86_typed_vsharp_mutated "${mesh86_typed_vsharp_text}")
    if(mesh86_typed_vsharp_mutated STREQUAL mesh86_typed_vsharp_text)
        message(FATAL_ERROR "mesh86_typed_vsharp.h lost the anchor for mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}_mut")
    endif()
    set(mesh86_typed_vsharp_dir "${CMAKE_CURRENT_BINARY_DIR}/mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}")
    file(MAKE_DIRECTORY "${mesh86_typed_vsharp_dir}/startup_stubs")
    file(WRITE "${mesh86_typed_vsharp_dir}/startup_stubs/mesh86_typed_vsharp.h" "${mesh86_typed_vsharp_mutated}")
    add_executable(mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}_mut tests/mesh86_typed_vsharp_check.cpp)
    target_include_directories(mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}_mut BEFORE PRIVATE
        "${mesh86_typed_vsharp_dir}" src)
    target_compile_features(mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}_mut PRIVATE cxx_std_17)
    add_test(NAME mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}_mut
        COMMAND mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}_mut ${mesh86_typed_vsharp_case})
    set_tests_properties(mesh86_typed_vsharp_${mesh86_typed_vsharp_mut}_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
endforeach()
