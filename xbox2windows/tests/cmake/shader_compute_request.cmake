# Portable C++17 unit, refusal, and mutation tests for the request
# keys, the pixel-input and RTV-variant text formats, and the
# file-backed request readers in src/shader_compute_request.cpp
# (Refs #1149): FNV-1a and the graphics/compute/mesh keys with their
# pinned values and revision fallbacks, pixel-input format/parse with
# every exact error, RTV variants from 1 to 8 formats with the
# 0xffffffff boundary, graphics/compute/container requests read from
# synthetic req_<key> files, and compute shape validation including
# the 28-byte state block A and the wave32 bit. No device is needed.
add_executable(shader_compute_request_check tests/shader_compute_request_check.cpp src/shader_compute_request.cpp)
target_include_directories(shader_compute_request_check PRIVATE src)
target_compile_features(shader_compute_request_check PRIVATE cxx_std_17)
foreach(shader_compute_request_case IN ITEMS
        fnv_and_keys pixel_input_format_parse rtv_variant read_pixel_input
        read_graphics read_graphics_rtv read_compute validate_compute_shape
        compute_wave32 read_container)
    add_test(NAME shader_compute_request_${shader_compute_request_case} COMMAND shader_compute_request_check ${shader_compute_request_case})
endforeach()
add_test(NAME shader_compute_request_all COMMAND shader_compute_request_check)
set_tests_properties(shader_compute_request_fnv_and_keys shader_compute_request_pixel_input_format_parse
    shader_compute_request_rtv_variant shader_compute_request_read_pixel_input
    shader_compute_request_read_graphics shader_compute_request_read_graphics_rtv
    shader_compute_request_read_compute shader_compute_request_validate_compute_shape
    shader_compute_request_compute_wave32 shader_compute_request_read_container
    shader_compute_request_all PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_physical_owns_last_page_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of shader_compute_request.cpp with one guard changed, and runs the
# case that guard must catch. Each control must fail (WILL_FAIL TRUE);
# a control that passes means its guard is untested. Unlike the
# header-mutation fragments, the mutated file here is the .cpp itself,
# so each control executable links the mutated copy directly.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/shader_compute_request.cpp)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/shader_compute_request.cpp" shader_compute_request_text)

# (a) The graphics default revision becomes the revision-28 string:
# the default key then equals the revision-28 key, so the pinned
# default key in fnv_and_keys fails.
string(REPLACE "constexpr char revision[] = \"x2w-startup-shader-29\";" "constexpr char revision[] = \"x2w-startup-shader-28\";"
    shader_compute_request_graphics_revision_text "${shader_compute_request_text}")
if(shader_compute_request_graphics_revision_text STREQUAL shader_compute_request_text)
    message(FATAL_ERROR "shader_compute_request.cpp lost the anchor used by shader_compute_request_graphics_revision_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_graphics_revision/shader_compute_request.cpp"
    "${shader_compute_request_graphics_revision_text}")
add_executable(shader_compute_request_graphics_revision_mut tests/shader_compute_request_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_graphics_revision/shader_compute_request.cpp")
target_include_directories(shader_compute_request_graphics_revision_mut PRIVATE src)
target_compile_features(shader_compute_request_graphics_revision_mut PRIVATE cxx_std_17)
add_test(NAME shader_compute_request_graphics_revision_mut COMMAND shader_compute_request_graphics_revision_mut fnv_and_keys)
set_tests_properties(shader_compute_request_graphics_revision_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The pixel-input contradiction check compares ena against itself
# instead of addr: a contradictory ena/addr pair is accepted, so the
# refusal in pixel_input_format_parse fails.
string(REPLACE "if (ena & ~addr)" "if (ena & ~ena)"
    shader_compute_request_pixel_contradictory_text "${shader_compute_request_text}")
if(shader_compute_request_pixel_contradictory_text STREQUAL shader_compute_request_text)
    message(FATAL_ERROR "shader_compute_request.cpp lost the anchor used by shader_compute_request_pixel_contradictory_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_pixel_contradictory/shader_compute_request.cpp"
    "${shader_compute_request_pixel_contradictory_text}")
add_executable(shader_compute_request_pixel_contradictory_mut tests/shader_compute_request_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_pixel_contradictory/shader_compute_request.cpp")
target_include_directories(shader_compute_request_pixel_contradictory_mut PRIVATE src)
target_compile_features(shader_compute_request_pixel_contradictory_mut PRIVATE cxx_std_17)
add_test(NAME shader_compute_request_pixel_contradictory_mut COMMAND shader_compute_request_pixel_contradictory_mut pixel_input_format_parse)
set_tests_properties(shader_compute_request_pixel_contradictory_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The compute .desc extent check reads the code size from the data
# size slot (offset 64) instead of the code size slot (offset 48): a
# valid request whose code and data sizes differ is refused as
# inconsistent, so read_compute fails.
string(REPLACE "read<uint64_t>(desc, 48) != code.size()" "read<uint64_t>(desc, 64) != code.size()"
    shader_compute_request_compute_extent_code_offset_text "${shader_compute_request_text}")
if(shader_compute_request_compute_extent_code_offset_text STREQUAL shader_compute_request_text)
    message(FATAL_ERROR "shader_compute_request.cpp lost the anchor used by shader_compute_request_compute_extent_code_offset_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_compute_extent_code_offset/shader_compute_request.cpp"
    "${shader_compute_request_compute_extent_code_offset_text}")
add_executable(shader_compute_request_compute_extent_code_offset_mut tests/shader_compute_request_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_compute_extent_code_offset/shader_compute_request.cpp")
target_include_directories(shader_compute_request_compute_extent_code_offset_mut PRIVATE src)
target_compile_features(shader_compute_request_compute_extent_code_offset_mut PRIVATE cxx_std_17)
add_test(NAME shader_compute_request_compute_extent_code_offset_mut COMMAND shader_compute_request_compute_extent_code_offset_mut read_compute)
set_tests_properties(shader_compute_request_compute_extent_code_offset_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The wave32 bit moves from bit 4 to bit 5 of state block A byte
# 18: a wave32 state block reads as wave64, so compute_wave32 fails.
string(REPLACE "state_a[18]) & 0x10" "state_a[18]) & 0x20"
    shader_compute_request_wave32_bit_text "${shader_compute_request_text}")
if(shader_compute_request_wave32_bit_text STREQUAL shader_compute_request_text)
    message(FATAL_ERROR "shader_compute_request.cpp lost the anchor used by shader_compute_request_wave32_bit_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_wave32_bit/shader_compute_request.cpp"
    "${shader_compute_request_wave32_bit_text}")
add_executable(shader_compute_request_wave32_bit_mut tests/shader_compute_request_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_wave32_bit/shader_compute_request.cpp")
target_include_directories(shader_compute_request_wave32_bit_mut PRIVATE src)
target_compile_features(shader_compute_request_wave32_bit_mut PRIVATE cxx_std_17)
add_test(NAME shader_compute_request_wave32_bit_mut COMMAND shader_compute_request_wave32_bit_mut compute_wave32)
set_tests_properties(shader_compute_request_wave32_bit_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) The RTV format ceiling drops by one: the 0xffffffff format that
# the variant boundary pins is refused as an invalid value, so
# rtv_variant fails.
string(REPLACE "value > 0xffffffffull" "value > 0xfffffffeull"
    shader_compute_request_rtv_format_boundary_text "${shader_compute_request_text}")
if(shader_compute_request_rtv_format_boundary_text STREQUAL shader_compute_request_text)
    message(FATAL_ERROR "shader_compute_request.cpp lost the anchor used by shader_compute_request_rtv_format_boundary_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_rtv_format_boundary/shader_compute_request.cpp"
    "${shader_compute_request_rtv_format_boundary_text}")
add_executable(shader_compute_request_rtv_format_boundary_mut tests/shader_compute_request_check.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/shader_compute_request_rtv_format_boundary/shader_compute_request.cpp")
target_include_directories(shader_compute_request_rtv_format_boundary_mut PRIVATE src)
target_compile_features(shader_compute_request_rtv_format_boundary_mut PRIVATE cxx_std_17)
add_test(NAME shader_compute_request_rtv_format_boundary_mut COMMAND shader_compute_request_rtv_format_boundary_mut rtv_variant)
set_tests_properties(shader_compute_request_rtv_format_boundary_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
