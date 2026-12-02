# Unit tests for the named GFX10 register codes and operand encodings
# (src/gfx1013_registers.h): static_asserts pin every value, and one case
# per predicate checks its boundaries. Header-only, portable C++17, no device.
add_executable(gfx1013_registers_check tests/gfx1013_registers_check.cpp)
target_include_directories(gfx1013_registers_check PRIVATE src)
target_compile_features(gfx1013_registers_check PRIVATE cxx_std_17)
if(MSVC)
    target_compile_options(gfx1013_registers_check PRIVATE /W4 /permissive- /WX)
endif()
foreach(registers_case IN ITEMS general_sgpr inline_int vgpr)
    add_test(NAME gfx1013_registers_${registers_case}
        COMMAND gfx1013_registers_check ${registers_case})
    set_tests_properties(gfx1013_registers_${registers_case} PROPERTIES TIMEOUT 60)
endforeach()
add_test(NAME gfx1013_registers_all COMMAND gfx1013_registers_check)
set_tests_properties(gfx1013_registers_all PROPERTIES TIMEOUT 60)
