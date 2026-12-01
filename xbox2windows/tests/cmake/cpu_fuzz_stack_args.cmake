# Stack-argument differential fuzz area (stack_args): internal callees taking 5th-8th
# stack arguments ([rsp+20h]..[rsp+38h]) in 8/16/32/64-bit widths, plus forwarding,
# recursive and conditional callers, with a stack-slot-swapping mutant compiled with /O2.
if(EXISTS "${INTAKE_PYTHON}")
    set(CPU_FUZZ_STACK_ARGS_SEED "0x57A6" CACHE STRING "Seed for the CPU differential fuzz stack-args test")
    set(CPU_FUZZ_STACK_ARGS_FUNCTIONS "24" CACHE STRING "Number of generated functions in the CPU differential fuzz stack-args test")
    set(cpu_fuzz_stack_args_asm "${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args.asm")
    set(cpu_fuzz_stack_args_def "${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args.def")
    add_custom_command(OUTPUT "${cpu_fuzz_stack_args_asm}" "${cpu_fuzz_stack_args_def}"
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tools/fuzz_cpu.py" emit
            "${CPU_FUZZ_STACK_ARGS_SEED}" "${CPU_FUZZ_STACK_ARGS_FUNCTIONS}"
            "${cpu_fuzz_stack_args_asm}" "${cpu_fuzz_stack_args_def}" --area stack_args
        DEPENDS "${CMAKE_SOURCE_DIR}/tools/fuzz_cpu.py" VERBATIM)
    add_library(cpu_fuzz_stack_args SHARED "${cpu_fuzz_stack_args_asm}" "${cpu_fuzz_stack_args_def}")
    set_target_properties(cpu_fuzz_stack_args PROPERTIES LINKER_LANGUAGE CXX)
    target_link_options(cpu_fuzz_stack_args PRIVATE /NOENTRY /NODEFAULTLIB /INCREMENTAL:NO /OPT:NOICF)

    set(cpu_fuzz_stack_args_lifted "${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args_lifted.cpp")
    add_custom_command(OUTPUT "${cpu_fuzz_stack_args_lifted}"
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tools/fuzz_cpu.py" translate
            "${CPU_FUZZ_STACK_ARGS_SEED}" "${CPU_FUZZ_STACK_ARGS_FUNCTIONS}"
            "$<TARGET_FILE:cpu_fuzz_stack_args>" "${cpu_fuzz_stack_args_lifted}" --area stack_args
        DEPENDS cpu_fuzz_stack_args "${CMAKE_SOURCE_DIR}/tools/fuzz_cpu.py"
            "${CMAKE_SOURCE_DIR}/tools/cpu_switch_aot.py" "${CMAKE_SOURCE_DIR}/tools/cpu_leaf_aot.py"
            "${CMAKE_SOURCE_DIR}/tools/cpu_call_aot.py" "${CMAKE_SOURCE_DIR}/tools/cpu_ranges.py" VERBATIM)
    add_library(cpu_fuzz_stack_args_lifted SHARED "${cpu_fuzz_stack_args_lifted}")
    target_compile_features(cpu_fuzz_stack_args_lifted PRIVATE cxx_std_20)

    set(cpu_fuzz_stack_args_mutant "${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args_mutant.cpp")
    add_custom_command(OUTPUT "${cpu_fuzz_stack_args_mutant}"
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_SOURCE_DIR}/tools/fuzz_cpu.py" translate
            "${CPU_FUZZ_STACK_ARGS_SEED}" "${CPU_FUZZ_STACK_ARGS_FUNCTIONS}"
            "$<TARGET_FILE:cpu_fuzz_stack_args>" "${cpu_fuzz_stack_args_mutant}" --area stack_args --mutant
        DEPENDS cpu_fuzz_stack_args "${CMAKE_SOURCE_DIR}/tools/fuzz_cpu.py"
            "${CMAKE_SOURCE_DIR}/tools/cpu_switch_aot.py" "${CMAKE_SOURCE_DIR}/tools/cpu_leaf_aot.py"
            "${CMAKE_SOURCE_DIR}/tools/cpu_call_aot.py" "${CMAKE_SOURCE_DIR}/tools/cpu_ranges.py" VERBATIM)

    set(cpu_fuzz_stack_args_o2_dll "${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args_lifted_o2.dll")
    add_custom_command(OUTPUT "${cpu_fuzz_stack_args_o2_dll}"
        COMMAND "${CMAKE_CXX_COMPILER}" /nologo /O2 /W4 /LD "${cpu_fuzz_stack_args_lifted}"
            "/Fo${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args_lifted_o2.obj" "/Fe${cpu_fuzz_stack_args_o2_dll}"
        DEPENDS "${cpu_fuzz_stack_args_lifted}" VERBATIM)

    set(cpu_fuzz_stack_args_mutant_o2_dll "${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args_mutant_o2.dll")
    add_custom_command(OUTPUT "${cpu_fuzz_stack_args_mutant_o2_dll}"
        COMMAND "${CMAKE_CXX_COMPILER}" /nologo /O2 /W4 /LD "${cpu_fuzz_stack_args_mutant}"
            "/Fo${CMAKE_CURRENT_BINARY_DIR}/cpu_fuzz_stack_args_mutant_o2.obj" "/Fe${cpu_fuzz_stack_args_mutant_o2_dll}"
        DEPENDS "${cpu_fuzz_stack_args_mutant}" VERBATIM)

    add_custom_target(cpu_fuzz_stack_args_o2 ALL DEPENDS
        "${cpu_fuzz_stack_args_o2_dll}" "${cpu_fuzz_stack_args_mutant_o2_dll}")

    add_test(NAME cpu_aot_fuzz_stack_args COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tools/fuzz_cpu.py" check "${CPU_FUZZ_STACK_ARGS_SEED}" "${CPU_FUZZ_STACK_ARGS_FUNCTIONS}"
        "$<TARGET_FILE:cpu_fuzz_stack_args>" "$<TARGET_FILE:cpu_fuzz_stack_args_lifted>" "${cpu_fuzz_stack_args_o2_dll}"
        --area stack_args --mutant "${cpu_fuzz_stack_args_mutant_o2_dll}")
    set_tests_properties(cpu_aot_fuzz_stack_args PROPERTIES TIMEOUT 60)

    add_test(NAME tooling_fuzz_cpu_stack_args_check COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_SOURCE_DIR}/tests/fuzz_cpu_stack_args_check.py"
        --native "$<TARGET_FILE:cpu_fuzz_stack_args>"
        --lifted "$<TARGET_FILE:cpu_fuzz_stack_args_lifted>"
        --o2 "${cpu_fuzz_stack_args_o2_dll}"
        --mutant "${cpu_fuzz_stack_args_mutant_o2_dll}"
        --seed "${CPU_FUZZ_STACK_ARGS_SEED}"
        --count "${CPU_FUZZ_STACK_ARGS_FUNCTIONS}")
    set_tests_properties(tooling_fuzz_cpu_stack_args_check PROPERTIES TIMEOUT 60)
endif()
