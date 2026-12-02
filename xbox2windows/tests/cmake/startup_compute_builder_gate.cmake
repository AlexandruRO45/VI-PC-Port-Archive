# All-or-none gate for the console BVH builder's compute pipeline set
# (src/startup_stubs/compute_builder_gate.h), without a device or a title module.
add_executable(startup_compute_builder_gate_check tests/startup_compute_builder_gate_check.cpp)
target_include_directories(startup_compute_builder_gate_check PRIVATE src)
target_compile_features(startup_compute_builder_gate_check PRIVATE cxx_std_17)
add_test(NAME startup_compute_builder_gate COMMAND startup_compute_builder_gate_check)

# A source-built module whose basename matches XboxBvhBuilder.dll, so the public slot 62 path can
# exercise the caller-module tag and the direct/indirect Dispatch gate.
add_library(startup_builder_module SHARED tests/startup_builder_module.cpp)
set_target_properties(startup_builder_module PROPERTIES OUTPUT_NAME XboxBvhBuilder)
target_compile_features(startup_builder_module PRIVATE cxx_std_17)
target_link_libraries(startup_builder_module PRIVATE d3d12)

add_executable(startup_compute_builder_gate_runtime tests/startup_compute_builder_gate_runtime.cpp)
target_compile_features(startup_compute_builder_gate_runtime PRIVATE cxx_std_17)
target_link_libraries(startup_compute_builder_gate_runtime PRIVATE d3d12_xs_shim d3d12 dxgi)
set(startup_builder_gate_header "${CMAKE_CURRENT_BINARY_DIR}/startup_builder_gate_cs.h")
add_custom_command(OUTPUT "${startup_builder_gate_header}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_0 -E main -Vn builder_gate_cs
        -Fh "${startup_builder_gate_header}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_builder_gate.hlsl"
    DEPENDS tests/startup_builder_gate.hlsl VERBATIM)
target_sources(startup_compute_builder_gate_runtime PRIVATE "${startup_builder_gate_header}")
target_include_directories(startup_compute_builder_gate_runtime PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
if(EXISTS "${INTAKE_PYTHON}")
    add_test(NAME startup_compute_builder_gate_runtime
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_builder_gate_runtime_check.py"
            "$<TARGET_FILE:startup_compute_builder_gate_runtime>" "$<TARGET_FILE:startup_builder_module>")
endif()

# Slot 67 request publication must keep its normal path with the gate enabled: slot 67 never
# carries the slot 62 builder tag.
if(EXISTS "${INTAKE_PYTHON}" AND TARGET startup_stream_consumer)
    add_test(NAME startup_compute_builder_gate_request_warp
        COMMAND "${INTAKE_PYTHON}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/startup_compute_request_check.py"
            "$<TARGET_FILE:startup_stream_consumer>")
    set_tests_properties(startup_compute_builder_gate_request_warp PROPERTIES
        ENVIRONMENT "X2W_COMPUTE_BUILDER_GATE=1" TIMEOUT 180)
endif()

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/compute_builder_gate.h with one guard dropped
# or weakened, and runs the whole check with no arguments (the check exits
# 1 loudly on any FAIL line), which that guard must catch. Each control
# must fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested. Each one fails because the result is wrong, not because the
# build fails.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/compute_builder_gate.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/compute_builder_gate.h"
    startup_compute_builder_gate_text)

# (a) The module size guard only rejects shorter basenames,
# so a longer basename starting with the builder name is
# admitted: the check expects XboxBvhBuilder.dll.bak to be
# rejected and fails once it is accepted.
string(REPLACE "if (base.size() != expected_size) return false;"
    "if (base.size() < expected_size) return false;"
    startup_compute_builder_gate_module_size_guard_text "${startup_compute_builder_gate_text}")
if(startup_compute_builder_gate_module_size_guard_text STREQUAL startup_compute_builder_gate_text)
    message(FATAL_ERROR "compute_builder_gate.h lost the anchor used by startup_compute_builder_gate_module_size_guard_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_module_size_guard/startup_stubs/compute_builder_gate.h"
    "${startup_compute_builder_gate_module_size_guard_text}")
add_executable(startup_compute_builder_gate_module_size_guard_mut tests/startup_compute_builder_gate_check.cpp)
target_include_directories(startup_compute_builder_gate_module_size_guard_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_module_size_guard" src)
target_compile_features(startup_compute_builder_gate_module_size_guard_mut PRIVATE cxx_std_17)
add_test(NAME startup_compute_builder_gate_module_size_guard_mut
    COMMAND startup_compute_builder_gate_module_size_guard_mut)
set_tests_properties(startup_compute_builder_gate_module_size_guard_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The case fold of the input letter is dropped, so an
# upper-case module name no longer matches the folded
# expected name: the check expects xboxbvHBuilder.DLL to
# match and fails once it is rejected.
string(REPLACE "if (got >= L'A' && got <= L'Z') got = static_cast<wchar_t>(got - L'A' + L'a');"
    "if (got >= L'A' && got <= L'Z') (void)got;"
    startup_compute_builder_gate_module_case_fold_text "${startup_compute_builder_gate_text}")
if(startup_compute_builder_gate_module_case_fold_text STREQUAL startup_compute_builder_gate_text)
    message(FATAL_ERROR "compute_builder_gate.h lost the anchor used by startup_compute_builder_gate_module_case_fold_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_module_case_fold/startup_stubs/compute_builder_gate.h"
    "${startup_compute_builder_gate_module_case_fold_text}")
add_executable(startup_compute_builder_gate_module_case_fold_mut tests/startup_compute_builder_gate_check.cpp)
target_include_directories(startup_compute_builder_gate_module_case_fold_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_module_case_fold" src)
target_compile_features(startup_compute_builder_gate_module_case_fold_mut PRIVATE cxx_std_17)
add_test(NAME startup_compute_builder_gate_module_case_fold_mut
    COMMAND startup_compute_builder_gate_module_case_fold_mut)
set_tests_properties(startup_compute_builder_gate_module_case_fold_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The with_pso decrement on toggling a repeated
# pipeline back to missing is dropped, so the PSO count
# stays high: the check expects with_pso to fall back to 2
# after the toggle and fails once it stays 3.
string(REPLACE "else --with_pso_;"
    "else (void)0;"
    startup_compute_builder_gate_toggle_decrement_text "${startup_compute_builder_gate_text}")
if(startup_compute_builder_gate_toggle_decrement_text STREQUAL startup_compute_builder_gate_text)
    message(FATAL_ERROR "compute_builder_gate.h lost the anchor used by startup_compute_builder_gate_toggle_decrement_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_toggle_decrement/startup_stubs/compute_builder_gate.h"
    "${startup_compute_builder_gate_toggle_decrement_text}")
add_executable(startup_compute_builder_gate_toggle_decrement_mut tests/startup_compute_builder_gate_check.cpp)
target_include_directories(startup_compute_builder_gate_toggle_decrement_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_toggle_decrement" src)
target_compile_features(startup_compute_builder_gate_toggle_decrement_mut PRIVATE cxx_std_17)
add_test(NAME startup_compute_builder_gate_toggle_decrement_mut
    COMMAND startup_compute_builder_gate_toggle_decrement_mut)
set_tests_properties(startup_compute_builder_gate_toggle_decrement_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The capacity latch no longer latches the gate off,
# so the 65th pipeline is refused but the gate reports
# itself as still on: the check expects off() and the
# "builder pipeline table is full" reason and fails once
# the gate stays on with no reason.
string(REPLACE "note_failed(\"builder pipeline table is full\");"
    "(void)0;"
    startup_compute_builder_gate_capacity_latch_text "${startup_compute_builder_gate_text}")
if(startup_compute_builder_gate_capacity_latch_text STREQUAL startup_compute_builder_gate_text)
    message(FATAL_ERROR "compute_builder_gate.h lost the anchor used by startup_compute_builder_gate_capacity_latch_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_capacity_latch/startup_stubs/compute_builder_gate.h"
    "${startup_compute_builder_gate_capacity_latch_text}")
add_executable(startup_compute_builder_gate_capacity_latch_mut tests/startup_compute_builder_gate_check.cpp)
target_include_directories(startup_compute_builder_gate_capacity_latch_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_capacity_latch" src)
target_compile_features(startup_compute_builder_gate_capacity_latch_mut PRIVATE cxx_std_17)
add_test(NAME startup_compute_builder_gate_capacity_latch_mut
    COMMAND startup_compute_builder_gate_capacity_latch_mut)
set_tests_properties(startup_compute_builder_gate_capacity_latch_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) note_pso no longer marks the entry real, so the
# pipeline stays missing while with_pso still counts it:
# the check expects missing_at(0) to be nullptr after
# filling the first entry of a partial set and fails once
# it still returns the pipeline.
string(REPLACE "entries_[i].real = true;"
    "entries_[i].real = false;"
    startup_compute_builder_gate_note_pso_real_text "${startup_compute_builder_gate_text}")
if(startup_compute_builder_gate_note_pso_real_text STREQUAL startup_compute_builder_gate_text)
    message(FATAL_ERROR "compute_builder_gate.h lost the anchor used by startup_compute_builder_gate_note_pso_real_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_note_pso_real/startup_stubs/compute_builder_gate.h"
    "${startup_compute_builder_gate_note_pso_real_text}")
add_executable(startup_compute_builder_gate_note_pso_real_mut tests/startup_compute_builder_gate_check.cpp)
target_include_directories(startup_compute_builder_gate_note_pso_real_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_note_pso_real" src)
target_compile_features(startup_compute_builder_gate_note_pso_real_mut PRIVATE cxx_std_17)
add_test(NAME startup_compute_builder_gate_note_pso_real_mut
    COMMAND startup_compute_builder_gate_note_pso_real_mut)
set_tests_properties(startup_compute_builder_gate_note_pso_real_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) decide allows any non-empty tracked set, so a set
# with a missing pipeline is allowed: the check expects
# refuse_missing for one missing pipeline and fails once
# it returns allow.
string(REPLACE "if (tracked_ && with_pso_ == tracked_) return BuilderGateDecision::allow;"
    "if (tracked_) return BuilderGateDecision::allow;"
    startup_compute_builder_gate_decide_allow_text "${startup_compute_builder_gate_text}")
if(startup_compute_builder_gate_decide_allow_text STREQUAL startup_compute_builder_gate_text)
    message(FATAL_ERROR "compute_builder_gate.h lost the anchor used by startup_compute_builder_gate_decide_allow_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_decide_allow/startup_stubs/compute_builder_gate.h"
    "${startup_compute_builder_gate_decide_allow_text}")
add_executable(startup_compute_builder_gate_decide_allow_mut tests/startup_compute_builder_gate_check.cpp)
target_include_directories(startup_compute_builder_gate_decide_allow_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_compute_builder_gate_decide_allow" src)
target_compile_features(startup_compute_builder_gate_decide_allow_mut PRIVATE cxx_std_17)
add_test(NAME startup_compute_builder_gate_decide_allow_mut
    COMMAND startup_compute_builder_gate_decide_allow_mut)
set_tests_properties(startup_compute_builder_gate_decide_allow_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
