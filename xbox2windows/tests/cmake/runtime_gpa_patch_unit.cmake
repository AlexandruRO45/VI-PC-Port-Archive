# Portable C++17 unit, malformed-PE boundary, and mutation tests for
# x2w_runtime_patch (src/startup_stubs/runtime_gpa_patch.h, Refs #1149):
# dll_is_xgameruntime (exact lower, mixed and upper case, null, empty,
# a short prefix, an extra suffix); the case-sensitive import names
# and classify (GetProcAddress from any DLL, QueryApiImpl only from
# xgameruntime.dll, all rejections leaving kind unchanged);
# readable_range (null base, zero bytes, an RVA past the image, the
# overflow guard, the exact end) and c_string_in_image (a NUL at the
# last byte, an unterminated string); the packed struct layout
# (DosStub 64 bytes with e_lfanew at 60, ImportDesc 20, DelayDesc 32);
# and visit_imports / visit_imports_with over synthetic PE32+ images
# (regular imports, delay imports flagged delay_import, an ordinal
# thunk skipped while later named thunks are still visited, bad DOS
# magic, a negative e_lfanew, a bad PE signature, PE32 rejected,
# truncated headers, a sparse null-name descriptor skipped, an
# unterminated hint string skipped, a custom classifier returning
# Kind::registry, null and empty images, an all-zero descriptor
# terminating the walk, and zero-size import/delay directories). No
# device is needed: the check is header-only against src.
add_executable(runtime_gpa_patch_unit_check tests/runtime_gpa_patch_unit_check.cpp)
target_include_directories(runtime_gpa_patch_unit_check PRIVATE src)
target_compile_features(runtime_gpa_patch_unit_check PRIVATE cxx_std_17)
foreach(runtime_gpa_patch_unit_case IN ITEMS
        dll_exact_lower dll_mixed_case dll_upper_case dll_nullptr
        dll_empty dll_short_prefix dll_extra_suffix
        import_gpa_case_sensitive import_query_case_sensitive
        classify_gpa_any_dll classify_query_only_xgameruntime
        classify_rejects readable_null_and_zero_bytes
        readable_rva_beyond readable_overflow_guard
        readable_exact_end c_string_nul_at_last_byte
        c_string_unterminated layout_structs visit_regular_imports
        visit_delay_imports visit_ordinal_skipped visit_bad_dos_magic
        visit_negative_lfanew visit_bad_pe_signature
        visit_pe32_rejected visit_truncated_headers
        visit_sparse_descriptor_skipped visit_unterminated_hint_skipped
        visit_custom_classifier_registry visit_null_and_empty_image
        visit_zero_descriptor_terminates visit_import_dir_size_zero)
    add_test(NAME runtime_gpa_patch_unit_${runtime_gpa_patch_unit_case}
        COMMAND runtime_gpa_patch_unit_check ${runtime_gpa_patch_unit_case})
endforeach()
add_test(NAME runtime_gpa_patch_unit_all COMMAND runtime_gpa_patch_unit_check)
set_tests_properties(
    runtime_gpa_patch_unit_dll_exact_lower
    runtime_gpa_patch_unit_dll_mixed_case
    runtime_gpa_patch_unit_dll_upper_case runtime_gpa_patch_unit_dll_nullptr
    runtime_gpa_patch_unit_dll_empty runtime_gpa_patch_unit_dll_short_prefix
    runtime_gpa_patch_unit_dll_extra_suffix
    runtime_gpa_patch_unit_import_gpa_case_sensitive
    runtime_gpa_patch_unit_import_query_case_sensitive
    runtime_gpa_patch_unit_classify_gpa_any_dll
    runtime_gpa_patch_unit_classify_query_only_xgameruntime
    runtime_gpa_patch_unit_classify_rejects
    runtime_gpa_patch_unit_readable_null_and_zero_bytes
    runtime_gpa_patch_unit_readable_rva_beyond
    runtime_gpa_patch_unit_readable_overflow_guard
    runtime_gpa_patch_unit_readable_exact_end
    runtime_gpa_patch_unit_c_string_nul_at_last_byte
    runtime_gpa_patch_unit_c_string_unterminated
    runtime_gpa_patch_unit_layout_structs
    runtime_gpa_patch_unit_visit_regular_imports
    runtime_gpa_patch_unit_visit_delay_imports
    runtime_gpa_patch_unit_visit_ordinal_skipped
    runtime_gpa_patch_unit_visit_bad_dos_magic
    runtime_gpa_patch_unit_visit_negative_lfanew
    runtime_gpa_patch_unit_visit_bad_pe_signature
    runtime_gpa_patch_unit_visit_pe32_rejected
    runtime_gpa_patch_unit_visit_truncated_headers
    runtime_gpa_patch_unit_visit_sparse_descriptor_skipped
    runtime_gpa_patch_unit_visit_unterminated_hint_skipped
    runtime_gpa_patch_unit_visit_custom_classifier_registry
    runtime_gpa_patch_unit_visit_null_and_empty_image
    runtime_gpa_patch_unit_visit_zero_descriptor_terminates
    runtime_gpa_patch_unit_visit_import_dir_size_zero
    runtime_gpa_patch_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/runtime_gpa_patch.h with one guard dropped, and
# runs the case that guard must catch. Each control must fail (WILL_FAIL
# TRUE); a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/runtime_gpa_patch.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/runtime_gpa_patch.h"
    runtime_gpa_patch_unit_text)

# (a) The DLL-name suffix check is gone: dll_extra_suffix expects
# "xgameruntime.dll2" to be rejected and fails once it is accepted.
string(REPLACE "return name[sizeof(expect) - 1] == 0;"
    "return true;"
    runtime_gpa_patch_unit_dll_suffix_text "${runtime_gpa_patch_unit_text}")
if(runtime_gpa_patch_unit_dll_suffix_text STREQUAL runtime_gpa_patch_unit_text)
    message(FATAL_ERROR "runtime_gpa_patch.h lost the anchor used by runtime_gpa_patch_unit_dll_suffix_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_dll_suffix/startup_stubs/runtime_gpa_patch.h"
    "${runtime_gpa_patch_unit_dll_suffix_text}")
add_executable(runtime_gpa_patch_unit_dll_suffix_mut tests/runtime_gpa_patch_unit_check.cpp)
target_include_directories(runtime_gpa_patch_unit_dll_suffix_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_dll_suffix" src)
target_compile_features(runtime_gpa_patch_unit_dll_suffix_mut PRIVATE cxx_std_17)
add_test(NAME runtime_gpa_patch_unit_dll_suffix_mut
    COMMAND runtime_gpa_patch_unit_dll_suffix_mut dll_extra_suffix)
set_tests_properties(runtime_gpa_patch_unit_dll_suffix_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) QueryApiImpl is accepted from any DLL: classify_query_only_xgameruntime
# expects kernel32.dll QueryApiImpl to be rejected and fails once it is accepted.
string(REPLACE "if (dll_is_xgameruntime(dll_name) && import_is_query_api_impl(import_name)) {"
    "if ((void)dll_name, import_is_query_api_impl(import_name)) {"
    runtime_gpa_patch_unit_query_gate_text "${runtime_gpa_patch_unit_text}")
if(runtime_gpa_patch_unit_query_gate_text STREQUAL runtime_gpa_patch_unit_text)
    message(FATAL_ERROR "runtime_gpa_patch.h lost the anchor used by runtime_gpa_patch_unit_query_gate_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_query_gate/startup_stubs/runtime_gpa_patch.h"
    "${runtime_gpa_patch_unit_query_gate_text}")
add_executable(runtime_gpa_patch_unit_query_gate_mut tests/runtime_gpa_patch_unit_check.cpp)
target_include_directories(runtime_gpa_patch_unit_query_gate_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_query_gate" src)
target_compile_features(runtime_gpa_patch_unit_query_gate_mut PRIVATE cxx_std_17)
add_test(NAME runtime_gpa_patch_unit_query_gate_mut
    COMMAND runtime_gpa_patch_unit_query_gate_mut classify_query_only_xgameruntime)
set_tests_properties(runtime_gpa_patch_unit_query_gate_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The PE32+ magic check accepts PE32 instead: visit_regular_imports
# expects 4 hits from a PE32+ image and fails once the walk returns 0.
string(REPLACE "if (magic != 0x20B) return 0;"
    "if (magic != 0x10B) return 0;"
    runtime_gpa_patch_unit_pe32_magic_text "${runtime_gpa_patch_unit_text}")
if(runtime_gpa_patch_unit_pe32_magic_text STREQUAL runtime_gpa_patch_unit_text)
    message(FATAL_ERROR "runtime_gpa_patch.h lost the anchor used by runtime_gpa_patch_unit_pe32_magic_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_pe32_magic/startup_stubs/runtime_gpa_patch.h"
    "${runtime_gpa_patch_unit_pe32_magic_text}")
add_executable(runtime_gpa_patch_unit_pe32_magic_mut tests/runtime_gpa_patch_unit_check.cpp)
target_include_directories(runtime_gpa_patch_unit_pe32_magic_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_pe32_magic" src)
target_compile_features(runtime_gpa_patch_unit_pe32_magic_mut PRIVATE cxx_std_17)
add_test(NAME runtime_gpa_patch_unit_pe32_magic_mut
    COMMAND runtime_gpa_patch_unit_pe32_magic_mut visit_regular_imports)
set_tests_properties(runtime_gpa_patch_unit_pe32_magic_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Ordinal thunks are no longer skipped: visit_ordinal_skipped expects
# 5 hits and fails once the ordinal's low bits are read as a name RVA.
string(REPLACE "if (oft.value & 0x8000000000000000ull) continue;"
    "if (false) continue;"
    runtime_gpa_patch_unit_ordinal_skip_text "${runtime_gpa_patch_unit_text}")
if(runtime_gpa_patch_unit_ordinal_skip_text STREQUAL runtime_gpa_patch_unit_text)
    message(FATAL_ERROR "runtime_gpa_patch.h lost the anchor used by runtime_gpa_patch_unit_ordinal_skip_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_ordinal_skip/startup_stubs/runtime_gpa_patch.h"
    "${runtime_gpa_patch_unit_ordinal_skip_text}")
add_executable(runtime_gpa_patch_unit_ordinal_skip_mut tests/runtime_gpa_patch_unit_check.cpp)
target_include_directories(runtime_gpa_patch_unit_ordinal_skip_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_ordinal_skip" src)
target_compile_features(runtime_gpa_patch_unit_ordinal_skip_mut PRIVATE cxx_std_17)
add_test(NAME runtime_gpa_patch_unit_ordinal_skip_mut
    COMMAND runtime_gpa_patch_unit_ordinal_skip_mut visit_ordinal_skipped)
set_tests_properties(runtime_gpa_patch_unit_ordinal_skip_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) Delay imports are reported as regular imports: visit_delay_imports
# expects the delay hits flagged delay_import and fails once they are not.
string(REPLACE "hits += visit_named_thunks(base, image_size, dll, delay->original_first_thunk, delay->first_thunk, true, classify, on_hit);"
    "hits += visit_named_thunks(base, image_size, dll, delay->original_first_thunk, delay->first_thunk, false, classify, on_hit);"
    runtime_gpa_patch_unit_delay_flag_text "${runtime_gpa_patch_unit_text}")
if(runtime_gpa_patch_unit_delay_flag_text STREQUAL runtime_gpa_patch_unit_text)
    message(FATAL_ERROR "runtime_gpa_patch.h lost the anchor used by runtime_gpa_patch_unit_delay_flag_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_delay_flag/startup_stubs/runtime_gpa_patch.h"
    "${runtime_gpa_patch_unit_delay_flag_text}")
add_executable(runtime_gpa_patch_unit_delay_flag_mut tests/runtime_gpa_patch_unit_check.cpp)
target_include_directories(runtime_gpa_patch_unit_delay_flag_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_delay_flag" src)
target_compile_features(runtime_gpa_patch_unit_delay_flag_mut PRIVATE cxx_std_17)
add_test(NAME runtime_gpa_patch_unit_delay_flag_mut
    COMMAND runtime_gpa_patch_unit_delay_flag_mut visit_delay_imports)
set_tests_properties(runtime_gpa_patch_unit_delay_flag_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) readable_range drops its byte-count guard: readable_overflow_guard
# expects rva 90 + 20 bytes past a 100-byte image to be rejected and
# fails once the range is accepted.
string(REPLACE "return base && bytes && rva <= image_size && bytes <= image_size - static_cast<std::size_t>(rva);"
    "return base && bytes && rva <= image_size;"
    runtime_gpa_patch_unit_readable_range_text "${runtime_gpa_patch_unit_text}")
if(runtime_gpa_patch_unit_readable_range_text STREQUAL runtime_gpa_patch_unit_text)
    message(FATAL_ERROR "runtime_gpa_patch.h lost the anchor used by runtime_gpa_patch_unit_readable_range_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_readable_range/startup_stubs/runtime_gpa_patch.h"
    "${runtime_gpa_patch_unit_readable_range_text}")
add_executable(runtime_gpa_patch_unit_readable_range_mut tests/runtime_gpa_patch_unit_check.cpp)
target_include_directories(runtime_gpa_patch_unit_readable_range_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/runtime_gpa_patch_unit_readable_range" src)
target_compile_features(runtime_gpa_patch_unit_readable_range_mut PRIVATE cxx_std_17)
add_test(NAME runtime_gpa_patch_unit_readable_range_mut
    COMMAND runtime_gpa_patch_unit_readable_range_mut readable_overflow_guard)
set_tests_properties(runtime_gpa_patch_unit_readable_range_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
