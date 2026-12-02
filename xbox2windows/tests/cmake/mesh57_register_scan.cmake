# Source-built corpus for the slot 57 mesh-layout register scan: planted register words in
# synthetic creation archives, located by their capture evidence, with shifted-word,
# constant-corpus and shader-versus-target-mask negative controls.
add_test(NAME mesh57_register_scan COMMAND "${INTAKE_PYTHON}" -B
    "${CMAKE_SOURCE_DIR}/tests/mesh57_register_scan_check.py")
set_tests_properties(mesh57_register_scan PROPERTIES TIMEOUT 60)
