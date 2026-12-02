if(TARGET compile_dxil AND EXISTS "${INTAKE_PYTHON}" AND EXISTS "${DXC_BIN_DIR}/dxc.exe"
        AND EXISTS "${DXC_BIN_DIR}/dxcompiler.dll" AND EXISTS "${DXC_BIN_DIR}/dxil.dll")
    add_test(NAME native_translator_corpus_dxil COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/translator_corpus_hash.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" --check-repeat
        --out "${CMAKE_CURRENT_BINARY_DIR}/translator_corpus_dxil.tsv")
    add_test(NAME native_translator_corpus_ir COMMAND "${INTAKE_PYTHON}" -B
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/translator_corpus_hash.py"
        "$<TARGET_FILE:compile_dxil>" "${DXC_BIN_DIR}" --ir --check-repeat
        --out "${CMAKE_CURRENT_BINARY_DIR}/translator_corpus_ir.tsv")
    set_tests_properties(native_translator_corpus_dxil PROPERTIES TIMEOUT 120)
    set_tests_properties(native_translator_corpus_ir PROPERTIES TIMEOUT 240)
endif()
