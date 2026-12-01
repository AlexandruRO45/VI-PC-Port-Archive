; coverage: record cpu_hint_nop
; Coverage manifest, not a build target: tests/cpu/hint_nop_check.py decodes the accepted encodings
; and writes their mnemonics to FORM_COVERAGE_RECORD. tools/form_coverage.py counts only that record,
; never this source.
; 0F 19 /0, 0F 1D /0 and 0F 1E /0 decode as RESERVEDNOP; 0F 1F /0 decodes as NOP.
.code
hint_nop PROC
    db 0fh,19h,00h
    db 0fh,1dh,00h
    db 0fh,1eh,00h
    db 0fh,1fh,00h
    ret
hint_nop ENDP
END
