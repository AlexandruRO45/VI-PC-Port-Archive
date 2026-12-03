# #3899b: X2W_INDIRECT_ARGUMENT_SNAPSHOT=1 lets a translated ExecuteIndirect draw execute an argument record with
# no proven desktop resource by copying the 16-20 byte record range into the title-input pool while it records.
# Cases: a record outside a unique placed buffer and a record whose buffer has no desktop resource (a retired
# slot 133 title-memory texture, since buffers never leave the desktop) are both refused with the switch unset,
# both draw from the copy with it set (the title bytes are corrupted before Submit, and the snapshot pool grows by
# exactly 512 bytes each), a non-indexed translated Draw copies its 16-byte D3D12_DRAW_ARGUMENTS record the same
# way, and a decommitted title page keeps the record refused with the switch on, so the readability probe gates the
# copy. Each of the three controls is sampled after its run and must add exactly one census row on the reason its
# shape names; the end-of-process totals still require those three rows and no other. The 64 KiB bound has no
# control here: a translated graphics draw records one 16- or 20-byte command, so its span cannot reach it.
foreach(backend IN ITEMS warp hardware)
    add_test(NAME startup_indirect_translated_argument_snapshot_${backend}
        COMMAND startup_indirect_draw_indexed ${backend} translated-argument-snapshot)
    set_tests_properties(startup_indirect_translated_argument_snapshot_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
