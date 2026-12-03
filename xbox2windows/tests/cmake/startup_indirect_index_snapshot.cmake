# #3899: X2W_INDIRECT_INDEX_SNAPSHOT=1 lets a translated indexed ExecuteIndirect draw bind an index view
# that has no proven desktop backing by copying the range into the title-input pool while it records. The
# fixture page is never placed with slot 133, so the existing-heap alias route cannot resolve it even while
# that route is on. Cases: the view is refused with the switch unset, two opt-in views draw from the copy
# (the title bytes are corrupted before Submit), and a view above the 64 KiB bound or on a reserved page is
# refused.
foreach(backend IN ITEMS warp hardware)
    add_test(NAME startup_indirect_translated_indexed_snapshot_${backend}
        COMMAND startup_indirect_draw_indexed ${backend} translated-indexed-snapshot)
    set_tests_properties(startup_indirect_translated_indexed_snapshot_${backend} PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)
endforeach()
