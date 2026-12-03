# Bounded Windows oracle for GPU-write-to-CPU-read visibility after the fence the title observes.
# The mode reuses the production linear-buffer harness and runs only cases b and d2 over the
# shared, forced-copy and sharing-refused paths. It records current Windows behavior. The result
# is not evidence that a console run has the same behavior.
foreach(path IN ITEMS share copy refusal)
    foreach(adapter IN ITEMS warp hardware)
        set(reference_test gpu_cpu_visibility_reference_${path}_${adapter})
        add_test(NAME ${reference_test}
            COMMAND linear_buffer_backing_check ${adapter} ${path} --reference)
        set_tests_properties(${reference_test} PROPERTIES
            TIMEOUT 90
            SKIP_RETURN_CODE 77)
    endforeach()
endforeach()
