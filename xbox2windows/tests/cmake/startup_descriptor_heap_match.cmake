# Which noted descriptor heap a desktop CPU handle names (src/startup_stubs/descriptor_heap_match.h), without a
# device: interleaved tagged handles, address handles and a released heap's reused handle (#3563). The first-contains
# control is the lookup before #3563 and the oldest-first control lets a released heap shadow a new one; both must fail.
add_executable(startup_descriptor_heap_match_check tests/startup_descriptor_heap_match_check.cpp)
target_include_directories(startup_descriptor_heap_match_check PRIVATE src)
target_compile_features(startup_descriptor_heap_match_check PRIVATE cxx_std_17)
add_test(NAME startup_descriptor_heap_match COMMAND startup_descriptor_heap_match_check)
add_test(NAME startup_descriptor_heap_match_first_contains_control
         COMMAND startup_descriptor_heap_match_check --mutate first-contains)
add_test(NAME startup_descriptor_heap_match_oldest_first_control
         COMMAND startup_descriptor_heap_match_check --mutate oldest-first)
set_tests_properties(startup_descriptor_heap_match_first_contains_control
                     startup_descriptor_heap_match_oldest_first_control PROPERTIES WILL_FAIL TRUE)
