# Background writes of shader-cache request parts (src/startup_stubs/request_publisher.h), without a device. A slot 86
# mesh creation queues its request and returns. The inline control waits for each write, as creation did before, and
# must fail.
add_executable(startup_request_publisher_check tests/startup_request_publisher_check.cpp)
target_include_directories(startup_request_publisher_check PRIVATE src)
target_compile_features(startup_request_publisher_check PRIVATE cxx_std_17)
add_test(NAME startup_request_publisher COMMAND startup_request_publisher_check)
add_test(NAME startup_request_publisher_inline_control COMMAND startup_request_publisher_check --mutate inline)
set_tests_properties(startup_request_publisher_inline_control PROPERTIES WILL_FAIL TRUE)
