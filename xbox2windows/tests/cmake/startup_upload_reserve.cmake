# The upload allocation behind list slot 148 and the store the console builder makes through it,
# without a device or an upload heap (src/startup_stubs/list_upload_pages.h). A page that cannot be
# created must not hand the caller a null pointer, and a range the reserve serves has no desktop
# address, so a GPU use of it is refused.
add_executable(startup_upload_reserve tests/startup_upload_reserve.cpp)
target_include_directories(startup_upload_reserve PRIVATE src)
target_compile_features(startup_upload_reserve PRIVATE cxx_std_17)
target_link_libraries(startup_upload_reserve PRIVATE d3d12)
add_test(NAME startup_upload_reserve COMMAND startup_upload_reserve)

