# D3D12 + xmem lease tests for x2w_startup::XMemSectionBuffer
# (src/startup_stubs/xmem_section_buffer.h, Refs #1149): the early guards
# (null device, zero address/size, overflowing range, wrong version, CPU
# address, range crossing into an unmapped page), the missing-DLL refusal,
# the accept-predicate and stale-match refusals (with the destructor as
# the only release path), the reopen refusal, and valid single-page and
# multi-page section leases opened as placed resources with a GPU fill
# and readback, an exactly-once destructor release, and a re-acquire
# after release. The xmem_shim DLL path is passed cleanly as argv[2];
# the check never links the shim, so the missing-DLL case runs before
# LoadLibraryW.
add_executable(startup_xmem_section_buffer_check tests/startup_xmem_section_buffer_check.cpp
    tests/desktop_gpu.cpp tests/xmem_test_device.h)
target_include_directories(startup_xmem_section_buffer_check PRIVATE src)
target_compile_features(startup_xmem_section_buffer_check PRIVATE cxx_std_17)
target_link_libraries(startup_xmem_section_buffer_check PRIVATE d3d12 dxgi)
add_dependencies(startup_xmem_section_buffer_check xmem_shim)
foreach(section_adapter IN ITEMS warp hardware)
    add_test(NAME startup_xmem_section_buffer_${section_adapter}
        COMMAND startup_xmem_section_buffer_check ${section_adapter} "$<TARGET_FILE:xmem_shim>")
endforeach()
set_tests_properties(startup_xmem_section_buffer_warp startup_xmem_section_buffer_hardware
    PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77)

# Mutation controls, mirroring era_physical_owns_last_page_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of xmem_section_buffer.h with one targeted edit, and runs the case
# that edit must flip. Each control must fail (WILL_FAIL TRUE); a control
# that passes means its guard is untested. The edits keep the check
# compiling, so a control fails because the guard accepts the bad open
# (or refuses the valid one), not because the build fails.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/xmem_section_buffer.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/xmem_section_buffer.h" xmem_section_buffer_text)

# (a) Dropping the accept predicate: an accept that returns false must be
# ignored, so refuse_accept opens the lease instead of failing.
string(REPLACE " || !accept(lease)" "" xmem_section_buffer_accept_text
    "${xmem_section_buffer_text}")
if(xmem_section_buffer_accept_text STREQUAL xmem_section_buffer_text)
    message(FATAL_ERROR "xmem_section_buffer.h lost the anchor used by startup_xmem_section_buffer_accept_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_accept/startup_stubs/xmem_section_buffer.h"
    "${xmem_section_buffer_accept_text}")
add_executable(startup_xmem_section_buffer_accept_mut tests/startup_xmem_section_buffer_check.cpp
    tests/desktop_gpu.cpp tests/xmem_test_device.h)
target_include_directories(startup_xmem_section_buffer_accept_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_accept")
target_include_directories(startup_xmem_section_buffer_accept_mut PRIVATE src)
target_compile_features(startup_xmem_section_buffer_accept_mut PRIVATE cxx_std_17)
target_link_libraries(startup_xmem_section_buffer_accept_mut PRIVATE d3d12 dxgi)
add_dependencies(startup_xmem_section_buffer_accept_mut xmem_shim)
add_test(NAME startup_xmem_section_buffer_accept_mut
    COMMAND startup_xmem_section_buffer_accept_mut warp "$<TARGET_FILE:xmem_shim>" refuse_accept)
set_tests_properties(startup_xmem_section_buffer_accept_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) Dropping the final matches(address) check: accept unmaps the
# mirrored pages, so the lease no longer matches, but the open must be
# accepted anyway and refuse_stale_match fails.
string(REPLACE " && matches(address)" "" xmem_section_buffer_matches_text
    "${xmem_section_buffer_text}")
if(xmem_section_buffer_matches_text STREQUAL xmem_section_buffer_text)
    message(FATAL_ERROR "xmem_section_buffer.h lost the anchor used by startup_xmem_section_buffer_matches_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_matches/startup_stubs/xmem_section_buffer.h"
    "${xmem_section_buffer_matches_text}")
add_executable(startup_xmem_section_buffer_matches_mut tests/startup_xmem_section_buffer_check.cpp
    tests/desktop_gpu.cpp tests/xmem_test_device.h)
target_include_directories(startup_xmem_section_buffer_matches_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_matches")
target_include_directories(startup_xmem_section_buffer_matches_mut PRIVATE src)
target_compile_features(startup_xmem_section_buffer_matches_mut PRIVATE cxx_std_17)
target_link_libraries(startup_xmem_section_buffer_matches_mut PRIVATE d3d12 dxgi)
add_dependencies(startup_xmem_section_buffer_matches_mut xmem_shim)
add_test(NAME startup_xmem_section_buffer_matches_mut
    COMMAND startup_xmem_section_buffer_matches_mut warp "$<TARGET_FILE:xmem_shim>" refuse_stale_match)
set_tests_properties(startup_xmem_section_buffer_matches_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) Dropping the already-open guard: a second open() on an instance
# that already holds a lease must be accepted, so refuse_reopen fails.
string(REPLACE "if (lease.id || !device" "if (!device" xmem_section_buffer_reopen_text
    "${xmem_section_buffer_text}")
if(xmem_section_buffer_reopen_text STREQUAL xmem_section_buffer_text)
    message(FATAL_ERROR "xmem_section_buffer.h lost the anchor used by startup_xmem_section_buffer_reopen_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_reopen/startup_stubs/xmem_section_buffer.h"
    "${xmem_section_buffer_reopen_text}")
add_executable(startup_xmem_section_buffer_reopen_mut tests/startup_xmem_section_buffer_check.cpp
    tests/desktop_gpu.cpp tests/xmem_test_device.h)
target_include_directories(startup_xmem_section_buffer_reopen_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_reopen")
target_include_directories(startup_xmem_section_buffer_reopen_mut PRIVATE src)
target_compile_features(startup_xmem_section_buffer_reopen_mut PRIVATE cxx_std_17)
target_link_libraries(startup_xmem_section_buffer_reopen_mut PRIVATE d3d12 dxgi)
add_dependencies(startup_xmem_section_buffer_reopen_mut xmem_shim)
add_test(NAME startup_xmem_section_buffer_reopen_mut
    COMMAND startup_xmem_section_buffer_reopen_mut warp "$<TARGET_FILE:xmem_shim>" refuse_reopen)
set_tests_properties(startup_xmem_section_buffer_reopen_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Dropping the destructor release: the lease refused by accept stays
# pinned after the instance is destroyed, so refuse_accept fails on its
# post-destruction match check (the open itself still refuses).
string(REPLACE "release_(version_, lease.id)" "false" xmem_section_buffer_destructor_text
    "${xmem_section_buffer_text}")
if(xmem_section_buffer_destructor_text STREQUAL xmem_section_buffer_text)
    message(FATAL_ERROR "xmem_section_buffer.h lost the anchor used by startup_xmem_section_buffer_destructor_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_destructor/startup_stubs/xmem_section_buffer.h"
    "${xmem_section_buffer_destructor_text}")
add_executable(startup_xmem_section_buffer_destructor_mut tests/startup_xmem_section_buffer_check.cpp
    tests/desktop_gpu.cpp tests/xmem_test_device.h)
target_include_directories(startup_xmem_section_buffer_destructor_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_destructor")
target_include_directories(startup_xmem_section_buffer_destructor_mut PRIVATE src)
target_compile_features(startup_xmem_section_buffer_destructor_mut PRIVATE cxx_std_17)
target_link_libraries(startup_xmem_section_buffer_destructor_mut PRIVATE d3d12 dxgi)
add_dependencies(startup_xmem_section_buffer_destructor_mut xmem_shim)
add_test(NAME startup_xmem_section_buffer_destructor_mut
    COMMAND startup_xmem_section_buffer_destructor_mut warp "$<TARGET_FILE:xmem_shim>" refuse_accept)
set_tests_properties(startup_xmem_section_buffer_destructor_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) Storing zero bytes: matches(address) is called with a zero length,
# which the shim refuses, so the valid single-page open fails and
# valid_single_page fails.
string(REPLACE "bytes_ = bytes" "bytes_ = 0" xmem_section_buffer_bytes_text
    "${xmem_section_buffer_text}")
if(xmem_section_buffer_bytes_text STREQUAL xmem_section_buffer_text)
    message(FATAL_ERROR "xmem_section_buffer.h lost the anchor used by startup_xmem_section_buffer_bytes_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_bytes/startup_stubs/xmem_section_buffer.h"
    "${xmem_section_buffer_bytes_text}")
add_executable(startup_xmem_section_buffer_bytes_mut tests/startup_xmem_section_buffer_check.cpp
    tests/desktop_gpu.cpp tests/xmem_test_device.h)
target_include_directories(startup_xmem_section_buffer_bytes_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/xmem_section_buffer_bytes")
target_include_directories(startup_xmem_section_buffer_bytes_mut PRIVATE src)
target_compile_features(startup_xmem_section_buffer_bytes_mut PRIVATE cxx_std_17)
target_link_libraries(startup_xmem_section_buffer_bytes_mut PRIVATE d3d12 dxgi)
add_dependencies(startup_xmem_section_buffer_bytes_mut xmem_shim)
add_test(NAME startup_xmem_section_buffer_bytes_mut
    COMMAND startup_xmem_section_buffer_bytes_mut warp "$<TARGET_FILE:xmem_shim>" valid_single_page)
set_tests_properties(startup_xmem_section_buffer_bytes_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
