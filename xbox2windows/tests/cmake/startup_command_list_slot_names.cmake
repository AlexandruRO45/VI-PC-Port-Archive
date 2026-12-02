# Mutation controls for the command list slot names fixture
# (src/startup_stubs/command_list_slot_names.h, Refs #1149, #870):
# tests/startup_command_list_slot_names.cpp already checks the
# named slots 0 to 58, 61 and 139 and the relevant shifted
# boundaries, and its explicit assertions at slots 0, 31, 32,
# 55, 57, 58, 61 and 139 catch the six mutations below, so this
# fragment reuses that fixture instead of a second table: the
# existing startup_command_list_slot_names target (defined in
# CMakeLists.txt) only gains its src include directory here, and
# each control builds the same fixture .cpp against a
# configure-time copy of the header with one guard dropped or
# weakened. Each control must fail (WILL_FAIL TRUE); a control
# that passes means its guard is untested. No device is needed:
# the fixture is header-only against src.
target_include_directories(startup_command_list_slot_names PRIVATE src)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same fixture against a
# configure-time copy of src/startup_stubs/command_list_slot_names.h
# with one guard dropped or weakened, and runs the fixture, which
# that guard must catch. Each control must fail (WILL_FAIL TRUE);
# a control that passes means its guard is untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/command_list_slot_names.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/command_list_slot_names.h"
    startup_command_list_slot_names_text)

# (a) The IUnknown range drops its lower bound (slot >= 0
# becomes slot > 0), so slot 0 falls through every branch and
# returns nullptr: the fixture expects QueryInterface at slot 0
# and fails once it gets nothing.
string(REPLACE "if (slot >= 0 && slot < first_desktop_method) return iunknown[slot];"
    "if (slot > 0 && slot < first_desktop_method) return iunknown[slot];"
    startup_command_list_slot_names_iunknown_lower_text "${startup_command_list_slot_names_text}")
if(startup_command_list_slot_names_iunknown_lower_text STREQUAL startup_command_list_slot_names_text)
    message(FATAL_ERROR "command_list_slot_names.h lost the anchor used by startup_command_list_slot_names_iunknown_lower_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_iunknown_lower/startup_stubs/command_list_slot_names.h"
    "${startup_command_list_slot_names_iunknown_lower_text}")
add_executable(startup_command_list_slot_names_iunknown_lower_mut tests/startup_command_list_slot_names.cpp)
target_include_directories(startup_command_list_slot_names_iunknown_lower_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_iunknown_lower" src)
target_compile_features(startup_command_list_slot_names_iunknown_lower_mut PRIVATE cxx_std_17)
add_test(NAME startup_command_list_slot_names_iunknown_lower_mut
    COMMAND startup_command_list_slot_names_iunknown_lower_mut)
set_tests_properties(startup_command_list_slot_names_iunknown_lower_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The query range ends one slot early (slot <= 31 becomes
# slot <= 30), so slot 31 falls into the shifted range and
# returns ExecuteBundle: the fixture expects SetPredication at
# slot 31 and fails once it gets the bundle name.
string(REPLACE "if (slot >= 28 && slot <= 31) return query[slot - 28];"
    "if (slot >= 28 && slot <= 30) return query[slot - 28];"
    startup_command_list_slot_names_query_upper_text "${startup_command_list_slot_names_text}")
if(startup_command_list_slot_names_query_upper_text STREQUAL startup_command_list_slot_names_text)
    message(FATAL_ERROR "command_list_slot_names.h lost the anchor used by startup_command_list_slot_names_query_upper_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_query_upper/startup_stubs/command_list_slot_names.h"
    "${startup_command_list_slot_names_query_upper_text}")
add_executable(startup_command_list_slot_names_query_upper_mut tests/startup_command_list_slot_names.cpp)
target_include_directories(startup_command_list_slot_names_query_upper_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_query_upper" src)
target_compile_features(startup_command_list_slot_names_query_upper_mut PRIVATE cxx_std_17)
add_test(NAME startup_command_list_slot_names_query_upper_mut
    COMMAND startup_command_list_slot_names_query_upper_mut)
set_tests_properties(startup_command_list_slot_names_query_upper_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The console shift grows by one (slot - console_shift
# becomes slot - console_shift + 1), so slot 32 returns
# SetComputeRootSignature instead of SetDescriptorHeaps and
# slot 55 returns BeginQuery instead of DiscardResource: the
# fixture fails at both ends of the shifted range.
string(REPLACE "if (slot >= first_shifted_slot && slot <= last_shifted_slot) return desktop(slot - console_shift);"
    "if (slot >= first_shifted_slot && slot <= last_shifted_slot) return desktop(slot - console_shift + 1);"
    startup_command_list_slot_names_shift_amount_text "${startup_command_list_slot_names_text}")
if(startup_command_list_slot_names_shift_amount_text STREQUAL startup_command_list_slot_names_text)
    message(FATAL_ERROR "command_list_slot_names.h lost the anchor used by startup_command_list_slot_names_shift_amount_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_shift_amount/startup_stubs/command_list_slot_names.h"
    "${startup_command_list_slot_names_shift_amount_text}")
add_executable(startup_command_list_slot_names_shift_amount_mut tests/startup_command_list_slot_names.cpp)
target_include_directories(startup_command_list_slot_names_shift_amount_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_shift_amount" src)
target_compile_features(startup_command_list_slot_names_shift_amount_mut PRIVATE cxx_std_17)
add_test(NAME startup_command_list_slot_names_shift_amount_mut
    COMMAND startup_command_list_slot_names_shift_amount_mut)
set_tests_properties(startup_command_list_slot_names_shift_amount_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) The marker range ends at its first slot (slot <=
# last_desktop_marker_slot becomes slot <=
# first_desktop_marker_slot), so slots 57 and 58 fall through
# to nullptr: the fixture expects BeginEvent and EndEvent there
# and fails once it gets nothing.
string(REPLACE "if (slot >= first_desktop_marker_slot && slot <= last_desktop_marker_slot) return desktop(slot);"
    "if (slot >= first_desktop_marker_slot && slot <= first_desktop_marker_slot) return desktop(slot);"
    startup_command_list_slot_names_marker_upper_text "${startup_command_list_slot_names_text}")
if(startup_command_list_slot_names_marker_upper_text STREQUAL startup_command_list_slot_names_text)
    message(FATAL_ERROR "command_list_slot_names.h lost the anchor used by startup_command_list_slot_names_marker_upper_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_marker_upper/startup_stubs/command_list_slot_names.h"
    "${startup_command_list_slot_names_marker_upper_text}")
add_executable(startup_command_list_slot_names_marker_upper_mut tests/startup_command_list_slot_names.cpp)
target_include_directories(startup_command_list_slot_names_marker_upper_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_marker_upper" src)
target_compile_features(startup_command_list_slot_names_marker_upper_mut PRIVATE cxx_std_17)
add_test(NAME startup_command_list_slot_names_marker_upper_mut
    COMMAND startup_command_list_slot_names_marker_upper_mut)
set_tests_properties(startup_command_list_slot_names_marker_upper_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) Slot 61 returns the wrong name (ExecuteIndirect becomes
# ExecuteBundle): the fixture expects ExecuteIndirect at slot 61
# and fails once it gets the bundle name.
string(REPLACE "if (slot == execute_indirect_slot) return \"ExecuteIndirect\";"
    "if (slot == execute_indirect_slot) return \"ExecuteBundle\";"
    startup_command_list_slot_names_execute_indirect_name_text "${startup_command_list_slot_names_text}")
if(startup_command_list_slot_names_execute_indirect_name_text STREQUAL startup_command_list_slot_names_text)
    message(FATAL_ERROR "command_list_slot_names.h lost the anchor used by startup_command_list_slot_names_execute_indirect_name_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_execute_indirect_name/startup_stubs/command_list_slot_names.h"
    "${startup_command_list_slot_names_execute_indirect_name_text}")
add_executable(startup_command_list_slot_names_execute_indirect_name_mut tests/startup_command_list_slot_names.cpp)
target_include_directories(startup_command_list_slot_names_execute_indirect_name_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_execute_indirect_name" src)
target_compile_features(startup_command_list_slot_names_execute_indirect_name_mut PRIVATE cxx_std_17)
add_test(NAME startup_command_list_slot_names_execute_indirect_name_mut
    COMMAND startup_command_list_slot_names_execute_indirect_name_mut)
set_tests_properties(startup_command_list_slot_names_execute_indirect_name_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) Slot 139 returns the base name (Reset (console) becomes
# Reset): the fixture expects the console name at slot 139 and
# fails once the two reset rows are no longer distinct.
string(REPLACE "if (slot == reset_slot) return \"Reset (console)\";"
    "if (slot == reset_slot) return \"Reset\";"
    startup_command_list_slot_names_reset_console_name_text "${startup_command_list_slot_names_text}")
if(startup_command_list_slot_names_reset_console_name_text STREQUAL startup_command_list_slot_names_text)
    message(FATAL_ERROR "command_list_slot_names.h lost the anchor used by startup_command_list_slot_names_reset_console_name_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_reset_console_name/startup_stubs/command_list_slot_names.h"
    "${startup_command_list_slot_names_reset_console_name_text}")
add_executable(startup_command_list_slot_names_reset_console_name_mut tests/startup_command_list_slot_names.cpp)
target_include_directories(startup_command_list_slot_names_reset_console_name_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/startup_command_list_slot_names_reset_console_name" src)
target_compile_features(startup_command_list_slot_names_reset_console_name_mut PRIVATE cxx_std_17)
add_test(NAME startup_command_list_slot_names_reset_console_name_mut
    COMMAND startup_command_list_slot_names_reset_console_name_mut)
set_tests_properties(startup_command_list_slot_names_reset_console_name_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
