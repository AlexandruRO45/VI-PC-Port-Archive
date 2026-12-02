# Portable C++17 unit, boundary, and mutation tests for
# x2w_inflate in src/startup_stubs/inflate.h (Refs #1149):
# bits() (LSB-first extraction across a byte boundary and the
# failed flag at EOF); construct() (canonical Huffman tables,
# incomplete sets accepted, over-subscribed sets rejected);
# copy_match() (distance 1 memset, distance >= 8 chunked copy,
# overlapping periodic copy at distances 3 and 7, and a match at
# distance > out_pos refused); stored() (type 0: zero length with
# out == nullptr, a valid payload, a bad LEN ^ NLEN, truncated
# input, and insufficient output; reserved type 3 rejected);
# fixed blocks (literals and a match, slow and fast paths, and
# the fixed tables); dynamic blocks (a real dynamic stream, and
# a hand-built block whose code-length sequence uses the repeat
# symbols 16, 17 and 18); dynamic errors (symbol 16 at index 0,
# a repeat past nlen + ndist, a missing end-of-block code);
# multi-block streams (BFINAL=0 then 1, and a sync flush);
# adler32 (the "123456789" vector, empty input, and the 5552-byte
# chunk modulo boundary); and inflate_zlib_ex / inflate_zlib
# (corrupt_stream headers and trailers, insufficient_output, and
# bad_checksum with out_size set). No device is needed: the
# check is header-only against src.
add_executable(inflate_unit_check tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_check PRIVATE src)
target_compile_features(inflate_unit_check PRIVATE cxx_std_17)
foreach(inflate_unit_case IN ITEMS
        bits construct copy_match stored fixed dynamic
        dynamic_rle dynamic_errors multi_block adler32
        corrupt_stream insufficient_output bad_checksum
        zlib_wrapper)
    add_test(NAME inflate_unit_${inflate_unit_case}
        COMMAND inflate_unit_check ${inflate_unit_case})
endforeach()
add_test(NAME inflate_unit_all COMMAND inflate_unit_check)
set_tests_properties(
    inflate_unit_bits
    inflate_unit_construct
    inflate_unit_copy_match
    inflate_unit_stored
    inflate_unit_fixed
    inflate_unit_dynamic
    inflate_unit_dynamic_rle
    inflate_unit_dynamic_errors
    inflate_unit_multi_block
    inflate_unit_adler32
    inflate_unit_corrupt_stream
    inflate_unit_insufficient_output
    inflate_unit_bad_checksum
    inflate_unit_zlib_wrapper
    inflate_unit_all
    PROPERTIES TIMEOUT 60)

# Mutation controls, mirroring era_gpu_alias_open_base_control in
# CMakeLists.txt: each one builds the same check against a configure-time
# copy of src/startup_stubs/inflate.h with one guard
# dropped, and runs the case that guard must catch. Each control must
# fail (WILL_FAIL TRUE); a control that passes means its guard is
# untested.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/startup_stubs/inflate.h)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/startup_stubs/inflate.h"
    inflate_unit_text)

# (a) The FDICT flag is no longer rejected: corrupt_stream
# expects the 0x78 0xbb stream to be corrupt_stream and fails
# once it decodes as ok instead.
string(REPLACE "|| (input[1] & 0x20)"
    "|| false"
    inflate_unit_fdict_flag_text "${inflate_unit_text}")
if(inflate_unit_fdict_flag_text STREQUAL inflate_unit_text)
    message(FATAL_ERROR "inflate.h lost the anchor used by inflate_unit_fdict_flag_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_fdict_flag/startup_stubs/inflate.h"
    "${inflate_unit_fdict_flag_text}")
add_executable(inflate_unit_fdict_flag_mut tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_fdict_flag_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_fdict_flag" src)
target_compile_features(inflate_unit_fdict_flag_mut PRIVATE cxx_std_17)
add_test(NAME inflate_unit_fdict_flag_mut
    COMMAND inflate_unit_fdict_flag_mut corrupt_stream)
set_tests_properties(inflate_unit_fdict_flag_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (b) The FCHECK test is changed from % 31 != 0 to % 31 != 1:
# corrupt_stream expects the 0x78 0x9d stream (whose header is
# 1 mod 31) to be corrupt_stream and fails once it decodes as ok
# instead.
string(REPLACE "((input[0] << 8) | input[1]) % 31 != 0"
    "((input[0] << 8) | input[1]) % 31 != 1"
    inflate_unit_fcheck_mod_text "${inflate_unit_text}")
if(inflate_unit_fcheck_mod_text STREQUAL inflate_unit_text)
    message(FATAL_ERROR "inflate.h lost the anchor used by inflate_unit_fcheck_mod_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_fcheck_mod/startup_stubs/inflate.h"
    "${inflate_unit_fcheck_mod_text}")
add_executable(inflate_unit_fcheck_mod_mut tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_fcheck_mod_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_fcheck_mod" src)
target_compile_features(inflate_unit_fcheck_mod_mut PRIVATE cxx_std_17)
add_test(NAME inflate_unit_fcheck_mod_mut
    COMMAND inflate_unit_fcheck_mod_mut corrupt_stream)
set_tests_properties(inflate_unit_fcheck_mod_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (c) The stored block's LEN ^ NLEN check is dropped:
# stored expects a block with LEN ^ NLEN != 0xFFFF to be
# refused and fails once its payload is copied instead. The
# replacement still references check, so the mutant compiles
# under -Werror=unused-variable.
string(REPLACE "(length ^ check) != 0xFFFF"
    "((length ^ check) != 0xFFFF && false)"
    inflate_unit_stored_nlen_text "${inflate_unit_text}")
if(inflate_unit_stored_nlen_text STREQUAL inflate_unit_text)
    message(FATAL_ERROR "inflate.h lost the anchor used by inflate_unit_stored_nlen_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_stored_nlen/startup_stubs/inflate.h"
    "${inflate_unit_stored_nlen_text}")
add_executable(inflate_unit_stored_nlen_mut tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_stored_nlen_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_stored_nlen" src)
target_compile_features(inflate_unit_stored_nlen_mut PRIVATE cxx_std_17)
add_test(NAME inflate_unit_stored_nlen_mut
    COMMAND inflate_unit_stored_nlen_mut stored)
set_tests_properties(inflate_unit_stored_nlen_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (d) Over-subscribed Huffman sets are no longer rejected:
# construct expects lengths {1, 1, 1} and five 2-bit codes to
# be rejected and fails once construct returns true instead.
# The replacement keeps left referenced via (void)left, so the
# mutant still compiles under -Werror=unused-variable.
string(REPLACE "if (left < 0) return false;"
    "if (left < 0) (void)left;"
    inflate_unit_oversubscribed_huffman_text "${inflate_unit_text}")
if(inflate_unit_oversubscribed_huffman_text STREQUAL inflate_unit_text)
    message(FATAL_ERROR "inflate.h lost the anchor used by inflate_unit_oversubscribed_huffman_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_oversubscribed_huffman/startup_stubs/inflate.h"
    "${inflate_unit_oversubscribed_huffman_text}")
add_executable(inflate_unit_oversubscribed_huffman_mut tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_oversubscribed_huffman_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_oversubscribed_huffman" src)
target_compile_features(inflate_unit_oversubscribed_huffman_mut PRIVATE cxx_std_17)
add_test(NAME inflate_unit_oversubscribed_huffman_mut
    COMMAND inflate_unit_oversubscribed_huffman_mut construct)
set_tests_properties(inflate_unit_oversubscribed_huffman_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (e) A dynamic block with no code for the end-of-block symbol
# is accepted instead of refused: dynamic_errors expects the
# missing-EOB block to be refused and fails once it is accepted.
# A plain drop of the check is unobservable (codes() can never
# emit symbol 256 without a code for it, so it fails at EOF
# either way), so the mutant returns true on a missing EOB to
# make the guard observable.
string(REPLACE "if (lengths[256] == 0) return false;"
    "if (lengths[256] == 0) return true;"
    inflate_unit_dynamic_eob_required_text "${inflate_unit_text}")
if(inflate_unit_dynamic_eob_required_text STREQUAL inflate_unit_text)
    message(FATAL_ERROR "inflate.h lost the anchor used by inflate_unit_dynamic_eob_required_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_dynamic_eob_required/startup_stubs/inflate.h"
    "${inflate_unit_dynamic_eob_required_text}")
add_executable(inflate_unit_dynamic_eob_required_mut tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_dynamic_eob_required_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_dynamic_eob_required" src)
target_compile_features(inflate_unit_dynamic_eob_required_mut PRIVATE cxx_std_17)
add_test(NAME inflate_unit_dynamic_eob_required_mut
    COMMAND inflate_unit_dynamic_eob_required_mut dynamic_errors)
set_tests_properties(inflate_unit_dynamic_eob_required_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (f) Reserved block type 3 is accepted instead of refused:
# stored expects inflate_raw to refuse type 3 and fails once
# it returns true instead.
string(REPLACE "type == 2 ? dynamic_block(s) : false;"
    "type == 2 ? dynamic_block(s) : true;"
    inflate_unit_reserved_block_type_text "${inflate_unit_text}")
if(inflate_unit_reserved_block_type_text STREQUAL inflate_unit_text)
    message(FATAL_ERROR "inflate.h lost the anchor used by inflate_unit_reserved_block_type_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_reserved_block_type/startup_stubs/inflate.h"
    "${inflate_unit_reserved_block_type_text}")
add_executable(inflate_unit_reserved_block_type_mut tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_reserved_block_type_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_reserved_block_type" src)
target_compile_features(inflate_unit_reserved_block_type_mut PRIVATE cxx_std_17)
add_test(NAME inflate_unit_reserved_block_type_mut
    COMMAND inflate_unit_reserved_block_type_mut stored)
set_tests_properties(inflate_unit_reserved_block_type_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)

# (g) Adler-32 reduces a modulo 65519 instead of 65521:
# adler32 expects the 5552-, 5553- and 11104-byte values and
# fails once the chunk reduction changes them. The small
# vectors ("123456789", empty, "a") never reach the modulus,
# so only the long cases catch this mutant.
string(REPLACE "a %= 65521;"
    "a %= 65519;"
    inflate_unit_adler_modulo_text "${inflate_unit_text}")
if(inflate_unit_adler_modulo_text STREQUAL inflate_unit_text)
    message(FATAL_ERROR "inflate.h lost the anchor used by inflate_unit_adler_modulo_mut")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_adler_modulo/startup_stubs/inflate.h"
    "${inflate_unit_adler_modulo_text}")
add_executable(inflate_unit_adler_modulo_mut tests/inflate_unit_check.cpp)
target_include_directories(inflate_unit_adler_modulo_mut BEFORE PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/inflate_unit_adler_modulo" src)
target_compile_features(inflate_unit_adler_modulo_mut PRIVATE cxx_std_17)
add_test(NAME inflate_unit_adler_modulo_mut
    COMMAND inflate_unit_adler_modulo_mut adler32)
set_tests_properties(inflate_unit_adler_modulo_mut PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
