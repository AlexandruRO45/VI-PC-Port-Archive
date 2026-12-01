#ifndef FOX_BC7_DECODE_H
#define FOX_BC7_DECODE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Combines entropy decoding and block reconstruction. Scratch needs 32
   bytes per BC7 output block. Extra scratch is untouched. Buffers are
   borrowed and disjoint. On failure, discard the output and scratch. */
int32_t fox_bc7_decode(const uint8_t *input, size_t input_size,
    const uint16_t *frequencies, size_t frequency_count,
    const uint8_t *controls, size_t control_size,
    const uint8_t *dictionary, size_t dictionary_size,
    uint8_t *scratch, size_t scratch_size, uint8_t *output, size_t output_size);

#ifdef __cplusplus
}
#endif
#endif
