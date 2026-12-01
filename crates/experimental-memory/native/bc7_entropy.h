#ifndef FOX_BC7_ENTROPY_H
#define FOX_BC7_ENTROPY_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Models contain 128 rows of nine frequencies. Output is one 32-byte
   record per block. All buffers are borrowed and must not overlap.
   Returns 0 on success, 1 for invalid arguments/models, or 2 for a
   truncated stream. Discard output on any failure. */
int32_t fox_bc7_entropy(const uint8_t *input, size_t input_size,
    const uint16_t *frequencies, size_t frequency_count,
    uint8_t *records, size_t records_size);

#ifdef __cplusplus
}
#endif
#endif
