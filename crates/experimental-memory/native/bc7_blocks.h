#ifndef FOX_BC7_BLOCKS_H
#define FOX_BC7_BLOCKS_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Takes 32 bytes of entropy records per block, 512 little-endian uint16
   controls, and 255 dictionary entries of 116 bytes in BCPack table order.
   The caller owns all buffers, which must be disjoint. Returns 0 on success
   or 1 on invalid arguments or control codes. Discard output on failure. */
int32_t fox_bc7_blocks(const uint8_t *records, size_t record_size,
    const uint8_t *controls, size_t control_size,
    const uint8_t *dictionary, size_t dictionary_size,
    uint8_t *output, size_t output_size);

#ifdef __cplusplus
}
#endif
#endif
