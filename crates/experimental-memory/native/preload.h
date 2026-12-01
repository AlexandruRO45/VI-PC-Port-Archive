#ifndef FOX_PRELOAD_H
#define FOX_PRELOAD_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Copy-queue admission budget in bytes. Depth counts jobs awaiting their
   fence; urgency is true for the top mip. The caller reserves atomically. */
uint64_t fox_preload_limit(uint32_t depth, uint32_t host_pressure,
    uint32_t gpu_room, uint32_t urgent);

/* path is a NUL-terminated Windows UTF-16 path. key and checksum are
   32 bytes. The writer copies the borrowed buffers before returning. */
int32_t fox_preload_cache_read(const uint16_t *path, const uint8_t *key,
    uint8_t *checksum, uint8_t *output, uint32_t size);
int32_t fox_preload_cache_write(const uint16_t *path, const uint8_t *key,
    const uint8_t *checksum, const uint8_t *input, uint32_t size);

#ifdef __cplusplus
}
#endif
#endif
