#ifndef FOX_BC7_STATS_H
#define FOX_BC7_STATS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t calls;
    uint64_t failures;
    uint64_t input_bytes;
    uint64_t scratch_peak;
} fox_bc7_worker_stats;

/* Zero-initialize one instance per worker. Only the owning worker may
   access it until it has stopped. No allocation or locking occurs. */
void fox_bc7_observe(fox_bc7_worker_stats *stats, uint64_t input_bytes,
    uint64_t scratch_bytes, int32_t status);

#ifdef __cplusplus
}
#endif
#endif
