#ifndef FOX_BC7_RESIDUAL_H
#define FOX_BC7_RESIDUAL_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Caller owns four disjoint arrays of count elements. For count > 0 all
   pointers must be valid and naturally aligned. No pointers are retained.
   Precision is 0..16. Invalid precision returns 1 without writing output.
   Endpoints and output use the low 16 bits in signed 32-bit containers
   for interoperability with Fortran ISO_C_BINDING. */
int32_t fox_bc7_residual_cpp(int32_t count, const int32_t *base,
    const int32_t *encoded, const int32_t *precision, int32_t *output);
int32_t fox_bc7_residual_fortran(int32_t count, const int32_t *base,
    const int32_t *encoded, const int32_t *precision, int32_t *output);

#ifdef __cplusplus
}
#endif
#endif
