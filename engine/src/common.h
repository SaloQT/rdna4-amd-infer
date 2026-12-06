/* common.h -- small helpers shared by the host code. */
#ifndef IE_COMMON_H
#define IE_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include "win_compat.h" /* local port: dlopen/mmap/clock_gettime on Windows */
#endif

/* GGML tensor types that the engine reads. */
enum { GGML_F32 = 0, GGML_F16 = 1, GGML_Q4_0 = 2, GGML_Q5_0 = 6, GGML_Q5_1 = 7, GGML_Q8_0 = 8, GGML_Q2_K = 10, GGML_Q4_K = 12, GGML_Q5_K = 13, GGML_Q6_K = 14,
       GGML_IQ2_XXS = 16, GGML_IQ2_XS = 17, GGML_IQ3_XXS = 18, GGML_IQ1_S = 19, GGML_IQ4_NL = 20, GGML_IQ3_S = 21, GGML_IQ2_S = 22, GGML_IQ4_XS = 23,
       GGML_IQ1_M = 29, GGML_BF16 = 30, GGML_Q2_0 = 42 };
/* The MAT_RAWQ tag (mat.sub) of GGML_Q2_0: the raw kernels select types with 32-bit masks, so type 42 is stored
 * as 31. The same definition as in kernels/ie_iqraw.inc, which the GPU build includes without this header. */
#define IE_RQ_Q2_0 31u

/* Print a message and exit(1). */
void ie_die(const char *fmt, ...) __attribute__((noreturn, format(printf, 1, 2)));

/* Zeroed memory, 256-byte aligned; exits when out of memory. */
void *ie_alloc(size_t n);

/* IEEE half -> float (exact). */
float ie_f16_to_f32(uint16_t h);
/* float -> IEEE half, round to nearest even (as numpy and ggml's F16C path). */
uint16_t ie_f32_to_f16(float f);

/* Q8 activation buffer of nb blocks (one buffer in the arena):
 *   bytes [0, 32 nb)        : the int8 values, 8 u32 words per block
 *   bytes [32 nb, 36 nb)    : the float scale d of each block
 *   bytes [36 nb, 40 nb)    : the u32 sum of the 32 int8 values (asum)   */
static inline size_t q8_bytes(uint32_t nb) { return (size_t)nb * 40u; }

/* Suite-mode epoch (bumped per --suite case so static getenv() caches reload) and active flag. */
extern uint64_t ie_env_epoch;
extern int ie_suite_mode;

#endif
