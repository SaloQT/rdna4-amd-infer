/* ie_hadq.h -- the host model of OP_HADQ (src/model.h): the input rotation of
 * Hadamard-folded weights (PrismML prism.hadamard, Ternary Bonsai). A folded
 * weight W_f = W D H computes W x = W_f (H (D x)). D multiplies by a +-1 sign
 * vector over the whole width; H is block diagonal, independent blocks of bs
 * consecutive elements (bs a power of two), H[r][c] = (-1)^popcount(r & c) /
 * sqrt(bs): the normalized Sylvester-Walsh-Hadamard matrix, its own inverse.
 *
 * Float operations, in this order (a kernel that keeps it gets the same bits):
 *  1. gather and signs: y[i] = x[ie_hadq_src(i)] * s[i]; s[i] is +-1.0f, so
 *     the multiply is exact;
 *  2. per block, butterfly stages h = 1, 2, 4, ..., bs / 2; in stage h every
 *     pair (j, j + h) of the block with (j & h) == 0 becomes
 *     (y[j] + y[j + h], y[j] - y[j + h]): one rounded add or subtract each,
 *     nothing to contract into an FMA. The pairs of a stage are independent,
 *     so any parallel order within a stage gives the same result;
 *  3. y[i] *= scale, scale = ie_hadq_scale(bs), a float made on the host and
 *     passed to the kernel (no device sqrt; exact when bs is a power of 4).
 * The engine then quantizes y to its Q8 activation record, as OP_QUANT does
 * (cpu_quant_q8). The latent token embedding uses the inverse order
 * (ie_hadq_inv_f32): steps 2 and 3 first, then the signs. */
#ifndef IE_HADQ_H
#define IE_HADQ_H

#include <math.h>
#include <stdint.h>

/* The input element that element i reads under the tiled -> grouped head order
 * of the Gated DeltaNet output (ssm_out with prism.hadamard.gdn_v_grouped): nk
 * key heads, rep value heads per key head, hd values per head. Grouped head
 * g = k rep + r reads tiled head h = r nk + k, i.e.
 * x_grouped[(k rep + r) hd + d] = x_tiled[(r nk + k) hd + d]. nk == 0: no
 * permutation (i itself). */
static inline uint32_t ie_hadq_src(uint32_t i, uint32_t nk, uint32_t rep, uint32_t hd) {
  if (!nk) return i;
  const uint32_t d = i % hd, g = i / hd;
  return ((g % rep) * nk + g / rep) * hd + d;
}

/* 1 / sqrt(bs), rounded once to float. */
static inline float ie_hadq_scale(uint32_t bs) { return (float)(1.0 / sqrt((double)bs)); }

/* Steps 2 and 3 in place on y[0 .. n): n a multiple of bs. */
static inline void ie_hadq_fwht(float *y, uint32_t n, uint32_t bs, float scale) {
  for (uint32_t b0 = 0; b0 < n; b0 += bs)
    for (uint32_t h = 1; h < bs; h <<= 1)
      for (uint32_t j = 0; j < bs; j++)
        if (!(j & h)) {
          const float u = y[b0 + j], v = y[b0 + j + h];
          y[b0 + j] = u + v;
          y[b0 + j + h] = u - v;
        }
  for (uint32_t i = 0; i < n; i++) y[i] *= scale;
}

/* OP_HADQ before the quantization: y = H (D (P x)), P the permutation of
 * ie_hadq_src (nk == 0: none), s the signs (NULL: all +1). x and y must not
 * overlap. */
static inline void ie_hadq_f32(const float *x, const float *s, float *y, uint32_t n, uint32_t bs, float scale, uint32_t nk,
                               uint32_t rep, uint32_t hd) {
  for (uint32_t i = 0; i < n; i++) {
    const float v = x[ie_hadq_src(i, nk, rep, hd)];
    y[i] = s ? v * s[i] : v;
  }
  ie_hadq_fwht(y, n, bs, scale);
}

/* A latent embedding row z (prism.hadamard.inverse_weight_names) back to the
 * plain basis, in place: z = D (H z). */
static inline void ie_hadq_inv_f32(float *z, const float *s, uint32_t n, uint32_t bs, float scale) {
  ie_hadq_fwht(z, n, bs, scale);
  if (s)
    for (uint32_t i = 0; i < n; i++) z[i] *= s[i];
}

#endif
