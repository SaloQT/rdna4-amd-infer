/* ext_test.c -- the helpers of core/ie_ext.h (not proved, so tested here):
 *  - ie_spread4 for all 16 inputs;
 *  - the GPU form of ie_iq4_map (two byte permutes and a select, with
 *    v_perm_b32 modelled here) against the table, for all 65536 inputs;
 *  - the CPU GEMV of MAT_Q5K and MAT_IQ4XS against plain loops over the
 *    GGUF bytes (the formulas of ggml's dequantize_row_q5_K / _iq4_xs),
 *    for several shapes (lanes with 1 and 2+ steps, rows not a multiple of 8);
 *  - the CPU GEMV of a GGUF Q2_0 matrix (MAT_RAWQ, kernels/ie_iqraw.inc)
 *    against the formula of ggml's dequantize_row_q2_0, with all four 2-bit
 *    codes (code 3 = +2 is unused by Ternary Bonsai but valid in the format);
 *  - the Hadamard rotation of core/ie_hadq.h (OP_HADQ before its Q8) against
 *    the dense normalized Sylvester-Walsh-Hadamard product in double, with and
 *    without the GDN tiled -> grouped permutation, and its round trips. */
#include <math.h>
#include <string.h>

#include "../core/ie_core.h"
#include "../core/ie_ext.h"
#include "../core/ie_hadq.h"
#include "../src/backend.h"
#include "../src/common.h"

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
  rs ^= rs << 13, rs ^= rs >> 7, rs ^= rs << 17;
  return (uint32_t)rs;
}
static float frnd(void) { return (float)rnd() / 4294967296.0f * 2.0f - 1.0f; }

/* v_perm_b32(a, b, sel) for selectors 0..7: byte i = byte sel_i of {a: 7..4, b: 3..0} */
static uint32_t perm(uint32_t a, uint32_t b, uint32_t sel) {
  const uint64_t ab = ((uint64_t)a << 32) | b;
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (uint32_t)((ab >> (8 * ((sel >> (8 * i)) & 7))) & 255) << (8 * i);
  return r;
}
static uint32_t iq4_map_gpu(uint32_t n4) { /* the __AMDGCN__ branch of ie_iq4_map */
  const uint32_t sel = n4 & 0x07070707u;
  const uint32_t lo = perm(IE_KV1, IE_KV0, sel), hi = perm(IE_KV3, IE_KV2, sel);
  const uint32_t m = ((n4 >> 3u) & 0x01010101u) * 255u;
  return (hi & m) | (lo & ~m);
}
static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static int scale_min(int j, const uint8_t *q, int *m) { /* ggml's get_scale_min_k4 */
  if (j < 4) return *m = q[j + 4] & 63, q[j] & 63;
  *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
}
/* weight j (< 256) of one GGUF block */
static double w_q5k(const uint8_t *b, int j) {
  uint16_t h0, h1;
  memcpy(&h0, b, 2), memcpy(&h1, b + 2, 2);
  const int is = j / 32, l = j % 32, grp = j / 64;
  int mn, sc = scale_min(is, b + 4, &mn);
  const uint8_t ql = b[48 + 32 * grp + l];
  const int q = ((is % 2) ? ql >> 4 : ql & 15) + (((b[16 + l] >> is) & 1) << 4);
  return (double)ie_f16_to_f32(h0) * sc * q - (double)ie_f16_to_f32(h1) * mn;
}
static double w_iq4xs(const uint8_t *b, int j) {
  uint16_t h, sh;
  memcpy(&h, b, 2), memcpy(&sh, b + 2, 2);
  const int ib = j / 32, l = j % 32;
  const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
  const uint8_t q = b[8 + 16 * ib + (l % 16)];
  return (double)ie_f16_to_f32(h) * (ls - 32) * kv[l < 16 ? q & 15 : q >> 4];
}
/* weight j (< 64) of one 18-byte GGUF Q2_0 block: f16 d, then 16 bytes of
 * 2-bit codes, weight j in bits 2 (j % 4) of byte j / 4, value (code - 1) d */
static double w_q2_0(const uint8_t *b, int j) {
  uint16_t h;
  memcpy(&h, b, 2);
  const int c = (b[2 + j / 4] >> (2 * (j % 4))) & 3;
  return (double)ie_f16_to_f32(h) * (c - 1);
}

/* (-1)^popcount(r & c): the sign of H[r][c] */
static double h_sign(uint32_t r, uint32_t c) {
  uint32_t v = r & c, p = 0;
  for (; v; v >>= 1) p ^= v & 1u;
  return p ? -1.0 : 1.0;
}

/* src/cpu.c: the MAT_RAWQ GEMV (not in backend.h; cpu_gemv_any dispatches to it) */
void cpu_gemv_rawq(const mat *w, const uint8_t *xq, float *y);

int main(void) {
  int fails = 0;
  /* ggml_nbytes must saturate instead of wrapping: a wrapped byte count is
   * small enough to pass the GGUF file-bounds check for a tensor whose data
   * is not in the file. UINT64_MAX / 32 * 32 is the largest n divisible by
   * 32, and its Q8_0 size (n / 32 * 34) does not fit in 64 bits. */
  if (ggml_nbytes(GGML_F32, 3) != 12 || ggml_nbytes(GGML_Q8_0, 32) != 34) fails++;
  if (ggml_nbytes(GGML_F32, UINT64_MAX / 4) != UINT64_MAX / 4 * 4) fails++;
  if (ggml_nbytes(GGML_F32, UINT64_MAX / 4 + 1) != UINT64_MAX) fails++;
  if (ggml_nbytes(GGML_F16, UINT64_MAX / 2 + 1) != UINT64_MAX) fails++;
  if (ggml_nbytes(GGML_Q8_0, UINT64_MAX / 32 * 32) != UINT64_MAX) fails++;
  printf("ext_test: ggml_nbytes overflow saturation: %s\n", fails ? "FAIL" : "pass");
  for (uint32_t x = 0; x < 16; x++)
    for (int e = 0; e < 4; e++)
      if (((ie_spread4(x) >> (8 * e)) & 255) != ((x >> e) & 1)) fails++;
  for (uint32_t n = 0; n < 65536; n++) {
    const uint32_t n4 = (n & 15) | ((n >> 4) & 15) << 8 | ((n >> 8) & 15) << 16 | ((n >> 12) & 15) << 24;
    const uint32_t want = (uint8_t)kv[n & 15] | (uint32_t)(uint8_t)kv[(n >> 4) & 15] << 8 | (uint32_t)(uint8_t)kv[(n >> 8) & 15] << 16 |
                          (uint32_t)(uint8_t)kv[(n >> 12) & 15] << 24;
    if (ie_iq4_map(n4) != want || iq4_map_gpu(n4) != want) fails++;
  }
  printf("ext_test: ie_spread4, ie_iq4_map (table and GPU form, 65536 inputs): %s\n", fails ? "FAIL" : "pass");

  const uint32_t shapes[][2] = {{1, 256}, {7, 256}, {9, 2048}, {13, 4352}, {3, 8192}};
  const uint32_t types[2] = {GGML_Q5_K, GGML_IQ4_XS}, bsz[2] = {176, 136};
  for (int ti = 0; ti < 2; ti++) {
    int tf = 0;
    double worst = 0;
    for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
      const uint32_t rows = shapes[s][0], cols = shapes[s][1], nb = cols / 32, ns = cols / 256;
      uint8_t *src = malloc((size_t)rows * ns * bsz[ti]);
      for (size_t i = 0; i < (size_t)rows * ns * bsz[ti]; i++) src[i] = (uint8_t)rnd();
      for (uint32_t i = 0; i < rows * ns; i++) { /* small finite d (and dmin) */
        const uint16_t d = ie_f32_to_f16(0.0005f + 0.001f * (float)(rnd() % 100) / 100.0f);
        memcpy(src + (size_t)i * bsz[ti], &d, 2);
        if (ti == 0) memcpy(src + (size_t)i * bsz[ti] + 2, &d, 2);
      }
      mat w;
      model_mat_from_gguf(&w, types[ti], src, rows, cols);
      if (w.kind != (ti == 0 ? MAT_Q5K : MAT_IQ4XS)) tf++;
      float *x = malloc(cols * 4), *y = malloc(rows * 4);
      for (uint32_t i = 0; i < cols; i++) x[i] = frnd() * (i % 7 == 0 ? 3.0f : 1.0f);
      uint8_t *xq = malloc(q8_bytes(nb));
      cpu_quant_q8(x, xq, nb);
      if (ti == 0) cpu_gemv_q5k(&w, xq, y);
      else cpu_gemv_iq4xs(&w, xq, y);
      const int8_t *qa = (const int8_t *)xq;
      const float *da = (const float *)(xq + 32u * nb);
      for (uint32_t r = 0; r < rows; r++) {
        double ref = 0, mag = 0;
        for (uint32_t j = 0; j < cols; j++) {
          const uint8_t *blk = src + ((size_t)r * ns + j / 256) * bsz[ti];
          const double t = (ti == 0 ? w_q5k(blk, (int)(j % 256)) : w_iq4xs(blk, (int)(j % 256))) * qa[j] * da[j / 32];
          ref += t, mag += fabs(t);
        }
        const double err = fabs(ref - y[r]) / (mag > 0 ? mag : 1);
        if (err > worst) worst = err;
        if (err > 1e-5) tf++;
      }
      free(src), free(x), free(y), free(xq), free(w.qw), free(w.qs);
    }
    printf("ext_test: %s GEMV, %u shapes, max rel err (vs sum |terms|) %.2e, %s\n", ti == 0 ? "Q5_K" : "IQ4_XS",
           (unsigned)(sizeof shapes / sizeof shapes[0]), worst, tf ? "FAIL" : "pass");
    fails += tf;
  }

  /* Q2_0: GGUF type 42, 64 weights in 18 bytes; the engine keeps the raw
   * blocks (MAT_RAWQ, tag IE_RQ_Q2_0 = 31 in mat.sub), four blocks per 256
   * weights, so cols must be a multiple of 256. Random code bytes give all
   * four codes, code 3 included. */
  {
    int tf = 0;
    double worst = 0;
    uint32_t c3 = 0;
    for (unsigned s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
      const uint32_t rows = shapes[s][0], cols = shapes[s][1], nb = cols / 32, nblk = rows * (cols / 64);
      uint8_t *src = malloc((size_t)nblk * 18);
      for (size_t i = 0; i < (size_t)nblk * 18; i++) src[i] = (uint8_t)rnd();
      for (uint32_t i = 0; i < nblk; i++) { /* small finite d, its own per block */
        const uint16_t d = ie_f32_to_f16(0.002f + 0.02f * (float)(rnd() % 100) / 100.0f);
        memcpy(src + (size_t)i * 18, &d, 2);
        for (int j = 0; j < 64; j++) c3 += ((src[(size_t)i * 18 + 2 + j / 4] >> (2 * (j % 4))) & 3) == 3;
      }
      mat w;
      model_mat_from_gguf(&w, GGML_Q2_0, src, rows, cols);
      if (w.kind != MAT_RAWQ || w.sub != IE_RQ_Q2_0) tf++;
      float *x = malloc(cols * 4), *y = malloc(rows * 4);
      for (uint32_t i = 0; i < cols; i++) x[i] = frnd() * (i % 7 == 0 ? 3.0f : 1.0f);
      uint8_t *xq = malloc(q8_bytes(nb));
      cpu_quant_q8(x, xq, nb);
      if (w.kind == MAT_RAWQ) cpu_gemv_rawq(&w, xq, y);
      const int8_t *qa = (const int8_t *)xq;
      const float *da = (const float *)(xq + 32u * nb);
      for (uint32_t r = 0; r < rows && w.kind == MAT_RAWQ; r++) {
        double ref = 0, mag = 0;
        for (uint32_t j = 0; j < cols; j++) {
          const uint8_t *blk = src + ((size_t)r * (cols / 64) + j / 64) * 18;
          const double t = w_q2_0(blk, (int)(j % 64)) * qa[j] * da[j / 32];
          ref += t, mag += fabs(t);
        }
        const double err = fabs(ref - y[r]) / (mag > 0 ? mag : 1);
        if (err > worst) worst = err;
        if (err > 1e-5) tf++;
      }
      free(src), free(x), free(y), free(xq), free(w.qw), free(w.qs);
    }
    if (!c3) tf++; /* the random data must reach code 3 */
    printf("ext_test: Q2_0 GEMV (raw blocks), %u shapes, %u weights with code 3, max rel err (vs sum |terms|) %.2e, %s\n",
           (unsigned)(sizeof shapes / sizeof shapes[0]), c3, worst, tf ? "FAIL" : "pass");
    fails += tf;
  }

  /* core/ie_hadq.h: y = H (D (P x)) against y[i] = sum_c H[i][c] d[c] xp[c] per block in double, H[i][c] =
   * (-1)^popcount(i & c) / sqrt(bs), xp the input permuted by the explicit loop xp[(k rep + r) hd + d] =
   * x[(r nk + k) hd + d] (tiled -> grouped, nk 0: none). Then H twice (no signs) gives x back, and the embedding
   * inverse D (H z) followed by the forward H (D .) gives z back. */
  {
    static const uint32_t cases[][5] = {/* n, bs, nk, rep, hd */
                                        {1024, 128, 0, 0, 0},   {2048, 1024, 0, 0, 0}, {1536, 128, 4, 3, 128},
                                        {6144, 1024, 16, 3, 128}, {768, 256, 2, 3, 128}, {1024, 1024, 2, 2, 256}};
    int tf = 0;
    double worst = 0, worst_rt = 0;
    for (unsigned cs = 0; cs < sizeof cases / sizeof cases[0]; cs++) {
      const uint32_t n = cases[cs][0], bs = cases[cs][1], nk = cases[cs][2], rep = cases[cs][3], hd = cases[cs][4];
      float *x = malloc(n * 4), *s = malloc(n * 4), *y = malloc(n * 4), *xp = malloc(n * 4), *z = malloc(n * 4);
      for (uint32_t i = 0; i < n; i++) x[i] = 2.0f * frnd(), s[i] = (rnd() & 1u) ? -1.0f : 1.0f;
      if (nk) {
        for (uint32_t k = 0; k < nk; k++)
          for (uint32_t r = 0; r < rep; r++)
            for (uint32_t d = 0; d < hd; d++) xp[(k * rep + r) * hd + d] = x[(r * nk + k) * hd + d];
      } else {
        memcpy(xp, x, n * 4);
      }
      const float sc = ie_hadq_scale(bs);
      ie_hadq_f32(x, s, y, n, bs, sc, nk, rep, hd);
      for (uint32_t i = 0; i < n; i++) {
        const uint32_t b0 = i / bs * bs;
        double ref = 0, mag = 0;
        for (uint32_t c = 0; c < bs; c++) {
          const double t = h_sign(i - b0, c) / sqrt((double)bs) * s[b0 + c] * xp[b0 + c];
          ref += t, mag += fabs(t);
        }
        const double err = fabs(ref - y[i]) / (mag > 0 ? mag : 1);
        if (err > worst) worst = err;
        if (err > 1e-5) tf++;
      }
      /* H H = I */
      memcpy(z, x, n * 4);
      ie_hadq_fwht(z, n, bs, sc);
      ie_hadq_fwht(z, n, bs, sc);
      for (uint32_t i = 0; i < n; i++) {
        const double err = fabs((double)z[i] - x[i]) / (1.0 + fabs(x[i]));
        if (err > worst_rt) worst_rt = err;
        if (err > 1e-5) tf++;
      }
      /* the forward rotation (no permutation) undoes the embedding inverse */
      memcpy(z, x, n * 4);
      ie_hadq_inv_f32(z, s, n, bs, sc);
      ie_hadq_f32(z, s, y, n, bs, sc, 0, 0, 0);
      for (uint32_t i = 0; i < n; i++) {
        const double err = fabs((double)y[i] - x[i]) / (1.0 + fabs(x[i]));
        if (err > worst_rt) worst_rt = err;
        if (err > 1e-5) tf++;
      }
      free(x), free(s), free(y), free(xp), free(z);
    }
    printf("ext_test: Hadamard rotation (core/ie_hadq.h), %u cases, max rel err (vs sum |terms|) %.2e, round trips %.2e, %s\n",
           (unsigned)(sizeof cases / sizeof cases[0]), worst, worst_rt, tf ? "FAIL" : "pass");
    fails += tf;
  }
  return fails != 0;
}
