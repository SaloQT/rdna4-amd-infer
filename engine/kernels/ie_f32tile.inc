/* ie_f32tile.inc -- ie_gemv_f32_tw with each weight load shared by 16 tokens: the PLE key and value projections of a
 * Qwen4 prompt chunk (IE_F32_PROMPT_TILE=1, src/hip.c). Included from ie_kernels.c.
 *
 * For each (row, token) the arithmetic is ie_gemv_f32_tw's in the same order (lane l adds the columns l, l + 32, ..
 * into one accumulator, then wave_tree_f and epilogue), so every output float is the same bit for bit; only the loads
 * are grouped differently. cols % 256 == 0: the 16 tokens' activations go through LDS 256 columns at a time, once for
 * the 8 rows of the workgroup.
 * Grid: x as ie_gemv_f32_tw (8 rows per workgroup, one per wave), y = ceil(T / 16). */
#define F32T 16u
static LDS float f32t_x[F32T][256];
KERNEL ie_gemv_f32_tw16(const G float *w, const G float *x, G float *y, u32 rows, u32 cols, const G float *bias,
                        const G float *res, u32 xs, u32 ys, u32 rs, u32 T) {
  const u32 r0 = wgid() * 8u, r = r0 + (tid() >> 5), l = lane(), i0 = tid(), t0 = tokid() * F32T;
  if (r0 >= rows || t0 >= T) return; /* the whole workgroup, before any barrier */
  const u32 nt = T - t0 < F32T ? T - t0 : F32T;
  const G float *row = w + (unsigned long)(r < rows ? r : rows - 1u) * cols;
  float acc[F32T];
#pragma unroll
  for (u32 k = 0; k < F32T; k++) acc[k] = 0.0f;
  for (u32 c0 = 0; c0 < cols; c0 += 256u) {
    float wv[8], xv[F32T];
#pragma unroll
    for (u32 i = 0; i < 8u; i++) wv[i] = row[c0 + ie_lane_blk(l, i)];
#pragma unroll
    for (u32 k = 0; k < F32T; k++) /* a token past nt reads token t0 again; its sum is not stored */
      xv[k] = ((const G float *)((const G u8 *)x + (unsigned long)(t0 + (k < nt ? k : 0u)) * xs))[c0 + i0];
    barrier(); /* the previous 256 columns have been read */
#pragma unroll
    for (u32 k = 0; k < F32T; k++) f32t_x[k][i0] = xv[k];
    barrier();
#pragma unroll
    for (u32 i = 0; i < 8u; i++)
#pragma unroll
      for (u32 k = 0; k < F32T; k++) acc[k] += wv[i] * f32t_x[k][ie_lane_blk(l, i)];
  }
  if (r >= rows) return;
#pragma unroll
  for (u32 k = 0; k < F32T; k++) {
    if (k >= nt) continue; /* the same for every lane */
    const float v = wave_tree_f(acc[k]);
    if (l != 0u) continue;
    const unsigned long t = t0 + k;
    const G float *rr = res ? (const G float *)((const G u8 *)res + t * rs) : res;
    ((G float *)((G u8 *)y + t * ys))[r] = epilogue(v, r, bias, rr);
  }
}
#undef F32T
