/* RSI T2 candidate for ie_gemv_q8q8_xt16_k64 (de-t12-2, decode1k CU-TAIL-STARVED).
 *
 * v2 vs ie_gemv_q8q8_xt16_k64: identical 1-row/wave mapping, 64-block chunks,
 * GX_WLD weight issue, LDS staging (36,864 B) and per-lane FMA order (chunk
 * halves ascending), so results are bitwise identical. Differences:
 *  - the unrolled token loop breaks at t >= T (uniform) instead of always
 *    running 16 tokens (the original computes and discards t >= T);
 *  - no per-token sched_barrier in the compute loop, so the compiler may
 *    software-pipeline the next token's LDS loads over the current dot chain.
 * The host dispatch launches 120 WG (capped at rows/8) instead of 40.
 * Contract: T <= 16 (dispatch gates T=9..16). */
static LDS u32x4 xk64_a0[16][64]; /* 16,384 B */
static LDS u32x4 xk64_a1[16][64]; /* 16,384 B */
static LDS float xk64_da[16][64]; /* 4,096 B -> 36,864 B total */

KERNEL ie_gemv_q8q8_xt16_k64_rsi1(const G u32 *qw, const G f16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                                  const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = tid() >> 5, l = lane(), wstep = ngroups_x() * 8u;
  const unsigned long nb8 = (unsigned long)nb * 8ul;
  const u32 rbase0 = wgid() * 8u;
  for (u32 rbase = rbase0; rbase < rows; rbase += wstep) {
    const u32 r = (u32)__builtin_amdgcn_readfirstlane((int)(rbase + wv));
    const int has_r = r < rows;
    const u32 rr = has_r ? r : 0u;
    const G u32 *rw = qw + (unsigned long)rr * nb8;
    const G f16 *rs_p = qs + (unsigned long)rr * nb;
    float acc[16];
#pragma unroll
    for (u32 t = 0u; t < 16u; t++) acc[t] = 0.0f;
    for (u32 b0 = 0u; b0 < nb; b0 += 64u) {
      if (b0 > 0u || rbase > rbase0) lbarrier();
      const int ok0 = b0 + l < nb, ok1 = b0 + 32u + l < nb;
      const u32 nb_0 = ok0 ? b0 + l : 0u, nb_1 = ok1 ? b0 + 32u + l : 0u;
      const u32x4 w00 = GX_WLD(rw + nb_0 * 8u), w01 = GX_WLD(rw + nb_0 * 8u + 4u);
      const u32x4 w10 = GX_WLD(rw + nb_1 * 8u), w11 = GX_WLD(rw + nb_1 * 8u + 4u);
      const f16 s0h = rs_p[nb_0], s1h = rs_p[nb_1];
      __builtin_amdgcn_sched_barrier(0);
      for (u32 tok = wv; tok < T; tok += 8u) {
        const G u8 *xt = xq + (unsigned long)tok * xs;
        const G u32 *aw = (const G u32 *)xt;
        const G float *da = (const G float *)(xt + 32u * nb);
        const u32 i0 = b0 + l, i1 = b0 + 32u + l;
        if (i0 < nb) {
          xk64_a0[tok][l] = *(const G u32x4 *)(aw + i0 * 8u);
          xk64_a1[tok][l] = *(const G u32x4 *)(aw + i0 * 8u + 4u);
          xk64_da[tok][l] = da[i0];
        } else {
          xk64_da[tok][l] = 0.0f;
        }
        if (i1 < nb) {
          xk64_a0[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u);
          xk64_a1[tok][l + 32u] = *(const G u32x4 *)(aw + i1 * 8u + 4u);
          xk64_da[tok][l + 32u] = da[i1];
        } else {
          xk64_da[tok][l + 32u] = 0.0f;
        }
      }
      lbarrier();
      const float m0 = ok0 ? (float)s0h : 0.0f, m1 = ok1 ? (float)s1h : 0.0f;
#pragma unroll
      for (u32 t = 0u; t < 16u; t++) {
        if (t >= T) break;
        const u32x4 a0 = xk64_a0[t][l], a1 = xk64_a1[t][l];
        const u32x4 b0v = xk64_a0[t][l + 32u], b1v = xk64_a1[t][l + 32u];
        const float d_0 = xk64_da[t][l], d_1 = xk64_da[t][l + 32u];
        u32 d0 = ie_dot4_ss(0u, w00.x, a0.x);
        d0 = ie_dot4_ss(d0, w00.y, a0.y); d0 = ie_dot4_ss(d0, w00.z, a0.z); d0 = ie_dot4_ss(d0, w00.w, a0.w);
        d0 = ie_dot4_ss(d0, w01.x, a1.x); d0 = ie_dot4_ss(d0, w01.y, a1.y); d0 = ie_dot4_ss(d0, w01.z, a1.z);
        d0 = ie_dot4_ss(d0, w01.w, a1.w);
        float v = acc[t] + (m0 * d_0) * (float)(int)d0;
        u32 d1 = ie_dot4_ss(0u, w10.x, b0v.x);
        d1 = ie_dot4_ss(d1, w10.y, b0v.y); d1 = ie_dot4_ss(d1, w10.z, b0v.z); d1 = ie_dot4_ss(d1, w10.w, b0v.w);
        d1 = ie_dot4_ss(d1, w11.x, b1v.x); d1 = ie_dot4_ss(d1, w11.y, b1v.y); d1 = ie_dot4_ss(d1, w11.z, b1v.z);
        d1 = ie_dot4_ss(d1, w11.w, b1v.w);
        acc[t] = v + (m1 * d_1) * (float)(int)d1;
      }
    }
    if (has_r) {
      const float bv = bias ? bias[r] : 0.0f;
#pragma unroll
      for (u32 t = 0u; t < 16u; t++) {
        if (t >= T) break;
        const float vt = wave_tree_f(acc[t]);
        if (l == 0u) {
          float v = bias ? vt + bv : vt;
          if (res) v += res[(unsigned long)t * rs + r];
          y[(unsigned long)t * ys + r] = v;
        }
      }
    }
  }
}
