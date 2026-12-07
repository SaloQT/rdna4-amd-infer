/* Fused T=1 AR MoE Down + moe_sum (adapted from uncrayon/zs-abyss-engine, Apache-2.0):
 * Stages K<=8 Q8_0 hidden rows in 4.6 KiB LDS once, software-pipelines expert k+1 weight DRAM reads
 * behind expert k compute (including expert 0 overlapped with LDS staging), zero intermediate y write,
 * zero cross-WG atomics. Uses __builtin_fmaf(rk, v, sum) + rv + sum for 100% 0-ULP bit-exact match
 * against ie_gexp_dnl_w9 / ie_gexp_dnl_r4t.
 */
#if defined(__GFX11__) && !defined(IE_MEGA)

static LDS u32x4 ab_dnl_a0[8][16]; /* 2,048 B */
static LDS u32x4 ab_dnl_a1[8][16]; /* 2,048 B */
static LDS float ab_dnl_da[8][16]; /*   512 B */
static LDS u32   ab_dnl_eid[8];    /*    32 B */
static LDS float ab_dnl_rw[8];     /*    32 B -> 4,672 B total */

static inline __attribute__((always_inline)) void gexp_dnl_abyss_body(
    const G u32 *qw, const G u16 *qs, const G u8 *X, G float *out,
    u32 rows, u32 nb, const G u32 *route, const G float *res, const G float *sg_vec,
    u32 K, u32 qwn, u32 qsn, u32 xs, const u32 wg_rows, const u32 s_stride) {
#pragma clang fp contract(off)
  const u32 t0 = tid(), wv = t0 >> 5, l = lane();
  const u32 hw = l >> 4, b = l & 15u;
  const u32 r0 = wgid() * wg_rows + wv * 8u + hw * 4u;
  const int has_r = r0 < rows;
  const u32 k_lim = K < 8u ? K : 8u;
  const int okb = b < nb;
  const u32 bb = okb ? b : 0u;
  const u32 bi0 = has_r ? ie_q8t_blk(r0, bb, nb) : 0u;

  /* Stage K<=8 Q8_0 activations + routes into LDS while prefetching expert 0 weights */
  if (t0 < k_lim) {
    ab_dnl_eid[t0] = route[t0];
    ab_dnl_rw[t0] = ((const G float *)(route + K))[t0];
  }
  for (u32 s_load = t0 >> 4; s_load < k_lim; s_load += s_stride) {
    if (b < nb) {
      const G u8 *xt = X + (unsigned long)s_load * xs;
      const G u32 *aw = (const G u32 *)xt;
      ab_dnl_a0[s_load][b] = *(const G u32x4 *)(aw + b * 8u);
      ab_dnl_a1[s_load][b] = *(const G u32x4 *)(aw + b * 8u + 4u);
      ab_dnl_da[s_load][b] = ((const G float *)(xt + 32u * nb))[b];
    }
  }

  u32x4 cw00 = (u32x4)(0u), cw01 = (u32x4)(0u), cw10 = (u32x4)(0u), cw11 = (u32x4)(0u);
  u32x4 cw20 = (u32x4)(0u), cw21 = (u32x4)(0u), cw30 = (u32x4)(0u), cw31 = (u32x4)(0u);
  vt_f16x4 csc = (vt_f16x4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
  if (has_r && k_lim > 0u) {
    const u32 e0 = route[0];
    const G u32 *wp0 = qw + (unsigned long)e0 * qwn + (unsigned long)bi0 * 8ul;
    csc = *(const G vt_f16x4 *)((const G f16 *)(qs + (unsigned long)e0 * qsn) + bi0);
    cw00 = *(const G u32x4 *)(wp0);       cw01 = *(const G u32x4 *)(wp0 + 4u);
    cw10 = *(const G u32x4 *)(wp0 + 8u);  cw11 = *(const G u32x4 *)(wp0 + 12u);
    cw20 = *(const G u32x4 *)(wp0 + 16u); cw21 = *(const G u32x4 *)(wp0 + 20u);
    cw30 = *(const G u32x4 *)(wp0 + 24u); cw31 = *(const G u32x4 *)(wp0 + 28u);
  }
  lbarrier();
  if (!has_r) return;

  float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

  for (u32 k = 0u; k < k_lim; k++) {
    u32x4 nw00 = (u32x4)(0u), nw01 = (u32x4)(0u), nw10 = (u32x4)(0u), nw11 = (u32x4)(0u);
    u32x4 nw20 = (u32x4)(0u), nw21 = (u32x4)(0u), nw30 = (u32x4)(0u), nw31 = (u32x4)(0u);
    vt_f16x4 nsc = (vt_f16x4){(f16)0.0f, (f16)0.0f, (f16)0.0f, (f16)0.0f};
    if (k + 1u < k_lim) {
      const u32 en = ab_dnl_eid[k + 1u];
      const G u32 *wpn = qw + (unsigned long)en * qwn + (unsigned long)bi0 * 8ul;
      nsc = *(const G vt_f16x4 *)((const G f16 *)(qs + (unsigned long)en * qsn) + bi0);
      nw00 = *(const G u32x4 *)(wpn);       nw01 = *(const G u32x4 *)(wpn + 4u);
      nw10 = *(const G u32x4 *)(wpn + 8u);  nw11 = *(const G u32x4 *)(wpn + 12u);
      nw20 = *(const G u32x4 *)(wpn + 16u); nw21 = *(const G u32x4 *)(wpn + 20u);
      nw30 = *(const G u32x4 *)(wpn + 24u); nw31 = *(const G u32x4 *)(wpn + 28u);
    }
    __builtin_amdgcn_sched_barrier(0);

    const u32x4 x0 = ab_dnl_a0[k][bb], x1 = ab_dnl_a1[k][bb];
    const float dx = ab_dnl_da[k][bb];
    u32 d0 = ie_dot4_ss(0u, cw00.x, x0.x), d1 = ie_dot4_ss(0u, cw10.x, x0.x);
    u32 d2 = ie_dot4_ss(0u, cw20.x, x0.x), d3 = ie_dot4_ss(0u, cw30.x, x0.x);
    d0 = ie_dot4_ss(d0, cw00.y, x0.y); d1 = ie_dot4_ss(d1, cw10.y, x0.y);
    d2 = ie_dot4_ss(d2, cw20.y, x0.y); d3 = ie_dot4_ss(d3, cw30.y, x0.y);
    d0 = ie_dot4_ss(d0, cw00.z, x0.z); d1 = ie_dot4_ss(d1, cw10.z, x0.z);
    d2 = ie_dot4_ss(d2, cw20.z, x0.z); d3 = ie_dot4_ss(d3, cw30.z, x0.z);
    d0 = ie_dot4_ss(d0, cw00.w, x0.w); d1 = ie_dot4_ss(d1, cw10.w, x0.w);
    d2 = ie_dot4_ss(d2, cw20.w, x0.w); d3 = ie_dot4_ss(d3, cw30.w, x0.w);
    d0 = ie_dot4_ss(d0, cw01.x, x1.x); d1 = ie_dot4_ss(d1, cw11.x, x1.x);
    d2 = ie_dot4_ss(d2, cw21.x, x1.x); d3 = ie_dot4_ss(d3, cw31.x, x1.x);
    d0 = ie_dot4_ss(d0, cw01.y, x1.y); d1 = ie_dot4_ss(d1, cw11.y, x1.y);
    d2 = ie_dot4_ss(d2, cw21.y, x1.y); d3 = ie_dot4_ss(d3, cw31.y, x1.y);
    d0 = ie_dot4_ss(d0, cw01.z, x1.z); d1 = ie_dot4_ss(d1, cw11.z, x1.z);
    d2 = ie_dot4_ss(d2, cw21.z, x1.z); d3 = ie_dot4_ss(d3, cw31.z, x1.z);
    d0 = ie_dot4_ss(d0, cw01.w, x1.w); d1 = ie_dot4_ss(d1, cw11.w, x1.w);
    d2 = ie_dot4_ss(d2, cw21.w, x1.w); d3 = ie_dot4_ss(d3, cw31.w, x1.w);
    const float v0 = half_tree_f(okb ? ((float)csc.x * dx) * (float)(int)d0 : 0.0f);
    const float v1 = half_tree_f(okb ? ((float)csc.y * dx) * (float)(int)d1 : 0.0f);
    const float v2 = half_tree_f(okb ? ((float)csc.z * dx) * (float)(int)d2 : 0.0f);
    const float v3 = half_tree_f(okb ? ((float)csc.w * dx) * (float)(int)d3 : 0.0f);
    const float rk = ab_dnl_rw[k];
    sum0 = __builtin_fmaf(rk, v0, sum0);
    sum1 = __builtin_fmaf(rk, v1, sum1);
    sum2 = __builtin_fmaf(rk, v2, sum2);
    sum3 = __builtin_fmaf(rk, v3, sum3);

    cw00 = nw00; cw01 = nw01; cw10 = nw10; cw11 = nw11;
    cw20 = nw20; cw21 = nw21; cw30 = nw30; cw31 = nw31;
    csc = nsc;
  }

  if (b == 0u) {
    if (res) {
      const f32x4 rv = *(const G f32x4 *)(res + r0);
      if (sg_vec) {
        const float sc = sigmoidf(sg_vec[0]);
        sum0 = sum0 + rv.x * sc; sum1 = sum1 + rv.y * sc; sum2 = sum2 + rv.z * sc; sum3 = sum3 + rv.w * sc;
      } else {
        sum0 = rv.x + sum0; sum1 = rv.y + sum1; sum2 = rv.z + sum2; sum3 = rv.w + sum3;
      }
    }
    *(G f32x4 *)(out + r0) = (f32x4){sum0, sum1, sum2, sum3};
  }
}

__attribute__((amdgpu_flat_work_group_size(128, 128)))
KERNEL ie_gexp_dnl_abyss(const G u32 *qw, const G u16 *qs, const G u8 *X, G float *out,
                         u32 rows, u32 nb, const G u32 *route, const G float *res, const G float *sg_vec,
                         u32 K, u32 qwn, u32 qsn, u32 xs) {
  gexp_dnl_abyss_body(qw, qs, X, out, rows, nb, route, res, sg_vec, K, qwn, qsn, xs, 32u, 8u);
}
#endif
