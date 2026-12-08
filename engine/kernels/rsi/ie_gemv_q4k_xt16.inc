/* Fast 0-spill gfx1151 Q4_K T=2..16 GEMV + fused Gate/Up SwiGLU Q8 kernels.
 *
 * Designed for DFlash2 + df_head Q4_K shapes (nb % 8 == 0, nb = 64/192/320, T = 2..16):
 *  - Cooperative 32-block LDS activation staging (20,480 B -> 3 WGs/CU on gfx1151),
 *    precomputing xa = da * asum once per (token, block) for all 8 waves.
 *  - 1 row per wave (8 rows/WG), reading weights ONCE via GX_WLD overlapped with LDS staging.
 *  - Bitwise exact ie_q4k_dot_u + FMA order matching ie_gemv_q4kq8_tr and cpu_gemv_q4k.
 *  - Replaces spilling ie_gemv_q4k_swiglu (130 SGPR spills on gfx1151) and high-VGPR ts2/ts4/ts16.
 */

static LDS u32x4 xq4_a0[16][32]; /* 8,192 B */
static LDS u32x4 xq4_a1[16][32]; /* 8,192 B */
static LDS float xq4_da[16][32]; /* 2,048 B */
static LDS float xq4_xa[16][32]; /* 2,048 B -> 20,480 B */
static LDS float xq4_sw[16][32]; /* 2,048 B (used only by ie_gemv_q4k_swiglu_xt16 -> 22,528 B) */

/* Persistent 1-row/wave Q4_K x Q8 GEMV for T = 2..16. Grid: min(120, (rows + 7) / 8), block 256. */
KERNEL ie_gemv_q4k_xt16(const G u32 *qw, const G u16 *qs, const G u8 *xq, G float *y, u32 rows, u32 nb,
                        const G float *bias, const G float *res, u32 T, u32 xs, u32 ys, u32 rs) {
#pragma clang fp contract(off)
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5));
  const u32 l = lane();
  const u32 wstep = ngroups_x() * 8u;
  const u32 rbase0 = wgid() * 8u;
  const unsigned long nb4 = (unsigned long)nb * 4ul;
  const unsigned long nb_sb = (unsigned long)(nb >> 3u);
  const G f16 *qdd = (const G f16 *)qs + (unsigned long)rows * (unsigned long)nb;

  for (u32 rbase = rbase0; rbase < rows; rbase += wstep) {
    const u32 r = (u32)__builtin_amdgcn_readfirstlane((int)(rbase + wv));
    const int has_r = r < rows;
    const u32 rr = has_r ? r : 0u;
    const G u32 *rw = qw + (unsigned long)rr * nb4;
    const G u16 *rsm = qs + (unsigned long)rr * (unsigned long)nb;
    const G f16 *rdd = qdd + (unsigned long)rr * nb_sb * 2ul;

    float acc[16];
#pragma unroll
    for (u32 t = 0u; t < 16u; t++) acc[t] = 0.0f;

    for (u32 b0 = 0u; b0 < nb; b0 += 32u) {
      if (b0 > 0u || rbase > rbase0) lbarrier();
      const u32 b = b0 + l;
      const int ok = b < nb;
      const u32 bb = ok ? b : 0u;
      const u32x4 w4 = GX_WLD(rw + (unsigned long)bb * 4ul);
      const u32 sm = (u32)rsm[bb];
      const u32 sb = bb >> 3u;
      const f16 d_h = rdd[(unsigned long)sb * 2ul];
      const f16 dm_h = rdd[(unsigned long)sb * 2ul + 1ul];
      __builtin_amdgcn_sched_barrier(0);

      for (u32 tok = wv; tok < T; tok += 8u) {
        if (ok) {
          const G u8 *xt = xq + (unsigned long)tok * xs;
          const G u32 *aw = (const G u32 *)xt;
          xq4_a0[tok][l] = *(const G u32x4 *)(aw + (unsigned long)b * 8ul);
          xq4_a1[tok][l] = *(const G u32x4 *)(aw + (unsigned long)b * 8ul + 4ul);
          const float da_v = ((const G float *)(xt + 32u * nb))[b];
          const int as_v = (int)((const G u32 *)(xt + 36u * nb))[b];
          xq4_da[tok][l] = da_v;
          xq4_xa[tok][l] = da_v * (float)as_v;
        } else {
          xq4_da[tok][l] = 0.0f;
          xq4_xa[tok][l] = 0.0f;
        }
      }
      lbarrier();

      const u32 lo0 = ie_q4k_lo(w4.x), hi0 = ie_q4k_hi(w4.x);
      const u32 lo1 = ie_q4k_lo(w4.y), hi1 = ie_q4k_hi(w4.y);
      const u32 lo2 = ie_q4k_lo(w4.z), hi2 = ie_q4k_hi(w4.z);
      const u32 lo3 = ie_q4k_lo(w4.w), hi3 = ie_q4k_hi(w4.w);
      const float sc = ok ? ((float)d_h * (float)(sm & 63u)) : 0.0f;
      const float mm = ok ? ((float)dm_h * (float)(sm >> 8u)) : 0.0f;

#pragma unroll
      for (u32 t = 0u; t < 16u; t++) {
        if (t < T) {
          const u32x4 a0 = xq4_a0[t][l], a1 = xq4_a1[t][l];
          const float da_v = xq4_da[t][l], xa_v = xq4_xa[t][l];
          u32 dq = ie_dot4_us(0u, lo0, a0.x);
          dq = ie_dot4_us(dq, hi0, a1.x);
          dq = ie_dot4_us(dq, lo1, a0.y);
          dq = ie_dot4_us(dq, hi1, a1.y);
          dq = ie_dot4_us(dq, lo2, a0.z);
          dq = ie_dot4_us(dq, hi2, a1.z);
          dq = ie_dot4_us(dq, lo3, a0.w);
          dq = ie_dot4_us(dq, hi3, a1.w);
          acc[t] = __builtin_fmaf(-mm, xa_v, __builtin_fmaf(sc * (float)(int)dq, da_v, acc[t]));
        }
      }
    }

    lbarrier();
    if (has_r) {
#pragma unroll
      for (u32 t = 0u; t < 16u; t++) {
        if (t < T) {
          const float vt = wave_tree_f(acc[t]);
          if (l == 0u) xq4_da[t][wv] = vt;
        }
      }
      if (l == 0u) {
        const float bv = bias ? bias[r] : 0.0f;
#pragma clang loop unroll(disable)
        for (u32 t = 0u; t < T; t++) {
          float v = xq4_da[t][wv];
          if (bias) v += bv;
          if (res) v += res[(unsigned long)t * rs + r];
          y[(unsigned long)t * ys + r] = v;
        }
      }
    }
  }
}

/* 0-spill fused MAT_Q4K gate + up + SwiGLU + Q8 quant for T = 2..16. Grid: rows / 32, block 256. */
KERNEL ie_gemv_q4k_swiglu_xt16(const G u32 *qw0, const G u16 *qs0, u32 rows0, const G u32 *qw1, const G u16 *qs1,
                               u32 rows1, u32 roff1, const G u8 *xq, G float *y, G u8 *oq, u32 rows, u32 nb, u32 T,
                               u32 xs, u32 ys, u32 qs) {
#pragma clang fp contract(off)
  const u32 wg = wgid(), rbase = 32u * wg;
  if (T == 0u || T > 16u || rbase >= rows) return;
  const u32 wv = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5));
  const u32 l = lane();
  const unsigned long nb4 = (unsigned long)nb * 4ul;
  const unsigned long nb_sb = (unsigned long)(nb >> 3u);
  const G f16 *qdd0 = (const G f16 *)qs0 + (unsigned long)rows0 * (unsigned long)nb;
  const G f16 *qdd1 = (const G f16 *)qs1 + (unsigned long)rows1 * (unsigned long)nb;

#pragma clang loop unroll(disable)
  for (u32 rp = 0u; rp < 4u; rp++) {
    const u32 c = rp * 8u + wv;
    const u32 rg = rbase + c;
    const int has_r = rg < rows;
    const u32 rrg = has_r ? rg : 0u;
    const u32 rru = roff1 + rrg;
    const G u32 *rwg = qw0 + (unsigned long)rrg * nb4;
    const G u16 *rsmg = qs0 + (unsigned long)rrg * (unsigned long)nb;
    const G f16 *rddg = qdd0 + (unsigned long)rrg * nb_sb * 2ul;
    const G u32 *rwu = qw1 + (unsigned long)rru * nb4;
    const G u16 *rsmu = qs1 + (unsigned long)rru * (unsigned long)nb;
    const G f16 *rddu = qdd1 + (unsigned long)rru * nb_sb * 2ul;

    float ag[16], au[16];
#pragma unroll
    for (u32 t = 0u; t < 16u; t++) ag[t] = 0.0f, au[t] = 0.0f;

    for (u32 b0 = 0u; b0 < nb; b0 += 32u) {
      if (b0 > 0u || rp > 0u) lbarrier();
      const u32 b = b0 + l;
      const int ok = b < nb;
      const u32 bb = ok ? b : 0u;
      const u32 sb = bb >> 3u;
      const u32x4 wg4 = GX_WLD(rwg + (unsigned long)bb * 4ul);
      const u32x4 wu4 = GX_WLD(rwu + (unsigned long)bb * 4ul);
      const u32 smg = (u32)rsmg[bb], smu = (u32)rsmu[bb];
      const f16 dg_h = rddg[(unsigned long)sb * 2ul], dmg_h = rddg[(unsigned long)sb * 2ul + 1ul];
      const f16 du_h = rddu[(unsigned long)sb * 2ul], dmu_h = rddu[(unsigned long)sb * 2ul + 1ul];
      __builtin_amdgcn_sched_barrier(0);

      for (u32 tok = wv; tok < T; tok += 8u) {
        if (ok) {
          const G u8 *xt = xq + (unsigned long)tok * xs;
          const G u32 *aw = (const G u32 *)xt;
          xq4_a0[tok][l] = *(const G u32x4 *)(aw + (unsigned long)b * 8ul);
          xq4_a1[tok][l] = *(const G u32x4 *)(aw + (unsigned long)b * 8ul + 4ul);
          const float da_v = ((const G float *)(xt + 32u * nb))[b];
          const int as_v = (int)((const G u32 *)(xt + 36u * nb))[b];
          xq4_da[tok][l] = da_v;
          xq4_xa[tok][l] = da_v * (float)as_v;
        } else {
          xq4_da[tok][l] = 0.0f;
          xq4_xa[tok][l] = 0.0f;
        }
      }
      lbarrier();

      {
        const u32 lo0 = ie_q4k_lo(wg4.x), hi0 = ie_q4k_hi(wg4.x);
        const u32 lo1 = ie_q4k_lo(wg4.y), hi1 = ie_q4k_hi(wg4.y);
        const u32 lo2 = ie_q4k_lo(wg4.z), hi2 = ie_q4k_hi(wg4.z);
        const u32 lo3 = ie_q4k_lo(wg4.w), hi3 = ie_q4k_hi(wg4.w);
        const float sc = ok ? ((float)dg_h * (float)(smg & 63u)) : 0.0f;
        const float mm = ok ? ((float)dmg_h * (float)(smg >> 8u)) : 0.0f;
#pragma unroll
        for (u32 t = 0u; t < 16u; t++) {
          if (t < T) {
            const u32x4 a0 = xq4_a0[t][l], a1 = xq4_a1[t][l];
            const float da_v = xq4_da[t][l], xa_v = xq4_xa[t][l];
            u32 dq = ie_dot4_us(0u, lo0, a0.x);
            dq = ie_dot4_us(dq, hi0, a1.x);
            dq = ie_dot4_us(dq, lo1, a0.y);
            dq = ie_dot4_us(dq, hi1, a1.y);
            dq = ie_dot4_us(dq, lo2, a0.z);
            dq = ie_dot4_us(dq, hi2, a1.z);
            dq = ie_dot4_us(dq, lo3, a0.w);
            dq = ie_dot4_us(dq, hi3, a1.w);
            ag[t] = __builtin_fmaf(-mm, xa_v, __builtin_fmaf(sc * (float)(int)dq, da_v, ag[t]));
          }
        }
      }
      {
        const u32 lo0 = ie_q4k_lo(wu4.x), hi0 = ie_q4k_hi(wu4.x);
        const u32 lo1 = ie_q4k_lo(wu4.y), hi1 = ie_q4k_hi(wu4.y);
        const u32 lo2 = ie_q4k_lo(wu4.z), hi2 = ie_q4k_hi(wu4.z);
        const u32 lo3 = ie_q4k_lo(wu4.w), hi3 = ie_q4k_hi(wu4.w);
        const float sc = ok ? ((float)du_h * (float)(smu & 63u)) : 0.0f;
        const float mm = ok ? ((float)dmu_h * (float)(smu >> 8u)) : 0.0f;
#pragma unroll
        for (u32 t = 0u; t < 16u; t++) {
          if (t < T) {
            const u32x4 a0 = xq4_a0[t][l], a1 = xq4_a1[t][l];
            const float da_v = xq4_da[t][l], xa_v = xq4_xa[t][l];
            u32 dq = ie_dot4_us(0u, lo0, a0.x);
            dq = ie_dot4_us(dq, hi0, a1.x);
            dq = ie_dot4_us(dq, lo1, a0.y);
            dq = ie_dot4_us(dq, hi1, a1.y);
            dq = ie_dot4_us(dq, lo2, a0.z);
            dq = ie_dot4_us(dq, hi2, a1.z);
            dq = ie_dot4_us(dq, lo3, a0.w);
            dq = ie_dot4_us(dq, hi3, a1.w);
            au[t] = __builtin_fmaf(-mm, xa_v, __builtin_fmaf(sc * (float)(int)dq, da_v, au[t]));
          }
        }
      }
    }

#pragma unroll
    for (u32 t = 0u; t < 16u; t++) {
      if (t < T) {
        const float g = wave_tree_f(ag[t]);
        const float u = wave_tree_f(au[t]);
        if (l == 0u) xq4_sw[t][c] = has_r ? ((g / (1.0f + __builtin_expf(-g))) * u) : 0.0f;
      }
    }
  }

  lbarrier();
  for (u32 t = wv; t < T; t += 8u) {
    const float v = xq4_sw[t][l];
    if (y && rbase + l < rows) ((G float *)((G u8 *)y + (unsigned long)t * ys))[rbase + l] = v;
    if (oq) quant_wave(v, wg, oq + (unsigned long)t * qs, rows >> 5u);
  }
}
