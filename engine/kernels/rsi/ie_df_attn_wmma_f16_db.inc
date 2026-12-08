/* RSI T2: register-prefetch (double-buffered) variant of ie_df_attn_wmma_f16
 * stage 1. Same tile loop, LDS stores, barriers, WMMA order, online-softmax
 * grouping and partials layout as baseline (bit-exact for the same ns_df);
 * the only change is load timing: tile t+1's global K/V loads are issued
 * into registers right after tile t's LDS stores + barrier, so their latency
 * overlaps tile t's WMMA compute instead of stalling at tile t+1's head.
 * Dispatch uses the same ns_df computation as the baseline branch it
 * precedes; stage 2 (ie_df_attn_red_q8) unchanged. */
#if defined(__GFX11__) && !defined(IE_MEGA)
KERNEL ie_df_attn_wmma_f16_db(const G float *q, u32 qs, const G f16 *kc, const G f16 *vc, G float *part,
                           u32 pos, u32 T, u32 nh, u32 nkv, u32 win, u32 ring, u32 ns_df) {
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % nkv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / nkv);
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 npair = __builtin_amdgcn_readfirstlane(8u * T);
  const int on = 16u * w < npair;

  const u32 causal = __builtin_amdgcn_readfirstlane(win >> 31u);
  const u32 wlen = __builtin_amdgcn_readfirstlane(win & 0x7FFFFFFFu);
  const u32 k_hi = __builtin_amdgcn_readfirstlane(pos + T);
  u32 k_lo0 = (pos + 1u > wlen) ? (pos + 1u - wlen) : 0u;
  if (k_hi - k_lo0 > DFA_MAX) k_lo0 = k_hi - DFA_MAX;
  k_lo0 = __builtin_amdgcn_readfirstlane(k_lo0);
  u32 k_lo_all = (k_hi > wlen) ? (k_hi - wlen) : 0u;
  if (k_hi - k_lo_all > DFA_MAX) k_lo_all = k_hi - DFA_MAX;
  k_lo_all = __builtin_amdgcn_readfirstlane(k_lo_all);

  const u32 nkeys_tot = k_hi - k_lo0;
  const u32 ntiles = (nkeys_tot + 31u) >> 5;
  const u32 t_per_wg = (ntiles + ns_df - 1u) / ns_df;
  const u32 kb0 = k_lo0 + sg * t_per_wg * 32u;
  const u32 kb1_raw = kb0 + t_per_wg * 32u;
  const u32 kb1 = kb1_raw < k_hi ? kb1_raw : k_hi;

  const u32 j0 = 2u * w, j1 = j0 + 1u;
  const u32 hi0 = causal ? (pos + j0 + 1u) : k_hi;
  const u32 hi1 = causal ? (pos + j1 + 1u) : k_hi;
  u32 lo0 = (pos + j0 + 1u > wlen) ? (pos + j0 + 1u - wlen) : 0u;
  u32 lo1 = (pos + j1 + 1u > wlen) ? (pos + j1 + 1u - wlen) : 0u;
  if (hi0 > lo0 && hi0 - lo0 > DFA_MAX) lo0 = hi0 - DFA_MAX;
  if (hi1 > lo1 && hi1 - lo1 > DFA_MAX) lo1 = hi1 - DFA_MAX;

  const float scale = 0.12751748809725365f; /* log2(e) / sqrt(128) */
  h8 qa[8];
  if (on) {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 pi = 16u * w + rl0;
    if (pi < npair) {
      const u32 jq = pi >> 3, hq = kh * 8u + (pi & 7u);
      const G f32x4 *qr4 = (const G f32x4 *)(q + (unsigned long)jq * qs + (unsigned long)hq * 128ul);
#pragma unroll
      for (u32 ks = 0; ks < 8u; ks++) {
        const f32x4 x0 = qr4[ks * 4u + hl0 * 2u] * scale;
        const f32x4 x1 = qr4[ks * 4u + hl0 * 2u + 1u] * scale;
        qa[ks] = (h8){(f16)x0[0], (f16)x0[1], (f16)x0[2], (f16)x0[3], (f16)x1[0], (f16)x1[1], (f16)x1[2], (f16)x1[3]};
      }
    } else {
#pragma unroll
      for (u32 ks = 0; ks < 8u; ks++) qa[ks] = (h8)(0.0f);
    }
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
  float mv[8], lsv[8];
#pragma unroll
  for (u32 nt = 0; nt < 8u; nt++) o[nt] = zero;
#pragma unroll
  for (u32 v = 0; v < 8u; v++) mv[v] = -__builtin_inff(), lsv[v] = 0.0f;

  const unsigned long kvd = (unsigned long)nkv * 128ul;
  const unsigned long kh_off = (unsigned long)kh * 128ul;
  const int fast_ring = ring >= 32u;
  u32 r_kb = __builtin_amdgcn_readfirstlane(kb0 % ring);

  u32 ti = t_id;
  __asm__ volatile("" : "+v"(ti));
  const u32 g = ti >> 4, c8 = ti & 15u; /* 16 groups x 16 lanes x 8 f16 = 16 full keys per b128! */
  const G f16 *kc_h = kc + kh_off + 8u * c8;
  const G f16 *vc_h = vc + kh_off + 8u * c8;
  const h8 z8 = (h8)(0.0f);
  h8 k0, k1, v0, v1;
  { /* prologue: register-prefetch tile kb0 (addresses always in-ring, safe even if kb0 >= kb1) */
    const int fu0 = (kb0 >= k_lo_all) && (causal ? (kb0 + 31u <= pos) : (kb0 + 31u < k_hi));
    u32 rk0, rk1, rv0, rv1;
    if (fast_ring) {
      rk0 = r_kb + g;       if (rk0 >= ring) rk0 -= ring;
      rk1 = rk0 + 16u;      if (rk1 >= ring) rk1 -= ring;
      rv0 = r_kb + 2u * g;  if (rv0 >= ring) rv0 -= ring;
      rv1 = rv0 + 1u;       if (rv1 >= ring) rv1 -= ring;
    } else {
      rk0 = (kb0 + g) % ring;
      rk1 = (kb0 + 16u + g) % ring;
      rv0 = (kb0 + 2u * g) % ring;
      rv1 = (kb0 + 2u * g + 1u) % ring;
    }
    if (fu0) {
      k0 = __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk0 * kvd));
      k1 = __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk1 * kvd));
      v0 = __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv0 * kvd));
      v1 = __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv1 * kvd));
    } else {
      k0 = (kb0 + g < k_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk0 * kvd)) : z8;
      k1 = (kb0 + 16u + g < k_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk1 * kvd)) : z8;
      v0 = (kb0 + 2u * g < k_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv0 * kvd)) : z8;
      v1 = (kb0 + 2u * g + 1u < k_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv1 * kvd)) : z8;
    }
  }
  for (u32 kb = kb0; kb < kb1; kb += 32u) {
    const int full_unmasked = (kb >= k_lo_all) && (causal ? (kb + 31u <= pos) : (kb + 31u < k_hi));
    *(LDSP h8 *)(dfw_ko.k[g] + 8u * c8) = k0;
    *(LDSP h8 *)(dfw_ko.k[16u + g] + 8u * c8) = k1;
    LDSP f16 *vg0 = dfw_vt[2u * c8] + 2u * g;
    LDSP f16 *vg1 = dfw_vt[2u * c8 + 1u] + 2u * g;
    *(LDSP dfwf_h2 *)(vg0 + 0u) = (dfwf_h2){v0[0], v1[0]};
    *(LDSP dfwf_h2 *)(vg0 + 32u) = (dfwf_h2){v0[1], v1[1]};
    *(LDSP dfwf_h2 *)(vg0 + 64u) = (dfwf_h2){v0[2], v1[2]};
    *(LDSP dfwf_h2 *)(vg0 + 96u) = (dfwf_h2){v0[3], v1[3]};
    *(LDSP dfwf_h2 *)(vg1 + 0u) = (dfwf_h2){v0[4], v1[4]};
    *(LDSP dfwf_h2 *)(vg1 + 32u) = (dfwf_h2){v0[5], v1[5]};
    *(LDSP dfwf_h2 *)(vg1 + 64u) = (dfwf_h2){v0[6], v1[6]};
    *(LDSP dfwf_h2 *)(vg1 + 96u) = (dfwf_h2){v0[7], v1[7]};
    if (fast_ring) {
      r_kb += 32u;
      if (r_kb >= ring) r_kb -= ring;
    }
    lbarrier();
    if (kb + 32u < kb1) { /* register-prefetch next tile: loads in flight during WMMA below */
      const u32 kn = kb + 32u;
      const int full_next = (kn >= k_lo_all) && (causal ? (kn + 31u <= pos) : (kn + 31u < k_hi));
      u32 rk0, rk1, rv0, rv1;
      if (fast_ring) {
        rk0 = r_kb + g;       if (rk0 >= ring) rk0 -= ring;
        rk1 = rk0 + 16u;      if (rk1 >= ring) rk1 -= ring;
        rv0 = r_kb + 2u * g;  if (rv0 >= ring) rv0 -= ring;
        rv1 = rv0 + 1u;       if (rv1 >= ring) rv1 -= ring;
      } else {
        rk0 = (kn + g) % ring;
        rk1 = (kn + 16u + g) % ring;
        rv0 = (kn + 2u * g) % ring;
        rv1 = (kn + 2u * g + 1u) % ring;
      }
      if (full_next) {
        k0 = __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk0 * kvd));
        k1 = __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk1 * kvd));
        v0 = __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv0 * kvd));
        v1 = __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv1 * kvd));
      } else {
        k0 = (kn + g < k_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk0 * kvd)) : z8;
        k1 = (kn + 16u + g < k_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk1 * kvd)) : z8;
        v0 = (kn + 2u * g < k_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv0 * kvd)) : z8;
        v1 = (kn + 2u * g + 1u < k_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv1 * kvd)) : z8;
      }
    }

    if (on) {
      u32 ti2 = t_id;
      __asm__ volatile("" : "+v"(ti2));
      const u32 w_k = ti2 >> 5, hl_k = (ti2 & 31u) >> 4, rl_k = ti2 & 15u;
      v8f s0 = zero, s1 = zero;
#pragma unroll
      for (u32 ks = 0; ks < 8u; ks++) {
        iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
        __asm__ volatile("" : "+v"(q4));
        const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, dfw_ld(dfw_ko.k[rl_k] + 16u * ks), s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, dfw_ld(dfw_ko.k[16u + rl_k] + 16u * ks), s1);
      }

      if (!full_unmasked) {
        const u32 key0 = kb + rl_k, key1 = key0 + 16u;
        const int v0_0 = (j0 < T) && (key0 >= lo0) && (key0 < hi0);
        const int v1_0 = (j1 < T) && (key0 >= lo1) && (key0 < hi1);
        const int v0_1 = (j0 < T) && (key1 >= lo0) && (key1 < hi0);
        const int v1_1 = (j1 < T) && (key1 >= lo1) && (key1 < hi1);
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          if (!(v < 4u ? v0_0 : v1_0)) s0[v] = -__builtin_inff();
          if (!(v < 4u ? v0_1 : v1_1)) s1[v] = -__builtin_inff();
        }
      }

#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 row = 2u * v + hl_k;
        const float sv0 = s0[v], sv1 = s1[v];
        const float rm = dfw_h16_max(__builtin_fmaxf(sv0, sv1));
        const float m_old = mv[v];
        const float mn = __builtin_fmaxf(m_old, rm);
        const int valid = mn != -__builtin_inff();
        const float mz = valid ? mn : 0.0f;
        if (__builtin_amdgcn_ballot_w32(mn != m_old)) {
          const float cf = (valid && m_old != -__builtin_inff()) ? dfw_exp2f(m_old - mz) : 0.0f;
          lsv[v] *= cf;
          mv[v] = mn;
#pragma unroll
          for (u32 nt = 0; nt < 8u; nt++) o[nt][v] *= cf;
        }
        const float p0 = (valid && sv0 != -__builtin_inff()) ? dfw_exp2f(sv0 - mz) : 0.0f;
        const float p1 = (valid && sv1 != -__builtin_inff()) ? dfw_exp2f(sv1 - mz) : 0.0f;
        lsv[v] += p0 + p1;
        dfw_p[w_k][row][rl_k] = (f16)p0;
        dfw_p[w_k][row][16u + rl_k] = (f16)p1;
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");

      const u32 vg_off = rl_k >> 2, vs_off = (rl_k & 3u) * 32u;
      {
        const iwc_h16 pa0 = dfw_ld(dfw_p[w_k][rl_k]);
#pragma unroll
        for (u32 nt = 0; nt < 8u; nt++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, dfw_ld(dfw_vt[4u * nt + vg_off] + vs_off), o[nt]);
        }
      }
      {
        const iwc_h16 pa1 = dfw_ld(dfw_p[w_k][rl_k] + 16u);
#pragma unroll
        for (u32 nt = 0; nt < 8u; nt++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, dfw_ld(dfw_vt[4u * nt + vg_off] + vs_off + 16u), o[nt]);
        }
      }
    }
    lbarrier();
  }

  const unsigned long pst = (unsigned long)nh * ns_df * DFW_PSZ;
  if (on) {
    const u32 l = t_id & 31u, hl = l >> 4, rl = l & 15u;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const float ls_tot = dfw_h16_sum(lsv[v]);
      const u32 r = 2u * v + hl;
      const u32 pi = 16u * w + r;
      if (pi < npair) {
        const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
        G float *pp = part + (unsigned long)j * pst + ((unsigned long)h * ns_df + sg) * DFW_PSZ;
        if (rl == 0u) pp[0] = mv[v], pp[1] = ls_tot;
#pragma unroll
        for (u32 nt = 0; nt < 8u; nt++) pp[4u + 16u * nt + rl] = o[nt][v];
      }
    }
  }
}
#endif /* __GFX11__ && !IE_MEGA */
