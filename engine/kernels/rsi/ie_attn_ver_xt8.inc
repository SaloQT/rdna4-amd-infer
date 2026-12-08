/* 2x-Occupancy Split-Dim + Pipelined KV + Parallel-Merge FP16 Verify Attention for T=2..8 (gfx1151):
 * Replaces ie_attn_ver_f16 (247 VGPRs, 1 WG/CU, 20 WGs, 0 KV prefetch, 2-WG serial av_msum+al_final)
 * and ie_attn_ver_f16_dsa with one unified low-VGPR architecture:
 *   1. Split-dim wave pairing (qt = w & 3, dh = w >> 2):
 *      - Wave qt (dh=0) holds qa[0..7] + o[0..7] (dims 0..127); wave qt+4 (dh=1) holds qa[8..15] + o[8..15] (128..255).
 *      - Cuts VGPRs from 247 -> <=184 (2 WGs/CU = 80 concurrent WGs on 40 CUs, 0 spills!)
 *        and activates 2x more WMMA waves at T=2..8.
 *   2. Register software-pipelined NT KV loads (next tile k0/k1/v0/v1 prefetched behind Q@K + softmax + P@V WMMAs
 *      across LDS-only asm barriers without LLVM-injected s_waitcnt vmcnt(0)), in BOTH dense & DSA kernels.
 *   3. Co-resident self-resetting parallel merge across ALL ns_ver WGs (40-80 WGs across all 40 CUs!):
 *      - Every wave w = 0..7 handles one 32-element Q8 block directly (zero ob[8][256] LDS transpose!),
 *        4x-pipelined split accumulation, 0 IEEE v_div_scale_f32 divisions, coalesced u32 Q8 pack4 stores.
 */
#if defined(__GFX11__) && !defined(IE_MEGA) && !defined(IE_KV_QUANT)

typedef union {
  struct {
    f16 k[16][264];       /* 8,448 B: 16 keys x 256 dims (16B-aligned stride 264) */
    f16 vt[32][136];      /* 8,704 B: 32 dim-groups x (8 dims * 16 keys + 8 pad) */
    union {
      f16 p[16][24];      /*   768 B: softmax weights for qt */
      float hi[8][32];    /* 1,024 B: dh=1 partial Q@K score for qt */
    } sp[4];              /* 4,096 B: strictly disjoint per qt in 0..3 */
    float cf[4][16];      /*   256 B: rescale factor cf[qt][2*v + hl] */
    u32 resc_mask[4];     /*    16 B: 8-bit rescale bitmask per qt */
    u32 dsa_mask[4];      /*    16 B: 4 union block masks for DSA mode */
  } kv; /* 21,536 B exact (<= 21,845 B -> 3 WGs/CU LDS limit!) */
  struct {
    float m[64];          /*   256 B */
    float l[64];          /*   256 B */
  } mg;
} av8_lds_t;
static LDS av8_lds_t av8_u __attribute__((aligned(16)));

/* LDS-only barrier without LLVM auto-inserting s_waitcnt vmcnt(0) so prefetched global KV loads stay in flight. */
static inline __attribute__((always_inline)) void av8_lbarrier(void) {
  __asm__ volatile(IE_ASM_WAIT_DS "\n\ts_barrier" ::: "memory");
}

/* Shared co-resident parallel split-K merge + 0-div zero-transpose al_final across all ns_ver WGs of head kh. */
static inline __attribute__((always_inline)) void
av8_parallel_merge(const G float *part, G float *out, G u8 *oq, const G float *gate,
                   u32 kh, u32 sg, u32 w, u32 t_id, u32 n_head, u32 n_kv, u32 npair, u32 ns_ver,
                   G u32 *count, u32 gstride, u32 ost, u32 oqst, u32 gst, unsigned long pst) {
  if (ns_ver > 1u) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    barrier();
    if (t_id == 0u) {
      __scoped_atomic_fetch_add(&count[kh], 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      while (__scoped_atomic_load_n(&count[kh], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < ns_ver)
        __builtin_amdgcn_s_sleep(1);
      if (__scoped_atomic_fetch_add(&count[n_kv + kh], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == ns_ver - 1u) {
        __scoped_atomic_store_n(&count[kh], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __scoped_atomic_store_n(&count[n_kv + kh], 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
      }
    }
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  } else {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
  }

  const u32 l = t_id & 31u;
  const u32 col = 32u * w + l;
  const u32 nbq = n_head * 8u;
#pragma clang loop unroll(disable)
  for (u32 pi = sg; pi < npair; pi += ns_ver) {
    const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
    const G float *pb = part + (unsigned long)j * pst + (unsigned long)h * ns_ver * AL_PSZ;
    if (w == 0u) {
      for (u32 k = l; k < ns_ver; k += 32u) {
        const G float *pk = pb + (unsigned long)k * AL_PSZ;
        av8_u.mg.m[k] = pk[0];
        av8_u.mg.l[k] = pk[1];
      }
    }
    lbarrier();

    float M = -__builtin_inff();
#pragma clang loop unroll(disable)
    for (u32 k = 0u; k < ns_ver; k++) {
      if (av8_u.mg.l[k] > 0.0f) M = __builtin_fmaxf(M, av8_u.mg.m[k]);
    }
    float L = 0.0f, acc = 0.0f;
    const G float *pcol = pb + 4u + col;
    u32 k = 0u;
    /* 4x-pipelined split loads: 4 global_load_b32 in flight per iteration instead of 1! */
#pragma clang loop unroll(disable)
    for (; k + 3u < ns_ver; k += 4u) {
      const float v0 = pcol[(unsigned long)(k + 0u) * AL_PSZ];
      const float v1 = pcol[(unsigned long)(k + 1u) * AL_PSZ];
      const float v2 = pcol[(unsigned long)(k + 2u) * AL_PSZ];
      const float v3 = pcol[(unsigned long)(k + 3u) * AL_PSZ];
      const float l0 = av8_u.mg.l[k + 0u], l1 = av8_u.mg.l[k + 1u];
      const float l2 = av8_u.mg.l[k + 2u], l3 = av8_u.mg.l[k + 3u];
      const float w0 = l0 > 0.0f ? av_exp2f(av8_u.mg.m[k + 0u] - M) : 0.0f;
      const float w1 = l1 > 0.0f ? av_exp2f(av8_u.mg.m[k + 1u] - M) : 0.0f;
      const float w2 = l2 > 0.0f ? av_exp2f(av8_u.mg.m[k + 2u] - M) : 0.0f;
      const float w3 = l3 > 0.0f ? av_exp2f(av8_u.mg.m[k + 3u] - M) : 0.0f;
      L = __builtin_fmaf(l0, w0, L);
      L = __builtin_fmaf(l1, w1, L);
      L = __builtin_fmaf(l2, w2, L);
      L = __builtin_fmaf(l3, w3, L);
      acc = __builtin_fmaf(v0, w0, acc);
      acc = __builtin_fmaf(v1, w1, acc);
      acc = __builtin_fmaf(v2, w2, acc);
      acc = __builtin_fmaf(v3, w3, acc);
    }
#pragma clang loop unroll(disable)
    for (; k < ns_ver; k++) {
      const float lk = av8_u.mg.l[k];
      if (lk > 0.0f) {
        const float wt = av_exp2f(av8_u.mg.m[k] - M);
        L = __builtin_fmaf(lk, wt, L);
        acc = __builtin_fmaf(pcol[(unsigned long)k * AL_PSZ], wt, acc);
      }
    }
    float o_val = L > 0.0f ? (acc * hcsh_rcp_nr(L)) : 0.0f;
    if (gate) {
      const G float *gxh = (const G float *)((const G u8 *)gate + (unsigned long)j * gst) + (unsigned long)h * gstride;
      o_val = o_val * hcsh_fast_sigmoid(gxh[col]);
    }
    if (out) {
      G float *ox = (G float *)((G u8 *)out + (unsigned long)j * ost) + (unsigned long)h * 256ul;
      ox[col] = o_val;
    }
    if (oq) {
      G u8 *oqx = oq + (unsigned long)j * oqst;
      const float amax = wave_max_pos(__builtin_fabsf(o_val));
      const float d = amax * (1.0f / 127.0f);
      const float inv_d = amax != 0.0f ? (127.0f * hcsh_rcp_nr(amax)) : 0.0f;
      int qi = (int)__builtin_rintf(o_val * inv_d);
      qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
      const u32 pack4 = hcsh_pack4_i8(qi);
      const u32 blk = h * 8u + w;
      if ((l & 3u) == 0u) *(G u32 *)(oqx + (unsigned long)blk * 32ul + l) = pack4;
      const u32 s = wave_tree_u((u32)qi);
      if (l == 0u) {
        ((G float *)(oqx + (unsigned long)nbq * 32ul))[blk] = d;
        ((G u32 *)(oqx + (unsigned long)nbq * 36ul))[blk] = s;
      }
    }
    if (pi + ns_ver < npair) lbarrier();
  }
}

KERNEL ie_attn_ver_f16_xt8(const G float *q, const G kvt *kc, const G kvt *vc, G float *part, G float *out,
                           u32 pos, u32 n_head, u32 n_kv, u32 T, u32 ns_ver, u32 npg_v,
                           G u32 *count, G u8 *oq, const G float *gate, u32 gstride,
                           u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride, const G u8 *tr) {
  (void)npg_v;
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / n_kv);
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 qt = __builtin_amdgcn_readfirstlane(w & 3u);
  const u32 dh = __builtin_amdgcn_readfirstlane(w >> 2);
  const u32 npair = __builtin_amdgcn_readfirstlane(8u * T);
  const int on = 16u * qt < npair;
  const u32 kend = __builtin_amdgcn_readfirstlane(pos + (tr ? (u32)tr[368] : T));
  const u32 ntiles = (kend + 15u) >> 4;
  /* Balanced remainder split across ns_ver WGs (eliminates tail-WG idle skew!) */
  const u32 base_t = ntiles / ns_ver, rem_t = ntiles % ns_ver;
  const u32 t0_s = sg * base_t + (sg < rem_t ? sg : rem_t);
  const u32 t1_s = t0_s + base_t + (sg < rem_t ? 1u : 0u);
  const u32 k0 = __builtin_amdgcn_readfirstlane(t0_s * 16u);
  const u32 k1_raw = __builtin_amdgcn_readfirstlane(t1_s * 16u);
  const u32 k1 = __builtin_amdgcn_readfirstlane(k1_raw < kend ? k1_raw : kend);

  const u32 j0 = 2u * qt, j1 = j0 + 1u;
  const u32 anc0 = (tr && j0 < T) ? ((u32)tr[336u + 2u * j0] | ((u32)tr[337u + 2u * j0] << 8) | 1u) : 0u;
  const u32 anc1 = (tr && j1 < T) ? ((u32)tr[336u + 2u * j1] | ((u32)tr[337u + 2u * j1] << 8) | 1u) : 0u;

  /* Load half of scaled Q (128 dims = 8x h8 = 32 VGPRs/wave): dh=0 -> dims 0..127, dh=1 -> dims 128..255 */
  const float scale = 0.09016844005556021f; /* log2(e) / sqrt(256) */
  h8 qa[8];
  if (on) {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 pi = 16u * qt + rl0;
    if (pi < npair) {
      const u32 jq = pi >> 3, hq = kh * 8u + (pi & 7u);
      const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)jq * qst) +
                                             (unsigned long)hq * 256ul) + dh * 32u;
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        const f32x4 x0 = qr4[ks * 4u + hl0 * 2u] * scale;
        const f32x4 x1 = qr4[ks * 4u + hl0 * 2u + 1u] * scale;
        qa[ks] = (h8){(f16)x0[0], (f16)x0[1], (f16)x0[2], (f16)x0[3], (f16)x1[0], (f16)x1[1], (f16)x1[2], (f16)x1[3]};
      }
    } else {
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8)(0.0f);
    }
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
  float mv[8], lsv[8];
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) mv[v] = -__builtin_inff(), lsv[v] = 0.0f;

  const unsigned long kvd = (unsigned long)n_kv * 256ul;
  const unsigned long kh_off = (unsigned long)kh * 256ul;

  if (k0 < k1) {
    u32 ti = t_id;
    __asm__ volatile("" : "+v"(ti));
    const u32 lr0 = ti >> 5, lc8 = ti & 31u;
    const G kvt *kc_base = kc + kh_off + 8u * lc8;
    const G kvt *vc_base = vc + kh_off + 8u * lc8;
    u32x4 k0v, k1v, v0u, v1u;

    /* Prologue: prefetch first tile k0 */
    {
      const int fu0 = (k0 + 15u < pos) && (k0 + 15u < kend);
      const u32 p0 = k0 + 2u * lr0, p1 = p0 + 1u;
      const unsigned long off0 = (unsigned long)p0 * kvd;
      const G kvt *kc0 = kc_base + off0, *vc0 = vc_base + off0;
      if (fu0) {
        k0v = __builtin_nontemporal_load((const G u32x4 *)kc0);
        k1v = __builtin_nontemporal_load((const G u32x4 *)(kc0 + kvd));
        v0u = __builtin_nontemporal_load((const G u32x4 *)vc0);
        v1u = __builtin_nontemporal_load((const G u32x4 *)(vc0 + kvd));
      } else {
        k0v = p0 < kend ? __builtin_nontemporal_load((const G u32x4 *)kc0) : (u32x4)(0u);
        k1v = p1 < kend ? __builtin_nontemporal_load((const G u32x4 *)(kc0 + kvd)) : (u32x4)(0u);
        v0u = p0 < kend ? __builtin_nontemporal_load((const G u32x4 *)vc0) : (u32x4)(0u);
        v1u = p1 < kend ? __builtin_nontemporal_load((const G u32x4 *)(vc0 + kvd)) : (u32x4)(0u);
      }
    }

    for (u32 kb = k0; kb < k1; kb += 16u) {
      const int full_unmasked = (kb + 15u < pos) && (kb + 15u < kend);
      *(LDSP u32x4 *)(av8_u.kv.k[2u * lr0] + 8u * lc8) = k0v;
      *(LDSP u32x4 *)(av8_u.kv.k[2u * lr0 + 1u] + 8u * lc8) = k1v;
      {
        const h8 v0h = __builtin_bit_cast(h8, v0u);
        const h8 v1h = __builtin_bit_cast(h8, v1u);
        LDSP f16 *vgrp = av8_u.kv.vt[lc8] + 2u * lr0;
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
          *(LDSP av_h2 *)(vgrp + 16u * e) = (av_h2){v0h[e], v1h[e]};
        }
      }
      av8_lbarrier();

      /* Register-prefetch next KV tile so DRAM fetch overlaps Q@K + softmax + P@V WMMAs! */
      if (kb + 16u < k1) {
        const u32 kn = kb + 16u;
        const int fun = (kn + 15u < pos) && (kn + 15u < kend);
        const u32 p0 = kn + 2u * lr0, p1 = p0 + 1u;
        const unsigned long off0 = (unsigned long)p0 * kvd;
        const G kvt *kc0 = kc_base + off0, *vc0 = vc_base + off0;
        if (fun) {
          k0v = __builtin_nontemporal_load((const G u32x4 *)kc0);
          k1v = __builtin_nontemporal_load((const G u32x4 *)(kc0 + kvd));
          v0u = __builtin_nontemporal_load((const G u32x4 *)vc0);
          v1u = __builtin_nontemporal_load((const G u32x4 *)(vc0 + kvd));
        } else {
          k0v = p0 < kend ? __builtin_nontemporal_load((const G u32x4 *)kc0) : (u32x4)(0u);
          k1v = p1 < kend ? __builtin_nontemporal_load((const G u32x4 *)(kc0 + kvd)) : (u32x4)(0u);
          v0u = p0 < kend ? __builtin_nontemporal_load((const G u32x4 *)vc0) : (u32x4)(0u);
          v1u = p1 < kend ? __builtin_nontemporal_load((const G u32x4 *)(vc0 + kvd)) : (u32x4)(0u);
        }
      }

      /* 1. Split-dim Q@K^T: 8 WMMAs in dh=0 (dims 0..127) and 8 WMMAs in dh=1 (dims 128..255) */
      v8f s = zero;
      const u32 l_k = t_id & 31u, hl_k = l_k >> 4, rl_k = l_k & 15u;
      if (on) {
        const u32 ks_off = dh * 128u;
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
          iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
          __asm__ volatile("" : "+v"(q4));
          const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
          s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, av11_ld(av8_u.kv.k[rl_k] + ks_off + 16u * ks), s);
          __asm__ volatile("" : "+v"(s));
        }
        if (dh == 1u) {
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) av8_u.kv.sp[qt].hi[v][l_k] = s[v];
        }
      }
      av8_lbarrier();

      /* 2. dh=0 sums s_lo + s_hi, runs online softmax, writes av_p[qt] + cf[qt] + resc_mask[qt] */
      if (on && dh == 0u) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) s[v] += av8_u.kv.sp[qt].hi[v][l_k];
        __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");

        if (!full_unmasked) {
          const u32 key = kb + rl_k;
          const int vis0 = (j0 < T) && (key < kend) &&
                           (tr ? (key < pos || (((anc0 >> (key - pos)) & 1u) != 0u)) : (key <= pos + j0));
          const int vis1 = (j1 < T) && (key < kend) &&
                           (tr ? (key < pos || (((anc1 >> (key - pos)) & 1u) != 0u)) : (key <= pos + j1));
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) {
            if (!(v < 4u ? vis0 : vis1)) s[v] = -__builtin_inff();
          }
        }

        u32 rmask = 0u;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 row = 2u * v + hl_k;
          const float sv = s[v];
          const float rm = av_h16_max(sv);
          const float m_old = mv[v];
          const float mn = __builtin_fmaxf(m_old, rm);
          const int valid = mn != -__builtin_inff();
          const float mz = valid ? mn : 0.0f;
          if (__builtin_amdgcn_ballot_w32(mn != m_old)) {
            rmask |= (1u << v);
            const float cf = (valid && m_old != -__builtin_inff()) ? av_exp2f(m_old - mz) : 0.0f;
            if (rl_k == 0u) av8_u.kv.cf[qt][row] = cf;
            lsv[v] *= cf;
            mv[v] = mn;
#pragma unroll
            for (u32 nt = 0u; nt < 8u; nt++) {
              o[nt][v] *= cf;
              __asm__ volatile("" : "+v"(o[nt]));
            }
          }
          const float pv = (valid && sv != -__builtin_inff()) ? av_exp2f(sv - mz) : 0.0f;
          lsv[v] += pv;
          av8_u.kv.sp[qt].p[row][rl_k] = (f16)pv;
          __asm__ volatile("" : "+v"(s));
        }
        if (l_k == 0u) av8_u.kv.resc_mask[qt] = rmask;
      }
      av8_lbarrier();

      /* 3. Both dh=0 and dh=1 rescale (dh=1 only if rmask != 0) and run 8 P@V WMMAs in parallel! */
      if (on) {
        if (dh == 1u) {
          const u32 rmask = av8_u.kv.resc_mask[qt];
          if (rmask) {
#pragma unroll
            for (u32 v = 0u; v < 8u; v++) {
              if (rmask & (1u << v)) {
                const float cf = av8_u.kv.cf[qt][2u * v + hl_k];
#pragma unroll
                for (u32 nt = 0u; nt < 8u; nt++) {
                  o[nt][v] *= cf;
                  __asm__ volatile("" : "+v"(o[nt]));
                }
              }
            }
          }
        }
        const iwc_h16 pa = av11_ld(av8_u.kv.sp[qt].p[rl_k]);
        const u32 vg_off = rl_k >> 3, vs_off = (rl_k & 7u) * 16u;
        const u32 nt_base = dh * 16u;
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, av11_ld(av8_u.kv.vt[nt_base + 2u * nt + vg_off] + vs_off), o[nt]);
          __asm__ volatile("" : "+v"(o[nt]));
        }
      }
      av8_lbarrier();
    }
  }

  /* Store split partials into part: dh=0 writes M, L, dims 0..127; dh=1 writes dims 128..255 in parallel! */
  const unsigned long pst = pstride;
  if (on) {
    const u32 l = t_id & 31u, hl = l >> 4, rl = l & 15u;
    const u32 d_off = dh * 128u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const float ls_tot = (dh == 0u) ? av_h16_sum(lsv[v]) : 0.0f;
      const u32 r = 2u * v + hl;
      const u32 pi = 16u * qt + r;
      if (pi < npair) {
        const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
        G float *pp = part + (unsigned long)j * pst + ((unsigned long)h * ns_ver + sg) * AL_PSZ;
        if (dh == 0u && rl == 0u) pp[0] = mv[v], pp[1] = ls_tot;
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) pp[4u + d_off + 16u * nt + rl] = o[nt][v];
      }
    }
  }

  av8_parallel_merge(part, out, oq, gate, kh, sg, w, t_id, n_head, n_kv, npair, ns_ver,
                     count, gstride, ost, oqst, gst, pst);
}

/* Matching 2x-Occupancy Split-Dim + Pipelined NT KV + Parallel-Merge Auto-QSA Sparse FP16 Verify Kernel for T=2..8! */
KERNEL ie_attn_ver_f16_dsa_xt8(const G float *q, const G kvt *kc, const G kvt *vc,
                               const G u32 *u_blk, const G u16 *u_mask, const G u32 *u_cnt,
                               G float *part, G float *out,
                               u32 pos, u32 n_head, u32 n_kv, u32 T, u32 ns_ver,
                               G u32 *count, G u8 *oq, const G float *gate, u32 gstride,
                               u32 qst, u32 ost, u32 oqst, u32 gst, u32 pstride, const G u8 *tr) {
  const u32 n_u = __builtin_amdgcn_readfirstlane(u_cnt[0]);
  if (n_u > QSA_UNION_CAP) return;

  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % n_kv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / n_kv);
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 qt = __builtin_amdgcn_readfirstlane(w & 3u);
  const u32 dh = __builtin_amdgcn_readfirstlane(w >> 2);
  const u32 npair = __builtin_amdgcn_readfirstlane(8u * T);
  const int on = 16u * qt < npair;

  const u32 kend = __builtin_amdgcn_readfirstlane(pos + (tr ? (u32)tr[368] : T));
  const u32 tail_min = __builtin_amdgcn_readfirstlane(4u * (pos >> 2));
  const u32 n_utiles = __builtin_amdgcn_readfirstlane((n_u + 3u) >> 2);
  const u32 n_ttiles = __builtin_amdgcn_readfirstlane(kend > tail_min ? ((kend - tail_min + 15u) >> 4) : 0u);
  const u32 total_tiles = __builtin_amdgcn_readfirstlane(n_utiles + n_ttiles);
  const u32 base_t = total_tiles / ns_ver, rem_t = total_tiles % ns_ver;
  const u32 t0_wg = __builtin_amdgcn_readfirstlane(sg * base_t + (sg < rem_t ? sg : rem_t));
  const u32 t1_wg = __builtin_amdgcn_readfirstlane(t0_wg + base_t + (sg < rem_t ? 1u : 0u));

  const u32 j0 = __builtin_amdgcn_readfirstlane(2u * qt);
  const u32 j1 = __builtin_amdgcn_readfirstlane(j0 + 1u);
  const u32 anc0 = __builtin_amdgcn_readfirstlane((tr && j0 < T) ? ((u32)tr[336u + 2u * j0] | ((u32)tr[337u + 2u * j0] << 8) | 1u) : 0u);
  const u32 anc1 = __builtin_amdgcn_readfirstlane((tr && j1 < T) ? ((u32)tr[336u + 2u * j1] | ((u32)tr[337u + 2u * j1] << 8) | 1u) : 0u);
  const u32 tail_j0 = __builtin_amdgcn_readfirstlane(4u * (tr ? (pos >> 2) : ((pos + j0 + 1u) >> 2)));
  const u32 tail_j1 = __builtin_amdgcn_readfirstlane(4u * (tr ? (pos >> 2) : ((pos + j1 + 1u) >> 2)));

  const float scale = 0.09016844005556021f;
  h8 qa[8];
  if (on) {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 pi = 16u * qt + rl0;
    if (pi < npair) {
      const u32 jq = pi >> 3, hq = kh * 8u + (pi & 7u);
      const G f32x4 *qr4 = (const G f32x4 *)((const G float *)((const G u8 *)q + (unsigned long)jq * qst) +
                                             (unsigned long)hq * 256ul) + dh * 32u;
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        const f32x4 x0 = qr4[ks * 4u + hl0 * 2u] * scale;
        const f32x4 x1 = qr4[ks * 4u + hl0 * 2u + 1u] * scale;
        qa[ks] = (h8){(f16)x0[0], (f16)x0[1], (f16)x0[2], (f16)x0[3], (f16)x1[0], (f16)x1[1], (f16)x1[2], (f16)x1[3]};
      }
    } else {
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) qa[ks] = (h8)(0.0f);
    }
  }

  v8f o[8];
  const v8f zero = (v8f)(0.0f);
  float mv[8], lsv[8];
#pragma unroll
  for (u32 nt = 0u; nt < 8u; nt++) o[nt] = zero;
#pragma unroll
  for (u32 v = 0u; v < 8u; v++) mv[v] = -__builtin_inff(), lsv[v] = 0.0f;

  const unsigned long kvd = (unsigned long)n_kv * 256ul;
  const unsigned long kh_off = (unsigned long)kh * 256ul;

  if (t0_wg < t1_wg) {
    u32 ti = t_id;
    __asm__ volatile("" : "+v"(ti));
    const u32 lr0 = ti >> 5, lc8 = ti & 31u;
    const G kvt *kc_base = kc + kh_off + 8u * lc8;
    const G kvt *vc_base = vc + kh_off + 8u * lc8;
    u32x4 k0v, k1v, v0u, v1u;
    u32 mk_reg = 0u;

    /* Prologue: prefetch first DSA tile t0_wg */
    {
      const int is_t0 = __builtin_amdgcn_readfirstlane(t0_wg >= n_utiles ? 1 : 0);
      u32 p0 = 0u;
      int v0 = 0, v1 = 0;
      if (!is_t0) {
        const u32 ub_base = t0_wg * 4u;
        if (t_id < 4u) mk_reg = (ub_base + t_id < n_u) ? (u32)u_mask[ub_base + t_id] : 0u;
        const u32 ub = ub_base + (lr0 >> 1);
        v0 = (ub < n_u);
        v1 = v0;
        if (v0) p0 = 4u * u_blk[ub] + (lr0 & 1u) * 2u;
      } else {
        const u32 kb_t = __builtin_amdgcn_readfirstlane(tail_min + 16u * (t0_wg - n_utiles));
        p0 = kb_t + 2u * lr0;
        v0 = (p0 < kend);
        v1 = (p0 + 1u < kend);
      }
      const unsigned long off0 = (unsigned long)p0 * kvd;
      const G kvt *kc0 = kc_base + off0, *vc0 = vc_base + off0;
      k0v = v0 ? __builtin_nontemporal_load((const G u32x4 *)kc0) : (u32x4)(0u);
      k1v = v1 ? __builtin_nontemporal_load((const G u32x4 *)(kc0 + kvd)) : (u32x4)(0u);
      v0u = v0 ? __builtin_nontemporal_load((const G u32x4 *)vc0) : (u32x4)(0u);
      v1u = v1 ? __builtin_nontemporal_load((const G u32x4 *)(vc0 + kvd)) : (u32x4)(0u);
    }

    for (u32 ti_idx = t0_wg; ti_idx < t1_wg; ti_idx++) {
      const int is_tail = __builtin_amdgcn_readfirstlane(ti_idx >= n_utiles ? 1 : 0);
      if (!is_tail && t_id < 4u) av8_u.kv.dsa_mask[t_id] = mk_reg;
      *(LDSP u32x4 *)(av8_u.kv.k[2u * lr0] + 8u * lc8) = k0v;
      *(LDSP u32x4 *)(av8_u.kv.k[2u * lr0 + 1u] + 8u * lc8) = k1v;
      {
        const h8 v0h = __builtin_bit_cast(h8, v0u);
        const h8 v1h = __builtin_bit_cast(h8, v1u);
        LDSP f16 *vgrp = av8_u.kv.vt[lc8] + 2u * lr0;
#pragma unroll
        for (u32 e = 0u; e < 8u; e++) {
          *(LDSP av_h2 *)(vgrp + 16u * e) = (av_h2){v0h[e], v1h[e]};
        }
      }
      av8_lbarrier();

      /* Register-prefetch next DSA tile behind Q@K + softmax + P@V WMMAs! */
      if (ti_idx + 1u < t1_wg) {
        const u32 tn = ti_idx + 1u;
        const int is_tn = __builtin_amdgcn_readfirstlane(tn >= n_utiles ? 1 : 0);
        u32 p0 = 0u;
        int v0 = 0, v1 = 0;
        if (!is_tn) {
          const u32 ub_base = tn * 4u;
          if (t_id < 4u) mk_reg = (ub_base + t_id < n_u) ? (u32)u_mask[ub_base + t_id] : 0u;
          const u32 ub = ub_base + (lr0 >> 1);
          v0 = (ub < n_u);
          v1 = v0;
          if (v0) p0 = 4u * u_blk[ub] + (lr0 & 1u) * 2u;
        } else {
          const u32 kb_t = __builtin_amdgcn_readfirstlane(tail_min + 16u * (tn - n_utiles));
          p0 = kb_t + 2u * lr0;
          v0 = (p0 < kend);
          v1 = (p0 + 1u < kend);
        }
        const unsigned long off0 = (unsigned long)p0 * kvd;
        const G kvt *kc0 = kc_base + off0, *vc0 = vc_base + off0;
        k0v = v0 ? __builtin_nontemporal_load((const G u32x4 *)kc0) : (u32x4)(0u);
        k1v = v1 ? __builtin_nontemporal_load((const G u32x4 *)(kc0 + kvd)) : (u32x4)(0u);
        v0u = v0 ? __builtin_nontemporal_load((const G u32x4 *)vc0) : (u32x4)(0u);
        v1u = v1 ? __builtin_nontemporal_load((const G u32x4 *)(vc0 + kvd)) : (u32x4)(0u);
      }

      v8f s = zero;
      const u32 l_k = t_id & 31u, hl_k = l_k >> 4, rl_k = l_k & 15u;
      if (on) {
        const u32 ks_off = dh * 128u;
#pragma unroll
        for (u32 ks = 0u; ks < 8u; ks++) {
          iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
          __asm__ volatile("" : "+v"(q4));
          const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
          s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, av11_ld(av8_u.kv.k[rl_k] + ks_off + 16u * ks), s);
          __asm__ volatile("" : "+v"(s));
        }
        if (dh == 1u) {
#pragma unroll
          for (u32 v = 0u; v < 8u; v++) av8_u.kv.sp[qt].hi[v][l_k] = s[v];
        }
      }
      av8_lbarrier();

      if (on && dh == 0u) {
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) s[v] += av8_u.kv.sp[qt].hi[v][l_k];
        __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");

        int vis0, vis1;
        if (!is_tail) {
          const u32 mk = av8_u.kv.dsa_mask[rl_k >> 2];
          vis0 = (j0 < T) && (((mk >> j0) & 1u) != 0u);
          vis1 = (j1 < T) && (((mk >> j1) & 1u) != 0u);
        } else {
          const u32 kb_t = __builtin_amdgcn_readfirstlane(tail_min + 16u * (ti_idx - n_utiles));
          const u32 key = kb_t + rl_k;
          vis0 = (j0 < T) && (key < kend) && (key >= tail_j0) &&
                 (tr ? (key < pos || (((anc0 >> (key - pos)) & 1u) != 0u)) : (key <= pos + j0));
          vis1 = (j1 < T) && (key < kend) && (key >= tail_j1) &&
                 (tr ? (key < pos || (((anc1 >> (key - pos)) & 1u) != 0u)) : (key <= pos + j1));
        }
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          if (!(v < 4u ? vis0 : vis1)) s[v] = -__builtin_inff();
        }

        u32 rmask = 0u;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          const u32 row = 2u * v + hl_k;
          const float sv = s[v];
          const float rm = av_h16_max(sv);
          const float m_old = mv[v];
          const float mn = __builtin_fmaxf(m_old, rm);
          const int valid = mn != -__builtin_inff();
          const float mz = valid ? mn : 0.0f;
          if (__builtin_amdgcn_ballot_w32(mn != m_old)) {
            rmask |= (1u << v);
            const float cf = (valid && m_old != -__builtin_inff()) ? av_exp2f(m_old - mz) : 0.0f;
            if (rl_k == 0u) av8_u.kv.cf[qt][row] = cf;
            lsv[v] *= cf;
            mv[v] = mn;
#pragma unroll
            for (u32 nt = 0u; nt < 8u; nt++) {
              o[nt][v] *= cf;
              __asm__ volatile("" : "+v"(o[nt]));
            }
          }
          const float pv = (valid && sv != -__builtin_inff()) ? av_exp2f(sv - mz) : 0.0f;
          lsv[v] += pv;
          av8_u.kv.sp[qt].p[row][rl_k] = (f16)pv;
          __asm__ volatile("" : "+v"(s));
        }
        if (l_k == 0u) av8_u.kv.resc_mask[qt] = rmask;
      }
      av8_lbarrier();

      if (on) {
        if (dh == 1u) {
          const u32 rmask = av8_u.kv.resc_mask[qt];
          if (rmask) {
#pragma unroll
            for (u32 v = 0u; v < 8u; v++) {
              if (rmask & (1u << v)) {
                const float cf = av8_u.kv.cf[qt][2u * v + hl_k];
#pragma unroll
                for (u32 nt = 0u; nt < 8u; nt++) {
                  o[nt][v] *= cf;
                  __asm__ volatile("" : "+v"(o[nt]));
                }
              }
            }
          }
        }
        const iwc_h16 pa = av11_ld(av8_u.kv.sp[qt].p[rl_k]);
        const u32 vg_off = rl_k >> 3, vs_off = (rl_k & 7u) * 16u;
        const u32 nt_base = dh * 16u;
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) {
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, av11_ld(av8_u.kv.vt[nt_base + 2u * nt + vg_off] + vs_off), o[nt]);
          __asm__ volatile("" : "+v"(o[nt]));
        }
      }
      av8_lbarrier();
    }
  }

  const unsigned long pst = pstride;
  if (on) {
    const u32 l = t_id & 31u, hl = l >> 4, rl = l & 15u;
    const u32 d_off = dh * 128u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const float ls_tot = (dh == 0u) ? av_h16_sum(lsv[v]) : 0.0f;
      const u32 r = 2u * v + hl;
      const u32 pi = 16u * qt + r;
      if (pi < npair) {
        const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
        G float *pp = part + (unsigned long)j * pst + ((unsigned long)h * ns_ver + sg) * AL_PSZ;
        if (dh == 0u && rl == 0u) pp[0] = mv[v], pp[1] = ls_tot;
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) pp[4u + d_off + 16u * nt + rl] = o[nt][v];
      }
    }
  }

  av8_parallel_merge(part, out, oq, gate, kh, sg, w, t_id, n_head, n_kv, npair, ns_ver,
                     count, gstride, ost, oqst, gst, pst);
}

#endif /* __GFX11__ && !IE_MEGA && !IE_KV_QUANT */
