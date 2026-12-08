/* Batched multi-branch isolated DFlash2 kernels (T = sum(br_len) <= 16, n_br in 2..4).
 *
 * Packing format for up to 16 tokens across arbitrary branch lengths:
 *   s0_pack:      nibble t = start token index s0 of token t's branch (0..15)
 *   s1m1_pack:    nibble t = inclusive end token index (s1 - 1) of token t's branch (0..15)
 *   br_head_mask: bit t == 1 iff t == s0 (first token of a branch; isolates 2-tap OP_DF_CONV)
 *
 * Each token t has local branch offset s = t - s0 and logical position p = pos + s.
 * K/V are written ONLY to per-branch scratch (kc_br/vc_br[t]), never mutating committed
 * dfk/dfv ring. Attention attends to committed ring [lo .. min(kv_end, pos) - 1] union
 * own-branch scratch [s0 .. (causal ? t : s1 - 1)].
 */

/* 1a. Branch-isolated OP_DF_CONV (unfused fallback). Grid ((n+255)/256, T), block 256. */
KERNEL ie_df_conv_br(const G float *a, G float *b, const G float *dyn, const G float *base, const G float *res,
                     u32 n, u32 which, u32 gs, u32 as, u32 bs, u32 ds, u32 rs, u32 br_head_mask) {
  const u32 c = wgid() * NT + tid(), t = tokid();
  if (c >= n) return;
  const u32 ng = n / gs;
  const u32 has_prev = ((br_head_mask >> t) & 1u) == 0u ? 1u : 0u;
  float acc = 0.0f;
  for (u32 o = 0u; o <= has_prev; o++) {
    const float x = a[(unsigned long)(t - o) * as + c];
    acc += base[(which * 2u + o) * n + c] * x;
    acc += dyn[(unsigned long)t * ds + (which * 2u + o) * ng + c / gs] * x;
  }
  b[(unsigned long)t * bs + c] = res ? res[(unsigned long)t * rs + c] + acc : acc;
}

/* 1b. Branch-isolated fused prepare conv (which=0) + Q8 quant. Grid ((n+1023)/1024, T), block 256. */
KERNEL ie_df_conv_q8_br(const G float *a, G float *b, G u8 *oq, const G float *dyn, const G float *base,
                        u32 n, u32 gs_shift, u32 as, u32 bs, u32 qstr, u32 ds, u32 br_head_mask) {
  const u32 c0 = (wgid() * NT + tid()) * 4u, t = tokid();
  if (c0 >= n) return;
  const u32 ng = n >> gs_shift, g_idx = c0 >> gs_shift;
  const G float *dt = dyn + (unsigned long)t * ds;
  const f32x4 x0 = *(const G f32x4 *)(a + (unsigned long)t * as + c0);
  const f32x4 b0 = *(const G f32x4 *)(base + c0);
  f32x4 acc = b0 * x0;
  acc += (f32x4)(dt[g_idx]) * x0;
  if (((br_head_mask >> t) & 1u) == 0u) {
    const f32x4 x1 = *(const G f32x4 *)(a + (unsigned long)(t - 1u) * as + c0);
    const f32x4 b1 = *(const G f32x4 *)(base + n + c0);
    acc += b1 * x1;
    acc += (f32x4)(dt[ng + g_idx]) * x1;
  }
  if (b) *(G f32x4 *)(b + (unsigned long)t * bs + c0) = acc;
  tp1_quant_f4_8lane(acc, c0 >> 5, oq + (unsigned long)t * qstr, n >> 5);
}

/* 1c. Branch-isolated fused finish conv (which=1) + res + RMSNorm + Q8 quant (dim == 2048). Grid (1, T), block 256. */
KERNEL ie_df_conv_rn_q8_br(const G float *a, G float *h2, const G float *dyn, const G float *base, const G float *res,
                           const G float *nw, G float *xn, G u8 *xq, u32 gs_shift, float eps,
                           u32 as, u32 hs, u32 ds, u32 rs, u32 xs, u32 qstr, u32 br_head_mask) {
  const u32 n = 2048u, nb = 64u, t = tokid(), t0 = tid(), w = t0 >> 5, l = lane(), c0 = t0 * 8u;
  const u32 ng = n >> gs_shift, g_idx = c0 >> gs_shift;
  const G float *dt = dyn + (unsigned long)t * ds + 2u * ng;
  const G float *at = a + (unsigned long)t * as + c0;
  const G float *bp0 = base + 2u * n + c0;
  const f32x4 x00 = *(const G f32x4 *)at, x01 = *(const G f32x4 *)(at + 4u);
  const f32x4 b00 = *(const G f32x4 *)bp0, b01 = *(const G f32x4 *)(bp0 + 4u);
  const float d0 = dt[g_idx];
  f32x4 acc0 = b00 * x00 + (f32x4)(d0) * x00;
  f32x4 acc1 = b01 * x01 + (f32x4)(d0) * x01;
  if (((br_head_mask >> t) & 1u) == 0u) {
    const G float *ap = a + (unsigned long)(t - 1u) * as + c0;
    const G float *bp1 = base + 3u * n + c0;
    const f32x4 x10 = *(const G f32x4 *)ap, x11 = *(const G f32x4 *)(ap + 4u);
    const f32x4 b10 = *(const G f32x4 *)bp1, b11 = *(const G f32x4 *)(bp1 + 4u);
    const float d1 = dt[ng + g_idx];
    acc0 += b10 * x10;
    acc0 += (f32x4)(d1) * x10;
    acc1 += b11 * x11;
    acc1 += (f32x4)(d1) * x11;
  }
  const G float *rp = res + (unsigned long)t * rs + c0;
  const f32x4 v0 = *(const G f32x4 *)rp + acc0;
  const f32x4 v1 = *(const G f32x4 *)(rp + 4u) + acc1;
  if (h2) {
    G float *hp = h2 + (unsigned long)t * hs + c0;
    *(G f32x4 *)hp = v0;
    *(G f32x4 *)(hp + 4u) = v1;
  }
  float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
           + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
  ss = tp3_wave_sum_all(ss);
  if (l == 0u) tp1_red[w] = ss;
  lbarrier();
  const float tot = ((tp1_red[0] + tp1_red[1]) + (tp1_red[2] + tp1_red[3]))
                  + ((tp1_red[4] + tp1_red[5]) + (tp1_red[6] + tp1_red[7]));
  const float r = tp1_rsqf_nr(tot * (1.0f / 2048.0f) + eps);
  const f32x4 y0 = (v0 * r) * (*(const G f32x4 *)(nw + c0));
  const f32x4 y1 = (v1 * r) * (*(const G f32x4 *)(nw + c0 + 4u));
  if (xn) {
    G float *xp = xn + (unsigned long)t * xs + c0;
    *(G f32x4 *)xp = y0;
    *(G f32x4 *)(xp + 4u) = y1;
  }
  tp1_quant_f4x2_4lane(y0, y1, t0 >> 2, xq + (unsigned long)t * qstr, nb);
}

/* 2a. Branch-isolated OP_DF_QKV (FP16 branch scratch, hd == 128). Grid ((nh+2*nkv+7)/8, T), block 256. */
KERNEL ie_df_qkv_br_f16(G float *x, u32 xs, const G float *qw, const G float *kw, G f16 *kc_br, G f16 *vc_br,
                        float log2_step, u32 nh, u32 nkv, u32 pos, float eps, u32 T, unsigned long s0_pack) {
  const u32 h = wgid() * 8u + (tid() >> 5);
  const u32 tok = tokid();
  if (tok >= T || h >= nh + 2u * nkv) return;
  const u32 l = lane();
  const u32 s0 = (u32)((s0_pack >> (4u * tok)) & 15ul);
  const u32 kvd = nkv * 128u, p = pos + (tok - s0);
  G float *xt = x + (unsigned long)tok * xs;
  if (h >= nh + nkv) {
    const u32 kh = h - nh - nkv;
    const G float *src = xt + (unsigned long)(nh * 128u + kvd + kh * 128u);
    const tp1_f2 v0 = *(const G tp1_f2 *)(src + 2u * l);
    const tp1_f2 v1 = *(const G tp1_f2 *)(src + 64u + 2u * l);
    G f16 *dst = vc_br + (unsigned long)tok * kvd + (unsigned long)kh * 128u;
    *(G dfwf_h2 *)(dst + 2u * l) = (dfwf_h2){(f16)v0.x, (f16)v0.y};
    *(G dfwf_h2 *)(dst + 64u + 2u * l) = (dfwf_h2){(f16)v1.x, (f16)v1.y};
    return;
  }
  G float *v = xt + (unsigned long)h * 128u;
  const tp1_f2 xv0 = *(const G tp1_f2 *)(v + 2u * l);
  const tp1_f2 xv1 = *(const G tp1_f2 *)(v + 64u + 2u * l);
  const float x00 = xv0.x, x01 = xv0.y, x10 = xv1.x, x11 = xv1.y;
  const G float *wt = h < nh ? qw : kw;
  const tp1_f2 wv0 = *(const G tp1_f2 *)(wt + 2u * l);
  const tp1_f2 wv1 = *(const G tp1_f2 *)(wt + 64u + 2u * l);
  float ss = x00 * x00 + x01 * x01 + x10 * x10 + x11 * x11;
  ss = tp3_wave_sum_all(ss);
  const float r = tp1_rsqf_nr(ss * (1.0f / 128.0f) + eps);
  const float y00 = (x00 * r) * wv0.x, y01 = (x01 * r) * wv0.y;
  const float y10 = (x10 * r) * wv1.x, y11 = (x11 * r) * wv1.y;
  const float pf = (float)p;
  const float inv0 = tp3_exp2f_hw((float)(2u * l) * log2_step);
  const float inv1 = tp3_exp2f_hw((float)(2u * l + 1u) * log2_step);
  const float th0 = pf * inv0;
  const float k0 = __builtin_rintf(th0 * 0.15915494309189535f);
  const float rev0 = (__builtin_fmaf(k0, -6.283203125f, th0) + k0 * 1.781782041366e-5f) * 0.15915494309189535f;
  const float th1 = pf * inv1;
  const float k1 = __builtin_rintf(th1 * 0.15915494309189535f);
  const float rev1 = (__builtin_fmaf(k1, -6.283203125f, th1) + k1 * 1.781782041366e-5f) * 0.15915494309189535f;
  float s0_r, c0_r, s1_r, c1_r;
  tp3_sincos_rev(rev0, &s0_r, &c0_r);
  tp3_sincos_rev(rev1, &s1_r, &c1_r);
  const tp1_f2 o0 = {y00 * c0_r - y10 * s0_r, y01 * c1_r - y11 * s1_r};
  const tp1_f2 o1 = {y10 * c0_r + y00 * s0_r, y11 * c1_r + y01 * s1_r};
  if (h < nh) {
    *(G tp1_f2 *)(v + 2u * l) = o0;
    *(G tp1_f2 *)(v + 64u + 2u * l) = o1;
  } else {
    G f16 *dst = kc_br + (unsigned long)tok * kvd + (unsigned long)(h - nh) * 128u;
    *(G dfwf_h2 *)(dst + 2u * l) = (dfwf_h2){(f16)o0.x, (f16)o0.y};
    *(G dfwf_h2 *)(dst + 64u + 2u * l) = (dfwf_h2){(f16)o1.x, (f16)o1.y};
  }
}

/* 2b. Branch-isolated OP_DF_QKV (FP32 branch scratch fallback, any hd <= 256). Grid (nh+2*nkv, T), block 256. */
KERNEL ie_df_qkv_br_f32(G float *x, u32 xs, const G float *qw, const G float *kw, G float *kc_br, G float *vc_br,
                        u32 nh, u32 nkv, u32 hd, u32 pos, float eps, float base, unsigned long s0_pack) {
  const u32 h = wgid(), t = tokid(), i = tid(), kvd = nkv * hd;
  const u32 s0 = (u32)((s0_pack >> (4u * t)) & 15ul);
  const u32 p = pos + (t - s0);
  G float *xt = x + (unsigned long)t * xs;
  if (h >= nh + nkv) {
    const u32 kh = h - nh - nkv;
    if (i < hd) vc_br[(unsigned long)t * kvd + kh * hd + i] = xt[nh * hd + kvd + kh * hd + i];
    return;
  }
  G float *v = xt + h * hd;
  const float xv = i < hd ? v[i] : 0.0f;
  const float ss = wg_sum(xv * xv);
  const float r = 1.0f / __builtin_sqrtf(ss / (float)hd + eps);
  const G float *w = h < nh ? qw : kw;
  const float y = i < hd ? xv * r * w[i] : 0.0f;
  if (i < hd) dfq_x[i] = y;
  barrier();
  if (i < hd) {
    const u32 half = hd / 2u, j = i < half ? i : i - half;
    const float th = (float)p * __builtin_powf(base, -2.0f * (float)j / (float)hd);
    const float cs = __builtin_cosf(th), sn = __builtin_sinf(th);
    const float o = i < half ? y * cs - dfq_x[i + half] * sn : y * cs + dfq_x[i - half] * sn;
    if (h < nh) v[i] = o;
    else kc_br[(unsigned long)t * kvd + (h - nh) * hd + i] = o;
  }
}

/* 3a. Branch-isolated FP16 WMMA DFlash2 Attention stage 1 (gfx1151, hd=128, grp=8, T=2..16).
 * Reads shared committed FP16 KV ring [k_lo0 .. k_ring_hi - 1] ONCE across all branches (split across ns_df WGs),
 * then sg == 0 appends one 16-key WMMA tile over per-branch scratch kc_br/vc_br[0..T-1] with exact per-branch
 * causal/non-causal isolation mask. Outputs partials in exact ie_df_attn_red_q8 layout. */
#if defined(__GFX11__)
KERNEL ie_df_attn_wmma_f16_br(const G float *q, u32 qs, const G f16 *kc, const G f16 *vc,
                              const G f16 *kc_br, const G f16 *vc_br, G float *part,
                              u32 pos, u32 kv_end, u32 T, u32 nh, u32 nkv, u32 win, u32 ring, u32 ns_df,
                              u32 max_blen, unsigned long s0_pack, unsigned long s1m1_pack) {
  const u32 kh = __builtin_amdgcn_readfirstlane(wgid() % nkv);
  const u32 sg = __builtin_amdgcn_readfirstlane(wgid() / nkv);
  const u32 t_id = tid();
  const u32 w = __builtin_amdgcn_readfirstlane(t_id >> 5);
  const u32 npair = __builtin_amdgcn_readfirstlane(8u * T);
  const int on = 16u * w < npair;

  const u32 causal = __builtin_amdgcn_readfirstlane(win >> 31u);
  const u32 wlen = __builtin_amdgcn_readfirstlane(win & 0x7FFFFFFFu);
  const u32 k_ring_hi = __builtin_amdgcn_readfirstlane(kv_end < pos ? kv_end : pos);
  u32 k_lo0 = (pos + 1u > wlen) ? (pos + 1u - wlen) : 0u;
  if (pos + 1u > DFA_MAX && k_lo0 < pos + 1u - DFA_MAX) k_lo0 = pos + 1u - DFA_MAX;
  if (k_lo0 > k_ring_hi) k_lo0 = k_ring_hi;
  k_lo0 = __builtin_amdgcn_readfirstlane(k_lo0);

  u32 k_lo_all = (pos + max_blen > wlen) ? (pos + max_blen - wlen) : 0u;
  if (pos + max_blen > DFA_MAX && k_lo_all < pos + max_blen - DFA_MAX) k_lo_all = pos + max_blen - DFA_MAX;
  k_lo_all = __builtin_amdgcn_readfirstlane(k_lo_all);

  const u32 nkeys_ring = k_ring_hi - k_lo0;
  const u32 ntiles = (nkeys_ring + 31u) >> 5;
  const u32 t_per_wg = ntiles ? ((ntiles + ns_df - 1u) / ns_df) : 0u;
  const u32 kb0_raw = k_lo0 + sg * t_per_wg * 32u;
  const u32 kb0 = kb0_raw < k_ring_hi ? kb0_raw : k_ring_hi;
  const u32 kb1_raw = kb0 + t_per_wg * 32u;
  const u32 kb1 = kb1_raw < k_ring_hi ? kb1_raw : k_ring_hi;

  const u32 j0 = 2u * w, j1 = j0 + 1u;
  const u32 s0_0 = __builtin_amdgcn_readfirstlane(j0 < T ? (u32)((s0_pack >> (4u * j0)) & 15ul) : 0u);
  const u32 s1m1_0 = __builtin_amdgcn_readfirstlane(j0 < T ? (u32)((s1m1_pack >> (4u * j0)) & 15ul) : 0u);
  const u32 s0_1 = __builtin_amdgcn_readfirstlane(j1 < T ? (u32)((s0_pack >> (4u * j1)) & 15ul) : 0u);
  const u32 s1m1_1 = __builtin_amdgcn_readfirstlane(j1 < T ? (u32)((s1m1_pack >> (4u * j1)) & 15ul) : 0u);
  const u32 loc0 = j0 >= s0_0 ? (j0 - s0_0) : 0u;
  const u32 loc1 = j1 >= s0_1 ? (j1 - s0_1) : 0u;
  const u32 hi0 = causal ? (pos + loc0 + 1u) : (pos + (s1m1_0 - s0_0 + 1u));
  const u32 hi1 = causal ? (pos + loc1 + 1u) : (pos + (s1m1_1 - s0_1 + 1u));
  u32 lo0 = (pos + loc0 + 1u > wlen) ? (pos + loc0 + 1u - wlen) : 0u;
  u32 lo1 = (pos + loc1 + 1u > wlen) ? (pos + loc1 + 1u - wlen) : 0u;
  if (hi0 > lo0 && hi0 - lo0 > DFA_MAX) lo0 = hi0 - DFA_MAX;
  if (hi1 > lo1 && hi1 - lo1 > DFA_MAX) lo1 = hi1 - DFA_MAX;
  lo0 = __builtin_amdgcn_readfirstlane(lo0);
  lo1 = __builtin_amdgcn_readfirstlane(lo1);

  const float scale = 0.12751748809725365f; /* log2(e) / sqrt(128) */
  h8 qa[8];
  if (on) {
    const u32 l0 = t_id & 31u, hl0 = l0 >> 4, rl0 = l0 & 15u;
    const u32 pi = 16u * w + rl0;
    if (pi < npair) {
      const u32 jq = pi >> 3, hq = kh * 8u + (pi & 7u);
      const G f32x4 *qr4 = (const G f32x4 *)(q + (unsigned long)jq * qs + (unsigned long)hq * 128ul);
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

  const unsigned long kvd = (unsigned long)nkv * 128ul;
  const unsigned long kh_off = (unsigned long)kh * 128ul;
  const int fast_ring = ring >= 32u;
  u32 r_kb = __builtin_amdgcn_readfirstlane(ring ? (kb0 % ring) : 0u);

  u32 ti = t_id;
  __asm__ volatile("" : "+v"(ti));
  const u32 g = ti >> 4, c8 = ti & 15u;
  const G f16 *kc_h = kc + kh_off + 8u * c8;
  const G f16 *vc_h = vc + kh_off + 8u * c8;
  const h8 z8 = (h8)(0.0f);
  h8 k0 = z8, k1 = z8, v0 = z8, v1 = z8;

  /* Phase 1: Shared committed KV ring [kb0 .. kb1 - 1], double-buffered into registers. */
  if (kb0 < kb1) {
    const int fu0 = (kb0 >= k_lo_all) && (kb0 + 31u < k_ring_hi);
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
      k0 = (kb0 + g < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk0 * kvd)) : z8;
      k1 = (kb0 + 16u + g < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk1 * kvd)) : z8;
      v0 = (kb0 + 2u * g < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv0 * kvd)) : z8;
      v1 = (kb0 + 2u * g + 1u < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv1 * kvd)) : z8;
    }
  }
  for (u32 kb = kb0; kb < kb1; kb += 32u) {
    const int full_unmasked = (kb >= k_lo_all) && (kb + 31u < k_ring_hi);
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
    if (kb + 32u < kb1) {
      const u32 kn = kb + 32u;
      const int full_next = (kn >= k_lo_all) && (kn + 31u < k_ring_hi);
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
        k0 = (kn + g < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk0 * kvd)) : z8;
        k1 = (kn + 16u + g < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(kc_h + (unsigned long)rk1 * kvd)) : z8;
        v0 = (kn + 2u * g < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv0 * kvd)) : z8;
        v1 = (kn + 2u * g + 1u < k_ring_hi) ? __builtin_nontemporal_load((const G h8 *)(vc_h + (unsigned long)rv1 * kvd)) : z8;
      }
    }

    if (on) {
      u32 ti2 = t_id;
      __asm__ volatile("" : "+v"(ti2));
      const u32 w_k = ti2 >> 5, hl_k = (ti2 & 31u) >> 4, rl_k = ti2 & 15u;
      v8f s0 = zero, s1 = zero;
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
        __asm__ volatile("" : "+v"(q4));
        const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, dfw_ld(dfw_ko.k[rl_k] + 16u * ks), s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, dfw_ld(dfw_ko.k[16u + rl_k] + 16u * ks), s1);
      }
      if (!full_unmasked) {
        const u32 key0 = kb + rl_k, key1 = key0 + 16u;
        const int v0_0 = (j0 < T) && (key0 >= lo0) && (key0 < k_ring_hi);
        const int v1_0 = (j1 < T) && (key0 >= lo1) && (key0 < k_ring_hi);
        const int v0_1 = (j0 < T) && (key1 >= lo0) && (key1 < k_ring_hi);
        const int v1_1 = (j1 < T) && (key1 >= lo1) && (key1 < k_ring_hi);
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          if (!(v < 4u ? v0_0 : v1_0)) s0[v] = -__builtin_inff();
          if (!(v < 4u ? v0_1 : v1_1)) s1[v] = -__builtin_inff();
        }
      }
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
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
          for (u32 nt = 0u; nt < 8u; nt++) o[nt][v] *= cf;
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
        for (u32 nt = 0u; nt < 8u; nt++)
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, dfw_ld(dfw_vt[4u * nt + vg_off] + vs_off), o[nt]);
      }
      {
        const iwc_h16 pa1 = dfw_ld(dfw_p[w_k][rl_k] + 16u);
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++)
          o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa1, dfw_ld(dfw_vt[4u * nt + vg_off] + vs_off + 16u), o[nt]);
      }
    }
    lbarrier();
  }

  /* Phase 2 (sg == 0 only): single 16-key WMMA tile over per-branch scratch kc_br/vc_br[0..T-1]
   * with strict branch isolation: token j attends ONLY to tk in [s0_j .. (causal ? j : s1m1_j)]. */
  if (sg == 0u) {
    const G f16 *kbr_h = kc_br + kh_off + 8u * c8;
    const G f16 *vbr_h = vc_br + kh_off + 8u * c8;
    const h8 kb_v = (g < T) ? *(const G h8 *)(kbr_h + (unsigned long)g * kvd) : z8;
    *(LDSP h8 *)(dfw_ko.k[g] + 8u * c8) = kb_v;
    if (g < 8u) {
      const h8 vb0 = (2u * g < T) ? *(const G h8 *)(vbr_h + (unsigned long)(2u * g) * kvd) : z8;
      const h8 vb1 = (2u * g + 1u < T) ? *(const G h8 *)(vbr_h + (unsigned long)(2u * g + 1u) * kvd) : z8;
      LDSP f16 *vg0 = dfw_vt[2u * c8] + 2u * g;
      LDSP f16 *vg1 = dfw_vt[2u * c8 + 1u] + 2u * g;
      *(LDSP dfwf_h2 *)(vg0 + 0u) = (dfwf_h2){vb0[0], vb1[0]};
      *(LDSP dfwf_h2 *)(vg0 + 32u) = (dfwf_h2){vb0[1], vb1[1]};
      *(LDSP dfwf_h2 *)(vg0 + 64u) = (dfwf_h2){vb0[2], vb1[2]};
      *(LDSP dfwf_h2 *)(vg0 + 96u) = (dfwf_h2){vb0[3], vb1[3]};
      *(LDSP dfwf_h2 *)(vg1 + 0u) = (dfwf_h2){vb0[4], vb1[4]};
      *(LDSP dfwf_h2 *)(vg1 + 32u) = (dfwf_h2){vb0[5], vb1[5]};
      *(LDSP dfwf_h2 *)(vg1 + 64u) = (dfwf_h2){vb0[6], vb1[6]};
      *(LDSP dfwf_h2 *)(vg1 + 96u) = (dfwf_h2){vb0[7], vb1[7]};
    }
    lbarrier();
    if (on) {
      u32 ti2 = t_id;
      __asm__ volatile("" : "+v"(ti2));
      const u32 w_k = ti2 >> 5, hl_k = (ti2 & 31u) >> 4, rl_k = ti2 & 15u;
      v8f s0 = zero;
#pragma unroll
      for (u32 ks = 0u; ks < 8u; ks++) {
        iwc_u4 q4 = __builtin_bit_cast(iwc_u4, qa[ks]);
        __asm__ volatile("" : "+v"(q4));
        const iwc_h16 qk = __builtin_bit_cast(iwc_h16, iwc_ab4(q4));
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qk, dfw_ld(dfw_ko.k[rl_k] + 16u * ks), s0);
      }
      const u32 tk = rl_k;
      const u32 hi_tk0 = causal ? j0 : s1m1_0;
      const u32 hi_tk1 = causal ? j1 : s1m1_1;
      const int ok0 = (j0 < T) && (tk < T) && (tk >= s0_0) && (tk <= hi_tk0) && (pos + (tk - s0_0) >= lo0);
      const int ok1 = (j1 < T) && (tk < T) && (tk >= s0_1) && (tk <= hi_tk1) && (pos + (tk - s0_1) >= lo1);
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        if (!(v < 4u ? ok0 : ok1)) s0[v] = -__builtin_inff();
      }
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 row = 2u * v + hl_k;
        const float sv0 = s0[v];
        const float rm = dfw_h16_max(sv0);
        const float m_old = mv[v];
        const float mn = __builtin_fmaxf(m_old, rm);
        const int valid = mn != -__builtin_inff();
        const float mz = valid ? mn : 0.0f;
        if (__builtin_amdgcn_ballot_w32(mn != m_old)) {
          const float cf = (valid && m_old != -__builtin_inff()) ? dfw_exp2f(m_old - mz) : 0.0f;
          lsv[v] *= cf;
          mv[v] = mn;
#pragma unroll
          for (u32 nt = 0u; nt < 8u; nt++) o[nt][v] *= cf;
        }
        const float p0 = (valid && sv0 != -__builtin_inff()) ? dfw_exp2f(sv0 - mz) : 0.0f;
        lsv[v] += p0;
        dfw_p[w_k][row][rl_k] = (f16)p0;
      }
      __asm__ volatile(IE_ASM_WAIT_DS ::: "memory");
      const u32 vg_off = rl_k >> 2, vs_off = (rl_k & 3u) * 32u;
      const iwc_h16 pa0 = dfw_ld(dfw_p[w_k][rl_k]);
#pragma unroll
      for (u32 nt = 0u; nt < 8u; nt++)
        o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa0, dfw_ld(dfw_vt[4u * nt + vg_off] + vs_off), o[nt]);
    }
  }

  const unsigned long pst = (unsigned long)nh * ns_df * DFW_PSZ;
  if (on) {
    const u32 l = t_id & 31u, hl = l >> 4, rl = l & 15u;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const float ls_tot = dfw_h16_sum(lsv[v]);
      const u32 r = 2u * v + hl;
      const u32 pi = 16u * w + r;
      if (pi < npair) {
        const u32 j = pi >> 3, h = kh * 8u + (pi & 7u);
        G float *pp = part + (unsigned long)j * pst + ((unsigned long)h * ns_df + sg) * DFW_PSZ;
        if (rl == 0u) pp[0] = mv[v], pp[1] = ls_tot;
#pragma unroll
        for (u32 nt = 0u; nt < 8u; nt++) pp[4u + 16u * nt + rl] = o[nt][v];
      }
    }
  }
}
#endif

/* 3b. Branch-isolated FP16-KV GQA=4/8 attention fallback (fused Q8 optional). Grid (nh/4, T), block 256. */
KERNEL ie_df_attn_g2_f16_br(const G float *q, u32 qs, G float *out, u32 os, G u8 *oq, u32 qstr,
                            const G f16 *kc, const G f16 *vc, const G f16 *kc_br, const G f16 *vc_br,
                            u32 pos, u32 kv_end, u32 T, u32 nh, u32 nkv, u32 hd, u32 win, u32 ring,
                            unsigned long s0_pack, unsigned long s1m1_pack) {
  (void)hd;
  (void)T;
  const u32 sub = nh / (nkv * 4u), kh = wgid() / sub, h0 = wgid() * 4u;
  const u32 t = tokid(), w = tid() >> 5, l = lane(), kvd = nkv * 128u;
  const u32 causal = win >> 31u;
  win &= 0x7FFFFFFFu;
  const u32 s0 = (u32)((s0_pack >> (4u * t)) & 15ul);
  const u32 s1m1 = (u32)((s1m1_pack >> (4u * t)) & 15ul);
  const u32 blen = s1m1 - s0 + 1u;
  const u32 s_loc = t - s0;
  const u32 p = pos + s_loc, hi = causal ? p + 1u : pos + blen;
  u32 lo = p + 1u > win ? p + 1u - win : 0u;
  if (hi > lo && hi - lo > DFA_MAX) lo = hi - DFA_MAX;
  const u32 k_ring_hi = kv_end < pos ? kv_end : pos;
  const u32 ring_end = hi < k_ring_hi ? hi : k_ring_hi;
  const u32 nk_ring = ring_end > lo ? (ring_end - lo) : 0u;
  const u32 br_lo_p = lo > pos ? lo : pos;
  const u32 nk_br = hi > br_lo_p ? (hi - br_lo_p) : 0u;

  const float scale = 0.12751748809725365f;
  f32x4 qv[4], o[4];
  float m[4], s[4];
#pragma unroll
  for (u32 g = 0u; g < 4u; g++) {
    qv[g] = *(const G f32x4 *)(q + (unsigned long)t * qs + (h0 + g) * 128u + 4u * l) * scale;
    o[g] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}, m[g] = -__builtin_inff(), s[g] = 0.0f;
  }
  const G f16 *kb = kc + kh * 128u + 4u * l, *vb = vc + kh * 128u + 4u * l;
  u32 idx0 = ring ? ((lo + w) % ring) : 0u;
  u32 idx1 = idx0 + 8u;
  if (ring && idx1 >= ring) idx1 -= ring;
  const int fast_wrap = ring >= 16u;
  for (u32 j = w; j < nk_ring; j += 16u) {
    const int two = j + 8u < nk_ring;
    const u32 row0 = fast_wrap ? idx0 : (lo + j) % ring;
    const u32 row1 = two ? (fast_wrap ? idx1 : (lo + j + 8u) % ring) : row0;
    const unsigned long r0 = (unsigned long)row0 * kvd;
    const unsigned long r1 = (unsigned long)row1 * kvd;
    const dfwf_h4 hk0 = __builtin_nontemporal_load((const G dfwf_h4 *)(kb + r0));
    const dfwf_h4 hv0 = __builtin_nontemporal_load((const G dfwf_h4 *)(vb + r0));
    const dfwf_h4 hk1 = __builtin_nontemporal_load((const G dfwf_h4 *)(kb + r1));
    const dfwf_h4 hv1 = __builtin_nontemporal_load((const G dfwf_h4 *)(vb + r1));
    const f32x4 k0 = {(float)hk0[0], (float)hk0[1], (float)hk0[2], (float)hk0[3]};
    const f32x4 v0 = {(float)hv0[0], (float)hv0[1], (float)hv0[2], (float)hv0[3]};
    const f32x4 k1 = {(float)hk1[0], (float)hk1[1], (float)hk1[2], (float)hk1[3]};
    const f32x4 v1 = {(float)hv1[0], (float)hv1[1], (float)hv1[2], (float)hv1[3]};
    if (fast_wrap) {
      idx0 += 16u;
      if (idx0 >= ring) idx0 -= ring;
      idx1 += 16u;
      if (idx1 >= ring) idx1 -= ring;
    }
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
      const f32x4 a = qv[g] * k0, b = qv[g] * k1;
      const float d0 = wave_sum_all(a.x + a.y + a.z + a.w);
      const float d1 = two ? wave_sum_all(b.x + b.y + b.z + b.w) : -__builtin_inff();
      const float mn = __builtin_fmaxf(m[g], __builtin_fmaxf(d0, d1));
      const float c = __builtin_exp2f(m[g] - mn);
      const float e0 = __builtin_exp2f(d0 - mn);
      const float e1 = two ? __builtin_exp2f(d1 - mn) : 0.0f;
      s[g] = s[g] * c + e0 + e1;
      o[g] = o[g] * c + v0 * e0 + v1 * e1;
      m[g] = mn;
    }
  }
  const G f16 *kbr = kc_br + kh * 128u + 4u * l, *vbr = vc_br + kh * 128u + 4u * l;
  for (u32 j = w; j < nk_br; j += 8u) {
    const u32 tk = s0 + (br_lo_p - pos) + j;
    const unsigned long r0 = (unsigned long)tk * kvd;
    const dfwf_h4 hk0 = *(const G dfwf_h4 *)(kbr + r0);
    const dfwf_h4 hv0 = *(const G dfwf_h4 *)(vbr + r0);
    const f32x4 k0 = {(float)hk0[0], (float)hk0[1], (float)hk0[2], (float)hk0[3]};
    const f32x4 v0 = {(float)hv0[0], (float)hv0[1], (float)hv0[2], (float)hv0[3]};
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
      const f32x4 a = qv[g] * k0;
      const float d0 = wave_sum_all(a.x + a.y + a.z + a.w);
      const float mn = __builtin_fmaxf(m[g], d0);
      const float c = __builtin_exp2f(m[g] - mn);
      const float e0 = __builtin_exp2f(d0 - mn);
      s[g] = s[g] * c + e0;
      o[g] = o[g] * c + v0 * e0;
      m[g] = mn;
    }
  }
#pragma unroll
  for (u32 g = 0u; g < 4u; g++) {
    dfg_o[w][g][4u * l] = o[g].x, dfg_o[w][g][4u * l + 1u] = o[g].y;
    dfg_o[w][g][4u * l + 2u] = o[g].z, dfg_o[w][g][4u * l + 3u] = o[g].w;
    if (l == 0u) dfg_m[w][g] = m[g], dfg_l[w][g] = s[g];
  }
  lbarrier();
  const u32 nb_q = nh * 4u;
  G u8 *qt = oq ? oq + (unsigned long)t * qstr : (G u8 *)0;
  G float *ot = out ? out + (unsigned long)t * os : (G float *)0;
  for (u32 blk = w; blk < 16u; blk += 8u) {
    const u32 g = blk >> 2, i = (blk & 3u) * 32u + l;
    float M = -__builtin_inff();
    for (u32 v = 0u; v < 8u; v++) M = __builtin_fmaxf(M, dfg_m[v][g]);
    float L = 0.0f, O = 0.0f;
    for (u32 v = 0u; v < 8u; v++) {
      const float f = dfg_m[v][g] == -__builtin_inff() ? 0.0f : __builtin_exp2f(dfg_m[v][g] - M);
      L += dfg_l[v][g] * f, O += dfg_o[v][g][i] * f;
    }
    const float y = L > 0.0f ? (O / L) : 0.0f;
    if (ot) ot[(h0 + g) * 128u + i] = y;
    if (qt) quant_wave(y, (h0 + g) * 4u + (blk & 3u), qt, nb_q);
  }
}

/* 3c. Branch-isolated FP32-KV GQA=4/8 attention fallback (fused Q8 optional). Grid (nh/4, T), block 256. */
KERNEL ie_df_attn_g2_br(const G float *q, u32 qs, G float *out, u32 os, G u8 *oq, u32 qstr,
                        const G float *kc, const G float *vc, const G float *kc_br, const G float *vc_br,
                        u32 pos, u32 kv_end, u32 T, u32 nh, u32 nkv, u32 hd, u32 win, u32 ring,
                        unsigned long s0_pack, unsigned long s1m1_pack) {
  (void)hd;
  (void)T;
  const u32 sub = nh / (nkv * 4u), kh = wgid() / sub, h0 = wgid() * 4u;
  const u32 t = tokid(), w = tid() >> 5, l = lane(), kvd = nkv * 128u;
  const u32 causal = win >> 31u;
  win &= 0x7FFFFFFFu;
  const u32 s0 = (u32)((s0_pack >> (4u * t)) & 15ul);
  const u32 s1m1 = (u32)((s1m1_pack >> (4u * t)) & 15ul);
  const u32 blen = s1m1 - s0 + 1u;
  const u32 s_loc = t - s0;
  const u32 p = pos + s_loc, hi = causal ? p + 1u : pos + blen;
  u32 lo = p + 1u > win ? p + 1u - win : 0u;
  if (hi > lo && hi - lo > DFA_MAX) lo = hi - DFA_MAX;
  const u32 k_ring_hi = kv_end < pos ? kv_end : pos;
  const u32 ring_end = hi < k_ring_hi ? hi : k_ring_hi;
  const u32 nk_ring = ring_end > lo ? (ring_end - lo) : 0u;
  const u32 br_lo_p = lo > pos ? lo : pos;
  const u32 nk_br = hi > br_lo_p ? (hi - br_lo_p) : 0u;

  const float scale = 0.12751748809725365f;
  f32x4 qv[4], o[4];
  float m[4], s[4];
#pragma unroll
  for (u32 g = 0u; g < 4u; g++) {
    qv[g] = *(const G f32x4 *)(q + (unsigned long)t * qs + (h0 + g) * 128u + 4u * l) * scale;
    o[g] = (f32x4){0.0f, 0.0f, 0.0f, 0.0f}, m[g] = -__builtin_inff(), s[g] = 0.0f;
  }
  const G float *kb = kc + kh * 128u + 4u * l, *vb = vc + kh * 128u + 4u * l;
  u32 idx0 = ring ? ((lo + w) % ring) : 0u;
  u32 idx1 = idx0 + 8u;
  if (ring && idx1 >= ring) idx1 -= ring;
  const int fast_wrap = ring >= 16u;
  for (u32 j = w; j < nk_ring; j += 16u) {
    const int two = j + 8u < nk_ring;
    const u32 row0 = fast_wrap ? idx0 : (lo + j) % ring;
    const u32 row1 = two ? (fast_wrap ? idx1 : (lo + j + 8u) % ring) : row0;
    const unsigned long r0 = (unsigned long)row0 * kvd;
    const unsigned long r1 = (unsigned long)row1 * kvd;
    const f32x4 k0 = __builtin_nontemporal_load((const G f32x4 *)(kb + r0));
    const f32x4 v0 = __builtin_nontemporal_load((const G f32x4 *)(vb + r0));
    const f32x4 k1 = __builtin_nontemporal_load((const G f32x4 *)(kb + r1));
    const f32x4 v1 = __builtin_nontemporal_load((const G f32x4 *)(vb + r1));
    if (fast_wrap) {
      idx0 += 16u;
      if (idx0 >= ring) idx0 -= ring;
      idx1 += 16u;
      if (idx1 >= ring) idx1 -= ring;
    }
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
      const f32x4 a = qv[g] * k0, b = qv[g] * k1;
      const float d0 = wave_sum_all(a.x + a.y + a.z + a.w);
      const float d1 = two ? wave_sum_all(b.x + b.y + b.z + b.w) : -__builtin_inff();
      const float mn = __builtin_fmaxf(m[g], __builtin_fmaxf(d0, d1));
      const float c = __builtin_exp2f(m[g] - mn);
      const float e0 = __builtin_exp2f(d0 - mn);
      const float e1 = two ? __builtin_exp2f(d1 - mn) : 0.0f;
      s[g] = s[g] * c + e0 + e1;
      o[g] = o[g] * c + v0 * e0 + v1 * e1;
      m[g] = mn;
    }
  }
  const G float *kbr = kc_br + kh * 128u + 4u * l, *vbr = vc_br + kh * 128u + 4u * l;
  for (u32 j = w; j < nk_br; j += 8u) {
    const u32 tk = s0 + (br_lo_p - pos) + j;
    const unsigned long r0 = (unsigned long)tk * kvd;
    const f32x4 k0 = *(const G f32x4 *)(kbr + r0);
    const f32x4 v0 = *(const G f32x4 *)(vbr + r0);
#pragma unroll
    for (u32 g = 0u; g < 4u; g++) {
      const f32x4 a = qv[g] * k0;
      const float d0 = wave_sum_all(a.x + a.y + a.z + a.w);
      const float mn = __builtin_fmaxf(m[g], d0);
      const float c = __builtin_exp2f(m[g] - mn);
      const float e0 = __builtin_exp2f(d0 - mn);
      s[g] = s[g] * c + e0;
      o[g] = o[g] * c + v0 * e0;
      m[g] = mn;
    }
  }
#pragma unroll
  for (u32 g = 0u; g < 4u; g++) {
    dfg_o[w][g][4u * l] = o[g].x, dfg_o[w][g][4u * l + 1u] = o[g].y;
    dfg_o[w][g][4u * l + 2u] = o[g].z, dfg_o[w][g][4u * l + 3u] = o[g].w;
    if (l == 0u) dfg_m[w][g] = m[g], dfg_l[w][g] = s[g];
  }
  lbarrier();
  const u32 nb_q = nh * 4u;
  G u8 *qt = oq ? oq + (unsigned long)t * qstr : (G u8 *)0;
  G float *ot = out ? out + (unsigned long)t * os : (G float *)0;
  for (u32 blk = w; blk < 16u; blk += 8u) {
    const u32 g = blk >> 2, i = (blk & 3u) * 32u + l;
    float M = -__builtin_inff();
    for (u32 v = 0u; v < 8u; v++) M = __builtin_fmaxf(M, dfg_m[v][g]);
    float L = 0.0f, O = 0.0f;
    for (u32 v = 0u; v < 8u; v++) {
      const float f = dfg_m[v][g] == -__builtin_inff() ? 0.0f : __builtin_exp2f(dfg_m[v][g] - M);
      L += dfg_l[v][g] * f, O += dfg_o[v][g][i] * f;
    }
    const float y = L > 0.0f ? (O / L) : 0.0f;
    if (ot) ot[(h0 + g) * 128u + i] = y;
    if (qt) quant_wave(y, (h0 + g) * 4u + (blk & 3u), qt, nb_q);
  }
}

/* 3d. Universal branch-isolated FP32-KV attention fallback (any hd <= 256, any GQA). Grid (nh, T), block 256. */
KERNEL ie_df_attn_br(const G float *q, u32 qs, G float *out, u32 os,
                     const G float *kc, const G float *vc, const G float *kc_br, const G float *vc_br,
                     u32 pos, u32 kv_end, u32 T, u32 nh, u32 nkv, u32 hd, u32 win, u32 ring,
                     unsigned long s0_pack, unsigned long s1m1_pack) {
  (void)T;
  const u32 h = wgid(), t = tokid(), i = tid(), kh = h / (nh / nkv), kvd = nkv * hd;
  const u32 causal = win >> 31u;
  win &= 0x7FFFFFFFu;
  const u32 s0 = (u32)((s0_pack >> (4u * t)) & 15ul);
  const u32 s1m1 = (u32)((s1m1_pack >> (4u * t)) & 15ul);
  const u32 blen = s1m1 - s0 + 1u;
  const u32 s_loc = t - s0;
  const u32 p = pos + s_loc, hi = causal ? p + 1u : pos + blen;
  u32 lo = p + 1u > win ? p + 1u - win : 0u;
  if (hi > lo && hi - lo > DFA_MAX) lo = hi - DFA_MAX;
  const u32 nk = hi > lo ? (hi - lo) : 0u;
  const u32 k_ring_hi = kv_end < pos ? kv_end : pos;

  const G float *qh = q + (unsigned long)t * qs + h * hd;
  if (i < hd) dfa_q[i] = qh[i];
  barrier();
  const float scale = 1.0f / __builtin_sqrtf((float)hd);
  const u32 w = i >> 5, l = lane();
  for (u32 j = w; j < nk; j += 8u) {
    const u32 kp = lo + j;
    const G float *kr = (kp < k_ring_hi)
                            ? (kc + (unsigned long)(kp % ring) * kvd + kh * hd)
                            : (kp >= pos ? (kc_br + (unsigned long)(s0 + (kp - pos)) * kvd + kh * hd) : (const G float *)0);
    if (!kr) {
      if (l == 0u) dfa_s[j] = -__builtin_inff();
      continue;
    }
    float d = 0.0f;
    for (u32 e = l; e < hd; e += 32u) d += dfa_q[e] * kr[e];
    d = wave_sum_all(d);
    if (l == 0u) dfa_s[j] = d * scale;
  }
  barrier();
  float mv = -__builtin_inff();
  for (u32 j = i; j < nk; j += NT) mv = __builtin_fmaxf(mv, dfa_s[j]);
  const float M = wg_max(mv);
  float sv = 0.0f;
  for (u32 j = i; j < nk; j += NT) {
    const float e = (dfa_s[j] != -__builtin_inff()) ? __builtin_expf(dfa_s[j] - M) : 0.0f;
    dfa_s[j] = e;
    sv += e;
  }
  const float L = wg_sum(sv);
  if (i < hd) {
    float o = 0.0f;
    for (u32 j = 0u; j < nk; j++) {
      const u32 kp = lo + j;
      if (kp >= k_ring_hi && kp < pos) continue;
      const G float *vr = (kp < k_ring_hi)
                              ? (vc + (unsigned long)(kp % ring) * kvd + kh * hd)
                              : (vc_br + (unsigned long)(s0 + (kp - pos)) * kvd + kh * hd);
      o += dfa_s[j] * vr[i];
    }
    out[(unsigned long)t * os + h * hd + i] = L > 0.0f ? (o / L) : 0.0f;
  }
}
