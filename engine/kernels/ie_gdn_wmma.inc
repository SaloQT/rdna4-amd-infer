/* ie_gdn_wmma.inc -- BF16-pair matrix-core (gfx12 WMMA) chunked Gated DeltaNet
 * prefill kernels + fused conv-ring prep + fused sequential state/gated-RMSNorm
 * (48 linear-attention layers on Qwen3.5 / Saluki).
 *
 * Included by kernels/ie_kernels.c outside the megakernel (#ifndef IE_MEGA).
 *
 * Precision model (lossless BF16-pair splitting):
 *   Every finite FP32 input x is decomposed in round-to-nearest-even into
 *     hi = rne_bf16(x),  lo = rne_bf16(x - (float)hi)
 *   and every matrix product A * B^T accumulates in FP32 across 3 gfx12 WMMAs:
 *     wmma(A_hi, B_hi) + wmma(A_hi, B_lo) + wmma(A_lo, B_hi)
 *   via __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 (~17+ bits per input,
 *   FP32 accumulation, matching BF16's full 8-bit FP32 exponent range without
 *   FP16 underflow/overflow; max |err| < 1e-6 on chunk outputs and < 1e-5 on S).
 *
 * Kernels provided:
 *   1. ie_gdn_prep_ring      -- Fuses conv1d + SiLU + Q/K L2-norm + beta/log_g
 *                               with race-free K_RING_STORE in 1 launch
 *                               (grid = 2 * nk + nv, safe for all T incl. 256/512).
 *   2. ie_gdn_wy_wmma        -- Chunked WY factors (U, W, Mb, Gc) for GC = 32
 *                               using BF16-pair WMMA for K*K^T and Q*K^T
 *                               (grid = nv * ((T + 31) / 32), matches hip.c cq_m).
 *   3. ie_gdn_seq_wmma_gnorm -- Inter-chunk state recurrence (W*S0, Q*S0, M*Delta,
 *                               K^T*Delta_tilde) keeping all 128x128 state S in
 *                               VGPRs in native WMMA layout (zero S/Delta LDS
 *                               staging), fused with ie_gnorm + Q8_0 quant_wave
 *                               and dead_b (out == NULL) support (grid = nv).
 *
 * D1 Tree-Verify Audit Summary for ie_gdn1p (T = 1..16):
 *   - kernels/ie_kernels.c ie_gdn1p already sizes all static LDS arrays for 16
 *     tokens (gp_q/k/v/d[16][128], gp_r[16][8], gp_bd[16][2]: 39,552 B LDS =
 *     3 WGs/WGP, 255 VGPRs, 0 spills), u16 TR_ANC bitmask covers bits 1..15,
 *     GDN_RING=32 avoids wraparound (16 + 3 <= 32), and ie_gdn_lazy.inc replays
 *     15-bit path masks in ascending topological order.
 *   - Host wiring notes for T = 9..16 in src/hip.c:
 *     (a) line 1437: ensure spec_verify_max() > 8 (or tree verify enabled) sets
 *         initial b->ns = 16u when g->T >= 16u.
 *     (b) lines 1562-1569: skip the s16 (16 full states = 2.41 GB) free-VRAM
 *         downgrade to 8 when IE_GDN_RECORDS != 0 (records mode immediately sets
 *         b->ns = 1u on line 1595 and uses only ~36 MB for 15 records).
 *     (c) lines 3650-3653: in gpu_tree_ok / OP_ATTN, allow pos < b->long_min by
 *         routing tr_on verify attention to ie_attn_long at any pos >= 0.
 */

#ifndef IE_MEGA

#ifndef GC
#define GC 32u
#endif

typedef __bf16 gw_bf8 __attribute__((ext_vector_type(8)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef unsigned int gw_u2 __attribute__((ext_vector_type(2)));

/* Round finite FP32 to nearest-even BF16 kept in upper 16 bits of u32 (exact
 * IEEE754 FP32 representation of the rounded BF16 value when bit-cast to float). */
static inline u32 gw_rne_bf16_hi32(float x) {
  const u32 u = __builtin_bit_cast(u32, x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
}

static inline void gw_split_scalar(float x, __bf16 *hi, __bf16 *lo) {
  const u32 h = gw_rne_bf16_hi32(x);
  const u32 l = gw_rne_bf16_hi32(x - __builtin_bit_cast(float, h));
  const u16 hu = (u16)(h >> 16), lu = (u16)(l >> 16);
  *hi = __builtin_bit_cast(__bf16, hu);
  *lo = __builtin_bit_cast(__bf16, lu);
}

static inline void gw_split_f4(f4 x, gw_u2 *hi, gw_u2 *lo) {
  const u32 h0 = gw_rne_bf16_hi32(x.x), h1 = gw_rne_bf16_hi32(x.y);
  const u32 h2 = gw_rne_bf16_hi32(x.z), h3 = gw_rne_bf16_hi32(x.w);
  const u32 l0 = gw_rne_bf16_hi32(x.x - __builtin_bit_cast(float, h0));
  const u32 l1 = gw_rne_bf16_hi32(x.y - __builtin_bit_cast(float, h1));
  const u32 l2 = gw_rne_bf16_hi32(x.z - __builtin_bit_cast(float, h2));
  const u32 l3 = gw_rne_bf16_hi32(x.w - __builtin_bit_cast(float, h3));
  *hi = (gw_u2){(h0 >> 16) | h1, (h2 >> 16) | h3};
  *lo = (gw_u2){(l0 >> 16) | l1, (l2 >> 16) | l3};
}

static inline void gw_split_f8(gw_f8 x, gw_bf8 *hi, gw_bf8 *lo) {
  u32x4 hp, lp;
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const float a = x[2u * i], b = x[2u * i + 1u];
    const u32 ah = gw_rne_bf16_hi32(a), bh = gw_rne_bf16_hi32(b);
    hp[i] = (ah >> 16) | bh;
    const u32 al = gw_rne_bf16_hi32(a - __builtin_bit_cast(float, ah));
    const u32 bl = gw_rne_bf16_hi32(b - __builtin_bit_cast(float, bh));
    lp[i] = (al >> 16) | bl;
  }
  *hi = __builtin_bit_cast(gw_bf8, hp);
  *lo = __builtin_bit_cast(gw_bf8, lp);
}

static inline gw_f8 gw_wmma_pair(gw_bf8 ah, gw_bf8 al, gw_bf8 bh, gw_bf8 bl, gw_f8 acc) {
  acc = IE_WMMA_BF16(ah, bh, acc);
  acc = IE_WMMA_BF16(ah, bl, acc);
  acc = IE_WMMA_BF16(al, bh, acc);
  return acc;
}

#if defined(__GFX11__)
/* gfx11 native WMMA operands and the BF16-pair product (ie_gdn_wy_wmma, ie_gdn_seq_wmma_gnorm) */
typedef short gw_s16 __attribute__((ext_vector_type(16)));
typedef unsigned int gw_u8v __attribute__((ext_vector_type(8)));

static inline __attribute__((always_inline)) gw_s16 gw11_a(const LDSP __bf16 *p) { return *(const LDSP gw_s16 *)p; }

/* B operand from a C/D-layout tile x (rows 2e + h of this lane's column): its BF16 hi and lo parts with K = rows
 * 0..15. Each lane packs its own rows (4i + h, 4i + 2 + h) in dword i, takes the partner half-wave's dword over
 * permlanex16, and v_perm interleaves the two (s0, s1: the byte selects of this half-wave). */
static inline __attribute__((always_inline)) void gw11_b(gw_f8 x, u32 s0, u32 s1, gw_s16 *bh, gw_s16 *bl) {
  gw_u8v oh, ol;
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const float a = x[2u * i], b = x[2u * i + 1u];
    const u32 ah = gw_rne_bf16_hi32(a), bhi = gw_rne_bf16_hi32(b);
    const u32 al = gw_rne_bf16_hi32(a - __builtin_bit_cast(float, ah));
    const u32 blo = gw_rne_bf16_hi32(b - __builtin_bit_cast(float, bhi));
    const u32 ph = (ah >> 16) | bhi, pl = (al >> 16) | blo;
    const u32 qh = iwc_xhalf(ph), ql = iwc_xhalf(pl);
    oh[2u * i] = __builtin_amdgcn_perm(qh, ph, s0), oh[2u * i + 1u] = __builtin_amdgcn_perm(qh, ph, s1);
    ol[2u * i] = __builtin_amdgcn_perm(ql, pl, s0), ol[2u * i + 1u] = __builtin_amdgcn_perm(ql, pl, s1);
  }
  *bh = __builtin_bit_cast(gw_s16, oh);
  *bl = __builtin_bit_cast(gw_s16, ol);
}

static inline __attribute__((always_inline)) gw_f8 gw11_pair(gw_s16 ah, gw_s16 al, gw_s16 bh, gw_s16 bl, gw_f8 acc) {
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bh, acc);
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ah, bl, acc);
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(al, bh, acc);
  __asm__ volatile("" : "+v"(acc)); /* the WMMAs are pure: LLVM would sink them to their uses, keeping their operands
                                      * (all eight k-tiles' A and B) live */
  return acc;
}
#endif

/* 1. Fused GDN prep + conv-ring store:
 *    Grid: 1D of (2 * nk + nv) workgroups (80 WGs on Saluki).
 *    Workgroup wg owns channels [wg*128 .. wg*128 + 127] exclusively across all
 *    T tokens, reading historical ring slots (pos - 1..3) into registers first,
 *    computing causal conv1d + SiLU + L2-norm (Q/K) + (beta, log_g) without
 *    global qk reread, then barrier() + writing the last min(T, 3) tokens into
 *    ring with zero cross-WG aliasing even when T is a multiple of GDN_RING (32). */
KERNEL ie_gdn_prep_ring(const G float *in, G float *ring, const G float *cw, const G float *dtb, const G float *sa,
                        u32 pos, u32 T, u32 cd, u32 nk, u32 nv, float eps, u32 is, G float *qk, G float *vv, G float *bg) {
#pragma clang fp contract(off)
  const u32 wg = wgid(), th = tid(), w = th >> 5, l = lane();
  const u32 n_heads = 2u * nk + nv, inner = nv * 128u;
  if (wg >= n_heads || T == 0u) return;
  const u32 c_base = wg * 128u;

  f4 wc[4];
  float rh0[4], rh1[4], rh2[4];
#pragma unroll
  for (u32 q = 0; q < 4u; q++) {
    const u32 c = c_base + 32u * q + l;
    wc[q] = *(const G f4 *)(cw + c * 4u);
    rh0[q] = pos >= 1u ? ring[(unsigned long)((pos - 1u) & (GDN_RING - 1u)) * cd + c] : 0.0f;
    rh1[q] = pos >= 2u ? ring[(unsigned long)((pos - 2u) & (GDN_RING - 1u)) * cd + c] : 0.0f;
    rh2[q] = pos >= 3u ? ring[(unsigned long)((pos - 3u) & (GDN_RING - 1u)) * cd + c] : 0.0f;
  }

  for (u32 t = w; t < T; t += 8u) {
    float y4[4], ss = 0.0f;
#pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      const u32 c = c_base + 32u * q + l;
      const float x3 = t >= 3u ? in[(unsigned long)(t - 3u) * is + c] : (t == 2u ? rh0[q] : (t == 1u ? rh1[q] : rh2[q]));
      const float x2 = t >= 2u ? in[(unsigned long)(t - 2u) * is + c] : (t == 1u ? rh0[q] : rh1[q]);
      const float x1 = t >= 1u ? in[(unsigned long)(t - 1u) * is + c] : rh0[q];
      const float x0 = in[(unsigned long)t * is + c];
      const float acc = ((x3 * wc[q].x + x2 * wc[q].y) + x1 * wc[q].z) + x0 * wc[q].w;
      const float y = acc / (1.0f + __builtin_expf(-acc));
      y4[q] = y;
      ss += y * y;
    }
    if (wg < 2u * nk) {
      const u32 isk = wg >= nk ? 1u : 0u, kh = isk ? (wg - nk) : wg;
      ss = wave_sum_all(ss);
      const float r = (1.0f / __builtin_sqrtf(ss + eps)) * (isk ? 1.0f : (1.0f / __builtin_sqrtf(128.0f)));
      G float *dst = qk + ((unsigned long)t * nk + kh) * 256u + isk * 128u;
#pragma unroll
      for (u32 q = 0; q < 4u; q++) dst[32u * q + l] = y4[q] * r;
    } else {
      const u32 hv = wg - 2u * nk;
      G float *dst = vv + (unsigned long)t * inner + hv * 128u;
#pragma unroll
      for (u32 q = 0; q < 4u; q++) dst[32u * q + l] = y4[q];
    }
  }

  if (wg >= 2u * nk) {
    const u32 hv = wg - 2u * nk;
    const float dtb_h = dtb[hv], sa_h = sa[hv];
    for (u32 t = th; t < T; t += NT) {
      const G float *it = in + (unsigned long)t * is;
      const float al = it[cd + inner + nv + hv] + dtb_h;
      const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
      bg[((unsigned long)t * nv + hv) * 2u] = 1.0f / (1.0f + __builtin_expf(-it[cd + inner + hv]));
      bg[((unsigned long)t * nv + hv) * 2u + 1u] = sp * sa_h;
    }
  }

  barrier();
  const u32 nr = T < 3u ? T : 3u;
  if (w < nr) {
    const u32 tw = T - nr + w;
    G float *rdst = ring + (unsigned long)((pos + tw) & (GDN_RING - 1u)) * cd + c_base;
    const G float *rsrc = in + (unsigned long)tw * is + c_base;
#pragma unroll
    for (u32 q = 0; q < 4u; q++) rdst[32u * q + l] = rsrc[32u * q + l];
  }
}


/* ie_gdn_prep_ring_s: bitwise-identical to ie_gdn_prep_ring with contiguous per-wave token slices and a
 * 3-element shift register so in[] is read once per token instead of 4 times. */
KERNEL ie_gdn_prep_ring_s(const G float *in, G float *ring, const G float *cw, const G float *dtb, const G float *sa,
                          u32 pos, u32 T, u32 cd, u32 nk, u32 nv, float eps, u32 is, G float *qk, G float *vv, G float *bg) {
#pragma clang fp contract(off)
  const u32 wg = wgid(), th = tid(), w = th >> 5, l = lane();
  const u32 n_heads = 2u * nk + nv, inner = nv * 128u;
  if (wg >= n_heads || T == 0u) return;
  const u32 c_base = wg * 128u;

  f4 wc[4];
  float x1[4], x2[4], x3[4];
  const u32 per = (T + 7u) >> 3;
  const u32 tb = w * per;
  const u32 te = tb + per < T ? tb + per : T;

#pragma unroll
  for (u32 q = 0; q < 4u; q++) {
    const u32 c = c_base + 32u * q + l;
    wc[q] = *(const G f4 *)(cw + c * 4u);
    if (tb < te) {
      x3[q] = tb >= 3u ? in[(unsigned long)(tb - 3u) * is + c]
                       : (tb == 2u ? (pos >= 1u ? ring[(unsigned long)((pos - 1u) & (GDN_RING - 1u)) * cd + c] : 0.0f)
                                   : (tb == 1u ? (pos >= 2u ? ring[(unsigned long)((pos - 2u) & (GDN_RING - 1u)) * cd + c] : 0.0f)
                                               : (pos >= 3u ? ring[(unsigned long)((pos - 3u) & (GDN_RING - 1u)) * cd + c] : 0.0f)));
      x2[q] = tb >= 2u ? in[(unsigned long)(tb - 2u) * is + c]
                       : (tb == 1u ? (pos >= 1u ? ring[(unsigned long)((pos - 1u) & (GDN_RING - 1u)) * cd + c] : 0.0f)
                                   : (pos >= 2u ? ring[(unsigned long)((pos - 2u) & (GDN_RING - 1u)) * cd + c] : 0.0f));
      x1[q] = tb >= 1u ? in[(unsigned long)(tb - 1u) * is + c]
                       : (pos >= 1u ? ring[(unsigned long)((pos - 1u) & (GDN_RING - 1u)) * cd + c] : 0.0f);
    }
  }

  for (u32 t = tb; t < te; t++) {
    float y4[4], ss = 0.0f;
#pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      const u32 c = c_base + 32u * q + l;
      const float x0 = in[(unsigned long)t * is + c];
      const float acc = ((x3[q] * wc[q].x + x2[q] * wc[q].y) + x1[q] * wc[q].z) + x0 * wc[q].w;
      x3[q] = x2[q];
      x2[q] = x1[q];
      x1[q] = x0;
      const float y = acc / (1.0f + __builtin_expf(-acc));
      y4[q] = y;
      ss += y * y;
    }
    if (wg < 2u * nk) {
      const u32 isk = wg >= nk ? 1u : 0u, kh = isk ? (wg - nk) : wg;
      ss = wave_sum_all(ss);
      const float r = (1.0f / __builtin_sqrtf(ss + eps)) * (isk ? 1.0f : (1.0f / __builtin_sqrtf(128.0f)));
      G float *dst = qk + ((unsigned long)t * nk + kh) * 256u + isk * 128u;
#pragma unroll
      for (u32 q = 0; q < 4u; q++) dst[32u * q + l] = y4[q] * r;
    } else {
      const u32 hv = wg - 2u * nk;
      G float *dst = vv + (unsigned long)t * inner + hv * 128u;
#pragma unroll
      for (u32 q = 0; q < 4u; q++) dst[32u * q + l] = y4[q];
    }
  }

  if (wg >= 2u * nk) {
    const u32 hv = wg - 2u * nk;
    const float dtb_h = dtb[hv], sa_h = sa[hv];
    for (u32 t = th; t < T; t += NT) {
      const G float *it = in + (unsigned long)t * is;
      const float al = it[cd + inner + nv + hv] + dtb_h;
      const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
      bg[((unsigned long)t * nv + hv) * 2u] = 1.0f / (1.0f + __builtin_expf(-it[cd + inner + hv]));
      bg[((unsigned long)t * nv + hv) * 2u + 1u] = sp * sa_h;
    }
  }

  barrier();
  const u32 nr = T < 3u ? T : 3u;
  if (w < nr) {
    const u32 tw = T - nr + w;
    G float *rdst = ring + (unsigned long)((pos + tw) & (GDN_RING - 1u)) * cd + c_base;
    const G float *rsrc = in + (unsigned long)tw * is + c_base;
#pragma unroll
    for (u32 q = 0; q < 4u; q++) rdst[32u * q + l] = rsrc[32u * q + l];
  }
}

/* 2. Chunked WY representation using BF16-pair WMMA (GC = 32):
 *    Grid: nv * ((T + 31) / 32) workgroups (drop-in signature & buffer match for ie_gdn_wy).
 *    Waves 0..2 compute lower-triangular tiles (0,0), (1,0), (1,1) of K*K^T;
 *    Waves 3..5 compute lower-triangular tiles (0,0), (1,0), (1,1) of Q*K^T;
 *    Wave 6 zeroes the upper-right (0,1) tile of Mb;
 *    All 256 threads solve (I + L)^-1 [beta*V | beta*gamma*K] -> U, W in FP32. */
typedef union {
  struct {
    __bf16 qh[GC][136];
    __bf16 ql[GC][136];
  } q;
  float L[GC][GC + 4u];
} gw_wy_u_t;

static LDS __bf16 gw_wy_kh[GC][136] __attribute__((aligned(16)));
static LDS __bf16 gw_wy_kl[GC][136] __attribute__((aligned(16)));
static LDS gw_wy_u_t gw_wy_u __attribute__((aligned(16)));
static LDS float gw_wy_G[GC], gw_wy_b[GC], gw_wy_lg[GC];

KERNEL ie_gdn_wy_wmma(const G float *qk, const G float *vv, const G float *bg, G float *U, G float *W, G float *Mb,
                      G float *Gc, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() % nv, b = wgid() / nv, t0 = b * GC, n = T - t0 < GC ? T - t0 : GC;
  const u32 kh = h % nk, th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;

  {
    f4 q4[4], k4[4];
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5;
      const G float *src = qk + ((unsigned long)(t0 + r) * nk + kh) * 256u + 4u * (e & 31u);
      q4[m] = r < n ? *(const G f4 *)src : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      k4[m] = r < n ? *(const G f4 *)(src + 128u) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
    }
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      gw_u2 qhi, qlo, khi, klo;
      gw_split_f4(q4[m], &qhi, &qlo);
      gw_split_f4(k4[m], &khi, &klo);
      *(LDSP gw_u2 *)&gw_wy_u.q.qh[r][c4] = qhi;
      *(LDSP gw_u2 *)&gw_wy_u.q.ql[r][c4] = qlo;
      *(LDSP gw_u2 *)&gw_wy_kh[r][c4] = khi;
      *(LDSP gw_u2 *)&gw_wy_kl[r][c4] = klo;
    }
  }
  if (th < GC) {
    gw_wy_b[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u] : 0.0f;
    gw_wy_lg[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u + 1u] : 0.0f;
  }
  lbarrier();
  if (th < GC) {
    float G0 = 0.0f;
    for (u32 r = 0; r <= th; r++) G0 += gw_wy_lg[r];
    gw_wy_G[th] = G0;
    if (th < n) Gc[(unsigned long)(t0 + th) * nv + h] = G0;
  }
  lbarrier();

  gw_f8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const u32 is_qk = w >= 3u ? 1u : 0u;
  const u32 ti = is_qk ? (w - 3u) : w;
  const u32 tr = ti >= 1u ? 1u : 0u, tc = ti == 2u ? 1u : 0u;
  if (w < 6u && (tr == 0u || n > 16u)) {
    const LDSP __bf16 (*ah_p)[136] = is_qk ? (const LDSP __bf16 (*)[136])gw_wy_u.q.qh : (const LDSP __bf16 (*)[136])gw_wy_kh;
    const LDSP __bf16 (*al_p)[136] = is_qk ? (const LDSP __bf16 (*)[136])gw_wy_u.q.ql : (const LDSP __bf16 (*)[136])gw_wy_kl;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++) {
#if defined(__GFX11__) /* native operands (lane: row l % 16, all 16 K); acc in the gfx11 C layout (rows 2 v + hl) */
      acc = gw11_pair(gw11_a(&ah_p[16u * tr + rl][16u * kd]), gw11_a(&al_p[16u * tr + rl][16u * kd]),
                      gw11_a(&gw_wy_kh[16u * tc + rl][16u * kd]), gw11_a(&gw_wy_kl[16u * tc + rl][16u * kd]), acc);
#else
      const gw_bf8 ah = *(const LDSP gw_bf8 *)&ah_p[16u * tr + rl][16u * kd + 8u * hl];
      const gw_bf8 al = *(const LDSP gw_bf8 *)&al_p[16u * tr + rl][16u * kd + 8u * hl];
      const gw_bf8 bh = *(const LDSP gw_bf8 *)&gw_wy_kh[16u * tc + rl][16u * kd + 8u * hl];
      const gw_bf8 bl = *(const LDSP gw_bf8 *)&gw_wy_kl[16u * tc + rl][16u * kd + 8u * hl];
      acc = gw_wmma_pair(ah, al, bh, bl, acc);
#endif
    }
  }
  lbarrier(); /* gw_wy_u.q reads complete before gw_wy_u.L writes */

  G float *Mb_h = Mb + ((unsigned long)b * nv + h) * GC * GC;
#if defined(__GFX11__)
#define GW_ROW(v) (2u * (v) + hl) /* row of acc element v within its tile */
#else
#define GW_ROW(v) (8u * hl + (v))
#endif
  if (w < 3u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 16u * tr + GW_ROW(v);
      const float dec = (r < n && c < r) ? __builtin_expf(gw_wy_G[r] - gw_wy_G[c]) : 0.0f;
      gw_wy_u.L[r][c] = (r < n && c < r) ? gw_wy_b[r] * dec * acc[v] : 0.0f;
    }
  } else if (w < 6u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 16u * tr + GW_ROW(v);
      const float dec = (r < n && c <= r) ? __builtin_expf(gw_wy_G[r] - gw_wy_G[c]) : 0.0f;
      Mb_h[r * GC + c] = dec * acc[v];
    }
  } else if (w == 6u) {
    const u32 c = 16u + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 8u * hl + v;
      Mb_h[r * GC + c] = 0.0f;
    }
  }
#undef GW_ROW
  lbarrier();

  /* Forward substitution (I + L)^-1 [beta*V | beta*gamma*K], 1 column per thread in FP32 */
  float x[GC];
  const int isw = th >= 128u;
  const u32 j = th & 127u;
#pragma unroll
  for (u32 r = 0; r < GC; r++) {
    x[r] = 0.0f;
    if (r < n) {
      const float kv_r = isw ? qk[((unsigned long)(t0 + r) * nk + kh) * 256u + 128u + j]
                             : vv[((unsigned long)(t0 + r) * nv + h) * 128u + j];
      float rhs = gw_wy_b[r] * (isw ? (__builtin_expf(gw_wy_G[r]) * kv_r) : kv_r);
#pragma unroll
      for (u32 c = 0; c < r; c++) rhs -= gw_wy_u.L[r][c] * x[c];
      x[r] = rhs;
      (isw ? W : U)[((unsigned long)(t0 + r) * nv + h) * 128u + j] = rhs;
    }
  }
}

/* 3. Inter-chunk sequential recurrence + output projection + fused ie_gnorm + Q8_0:
 *    Grid: nv workgroups (1 WG per value head h; wave w owns value cols 16*w .. 16*w+15).
 *    Lane (hl = l>>4, rl = l&15) holds st[kd][e] = S[16*kd + 8*hl + e][16*w + rl]
 *    (64 VGPRs/lane), matching the B-operand & D-accumulator layout of gfx12 WMMA
 *    so S0, Delta, and Delta_tilde never stage to LDS.
 *    If nw != NULL, fuses ie_gnorm (RMSNorm(o) * nw * SiLU(z)) + quant_wave Q8_0,
 *    skipping global FP32 writes when out == NULL (dead_b). If nw == NULL, writes
 *    raw pre-gnorm O to out (compatible with IE_GDN_CHECK=1). */
typedef union {
  struct {
    __bf16 wh[GC][136];
    __bf16 wl[GC][136];
  } w;
  struct {
    __bf16 kth[128][40];
    __bf16 ktl[128][40];
  } kt;
  float o[GC][132];
} gw_sq_u1_t;

static LDS gw_sq_u1_t gw_sq_u1 __attribute__((aligned(16)));
static LDS __bf16 gw_sq_qh[GC][136] __attribute__((aligned(16)));
static LDS __bf16 gw_sq_ql[GC][136] __attribute__((aligned(16)));
static LDS __bf16 gw_sq_mh[GC][40] __attribute__((aligned(16)));
static LDS __bf16 gw_sq_ml[GC][40] __attribute__((aligned(16)));
static LDS float gw_sq_G[GC];

#if defined(__GFX11__)
/* gfx11: the same kernel on the native WMMA layouts, without the operand and accumulator swaps of
 * ie_wmma_compat.h. The state, Delta and O tiles stay in the gfx11 C/D layout (lane l: column 16 w + (l & 15),
 * element e: row 2e + (l >> 4)); a tile used as the B operand (K = its 16 rows) is rebuilt per lane by gw11_b, and
 * the A operands (lane: row l & 15 with all 16 K, both half-waves alike) come from LDS. Every product has the
 * operands and K order of the gfx12 kernel, so the results are bitwise the same. Tile 1 (rows 16..31 of the chunk)
 * is computed even when n <= 16: its W, Q, K^T rows are staged as zeros and its outputs are not stored, and
 * without the branches LLVM cannot gather the eight tile-1 blocks after the loop (all eight B operands live). */
KERNEL ie_gdn_seq_wmma_gnorm(const G float *qk, const G float *U, const G float *W, const G float *Mb,
                             const G float *Gc, const G float *in, const G float *nw, G float *out, G u8 *oq,
                             u32 cd, float eps, u32 is, u32 os, u32 qs,
                             G float *S, u32 c, u32 ns, u32 pos, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid();
  if (h >= nv || T == 0u) return;
  const u32 kh = h % nk, th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 col = 16u * w + rl;
  const u32 s0 = hl ? 0x01000504u : 0x05040100u, s1 = hl ? 0x03020706u : 0x07060302u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const unsigned long wrs = (unsigned long)nv * 128u, qrs = (unsigned long)nk * 256u;
  const int st_f16 = (ns & 0x80000000u) != 0u;
  ns &= 0x7FFFFFFFu;
  gw_f8 st[8];
  if (st_f16) {
    const G f16 *Sph = (const G f16 *)S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        st[kd][e] = pos ? (float)Sph[(16u * kd + 2u * e + hl) * 128u + col] : 0.0f;
  } else {
    const G float *Sp = S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        st[kd][e] = pos ? Sp[(16u * kd + 2u * e + hl) * 128u + col] : 0.0f;
  }

  float nw_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (nw) {
#pragma unroll
    for (u32 q = 0; q < 4u; q++) nw_q[q] = nw[32u * q + l];
  }

  for (u32 b = 0, t0 = 0; t0 < T; b++, t0 += GC) {
    const u32 n = T - t0 < GC ? T - t0 : GC;
    /* opaque copies of the thread/lane numbers: the per-lane addresses are computed in the loop, not kept in
     * registers across it */
    u32 tho = th, rlo = rl, hlo = hl;
    __asm__ volatile("" : "+v"(tho), "+v"(rlo), "+v"(hlo));
    const u32 th = tho, rl = rlo, hl = hlo, col = 16u * w + rlo;

    /* Stage W, Q, M (BF16-pair) + Gc into LDS, and preload U into VGPRs */
    {
      f4 w4[4], q4[4];
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        w4[m] = r < n ? *(const G f4 *)(W + (unsigned long)(t0 + r) * wrs + h * 128u + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
        q4[m] = r < n ? *(const G f4 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      }
      const u32 mr = th >> 3, mc4 = 4u * (th & 7u);
      const f4 mv = *(const G f4 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
      const float gv = th < n ? Gc[(unsigned long)(t0 + th) * nv + h] : 0.0f;

#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        gw_u2 whi, wlo, qhi, qlo;
        gw_split_f4(w4[m], &whi, &wlo);
        gw_split_f4(q4[m], &qhi, &qlo);
        *(LDSP gw_u2 *)&gw_sq_u1.w.wh[r][c4] = whi;
        *(LDSP gw_u2 *)&gw_sq_u1.w.wl[r][c4] = wlo;
        *(LDSP gw_u2 *)&gw_sq_qh[r][c4] = qhi;
        *(LDSP gw_u2 *)&gw_sq_ql[r][c4] = qlo;
      }
      {
        gw_u2 mhi, mlo;
        gw_split_f4(mv, &mhi, &mlo);
        *(LDSP gw_u2 *)&gw_sq_mh[mr][mc4] = mhi;
        *(LDSP gw_u2 *)&gw_sq_ml[mr][mc4] = mlo;
      }
      if (th < GC) gw_sq_G[th] = gv;
    }

    gw_f8 u_reg[2];
#pragma unroll
    for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * mt + 2u * v + hl;
        u_reg[mt][v] = rt < n ? U[(unsigned long)(t0 + rt) * wrs + h * 128u + col] : 0.0f;
      }

    lbarrier();

    /* W * S0 and Q * S0 directly from st[kd] registers */
    gw_f8 ws[2] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                   {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    gw_f8 qs_acc[2] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++) {
      gw_s16 sh, sl;
      gw11_b(st[kd], s0, s1, &sh, &sl);
      ws[0] = gw11_pair(gw11_a(&gw_sq_u1.w.wh[rl][16u * kd]), gw11_a(&gw_sq_u1.w.wl[rl][16u * kd]), sh, sl, ws[0]);
      qs_acc[0] = gw11_pair(gw11_a(&gw_sq_qh[rl][16u * kd]), gw11_a(&gw_sq_ql[rl][16u * kd]), sh, sl, qs_acc[0]);
      {
        ws[1] = gw11_pair(gw11_a(&gw_sq_u1.w.wh[16u + rl][16u * kd]), gw11_a(&gw_sq_u1.w.wl[16u + rl][16u * kd]), sh, sl,
                          ws[1]);
        qs_acc[1] = gw11_pair(gw11_a(&gw_sq_qh[16u + rl][16u * kd]), gw11_a(&gw_sq_ql[16u + rl][16u * kd]), sh, sl,
                              qs_acc[1]);
      }
    }

    /* Delta = U - W * S0 */
    gw_f8 d_reg[2], o_acc[2];
    gw_s16 dh[2], dl[2];
#pragma unroll
    for (u32 mt = 0; mt < 2u; mt++) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * mt + 2u * v + hl;
        const float gl = gw_sq_G[rt];
        d_reg[mt][v] = rt < n ? (u_reg[mt][v] - ws[mt][v]) : 0.0f;
        o_acc[mt][v] = rt < n ? (__builtin_expf(gl) * qs_acc[mt][v]) : 0.0f;
      }
      gw11_b(d_reg[mt], s0, s1, &dh[mt], &dl[mt]);
    }

    /* O = diag(gamma) Q S0 + M * Delta (M is lower-triangular: (0,0), (1,0), (1,1)) */
    o_acc[0] = gw11_pair(gw11_a(&gw_sq_mh[rl][0]), gw11_a(&gw_sq_ml[rl][0]), dh[0], dl[0], o_acc[0]);
    {
      o_acc[1] = gw11_pair(gw11_a(&gw_sq_mh[16u + rl][0]), gw11_a(&gw_sq_ml[16u + rl][0]), dh[0], dl[0], o_acc[1]);
      o_acc[1] = gw11_pair(gw11_a(&gw_sq_mh[16u + rl][16u]), gw11_a(&gw_sq_ml[16u + rl][16u]), dh[1], dl[1], o_acc[1]);
    }

    /* Rescale Delta_tilde = diag(gamma_n / gamma) * Delta in registers */
    const float Gn = gw_sq_G[n - 1u], eg = __builtin_expf(Gn);
#pragma unroll
    for (u32 kt = 0; kt < 2u; kt++) {
      gw_f8 d_sc;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * kt + 2u * v + hl;
        d_sc[v] = rt < n ? (__builtin_expf(Gn - gw_sq_G[rt]) * d_reg[kt][v]) : 0.0f;
      }
      gw11_b(d_sc, s0, s1, &dh[kt], &dl[kt]);
    }

    lbarrier(); /* W reads complete before K^T stages into gw_sq_u1.kt */

    /* Stage K^T [128][32] into gw_sq_u1.kt */
    {
      f4 k4[4];
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        k4[m] = r < n ? *(const G f4 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + 128u + c4)
                      : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      }
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        __bf16 kh0, kl0, kh1, kl1, kh2, kl2, kh3, kl3;
        gw_split_scalar(k4[m].x, &kh0, &kl0);
        gw_split_scalar(k4[m].y, &kh1, &kl1);
        gw_split_scalar(k4[m].z, &kh2, &kl2);
        gw_split_scalar(k4[m].w, &kh3, &kl3);
        gw_sq_u1.kt.kth[c4 + 0u][r] = kh0, gw_sq_u1.kt.ktl[c4 + 0u][r] = kl0;
        gw_sq_u1.kt.kth[c4 + 1u][r] = kh1, gw_sq_u1.kt.ktl[c4 + 1u][r] = kl1;
        gw_sq_u1.kt.kth[c4 + 2u][r] = kh2, gw_sq_u1.kt.ktl[c4 + 2u][r] = kl2;
        gw_sq_u1.kt.kth[c4 + 3u][r] = kh3, gw_sq_u1.kt.ktl[c4 + 3u][r] = kl3;
      }
    }
    lbarrier();

    /* S_new = gamma_n * S0 + K^T * Delta_tilde (accumulates directly into st[kd]) */
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++) {
      st[kd] *= eg;
      st[kd] = gw11_pair(gw11_a(&gw_sq_u1.kt.kth[16u * kd + rl][0]), gw11_a(&gw_sq_u1.kt.ktl[16u * kd + rl][0]), dh[0],
                         dl[0], st[kd]);
      st[kd] = gw11_pair(gw11_a(&gw_sq_u1.kt.kth[16u * kd + rl][16u]), gw11_a(&gw_sq_u1.kt.ktl[16u * kd + rl][16u]),
                         dh[1], dl[1], st[kd]);
    }

    if (!nw) {
      if (out) {
#pragma unroll
        for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
          for (u32 v = 0; v < 8u; v++) {
            const u32 rt = 16u * mt + 2u * v + hl;
            if (rt < n) out[(unsigned long)(t0 + rt) * os + h * 128u + col] = o_acc[mt][v];
          }
      }
      lbarrier();
    } else {
      lbarrier(); /* K^T reads complete before O stages into gw_sq_u1.o */
#pragma unroll
      for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
        for (u32 v = 0; v < 8u; v++) gw_sq_u1.o[16u * mt + 2u * v + hl][col] = o_acc[mt][v];
      lbarrier();

      const u32 nb_tot = (nv * 128u) >> 5;
      for (u32 rt = w; rt < n; rt += 8u) {
        float ov[4], s2 = 0.0f;
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          ov[q] = gw_sq_u1.o[rt][32u * q + l];
          s2 += ov[q] * ov[q];
        }
        s2 = wave_sum_all(s2);
        const int sig_z = eps < 0.0f;
        const float aeps = sig_z ? -eps : eps;
        const float r = 1.0f / __builtin_sqrtf(s2 / 128.0f + aeps);
        const G float *in_z = in + (unsigned long)(t0 + rt) * is + cd + h * 128u;
        G float *out_r = out ? (out + (unsigned long)(t0 + rt) * os + h * 128u) : (G float *)0;
        G u8 *oq_r = oq ? (oq + (unsigned long)(t0 + rt) * qs) : (G u8 *)0;
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          const u32 jj = 32u * q + l;
          const float z = in_z[jj];
          const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
          const float y = ov[q] * r * nw_q[q] * zg;
          if (out_r) out_r[jj] = y;
          if (oq_r) quant_wave(y, (h * 128u + 32u * q) >> 5, oq_r, nb_tot);
        }
      }
      lbarrier();
    }
  }

  if (st_f16) {
    G f16 *Swh = (G f16 *)S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        Swh[(16u * kd + 2u * e + hl) * 128u + col] = (f16)st[kd][e];
  } else {
    G float *Sw = S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        Sw[(16u * kd + 2u * e + hl) * 128u + col] = st[kd][e];
  }
}
#else
KERNEL ie_gdn_seq_wmma_gnorm(const G float *qk, const G float *U, const G float *W, const G float *Mb,
                             const G float *Gc, const G float *in, const G float *nw, G float *out, G u8 *oq,
                             u32 cd, float eps, u32 is, u32 os, u32 qs,
                             G float *S, u32 c, u32 ns, u32 pos, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid();
  if (h >= nv || T == 0u) return;
  const u32 kh = h % nk, th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 col = 16u * w + rl;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const unsigned long wrs = (unsigned long)nv * 128u, qrs = (unsigned long)nk * 256u;
  const int st_f16 = (ns & 0x80000000u) != 0u;
  ns &= 0x7FFFFFFFu;
  gw_f8 st[8];
  if (st_f16) {
    const G f16 *Sph = (const G f16 *)S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        st[kd][e] = pos ? (float)Sph[(16u * kd + 8u * hl + e) * 128u + col] : 0.0f;
  } else {
    const G float *Sp = S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        st[kd][e] = pos ? Sp[(16u * kd + 8u * hl + e) * 128u + col] : 0.0f;
  }

  float nw_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (nw) {
#pragma unroll
    for (u32 q = 0; q < 4u; q++) nw_q[q] = nw[32u * q + l];
  }

  for (u32 b = 0, t0 = 0; t0 < T; b++, t0 += GC) {
    const u32 n = T - t0 < GC ? T - t0 : GC;

    /* Stage W, Q, M (BF16-pair) + Gc into LDS, and preload U into VGPRs */
    {
      f4 w4[4], q4[4];
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        w4[m] = r < n ? *(const G f4 *)(W + (unsigned long)(t0 + r) * wrs + h * 128u + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
        q4[m] = r < n ? *(const G f4 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      }
      const u32 mr = th >> 3, mc4 = 4u * (th & 7u);
      const f4 mv = *(const G f4 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
      const float gv = th < n ? Gc[(unsigned long)(t0 + th) * nv + h] : 0.0f;

#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        gw_u2 whi, wlo, qhi, qlo;
        gw_split_f4(w4[m], &whi, &wlo);
        gw_split_f4(q4[m], &qhi, &qlo);
        *(LDSP gw_u2 *)&gw_sq_u1.w.wh[r][c4] = whi;
        *(LDSP gw_u2 *)&gw_sq_u1.w.wl[r][c4] = wlo;
        *(LDSP gw_u2 *)&gw_sq_qh[r][c4] = qhi;
        *(LDSP gw_u2 *)&gw_sq_ql[r][c4] = qlo;
      }
      {
        gw_u2 mhi, mlo;
        gw_split_f4(mv, &mhi, &mlo);
        *(LDSP gw_u2 *)&gw_sq_mh[mr][mc4] = mhi;
        *(LDSP gw_u2 *)&gw_sq_ml[mr][mc4] = mlo;
      }
      if (th < GC) gw_sq_G[th] = gv;
    }

    gw_f8 u_reg[2];
#pragma unroll
    for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * mt + 8u * hl + v;
        u_reg[mt][v] = rt < n ? U[(unsigned long)(t0 + rt) * wrs + h * 128u + col] : 0.0f;
      }

    lbarrier();

    /* W * S0 and Q * S0 directly from st[kd] registers */
    gw_f8 ws[2] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                   {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    gw_f8 qs_acc[2] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++) {
      gw_bf8 sh, sl;
      gw_split_f8(st[kd], &sh, &sl);
      {
        const gw_bf8 wh0 = *(const LDSP gw_bf8 *)&gw_sq_u1.w.wh[rl][16u * kd + 8u * hl];
        const gw_bf8 wl0 = *(const LDSP gw_bf8 *)&gw_sq_u1.w.wl[rl][16u * kd + 8u * hl];
        const gw_bf8 qh0 = *(const LDSP gw_bf8 *)&gw_sq_qh[rl][16u * kd + 8u * hl];
        const gw_bf8 ql0 = *(const LDSP gw_bf8 *)&gw_sq_ql[rl][16u * kd + 8u * hl];
        ws[0] = gw_wmma_pair(wh0, wl0, sh, sl, ws[0]);
        qs_acc[0] = gw_wmma_pair(qh0, ql0, sh, sl, qs_acc[0]);
      }
      if (n > 16u) {
        const gw_bf8 wh1 = *(const LDSP gw_bf8 *)&gw_sq_u1.w.wh[16u + rl][16u * kd + 8u * hl];
        const gw_bf8 wl1 = *(const LDSP gw_bf8 *)&gw_sq_u1.w.wl[16u + rl][16u * kd + 8u * hl];
        const gw_bf8 qh1 = *(const LDSP gw_bf8 *)&gw_sq_qh[16u + rl][16u * kd + 8u * hl];
        const gw_bf8 ql1 = *(const LDSP gw_bf8 *)&gw_sq_ql[16u + rl][16u * kd + 8u * hl];
        ws[1] = gw_wmma_pair(wh1, wl1, sh, sl, ws[1]);
        qs_acc[1] = gw_wmma_pair(qh1, ql1, sh, sl, qs_acc[1]);
      }
    }

    /* Delta = U - W * S0 (already in B-operand layout for M * Delta!) */
    gw_f8 d_reg[2], o_acc[2];
    gw_bf8 dh[2], dl[2];
#pragma unroll
    for (u32 mt = 0; mt < 2u; mt++) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * mt + 8u * hl + v;
        const float gl = gw_sq_G[rt];
        d_reg[mt][v] = rt < n ? (u_reg[mt][v] - ws[mt][v]) : 0.0f;
        o_acc[mt][v] = rt < n ? (__builtin_expf(gl) * qs_acc[mt][v]) : 0.0f;
      }
      gw_split_f8(d_reg[mt], &dh[mt], &dl[mt]);
    }

    /* O = diag(gamma) Q S0 + M * Delta (M is lower-triangular: (0,0), (1,0), (1,1)) */
    {
      const gw_bf8 mh00 = *(const LDSP gw_bf8 *)&gw_sq_mh[rl][8u * hl];
      const gw_bf8 ml00 = *(const LDSP gw_bf8 *)&gw_sq_ml[rl][8u * hl];
      o_acc[0] = gw_wmma_pair(mh00, ml00, dh[0], dl[0], o_acc[0]);
      if (n > 16u) {
        const gw_bf8 mh10 = *(const LDSP gw_bf8 *)&gw_sq_mh[16u + rl][8u * hl];
        const gw_bf8 ml10 = *(const LDSP gw_bf8 *)&gw_sq_ml[16u + rl][8u * hl];
        const gw_bf8 mh11 = *(const LDSP gw_bf8 *)&gw_sq_mh[16u + rl][16u + 8u * hl];
        const gw_bf8 ml11 = *(const LDSP gw_bf8 *)&gw_sq_ml[16u + rl][16u + 8u * hl];
        o_acc[1] = gw_wmma_pair(mh10, ml10, dh[0], dl[0], o_acc[1]);
        o_acc[1] = gw_wmma_pair(mh11, ml11, dh[1], dl[1], o_acc[1]);
      }
    }

    /* Rescale Delta_tilde = diag(gamma_n / gamma) * Delta in registers */
    const float Gn = gw_sq_G[n - 1u], eg = __builtin_expf(Gn);
#pragma unroll
    for (u32 kt = 0; kt < 2u; kt++) {
      gw_f8 d_sc;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * kt + 8u * hl + v;
        d_sc[v] = rt < n ? (__builtin_expf(Gn - gw_sq_G[rt]) * d_reg[kt][v]) : 0.0f;
      }
      gw_split_f8(d_sc, &dh[kt], &dl[kt]);
    }

    lbarrier(); /* W reads complete before K^T stages into gw_sq_u1.kt */

    /* Stage K^T [128][32] into gw_sq_u1.kt */
    {
      f4 k4[4];
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        k4[m] = r < n ? *(const G f4 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + 128u + c4)
                      : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      }
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        __bf16 kh0, kl0, kh1, kl1, kh2, kl2, kh3, kl3;
        gw_split_scalar(k4[m].x, &kh0, &kl0);
        gw_split_scalar(k4[m].y, &kh1, &kl1);
        gw_split_scalar(k4[m].z, &kh2, &kl2);
        gw_split_scalar(k4[m].w, &kh3, &kl3);
        gw_sq_u1.kt.kth[c4 + 0u][r] = kh0, gw_sq_u1.kt.ktl[c4 + 0u][r] = kl0;
        gw_sq_u1.kt.kth[c4 + 1u][r] = kh1, gw_sq_u1.kt.ktl[c4 + 1u][r] = kl1;
        gw_sq_u1.kt.kth[c4 + 2u][r] = kh2, gw_sq_u1.kt.ktl[c4 + 2u][r] = kl2;
        gw_sq_u1.kt.kth[c4 + 3u][r] = kh3, gw_sq_u1.kt.ktl[c4 + 3u][r] = kl3;
      }
    }
    lbarrier();

    /* S_new = gamma_n * S0 + K^T * Delta_tilde (accumulates directly into st[kd]) */
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++) {
      st[kd] *= eg;
      {
        const gw_bf8 kh0 = *(const LDSP gw_bf8 *)&gw_sq_u1.kt.kth[16u * kd + rl][8u * hl];
        const gw_bf8 kl0 = *(const LDSP gw_bf8 *)&gw_sq_u1.kt.ktl[16u * kd + rl][8u * hl];
        st[kd] = gw_wmma_pair(kh0, kl0, dh[0], dl[0], st[kd]);
      }
      if (n > 16u) {
        const gw_bf8 kh1 = *(const LDSP gw_bf8 *)&gw_sq_u1.kt.kth[16u * kd + rl][16u + 8u * hl];
        const gw_bf8 kl1 = *(const LDSP gw_bf8 *)&gw_sq_u1.kt.ktl[16u * kd + rl][16u + 8u * hl];
        st[kd] = gw_wmma_pair(kh1, kl1, dh[1], dl[1], st[kd]);
      }
    }

    if (!nw) {
      if (out) {
#pragma unroll
        for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
          for (u32 v = 0; v < 8u; v++) {
            const u32 rt = 16u * mt + 8u * hl + v;
            if (rt < n) out[(unsigned long)(t0 + rt) * os + h * 128u + col] = o_acc[mt][v];
          }
      }
      lbarrier();
    } else {
      lbarrier(); /* K^T reads complete before O stages into gw_sq_u1.o */
#pragma unroll
      for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
        for (u32 v = 0; v < 8u; v++) {
          const u32 rt = 16u * mt + 8u * hl + v;
          gw_sq_u1.o[rt][col] = o_acc[mt][v];
        }
      lbarrier();

      const u32 nb_tot = (nv * 128u) >> 5;
      for (u32 rt = w; rt < n; rt += 8u) {
        float ov[4], s2 = 0.0f;
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          ov[q] = gw_sq_u1.o[rt][32u * q + l];
          s2 += ov[q] * ov[q];
        }
        s2 = wave_sum_all(s2);
        const int sig_z = eps < 0.0f;
        const float aeps = sig_z ? -eps : eps;
        const float r = 1.0f / __builtin_sqrtf(s2 / 128.0f + aeps);
        const G float *in_z = in + (unsigned long)(t0 + rt) * is + cd + h * 128u;
        G float *out_r = out ? (out + (unsigned long)(t0 + rt) * os + h * 128u) : (G float *)0;
        G u8 *oq_r = oq ? (oq + (unsigned long)(t0 + rt) * qs) : (G u8 *)0;
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          const u32 jj = 32u * q + l;
          const float z = in_z[jj];
          const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
          const float y = ov[q] * r * nw_q[q] * zg;
          if (out_r) out_r[jj] = y;
          if (oq_r) quant_wave(y, (h * 128u + 32u * q) >> 5, oq_r, nb_tot);
        }
      }
      lbarrier();
    }
  }

  if (st_f16) {
    G f16 *Swh = (G f16 *)S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        Swh[(16u * kd + 8u * hl + e) * 128u + col] = (f16)st[kd][e];
  } else {
    G float *Sw = S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        Sw[(16u * kd + 8u * hl + e) * 128u + col] = st[kd][e];
  }
}
#endif /* __GFX11__ */


#if defined(__GFX11__)
static inline __attribute__((always_inline)) __bf16 gw11_f1_bf16(float x) {
  const u16 hu = (u16)(gw_rne_bf16_hi32(x) >> 16);
  return __builtin_bit_cast(__bf16, hu);
}

static inline __attribute__((always_inline)) gw_u2 gw11_f4_bf16(f4 x) {
  const u32 h0 = gw_rne_bf16_hi32(x.x), h1 = gw_rne_bf16_hi32(x.y);
  const u32 h2 = gw_rne_bf16_hi32(x.z), h3 = gw_rne_bf16_hi32(x.w);
  return (gw_u2){(h0 >> 16) | h1, (h2 >> 16) | h3};
}

static inline __attribute__((always_inline)) gw_s16 gw11_b_bf16(gw_f8 x, u32 s0, u32 s1) {
  gw_u8v oh;
#pragma unroll
  for (u32 i = 0; i < 4u; i++) {
    const u32 ah = gw_rne_bf16_hi32(x[2u * i]), bh = gw_rne_bf16_hi32(x[2u * i + 1u]);
    const u32 ph = (ah >> 16) | bh;
    const u32 qh = iwc_xhalf(ph);
    oh[2u * i] = __builtin_amdgcn_perm(qh, ph, s0);
    oh[2u * i + 1u] = __builtin_amdgcn_perm(qh, ph, s1);
  }
  return __builtin_bit_cast(gw_s16, oh);
}

static inline __attribute__((always_inline)) gw_f8 gw11_bf16_wmma(gw_s16 a, gw_s16 b, gw_f8 acc) {
  acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
  __asm__ volatile("" : "+v"(acc));
  return acc;
}

typedef union {
  __bf16 q[GC][136];
  float L[GC][GC + 4u];
} gw_wyb_u_t;

static LDS __bf16 gw_wyb_k[GC][136] __attribute__((aligned(16)));
static LDS gw_wyb_u_t gw_wyb_u __attribute__((aligned(16)));
static LDS float gw_wyb_G[GC], gw_wyb_b[GC], gw_wyb_lg[GC], gw_wyb_be[GC];

KERNEL ie_gdn_wy_bf16(const G float *qk, const G float *vv, const G float *bg, G float *U, G float *W, G float *Mb,
                      G float *Gc, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() % nv, b = wgid() / nv, t0 = b * GC, n = T - t0 < GC ? T - t0 : GC;
  const u32 kh = h % nk, th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;

  {
    f4 q4[4], k4[4];
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5;
      const G float *src = qk + ((unsigned long)(t0 + r) * nk + kh) * 256u + 4u * (e & 31u);
      q4[m] = r < n ? *(const G f4 *)src : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      k4[m] = r < n ? *(const G f4 *)(src + 128u) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
    }
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      *(LDSP gw_u2 *)&gw_wyb_u.q[r][c4] = gw11_f4_bf16(q4[m]);
      *(LDSP gw_u2 *)&gw_wyb_k[r][c4] = gw11_f4_bf16(k4[m]);
    }
  }
  if (th < GC) {
    gw_wyb_b[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u] : 0.0f;
    gw_wyb_lg[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u + 1u] : 0.0f;
  }
  lbarrier();
  if (th < GC) {
    float G0 = 0.0f;
    for (u32 r = 0; r <= th; r++) G0 += gw_wyb_lg[r];
    gw_wyb_G[th] = G0;
    gw_wyb_be[th] = gw_wyb_b[th] * __builtin_expf(G0);
    if (th < n) Gc[(unsigned long)(t0 + th) * nv + h] = G0;
  }
  lbarrier();

  gw_f8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const u32 is_qk = w >= 3u ? 1u : 0u;
  const u32 ti = is_qk ? (w - 3u) : w;
  const u32 tr = ti >= 1u ? 1u : 0u, tc = ti == 2u ? 1u : 0u;
  if (w < 6u && (tr == 0u || n > 16u)) {
    const LDSP __bf16 (*ap)[136] = is_qk ? (const LDSP __bf16 (*)[136])gw_wyb_u.q : (const LDSP __bf16 (*)[136])gw_wyb_k;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
      acc = gw11_bf16_wmma(gw11_a(&ap[16u * tr + rl][16u * kd]), gw11_a(&gw_wyb_k[16u * tc + rl][16u * kd]), acc);
  }
  lbarrier();

  G float *Mb_h = Mb + ((unsigned long)b * nv + h) * GC * GC;
  if (w < 3u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c < r) ? __builtin_expf(gw_wyb_G[r] - gw_wyb_G[c]) : 0.0f;
      gw_wyb_u.L[r][c] = (r < n && c < r) ? gw_wyb_b[r] * dec * acc[v] : 0.0f;
    }
  } else if (w < 6u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c <= r) ? __builtin_expf(gw_wyb_G[r] - gw_wyb_G[c]) : 0.0f;
      Mb_h[r * GC + c] = dec * acc[v];
    }
  } else if (w == 6u) {
    const u32 c = 16u + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 8u * hl + v;
      Mb_h[r * GC + c] = 0.0f;
    }
  }
  lbarrier();

  /* Forward substitution (I + L)^-1 [beta*V | beta*gamma*K], 1 column per thread in FP32. */
  float x[GC];
  const int isw = th >= 128u;
  const u32 j = th & 127u;
#pragma unroll
  for (u32 r = 0; r < GC; r++) {
    x[r] = 0.0f;
    if (r < n) {
      const float kv_r = isw ? qk[((unsigned long)(t0 + r) * nk + kh) * 256u + 128u + j]
                             : vv[((unsigned long)(t0 + r) * nv + h) * 128u + j];
      float rhs = (isw ? gw_wyb_be[r] : gw_wyb_b[r]) * kv_r;
#pragma unroll
      for (u32 c = 0; c < r; c++) rhs -= gw_wyb_u.L[r][c] * x[c];
      x[r] = rhs;
      (isw ? W : U)[((unsigned long)(t0 + r) * nv + h) * 128u + j] = rhs;
    }
  }
}

/* 3-phase unioned LDS for single-pass BF16 GDN sequential recurrence: 20,224 B total (3 WGs/CU). */
typedef union {
  struct {
    __bf16 w[GC][136];
    __bf16 q[GC][136];
    __bf16 m[GC][40];
  } p1;
  __bf16 kt[128][40];
  float o[GC][132];
} gw_sqb_u_t;

static LDS gw_sqb_u_t gw_sqb_u __attribute__((aligned(16)));
static LDS float gw_sqb_eg[GC], gw_sqb_dg[GC];

KERNEL ie_gdn_seq_bf16(const G float *qk, const G float *U, const G float *W, const G float *Mb,
                       const G float *Gc, const G float *in, const G float *nw, G float *out, G u8 *oq,
                       u32 cd, float eps, u32 is, u32 os, u32 qs,
                       G float *S, u32 c, u32 ns, u32 pos, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid();
  if (h >= nv || T == 0u) return;
  const u32 kh = h % nk, th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 col = 16u * w + rl;
  const u32 s0 = hl ? 0x01000504u : 0x05040100u, s1 = hl ? 0x03020706u : 0x07060302u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const unsigned long wrs = (unsigned long)nv * 128u, qrs = (unsigned long)nk * 256u;
  const int st_f16 = (ns & 0x80000000u) != 0u;
  ns &= 0x7FFFFFFFu;
  gw_f8 st[8];
  if (st_f16) {
    const G f16 *Sph = (const G f16 *)S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        st[kd][e] = pos ? (float)Sph[(16u * kd + 2u * e + hl) * 128u + col] : 0.0f;
  } else {
    const G float *Sp = S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        st[kd][e] = pos ? Sp[(16u * kd + 2u * e + hl) * 128u + col] : 0.0f;
  }

  float nw_q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (nw) {
#pragma unroll
    for (u32 q = 0; q < 4u; q++) nw_q[q] = nw[32u * q + l];
  }

  for (u32 b = 0, t0 = 0; t0 < T; b++, t0 += GC) {
    const u32 n = T - t0 < GC ? T - t0 : GC;
    u32 tho = th, rlo = rl, hlo = hl;
    __asm__ volatile("" : "+v"(tho), "+v"(rlo), "+v"(hlo));
    const u32 th = tho, rl = rlo, hl = hlo, col = 16u * w + rlo;

    {
      f4 w4[4], q4[4];
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        w4[m] = r < n ? *(const G f4 *)(W + (unsigned long)(t0 + r) * wrs + h * 128u + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
        q4[m] = r < n ? *(const G f4 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      }
      const u32 mr = th >> 3, mc4 = 4u * (th & 7u);
      const f4 mv = *(const G f4 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
      const float gv = th < n ? Gc[(unsigned long)(t0 + th) * nv + h] : 0.0f;
      const float gn = th < GC ? Gc[(unsigned long)(t0 + n - 1u) * nv + h] : 0.0f;
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        *(LDSP gw_u2 *)&gw_sqb_u.p1.w[r][c4] = gw11_f4_bf16(w4[m]);
        *(LDSP gw_u2 *)&gw_sqb_u.p1.q[r][c4] = gw11_f4_bf16(q4[m]);
      }
      *(LDSP gw_u2 *)&gw_sqb_u.p1.m[mr][mc4] = gw11_f4_bf16(mv);
      if (th < GC) {
        gw_sqb_eg[th] = th < n ? __builtin_expf(gv) : 0.0f;
        gw_sqb_dg[th] = th < n ? __builtin_expf(gn - gv) : 0.0f;
      }
    }

    lbarrier();

    gw_f8 ws[2] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                   {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
    gw_f8 qs_acc[2] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                       {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++) {
      const gw_s16 sh = gw11_b_bf16(st[kd], s0, s1);
      ws[0] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.p1.w[rl][16u * kd]), sh, ws[0]);
      qs_acc[0] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.p1.q[rl][16u * kd]), sh, qs_acc[0]);
      ws[1] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.p1.w[16u + rl][16u * kd]), sh, ws[1]);
      qs_acc[1] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.p1.q[16u + rl][16u * kd]), sh, qs_acc[1]);
    }

    /* Load U after W*S0/Q*S0 (keeps 16 VGPRs out of the 8-iter WMMA loop).
     * Pack Delta into dh[0..1] ONCE; exp(Gn - G_r) rescale is folded onto K^T below. */
    gw_f8 u_reg[2];
#pragma unroll
    for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * mt + 2u * v + hl;
        u_reg[mt][v] = rt < n ? U[(unsigned long)(t0 + rt) * wrs + h * 128u + col] : 0.0f;
      }

    gw_s16 dh[2];
#pragma unroll
    for (u32 mt = 0; mt < 2u; mt++) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 rt = 16u * mt + 2u * v + hl;
        u_reg[mt][v] = rt < n ? (u_reg[mt][v] - ws[mt][v]) : 0.0f;
        qs_acc[mt][v] = rt < n ? (gw_sqb_eg[rt] * qs_acc[mt][v]) : 0.0f;
      }
      dh[mt] = gw11_b_bf16(u_reg[mt], s0, s1);
    }

    qs_acc[0] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.p1.m[rl][0]), dh[0], qs_acc[0]);
    qs_acc[1] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.p1.m[16u + rl][0]), dh[0], qs_acc[1]);
    qs_acc[1] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.p1.m[16u + rl][16u]), dh[1], qs_acc[1]);

    const float eg = gw_sqb_eg[n - 1u];

    /* Emit O before K^T staging + S update so qs_acc[0..1] (16 VGPRs) die early. */
    if (!nw) {
      if (out) {
#pragma unroll
        for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
          for (u32 v = 0; v < 8u; v++) {
            const u32 rt = 16u * mt + 2u * v + hl;
            if (rt < n) out[(unsigned long)(t0 + rt) * os + h * 128u + col] = qs_acc[mt][v];
          }
      }
      lbarrier(); /* p1.{w,q,m} reads complete before kt stages into gw_sqb_u.kt */
    } else {
      lbarrier(); /* p1.{w,q,m} reads complete before o stages into gw_sqb_u.o */
#pragma unroll
      for (u32 mt = 0; mt < 2u; mt++)
#pragma unroll
        for (u32 v = 0; v < 8u; v++) gw_sqb_u.o[16u * mt + 2u * v + hl][col] = qs_acc[mt][v];
      lbarrier();

      const u32 nb_tot = (nv * 128u) >> 5;
      for (u32 rt = w; rt < n; rt += 8u) {
        float ov[4], s2 = 0.0f;
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          ov[q] = gw_sqb_u.o[rt][32u * q + l];
          s2 += ov[q] * ov[q];
        }
        s2 = wave_sum_all(s2);
        const int sig_z = eps < 0.0f;
        const float aeps = sig_z ? -eps : eps;
        const float r = 1.0f / __builtin_sqrtf(s2 / 128.0f + aeps);
        const G float *in_z = in + (unsigned long)(t0 + rt) * is + cd + h * 128u;
        G float *out_r = out ? (out + (unsigned long)(t0 + rt) * os + h * 128u) : (G float *)0;
        G u8 *oq_r = oq ? (oq + (unsigned long)(t0 + rt) * qs) : (G u8 *)0;
#pragma unroll
        for (u32 q = 0; q < 4u; q++) {
          const u32 jj = 32u * q + l;
          const float z = in_z[jj];
          const float zg = sig_z ? (1.0f / (1.0f + __builtin_expf(-z))) : (z / (1.0f + __builtin_expf(-z)));
          const float y = ov[q] * r * nw_q[q] * zg;
          if (out_r) out_r[jj] = y;
          if (oq_r) quant_wave(y, (h * 128u + 32u * q) >> 5, oq_r, nb_tot);
        }
      }
      lbarrier(); /* o reads complete before kt stages into gw_sqb_u.kt */
    }

    {
      f4 k4[4];
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        k4[m] = r < n ? *(const G f4 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + 128u + c4)
                      : (f4){0.0f, 0.0f, 0.0f, 0.0f};
      }
#pragma unroll
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        const float sc = gw_sqb_dg[r];
        gw_sqb_u.kt[c4 + 0u][r] = gw11_f1_bf16(k4[m].x * sc);
        gw_sqb_u.kt[c4 + 1u][r] = gw11_f1_bf16(k4[m].y * sc);
        gw_sqb_u.kt[c4 + 2u][r] = gw11_f1_bf16(k4[m].z * sc);
        gw_sqb_u.kt[c4 + 3u][r] = gw11_f1_bf16(k4[m].w * sc);
      }
    }
    lbarrier();

#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++) {
      st[kd] *= eg;
      st[kd] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.kt[16u * kd + rl][0]), dh[0], st[kd]);
      st[kd] = gw11_bf16_wmma(gw11_a(&gw_sqb_u.kt[16u * kd + rl][16u]), dh[1], st[kd]);
    }
    lbarrier(); /* kt reads complete before next chunk stages p1 */
  }

  if (st_f16) {
    G f16 *Swh = (G f16 *)S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        Swh[(16u * kd + 2u * e + hl) * 128u + col] = (f16)st[kd][e];
  } else {
    G float *Sw = S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
#pragma unroll
      for (u32 e = 0; e < 8u; e++)
        Sw[(16u * kd + 2u * e + hl) * 128u + col] = st[kd][e];
  }
}
#endif

#if defined(__GFX11__)
/* === Patch 11: Full BF16 GDN Prefill Pipeline (-9.56 GB DRAM, WMMA (I+L)^-1, 128-WG 4-WG/CU seq) === */
static inline __attribute__((always_inline)) float g11_fast_silu(float x) {
  const float xc = __builtin_fminf(__builtin_fmaxf(x, -88.0f), 88.0f);
  const float d = 1.0f + __builtin_exp2f(-xc * 1.4426950408889634f);
  const float r = __builtin_amdgcn_rcpf(d);
  return x * (r * (2.0f - d * r));
}

static inline __attribute__((always_inline)) f4 g11_bf4_f4(gw_u2 v) {
  return (f4){
      __builtin_bit_cast(float, (v.x & 0xFFFFu) << 16),
      __builtin_bit_cast(float, v.x & 0xFFFF0000u),
      __builtin_bit_cast(float, (v.y & 0xFFFFu) << 16),
      __builtin_bit_cast(float, v.y & 0xFFFF0000u),
  };
}

static inline __attribute__((always_inline)) float g11_bf1_f32(__bf16 b) {
  const u16 u = __builtin_bit_cast(u16, b);
  return __builtin_bit_cast(float, ((u32)u) << 16);
}

/* 1. ie_gdn_prep_bf16: 128-bit NT f4 loads on in, 64-bit NT BF16 stores on qk/vv (-50% qk/vv bytes!). */
KERNEL ie_gdn_prep_bf16(const G float *in, G float *ring, const G float *cw, const G float *dtb, const G float *sa,
                        u32 pos, u32 T, u32 cd, u32 nk, u32 nv, float eps, u32 is, G __bf16 *qk, G __bf16 *vv,
                        G float *bg) {
  const u32 wg = wgid(), th = tid(), w = th >> 5, l = lane();
  const u32 n_heads = 2u * nk + nv, inner = nv * 128u;
  if (wg >= n_heads || T == 0u) return;
  const u32 c_base = wg * 128u, c4 = c_base + 4u * l;
  const u32 per = (T + 7u) / 8u;
  const u32 tb = w * per;
  const u32 te = tb + per < T ? tb + per : T;

  const f4 w0 = *(const G f4 *)(cw + (c4 + 0u) * 4u);
  const f4 w1 = *(const G f4 *)(cw + (c4 + 1u) * 4u);
  const f4 w2 = *(const G f4 *)(cw + (c4 + 2u) * 4u);
  const f4 w3 = *(const G f4 *)(cw + (c4 + 3u) * 4u);
  const f4 wt0 = {w0.x, w1.x, w2.x, w3.x};
  const f4 wt1 = {w0.y, w1.y, w2.y, w3.y};
  const f4 wt2 = {w0.z, w1.z, w2.z, w3.z};
  const f4 wt3 = {w0.w, w1.w, w2.w, w3.w};

  f4 x1 = {0.0f, 0.0f, 0.0f, 0.0f}, x2 = {0.0f, 0.0f, 0.0f, 0.0f}, x3 = {0.0f, 0.0f, 0.0f, 0.0f};
  if (tb < te) {
    x3 = tb >= 3u ? *(const G f4 *)(in + (unsigned long)(tb - 3u) * is + c4)
                  : (tb == 2u ? (pos >= 1u ? *(const G f4 *)(ring + (unsigned long)((pos - 1u) & (GDN_RING - 1u)) * cd + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f})
                              : (tb == 1u ? (pos >= 2u ? *(const G f4 *)(ring + (unsigned long)((pos - 2u) & (GDN_RING - 1u)) * cd + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f})
                                          : (pos >= 3u ? *(const G f4 *)(ring + (unsigned long)((pos - 3u) & (GDN_RING - 1u)) * cd + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f})));
    x2 = tb >= 2u ? *(const G f4 *)(in + (unsigned long)(tb - 2u) * is + c4)
                  : (tb == 1u ? (pos >= 1u ? *(const G f4 *)(ring + (unsigned long)((pos - 1u) & (GDN_RING - 1u)) * cd + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f})
                              : (pos >= 2u ? *(const G f4 *)(ring + (unsigned long)((pos - 2u) & (GDN_RING - 1u)) * cd + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f}));
    x1 = tb >= 1u ? *(const G f4 *)(in + (unsigned long)(tb - 1u) * is + c4)
                  : (pos >= 1u ? *(const G f4 *)(ring + (unsigned long)((pos - 1u) & (GDN_RING - 1u)) * cd + c4) : (f4){0.0f, 0.0f, 0.0f, 0.0f});
  }
  lbarrier();
  {
    const u32 nr = T < 3u ? T : 3u;
    if (w < nr) {
      const u32 tw = T - nr + w;
      *(G f4 *)(ring + (unsigned long)((pos + tw) & (GDN_RING - 1u)) * cd + c4) =
          *(const G f4 *)(in + (unsigned long)tw * is + c4);
    }
  }

  const int is_qk = wg < 2u * nk;
  const u32 isk = wg >= nk ? 1u : 0u, kh = isk ? (wg - nk) : wg, hv = wg - 2u * nk;
  const float qscale = isk ? 1.0f : (1.0f / __builtin_sqrtf(128.0f));

  if (tb < te) {
    f4 cur = __builtin_nontemporal_load((const G f4 *)(in + (unsigned long)tb * is + c4));
    for (u32 t = tb; t < te; t++) {
      const f4 nxt = (t + 1u < te) ? __builtin_nontemporal_load((const G f4 *)(in + (unsigned long)(t + 1u) * is + c4)) : cur;
      const f4 acc = cur * wt3 + x1 * wt2 + x2 * wt1 + x3 * wt0;
      x3 = x2; x2 = x1; x1 = cur; cur = nxt;
      f4 y = {g11_fast_silu(acc.x), g11_fast_silu(acc.y), g11_fast_silu(acc.z), g11_fast_silu(acc.w)};
      if (is_qk) {
        float ss = y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
        ss = wave_sum_all(ss);
        const float r = __builtin_amdgcn_rsqf(ss + eps) * qscale;
        y *= r;
        G gw_u2 *dst = (G gw_u2 *)(qk + ((unsigned long)t * nk + kh) * 256u + isk * 128u + 4u * l);
        __builtin_nontemporal_store(gw11_f4_bf16(y), dst);
      } else {
        G gw_u2 *dst = (G gw_u2 *)(vv + (unsigned long)t * inner + hv * 128u + 4u * l);
        __builtin_nontemporal_store(gw11_f4_bf16(y), dst);
      }
    }
  }

  if (!is_qk) {
    const float dtb_h = dtb[hv], sa_h = sa[hv];
    for (u32 t = th; t < T; t += NT) {
      const G float *it = in + (unsigned long)t * is;
      const float al = it[cd + inner + nv + hv] + dtb_h;
      const float sp = al > 20.0f ? al : __builtin_logf(1.0f + __builtin_expf(al));
      bg[((unsigned long)t * nv + hv) * 2u] = 1.0f / (1.0f + __builtin_expf(-it[cd + inner + hv]));
      bg[((unsigned long)t * nv + hv) * 2u + 1u] = sp * sa_h;
    }
  }
}

/* 2. ie_gdn_wy_bf16_v2: BF16 qk/vv -> exact FP32 block-inv (I+L)^-1 + BF16 WMMA U & W -> NT BF16 U/W/Mb.
 * LDS = 21,504 B <= 21,845 B (3 WGs/CU!), zero K re-read from DRAM, 10x less WY compute! */
typedef union {
  struct {
    __bf16 k[GC][128]; /* 8,192 B (offset 0 in ALL union phases -> preserved with ZERO copy!) */
    __bf16 q[GC][136]; /* 8,704 B -> 16,896 B */
  } p1;
  struct {
    __bf16 k[GC][128];   /* 8,192 B */
    float L[GC][GC + 4]; /* 4,608 B */
    float A[GC][GC + 4]; /* 4,608 B -> 17,408 B */
  } p2;
  struct {
    __bf16 k[GC][128];   /* 8,192 B */
    __bf16 xt[128][40];  /* 10,240 B -> 18,432 B */
  } p3;
  struct {
    __bf16 k[GC][128];   /* 8,192 B */
    __bf16 out[GC][136]; /* 8,704 B -> 16,896 B */
  } p4;
} gw_wy2_u_t;

static LDS gw_wy2_u_t gw_wy2_u __attribute__((aligned(16)));
static LDS __bf16 gw_wy2_Ab[GC][40] __attribute__((aligned(16)));       /* 2,560 B */
static LDS float gw_wy2_G[GC], gw_wy2_b[GC], gw_wy2_lg[GC], gw_wy2_be[GC]; /* 512 B -> total 21,504 B = 3 WGs/CU! */

KERNEL ie_gdn_wy_bf16_v2(const G __bf16 *qk, const G __bf16 *vv, const G float *bg, G __bf16 *U, G __bf16 *W,
                         G __bf16 *Mb, G float *Gc, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() % nv, b = wgid() / nv, t0 = b * GC, n = T - t0 < GC ? T - t0 : GC;
  const u32 kh = h % nk, th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;

  /* Stage 1: Load BF16 Q and K directly into LDS (64-bit loads, ZERO float->bf16 conversion!) */
  {
    gw_u2 qv[4], kv[4];
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      const G __bf16 *src = qk + ((unsigned long)(t0 + r) * nk + kh) * 256u + c4;
      qv[m] = r < n ? *(const G gw_u2 *)src : (gw_u2){0u, 0u};
      kv[m] = r < n ? *(const G gw_u2 *)(src + 128u) : (gw_u2){0u, 0u};
    }
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      *(LDSP gw_u2 *)&gw_wy2_u.p1.q[r][c4] = qv[m];
      *(LDSP gw_u2 *)&gw_wy2_u.p1.k[r][c4] = kv[m];
    }
  }
  if (th < GC) {
    gw_wy2_b[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u] : 0.0f;
    gw_wy2_lg[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u + 1u] : 0.0f;
  }
  lbarrier();
  if (th < GC) {
    float g0 = 0.0f;
    for (u32 r = 0; r <= th; r++) g0 += gw_wy2_lg[r];
    gw_wy2_G[th] = g0;
    gw_wy2_be[th] = gw_wy2_b[th] * __builtin_expf(g0);
    if (th < n) Gc[(unsigned long)(t0 + th) * nv + h] = g0;
  }
  lbarrier();

  gw_f8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const u32 is_qk = w >= 3u ? 1u : 0u;
  const u32 ti = is_qk ? (w - 3u) : w;
  const u32 tr = ti >= 1u ? 1u : 0u, tc = ti == 2u ? 1u : 0u;
  if (w < 6u && (tr == 0u || n > 16u)) {
    const u32 a_stride = is_qk ? 136u : 128u;
    const LDSP __bf16 *ap = is_qk ? &gw_wy2_u.p1.q[0][0] : &gw_wy2_u.p1.k[0][0];
#pragma unroll
    for (u32 kd = 0; kd < 8u; kd++)
      acc = gw11_bf16_wmma(gw11_a(ap + (16u * tr + rl) * a_stride + 16u * kd),
                           gw11_a(&gw_wy2_u.p1.k[16u * tc + rl][16u * kd]), acc);
  }
  lbarrier();

  G __bf16 *Mb_h = Mb + ((unsigned long)b * nv + h) * GC * GC;
  if (w < 3u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c < r) ? __builtin_expf(gw_wy2_G[r] - gw_wy2_G[c]) : 0.0f;
      gw_wy2_u.p2.L[r][c] = (r < n && c < r) ? gw_wy2_b[r] * dec * acc[v] : 0.0f;
    }
  } else if (w < 6u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c <= r) ? __builtin_expf(gw_wy2_G[r] - gw_wy2_G[c]) : 0.0f;
      Mb_h[r * GC + c] = gw11_f1_bf16(dec * acc[v]);
    }
  } else if (w == 6u) {
    const u32 c = 16u + rl;
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      const u32 r = 8u * hl + v;
      Mb_h[r * GC + c] = gw11_f1_bf16(0.0f);
    }
  }
  lbarrier();

  /* Stage 2: Exact FP32 block inversion A = (I + L)^-1 in ~150 cycles! */
  if (w < 2u && hl == 0u) {
    const u32 blk = w * 16u, c = rl;
    float col_a[16];
#pragma unroll
    for (u32 r = 0; r < 16u; r++) col_a[r] = (r == c) ? 1.0f : 0.0f;
    for (u32 r = 1u; r < 16u; r++) {
      float sum = 0.0f;
      if (c < r) {
        for (u32 k = c; k < r; k++) sum -= gw_wy2_u.p2.L[blk + r][blk + k] * col_a[k];
        col_a[r] = sum;
      }
    }
#pragma unroll
    for (u32 r = 0; r < 16u; r++) {
      gw_wy2_u.p2.A[blk + r][blk + c] = col_a[r];
      gw_wy2_Ab[blk + r][blk + c] = gw11_f1_bf16(col_a[r]);
    }
    if (w == 0u) {
#pragma unroll
      for (u32 r = 0; r < 16u; r++) gw_wy2_Ab[r][16u + c] = gw11_f1_bf16(0.0f);
    }
  }
  lbarrier();

  {
    const u32 r = th >> 4, c = th & 15u;
    float t10 = 0.0f;
    for (u32 k = 0; k <= r; k++) t10 -= gw_wy2_u.p2.A[16u + r][16u + k] * gw_wy2_u.p2.L[16u + k][c];
    gw_wy2_u.p2.A[r][16u + c] = t10;
  }
  lbarrier();
  {
    const u32 r = th >> 4, c = th & 15u;
    float a10 = 0.0f;
    for (u32 k = c; k < 16u; k++) a10 += gw_wy2_u.p2.A[r][16u + k] * gw_wy2_u.p2.A[k][c];
    gw_wy2_Ab[16u + r][c] = gw11_f1_bf16(a10);
  }
  lbarrier();

  /* Stage 3A: U = A * (beta * V) via 3 BF16 WMMAs/wave -> coalesced NT BF16 store */
  {
    gw_u2 vv4[4];
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      vv4[m] = r < n ? *(const G gw_u2 *)(vv + ((unsigned long)(t0 + r) * nv + h) * 128u + c4) : (gw_u2){0u, 0u};
    }
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      const float br = gw_wy2_b[r];
      const f4 vf = g11_bf4_f4(vv4[m]) * br;
      gw_wy2_u.p3.xt[c4 + 0u][r] = gw11_f1_bf16(vf.x);
      gw_wy2_u.p3.xt[c4 + 1u][r] = gw11_f1_bf16(vf.y);
      gw_wy2_u.p3.xt[c4 + 2u][r] = gw11_f1_bf16(vf.z);
      gw_wy2_u.p3.xt[c4 + 3u][r] = gw11_f1_bf16(vf.w);
    }
  }
  lbarrier();
  {
    const u32 col = 16u * w + rl;
    const gw_s16 b0 = gw11_a(&gw_wy2_u.p3.xt[col][0]);
    const gw_s16 b1 = gw11_a(&gw_wy2_u.p3.xt[col][16]);
    gw_f8 u0 = (gw_f8)(0.0f), u1 = (gw_f8)(0.0f);
    u0 = gw11_bf16_wmma(gw11_a(&gw_wy2_Ab[rl][0]), b0, u0);
    u1 = gw11_bf16_wmma(gw11_a(&gw_wy2_Ab[16u + rl][0]), b0, u1);
    u1 = gw11_bf16_wmma(gw11_a(&gw_wy2_Ab[16u + rl][16]), b1, u1);
    lbarrier();
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      gw_wy2_u.p4.out[2u * v + hl][col] = gw11_f1_bf16(u0[v]);
      gw_wy2_u.p4.out[16u + 2u * v + hl][col] = gw11_f1_bf16(u1[v]);
    }
    lbarrier();
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      if (r < n) {
        G gw_u2 *dst = (G gw_u2 *)(U + ((unsigned long)(t0 + r) * nv + h) * 128u + c4);
        __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy2_u.p4.out[r][c4], dst);
      }
    }
  }
  lbarrier();

  /* Stage 3B: W = A * (beta*gamma * K) -> K is ALREADY in LDS p3.k (ZERO DRAM read!) */
  {
    gw_u2 kv4[4];
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      kv4[m] = *(const LDSP gw_u2 *)&gw_wy2_u.p3.k[r][c4];
    }
    lbarrier();
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      const float ber = gw_wy2_be[r];
      const f4 kf = g11_bf4_f4(kv4[m]) * ber;
      gw_wy2_u.p3.xt[c4 + 0u][r] = gw11_f1_bf16(kf.x);
      gw_wy2_u.p3.xt[c4 + 1u][r] = gw11_f1_bf16(kf.y);
      gw_wy2_u.p3.xt[c4 + 2u][r] = gw11_f1_bf16(kf.z);
      gw_wy2_u.p3.xt[c4 + 3u][r] = gw11_f1_bf16(kf.w);
    }
  }
  lbarrier();
  {
    const u32 col = 16u * w + rl;
    const gw_s16 b0 = gw11_a(&gw_wy2_u.p3.xt[col][0]);
    const gw_s16 b1 = gw11_a(&gw_wy2_u.p3.xt[col][16]);
    gw_f8 w0 = (gw_f8)(0.0f), w1 = (gw_f8)(0.0f);
    w0 = gw11_bf16_wmma(gw11_a(&gw_wy2_Ab[rl][0]), b0, w0);
    w1 = gw11_bf16_wmma(gw11_a(&gw_wy2_Ab[16u + rl][0]), b0, w1);
    w1 = gw11_bf16_wmma(gw11_a(&gw_wy2_Ab[16u + rl][16]), b1, w1);
    lbarrier();
#pragma unroll
    for (u32 v = 0; v < 8u; v++) {
      gw_wy2_u.p4.out[2u * v + hl][col] = gw11_f1_bf16(w0[v]);
      gw_wy2_u.p4.out[16u + 2u * v + hl][col] = gw11_f1_bf16(w1[v]);
    }
    lbarrier();
#pragma unroll
    for (u32 m = 0; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
      if (r < n) {
        G gw_u2 *dst = (G gw_u2 *)(W + ((unsigned long)(t0 + r) * nv + h) * 128u + c4);
        __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy2_u.p4.out[r][c4], dst);
      }
    }
  }
}

/* 3. ie_gdn_seq_bf16_d32: 128 WGs (nv*4, dv=32/WG, 4 K-quarters x 2 col-groups = 8 waves/WG).
 * LDS = 15,616 B <= 16,384 B, <= 90 VGPRs -> w=16 (4 WGs/CU -> ALL 128 WGs run in ONE concurrent pass!). */
typedef union {
  __bf16 wq[GC][136];    /*  8,704 B */
  float red[2][GC][32];  /*  8,192 B */
  __bf16 kt[128][40];    /* 10,240 B */
} sq32_u_t;

static LDS sq32_u_t sq32_u __attribute__((aligned(16)));
static LDS __bf16 sq32_m[GC][40]  __attribute__((aligned(16))); /* 2,560 B */
static LDS __bf16 sq32_dt[32][40] __attribute__((aligned(16))); /* 2,560 B (Delta^T: ZERO shuffles!) */
static LDS float sq32_eg[GC], sq32_dg[GC];                      /*   256 B -> 15,616 B = 4 WGs/CU! */

KERNEL ie_gdn_seq_bf16_d32(const G __bf16 *qk, const G __bf16 *U, const G __bf16 *W, const G __bf16 *Mb,
                           const G float *Gc, G __bf16 *O_bf16, G float *S, u32 c, u32 ns, u32 pos,
                           u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() >> 2, dv_blk = wgid() & 3u;
  if (h >= nv || T == 0u) return;
  const u32 kh = h % nk, th = tid(), w = th >> 5, l = lane(), hl = l >> 4, rl = l & 15u;
  const u32 cg = w & 1u, kq = w >> 1;
  const u32 col_loc0 = 16u * cg + rl;
  const u32 col0 = dv_blk * 32u + col_loc0;
  const u32 s0 = hl ? 0x01000504u : 0x05040100u, s1 = hl ? 0x03020706u : 0x07060302u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const unsigned long wrs = (unsigned long)nv * 128u, qrs = (unsigned long)nk * 256u;
  const int st_f16 = (ns & 0x80000000u) != 0u;
  ns &= 0x7FFFFFFFu;

  gw_f8 st[2];
  const u32 kd0 = 2u * kq;
  if (st_f16) {
    const G f16 *Sph = (const G f16 *)S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kk = 0; kk < 2u; kk++)
#pragma clang loop unroll(disable)
      for (u32 e = 0; e < 8u; e++)
        st[kk][e] = pos ? (float)Sph[(16u * (kd0 + kk) + 2u * e + hl) * 128u + col0] : 0.0f;
  } else {
    const G float *Sp = S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kk = 0; kk < 2u; kk++)
#pragma clang loop unroll(disable)
      for (u32 e = 0; e < 8u; e++)
        st[kk][e] = pos ? Sp[(16u * (kd0 + kk) + 2u * e + hl) * 128u + col0] : 0.0f;
  }

  for (u32 b = 0, t0 = 0; t0 < T; b++, t0 += GC) {
    const u32 n = T - t0 < GC ? T - t0 : GC;
    u32 tho = th, rlo = rl, hlo = hl;
    __asm__ volatile("" : "+v"(tho), "+v"(rlo), "+v"(hlo));
    const u32 th = tho, rl = rlo, hl = hlo, col_loc = 16u * cg + rlo, col = dv_blk * 32u + col_loc;

    /* 1. Stage W [32x128] + M [32x32] + Gc into LDS */
    {
#pragma clang loop unroll_count(2)
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        const gw_u2 wv = r < n ? *(const G gw_u2 *)(W + (unsigned long)(t0 + r) * wrs + h * 128u + c4) : (gw_u2){0u, 0u};
        *(LDSP gw_u2 *)&sq32_u.wq[r][c4] = wv;
      }
      const u32 mr = th >> 3, mc4 = 4u * (th & 7u);
      *(LDSP gw_u2 *)&sq32_m[mr][mc4] = *(const G gw_u2 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
      if (th < GC) {
        const float gv = th < n ? Gc[(unsigned long)(t0 + th) * nv + h] : 0.0f;
        const float gn = Gc[(unsigned long)(t0 + n - 1u) * nv + h];
        sq32_eg[th] = th < n ? __builtin_expf(gv) : 0.0f;
        sq32_dg[th] = th < n ? __builtin_expf(gn - gv) : 0.0f;
      }
    }
    lbarrier();

    /* 2. Partial ws = W_kq * S_kq (4 WMMAs/wave) */
    gw_f8 ws0 = (gw_f8)(0.0f), ws1 = (gw_f8)(0.0f);
    {
      const gw_s16 sh0 = gw11_b_bf16(st[0], s0, s1);
      ws0 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[rl][16u * kd0]), sh0, ws0);
      ws1 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[16u + rl][16u * kd0]), sh0, ws1);
    }
    {
      const gw_s16 sh1 = gw11_b_bf16(st[1], s0, s1);
      ws0 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[rl][16u * (kd0 + 1u)]), sh1, ws0);
      ws1 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[16u + rl][16u * (kd0 + 1u)]), sh1, ws1);
    }
    lbarrier();

    if (kq >= 2u) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        sq32_u.red[kq - 2u][2u * v + hl][col_loc] = ws0[v];
        sq32_u.red[kq - 2u][16u + 2u * v + hl][col_loc] = ws1[v];
      }
    }
    lbarrier();
    if (kq == 0u) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        ws0[v] += sq32_u.red[0][2u * v + hl][col_loc];
        ws1[v] += sq32_u.red[0][16u + 2u * v + hl][col_loc];
      }
    } else if (kq == 1u) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        sq32_u.red[1][2u * v + hl][col_loc] += ws0[v];
        sq32_u.red[1][16u + 2u * v + hl][col_loc] += ws1[v];
      }
    }
    lbarrier();
    if (kq == 0u) {
      const G __bf16 *ub = U + (unsigned long)t0 * wrs + h * 128u + col;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        const float u0 = r0 < n ? g11_bf1_f32(ub[(unsigned long)r0 * wrs]) : 0.0f;
        const float u1 = r1 < n ? g11_bf1_f32(ub[(unsigned long)r1 * wrs]) : 0.0f;
        const float d0 = r0 < n ? (u0 - (ws0[v] + sq32_u.red[1][r0][col_loc])) : 0.0f;
        const float d1 = r1 < n ? (u1 - (ws1[v] + sq32_u.red[1][r1][col_loc])) : 0.0f;
        sq32_dt[col_loc][r0] = gw11_f1_bf16(d0);
        sq32_dt[col_loc][r1] = gw11_f1_bf16(d1);
      }
    }
    lbarrier();

    /* 3. Stage Q [32x128] & compute partial qs = Q_kq * S_kq */
    {
#pragma clang loop unroll_count(2)
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        const gw_u2 qv = r < n ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + c4) : (gw_u2){0u, 0u};
        *(LDSP gw_u2 *)&sq32_u.wq[r][c4] = qv;
      }
    }
    lbarrier();
    gw_f8 qs0 = (gw_f8)(0.0f), qs1 = (gw_f8)(0.0f);
    {
      const gw_s16 sh0 = gw11_b_bf16(st[0], s0, s1);
      qs0 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[rl][16u * kd0]), sh0, qs0);
      qs1 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[16u + rl][16u * kd0]), sh0, qs1);
    }
    {
      const gw_s16 sh1 = gw11_b_bf16(st[1], s0, s1);
      qs0 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[rl][16u * (kd0 + 1u)]), sh1, qs0);
      qs1 = gw11_bf16_wmma(gw11_a(&sq32_u.wq[16u + rl][16u * (kd0 + 1u)]), sh1, qs1);
    }
    lbarrier();

    if (kq >= 2u) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        sq32_u.red[kq - 2u][2u * v + hl][col_loc] = qs0[v];
        sq32_u.red[kq - 2u][16u + 2u * v + hl][col_loc] = qs1[v];
      }
    }
    lbarrier();
    if (kq == 0u) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        qs0[v] += sq32_u.red[0][2u * v + hl][col_loc];
        qs1[v] += sq32_u.red[0][16u + 2u * v + hl][col_loc];
      }
    } else if (kq == 1u) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        sq32_u.red[1][2u * v + hl][col_loc] += qs0[v];
        sq32_u.red[1][16u + 2u * v + hl][col_loc] += qs1[v];
      }
    }
    lbarrier();

    if (kq == 0u) {
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        qs0[v] = r0 < n ? sq32_eg[r0] * (qs0[v] + sq32_u.red[1][r0][col_loc]) : 0.0f;
        qs1[v] = r1 < n ? sq32_eg[r1] * (qs1[v] + sq32_u.red[1][r1][col_loc]) : 0.0f;
      }
      {
        const gw_s16 dh0 = gw11_a(&sq32_dt[col_loc][0]);
        qs0 = gw11_bf16_wmma(gw11_a(&sq32_m[rl][0]), dh0, qs0);
        qs1 = gw11_bf16_wmma(gw11_a(&sq32_m[16u + rl][0]), dh0, qs1);
      }
      {
        const gw_s16 dh1 = gw11_a(&sq32_dt[col_loc][16]);
        qs1 = gw11_bf16_wmma(gw11_a(&sq32_m[16u + rl][16]), dh1, qs1);
      }
      G __bf16 *ob = O_bf16 + (unsigned long)t0 * wrs + h * 128u + col;
#pragma unroll
      for (u32 v = 0; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        if (r0 < n) ob[(unsigned long)r0 * wrs] = gw11_f1_bf16(qs0[v]);
        if (r1 < n) ob[(unsigned long)r1 * wrs] = gw11_f1_bf16(qs1[v]);
      }
    }
    lbarrier();

    /* 4. Stage K^T * dg [128][32] & update st[0..1] (4 WMMAs/wave) */
    {
#pragma clang loop unroll_count(2)
      for (u32 m = 0; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5, c4 = 4u * (e & 31u);
        const gw_u2 kv = r < n ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + 128u + c4) : (gw_u2){0u, 0u};
        const float sc = sq32_dg[r];
        const f4 kf = g11_bf4_f4(kv) * sc;
        sq32_u.kt[c4 + 0u][r] = gw11_f1_bf16(kf.x);
        sq32_u.kt[c4 + 1u][r] = gw11_f1_bf16(kf.y);
        sq32_u.kt[c4 + 2u][r] = gw11_f1_bf16(kf.z);
        sq32_u.kt[c4 + 3u][r] = gw11_f1_bf16(kf.w);
      }
    }
    lbarrier();
    const float eg = sq32_eg[n - 1u];
    {
      const gw_s16 dh0 = gw11_a(&sq32_dt[col_loc][0]);
      st[0] *= eg;
      st[1] *= eg;
      st[0] = gw11_bf16_wmma(gw11_a(&sq32_u.kt[16u * kd0 + rl][0]), dh0, st[0]);
      st[1] = gw11_bf16_wmma(gw11_a(&sq32_u.kt[16u * (kd0 + 1u) + rl][0]), dh0, st[1]);
    }
    {
      const gw_s16 dh1 = gw11_a(&sq32_dt[col_loc][16]);
      st[0] = gw11_bf16_wmma(gw11_a(&sq32_u.kt[16u * kd0 + rl][16]), dh1, st[0]);
      st[1] = gw11_bf16_wmma(gw11_a(&sq32_u.kt[16u * (kd0 + 1u) + rl][16]), dh1, st[1]);
    }
    lbarrier();
  }

  if (st_f16) {
    G f16 *Swh = (G f16 *)S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kk = 0; kk < 2u; kk++)
#pragma clang loop unroll(disable)
      for (u32 e = 0; e < 8u; e++)
        Swh[(16u * (kd0 + kk) + 2u * e + hl) * 128u + col0] = (f16)st[kk][e];
  } else {
    G float *Sw = S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 kk = 0; kk < 2u; kk++)
#pragma clang loop unroll(disable)
      for (u32 e = 0; e < 8u; e++)
        Sw[(16u * (kd0 + kk) + 2u * e + hl) * 128u + col0] = st[kk][e];
  }
}

/* 4. ie_gdn_gnorm_q8_bf16: 512 WGs (nv * slices), NT BF16 O + NT FP32 in_z -> RMSNorm * silu/sigmoid(z) + Q8_0 oq. */
KERNEL ie_gdn_gnorm_q8_bf16(const G __bf16 *O_bf16, const G float *in, const G float *nw, G float *out, G u8 *oq,
                            u32 cd, float eps, u32 is, u32 os, u32 qs, u32 T, u32 nv, u32 slices) {
  const u32 h = wgid(), sl = tokid();
  if (h >= nv || sl >= slices || T == 0u) return;
  const u32 th = tid(), w = th >> 5, l = lane();
  const u32 total_w = slices * 8u, gw = sl * 8u + w;
  const u32 nb_tot = (nv * 128u) >> 5;
  const unsigned long wrs = (unsigned long)nv * 128u;
  const int sig_z = eps < 0.0f;
  const float aeps = sig_z ? -eps : eps;

  float nw_q[4];
#pragma unroll
  for (u32 q = 0; q < 4u; q++) nw_q[q] = nw[32u * q + l];

  for (u32 t = gw; t < T; t += total_w) {
    const G __bf16 *op = O_bf16 + (unsigned long)t * wrs + h * 128u;
    const G float *zp = in + (unsigned long)t * is + cd + h * 128u;
    float ov[4], zv[4], s2 = 0.0f;
#pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      const u32 jj = 32u * q + l;
      const u16 bo = __builtin_nontemporal_load((const G u16 *)(op + jj));
      ov[q] = __builtin_bit_cast(float, ((u32)bo) << 16);
      zv[q] = __builtin_nontemporal_load(zp + jj);
      s2 = __builtin_fmaf(ov[q], ov[q], s2);
    }
    s2 = wave_sum_all(s2);
    const float r = __builtin_amdgcn_rsqf(s2 * (1.0f / 128.0f) + aeps);
    G float *out_r = out ? (out + (unsigned long)t * os + h * 128u) : (G float *)0;
    G u8 *oq_r = oq ? (oq + (unsigned long)t * qs) : (G u8 *)0;
#pragma unroll
    for (u32 q = 0; q < 4u; q++) {
      const u32 jj = 32u * q + l;
      const float z = zv[q];
      const float zc = __builtin_fminf(__builtin_fmaxf(z, -88.0f), 88.0f);
      const float den = 1.0f + __builtin_exp2f(-zc * 1.4426950408889634f);
      const float inv = __builtin_amdgcn_rcpf(den);
      const float sig = inv * (2.0f - den * inv);
      const float zg = sig_z ? sig : (z * sig);
      const float y = ov[q] * r * nw_q[q] * zg;
      if (out_r) out_r[jj] = y;
      if (oq_r) quant_wave(y, (h * 128u + 32u * q) >> 5, oq_r, nb_tot);
    }
  }
}
#endif

#endif /* !IE_MEGA */
#if defined(__GFX11__) && !defined(IE_MEGA)
/* === Patch 16B: GDN 4K Prefill Speedup (4-WG/CU seq_bf16_d32_v2 + coalesced wy_bf16_v3) === */
static inline __attribute__((always_inline)) float g16_expf(float x) {
#if defined(__AMDGCN__)
  float r;
  float xl = x * 1.4426950408889634f;
  __asm__("v_exp_f32 %0, %1" : "=v"(r) : "v"(xl));
  return r;
#else
  return __builtin_expf(x);
#endif
}

static inline __attribute__((always_inline)) u32 g16_f2_bf2(float a, float b) {
  u32 ua = __builtin_bit_cast(u32, a), ub = __builtin_bit_cast(u32, b);
  ua += 0x7FFFu + ((ua >> 16u) & 1u);
  ub += 0x7FFFu + ((ub >> 16u) & 1u);
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

/* 16B-1: ie_gdn_seq_bf16_d32_v2:
 *   LDS = 14,080 B <= 16,384 B, 93v -> w=16 (4 WGs/CU -> ALL 128 WGs run in 1 concurrent pass!)
 *   Fixes: coalesced 64-bit U load, coalesced 64-bit NT O store, 3-tile lower-triangular M,
 *          32B XOR-swizzled W/Q, XOR-swizzled Delta^T/K^T, perm ds_store_b64 K^T transpose, fast exp2f! */
typedef union {
  struct {
    gw_s16 w[32u][8u];  /*  8,192 B: W[r][c16 ^ (r & 7)] (32B aligned = 1 base VGPR, 0 bank conflicts) */
    __bf16 u[32u][32u]; /*  2,048 B: coalesced U[r][col_loc] (offset 8192 -> preserved across red[2]) */
  } p1;                 /* 10,240 B */
  struct {
    float red[2u][32u][32u]; /*  8,192 B: offset 0..8191 (never overlaps u or o at offset 8192) */
    __bf16 uo[32u][32u];     /*  2,048 B: offset 8192..10239 -> holds U during ws, O during qs */
  } p2;                      /* 10,240 B */
  gw_s16 q[32u][8u];    /*  8,192 B: Q[r][c16 ^ (r & 7)] */
  struct {
    u32x4 kt[128u][4u]; /*  8,192 B: K^T[d][k4 ^ (d & 3)] */
    __bf16 o[32u][32u]; /*  2,048 B: coalesced O_bf16[r][col_loc] (offset 8192 -> non-overlapping with kt) */
  } p4;                 /* 10,240 B */
} sq2_u_t;              /* 10,240 B */

static LDS sq2_u_t sq2_u __attribute__((aligned(16)));             /* 10,240 B */
static LDS u32x4 sq2_dt[32u][4u] __attribute__((aligned(16)));     /*  2,048 B: Delta^T[col][k4 ^ (col & 3)] */
static LDS __bf16 sq2_m[3u][16u][16u] __attribute__((aligned(16)));/*  1,536 B: M00, M10, M11 */
static LDS float sq2_eg[32u], sq2_dg[32u];                         /*    256 B -> 14,080 B <= 16,384 B (4 WGs/CU)! */

static inline __attribute__((always_inline)) gw_s16 g16_load_4(const LDSP u32x4 *row, u32 half, u32 d3) {
  u32x4 a[2] = {row[(2u * half) ^ d3], row[(2u * half + 1u) ^ d3]};
  return __builtin_bit_cast(gw_s16, a);
}

KERNEL ie_gdn_seq_bf16_d32_v2(const G __bf16 *qk, const G __bf16 *U, const G __bf16 *W, const G __bf16 *Mb,
                              const G float *Gc, G __bf16 *O_bf16, G float *S, u32 c, u32 ns, u32 pos,
                              u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() >> 2u, dv_blk = wgid() & 3u;
  if (h >= nv || T == 0u) return;
  const u32 kh = h % nk, th = tid(), w = th >> 5u, l = lane(), hl = l >> 4u, rl = l & 15u;
  const u32 cg = w & 1u, kq = w >> 1u;
  const u32 col_loc0 = 16u * cg + rl;
  const u32 col0_init = dv_blk * 32u + col_loc0;
  const u32 s0 = hl ? 0x01000504u : 0x05040100u, s1 = hl ? 0x03020706u : 0x07060302u;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const unsigned long wrs = (unsigned long)nv * 128u, qrs = (unsigned long)nk * 256u;
  const int st_f16 = (ns & 0x80000000u) != 0u;
  ns &= 0x7FFFFFFFu;

  gw_f8 st0, st1;
  const u32 kd0 = 2u * kq;
  if (st_f16) {
    const G f16 *Sph = (const G f16 *)S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
      st0[e] = pos ? (float)Sph[(16u * kd0 + 2u * e + hl) * 128u + col0_init] : 0.0f;
      st1[e] = pos ? (float)Sph[(16u * (kd0 + 1u) + 2u * e + hl) * 128u + col0_init] : 0.0f;
    }
  } else {
    const G float *Sp = S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
      st0[e] = pos ? Sp[(16u * kd0 + 2u * e + hl) * 128u + col0_init] : 0.0f;
      st1[e] = pos ? Sp[(16u * (kd0 + 1u) + 2u * e + hl) * 128u + col0_init] : 0.0f;
    }
  }

  for (u32 b = 0u, t0 = 0u; t0 < T; b++, t0 += GC) {
    const u32 n = T - t0 < GC ? T - t0 : GC;
    u32 tho = th, rlo = rl, hlo = hl;
    __asm__ volatile("" : "+v"(tho), "+v"(rlo), "+v"(hlo));
    const u32 th = tho, rl = rlo, hl = hlo, col_loc = 16u * cg + rlo;
    const u32 r7 = rl & 7u, col3 = col_loc & 3u;

    /* 1. Coalesced stage: W [32x128] 32B XOR-swizzled + coalesced U [32x32] + 3-tile M + Gc */
    {
#pragma clang loop unroll_count(2)
      for (u32 m = 0u; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5u, c_u2 = e & 31u;
        const gw_u2 wv = r < n ? *(const G gw_u2 *)(W + (unsigned long)(t0 + r) * wrs + h * 128u + 4u * c_u2) : (gw_u2){0u, 0u};
        const u32 swz_c = (c_u2 >> 2u) ^ (r & 7u);
        ((LDSP gw_u2 *)&sq2_u.p1.w[r][swz_c])[c_u2 & 3u] = wv;
      }
      {
        const u32 ur = th >> 3u, uc4 = 4u * (th & 7u);
        const gw_u2 uv = ur < n ? *(const G gw_u2 *)(U + (unsigned long)(t0 + ur) * wrs + h * 128u + dv_blk * 32u + uc4) : (gw_u2){0u, 0u};
        *(LDSP gw_u2 *)&sq2_u.p1.u[ur][uc4] = uv;
      }
      {
        const u32 mr = th >> 3u, mc4 = 4u * (th & 7u);
        const gw_u2 mv = *(const G gw_u2 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
        if (mr < 16u) {
          if (mc4 < 16u) *(LDSP gw_u2 *)&sq2_m[0][mr][mc4] = mv;
        } else {
          if (mc4 < 16u) *(LDSP gw_u2 *)&sq2_m[1][mr - 16u][mc4] = mv;
          else *(LDSP gw_u2 *)&sq2_m[2][mr - 16u][mc4 - 16u] = mv;
        }
      }
      if (th < GC) {
        const float gv = th < n ? Gc[(unsigned long)(t0 + th) * nv + h] : 0.0f;
        const float gn = Gc[(unsigned long)(t0 + n - 1u) * nv + h];
        sq2_eg[th] = th < n ? g16_expf(gv) : 0.0f;
        sq2_dg[th] = th < n ? g16_expf(gn - gv) : 0.0f;
      }
    }
    lbarrier();

    /* 2. Partial ws = W_kq * S_kq (4 WMMAs/wave; U stays untouched at offset 8192 -> ZERO u_pk VGPRs!) */
    gw_f8 ws0 = (gw_f8)(0.0f), ws1 = (gw_f8)(0.0f);
#pragma clang loop unroll(disable)
    for (u32 kk = 0u; kk < 2u; kk++) {
      const gw_s16 sh = gw11_b_bf16(kk ? st1 : st0, s0, s1);
      const u32 sw = (kd0 + kk) ^ r7;
      ws0 = gw11_bf16_wmma(sq2_u.p1.w[rl][sw], sh, ws0);
      ws1 = gw11_bf16_wmma(sq2_u.p1.w[16u + rl][sw], sh, ws1);
    }
    lbarrier();

    if (kq >= 2u) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        sq2_u.p2.red[kq - 2u][2u * v + hl][col_loc] = ws0[v];
        sq2_u.p2.red[kq - 2u][16u + 2u * v + hl][col_loc] = ws1[v];
      }
    }
    lbarrier();
    if (kq == 0u) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        ws0[v] += sq2_u.p2.red[0][2u * v + hl][col_loc];
        ws1[v] += sq2_u.p2.red[0][16u + 2u * v + hl][col_loc];
      }
    } else if (kq == 1u) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        sq2_u.p2.red[1][2u * v + hl][col_loc] += ws0[v];
        sq2_u.p2.red[1][16u + 2u * v + hl][col_loc] += ws1[v];
      }
    }
    lbarrier();
    if (kq == 0u) {
      LDSP __bf16 *dt_row = (LDSP __bf16 *)&sq2_dt[col_loc][0];
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        const float u0 = r0 < n ? g11_bf1_f32(sq2_u.p2.uo[r0][col_loc]) : 0.0f;
        const float u1 = r1 < n ? g11_bf1_f32(sq2_u.p2.uo[r1][col_loc]) : 0.0f;
        const float d0 = r0 < n ? (u0 - (ws0[v] + sq2_u.p2.red[1][r0][col_loc])) : 0.0f;
        const float d1 = r1 < n ? (u1 - (ws1[v] + sq2_u.p2.red[1][r1][col_loc])) : 0.0f;
        const u32 ch0 = (r0 >> 3u) ^ col3, ch1 = (r1 >> 3u) ^ col3;
        dt_row[(ch0 << 3u) | (r0 & 7u)] = gw11_f1_bf16(d0);
        dt_row[(ch1 << 3u) | (r1 & 7u)] = gw11_f1_bf16(d1);
      }
    }
    lbarrier();

    /* 3. Stage Q [32x128] 32B XOR-swizzled & compute partial qs = Q_kq * S_kq */
    {
#pragma clang loop unroll_count(2)
      for (u32 m = 0u; m < 4u; m++) {
        const u32 e = th + NT * m, r = e >> 5u, c_u2 = e & 31u;
        const gw_u2 qv = r < n ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + r) * qrs + kh * 256u + 4u * c_u2) : (gw_u2){0u, 0u};
        const u32 swz_c = (c_u2 >> 2u) ^ (r & 7u);
        ((LDSP gw_u2 *)&sq2_u.q[r][swz_c])[c_u2 & 3u] = qv;
      }
    }
    lbarrier();
    gw_f8 qs0 = (gw_f8)(0.0f), qs1 = (gw_f8)(0.0f);
#pragma clang loop unroll(disable)
    for (u32 kk = 0u; kk < 2u; kk++) {
      const gw_s16 sh = gw11_b_bf16(kk ? st1 : st0, s0, s1);
      const u32 sw = (kd0 + kk) ^ r7;
      qs0 = gw11_bf16_wmma(sq2_u.q[rl][sw], sh, qs0);
      qs1 = gw11_bf16_wmma(sq2_u.q[16u + rl][sw], sh, qs1);
    }
    lbarrier();

    if (kq >= 2u) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        sq2_u.p2.red[kq - 2u][2u * v + hl][col_loc] = qs0[v];
        sq2_u.p2.red[kq - 2u][16u + 2u * v + hl][col_loc] = qs1[v];
      }
    }
    lbarrier();
    if (kq == 0u) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        qs0[v] += sq2_u.p2.red[0][2u * v + hl][col_loc];
        qs1[v] += sq2_u.p2.red[0][16u + 2u * v + hl][col_loc];
      }
    } else if (kq == 1u) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        sq2_u.p2.red[1][2u * v + hl][col_loc] += qs0[v];
        sq2_u.p2.red[1][16u + 2u * v + hl][col_loc] += qs1[v];
      }
    }
    lbarrier();

    if (kq == 0u) {
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        qs0[v] = r0 < n ? sq2_eg[r0] * (qs0[v] + sq2_u.p2.red[1][r0][col_loc]) : 0.0f;
        qs1[v] = r1 < n ? sq2_eg[r1] * (qs1[v] + sq2_u.p2.red[1][r1][col_loc]) : 0.0f;
      }
      {
        const gw_s16 dh0 = g16_load_4(sq2_dt[col_loc], 0u, col3);
        qs0 = gw11_bf16_wmma(gw11_a(&sq2_m[0][rl][0]), dh0, qs0);
        qs1 = gw11_bf16_wmma(gw11_a(&sq2_m[1][rl][0]), dh0, qs1);
      }
      {
        const gw_s16 dh1 = g16_load_4(sq2_dt[col_loc], 1u, col3);
        qs1 = gw11_bf16_wmma(gw11_a(&sq2_m[2][rl][0]), dh1, qs1);
      }
      /* Stage O into sq2_u.p2.uo (offset 8192) -> qs0/qs1 die BEFORE barrier */
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        sq2_u.p2.uo[r0][col_loc] = gw11_f1_bf16(qs0[v]);
        sq2_u.p2.uo[r1][col_loc] = gw11_f1_bf16(qs1[v]);
      }
    }
    lbarrier();

    /* 4. Coalesced 64-bit NT store of O_bf16 + perm ds_store_b64 K^T*dg into sq2_u.p4.kt (offset 0) */
    {
      const u32 orow = th >> 3u, oc4 = 4u * (th & 7u);
      if (orow < n) {
        G gw_u2 *dst = (G gw_u2 *)(O_bf16 + (unsigned long)(t0 + orow) * wrs + h * 128u + dv_blk * 32u + oc4);
        __builtin_nontemporal_store(*(const LDSP gw_u2 *)&sq2_u.p4.o[orow][oc4], dst);
      }
    }
    {
      const u32 kr0 = w << 2u, q4 = w >> 1u, sub = w & 1u, d0 = 4u * l;
      const gw_u2 kv0 = (kr0 + 0u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 0u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const gw_u2 kv1 = (kr0 + 1u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 1u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const gw_u2 kv2 = (kr0 + 2u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 2u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const gw_u2 kv3 = (kr0 + 3u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 3u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const f4 kf0 = g11_bf4_f4(kv0) * sq2_dg[kr0 + 0u];
      const f4 kf1 = g11_bf4_f4(kv1) * sq2_dg[kr0 + 1u];
      const f4 kf2 = g11_bf4_f4(kv2) * sq2_dg[kr0 + 2u];
      const f4 kf3 = g11_bf4_f4(kv3) * sq2_dg[kr0 + 3u];
      ((LDSP gw_u2 *)&sq2_u.p4.kt[d0 + 0u][q4 ^ ((d0 + 0u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.x, kf1.x), g16_f2_bf2(kf2.x, kf3.x)};
      ((LDSP gw_u2 *)&sq2_u.p4.kt[d0 + 1u][q4 ^ ((d0 + 1u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.y, kf1.y), g16_f2_bf2(kf2.y, kf3.y)};
      ((LDSP gw_u2 *)&sq2_u.p4.kt[d0 + 2u][q4 ^ ((d0 + 2u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.z, kf1.z), g16_f2_bf2(kf2.z, kf3.z)};
      ((LDSP gw_u2 *)&sq2_u.p4.kt[d0 + 3u][q4 ^ ((d0 + 3u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.w, kf1.w), g16_f2_bf2(kf2.w, kf3.w)};
    }
    lbarrier();

    {
      const float eg = sq2_eg[n - 1u];
      const u32 d_a = 16u * kd0 + rl, d_b = d_a + 16u;
      const u32 d3 = rl & 3u;
      st0 *= eg;
      st1 *= eg;
#pragma clang loop unroll(disable)
      for (u32 hf = 0u; hf < 2u; hf++) {
        const gw_s16 dh = g16_load_4(sq2_dt[col_loc], hf, col3);
        st0 = gw11_bf16_wmma(g16_load_4(sq2_u.p4.kt[d_a], hf, d3), dh, st0);
        st1 = gw11_bf16_wmma(g16_load_4(sq2_u.p4.kt[d_b], hf, d3), dh, st1);
      }
    }
    lbarrier();
  }

  const u32 col0 = dv_blk * 32u + 16u * cg + rl;
  if (st_f16) {
    G f16 *Swh = (G f16 *)S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
      Swh[(16u * kd0 + 2u * e + hl) * 128u + col0] = (f16)st0[e];
      Swh[(16u * (kd0 + 1u) + 2u * e + hl) * 128u + col0] = (f16)st1[e];
    }
  } else {
    G float *Sw = S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
      Sw[(16u * kd0 + 2u * e + hl) * 128u + col0] = st0[e];
      Sw[(16u * (kd0 + 1u) + 2u * e + hl) * 128u + col0] = st1[e];
    }
  }
}

/* 16B-2: ie_gdn_wy_bf16_v3 (66v / 20,480 B / w=16 = 3 WGs/CU):
 *   Coalesced 64-bit NT Mb store + perm ds_store_b64 V^T/K^T + fast v_exp_f32 + s_setprio(1) */
typedef union {
  struct {
    __bf16 k[GC][128];   /* 8,192 B (preserved across ALL phases) */
    __bf16 q[GC][136];   /* 8,704 B -> 16,896 B */
  } p1;
  struct {
    __bf16 k[GC][128];   /* 8,192 B */
    float L[GC][GC + 4]; /* 4,608 B */
    float A[GC][GC + 4]; /* 4,608 B -> 17,408 B */
  } p2;
  struct {
    __bf16 k[GC][128];   /* 8,192 B */
    u32x4 xt[128][4];    /* 8,192 B: XOR-swizzled [d][q4 ^ (d & 3)] -> 0 bank conflicts + ds_store_b64 */
  } p3;                  /* 16,384 B */
  struct {
    __bf16 k[GC][128];   /* 8,192 B */
    __bf16 out[GC][136]; /* 8,704 B -> 16,896 B */
  } p4;
} gw_wy3_u_t;

static LDS gw_wy3_u_t gw_wy3_u __attribute__((aligned(16)));
static LDS __bf16 gw_wy3_Ab[GC][40] __attribute__((aligned(16)));         /* 2,560 B (also stages Mb) */
static LDS float gw_wy3_G[GC], gw_wy3_b[GC], gw_wy3_lg[GC], gw_wy3_be[GC]; /* 512 B -> 20,480 B = 3 WGs/CU */

KERNEL ie_gdn_wy_bf16_v3(const G __bf16 *qk, const G __bf16 *vv, const G float *bg, G __bf16 *U, G __bf16 *W,
                         G __bf16 *Mb, G float *Gc, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() % nv, b = wgid() / nv, t0 = b * GC, n = T - t0 < GC ? T - t0 : GC;
  const u32 kh = h % nk, th = tid(), w = th >> 5u, l = lane(), hl = l >> 4u, rl = l & 15u;

  {
    gw_u2 qv[4], kv[4];
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      const G __bf16 *src = qk + ((unsigned long)(t0 + r) * nk + kh) * 256u + c4;
      qv[m] = r < n ? *(const G gw_u2 *)src : (gw_u2){0u, 0u};
      kv[m] = r < n ? *(const G gw_u2 *)(src + 128u) : (gw_u2){0u, 0u};
    }
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      *(LDSP gw_u2 *)&gw_wy3_u.p1.q[r][c4] = qv[m];
      *(LDSP gw_u2 *)&gw_wy3_u.p1.k[r][c4] = kv[m];
    }
  }
  if (th < GC) {
    gw_wy3_b[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u] : 0.0f;
    gw_wy3_lg[th] = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u + 1u] : 0.0f;
  }
  lbarrier();
  if (th < GC) {
    float g0 = 0.0f;
    for (u32 r = 0u; r <= th; r++) g0 += gw_wy3_lg[r];
    gw_wy3_G[th] = g0;
    gw_wy3_be[th] = gw_wy3_b[th] * g16_expf(g0);
    if (th < n) Gc[(unsigned long)(t0 + th) * nv + h] = g0;
  }
  lbarrier();

  __builtin_amdgcn_s_setprio(1);
  gw_f8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const u32 is_qk = w >= 3u ? 1u : 0u;
  const u32 ti = is_qk ? (w - 3u) : w;
  const u32 tr = ti >= 1u ? 1u : 0u, tc = ti == 2u ? 1u : 0u;
  if (w < 6u && (tr == 0u || n > 16u)) {
    const u32 a_stride = is_qk ? 136u : 128u;
    const LDSP __bf16 *ap = is_qk ? &gw_wy3_u.p1.q[0][0] : &gw_wy3_u.p1.k[0][0];
#pragma unroll
    for (u32 kd = 0u; kd < 8u; kd++)
      acc = gw11_bf16_wmma(gw11_a(ap + (16u * tr + rl) * a_stride + 16u * kd),
                           gw11_a(&gw_wy3_u.p1.k[16u * tc + rl][16u * kd]), acc);
  }
  __builtin_amdgcn_s_setprio(0);
  lbarrier();

  /* Write L -> p2.L and Mb -> gw_wy3_Ab (LDS) for coalesced 64-bit NT store */
  if (w < 3u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c < r) ? g16_expf(gw_wy3_G[r] - gw_wy3_G[c]) : 0.0f;
      gw_wy3_u.p2.L[r][c] = (r < n && c < r) ? gw_wy3_b[r] * dec * acc[v] : 0.0f;
    }
  } else if (w < 6u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c <= r) ? g16_expf(gw_wy3_G[r] - gw_wy3_G[c]) : 0.0f;
      gw_wy3_Ab[r][c] = gw11_f1_bf16(dec * acc[v]);
    }
  } else if (w == 6u) {
    const u32 c = 16u + rl;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r = 8u * hl + v;
      gw_wy3_Ab[r][c] = gw11_f1_bf16(0.0f);
    }
  }
  lbarrier();

  /* Coalesced 64-bit NT store of Mb [32x32] */
  {
    const u32 mr = th >> 3u, mc4 = 4u * (th & 7u);
    G gw_u2 *dst = (G gw_u2 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
    __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy3_Ab[mr][mc4], dst);
  }
  lbarrier();

  /* Stage 2: Exact FP32 block inversion A = (I + L)^-1 */
  if (w < 2u && hl == 0u) {
    const u32 blk = w * 16u, c = rl;
    float col_a[16];
#pragma unroll
    for (u32 r = 0u; r < 16u; r++) col_a[r] = (r == c) ? 1.0f : 0.0f;
    for (u32 r = 1u; r < 16u; r++) {
      float sum = 0.0f;
      if (c < r) {
        for (u32 k = c; k < r; k++) sum -= gw_wy3_u.p2.L[blk + r][blk + k] * col_a[k];
        col_a[r] = sum;
      }
    }
#pragma unroll
    for (u32 r = 0u; r < 16u; r++) {
      gw_wy3_u.p2.A[blk + r][blk + c] = col_a[r];
      gw_wy3_Ab[blk + r][blk + c] = gw11_f1_bf16(col_a[r]);
    }
    if (w == 0u) {
#pragma unroll
      for (u32 r = 0u; r < 16u; r++) gw_wy3_Ab[r][16u + c] = gw11_f1_bf16(0.0f);
    }
  }
  lbarrier();
  {
    const u32 r = th >> 4u, c = th & 15u;
    float t10 = 0.0f;
    for (u32 k = 0u; k <= r; k++) t10 -= gw_wy3_u.p2.A[16u + r][16u + k] * gw_wy3_u.p2.L[16u + k][c];
    gw_wy3_u.p2.A[r][16u + c] = t10;
  }
  lbarrier();
  {
    const u32 r = th >> 4u, c = th & 15u;
    float a10 = 0.0f;
    for (u32 k = c; k < 16u; k++) a10 += gw_wy3_u.p2.A[r][16u + k] * gw_wy3_u.p2.A[k][c];
    gw_wy3_Ab[16u + r][c] = gw11_f1_bf16(a10);
  }
  lbarrier();

  /* Stage 3A: U = A * (beta * V) with perm ds_store_b64 V^T */
  {
    const u32 r0 = w << 2u;
    gw_u2 vv4[4];
#pragma unroll
    for (u32 ri = 0u; ri < 4u; ri++) {
      const u32 r = r0 + ri;
      vv4[ri] = r < n ? *(const G gw_u2 *)(vv + ((unsigned long)(t0 + r) * nv + h) * 128u + 4u * l) : (gw_u2){0u, 0u};
    }
    const f4 f0 = g11_bf4_f4(vv4[0]) * gw_wy3_b[r0 + 0u];
    const f4 f1 = g11_bf4_f4(vv4[1]) * gw_wy3_b[r0 + 1u];
    const f4 f2 = g11_bf4_f4(vv4[2]) * gw_wy3_b[r0 + 2u];
    const f4 f3 = g11_bf4_f4(vv4[3]) * gw_wy3_b[r0 + 3u];
    const u32 q4 = w >> 1u, sub = w & 1u, d0 = 4u * l;
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 0u][q4 ^ ((d0 + 0u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.x, f1.x), g16_f2_bf2(f2.x, f3.x)};
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 1u][q4 ^ ((d0 + 1u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.y, f1.y), g16_f2_bf2(f2.y, f3.y)};
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 2u][q4 ^ ((d0 + 2u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.z, f1.z), g16_f2_bf2(f2.z, f3.z)};
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 3u][q4 ^ ((d0 + 3u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.w, f1.w), g16_f2_bf2(f2.w, f3.w)};
  }
  lbarrier();
  {
    const u32 col = 16u * w + rl, d3 = rl & 3u;
    __builtin_amdgcn_s_setprio(1);
    const gw_s16 b0 = g16_load_4(gw_wy3_u.p3.xt[col], 0u, d3);
    const gw_s16 b1 = g16_load_4(gw_wy3_u.p3.xt[col], 1u, d3);
    gw_f8 u0 = (gw_f8)(0.0f), u1 = (gw_f8)(0.0f);
    u0 = gw11_bf16_wmma(gw11_a(&gw_wy3_Ab[rl][0]), b0, u0);
    u1 = gw11_bf16_wmma(gw11_a(&gw_wy3_Ab[16u + rl][0]), b0, u1);
    u1 = gw11_bf16_wmma(gw11_a(&gw_wy3_Ab[16u + rl][16]), b1, u1);
    __builtin_amdgcn_s_setprio(0);
    lbarrier();
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      gw_wy3_u.p4.out[2u * v + hl][col] = gw11_f1_bf16(u0[v]);
      gw_wy3_u.p4.out[16u + 2u * v + hl][col] = gw11_f1_bf16(u1[v]);
    }
    lbarrier();
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      if (r < n) {
        G gw_u2 *dst = (G gw_u2 *)(U + ((unsigned long)(t0 + r) * nv + h) * 128u + c4);
        __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy3_u.p4.out[r][c4], dst);
      }
    }
  }
  lbarrier();

  /* Stage 3B: W = A * (beta*gamma * K) -> K already in LDS, perm ds_store_b64 K^T */
  {
    const u32 r0 = w << 2u;
    gw_u2 kv4[4];
#pragma unroll
    for (u32 ri = 0u; ri < 4u; ri++) kv4[ri] = *(const LDSP gw_u2 *)&gw_wy3_u.p3.k[r0 + ri][4u * l];
    const f4 f0 = g11_bf4_f4(kv4[0]) * gw_wy3_be[r0 + 0u];
    const f4 f1 = g11_bf4_f4(kv4[1]) * gw_wy3_be[r0 + 1u];
    const f4 f2 = g11_bf4_f4(kv4[2]) * gw_wy3_be[r0 + 2u];
    const f4 f3 = g11_bf4_f4(kv4[3]) * gw_wy3_be[r0 + 3u];
    const u32 q4 = w >> 1u, sub = w & 1u, d0 = 4u * l;
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 0u][q4 ^ ((d0 + 0u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.x, f1.x), g16_f2_bf2(f2.x, f3.x)};
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 1u][q4 ^ ((d0 + 1u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.y, f1.y), g16_f2_bf2(f2.y, f3.y)};
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 2u][q4 ^ ((d0 + 2u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.z, f1.z), g16_f2_bf2(f2.z, f3.z)};
    ((LDSP gw_u2 *)&gw_wy3_u.p3.xt[d0 + 3u][q4 ^ ((d0 + 3u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.w, f1.w), g16_f2_bf2(f2.w, f3.w)};
  }
  lbarrier();
  {
    const u32 col = 16u * w + rl, d3 = rl & 3u;
    __builtin_amdgcn_s_setprio(1);
    const gw_s16 b0 = g16_load_4(gw_wy3_u.p3.xt[col], 0u, d3);
    const gw_s16 b1 = g16_load_4(gw_wy3_u.p3.xt[col], 1u, d3);
    gw_f8 w0 = (gw_f8)(0.0f), w1 = (gw_f8)(0.0f);
    w0 = gw11_bf16_wmma(gw11_a(&gw_wy3_Ab[rl][0]), b0, w0);
    w1 = gw11_bf16_wmma(gw11_a(&gw_wy3_Ab[16u + rl][0]), b0, w1);
    w1 = gw11_bf16_wmma(gw11_a(&gw_wy3_Ab[16u + rl][16]), b1, w1);
    __builtin_amdgcn_s_setprio(0);
    lbarrier();
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      gw_wy3_u.p4.out[2u * v + hl][col] = gw11_f1_bf16(w0[v]);
      gw_wy3_u.p4.out[16u + 2u * v + hl][col] = gw11_f1_bf16(w1[v]);
    }
    lbarrier();
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      if (r < n) {
        G gw_u2 *dst = (G gw_u2 *)(W + ((unsigned long)(t0 + r) * nv + h) * 128u + c4);
        __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy3_u.p4.out[r][c4], dst);
      }
    }
  }
}


/* === PATCH 20B: GDN SEQ V3 (6 BARRIERS, 1-WAVE) & WY V4 (0 PRIO, DPP SCAN) === */
#if defined(IE_CPU_SIM)
#define g20_rfl(x) (x)
#else
#define g20_rfl(x) __builtin_amdgcn_readfirstlane((int)(x))
#endif

static LDS union {
  float red[3u][GC][32u];     /* 12,288 B: 3-slot FP32 reduction -> 1 barrier! */
  u32x4 kt[128u][4u];         /*  8,192 B: XOR-swizzled K^T*dg */
} sq3_u __attribute__((aligned(16)));
static LDS __bf16 sq3_m[3u][16u][16u] __attribute__((aligned(16))); /* 1,536 B */
static LDS u32x4 sq3_dt[32u][4u] __attribute__((aligned(16)));      /* 2,048 B */
static LDS float sq3_eg[GC], sq3_dg[GC];                            /*   256 B -> 16,128 B <= 16,384 B (4 WGs/CU!) */

static inline __attribute__((always_inline)) gw_s16 g20_ld_a16(const G __bf16 *p) {
  u32x4 v[2] = { ((const G u32x4 *)p)[0], ((const G u32x4 *)p)[1] };
  return __builtin_bit_cast(gw_s16, v);
}

KERNEL ie_gdn_seq_bf16_d32_v3(const G __bf16 *qk, const G __bf16 *U, const G __bf16 *W, const G __bf16 *Mb,
                              const G float *Gc, G __bf16 *O_bf16, G float *S, u32 c, u32 ns, u32 pos,
                              u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() >> 2u, dv_blk = wgid() & 3u;
  if (h >= nv || T == 0u) return;
  const u32 kh = h % nk;
  const u32 w = (u32)g20_rfl(tid() >> 5u);
  const u32 cg = w & 1u, kq = w >> 1u, kd0 = 2u * kq;
  const unsigned long slot = (unsigned long)nv * 16384u;
  const unsigned long wrs = (unsigned long)nv * 128u, qrs = (unsigned long)nk * 256u;
  const int st_f16 = (ns & 0x80000000u) != 0u;
  ns &= 0x7FFFFFFFu;

  gw_f8 st0, st1;
  {
    const u32 l0 = lane(), hl0 = l0 >> 4u, rl0 = l0 & 15u;
    const u32 col0_init = dv_blk * 32u + 16u * cg + rl0;
    if (st_f16) {
      const G f16 *Sph = (const G f16 *)S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) {
        st0[e] = pos ? (float)Sph[(16u * kd0 + 2u * e + hl0) * 128u + col0_init] : 0.0f;
        st1[e] = pos ? (float)Sph[(16u * (kd0 + 1u) + 2u * e + hl0) * 128u + col0_init] : 0.0f;
      }
    } else {
      const G float *Sp = S + (unsigned long)c * slot + (unsigned long)h * 16384u;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) {
        st0[e] = pos ? Sp[(16u * kd0 + 2u * e + hl0) * 128u + col0_init] : 0.0f;
        st1[e] = pos ? Sp[(16u * (kd0 + 1u) + 2u * e + hl0) * 128u + col0_init] : 0.0f;
      }
    }
  }

  for (u32 b = 0u, t0 = 0u; t0 < T; b++, t0 += GC) {
    const u32 n = T - t0 < GC ? T - t0 : GC;
    /* 1. Stage M (1.5 KB) + eg/dg (256 B) */
    {
      u32 l1 = lane(); __asm__ volatile("" : "+v"(l1));
      const u32 th = (w << 5u) | l1;
      const u32 mr = th >> 3u, mc4 = 4u * (th & 7u);
      const gw_u2 mv = *(const G gw_u2 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
      if (mr < 16u) {
        if (mc4 < 16u) *(LDSP gw_u2 *)&sq3_m[0][mr][mc4] = mv;
      } else {
        if (mc4 < 16u) *(LDSP gw_u2 *)&sq3_m[1][mr - 16u][mc4] = mv;
        else *(LDSP gw_u2 *)&sq3_m[2][mr - 16u][mc4 - 16u] = mv;
      }
      if (th < GC) {
        const float gv = th < n ? Gc[(unsigned long)(t0 + th) * nv + h] : 0.0f;
        const float gn = Gc[(unsigned long)(t0 + n - 1u) * nv + h];
        sq3_eg[th] = th < n ? g16_expf(gv) : 0.0f;
        sq3_dg[th] = th < n ? g16_expf(gn - gv) : 0.0f;
      }
    }

    /* 2. DIRECT-W: ws = W*S */
    gw_f8 acc0 = (gw_f8)(0.0f); __asm__ volatile("" : "+v"(acc0));
    gw_f8 acc1 = (gw_f8)(0.0f); __asm__ volatile("" : "+v"(acc1));
    {
      u32 l2 = lane(); __asm__ volatile("" : "+v"(l2));
      const u32 hl = l2 >> 4u, rl = l2 & 15u;
      const u32 s0 = hl ? 0x01000504u : 0x05040100u, s1 = hl ? 0x03020706u : 0x07060302u;
      const u32 r0_ok = rl < n, r1_ok = (16u + rl) < n;
      const G __bf16 *wp0 = W + (unsigned long)(t0 + (r0_ok ? rl : 0u)) * wrs + h * 128u + 16u * kd0;
      const G __bf16 *wp1 = W + (unsigned long)(t0 + (r1_ok ? (16u + rl) : 0u)) * wrs + h * 128u + 16u * kd0;
      const gw_s16 z16 = (gw_s16)(0);
#pragma clang loop unroll(disable)
      for (u32 kk = 0u; kk < 2u; kk++) {
        const gw_s16 sh = gw11_b_bf16(kk ? st1 : st0, s0, s1);
        const u32 ko = 16u * kk;
        gw_s16 wa = r0_ok ? g20_ld_a16(wp0 + ko) : z16; __asm__ volatile("" : "+v"(wa));
        acc0 = gw11_bf16_wmma(wa, sh, acc0); __asm__ volatile("" : "+v"(acc0));
        wa = r1_ok ? g20_ld_a16(wp1 + ko) : z16; __asm__ volatile("" : "+v"(wa));
        acc1 = gw11_bf16_wmma(wa, sh, acc1); __asm__ volatile("" : "+v"(acc1));
      }
      if (kq > 0u) {
        const u32 col_loc = 16u * cg + rl;
#pragma unroll
        for (u32 v = 0u; v < 8u; v++) {
          sq3_u.red[kq - 1u][2u * v + hl][col_loc] = acc0[v];
          sq3_u.red[kq - 1u][16u + 2u * v + hl][col_loc] = acc1[v];
        }
      }
    }
    lbarrier(); /* B1 */

    /* 3. OVERLAP: kq==0 reduces ws + direct U -> sq3_dt WHILE kq=1..3 compute qs = Q*S */
    if (kq == 0u) {
      u32 l3 = lane(); __asm__ volatile("" : "+v"(l3));
      const u32 hl = l3 >> 4u, rl = l3 & 15u, col_loc = 16u * cg + rl, col3 = col_loc & 3u;
      LDSP __bf16 *dt_row = (LDSP __bf16 *)&sq3_dt[col_loc][0];
      const G __bf16 *ub = U + (unsigned long)t0 * wrs + h * 128u + dv_blk * 32u + col_loc;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        const float u0 = r0 < n ? g11_bf1_f32(ub[(unsigned long)r0 * wrs]) : 0.0f;
        const float u1 = r1 < n ? g11_bf1_f32(ub[(unsigned long)r1 * wrs]) : 0.0f;
        const float s_w0 = (acc0[v] + sq3_u.red[0][r0][col_loc]) + (sq3_u.red[1][r0][col_loc] + sq3_u.red[2][r0][col_loc]);
        const float s_w1 = (acc1[v] + sq3_u.red[0][r1][col_loc]) + (sq3_u.red[1][r1][col_loc] + sq3_u.red[2][r1][col_loc]);
        const float d0 = r0 < n ? (u0 - s_w0) : 0.0f;
        const float d1 = r1 < n ? (u1 - s_w1) : 0.0f;
        const u32 ch0 = (r0 >> 3u) ^ col3, ch1 = (r1 >> 3u) ^ col3;
        dt_row[(ch0 << 3u) | (r0 & 7u)] = gw11_f1_bf16(d0);
        dt_row[(ch1 << 3u) | (r1 & 7u)] = gw11_f1_bf16(d1);
      }
    } else {
      u32 l3 = lane(); __asm__ volatile("" : "+v"(l3));
      const u32 hl = l3 >> 4u, rl = l3 & 15u;
      acc0 = (gw_f8)(0.0f); __asm__ volatile("" : "+v"(acc0));
      acc1 = (gw_f8)(0.0f); __asm__ volatile("" : "+v"(acc1));
      const u32 s0 = hl ? 0x01000504u : 0x05040100u, s1 = hl ? 0x03020706u : 0x07060302u;
      const u32 r0_ok = rl < n, r1_ok = (16u + rl) < n;
      const G __bf16 *qp0 = qk + (unsigned long)(t0 + (r0_ok ? rl : 0u)) * qrs + kh * 256u + 16u * kd0;
      const G __bf16 *qp1 = qk + (unsigned long)(t0 + (r1_ok ? (16u + rl) : 0u)) * qrs + kh * 256u + 16u * kd0;
      const gw_s16 z16 = (gw_s16)(0);
#pragma clang loop unroll(disable)
      for (u32 kk = 0u; kk < 2u; kk++) {
        const gw_s16 sh = gw11_b_bf16(kk ? st1 : st0, s0, s1);
        const u32 ko = 16u * kk;
        gw_s16 qa = r0_ok ? g20_ld_a16(qp0 + ko) : z16; __asm__ volatile("" : "+v"(qa));
        acc0 = gw11_bf16_wmma(qa, sh, acc0); __asm__ volatile("" : "+v"(acc0));
        qa = r1_ok ? g20_ld_a16(qp1 + ko) : z16; __asm__ volatile("" : "+v"(qa));
        acc1 = gw11_bf16_wmma(qa, sh, acc1); __asm__ volatile("" : "+v"(acc1));
      }
    }
    lbarrier(); /* B2 */

    /* 4. OVERLAP: kq=1..3 write red_qs WHILE kq==0 computes its own Q*S */
    if (kq > 0u) {
      u32 l4 = lane(); __asm__ volatile("" : "+v"(l4));
      const u32 hl = l4 >> 4u, rl = l4 & 15u, col_loc = 16u * cg + rl;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        sq3_u.red[kq - 1u][2u * v + hl][col_loc] = acc0[v];
        sq3_u.red[kq - 1u][16u + 2u * v + hl][col_loc] = acc1[v];
      }
    } else {
      u32 l4 = lane(); __asm__ volatile("" : "+v"(l4));
      const u32 hl = l4 >> 4u, rl = l4 & 15u;
      acc0 = (gw_f8)(0.0f); __asm__ volatile("" : "+v"(acc0));
      acc1 = (gw_f8)(0.0f); __asm__ volatile("" : "+v"(acc1));
      const u32 s0 = hl ? 0x01000504u : 0x05040100u, s1 = hl ? 0x03020706u : 0x07060302u;
      const u32 r0_ok = rl < n, r1_ok = (16u + rl) < n;
      const G __bf16 *qp0 = qk + (unsigned long)(t0 + (r0_ok ? rl : 0u)) * qrs + kh * 256u;
      const G __bf16 *qp1 = qk + (unsigned long)(t0 + (r1_ok ? (16u + rl) : 0u)) * qrs + kh * 256u;
      const gw_s16 z16 = (gw_s16)(0);
#pragma clang loop unroll(disable)
      for (u32 kk = 0u; kk < 2u; kk++) {
        const gw_s16 sh = gw11_b_bf16(kk ? st1 : st0, s0, s1);
        const u32 ko = 16u * kk;
        gw_s16 qa = r0_ok ? g20_ld_a16(qp0 + ko) : z16; __asm__ volatile("" : "+v"(qa));
        acc0 = gw11_bf16_wmma(qa, sh, acc0); __asm__ volatile("" : "+v"(acc0));
        qa = r1_ok ? g20_ld_a16(qp1 + ko) : z16; __asm__ volatile("" : "+v"(qa));
        acc1 = gw11_bf16_wmma(qa, sh, acc1); __asm__ volatile("" : "+v"(acc1));
      }
    }
    lbarrier(); /* B3 */

    /* 5. kq==0: reduce qs, scale by eg, M*dt in-place, direct NT store O_bf16 */
    if (kq == 0u) {
      u32 l5 = lane(); __asm__ volatile("" : "+v"(l5));
      const u32 hl = l5 >> 4u, rl = l5 & 15u, col_loc = 16u * cg + rl, col3 = col_loc & 3u;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        const float q0s = (acc0[v] + sq3_u.red[0][r0][col_loc]) + (sq3_u.red[1][r0][col_loc] + sq3_u.red[2][r0][col_loc]);
        const float q1s = (acc1[v] + sq3_u.red[0][r1][col_loc]) + (sq3_u.red[1][r1][col_loc] + sq3_u.red[2][r1][col_loc]);
        acc0[v] = r0 < n ? sq3_eg[r0] * q0s : 0.0f;
        acc1[v] = r1 < n ? sq3_eg[r1] * q1s : 0.0f;
      }
      __asm__ volatile("" : "+v"(acc0), "+v"(acc1));
      {
        const gw_s16 dh0 = g16_load_4(sq3_dt[col_loc], 0u, col3);
        acc0 = gw11_bf16_wmma(gw11_a(&sq3_m[0][rl][0]), dh0, acc0); __asm__ volatile("" : "+v"(acc0));
        acc1 = gw11_bf16_wmma(gw11_a(&sq3_m[1][rl][0]), dh0, acc1); __asm__ volatile("" : "+v"(acc1));
      }
      {
        const gw_s16 dh1 = g16_load_4(sq3_dt[col_loc], 1u, col3);
        acc1 = gw11_bf16_wmma(gw11_a(&sq3_m[2][rl][0]), dh1, acc1); __asm__ volatile("" : "+v"(acc1));
      }
      G __bf16 *ob = O_bf16 + (unsigned long)t0 * wrs + h * 128u + dv_blk * 32u + col_loc;
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        const u32 r0 = 2u * v + hl, r1 = 16u + r0;
        if (r0 < n) __builtin_nontemporal_store(gw11_f1_bf16(acc0[v]), &ob[(unsigned long)r0 * wrs]);
        if (r1 < n) __builtin_nontemporal_store(gw11_f1_bf16(acc1[v]), &ob[(unsigned long)r1 * wrs]);
      }
    }
    lbarrier(); /* B4 */

    /* 6. Transpose-store K^T*dg into sq3_u.kt + update state S */
    {
      u32 l6 = lane(); __asm__ volatile("" : "+v"(l6));
      const u32 kr0 = w << 2u, q4 = w >> 1u, sub = w & 1u, d0 = 4u * l6;
      const gw_u2 kv0 = (kr0 + 0u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 0u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const gw_u2 kv1 = (kr0 + 1u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 1u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const gw_u2 kv2 = (kr0 + 2u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 2u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const gw_u2 kv3 = (kr0 + 3u < n) ? *(const G gw_u2 *)(qk + (unsigned long)(t0 + kr0 + 3u) * qrs + kh * 256u + 128u + d0) : (gw_u2){0u, 0u};
      const f4 kf0 = g11_bf4_f4(kv0) * sq3_dg[kr0 + 0u];
      const f4 kf1 = g11_bf4_f4(kv1) * sq3_dg[kr0 + 1u];
      const f4 kf2 = g11_bf4_f4(kv2) * sq3_dg[kr0 + 2u];
      const f4 kf3 = g11_bf4_f4(kv3) * sq3_dg[kr0 + 3u];
      ((LDSP gw_u2 *)&sq3_u.kt[d0 + 0u][q4 ^ ((d0 + 0u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.x, kf1.x), g16_f2_bf2(kf2.x, kf3.x)};
      ((LDSP gw_u2 *)&sq3_u.kt[d0 + 1u][q4 ^ ((d0 + 1u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.y, kf1.y), g16_f2_bf2(kf2.y, kf3.y)};
      ((LDSP gw_u2 *)&sq3_u.kt[d0 + 2u][q4 ^ ((d0 + 2u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.z, kf1.z), g16_f2_bf2(kf2.z, kf3.z)};
      ((LDSP gw_u2 *)&sq3_u.kt[d0 + 3u][q4 ^ ((d0 + 3u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(kf0.w, kf1.w), g16_f2_bf2(kf2.w, kf3.w)};
    }
    lbarrier(); /* B5 */

    {
      u32 l7 = lane(); __asm__ volatile("" : "+v"(l7));
      const u32 rl = l7 & 15u, col_loc = 16u * cg + rl, col3 = col_loc & 3u;
      const float eg = sq3_eg[n - 1u];
      const u32 d_a = 16u * kd0 + rl, d_b = d_a + 16u;
      const u32 d3 = rl & 3u;
      st0 *= eg;
      st1 *= eg;
#pragma clang loop unroll(disable)
      for (u32 hf = 0u; hf < 2u; hf++) {
        const gw_s16 dh = g16_load_4(sq3_dt[col_loc], hf, col3);
        st0 = gw11_bf16_wmma(g16_load_4(sq3_u.kt[d_a], hf, d3), dh, st0);
        st1 = gw11_bf16_wmma(g16_load_4(sq3_u.kt[d_b], hf, d3), dh, st1);
      }
    }
    lbarrier(); /* B6 */
  }

  {
    const u32 l0 = lane(), hl0 = l0 >> 4u, rl0 = l0 & 15u;
    const u32 col0 = dv_blk * 32u + 16u * cg + rl0;
    if (st_f16) {
      G f16 *Swh = (G f16 *)S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) {
        Swh[(16u * kd0 + 2u * e + hl0) * 128u + col0] = (f16)st0[e];
        Swh[(16u * (kd0 + 1u) + 2u * e + hl0) * 128u + col0] = (f16)st1[e];
      }
    } else {
      G float *Sw = S + (unsigned long)((c + T - 1u) % ns) * slot + (unsigned long)h * 16384u;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) {
        Sw[(16u * kd0 + 2u * e + hl0) * 128u + col0] = st0[e];
        Sw[(16u * (kd0 + 1u) + 2u * e + hl0) * 128u + col0] = st1[e];
      }
    }
  }
}

/* === PATCH 20B-2: ie_gdn_wy_bf16_v4 (0 s_setprio, EXEC-safe 5-step Wave-0 DPP scan, 11 barriers vs 15, 65v w=16) === */
static inline __attribute__((always_inline)) float g20_scan32(float x, u32 l) {
  /* Unconditional row_shr:1,2,4,8 with old=0.0f (EXEC=0xFFFFFFFF across wave 0, zero predication!) */
  x += I2F(__builtin_amdgcn_update_dpp(F2I(0.0f), F2I(x), 0x111, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_update_dpp(F2I(0.0f), F2I(x), 0x112, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_update_dpp(F2I(0.0f), F2I(x), 0x114, 0xF, 0xF, false));
  x += I2F(__builtin_amdgcn_update_dpp(F2I(0.0f), F2I(x), 0x118, 0xF, 0xF, false));
  const float hi_add = I2F(__builtin_amdgcn_readlane(F2I(x), 15u));
  if (l >= 16u) x += hi_add;
  return x;
}

typedef union {
  struct {
    __bf16 k[GC][128];   /* 8,192 B (offset 0..8191) */
    __bf16 q[GC][136];   /* 8,704 B -> 16,896 B */
  } p1;
  struct {
    __bf16 k[GC][128];   /* 8,192 B */
    float L[GC][GC + 4]; /* 4,608 B */
    float A[GC][GC + 4]; /* 4,608 B -> 17,408 B */
  } p2;
  struct {
    __bf16 k[GC][128];   /* 8,192 B (offset 0..8191) */
    u32x4 xt[128][4];    /* 8,192 B (offset 8192..16383) */
  } p3;
  struct {
    __bf16 out_lo[GC][136]; /* 8,704 B (offset 0..8703) */
    __bf16 out_hi[GC][136]; /* 8,704 B (offset 8704..17407: 100% disjoint from p3.k [0..8191]!) */
  } p4;
} gw_wy4_u_t;

static LDS gw_wy4_u_t gw_wy4_u __attribute__((aligned(16)));
static LDS __bf16 gw_wy4_Ab[GC][40] __attribute__((aligned(16)));   /* 2,560 B */
static LDS float gw_wy4_G[GC], gw_wy4_b[GC], gw_wy4_be[GC];         /*   384 B -> 20,352 B (3 WGs/CU!) */

KERNEL ie_gdn_wy_bf16_v4(const G __bf16 *qk, const G __bf16 *vv, const G float *bg, G __bf16 *U, G __bf16 *W,
                         G __bf16 *Mb, G float *Gc, u32 T, u32 nk, u32 nv) {
  const u32 h = wgid() % nv, b = wgid() / nv, t0 = b * GC, n = T - t0 < GC ? T - t0 : GC;
  const u32 kh = h % nk, th = tid(), w = th >> 5u, l = lane(), hl = l >> 4u, rl = l & 15u;

  {
    gw_u2 qv[4], kv[4];
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      const G __bf16 *src = qk + ((unsigned long)(t0 + r) * nk + kh) * 256u + c4;
      qv[m] = r < n ? *(const G gw_u2 *)src : (gw_u2){0u, 0u};
      kv[m] = r < n ? *(const G gw_u2 *)(src + 128u) : (gw_u2){0u, 0u};
    }
    if (th < GC) {
      const float bv = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u] : 0.0f;
      const float lgv = th < n ? bg[((unsigned long)(t0 + th) * nv + h) * 2u + 1u] : 0.0f;
      const float g0 = g20_scan32(lgv, l);
      gw_wy4_b[th] = bv;
      gw_wy4_G[th] = g0;
      gw_wy4_be[th] = bv * g16_expf(g0);
      if (th < n) Gc[(unsigned long)(t0 + th) * nv + h] = g0;
    }
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      *(LDSP gw_u2 *)&gw_wy4_u.p1.q[r][c4] = qv[m];
      *(LDSP gw_u2 *)&gw_wy4_u.p1.k[r][c4] = kv[m];
    }
  }
  lbarrier(); /* B1: q, k, G, b, be ALL ready */

  gw_f8 acc = (gw_f8)(0.0f);
  const u32 is_qk = w >= 3u ? 1u : 0u;
  const u32 ti = is_qk ? (w - 3u) : w;
  const u32 tr = ti >= 1u ? 1u : 0u, tc = ti == 2u ? 1u : 0u;
  if (w < 6u && (tr == 0u || n > 16u)) {
    const u32 a_stride = is_qk ? 136u : 128u;
    const LDSP __bf16 *ap = is_qk ? &gw_wy4_u.p1.q[0][0] : &gw_wy4_u.p1.k[0][0];
#pragma unroll
    for (u32 kd = 0u; kd < 8u; kd++)
      acc = gw11_bf16_wmma(gw11_a(ap + (16u * tr + rl) * a_stride + 16u * kd),
                           gw11_a(&gw_wy4_u.p1.k[16u * tc + rl][16u * kd]), acc);
  }
  lbarrier(); /* B2: p1.q dead -> write p2.L and Mb */

  if (w < 3u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c < r) ? g16_expf(gw_wy4_G[r] - gw_wy4_G[c]) : 0.0f;
      gw_wy4_u.p2.L[r][c] = (r < n && c < r) ? gw_wy4_b[r] * dec * acc[v] : 0.0f;
    }
  } else if (w < 6u) {
    const u32 c = 16u * tc + rl;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r = 16u * tr + 2u * v + hl;
      const float dec = (r < n && c <= r) ? g16_expf(gw_wy4_G[r] - gw_wy4_G[c]) : 0.0f;
      gw_wy4_Ab[r][c] = gw11_f1_bf16(dec * acc[v]);
    }
  } else if (w == 6u) {
    const u32 c = 16u + rl;
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      const u32 r = 8u * hl + v;
      gw_wy4_Ab[r][c] = gw11_f1_bf16(0.0f);
    }
  }
  lbarrier(); /* B3: L + Mb ready */

  /* Overlap: prefetch V global across all 8 waves + w=0..1 invert diag L into p2.A WHILE w=2..5 NT-store Mb! */
  gw_u2 vv4[4];
  {
    const u32 r0 = w << 2u;
#pragma unroll
    for (u32 ri = 0u; ri < 4u; ri++) {
      const u32 r = r0 + ri;
      vv4[ri] = r < n ? *(const G gw_u2 *)(vv + ((unsigned long)(t0 + r) * nv + h) * 128u + 4u * l) : (gw_u2){0u, 0u};
    }
  }
  if (w < 2u) {
    if (hl == 0u) {
      const u32 blk = w * 16u, c = rl;
      float col_a[16];
#pragma unroll
      for (u32 r = 0u; r < 16u; r++) col_a[r] = (r == c) ? 1.0f : 0.0f;
      for (u32 r = 1u; r < 16u; r++) {
        float sum = 0.0f;
        if (c < r) {
          for (u32 k = c; k < r; k++) sum -= gw_wy4_u.p2.L[blk + r][blk + k] * col_a[k];
          col_a[r] = sum;
        }
      }
#pragma unroll
      for (u32 r = 0u; r < 16u; r++) gw_wy4_u.p2.A[blk + r][blk + c] = col_a[r];
    }
  } else if (w < 6u) {
    const u32 id0 = (w - 2u) * 32u + l;
#pragma unroll
    for (u32 s = 0u; s < 2u; s++) {
      const u32 e = id0 + 128u * s, mr = e >> 3u, mc4 = 4u * (e & 7u);
      G gw_u2 *dst = (G gw_u2 *)(Mb + (((unsigned long)b * nv + h) * GC + mr) * GC + mc4);
      __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy4_Ab[mr][mc4], dst);
    }
  }
  lbarrier(); /* B4: diag A ready AND Mb NT stores finished reading Ab! */

  {
    const u32 r = th >> 4u, c = th & 15u;
    float t10 = 0.0f;
    for (u32 k = 0u; k <= r; k++) t10 -= gw_wy4_u.p2.A[16u + r][16u + k] * gw_wy4_u.p2.L[16u + k][c];
    gw_wy4_u.p2.A[r][16u + c] = t10;
    gw_wy4_Ab[r][c] = gw11_f1_bf16(gw_wy4_u.p2.A[r][c]);
    gw_wy4_Ab[16u + r][16u + c] = gw11_f1_bf16(gw_wy4_u.p2.A[16u + r][16u + c]);
    gw_wy4_Ab[r][16u + c] = gw11_f1_bf16(0.0f);
  }
  lbarrier(); /* B5: t10 ready */
  {
    const u32 r = th >> 4u, c = th & 15u;
    float a10 = 0.0f;
    for (u32 k = c; k < 16u; k++) a10 += gw_wy4_u.p2.A[r][16u + k] * gw_wy4_u.p2.A[k][c];
    gw_wy4_Ab[16u + r][c] = gw11_f1_bf16(a10);
  }
  lbarrier(); /* B6: Ab ready AND p2.L/A dead */

  /* Stage 3A: U = A * (beta * V) using already-loaded vv4 */
  {
    const u32 r0 = w << 2u;
    const f4 f0 = g11_bf4_f4(vv4[0]) * gw_wy4_b[r0 + 0u];
    const f4 f1 = g11_bf4_f4(vv4[1]) * gw_wy4_b[r0 + 1u];
    const f4 f2 = g11_bf4_f4(vv4[2]) * gw_wy4_b[r0 + 2u];
    const f4 f3 = g11_bf4_f4(vv4[3]) * gw_wy4_b[r0 + 3u];
    const u32 q4 = w >> 1u, sub = w & 1u, d0 = 4u * l;
    ((LDSP gw_u2 *)&gw_wy4_u.p3.xt[d0 + 0u][q4 ^ ((d0 + 0u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.x, f1.x), g16_f2_bf2(f2.x, f3.x)};
    ((LDSP gw_u2 *)&gw_wy4_u.p3.xt[d0 + 1u][q4 ^ ((d0 + 1u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.y, f1.y), g16_f2_bf2(f2.y, f3.y)};
    ((LDSP gw_u2 *)&gw_wy4_u.p3.xt[d0 + 2u][q4 ^ ((d0 + 2u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.z, f1.z), g16_f2_bf2(f2.z, f3.z)};
    ((LDSP gw_u2 *)&gw_wy4_u.p3.xt[d0 + 3u][q4 ^ ((d0 + 3u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.w, f1.w), g16_f2_bf2(f2.w, f3.w)};
  }
  lbarrier(); /* B7: V^T ready */
  {
    const u32 col = 16u * w + rl, d3 = rl & 3u;
    const gw_s16 b0 = g16_load_4(gw_wy4_u.p3.xt[col], 0u, d3);
    const gw_s16 b1 = g16_load_4(gw_wy4_u.p3.xt[col], 1u, d3);
    gw_f8 u0 = (gw_f8)(0.0f), u1 = (gw_f8)(0.0f);
    u0 = gw11_bf16_wmma(gw11_a(&gw_wy4_Ab[rl][0]), b0, u0);
    u1 = gw11_bf16_wmma(gw11_a(&gw_wy4_Ab[16u + rl][0]), b0, u1);
    u1 = gw11_bf16_wmma(gw11_a(&gw_wy4_Ab[16u + rl][16]), b1, u1);
    lbarrier(); /* B8: p3.xt dead */
#pragma unroll
    for (u32 v = 0u; v < 8u; v++) {
      gw_wy4_u.p4.out_hi[2u * v + hl][col] = gw11_f1_bf16(u0[v]);
      gw_wy4_u.p4.out_hi[16u + 2u * v + hl][col] = gw11_f1_bf16(u1[v]);
    }
    const u32 r0 = w << 2u;
    gw_u2 kv4[4];
#pragma unroll
    for (u32 ri = 0u; ri < 4u; ri++) kv4[ri] = *(const LDSP gw_u2 *)&gw_wy4_u.p3.k[r0 + ri][4u * l];
    lbarrier(); /* B9: out_hi ready AND p3.k dead */
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      if (r < n) {
        G gw_u2 *dst = (G gw_u2 *)(U + ((unsigned long)(t0 + r) * nv + h) * 128u + c4);
        __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy4_u.p4.out_hi[r][c4], dst);
      }
    }
    /* Disjoint: K^T writes [0..8191] while U NT stores read out_hi [8704..17407] */
    {
      const f4 f0 = g11_bf4_f4(kv4[0]) * gw_wy4_be[r0 + 0u];
      const f4 f1 = g11_bf4_f4(kv4[1]) * gw_wy4_be[r0 + 1u];
      const f4 f2 = g11_bf4_f4(kv4[2]) * gw_wy4_be[r0 + 2u];
      const f4 f3 = g11_bf4_f4(kv4[3]) * gw_wy4_be[r0 + 3u];
      const u32 q4 = w >> 1u, sub = w & 1u, d0 = 4u * l;
      LDSP u32x4 (*kt0)[4] = (LDSP u32x4 (*)[4])&gw_wy4_u.p3.k[0][0];
      ((LDSP gw_u2 *)&kt0[d0 + 0u][q4 ^ ((d0 + 0u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.x, f1.x), g16_f2_bf2(f2.x, f3.x)};
      ((LDSP gw_u2 *)&kt0[d0 + 1u][q4 ^ ((d0 + 1u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.y, f1.y), g16_f2_bf2(f2.y, f3.y)};
      ((LDSP gw_u2 *)&kt0[d0 + 2u][q4 ^ ((d0 + 2u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.z, f1.z), g16_f2_bf2(f2.z, f3.z)};
      ((LDSP gw_u2 *)&kt0[d0 + 3u][q4 ^ ((d0 + 3u) & 3u)])[sub] = (gw_u2){g16_f2_bf2(f0.w, f1.w), g16_f2_bf2(f2.w, f3.w)};
    }
    lbarrier(); /* B10: kt0 ready AND out_hi dead -> WMMA W straight into disjoint out_hi (0 barrier!) */
    {
      LDSP u32x4 (*kt0)[4] = (LDSP u32x4 (*)[4])&gw_wy4_u.p3.k[0][0];
      const gw_s16 b0w = g16_load_4(kt0[col], 0u, d3);
      const gw_s16 b1w = g16_load_4(kt0[col], 1u, d3);
      gw_f8 w0 = (gw_f8)(0.0f), w1 = (gw_f8)(0.0f);
      w0 = gw11_bf16_wmma(gw11_a(&gw_wy4_Ab[rl][0]), b0w, w0);
      w1 = gw11_bf16_wmma(gw11_a(&gw_wy4_Ab[16u + rl][0]), b0w, w1);
      w1 = gw11_bf16_wmma(gw11_a(&gw_wy4_Ab[16u + rl][16]), b1w, w1);
#pragma unroll
      for (u32 v = 0u; v < 8u; v++) {
        gw_wy4_u.p4.out_hi[2u * v + hl][col] = gw11_f1_bf16(w0[v]);
        gw_wy4_u.p4.out_hi[16u + 2u * v + hl][col] = gw11_f1_bf16(w1[v]);
      }
    }
    lbarrier(); /* B11: out_hi (W) ready */
#pragma unroll
    for (u32 m = 0u; m < 4u; m++) {
      const u32 e = th + NT * m, r = e >> 5u, c4 = 4u * (e & 31u);
      if (r < n) {
        G gw_u2 *dst = (G gw_u2 *)(W + ((unsigned long)(t0 + r) * nv + h) * 128u + c4);
        __builtin_nontemporal_store(*(const LDSP gw_u2 *)&gw_wy4_u.p4.out_hi[r][c4], dst);
      }
    }
  }
}

#endif
