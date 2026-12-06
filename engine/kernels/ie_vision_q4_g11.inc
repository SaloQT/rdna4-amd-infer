/* ============================================================================
 * Qwen4 / Qwen3.5 Native gfx1151 (RDNA3.5, Wave32, NT=256) WMMA Vision Suite
 *
 * Included at the bottom of kernels/ie_vision_kernels.c.
 *
 * 6 Exported Kernels:
 *   1. ie_vis_q4_gemm_f16_g11          - Native gfx11 FP16xFP16 -> FP32 WMMA GEMM (K%16==0)
 *   2. ie_vis_q4_gemm_bf16_g11         - Native gfx11 FP16xBF16 -> FP32 WMMA GEMM (K%16==0)
 *   3. ie_vis_q4_gemm_q8_g11           - Native gfx11 FP16xQ8_0 -> FP32 WMMA GEMM (K%32==0)
 *   4. ie_vis_q4_patch_extract_f16_g11 - GPU 2x2-merged patch extract + bilinear pos_emb + 2D RoPE
 *   5. ie_vis_q4_rope2d_f16_g11        - In-place NEOX split-half 2D RoPE on FP16 qkv
 *   6. ie_vis_q4_attn_wmma_hd72_g11    - Native gfx11 FP16 WMMA bidirectional FlashAttention (hd=72)
 *
 * Hardware guarantees on gfx1151:
 *   - 0 errors, 0 warnings (-Wall -Wextra), 0 VGPR/SGPR spills, 0 scratch
 *   - Zero iwc_ab4 / iwc_c12to11 / iwc_c11to12 layout shuffles in GEMMs (wmma(a16, w16, acc))
 *   - 2 WGs/CU LDS budget (24,576 B GEMM, 24,064 B Attention)
 * ========================================================================== */

#if defined(IE_CPU_SIM)
#define VIS_Q4_LDSP
#else
#define VIS_Q4_LDSP  __attribute__((address_space(3)))
#endif
#define VIS_Q4_LOG2E 1.44269504088896340736f

typedef f16   vis_q4_h16 __attribute__((ext_vector_type(16)));
typedef f16   vis_q4_h8  __attribute__((ext_vector_type(8)));
typedef f16   vis_q4_h4  __attribute__((ext_vector_type(4)));
typedef f16   vis_q4_h2  __attribute__((ext_vector_type(2)));
typedef float vis_q4_f8  __attribute__((ext_vector_type(8)));
typedef float vis_q4_f4  __attribute__((ext_vector_type(4)));
typedef u32   vis_q4_u4  __attribute__((ext_vector_type(4)));
typedef u16   vis_q4_u16x8 __attribute__((ext_vector_type(8)));

struct __attribute__((packed, aligned(2))) vis_q4_u4p2 {
  vis_q4_u4 v;
};

struct __attribute__((packed, aligned(4))) vis_q4_u4p4 {
  vis_q4_u4 v;
};

static inline __attribute__((always_inline)) vis_q4_u4 vis_q4_ld_u4_a2(const G void *p) {
  return ((const G struct vis_q4_u4p2 *)p)->v;
}

static inline __attribute__((always_inline)) vis_q4_u4 vis_q4_ld_u4_a4(const G void *p) {
  return ((const G struct vis_q4_u4p4 *)p)->v;
}

static inline __attribute__((always_inline)) u32 vis_q4_lane_pin(void) {
#if defined(__AMDGCN__)
  u32 l;
  __asm__ volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(l));
  return l;
#else
  return lane();
#endif
}

static inline __attribute__((always_inline)) float vis_q4_xrow_f(float v) {
  return I2F(xrow_i(F2I(v)));
}

static inline __attribute__((always_inline)) u32 vis_q4_xrow_u(u32 v) {
  return (u32)xrow_i((int)v);
}

static inline __attribute__((always_inline)) vis_q4_h16 vis_q4_concat_h8(vis_q4_h8 lo, vis_q4_h8 hi) {
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

static inline __attribute__((always_inline)) float vis_q4_exp2f(float x) {
#if defined(__AMDGCN__)
  return __builtin_amdgcn_exp2f(x);
#else
  return __builtin_exp2f(x);
#endif
}

/* Native gfx11 WMMA (zero shuffle!) vs gfx12 fallback (native gfx12 layout via vis_q4_gemm_mma_ks). */
static inline __attribute__((always_inline)) u32 vis_q4_gemm_off(u32 r, u32 c8) {
  return (r << 5u) + ((c8 ^ ((r >> 1u) & 3u)) << 3u);
}

static inline __attribute__((always_inline)) vis_q4_h16 vis_q4_lds_ld_h16(
    const VIS_Q4_LDSP f16 *base, u32 r, u32 ks) {
  const vis_q4_h8 lo = *(const VIS_Q4_LDSP vis_q4_h8 *)(base + vis_q4_gemm_off(r, (ks << 1u) + 0u));
  const vis_q4_h8 hi = *(const VIS_Q4_LDSP vis_q4_h8 *)(base + vis_q4_gemm_off(r, (ks << 1u) + 1u));
  return vis_q4_concat_h8(lo, hi);
}

static inline __attribute__((always_inline)) void vis_q4_gemm_mma_ks(
    vis_q4_f8 *a00, vis_q4_f8 *a01, vis_q4_f8 *a10, vis_q4_f8 *a11,
    u32 wn, u32 wm, u32 rl, u32 hl, u32 ks, u32 buf) {
#if defined(__GFX11__) || defined(IE_CPU_SIM)
  (void)hl;
  const vis_q4_h16 a0 = vis_q4_lds_ld_h16(vis_r14_gemm_lds[buf].a, wn + rl, ks);
  const vis_q4_h16 a1 = vis_q4_lds_ld_h16(vis_r14_gemm_lds[buf].a, wn + 16u + rl, ks);
  const vis_q4_h16 w0 = vis_q4_lds_ld_h16(vis_r14_gemm_lds[buf].w, wm + rl, ks);
  const vis_q4_h16 w1 = vis_q4_lds_ld_h16(vis_r14_gemm_lds[buf].w, wm + 16u + rl, ks);
#if defined(__AMDGCN__)
  __builtin_amdgcn_s_setprio(1);
  __builtin_amdgcn_sched_barrier(0);
#endif
  *a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w0, *a00);
  *a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w1, *a01);
  *a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w0, *a10);
  *a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w1, *a11);
#if defined(__AMDGCN__)
  __builtin_amdgcn_sched_barrier(0);
  __builtin_amdgcn_s_setprio(0);
#endif
#else
  const u32 c8 = (ks << 1u) + hl;
  const vis_q4_h8 a0 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[buf].a + vis_q4_gemm_off(wn + rl, c8));
  const vis_q4_h8 a1 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[buf].a + vis_q4_gemm_off(wn + 16u + rl, c8));
  const vis_q4_h8 w0 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[buf].w + vis_q4_gemm_off(wm + rl, c8));
  const vis_q4_h8 w1 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[buf].w + vis_q4_gemm_off(wm + 16u + rl, c8));
  __builtin_amdgcn_sched_barrier(0);
  *a00 = IE_WMMA_F16(a0, w0, *a00);
  *a01 = IE_WMMA_F16(a0, w1, *a01);
  *a10 = IE_WMMA_F16(a1, w0, *a10);
  *a11 = IE_WMMA_F16(a1, w1, *a11);
  __builtin_amdgcn_sched_barrier(0);
#endif
}

/* Native coalesced epilogue:
 *   wmma(a, w, acc) -> lane (hl, rl) owns column m = m0 + wm + bm*16 + rl (contiguous across lanes 0..15!)
 *   and 8 rows n:
 *     - gfx11: n = n0 + wn + bn*16 + 2*e + hl (e=0..7)
 *     - gfx12: n = n0 + wn + bn*16 + 8*hl + e (e=0..7)
 *   Zero layout shuffles, zero local arrays (4 pure SSA vectors -> 0 scratch on LLVM 20+). */
static inline __attribute__((always_inline)) void vis_q4_gemm_epilogue(
    vis_q4_f8 a00, vis_q4_f8 a01, vis_q4_f8 a10, vis_q4_f8 a11,
    const G float *bias, const G float *res, G void *C,
    u32 n0, u32 m0, u32 N, u32 M, u32 act, u32 out_f16) {
  const u32 t = tid();
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t >> 5u));
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 wn = (w >> 2u) << 5u;
  const u32 wm = (w & 3u) << 5u;

#pragma clang loop unroll(disable)
  for (u32 bm = 0u; bm < 2u; bm++) {
    const u32 gm = m0 + wm + (bm << 4u) + rl;
    if (gm >= M) continue;
    const float bv = bias ? bias[gm] : 0.0f;

#pragma clang loop unroll(disable)
    for (u32 bn = 0u; bn < 2u; bn++) {
      const vis_q4_f8 val = (bn == 0u) ? (bm == 0u ? a00 : a01)
                                       : (bm == 0u ? a10 : a11);
      const u32 gn_base = n0 + wn + (bn << 4u);
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) {
#if defined(__GFX11__) || defined(IE_CPU_SIM)
        const u32 gn = gn_base + (e << 1u) + hl;
#else
        const u32 gn = gn_base + (hl << 3u) + e;
#endif
        if (gn >= N) continue;
        float v = val[e] + bv;
        if (act == 1u) v = vis_r14_gelu_tanh(v);
        else if (act == 2u) v = vis_r14_gelu_erf(v);
        const vis_r14_u64 off = (vis_r14_u64)gn * (vis_r14_u64)M + (vis_r14_u64)gm;
        if (res) v += res[off];
        if (out_f16) ((G f16 *)C)[off] = (f16)v;
        else ((G float *)C)[off] = v;
      }
    }
  }
}

/* ============================================================================
 * Kernel 1: ie_vis_q4_gemm_f16_g11
 *   C[N, M] = act(A_f16[N, K] @ W_f16[M, K]^T + bias) + res
 *   Grid: ((M + 127) / 128, (N + 63) / 64, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_gemm_f16_g11(
    const G f16 *A, const G f16 *W, const G float *bias, const G float *res, G void *C,
    u32 N, u32 M, u32 K, u32 act, u32 out_f16) {
  if (N == 0u || M == 0u || K == 0u || (K & 15u) != 0u) return;

  const u32 m0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 7u));
  const u32 n0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_y() << 6u));
  if (m0 >= M || n0 >= N) return;

  const u32 t = tid();
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t >> 5u));
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 wn = (w >> 2u) << 5u;
  const u32 wm = (w & 3u) << 5u;

  const u32 ra = t >> 2u, ca8 = t & 3u, ca = ca8 << 3u;
  const u32 gn_a = n0 + ra;
  const u32 gm_w0 = m0 + ra;
  const u32 gm_w1 = m0 + ra + 64u;
  const int a_ok = (gn_a < N);
  const int w0_ok = (gm_w0 < M);
  const int w1_ok = (gm_w1 < M);

  const G f16 *a_row = A + (vis_r14_u64)(a_ok ? gn_a : 0u) * (vis_r14_u64)K + ca;
  const G f16 *w0_row = W + (vis_r14_u64)(w0_ok ? gm_w0 : 0u) * (vis_r14_u64)K + ca;
  const G f16 *w1_row = W + (vis_r14_u64)(w1_ok ? gm_w1 : 0u) * (vis_r14_u64)K + ca;

  const u32 la_off = vis_q4_gemm_off(ra, ca8);
  const u32 lw0_off = vis_q4_gemm_off(ra, ca8);
  const u32 lw1_off = vis_q4_gemm_off(ra + 64u, ca8);

  vis_q4_f8 a00 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a01 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a10 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a11 = (vis_q4_f8)(0.0f);

  const u32 n32 = K >> 5u;
  if (n32 > 0u) {
    vis_q4_u4 pa = a_ok ? vis_q4_ld_u4_a4(a_row) : (vis_q4_u4)(0u);
    vis_q4_u4 pw0 = w0_ok ? vis_q4_ld_u4_a4(w0_row) : (vis_q4_u4)(0u);
    vis_q4_u4 pw1 = w1_ok ? vis_q4_ld_u4_a4(w1_row) : (vis_q4_u4)(0u);
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[0].a + la_off) = pa;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[0].w + lw0_off) = pw0;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[0].w + lw1_off) = pw1;
    lbarrier();

#pragma clang loop unroll(disable)
    for (u32 kb = 0u; kb < n32; kb++) {
      const u32 cur = kb & 1u;
      const u32 nxt = cur ^ 1u;
      const int has_next = (kb + 1u < n32);
      if (has_next) {
        const u32 kn = (kb + 1u) << 5u;
        pa = a_ok ? vis_q4_ld_u4_a4(a_row + kn) : (vis_q4_u4)(0u);
        pw0 = w0_ok ? vis_q4_ld_u4_a4(w0_row + kn) : (vis_q4_u4)(0u);
        pw1 = w1_ok ? vis_q4_ld_u4_a4(w1_row + kn) : (vis_q4_u4)(0u);
      }

      vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 0u, cur);
      vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 1u, cur);

      if (has_next) {
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[nxt].a + la_off) = pa;
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[nxt].w + lw0_off) = pw0;
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[nxt].w + lw1_off) = pw1;
        lbarrier();
      }
    }
  }

  /* Optional K%32 == 16 tail (Qwen4 ffn_down K=4304). */
  if ((K & 16u) != 0u) {
    const u32 kt = n32 << 5u;
    const u32 tb = n32 & 1u;
    if (ca8 < 2u) {
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[tb].a + la_off) =
          a_ok ? vis_q4_ld_u4_a4(a_row + kt) : (vis_q4_u4)(0u);
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[tb].w + lw0_off) =
          w0_ok ? vis_q4_ld_u4_a4(w0_row + kt) : (vis_q4_u4)(0u);
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[tb].w + lw1_off) =
          w1_ok ? vis_q4_ld_u4_a4(w1_row + kt) : (vis_q4_u4)(0u);
    }
    lbarrier();
    vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 0u, tb);
  }

  vis_q4_gemm_epilogue(a00, a01, a10, a11, bias, res, C, n0, m0, N, M, act, out_f16);
}

/* ============================================================================
 * Kernel 2: ie_vis_q4_gemm_bf16_g11
 *   C[N, M] = act(A_f16[N, K] @ W_bf16[M, K]^T + bias) + res
 *   Lossless BF16 -> FP16 staging into LDS (7 mantissa -> 10 mantissa bits).
 *   Grid: ((M + 127) / 128, (N + 63) / 64, 1), Block: (256, 1, 1)
 * ========================================================================== */
static inline __attribute__((always_inline)) vis_q4_h8 vis_q4_bf16_to_h8(vis_q4_u4 raw) {
  const vis_q4_u16x8 b = __builtin_bit_cast(vis_q4_u16x8, raw);
  return (vis_q4_h8){
      (f16)__builtin_bit_cast(float, (u32)b[0] << 16u),
      (f16)__builtin_bit_cast(float, (u32)b[1] << 16u),
      (f16)__builtin_bit_cast(float, (u32)b[2] << 16u),
      (f16)__builtin_bit_cast(float, (u32)b[3] << 16u),
      (f16)__builtin_bit_cast(float, (u32)b[4] << 16u),
      (f16)__builtin_bit_cast(float, (u32)b[5] << 16u),
      (f16)__builtin_bit_cast(float, (u32)b[6] << 16u),
      (f16)__builtin_bit_cast(float, (u32)b[7] << 16u)};
}

KERNEL ie_vis_q4_gemm_bf16_g11(
    const G f16 *A, const G u16 *W, const G float *bias, const G float *res, G void *C,
    u32 N, u32 M, u32 K, u32 act, u32 out_f16) {
  if (N == 0u || M == 0u || K == 0u || (K & 15u) != 0u) return;

  const u32 m0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 7u));
  const u32 n0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_y() << 6u));
  if (m0 >= M || n0 >= N) return;

  const u32 t = tid();
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t >> 5u));
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 wn = (w >> 2u) << 5u;
  const u32 wm = (w & 3u) << 5u;

  const u32 ra = t >> 2u, ca8 = t & 3u, ca = ca8 << 3u;
  const u32 gn_a = n0 + ra;
  const u32 gm_w0 = m0 + ra;
  const u32 gm_w1 = m0 + ra + 64u;
  const int a_ok = (gn_a < N);
  const int w0_ok = (gm_w0 < M);
  const int w1_ok = (gm_w1 < M);

  const G f16 *a_row = A + (vis_r14_u64)(a_ok ? gn_a : 0u) * (vis_r14_u64)K + ca;
  const G u16 *w0_row = W + (vis_r14_u64)(w0_ok ? gm_w0 : 0u) * (vis_r14_u64)K + ca;
  const G u16 *w1_row = W + (vis_r14_u64)(w1_ok ? gm_w1 : 0u) * (vis_r14_u64)K + ca;

  const u32 la_off = vis_q4_gemm_off(ra, ca8);
  const u32 lw0_off = vis_q4_gemm_off(ra, ca8);
  const u32 lw1_off = vis_q4_gemm_off(ra + 64u, ca8);

  vis_q4_f8 a00 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a01 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a10 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a11 = (vis_q4_f8)(0.0f);

  const u32 n32 = K >> 5u;
  if (n32 > 0u) {
    vis_q4_u4 pa = a_ok ? vis_q4_ld_u4_a4(a_row) : (vis_q4_u4)(0u);
    vis_q4_u4 pw0 = w0_ok ? vis_q4_ld_u4_a4(w0_row) : (vis_q4_u4)(0u);
    vis_q4_u4 pw1 = w1_ok ? vis_q4_ld_u4_a4(w1_row) : (vis_q4_u4)(0u);
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[0].a + la_off) = pa;
    *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[0].w + lw0_off) = vis_q4_bf16_to_h8(pw0);
    *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[0].w + lw1_off) = vis_q4_bf16_to_h8(pw1);
    lbarrier();

#pragma clang loop unroll(disable)
    for (u32 kb = 0u; kb < n32; kb++) {
      const u32 cur = kb & 1u;
      const u32 nxt = cur ^ 1u;
      const int has_next = (kb + 1u < n32);
      if (has_next) {
        const u32 kn = (kb + 1u) << 5u;
        pa = a_ok ? vis_q4_ld_u4_a4(a_row + kn) : (vis_q4_u4)(0u);
        pw0 = w0_ok ? vis_q4_ld_u4_a4(w0_row + kn) : (vis_q4_u4)(0u);
        pw1 = w1_ok ? vis_q4_ld_u4_a4(w1_row + kn) : (vis_q4_u4)(0u);
      }

      vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 0u, cur);
      vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 1u, cur);

      if (has_next) {
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[nxt].a + la_off) = pa;
        *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[nxt].w + lw0_off) = vis_q4_bf16_to_h8(pw0);
        *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[nxt].w + lw1_off) = vis_q4_bf16_to_h8(pw1);
        lbarrier();
      }
    }
  }

  if ((K & 16u) != 0u) {
    const u32 kt = n32 << 5u;
    const u32 tb = n32 & 1u;
    if (ca8 < 2u) {
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[tb].a + la_off) =
          a_ok ? vis_q4_ld_u4_a4(a_row + kt) : (vis_q4_u4)(0u);
      *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[tb].w + lw0_off) =
          w0_ok ? vis_q4_bf16_to_h8(vis_q4_ld_u4_a4(w0_row + kt)) : (vis_q4_h8)(0.0f);
      *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[tb].w + lw1_off) =
          w1_ok ? vis_q4_bf16_to_h8(vis_q4_ld_u4_a4(w1_row + kt)) : (vis_q4_h8)(0.0f);
    }
    lbarrier();
    vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 0u, tb);
  }

  vis_q4_gemm_epilogue(a00, a01, a10, a11, bias, res, C, n0, m0, N, M, act, out_f16);
}

/* ============================================================================
 * Kernel 3: ie_vis_q4_gemm_q8_g11
 *   C[N, M] = act(A_f16[N, K] @ dequant(W_q8[M, K/32])^T + bias) + res
 *   Grid: ((M + 127) / 128, (N + 63) / 64, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_gemm_q8_g11(
    const G f16 *A, const G u8 *W, const G float *bias, const G float *res, G void *C,
    u32 N, u32 M, u32 K, u32 act, u32 out_f16) {
  if (N == 0u || M == 0u || K == 0u || (K & 31u) != 0u) return;

  const u32 m0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 7u));
  const u32 n0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_y() << 6u));
  if (m0 >= M || n0 >= N) return;

  const u32 t = tid();
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t >> 5u));
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 wn = (w >> 2u) << 5u;
  const u32 wm = (w & 3u) << 5u;

  const u32 ra = t >> 2u, ca8 = t & 3u, ca = ca8 << 3u;
  const u32 gn_a = n0 + ra;
  const int a_ok = (gn_a < N);
  const G f16 *a_row = A + (vis_r14_u64)(a_ok ? gn_a : 0u) * (vis_r14_u64)K + ca;

  const u32 nb = K >> 5u;
  const u32 rb = t >> 1u, hb = t & 1u;
  const u32 gm_w = m0 + rb;
  const int w_ok = (gm_w < M);
  const G u8 *w_row = W + (vis_r14_u64)(w_ok ? gm_w : 0u) * (vis_r14_u64)nb * 34ull;
  const u32 q_byte_off = 2u + (hb << 4u);

  const u32 la_off = vis_q4_gemm_off(ra, ca8);
  const u32 lw0_off = vis_q4_gemm_off(rb, (hb << 1u) + 0u);
  const u32 lw1_off = vis_q4_gemm_off(rb, (hb << 1u) + 1u);

  vis_q4_f8 a00 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a01 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a10 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a11 = (vis_q4_f8)(0.0f);

  vis_q4_u4 pa = a_ok ? vis_q4_ld_u4_a4(a_row) : (vis_q4_u4)(0u);
  f16 wd = w_ok ? *(const G f16 *)w_row : (f16)0.0f;
  vis_q4_u4 wq = w_ok ? vis_q4_ld_u4_a2(w_row + q_byte_off) : (vis_q4_u4)(0u);
  *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[0].a + la_off) = pa;
  *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[0].w + lw0_off) = vis_r14_deq8_h8(wq.x, wq.y, wd);
  *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[0].w + lw1_off) = vis_r14_deq8_h8(wq.z, wq.w, wd);
  lbarrier();

#pragma clang loop unroll(disable)
  for (u32 kb = 0u; kb < nb; kb++) {
    const u32 cur = kb & 1u;
    const u32 nxt = cur ^ 1u;
    const int has_next = (kb + 1u < nb);
    if (has_next) {
      const u32 kbn = kb + 1u;
      pa = a_ok ? vis_q4_ld_u4_a4(a_row + (kbn << 5u)) : (vis_q4_u4)(0u);
      const G u8 *bn = w_row + (vis_r14_u64)kbn * 34ull;
      wd = w_ok ? *(const G f16 *)bn : (f16)0.0f;
      wq = w_ok ? vis_q4_ld_u4_a2(bn + q_byte_off) : (vis_q4_u4)(0u);
    }

    vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 0u, cur);
    vis_q4_gemm_mma_ks(&a00, &a01, &a10, &a11, wn, wm, rl, hl, 1u, cur);

    if (has_next) {
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_r14_gemm_lds[nxt].a + la_off) = pa;
      *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[nxt].w + lw0_off) = vis_r14_deq8_h8(wq.x, wq.y, wd);
      *(VIS_Q4_LDSP vis_q4_h8 *)(vis_r14_gemm_lds[nxt].w + lw1_off) = vis_r14_deq8_h8(wq.z, wq.w, wd);
      lbarrier();
    }
  }

  vis_q4_gemm_epilogue(a00, a01, a10, a11, bias, res, C, n0, m0, N, M, act, out_f16);
}

/* ============================================================================
 * Kernel 4: ie_vis_q4_patch_extract_f16_g11
 *   Single-launch GPU host-prep replacement for Qwen4/Qwen3.5:
 *     - Extracts 2x2-merged patches rgb_chw[3, H, W] -> patches_f16[N, 3*P*P]
 *     - Bilinear align_corners interpolation of pos_embd[og, og, D] -> pos_out[N, D] (f32)
 *     - Precomputes 2D Vision RoPE tables rcos[N, hd/2], rsin[N, hd/2]
 *   Grid: (N, 1, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_patch_extract_f16_g11(
    const G float *rgb_chw, const G float *pos_embd, const G float *inv_freq_2pi,
    G f16 *patches_f16, G float *pos_out, G float *rcos_out, G float *rsin_out,
    u32 W, u32 H, u32 P, u32 D, u32 og, u32 hd) {
  const u32 gh = H / P, gw = W / P;
  const u32 N = gh * gw;
  const u32 tok = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  if (tok >= N) return;

  const u32 nx = gw >> 1u;
  const u32 mtok = tok >> 2u;
  const u32 sub = tok & 3u;
  const u32 my = mtok / nx;
  const u32 mx = mtok - my * nx;
  const u32 py = (my << 1u) + (sub >> 1u);
  const u32 px = (mx << 1u) + (sub & 1u);

  const u32 t = tid();
  const u32 pp = P * P;
  const u32 patch_in = 3u * pp;
  const vis_r14_u64 plane = (vis_r14_u64)W * (vis_r14_u64)H;
  G f16 *pdst = patches_f16 + (vis_r14_u64)tok * (vis_r14_u64)patch_in;
  for (u32 i = t; i < patch_in; i += NT) {
    const u32 c = i / pp;
    const u32 rem = i - c * pp;
    const u32 dy = rem / P;
    const u32 dx = rem - dy * P;
    const vis_r14_u64 soff = (vis_r14_u64)c * plane + (vis_r14_u64)(py * P + dy) * (vis_r14_u64)W + (vis_r14_u64)(px * P + dx);
    pdst[i] = (f16)rgb_chw[soff];
  }

  /* Bilinear align_corners pos_embd at (py, px) from [og, og, D] */
  const float fy = gh > 1u ? ((float)py * (float)(og - 1u)) / (float)(gh - 1u) : 0.0f;
  const float fx = gw > 1u ? ((float)px * (float)(og - 1u)) / (float)(gw - 1u) : 0.0f;
  const u32 y0 = (u32)fy;
  const u32 x0 = (u32)fx;
  const u32 y1 = (y0 + 1u < og) ? (y0 + 1u) : (og - 1u);
  const u32 x1 = (x0 + 1u < og) ? (x0 + 1u) : (og - 1u);
  const float wy = fy - (float)y0;
  const float wx = fx - (float)x0;
  const float w00 = (1.0f - wy) * (1.0f - wx);
  const float w01 = (1.0f - wy) * wx;
  const float w10 = wy * (1.0f - wx);
  const float w11 = wy * wx;

  const G float *pe00 = pos_embd + ((vis_r14_u64)y0 * (vis_r14_u64)og + (vis_r14_u64)x0) * (vis_r14_u64)D;
  const G float *pe01 = pos_embd + ((vis_r14_u64)y0 * (vis_r14_u64)og + (vis_r14_u64)x1) * (vis_r14_u64)D;
  const G float *pe10 = pos_embd + ((vis_r14_u64)y1 * (vis_r14_u64)og + (vis_r14_u64)x0) * (vis_r14_u64)D;
  const G float *pe11 = pos_embd + ((vis_r14_u64)y1 * (vis_r14_u64)og + (vis_r14_u64)x1) * (vis_r14_u64)D;
  G float *pout = pos_out + (vis_r14_u64)tok * (vis_r14_u64)D;
  for (u32 d = t; d < D; d += NT) {
    float v = w00 * pe00[d];
    v = __builtin_fmaf(w01, pe01[d], v);
    v = __builtin_fmaf(w10, pe10[d], v);
    v = __builtin_fmaf(w11, pe11[d], v);
    pout[d] = v;
  }

  /* 2D Vision RoPE cos/sin table: first qtr = py, second qtr = px */
  const u32 half = hd >> 1u;
  const u32 qtr = half >> 1u;
  if (t < qtr) {
    const float f = inv_freq_2pi[t];
    const float ay = __builtin_amdgcn_fractf((float)py * f);
    const float ax = __builtin_amdgcn_fractf((float)px * f);
    G float *rc = rcos_out + (vis_r14_u64)tok * (vis_r14_u64)half;
    G float *rs = rsin_out + (vis_r14_u64)tok * (vis_r14_u64)half;
    rc[t] = __builtin_amdgcn_cosf(ay);
    rs[t] = __builtin_amdgcn_sinf(ay);
    rc[qtr + t] = __builtin_amdgcn_cosf(ax);
    rs[qtr + t] = __builtin_amdgcn_sinf(ax);
  }
}

/* ============================================================================
 * Kernel 5: ie_vis_q4_rope2d_f16_g11
 *   In-place NEOX split-half 2D Vision RoPE on FP16 Q and K slices of qkv[N, 3*D].
 *   Grid: (N, 1, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_rope2d_f16_g11(
    G f16 *qkv, const G float *rcos, const G float *rsin, u32 N, u32 n_head, u32 hd) {
  const u32 n = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  if (n >= N) return;
  const u32 half = hd >> 1u;
  const u32 D = n_head * hd;
  const u32 total = n_head * half;
  const G float *cs = rcos + (vis_r14_u64)n * (vis_r14_u64)half;
  const G float *sn = rsin + (vis_r14_u64)n * (vis_r14_u64)half;
  G f16 *qn = qkv + (vis_r14_u64)n * (vis_r14_u64)(3u * D);
  G f16 *kn = qn + D;
  for (u32 idx = tid(); idx < total; idx += NT) {
    const u32 h = idx / half;
    const u32 d = idx - h * half;
    const float c = cs[d], s = sn[d];
    const u32 o0 = h * hd + d, o1 = o0 + half;
    const float q0 = (float)qn[o0], q1 = (float)qn[o1];
    qn[o0] = (f16)(q0 * c - q1 * s);
    qn[o1] = (f16)(q0 * s + q1 * c);
    const float k0 = (float)kn[o0], k1 = (float)kn[o1];
    kn[o0] = (f16)(k0 * c - k1 * s);
    kn[o1] = (f16)(k0 * s + k1 * c);
  }
}

/* ============================================================================
 * Kernel 6: ie_vis_q4_attn_wmma_hd72_g11
 *   Native gfx11 FP16 WMMA Bidirectional FlashAttention for hd=72 (Qwen4/Qwen3.5).
 *   Reads pre-rotated FP16 qkv[N, 3*D] (D = nh * 72), writes FP16 out[N, D].
 *   Geometry: BQ=128 (8 waves x 16 Q rows), BK=32, 2x LDS = 24,064 B (2 WGs/CU).
 *   Even/odd K-split in V^T eliminates byte-unpack permutes when feeding PV WMMA.
 *   Grid: ((N + 127) / 128, nh, 1), Block: (256, 1, 1)
 * ========================================================================== */
typedef struct {
  f16 k[32u * 88u];  /*  5,632 B: K[32, 80] padded stride 88 (16B aligned, 0 extra bank conflicts) */
  f16 vt[80u * 40u]; /*  6,400 B: V^T[80_d, 32_k_eo] padded stride 40 (16B aligned) */
} vis_q4_attn72_lds_t;

static LDS vis_q4_attn72_lds_t vis_q4_attn72_lds[2] __attribute__((aligned(16)));
_Static_assert(sizeof(vis_q4_attn72_lds) == 24064u, "vis_q4_attn72_lds must be 24,064 B (2 WGs/CU)");

static inline __attribute__((always_inline)) void vis_q4_attn72_load_kv(
    const G f16 *k_base, const G f16 *v_base, vis_r14_u64 row_stride,
    u32 k0, u32 N, int check_bounds, u32 buf) {
  const u32 t = tid();

  /* Stage K[32, 72] (+ 8 zero pad -> 80) into lds[buf].k[32][88]: 32*10 = 320 chunks of h8 */
  {
    const u32 idx0 = t;
    const u32 rk0 = (idx0 * 205u) >> 11u; /* exact idx0 / 10 for 0..319 */
    const u32 c80 = idx0 - rk0 * 10u;
    const u32 gk0 = k0 + rk0;
    vis_q4_h8 kv0 = (vis_q4_h8)(0.0f);
    if (c80 < 9u && ((!check_bounds) || gk0 < N)) {
      kv0 = *(const G vis_q4_h8 *)(k_base + (vis_r14_u64)gk0 * row_stride + (c80 << 3u));
    }
    *(VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_attn72_lds[buf].k + rk0 * 88u + (c80 << 3u)) = kv0;
  }
  if (t < 64u) {
    const u32 idx1 = 256u + t;
    const u32 rk1 = (idx1 * 205u) >> 11u;
    const u32 c81 = idx1 - rk1 * 10u;
    const u32 gk1 = k0 + rk1;
    vis_q4_h8 kv1 = (vis_q4_h8)(0.0f);
    if (c81 < 9u && ((!check_bounds) || gk1 < N)) {
      kv1 = *(const G vis_q4_h8 *)(k_base + (vis_r14_u64)gk1 * row_stride + (c81 << 3u));
    }
    *(VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_attn72_lds[buf].k + rk1 * 88u + (c81 << 3u)) = kv1;
  }

  /* Stage V[32, 72] transposed into lds[buf].vt[80][40] with even/odd K split per 16-key half:
   * 32*9 = 288 chunks of h8; d in [72..79] zeroed once at kernel start. */
  {
    const u32 idx0 = t;
    const u32 rk0 = (idx0 * 57u) >> 9u; /* exact idx0 / 9 for 0..287 */
    const u32 c80 = idx0 - rk0 * 9u;
    const u32 gk0 = k0 + rk0;
    vis_q4_h8 vv0 = (vis_q4_h8)(0.0f);
    if ((!check_bounds) || gk0 < N) {
      vv0 = *(const G vis_q4_h8 *)(v_base + (vis_r14_u64)gk0 * row_stride + (c80 << 3u));
    }
    const u32 kb16 = rk0 >> 4u;
    const u32 kin = rk0 & 15u;
    const u32 keo = (kb16 << 4u) + ((kin & 1u) << 3u) + (kin >> 1u);
    const u32 d0 = c80 << 3u;
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
      vis_q4_attn72_lds[buf].vt[(d0 + u) * 40u + keo] = vv0[u];
    }
  }
  if (t < 32u) {
    const u32 idx1 = 256u + t;
    const u32 rk1 = (idx1 * 57u) >> 9u;
    const u32 c81 = idx1 - rk1 * 9u;
    const u32 gk1 = k0 + rk1;
    vis_q4_h8 vv1 = (vis_q4_h8)(0.0f);
    if ((!check_bounds) || gk1 < N) {
      vv1 = *(const G vis_q4_h8 *)(v_base + (vis_r14_u64)gk1 * row_stride + (c81 << 3u));
    }
    const u32 kb16 = rk1 >> 4u;
    const u32 kin = rk1 & 15u;
    const u32 keo = (kb16 << 4u) + ((kin & 1u) << 3u) + (kin >> 1u);
    const u32 d0 = c81 << 3u;
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) {
      vis_q4_attn72_lds[buf].vt[(d0 + u) * 40u + keo] = vv1[u];
    }
  }
}

#if defined(__GFX11__) || defined(IE_CPU_SIM)
static inline __attribute__((always_inline)) void vis_q4_attn72_step16_g11(
    const vis_q4_h16 qa[5], vis_q4_f8 o[5], float *m_io, float *ls_io,
    u32 kb16, u32 rem, int check_mask, float qsc, u32 buf) {
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 rk = (kb16 << 4u) + rl;
  const VIS_Q4_LDSP f16 *kp = vis_q4_attn72_lds[buf].k + rk * 88u;

  vis_q4_f8 s = (vis_q4_f8)(0.0f);
#pragma unroll
  for (u32 ds = 0u; ds < 5u; ds++) {
    const vis_q4_h8 k_lo = *(const VIS_Q4_LDSP vis_q4_h8 *)(kp + (ds << 4u) + 0u);
    const vis_q4_h8 k_hi = *(const VIS_Q4_LDSP vis_q4_h8 *)(kp + (ds << 4u) + 8u);
    const vis_q4_h16 kf = vis_q4_concat_h8(k_lo, k_hi);
    s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qa[ds], s);
  }
  s *= qsc;

  if (check_mask) {
    const u32 kbase = kb16 << 4u;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
      if (kbase + (e << 1u) + hl >= rem) s[e] = -__builtin_inff();
    }
  }

  float mx = s[0];
#pragma unroll
  for (u32 e = 1u; e < 8u; e++) mx = __builtin_fmaxf(mx, s[e]);
  mx = __builtin_fmaxf(mx, vis_q4_xrow_f(mx));

  float m = *m_io;
  if (__builtin_amdgcn_ballot_w32(mx > -1e30f && !(mx - m < -28.0f)) == 0u) return;

  float ls = *ls_io;
  const float mn = __builtin_fmaxf(m, mx);
  if (__builtin_amdgcn_ballot_w32(mn != m) != 0u) {
    if (mn != m) {
      const float rsc = (m == -__builtin_inff()) ? 0.0f : vis_q4_exp2f(m - mn);
      o[0] *= rsc; o[1] *= rsc; o[2] *= rsc; o[3] *= rsc; o[4] *= rsc;
      ls *= rsc;
      m = mn;
    }
  }

  vis_q4_h8 ph;
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
    const float ev = (mn != -__builtin_inff()) ? vis_q4_exp2f(s[e] - mn) : 0.0f;
    ls += ev;
    ph[e] = (f16)ev;
  }

  /* Exchange even/odd 8-key halves across hl=0/1 to form full 16-key p16 (4 permlanex16, 0 byte permutes). */
  const vis_q4_u4 ph_u = __builtin_bit_cast(vis_q4_u4, ph);
  const vis_q4_u4 po_u = (vis_q4_u4){
      vis_q4_xrow_u(ph_u.x), vis_q4_xrow_u(ph_u.y), vis_q4_xrow_u(ph_u.z), vis_q4_xrow_u(ph_u.w)};
  const vis_q4_h8 p_ev = __builtin_bit_cast(vis_q4_h8, hl ? po_u : ph_u);
  const vis_q4_h8 p_od = __builtin_bit_cast(vis_q4_h8, hl ? ph_u : po_u);
  const vis_q4_h16 p16 = vis_q4_concat_h8(p_ev, p_od);

  const u32 voff = kb16 << 4u;
#pragma unroll
  for (u32 dt = 0u; dt < 5u; dt++) {
    const VIS_Q4_LDSP f16 *vp = vis_q4_attn72_lds[buf].vt + ((dt << 4u) + rl) * 40u + voff;
    const vis_q4_h8 v_lo = *(const VIS_Q4_LDSP vis_q4_h8 *)(vp + 0u);
    const vis_q4_h8 v_hi = *(const VIS_Q4_LDSP vis_q4_h8 *)(vp + 8u);
    const vis_q4_h16 vf = vis_q4_concat_h8(v_lo, v_hi);
    o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, p16, o[dt]);
  }
  *m_io = m;
  *ls_io = ls;
}
#endif

KERNEL ie_vis_q4_attn_wmma_hd72_g11(
    const G f16 *qkv, G f16 *out, u32 N, u32 nh, float scale) {
  if (N == 0u || nh == 0u) return;

  const u32 q_wg = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 7u));
  const u32 h = (u32)__builtin_amdgcn_readfirstlane((int)wgid_y());
  if (q_wg >= N || h >= nh) return;

  const u32 D = nh * 72u;
  const vis_r14_u64 row_stride = (vis_r14_u64)(3u * D);
  const G f16 *q_base = qkv + (vis_r14_u64)(h * 72u);
  const G f16 *k_base = q_base + (vis_r14_u64)D;
  const G f16 *v_base = k_base + (vis_r14_u64)D;

  /* Zero padded V^T rows d=72..79 once for both double buffers */
  {
    const u32 t = tid();
    const u32 d_off = t >> 5u; /* 0..7 -> d = 72..79 */
    const u32 col = t & 31u;
    vis_q4_attn72_lds[0].vt[(72u + d_off) * 40u + col] = (f16)0.0f;
    vis_q4_attn72_lds[1].vt[(72u + d_off) * 40u + col] = (f16)0.0f;
  }

  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5u));
  const u32 q_sub0 = q_wg + (w << 4u);
  const float qsc = scale * VIS_Q4_LOG2E;

#if defined(__GFX11__) || defined(IE_CPU_SIM)
  vis_q4_h16 qa[5];
  {
    const u32 rl_i = vis_q4_lane_pin() & 15u;
    const u32 q_idx = (q_sub0 + rl_i < N) ? (q_sub0 + rl_i) : (N - 1u);
    const G f16 *qp = q_base + (vis_r14_u64)q_idx * row_stride;
#pragma unroll
    for (u32 ds = 0u; ds < 4u; ds++) {
      const vis_q4_h8 q_lo = *(const G vis_q4_h8 *)(qp + (ds << 4u) + 0u);
      const vis_q4_h8 q_hi = *(const G vis_q4_h8 *)(qp + (ds << 4u) + 8u);
      qa[ds] = vis_q4_concat_h8(q_lo, q_hi);
    }
    const vis_q4_h8 q4_lo = *(const G vis_q4_h8 *)(qp + 64u);
    qa[4] = vis_q4_concat_h8(q4_lo, (vis_q4_h8)(0.0f));
  }

  vis_q4_f8 o[5];
  o[0] = (vis_q4_f8)(0.0f);
  o[1] = (vis_q4_f8)(0.0f);
  o[2] = (vis_q4_f8)(0.0f);
  o[3] = (vis_q4_f8)(0.0f);
  o[4] = (vis_q4_f8)(0.0f);
  float m = -__builtin_inff();
  float ls = 0.0f;

  u32 buf = 0u;
  if (N >= 32u) {
    vis_q4_attn72_load_kv(k_base, v_base, row_stride, 0u, N, 0, 0u);
    lbarrier();
    u32 k0 = 0u;
#pragma clang loop unroll(disable)
    for (; k0 + 32u <= N; k0 += 32u) {
      const u32 cur = buf;
      vis_q4_attn72_step16_g11(qa, o, &m, &ls, 0u, 32u, 0, qsc, cur);
      vis_q4_attn72_step16_g11(qa, o, &m, &ls, 1u, 32u, 0, qsc, cur);
      const u32 kn = k0 + 32u;
      if (kn + 32u <= N) {
        buf ^= 1u;
        vis_q4_attn72_load_kv(k_base, v_base, row_stride, kn, N, 0, buf);
        lbarrier();
      } else if (kn < N) {
        buf ^= 1u;
        vis_q4_attn72_load_kv(k_base, v_base, row_stride, kn, N, 1, buf);
        lbarrier();
      }
    }
    if (k0 < N) {
      const u32 rem = N - k0;
      vis_q4_attn72_step16_g11(qa, o, &m, &ls, 0u, rem, 1, qsc, buf);
      if (rem > 16u) vis_q4_attn72_step16_g11(qa, o, &m, &ls, 1u, rem, 1, qsc, buf);
    }
  } else {
    vis_q4_attn72_load_kv(k_base, v_base, row_stride, 0u, N, 1, 0u);
    lbarrier();
    vis_q4_attn72_step16_g11(qa, o, &m, &ls, 0u, N, 1, qsc, 0u);
    if (N > 16u) vis_q4_attn72_step16_g11(qa, o, &m, &ls, 1u, N, 1, qsc, 0u);
  }

  /* Reduce ls across hl=0/1 BEFORE divergent q_out < N branch! */
  const float inv = 1.0f / (ls + vis_q4_xrow_f(ls));
  const u32 l_out = vis_q4_lane_pin();
  const u32 rl_o = l_out & 15u, hl_o = l_out >> 4u;
  const u32 q_out = q_sub0 + rl_o;
  if (q_out < N) {
    G f16 *op = out + (vis_r14_u64)q_out * (vis_r14_u64)D + (vis_r14_u64)(h * 72u);
#pragma unroll
    for (u32 dt = 0u; dt < 4u; dt++) {
      const vis_q4_f8 ov = o[dt] * inv;
      const u32 d0 = (dt << 4u) + hl_o;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) op[d0 + (e << 1u)] = (f16)ov[e];
    }
    {
      const vis_q4_f8 ov = o[4] * inv;
      const u32 d0 = 64u + hl_o;
#pragma unroll
      for (u32 e = 0u; e < 4u; e++) op[d0 + (e << 1u)] = (f16)ov[e];
    }
  }
#else
  /* gfx12 fallback (keeps gfx1201 builds valid; scalar per-wave over 16 Q rows) */
  (void)qsc;
  const u32 l = lane();
  for (u32 qoff = 0u; qoff < 16u; qoff++) {
    const u32 qi = q_sub0 + qoff;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (qi < N) {
      const G f16 *qp = q_base + (vis_r14_u64)qi * row_stride;
      if (l < 72u) q0 = (float)qp[l];
      if (l + 32u < 72u) q1 = (float)qp[l + 32u];
      if (l + 64u < 72u) q2 = (float)qp[l + 64u];
    }
    float m = -__builtin_inff(), ls = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (u32 k0 = 0u; k0 < N; k0 += 32u) {
      const u32 bk = (k0 + 32u <= N) ? 32u : (N - k0);
      float sc_lane = -__builtin_inff();
      if (qi < N) {
        for (u32 j = 0u; j < bk; j++) {
          const G f16 *kp = k_base + (vis_r14_u64)(k0 + j) * row_stride;
          float dot = 0.0f;
          if (l < 72u) dot = __builtin_fmaf(q0, (float)kp[l], dot);
          if (l + 32u < 72u) dot = __builtin_fmaf(q1, (float)kp[l + 32u], dot);
          if (l + 64u < 72u) dot = __builtin_fmaf(q2, (float)kp[l + 64u], dot);
          const float sc = wave_sum_all(dot) * scale;
          if (l == j) sc_lane = sc;
        }
        const float mb = wave_max_all(sc_lane);
        const float mn = __builtin_fmaxf(m, mb);
        const float al = m == -__builtin_inff() ? 0.0f : __builtin_expf(m - mn);
        const float pl = l < bk ? __builtin_expf(sc_lane - mn) : 0.0f;
        ls = ls * al + wave_sum_all(pl);
        a0 *= al; a1 *= al; a2 *= al;
        for (u32 j = 0u; j < bk; j++) {
          const float p = I2F(__builtin_amdgcn_readlane(F2I(pl), j));
          const G f16 *vp = v_base + (vis_r14_u64)(k0 + j) * row_stride;
          if (l < 72u) a0 = __builtin_fmaf(p, (float)vp[l], a0);
          if (l + 32u < 72u) a1 = __builtin_fmaf(p, (float)vp[l + 32u], a1);
          if (l + 64u < 72u) a2 = __builtin_fmaf(p, (float)vp[l + 64u], a2);
        }
        m = mn;
      }
    }
    if (qi < N) {
      const float inv = 1.0f / ls;
      G f16 *op = out + (vis_r14_u64)qi * (vis_r14_u64)D + (vis_r14_u64)(h * 72u);
      if (l < 72u) op[l] = (f16)(a0 * inv);
      if (l + 32u < 72u) op[l + 32u] = (f16)(a1 * inv);
      if (l + 64u < 72u) op[l + 64u] = (f16)(a2 * inv);
    }
  }
#endif
}

/* ============================================================================
 * Patch V3 Turbo Kernels for Qwen4/Qwen3.5 on gfx1151 (RDNA3.5, Wave32, NT=256)
 *   7. ie_vis_q4_gemm_f16_128x128_g11 - 128x128x32 2x-LDS FP16 WMMA + 2D MALL swizzle
 *   8. ie_vis_q4_rope2d_f16_v2_g11    - Vectorized f16x4 2-token/WG NEOX 2D RoPE
 *   9. ie_vis_q4_attn_wmma_hd72_v2_g11 - Pre-scaled Q + async K/V prefetch hd=72 FA
 * Zero local arrays in all 3 kernels -> guaranteed 0 scratch on LLVM 20+.
 * ========================================================================== */

typedef struct {
  f16 a[128u * 32u]; /*  8,192 B: A[128, 32] XOR-swizzled */
  f16 w[128u * 32u]; /*  8,192 B: W[128, 32] XOR-swizzled */
} vis_q4_gemm128_lds_t;

static LDS vis_q4_gemm128_lds_t vis_q4_gemm128_lds[2] __attribute__((aligned(16)));
_Static_assert(sizeof(vis_q4_gemm128_lds) == 32768u, "vis_q4_gemm128_lds must be 32,768 B (2 WGs/CU)");

static inline __attribute__((always_inline)) void vis_q4_gemm128_mma_ks(
    vis_q4_f8 *a00, vis_q4_f8 *a01, vis_q4_f8 *a02, vis_q4_f8 *a03,
    vis_q4_f8 *a10, vis_q4_f8 *a11, vis_q4_f8 *a12, vis_q4_f8 *a13,
    u32 wn, u32 wm, u32 rl, u32 hl, u32 ks, u32 buf) {
#if defined(__GFX11__) || defined(IE_CPU_SIM)
  (void)hl;
  const vis_q4_h16 a0 = vis_q4_lds_ld_h16(vis_q4_gemm128_lds[buf].a, wn + rl, ks);
  const vis_q4_h16 a1 = vis_q4_lds_ld_h16(vis_q4_gemm128_lds[buf].a, wn + 16u + rl, ks);
  const vis_q4_h16 w0 = vis_q4_lds_ld_h16(vis_q4_gemm128_lds[buf].w, wm + rl, ks);
  const vis_q4_h16 w1 = vis_q4_lds_ld_h16(vis_q4_gemm128_lds[buf].w, wm + 16u + rl, ks);
#if defined(__AMDGCN__)
  __builtin_amdgcn_s_setprio(1);
  __builtin_amdgcn_sched_barrier(0);
#endif
  *a00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w0, *a00);
  *a10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w0, *a10);
  *a01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w1, *a01);
  *a11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w1, *a11);
  const vis_q4_h16 w2 = vis_q4_lds_ld_h16(vis_q4_gemm128_lds[buf].w, wm + 32u + rl, ks);
  const vis_q4_h16 w3 = vis_q4_lds_ld_h16(vis_q4_gemm128_lds[buf].w, wm + 48u + rl, ks);
  *a02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w2, *a02);
  *a12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w2, *a12);
  *a03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w3, *a03);
  *a13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w3, *a13);
#if defined(__AMDGCN__)
  __builtin_amdgcn_sched_barrier(0);
  __builtin_amdgcn_s_setprio(0);
#endif
#else
  const u32 c8 = (ks << 1u) + hl;
  const vis_q4_h8 a0 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_gemm128_lds[buf].a + vis_q4_gemm_off(wn + rl, c8));
  const vis_q4_h8 a1 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_gemm128_lds[buf].a + vis_q4_gemm_off(wn + 16u + rl, c8));
  const vis_q4_h8 w0 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_gemm128_lds[buf].w + vis_q4_gemm_off(wm + rl, c8));
  const vis_q4_h8 w1 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_gemm128_lds[buf].w + vis_q4_gemm_off(wm + 16u + rl, c8));
  __builtin_amdgcn_sched_barrier(0);
  *a00 = IE_WMMA_F16(a0, w0, *a00);
  *a10 = IE_WMMA_F16(a1, w0, *a10);
  *a01 = IE_WMMA_F16(a0, w1, *a01);
  *a11 = IE_WMMA_F16(a1, w1, *a11);
  const vis_q4_h8 w2 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_gemm128_lds[buf].w + vis_q4_gemm_off(wm + 32u + rl, c8));
  const vis_q4_h8 w3 = *(const VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_gemm128_lds[buf].w + vis_q4_gemm_off(wm + 48u + rl, c8));
  *a02 = IE_WMMA_F16(a0, w2, *a02);
  *a12 = IE_WMMA_F16(a1, w2, *a12);
  *a03 = IE_WMMA_F16(a0, w3, *a03);
  *a13 = IE_WMMA_F16(a1, w3, *a13);
  __builtin_amdgcn_sched_barrier(0);
#endif
}

/* ============================================================================
 * Kernel 7: ie_vis_q4_gemm_f16_128x128_g11
 *   C[N, M] = act(A_f16[N, K] @ W_f16[M, K]^T + bias) + res
 *   Grid: (((M + 127) / 128) * ((N + 127) / 128), 1, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_gemm_f16_128x128_g11(
    const G f16 *A, const G f16 *W, const G float *bias, const G float *res, G void *C,
    u32 N, u32 M, u32 K, u32 act, u32 out_f16) {
  if (N == 0u || M == 0u || K == 0u || (K & 15u) != 0u) return;

  const u32 wg = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  const u32 num_m = (M + 127u) >> 7u;
  const u32 num_n = (N + 127u) >> 7u;
  if (wg >= num_m * num_n) return;

  /* 2D L2/MALL swizzle: 8 M-tiles x full N-strip -> 80 concurrent WGs share 8x10 tiles in 32 MB MALL. */
  const u32 group_m = 8u;
  const u32 wg_per_panel = group_m * num_n;
  const u32 panel = wg / wg_per_panel;
  const u32 in_panel = wg - panel * wg_per_panel;
  const u32 first_m = panel * group_m;
  const u32 panel_m = (first_m + group_m <= num_m) ? group_m : (num_m - first_m);
  const u32 tn = (u32)__builtin_amdgcn_readfirstlane((int)(in_panel / panel_m));
  const u32 tm = (u32)__builtin_amdgcn_readfirstlane((int)(first_m + (in_panel - tn * panel_m)));
  const u32 m0 = tm << 7u;
  const u32 n0 = tn << 7u;

  const u32 t = tid();
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t >> 5u));
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 wn = (w >> 1u) << 5u; /* 4 N-strips of 32: 0, 32, 64, 96 */
  const u32 wm = (w & 1u) << 6u;  /* 2 M-strips of 64: 0, 64 */

  const u32 ra = t >> 2u, ca8 = t & 3u, ca = ca8 << 3u;
  const u32 gn_a0 = n0 + ra, gn_a1 = n0 + ra + 64u;
  const u32 gm_w0 = m0 + ra, gm_w1 = m0 + ra + 64u;
  const int a0_ok = (gn_a0 < N), a1_ok = (gn_a1 < N);
  const int w0_ok = (gm_w0 < M), w1_ok = (gm_w1 < M);

  const G f16 *a0_row = A + (vis_r14_u64)(a0_ok ? gn_a0 : 0u) * (vis_r14_u64)K + ca;
  const G f16 *a1_row = A + (vis_r14_u64)(a1_ok ? gn_a1 : 0u) * (vis_r14_u64)K + ca;
  const G f16 *w0_row = W + (vis_r14_u64)(w0_ok ? gm_w0 : 0u) * (vis_r14_u64)K + ca;
  const G f16 *w1_row = W + (vis_r14_u64)(w1_ok ? gm_w1 : 0u) * (vis_r14_u64)K + ca;

  const u32 l0_off = vis_q4_gemm_off(ra, ca8);
  const u32 l1_off = vis_q4_gemm_off(ra + 64u, ca8);

  vis_q4_f8 a00 = (vis_q4_f8)(0.0f), a01 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a02 = (vis_q4_f8)(0.0f), a03 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a10 = (vis_q4_f8)(0.0f), a11 = (vis_q4_f8)(0.0f);
  vis_q4_f8 a12 = (vis_q4_f8)(0.0f), a13 = (vis_q4_f8)(0.0f);

  const u32 n32 = K >> 5u;
  if (n32 > 0u) {
    vis_q4_u4 pa0 = a0_ok ? vis_q4_ld_u4_a4(a0_row) : (vis_q4_u4)(0u);
    vis_q4_u4 pa1 = a1_ok ? vis_q4_ld_u4_a4(a1_row) : (vis_q4_u4)(0u);
    vis_q4_u4 pw0 = w0_ok ? vis_q4_ld_u4_a4(w0_row) : (vis_q4_u4)(0u);
    vis_q4_u4 pw1 = w1_ok ? vis_q4_ld_u4_a4(w1_row) : (vis_q4_u4)(0u);
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[0].a + l0_off) = pa0;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[0].a + l1_off) = pa1;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[0].w + l0_off) = pw0;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[0].w + l1_off) = pw1;
    lbarrier();

#pragma clang loop unroll(disable)
    for (u32 kb = 0u; kb < n32; kb++) {
      const u32 cur = kb & 1u;
      const u32 nxt = cur ^ 1u;
      const int has_next = (kb + 1u < n32);
      if (has_next) {
        const u32 kn = (kb + 1u) << 5u;
        pa0 = a0_ok ? vis_q4_ld_u4_a4(a0_row + kn) : (vis_q4_u4)(0u);
        pa1 = a1_ok ? vis_q4_ld_u4_a4(a1_row + kn) : (vis_q4_u4)(0u);
        pw0 = w0_ok ? vis_q4_ld_u4_a4(w0_row + kn) : (vis_q4_u4)(0u);
        pw1 = w1_ok ? vis_q4_ld_u4_a4(w1_row + kn) : (vis_q4_u4)(0u);
      }

      vis_q4_gemm128_mma_ks(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, wn, wm, rl, hl, 0u, cur);
      vis_q4_gemm128_mma_ks(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, wn, wm, rl, hl, 1u, cur);

      if (has_next) {
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[nxt].a + l0_off) = pa0;
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[nxt].a + l1_off) = pa1;
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[nxt].w + l0_off) = pw0;
        *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[nxt].w + l1_off) = pw1;
        lbarrier();
      }
    }
  }

  /* Optional K%32 == 16 tail (Qwen4 ffn_down K=4304). */
  if ((K & 16u) != 0u) {
    const u32 kt = n32 << 5u;
    const u32 tb = n32 & 1u;
    if (ca8 < 2u) {
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[tb].a + l0_off) =
          a0_ok ? vis_q4_ld_u4_a4(a0_row + kt) : (vis_q4_u4)(0u);
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[tb].a + l1_off) =
          a1_ok ? vis_q4_ld_u4_a4(a1_row + kt) : (vis_q4_u4)(0u);
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[tb].w + l0_off) =
          w0_ok ? vis_q4_ld_u4_a4(w0_row + kt) : (vis_q4_u4)(0u);
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_gemm128_lds[tb].w + l1_off) =
          w1_ok ? vis_q4_ld_u4_a4(w1_row + kt) : (vis_q4_u4)(0u);
    }
    lbarrier();
    vis_q4_gemm128_mma_ks(&a00, &a01, &a02, &a03, &a10, &a11, &a12, &a13, wn, wm, rl, hl, 0u, tb);
  }

  /* Pure SSA coalesced epilogue (zero local arrays -> 0 scratch on LLVM 20+). */
#pragma clang loop unroll(disable)
  for (u32 bm = 0u; bm < 4u; bm++) {
    const u32 gm = m0 + wm + (bm << 4u) + rl;
    if (gm >= M) continue;
    const float bv = bias ? bias[gm] : 0.0f;
    const vis_q4_f8 c0 = (bm < 2u) ? (bm == 0u ? a00 : a01) : (bm == 2u ? a02 : a03);
    const vis_q4_f8 c1 = (bm < 2u) ? (bm == 0u ? a10 : a11) : (bm == 2u ? a12 : a13);

#pragma clang loop unroll(disable)
    for (u32 bn = 0u; bn < 2u; bn++) {
      const vis_q4_f8 val = (bn == 0u) ? c0 : c1;
      const u32 gn_base = n0 + wn + (bn << 4u);
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) {
#if defined(__GFX11__) || defined(IE_CPU_SIM)
        const u32 gn = gn_base + (e << 1u) + hl;
#else
        const u32 gn = gn_base + (hl << 3u) + e;
#endif
        if (gn >= N) continue;
        float v = val[e] + bv;
        if (act == 1u) v = vis_r14_gelu_tanh(v);
        else if (act == 2u) v = vis_r14_gelu_erf(v);
        const vis_r14_u64 off = (vis_r14_u64)gn * (vis_r14_u64)M + (vis_r14_u64)gm;
        if (res) v += res[off];
        if (out_f16) ((G f16 *)C)[off] = (f16)v;
        else ((G float *)C)[off] = v;
      }
    }
  }
}

/* ============================================================================
 * Kernel 8: ie_vis_q4_rope2d_f16_v2_g11
 *   Vectorized f16x4 NEOX split-half 2D RoPE processing 2 tokens/WG (hd % 8 == 0).
 *   Grid: ((N + 1) / 2, 1, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_rope2d_f16_v2_g11(
    G f16 *qkv, const G float *rcos, const G float *rsin, u32 N, u32 n_head, u32 hd) {
  const u32 n0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 1u));
  if (n0 >= N) return;
  const u32 n_cnt = (n0 + 2u <= N) ? 2u : 1u;
  const u32 half = hd >> 1u;
  const u32 h4_per_head = half >> 2u; /* hd=72 -> half=36 -> 9 chunks of f16x4 */
  const u32 per_tok = n_head * h4_per_head;
  const u32 total = n_cnt * per_tok;
  const u32 D = n_head * hd;
  const u32 stride = 3u * D;

  for (u32 idx = tid(); idx < total; idx += NT) {
    const u32 dt = (idx >= per_tok) ? 1u : 0u;
    const u32 in_t = idx - dt * per_tok;
    const u32 n = n0 + dt;
    const u32 h = in_t / h4_per_head;
    const u32 d4 = (in_t - h * h4_per_head) << 2u;
    const vis_q4_f4 c = *(const G vis_q4_f4 *)(rcos + (vis_r14_u64)n * (vis_r14_u64)half + d4);
    const vis_q4_f4 s = *(const G vis_q4_f4 *)(rsin + (vis_r14_u64)n * (vis_r14_u64)half + d4);

    G f16 *qn = qkv + (vis_r14_u64)n * (vis_r14_u64)stride + (vis_r14_u64)(h * hd + d4);
    const vis_q4_h4 q0h = *(const G vis_q4_h4 *)qn;
    const vis_q4_h4 q1h = *(const G vis_q4_h4 *)(qn + half);
    const vis_q4_f4 q0 = {(float)q0h[0], (float)q0h[1], (float)q0h[2], (float)q0h[3]};
    const vis_q4_f4 q1 = {(float)q1h[0], (float)q1h[1], (float)q1h[2], (float)q1h[3]};
    const vis_q4_f4 rq0 = q0 * c - q1 * s;
    const vis_q4_f4 rq1 = q0 * s + q1 * c;
    *(G vis_q4_h4 *)qn = (vis_q4_h4){(f16)rq0[0], (f16)rq0[1], (f16)rq0[2], (f16)rq0[3]};
    *(G vis_q4_h4 *)(qn + half) = (vis_q4_h4){(f16)rq1[0], (f16)rq1[1], (f16)rq1[2], (f16)rq1[3]};

    G f16 *kn = qn + D;
    const vis_q4_h4 k0h = *(const G vis_q4_h4 *)kn;
    const vis_q4_h4 k1h = *(const G vis_q4_h4 *)(kn + half);
    const vis_q4_f4 k0 = {(float)k0h[0], (float)k0h[1], (float)k0h[2], (float)k0h[3]};
    const vis_q4_f4 k1 = {(float)k1h[0], (float)k1h[1], (float)k1h[2], (float)k1h[3]};
    const vis_q4_f4 rk0 = k0 * c - k1 * s;
    const vis_q4_f4 rk1 = k0 * s + k1 * c;
    *(G vis_q4_h4 *)kn = (vis_q4_h4){(f16)rk0[0], (f16)rk0[1], (f16)rk0[2], (f16)rk0[3]};
    *(G vis_q4_h4 *)(kn + half) = (vis_q4_h4){(f16)rk1[0], (f16)rk1[1], (f16)rk1[2], (f16)rk1[3]};
  }
}

/* ============================================================================
 * Kernel 9: ie_vis_q4_attn_wmma_hd72_v2_g11
 *   Upgraded native gfx1151 FP16 WMMA Bidirectional FlashAttention (hd=72):
 *     - Pre-scales Q by (scale * log2e) ONCE at entry (kills 16 v_mul/tile)
 *     - True async double-buffered K/V global prefetch overlapping 20 WMMAs
 *     - s_setprio(1) around QK and PV WMMA bursts
 *     - Pure SSA Q/O registers (0 local arrays -> guaranteed 0 scratch on LLVM 20+)
 *   Grid: ((N + 127) / 128, nh, 1), Block: (256, 1, 1)
 * ========================================================================== */
#if defined(__GFX11__) || defined(IE_CPU_SIM)
static inline __attribute__((always_inline)) void vis_q4_attn72_fetch_kv(
    const G f16 *k_base, const G f16 *v_base, vis_r14_u64 row_stride,
    u32 k0, u32 N, int check_bounds,
    vis_q4_h8 *o_kv0, vis_q4_h8 *o_kv1, vis_q4_h8 *o_vv0, vis_q4_h8 *o_vv1) {
  const u32 t = tid();
  {
    const u32 rk0 = (t * 205u) >> 11u;
    const u32 c80 = t - rk0 * 10u;
    const u32 gk0 = k0 + rk0;
    *o_kv0 = (c80 < 9u && ((!check_bounds) || gk0 < N))
                 ? *(const G vis_q4_h8 *)(k_base + (vis_r14_u64)gk0 * row_stride + (c80 << 3u))
                 : (vis_q4_h8)(0.0f);
  }
  vis_q4_h8 kv1 = (vis_q4_h8)(0.0f);
  if (t < 64u) {
    const u32 idx1 = 256u + t;
    const u32 rk1 = (idx1 * 205u) >> 11u;
    const u32 c81 = idx1 - rk1 * 10u;
    const u32 gk1 = k0 + rk1;
    if (c81 < 9u && ((!check_bounds) || gk1 < N)) {
      kv1 = *(const G vis_q4_h8 *)(k_base + (vis_r14_u64)gk1 * row_stride + (c81 << 3u));
    }
  }
  *o_kv1 = kv1;
  {
    const u32 rk0 = (t * 57u) >> 9u;
    const u32 c80 = t - rk0 * 9u;
    const u32 gk0 = k0 + rk0;
    *o_vv0 = ((!check_bounds) || gk0 < N)
                 ? *(const G vis_q4_h8 *)(v_base + (vis_r14_u64)gk0 * row_stride + (c80 << 3u))
                 : (vis_q4_h8)(0.0f);
  }
  vis_q4_h8 vv1 = (vis_q4_h8)(0.0f);
  if (t < 32u) {
    const u32 idx1 = 256u + t;
    const u32 rk1 = (idx1 * 57u) >> 9u;
    const u32 c81 = idx1 - rk1 * 9u;
    const u32 gk1 = k0 + rk1;
    if ((!check_bounds) || gk1 < N) {
      vv1 = *(const G vis_q4_h8 *)(v_base + (vis_r14_u64)gk1 * row_stride + (c81 << 3u));
    }
  }
  *o_vv1 = vv1;
}

static inline __attribute__((always_inline)) void vis_q4_attn72_store_kv(
    vis_q4_h8 kv0, vis_q4_h8 kv1, vis_q4_h8 vv0, vis_q4_h8 vv1, u32 buf) {
  const u32 t = tid();
  {
    const u32 rk0 = (t * 205u) >> 11u;
    const u32 c80 = t - rk0 * 10u;
    *(VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_attn72_lds[buf].k + rk0 * 88u + (c80 << 3u)) = kv0;
  }
  if (t < 64u) {
    const u32 idx1 = 256u + t;
    const u32 rk1 = (idx1 * 205u) >> 11u;
    const u32 c81 = idx1 - rk1 * 10u;
    *(VIS_Q4_LDSP vis_q4_h8 *)(vis_q4_attn72_lds[buf].k + rk1 * 88u + (c81 << 3u)) = kv1;
  }
  {
    const u32 rk0 = (t * 57u) >> 9u;
    const u32 c80 = t - rk0 * 9u;
    const u32 kb16 = rk0 >> 4u, kin = rk0 & 15u;
    const u32 keo = (kb16 << 4u) + ((kin & 1u) << 3u) + (kin >> 1u);
    const u32 d0 = c80 << 3u;
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) vis_q4_attn72_lds[buf].vt[(d0 + u) * 40u + keo] = vv0[u];
  }
  if (t < 32u) {
    const u32 idx1 = 256u + t;
    const u32 rk1 = (idx1 * 57u) >> 9u;
    const u32 c81 = idx1 - rk1 * 9u;
    const u32 kb16 = rk1 >> 4u, kin = rk1 & 15u;
    const u32 keo = (kb16 << 4u) + ((kin & 1u) << 3u) + (kin >> 1u);
    const u32 d0 = c81 << 3u;
#pragma unroll
    for (u32 u = 0u; u < 8u; u++) vis_q4_attn72_lds[buf].vt[(d0 + u) * 40u + keo] = vv1[u];
  }
}

static inline __attribute__((always_inline)) vis_q4_h16 vis_q4_scale_h16(
    vis_q4_h8 lo, vis_q4_h8 hi, float sc) {
  vis_q4_h8 slo, shi;
#pragma unroll
  for (u32 i = 0u; i < 8u; i++) {
    slo[i] = (f16)((float)lo[i] * sc);
    shi[i] = (f16)((float)hi[i] * sc);
  }
  return vis_q4_concat_h8(slo, shi);
}

static inline __attribute__((always_inline)) void vis_q4_attn72_step16_v2_g11(
    vis_q4_h16 qa0, vis_q4_h16 qa1, vis_q4_h16 qa2, vis_q4_h16 qa3, vis_q4_h16 qa4,
    vis_q4_f8 *o0, vis_q4_f8 *o1, vis_q4_f8 *o2, vis_q4_f8 *o3, vis_q4_f8 *o4,
    float *m_io, float *ls_io, u32 kb16, u32 rem, int check_mask, u32 buf) {
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 rk = (kb16 << 4u) + rl;
  const VIS_Q4_LDSP f16 *kp = vis_q4_attn72_lds[buf].k + rk * 88u;

  vis_q4_f8 s = (vis_q4_f8)(0.0f);
#if defined(__AMDGCN__)
  __builtin_amdgcn_s_setprio(1);
#endif
  {
    const vis_q4_h16 kf0 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 0u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 8u));
    s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf0, qa0, s);
    const vis_q4_h16 kf1 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 16u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 24u));
    s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf1, qa1, s);
    const vis_q4_h16 kf2 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 32u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 40u));
    s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf2, qa2, s);
    const vis_q4_h16 kf3 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 48u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 56u));
    s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf3, qa3, s);
    const vis_q4_h16 kf4 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 64u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(kp + 72u));
    s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf4, qa4, s);
  }
#if defined(__AMDGCN__)
  __builtin_amdgcn_s_setprio(0);
#endif

  if (check_mask) {
    const u32 kbase = kb16 << 4u;
#pragma unroll
    for (u32 e = 0u; e < 8u; e++) {
      if (kbase + (e << 1u) + hl >= rem) s[e] = -__builtin_inff();
    }
  }

  float mx = s[0];
#pragma unroll
  for (u32 e = 1u; e < 8u; e++) mx = __builtin_fmaxf(mx, s[e]);
  mx = __builtin_fmaxf(mx, vis_q4_xrow_f(mx));

  float m = *m_io;
  if (__builtin_amdgcn_ballot_w32(mx > -1e30f && !(mx - m < -28.0f)) == 0u) return;

  float ls = *ls_io;
  const float mn = __builtin_fmaxf(m, mx);
  if (__builtin_amdgcn_ballot_w32(mn != m) != 0u) {
    if (mn != m) {
      const float rsc = (m == -__builtin_inff()) ? 0.0f : vis_q4_exp2f(m - mn);
      *o0 *= rsc; *o1 *= rsc; *o2 *= rsc; *o3 *= rsc; *o4 *= rsc;
      ls *= rsc;
      m = mn;
    }
  }

  vis_q4_h8 ph;
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
    const float ev = (mn != -__builtin_inff()) ? vis_q4_exp2f(s[e] - mn) : 0.0f;
    ls += ev;
    ph[e] = (f16)ev;
  }

  const vis_q4_u4 ph_u = __builtin_bit_cast(vis_q4_u4, ph);
  const vis_q4_u4 po_u = (vis_q4_u4){
      vis_q4_xrow_u(ph_u.x), vis_q4_xrow_u(ph_u.y), vis_q4_xrow_u(ph_u.z), vis_q4_xrow_u(ph_u.w)};
  const vis_q4_h8 p_ev = __builtin_bit_cast(vis_q4_h8, hl ? po_u : ph_u);
  const vis_q4_h8 p_od = __builtin_bit_cast(vis_q4_h8, hl ? ph_u : po_u);
  const vis_q4_h16 p16 = vis_q4_concat_h8(p_ev, p_od);

  const u32 voff = kb16 << 4u;
  const VIS_Q4_LDSP f16 *vbase = vis_q4_attn72_lds[buf].vt + rl * 40u + voff;
#if defined(__AMDGCN__)
  __builtin_amdgcn_s_setprio(1);
#endif
  {
    const vis_q4_h16 vf0 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 0u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 8u));
    *o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf0, p16, *o0);
    const vis_q4_h16 vf1 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 640u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 648u));
    *o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf1, p16, *o1);
    const vis_q4_h16 vf2 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 1280u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 1288u));
    *o2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf2, p16, *o2);
    const vis_q4_h16 vf3 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 1920u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 1928u));
    *o3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf3, p16, *o3);
    const vis_q4_h16 vf4 = vis_q4_concat_h8(*(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 2560u),
                                            *(const VIS_Q4_LDSP vis_q4_h8 *)(vbase + 2568u));
    *o4 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf4, p16, *o4);
  }
#if defined(__AMDGCN__)
  __builtin_amdgcn_s_setprio(0);
#endif
  *m_io = m;
  *ls_io = ls;
}
#endif

KERNEL ie_vis_q4_attn_wmma_hd72_v2_g11(
    const G f16 *qkv, G f16 *out, u32 N, u32 nh, float scale) {
  if (N == 0u || nh == 0u) return;

  const u32 q_wg = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 7u));
  const u32 h = (u32)__builtin_amdgcn_readfirstlane((int)wgid_y());
  if (q_wg >= N || h >= nh) return;

  const u32 D = nh * 72u;
  const vis_r14_u64 row_stride = (vis_r14_u64)(3u * D);
  const G f16 *q_base = qkv + (vis_r14_u64)(h * 72u);
  const G f16 *k_base = q_base + (vis_r14_u64)D;
  const G f16 *v_base = k_base + (vis_r14_u64)D;

  {
    const u32 t = tid();
    const u32 d_off = t >> 5u;
    const u32 col = t & 31u;
    vis_q4_attn72_lds[0].vt[(72u + d_off) * 40u + col] = (f16)0.0f;
    vis_q4_attn72_lds[1].vt[(72u + d_off) * 40u + col] = (f16)0.0f;
  }

  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(tid() >> 5u));
  const u32 q_sub0 = q_wg + (w << 4u);
  const float qsc = scale * VIS_Q4_LOG2E;

#if defined(__GFX11__) || defined(IE_CPU_SIM)
  const u32 rl_i = vis_q4_lane_pin() & 15u;
  const u32 q_idx = (q_sub0 + rl_i < N) ? (q_sub0 + rl_i) : (N - 1u);
  const G f16 *qp = q_base + (vis_r14_u64)q_idx * row_stride;
  const vis_q4_h16 qa0 = vis_q4_scale_h16(*(const G vis_q4_h8 *)(qp + 0u),  *(const G vis_q4_h8 *)(qp + 8u),  qsc);
  const vis_q4_h16 qa1 = vis_q4_scale_h16(*(const G vis_q4_h8 *)(qp + 16u), *(const G vis_q4_h8 *)(qp + 24u), qsc);
  const vis_q4_h16 qa2 = vis_q4_scale_h16(*(const G vis_q4_h8 *)(qp + 32u), *(const G vis_q4_h8 *)(qp + 40u), qsc);
  const vis_q4_h16 qa3 = vis_q4_scale_h16(*(const G vis_q4_h8 *)(qp + 48u), *(const G vis_q4_h8 *)(qp + 56u), qsc);
  const vis_q4_h16 qa4 = vis_q4_scale_h16(*(const G vis_q4_h8 *)(qp + 64u), (vis_q4_h8)(0.0f),                qsc);

  vis_q4_f8 o0 = (vis_q4_f8)(0.0f), o1 = (vis_q4_f8)(0.0f), o2 = (vis_q4_f8)(0.0f);
  vis_q4_f8 o3 = (vis_q4_f8)(0.0f), o4 = (vis_q4_f8)(0.0f);
  float m = -__builtin_inff();
  float ls = 0.0f;

  u32 buf = 0u;
  if (N >= 32u) {
    vis_q4_attn72_load_kv(k_base, v_base, row_stride, 0u, N, 0, 0u);
    lbarrier();
    u32 k0 = 0u;
#pragma clang loop unroll(disable)
    for (; k0 + 32u <= N; k0 += 32u) {
      const u32 cur = buf;
      const u32 kn = k0 + 32u;
      const int has_full = (kn + 32u <= N);
      const int has_tail = (!has_full && kn < N);
      vis_q4_h8 p_kv0 = (vis_q4_h8)(0.0f), p_kv1 = (vis_q4_h8)(0.0f);
      vis_q4_h8 p_vv0 = (vis_q4_h8)(0.0f), p_vv1 = (vis_q4_h8)(0.0f);
      if (has_full) {
        vis_q4_attn72_fetch_kv(k_base, v_base, row_stride, kn, N, 0, &p_kv0, &p_kv1, &p_vv0, &p_vv1);
      } else if (has_tail) {
        vis_q4_attn72_fetch_kv(k_base, v_base, row_stride, kn, N, 1, &p_kv0, &p_kv1, &p_vv0, &p_vv1);
      }
      vis_q4_attn72_step16_v2_g11(qa0, qa1, qa2, qa3, qa4, &o0, &o1, &o2, &o3, &o4, &m, &ls, 0u, 32u, 0, cur);
      vis_q4_attn72_step16_v2_g11(qa0, qa1, qa2, qa3, qa4, &o0, &o1, &o2, &o3, &o4, &m, &ls, 1u, 32u, 0, cur);
      if (has_full || has_tail) {
        buf ^= 1u;
        vis_q4_attn72_store_kv(p_kv0, p_kv1, p_vv0, p_vv1, buf);
        lbarrier();
      }
    }
    if (k0 < N) {
      const u32 rem = N - k0;
      vis_q4_attn72_step16_v2_g11(qa0, qa1, qa2, qa3, qa4, &o0, &o1, &o2, &o3, &o4, &m, &ls, 0u, rem, 1, buf);
      if (rem > 16u) {
        vis_q4_attn72_step16_v2_g11(qa0, qa1, qa2, qa3, qa4, &o0, &o1, &o2, &o3, &o4, &m, &ls, 1u, rem, 1, buf);
      }
    }
  } else {
    vis_q4_attn72_load_kv(k_base, v_base, row_stride, 0u, N, 1, 0u);
    lbarrier();
    vis_q4_attn72_step16_v2_g11(qa0, qa1, qa2, qa3, qa4, &o0, &o1, &o2, &o3, &o4, &m, &ls, 0u, N, 1, 0u);
    if (N > 16u) {
      vis_q4_attn72_step16_v2_g11(qa0, qa1, qa2, qa3, qa4, &o0, &o1, &o2, &o3, &o4, &m, &ls, 1u, N, 1, 0u);
    }
  }

  /* Reduce ls across hl=0/1 BEFORE divergent q_out < N branch! */
  const float inv = 1.0f / (ls + vis_q4_xrow_f(ls));
  const u32 l_out = vis_q4_lane_pin();
  const u32 rl_o = l_out & 15u, hl_o = l_out >> 4u;
  const u32 q_out = q_sub0 + rl_o;
  if (q_out < N) {
    G f16 *op = out + (vis_r14_u64)q_out * (vis_r14_u64)D + (vis_r14_u64)(h * 72u);
    { const vis_q4_f8 ov = o0 * inv; const u32 d0 =  0u + hl_o;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) op[d0 + (e << 1u)] = (f16)ov[e]; }
    { const vis_q4_f8 ov = o1 * inv; const u32 d0 = 16u + hl_o;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) op[d0 + (e << 1u)] = (f16)ov[e]; }
    { const vis_q4_f8 ov = o2 * inv; const u32 d0 = 32u + hl_o;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) op[d0 + (e << 1u)] = (f16)ov[e]; }
    { const vis_q4_f8 ov = o3 * inv; const u32 d0 = 48u + hl_o;
#pragma unroll
      for (u32 e = 0u; e < 8u; e++) op[d0 + (e << 1u)] = (f16)ov[e]; }
    { const vis_q4_f8 ov = o4 * inv; const u32 d0 = 64u + hl_o;
#pragma unroll
      for (u32 e = 0u; e < 4u; e++) op[d0 + (e << 1u)] = (f16)ov[e]; }
  }
#else
  (void)qsc;
  const u32 l = lane();
  for (u32 qoff = 0u; qoff < 16u; qoff++) {
    const u32 qi = q_sub0 + qoff;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (qi < N) {
      const G f16 *qp = q_base + (vis_r14_u64)qi * row_stride;
      if (l < 72u) q0 = (float)qp[l];
      if (l + 32u < 72u) q1 = (float)qp[l + 32u];
      if (l + 64u < 72u) q2 = (float)qp[l + 64u];
    }
    float m = -__builtin_inff(), ls = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (u32 k0 = 0u; k0 < N; k0 += 32u) {
      const u32 bk = (k0 + 32u <= N) ? 32u : (N - k0);
      float sc_lane = -__builtin_inff();
      if (qi < N) {
        for (u32 j = 0u; j < bk; j++) {
          const G f16 *kp = k_base + (vis_r14_u64)(k0 + j) * row_stride;
          float dot = 0.0f;
          if (l < 72u) dot = __builtin_fmaf(q0, (float)kp[l], dot);
          if (l + 32u < 72u) dot = __builtin_fmaf(q1, (float)kp[l + 32u], dot);
          if (l + 64u < 72u) dot = __builtin_fmaf(q2, (float)kp[l + 64u], dot);
          const float sc = wave_sum_all(dot) * scale;
          if (l == j) sc_lane = sc;
        }
        const float mb = wave_max_all(sc_lane);
        const float mn = __builtin_fmaxf(m, mb);
        const float al = m == -__builtin_inff() ? 0.0f : __builtin_expf(m - mn);
        const float pl = l < bk ? __builtin_expf(sc_lane - mn) : 0.0f;
        ls = ls * al + wave_sum_all(pl);
        a0 *= al; a1 *= al; a2 *= al;
        for (u32 j = 0u; j < bk; j++) {
          const float p = I2F(__builtin_amdgcn_readlane(F2I(pl), j));
          const G f16 *vp = v_base + (vis_r14_u64)(k0 + j) * row_stride;
          if (l < 72u) a0 = __builtin_fmaf(p, (float)vp[l], a0);
          if (l + 32u < 72u) a1 = __builtin_fmaf(p, (float)vp[l + 32u], a1);
          if (l + 64u < 72u) a2 = __builtin_fmaf(p, (float)vp[l + 64u], a2);
        }
        m = mn;
      }
    }
    if (qi < N) {
      const float inv = 1.0f / ls;
      G f16 *op = out + (vis_r14_u64)qi * (vis_r14_u64)D + (vis_r14_u64)(h * 72u);
      if (l < 72u) op[l] = (f16)(a0 * inv);
      if (l + 32u < 72u) op[l + 32u] = (f16)(a1 * inv);
      if (l + 64u < 72u) op[l + 64u] = (f16)(a2 * inv);
    }
  }
#endif
}

/* ============================================================================
 * Patch V4 Group-64 INT8 (iu8) Native gfx1151 Vision Suite (Wave32, NT=256)
 *   10. ie_vis_q4_layernorm_i8_g11    - Fused LN -> Group-64 INT8 (merge4=0/1)
 *   11. ie_vis_q4_quant_f16_i8_g11    - Zero-LDS DPP FP16 -> Group-64 INT8
 *   12. ie_vis_q4_gemm_i8_128x128_g11 - 128x128x64 2x-LDS iu8 WMMA + fused i8 epilogue
 *   13. ie_vis_q4_gemm_i8_64x128_g11  -  64x128x64 2x-LDS iu8 WMMA + fused i8 epilogue
 * Zero local arrays/structs in all 4 kernels -> guaranteed 0 scratch on LLVM 20+.
 * ========================================================================== */

typedef int vis_q4_i2 __attribute__((ext_vector_type(2)));
typedef int vis_q4_i4 __attribute__((ext_vector_type(4)));
typedef int vis_q4_i8 __attribute__((ext_vector_type(8)));

static inline __attribute__((always_inline)) float vis_q4_rcpf(float x) {
#if defined(__AMDGCN__)
  return __builtin_amdgcn_rcpf(x);
#else
  return 1.0f / x;
#endif
}

static inline __attribute__((always_inline)) float vis_q4_rsqf(float x) {
#if defined(__AMDGCN__)
  return __builtin_amdgcn_rsqf(x);
#else
  return 1.0f / __builtin_sqrtf(x);
#endif
}

static inline __attribute__((always_inline)) void vis_q4_sched_bar(void) {
#if defined(__AMDGCN__)
  __builtin_amdgcn_sched_barrier(0);
#endif
}

/* Branchless, zero-div_scale tanh GELU (exact to <2e-7 over all R):
 *   0.5 * x * (1 + tanh(z)) = x / (1 + exp(-2*z)) = x * (z >= 0 ? s : e*s),
 *   where e = exp2(-2 * LOG2E * |z|) in [0, 1], s = rcp(1 + e) in [0.5, 1]. */
static inline __attribute__((always_inline)) float vis_q4_gelu_tanh_fast(float x) {
  const float z = 0.7978845608028654f * __builtin_fmaf(0.044715f * x * x, x, x);
  const float az = __builtin_fabsf(z);
  const float e = __builtin_amdgcn_exp2f((-2.0f * VIS_Q4_LOG2E) * az);
  const float s = vis_q4_rcpf(1.0f + e);
  return x * ((z >= 0.0f) ? s : (e * s));
}

/* Wave-safe 16-lane half-wave max reduction (lanes 0..15 and 16..31 independently).
 * MUST be called with full exec mask (never inside a divergent branch). */
static inline __attribute__((always_inline)) float vis_q4_half16_max(float v, u32 hl) {
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x108, 0xF, 0xF, false)));
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x104, 0xF, 0xF, false)));
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x102, 0xF, 0xF, false)));
  v = __builtin_fmaxf(v, I2F(__builtin_amdgcn_update_dpp(F2I(v), F2I(v), 0x101, 0xF, 0xF, false)));
  const float m0 = I2F(__builtin_amdgcn_readlane(F2I(v), 0));
  const float m1 = I2F(__builtin_amdgcn_readlane(F2I(v), 16));
  return hl ? m1 : m0;
}

static inline __attribute__((always_inline)) i8 vis_q4_quant_i8(float v, float inv) {
  const float s = __builtin_fmaxf(-127.0f, __builtin_fminf(127.0f, v * inv));
  return (i8)(int)__builtin_rintf(s);
}

static inline __attribute__((always_inline)) u32 vis_q4_pack_i8x4(
    float v0, float v1, float v2, float v3, float inv) {
  const u32 b0 = (u32)(u8)vis_q4_quant_i8(v0, inv);
  const u32 b1 = (u32)(u8)vis_q4_quant_i8(v1, inv);
  const u32 b2 = (u32)(u8)vis_q4_quant_i8(v2, inv);
  const u32 b3 = (u32)(u8)vis_q4_quant_i8(v3, inv);
  return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

static inline __attribute__((always_inline)) u32 vis_q4_i8_lds_off(u32 r, u32 c16) {
  return (r << 6u) + ((c16 ^ ((r >> 1u) & 3u)) << 4u);
}

/* ============================================================================
 * Kernel 10: ie_vis_q4_layernorm_i8_g11
 *   Single-pass f32 LayerNorm -> Group-64 symmetric INT8 y_q[N, D] + y_s[n_grp, N].
 *   When merge4 == 1 (Post-LN -> mm.0), writes y_s directly in [4*n_grp, N/4] merged layout!
 *   Requires D % 64 == 0 (Qwen4 D=1152 -> n_grp=18).
 *   Grid: (N, 1, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_layernorm_i8_g11(
    const G float *x, const G float *w, const G float *b,
    G i8 *y_q, G float *y_s, u32 N, u32 D, float eps, u32 merge4) {
  const u32 n = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  if (n >= N || D == 0u || (D & 63u) != 0u) return;

  const u32 t = tid();
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 hw = t >> 4u; /* 0..15: each half-wave owns 16 x f32x4 = 64 elems = 1 exact group! */
  const u32 n_grp = D >> 6u;
  const u32 nv4 = D >> 2u;

  if (nv4 <= 512u) {
    const u32 i0 = t;
    const u32 i1 = t + NT;
    const int has0 = (i0 < nv4);
    const int has1 = (i1 < nv4);
    const G vis_q4_f4 *xf = (const G vis_q4_f4 *)(x + (vis_r14_u64)n * (vis_r14_u64)D);
    vis_q4_f4 v0 = has0 ? xf[i0] : (vis_q4_f4)(0.0f);
    vis_q4_f4 v1 = has1 ? xf[i1] : (vis_q4_f4)(0.0f);

    const float inv_d = vis_q4_rcpf((float)D);
    float s = 0.0f;
    if (has0) s += (v0.x + v0.y) + (v0.z + v0.w);
    if (has1) s += (v1.x + v1.y) + (v1.z + v1.w);
    const float mu = wg_sum(s) * inv_d;

    vis_q4_f4 d0 = (vis_q4_f4)(0.0f), d1 = (vis_q4_f4)(0.0f);
    float vv = 0.0f;
    if (has0) { d0 = v0 - mu; vv += (d0.x * d0.x + d0.y * d0.y) + (d0.z * d0.z + d0.w * d0.w); }
    if (has1) { d1 = v1 - mu; vv += (d1.x * d1.x + d1.y * d1.y) + (d1.z * d1.z + d1.w * d1.w); }
    const float inv = vis_q4_rsqf(wg_sum(vv) * inv_d + eps);

    const G vis_q4_f4 *w4 = (const G vis_q4_f4 *)w;
    const G vis_q4_f4 *b4 = (const G vis_q4_f4 *)b;
    G u32 *yq4 = (G u32 *)(y_q + (vis_r14_u64)n * (vis_r14_u64)D);

    /* First 1024 elements (groups 0..15) */
    vis_q4_f4 o0 = has0 ? (d0 * (inv * w4[i0]) + b4[i0]) : (vis_q4_f4)(0.0f);
    const float lmx0 = has0 ? __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(o0.x), __builtin_fabsf(o0.y)),
                                              __builtin_fmaxf(__builtin_fabsf(o0.z), __builtin_fabsf(o0.w)))
                            : 0.0f;
    const float rmx0 = vis_q4_half16_max(lmx0, hl);
    if (has0) {
      const float invq0 = (rmx0 > 0.0f) ? (127.0f * vis_q4_rcpf(rmx0)) : 0.0f;
      yq4[i0] = vis_q4_pack_i8x4(o0.x, o0.y, o0.z, o0.w, invq0);
      if (rl == 0u) {
        const u32 g = hw;
        const vis_r14_u64 soff = merge4
            ? ((vis_r14_u64)((n & 3u) * n_grp + g) * (vis_r14_u64)(N >> 2u) + (vis_r14_u64)(n >> 2u))
            : ((vis_r14_u64)g * (vis_r14_u64)N + (vis_r14_u64)n);
        y_s[soff] = rmx0 * (1.0f / 127.0f);
      }
    }

    /* Remaining elements 1024..2047 (groups 16..31) */
    vis_q4_f4 o1 = has1 ? (d1 * (inv * w4[i1]) + b4[i1]) : (vis_q4_f4)(0.0f);
    const float lmx1 = has1 ? __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(o1.x), __builtin_fabsf(o1.y)),
                                              __builtin_fmaxf(__builtin_fabsf(o1.z), __builtin_fabsf(o1.w)))
                            : 0.0f;
    const float rmx1 = vis_q4_half16_max(lmx1, hl);
    if (has1) {
      const float invq1 = (rmx1 > 0.0f) ? (127.0f * vis_q4_rcpf(rmx1)) : 0.0f;
      yq4[i1] = vis_q4_pack_i8x4(o1.x, o1.y, o1.z, o1.w, invq1);
      if (rl == 0u) {
        const u32 g = 16u + hw;
        const vis_r14_u64 soff = merge4
            ? ((vis_r14_u64)((n & 3u) * n_grp + g) * (vis_r14_u64)(N >> 2u) + (vis_r14_u64)(n >> 2u))
            : ((vis_r14_u64)g * (vis_r14_u64)N + (vis_r14_u64)n);
        y_s[soff] = rmx1 * (1.0f / 127.0f);
      }
    }
    return;
  }

  /* General D % 64 == 0 fallback */
  const float inv_d = vis_q4_rcpf((float)D);
  const G float *xn = x + (vis_r14_u64)n * (vis_r14_u64)D;
  float s = 0.0f;
  for (u32 i = t; i < D; i += NT) s += xn[i];
  const float mu = wg_sum(s) * inv_d;
  float vv = 0.0f;
  for (u32 i = t; i < D; i += NT) { const float df = xn[i] - mu; vv = __builtin_fmaf(df, df, vv); }
  const float inv = vis_q4_rsqf(wg_sum(vv) * inv_d + eps);
  const G vis_q4_f4 *xf = (const G vis_q4_f4 *)xn;
  const G vis_q4_f4 *w4 = (const G vis_q4_f4 *)w;
  const G vis_q4_f4 *b4 = (const G vis_q4_f4 *)b;
  G u32 *yq4 = (G u32 *)(y_q + (vis_r14_u64)n * (vis_r14_u64)D);
  for (u32 gbase = 0u; gbase < n_grp; gbase += 16u) {
    const u32 g = gbase + hw;
    const int ok = (g < n_grp);
    const u32 idx4 = (g << 4u) + rl;
    vis_q4_f4 ov = ok ? ((xf[idx4] - mu) * (inv * w4[idx4]) + b4[idx4]) : (vis_q4_f4)(0.0f);
    const float lmx = ok ? __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(ov.x), __builtin_fabsf(ov.y)),
                                           __builtin_fmaxf(__builtin_fabsf(ov.z), __builtin_fabsf(ov.w)))
                         : 0.0f;
    const float rmx = vis_q4_half16_max(lmx, hl);
    if (ok) {
      const float invq = (rmx > 0.0f) ? (127.0f * vis_q4_rcpf(rmx)) : 0.0f;
      yq4[idx4] = vis_q4_pack_i8x4(ov.x, ov.y, ov.z, ov.w, invq);
      if (rl == 0u) {
        const vis_r14_u64 soff = merge4
            ? ((vis_r14_u64)((n & 3u) * n_grp + g) * (vis_r14_u64)(N >> 2u) + (vis_r14_u64)(n >> 2u))
            : ((vis_r14_u64)g * (vis_r14_u64)N + (vis_r14_u64)n);
        y_s[soff] = rmx * (1.0f / 127.0f);
      }
    }
  }
}

/* ============================================================================
 * Kernel 11: ie_vis_q4_quant_f16_i8_g11
 *   Zero-LDS zero-barrier DPP quantizer: FP16 x[N, D] -> i8 y_q[N, D] + f32 y_s[n_grp, N].
 *   16 group-64 blocks per WG (1 half-wave of 16 threads per 64-element block).
 *   Grid: ((N * n_grp + 15) / 16, 1, 1), Block: (256, 1, 1)
 * ========================================================================== */
KERNEL ie_vis_q4_quant_f16_i8_g11(
    const G f16 *x, G i8 *y_q, G float *y_s, u32 N, u32 D) {
  if (N == 0u || D == 0u || (D & 63u) != 0u) return;
  const u32 n_grp = D >> 6u;
  const u32 total_blk = N * n_grp;
  const u32 t = tid();
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 blk = ((u32)__builtin_amdgcn_readfirstlane((int)wgid_x()) << 4u) + (t >> 4u);
  const int ok = (blk < total_blk);
  const u32 n = ok ? (blk / n_grp) : 0u;
  const u32 g = ok ? (blk - n * n_grp) : 0u;
  const vis_r14_u64 off4 = ((vis_r14_u64)n * (vis_r14_u64)D + (vis_r14_u64)((g << 6u) + (rl << 2u)));

  vis_q4_f4 vf = (vis_q4_f4)(0.0f);
  if (ok) {
    const vis_q4_h4 vh = *(const G vis_q4_h4 *)(x + off4);
    vf = (vis_q4_f4){(float)vh[0], (float)vh[1], (float)vh[2], (float)vh[3]};
  }
  const float lmx = ok ? __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(vf.x), __builtin_fabsf(vf.y)),
                                         __builtin_fmaxf(__builtin_fabsf(vf.z), __builtin_fabsf(vf.w)))
                       : 0.0f;
  const float rmx = vis_q4_half16_max(lmx, hl);
  if (ok) {
    const float invq = (rmx > 0.0f) ? (127.0f * vis_q4_rcpf(rmx)) : 0.0f;
    *(G u32 *)(y_q + off4) = vis_q4_pack_i8x4(vf.x, vf.y, vf.z, vf.w, invq);
    if (rl == 0u) y_s[(vis_r14_u64)g * (vis_r14_u64)N + (vis_r14_u64)n] = rmx * (1.0f / 127.0f);
  }
}

/* ============================================================================
 * Kernel 12: ie_vis_q4_gemm_i8_128x128_g11
 *   Native gfx1151 Group-64 INT8 (iu8) WMMA GEMM:
 *     C[N, M] = act(dequant64(A_q, A_s) @ dequant64(W_q, W_s)^T + bias) + res
 *   out_mode: 0=f32 C, 1=f16 C, 2=fused Group-64 i8 C + f32 C_s[n_grp_M, N].
 *   Geometry: BN=128, BM=128, BK=64, 2x-LDS = 32,768 B (2 WGs/CU), 32 WMMAs/barrier,
 *             GROUP_M=8 2D L2/MALL swizzle, K%16==0 (incl. K=4304).
 *   Grid: (((M + 127) / 128) * ((N + 127) / 128), 1, 1), Block: (256, 1, 1)
 * ========================================================================== */
typedef struct {
  i8 a[128u * 64u]; /*  8,192 B: A_q[128, 64] XOR-swizzled (0-way bank conflict) */
  i8 w[128u * 64u]; /*  8,192 B: W_q[128, 64] XOR-swizzled (0-way bank conflict) */
} vis_q4_i8_gemm128_lds_t;

static LDS vis_q4_i8_gemm128_lds_t vis_q4_i8_gemm128_lds[2] __attribute__((aligned(16)));
_Static_assert(sizeof(vis_q4_i8_gemm128_lds) == 32768u, "vis_q4_i8_gemm128_lds must be 32,768 B (2 WGs/CU)");

/* 32 N x 32 M half-pass: 4 i32x8 accumulators (c00..c11 = 32 VGPRs), 16 WMMAs, 16 ds_load_b128. */
static inline __attribute__((always_inline)) void vis_q4_i8_mma128_half(
    vis_q4_f8 *f00, vis_q4_f8 *f01, vis_q4_f8 *f10, vis_q4_f8 *f11,
    u32 row_a, u32 row_w, u32 swz, u32 hl, u32 buf, u32 w_byte_off,
    float as_lane, float ws0, float ws1) {
  vis_q4_i8 c00 = (vis_q4_i8)(0), c01 = (vis_q4_i8)(0);
  vis_q4_i8 c10 = (vis_q4_i8)(0), c11 = (vis_q4_i8)(0);
  const VIS_Q4_LDSP i8 *la_base = vis_q4_i8_gemm128_lds[buf].a + row_a;
  const VIS_Q4_LDSP i8 *lw_base = vis_q4_i8_gemm128_lds[buf].w + row_w + w_byte_off;

#if defined(__GFX11__) || defined(IE_CPU_SIM)
#pragma unroll
  for (u32 ks = 0u; ks < 4u; ks++) {
    const u32 c_off = (ks ^ swz) << 4u;
    const vis_q4_i4 a0 = *(const VIS_Q4_LDSP vis_q4_i4 *)(la_base + c_off);
    const vis_q4_i4 a1 = *(const VIS_Q4_LDSP vis_q4_i4 *)(la_base + c_off + 1024u);
    const vis_q4_i4 w0 = *(const VIS_Q4_LDSP vis_q4_i4 *)(lw_base + c_off);
    const vis_q4_i4 w1 = *(const VIS_Q4_LDSP vis_q4_i4 *)(lw_base + c_off + 1024u);
    c00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0, c00, false);
    c10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w0, c10, false);
    c01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w1, c01, false);
    c11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, w1, c11, false);
    vis_q4_sched_bar();
  }
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
    const float as0_ev = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)((e << 1u) + 0u)));
    const float as0_od = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)((e << 1u) + 1u)));
    const float as1_ev = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)(16u + (e << 1u) + 0u)));
    const float as1_od = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)(16u + (e << 1u) + 1u)));
    const float as0_e = hl ? as0_od : as0_ev;
    const float as1_e = hl ? as1_od : as1_ev;
    (*f00)[e] = __builtin_fmaf((float)c00[e], as0_e * ws0, (*f00)[e]);
    (*f01)[e] = __builtin_fmaf((float)c01[e], as0_e * ws1, (*f01)[e]);
    (*f10)[e] = __builtin_fmaf((float)c10[e], as1_e * ws0, (*f10)[e]);
    (*f11)[e] = __builtin_fmaf((float)c11[e], as1_e * ws1, (*f11)[e]);
  }
#else
#pragma unroll
  for (u32 ks = 0u; ks < 4u; ks++) {
    const u32 c_off = ((ks ^ swz) << 4u) + (hl << 3u);
    const vis_q4_i2 a0 = *(const VIS_Q4_LDSP vis_q4_i2 *)(la_base + c_off);
    const vis_q4_i2 a1 = *(const VIS_Q4_LDSP vis_q4_i2 *)(la_base + c_off + 1024u);
    const vis_q4_i2 w0 = *(const VIS_Q4_LDSP vis_q4_i2 *)(lw_base + c_off);
    const vis_q4_i2 w1 = *(const VIS_Q4_LDSP vis_q4_i2 *)(lw_base + c_off + 1024u);
    c00 = IE_WMMA_IU8(true, a0, true, w0, c00, false);
    c10 = IE_WMMA_IU8(true, a1, true, w0, c10, false);
    c01 = IE_WMMA_IU8(true, a0, true, w1, c01, false);
    c11 = IE_WMMA_IU8(true, a1, true, w1, c11, false);
    vis_q4_sched_bar();
  }
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
    const float as0_lo = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)e));
    const float as0_hi = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)(8u + e)));
    const float as1_lo = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)(16u + e)));
    const float as1_hi = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)(24u + e)));
    const float as0_e = hl ? as0_hi : as0_lo;
    const float as1_e = hl ? as1_hi : as1_lo;
    (*f00)[e] = __builtin_fmaf((float)c00[e], as0_e * ws0, (*f00)[e]);
    (*f01)[e] = __builtin_fmaf((float)c01[e], as0_e * ws1, (*f01)[e]);
    (*f10)[e] = __builtin_fmaf((float)c10[e], as1_e * ws0, (*f10)[e]);
    (*f11)[e] = __builtin_fmaf((float)c11[e], as1_e * ws1, (*f11)[e]);
  }
#endif
#if defined(__AMDGCN__)
  /* Zero-instruction live-range fence: ensures ALL 8 elements of c00..c11 (32 VGPRs)
   * are consumed and freed BEFORE half 2's ds_load_b128 or ds_store_b128! */
  __asm__ volatile("" : "+v"(*f00), "+v"(*f01), "+v"(*f10), "+v"(*f11) :: "memory");
#endif
  vis_q4_sched_bar();
}

/* Zero-LDS fused Group-64 INT8 epilogue for one 16 N x 64 M wave strip (act: 0=none, 1=gelu_tanh). */
static inline __attribute__((always_inline)) void vis_q4_i8_ep_mode2_16x64(
    vis_q4_f8 t0, vis_q4_f8 t1, vis_q4_f8 t2, vis_q4_f8 t3,
    float bv0, float bv1, float bv2, float bv3,
    u32 gn_base, u32 gm0, u32 gm1, u32 gm2, u32 gm3,
    int g0_ok, int g1_ok, int g2_ok, int g3_ok,
    u32 rl, u32 hl, u32 grp_m, int grp_ok,
    const G float *res, G void *C, G float *C_s, u32 N, u32 M, u32 act) {
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
#if defined(__GFX11__) || defined(IE_CPU_SIM)
    const u32 gn = gn_base + (e << 1u) + hl;
#else
    const u32 gn = gn_base + (hl << 3u) + e;
#endif
    const int gn_ok = (gn < N);
    const vis_r14_u64 row_off = (vis_r14_u64)(gn_ok ? gn : 0u) * (vis_r14_u64)M;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (gn_ok && g0_ok) {
      v0 = t0[e] + bv0;
      if (act == 1u) v0 = vis_q4_gelu_tanh_fast(v0);
      if (res) v0 += res[row_off + gm0];
    }
    if (gn_ok && g1_ok) {
      v1 = t1[e] + bv1;
      if (act == 1u) v1 = vis_q4_gelu_tanh_fast(v1);
      if (res) v1 += res[row_off + gm1];
    }
    if (gn_ok && g2_ok) {
      v2 = t2[e] + bv2;
      if (act == 1u) v2 = vis_q4_gelu_tanh_fast(v2);
      if (res) v2 += res[row_off + gm2];
    }
    if (gn_ok && g3_ok) {
      v3 = t3[e] + bv3;
      if (act == 1u) v3 = vis_q4_gelu_tanh_fast(v3);
      if (res) v3 += res[row_off + gm3];
    }
    const float lmx = __builtin_fmaxf(__builtin_fmaxf(__builtin_fabsf(v0), __builtin_fabsf(v1)),
                                      __builtin_fmaxf(__builtin_fabsf(v2), __builtin_fabsf(v3)));
    /* Full exec mask reduction BEFORE divergent gn_ok store! */
    const float rmx = vis_q4_half16_max(lmx, hl);
    if (gn_ok) {
      const float invq = (rmx > 0.0f) ? (127.0f * vis_q4_rcpf(rmx)) : 0.0f;
      G i8 *cq = (G i8 *)C + row_off;
      if (g0_ok) cq[gm0] = vis_q4_quant_i8(v0, invq);
      if (g1_ok) cq[gm1] = vis_q4_quant_i8(v1, invq);
      if (g2_ok) cq[gm2] = vis_q4_quant_i8(v2, invq);
      if (g3_ok) cq[gm3] = vis_q4_quant_i8(v3, invq);
      if (rl == 0u && grp_ok) {
        C_s[(vis_r14_u64)grp_m * (vis_r14_u64)N + (vis_r14_u64)gn] = rmx * (1.0f / 127.0f);
      }
    }
  }
}

/* Standard coalesced f32/f16 epilogue for one 16 N x 16 M tile (act: 0=none, 1=gelu_tanh). */
static inline __attribute__((always_inline)) void vis_q4_i8_ep_store_16x16(
    vis_q4_f8 val, float bv, u32 gn_base, u32 gm, u32 hl,
    const G float *res, G void *C, u32 N, u32 M, u32 act, u32 out_mode) {
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
#if defined(__GFX11__) || defined(IE_CPU_SIM)
    const u32 gn = gn_base + (e << 1u) + hl;
#else
    const u32 gn = gn_base + (hl << 3u) + e;
#endif
    if (gn >= N) continue;
    float v = val[e] + bv;
    if (act == 1u) v = vis_q4_gelu_tanh_fast(v);
    const vis_r14_u64 off = (vis_r14_u64)gn * (vis_r14_u64)M + (vis_r14_u64)gm;
    if (res) v += res[off];
    if (out_mode == 1u) ((G f16 *)C)[off] = (f16)v;
    else ((G float *)C)[off] = v;
  }
}

KERNEL ie_vis_q4_gemm_i8_128x128_g11(
    const G i8 *A_q, const G float *A_s, const G i8 *W_q, const G float *W_s,
    const G float *bias, const G float *res, G void *C, G float *C_s,
    u32 N, u32 M, u32 K, u32 act, u32 out_mode) {
  if (N == 0u || M == 0u || K == 0u || (K & 15u) != 0u) return;

  const u32 wg = (u32)__builtin_amdgcn_readfirstlane((int)wgid_x());
  const u32 num_m = (M + 127u) >> 7u;
  const u32 num_n = (N + 127u) >> 7u;
  if (wg >= num_m * num_n) return;

  const u32 group_m = 8u;
  const u32 wg_per_panel = group_m * num_n;
  const u32 panel = wg / wg_per_panel;
  const u32 in_panel = wg - panel * wg_per_panel;
  const u32 first_m = panel * group_m;
  const u32 panel_m = (first_m + group_m <= num_m) ? group_m : (num_m - first_m);
  const u32 tn = (u32)__builtin_amdgcn_readfirstlane((int)(in_panel / panel_m));
  const u32 tm = (u32)__builtin_amdgcn_readfirstlane((int)(first_m + (in_panel - tn * panel_m)));
  const u32 m0 = tm << 7u;
  const u32 n0 = tn << 7u;

  const u32 t = tid();
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t >> 5u));
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 wn = (w >> 1u) << 5u;
  const u32 wm = (w & 1u) << 6u;

  const u32 ra = t >> 2u, ca16 = t & 3u, ca = ca16 << 4u;
  const u32 gn_a0 = n0 + ra, gn_a1 = n0 + ra + 64u;
  const u32 gm_w0 = m0 + ra, gm_w1 = m0 + ra + 64u;
  /* Clamped in-bounds pointers: i8 has no NaN and OOB rows/cols are never stored,
   * so all full K-blocks load unconditionally with 0 branches & 0 premature vmcnt(0)! */
  const G i8 *a0_row = A_q + (vis_r14_u64)(gn_a0 < N ? gn_a0 : 0u) * (vis_r14_u64)K + ca;
  const G i8 *a1_row = A_q + (vis_r14_u64)(gn_a1 < N ? gn_a1 : 0u) * (vis_r14_u64)K + ca;
  const G i8 *w0_row = W_q + (vis_r14_u64)(gm_w0 < M ? gm_w0 : 0u) * (vis_r14_u64)K + ca;
  const G i8 *w1_row = W_q + (vis_r14_u64)(gm_w1 < M ? gm_w1 : 0u) * (vis_r14_u64)K + ca;

  const u32 l0_off = vis_q4_i8_lds_off(ra, ca16);
  const u32 row_a = (wn + rl) << 6u;
  const u32 row_w = (wm + rl) << 6u;
  const u32 swz = (rl >> 1u) & 3u;

  const u32 gn_as = n0 + wn + l;
  const u32 gn_as_c = (gn_as < N) ? gn_as : 0u;
  const u32 gm0 = m0 + wm + rl;
  const u32 gm0_c = (gm0 < M) ? gm0 : 0u;
  const u32 gm1_c = (gm0 + 16u < M) ? (gm0 + 16u) : 0u;
  const u32 gm2_c = (gm0 + 32u < M) ? (gm0 + 32u) : 0u;
  const u32 gm3_c = (gm0 + 48u < M) ? (gm0 + 48u) : 0u;

  vis_q4_f8 f00 = (vis_q4_f8)(0.0f), f01 = (vis_q4_f8)(0.0f);
  vis_q4_f8 f02 = (vis_q4_f8)(0.0f), f03 = (vis_q4_f8)(0.0f);
  vis_q4_f8 f10 = (vis_q4_f8)(0.0f), f11 = (vis_q4_f8)(0.0f);
  vis_q4_f8 f12 = (vis_q4_f8)(0.0f), f13 = (vis_q4_f8)(0.0f);

  /* Unified single loop over n_blk = ceil(K / 64): tail K%64 != 0 is zero-padded in LDS
   * so 0*0=0 contributes exact zero in iu8 WMMA with zero duplicate tail WMMAs! */
  const u32 n_blk = (K + 63u) >> 6u;
  {
    vis_q4_u4 pa0 = (vis_q4_u4)(0u), pa1 = (vis_q4_u4)(0u);
    vis_q4_u4 pw0 = (vis_q4_u4)(0u), pw1 = (vis_q4_u4)(0u);
    if (K >= 64u || ca < K) {
      pa0 = vis_q4_ld_u4_a4(a0_row);
      pa1 = vis_q4_ld_u4_a4(a1_row);
      pw0 = vis_q4_ld_u4_a4(w0_row);
      pw1 = vis_q4_ld_u4_a4(w1_row);
    }
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[0].a + l0_off) = pa0;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[0].a + l0_off + 4096u) = pa1;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[0].w + l0_off) = pw0;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[0].w + l0_off + 4096u) = pw1;
    lbarrier();
  }

#pragma clang loop unroll(disable)
  for (u32 kb = 0u; kb < n_blk; kb++) {
    const u32 cur = kb & 1u;
    const u32 nxt = cur ^ 1u;
    /* 1. Issue L1-cached scales FIRST (front of vmcnt FIFO -> never waits on pa0..pw1!) */
    const vis_r14_u64 ws_base = (vis_r14_u64)kb * (vis_r14_u64)M;
    const float as_lane = A_s[(vis_r14_u64)kb * (vis_r14_u64)N + (vis_r14_u64)gn_as_c];
    const float ws0 = W_s[ws_base + gm0_c];
    const float ws1 = W_s[ws_base + gm1_c];
    const float ws2 = W_s[ws_base + gm2_c];
    const float ws3 = W_s[ws_base + gm3_c];

    /* 2. Issue next-block 128-bit prefetches SECOND (back of vmcnt FIFO -> overlaps all 32 WMMAs!) */
    const int has_next = (kb + 1u < n_blk);
    vis_q4_u4 pa0 = (vis_q4_u4)(0u), pa1 = (vis_q4_u4)(0u);
    vis_q4_u4 pw0 = (vis_q4_u4)(0u), pw1 = (vis_q4_u4)(0u);
    if (has_next) {
      const u32 kn = (kb + 1u) << 6u;
      if (kn + 64u <= K) {
        pa0 = vis_q4_ld_u4_a4(a0_row + kn);
        pa1 = vis_q4_ld_u4_a4(a1_row + kn);
        pw0 = vis_q4_ld_u4_a4(w0_row + kn);
        pw1 = vis_q4_ld_u4_a4(w1_row + kn);
      } else if (ca < (K - kn)) {
        pa0 = vis_q4_ld_u4_a4(a0_row + kn);
        pa1 = vis_q4_ld_u4_a4(a1_row + kn);
        pw0 = vis_q4_ld_u4_a4(w0_row + kn);
        pw1 = vis_q4_ld_u4_a4(w1_row + kn);
      }
    }

    vis_q4_i8_mma128_half(&f00, &f01, &f10, &f11, row_a, row_w, swz, hl, cur, 0u,    as_lane, ws0, ws1);
    vis_q4_i8_mma128_half(&f02, &f03, &f12, &f13, row_a, row_w, swz, hl, cur, 2048u, as_lane, ws2, ws3);

    if (has_next) {
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[nxt].a + l0_off) = pa0;
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[nxt].a + l0_off + 4096u) = pa1;
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[nxt].w + l0_off) = pw0;
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm128_lds[nxt].w + l0_off + 4096u) = pw1;
      lbarrier();
    }
  }

  const u32 gm1 = gm0 + 16u, gm2 = gm0 + 32u, gm3 = gm0 + 48u;
  const int g0_ok = (gm0 < M), g1_ok = (gm1 < M), g2_ok = (gm2 < M), g3_ok = (gm3 < M);
  const float bv0 = (bias && g0_ok) ? bias[gm0] : 0.0f;
  const float bv1 = (bias && g1_ok) ? bias[gm1] : 0.0f;
  const float bv2 = (bias && g2_ok) ? bias[gm2] : 0.0f;
  const float bv3 = (bias && g3_ok) ? bias[gm3] : 0.0f;

  /* Epilogue: out_mode == 2 fuses Group-64 INT8 quant directly via zero-LDS DPP half16_max! */
  if (out_mode == 2u) {
    const u32 grp_m = (m0 + wm) >> 6u;
    const int grp_ok = ((m0 + wm) < M);
#pragma clang loop unroll(disable)
    for (u32 bn = 0u; bn < 2u; bn++) {
      vis_q4_i8_ep_mode2_16x64(
          bn == 0u ? f00 : f10, bn == 0u ? f01 : f11,
          bn == 0u ? f02 : f12, bn == 0u ? f03 : f13,
          bv0, bv1, bv2, bv3,
          n0 + wn + (bn << 4u), gm0, gm1, gm2, gm3, g0_ok, g1_ok, g2_ok, g3_ok,
          rl, hl, grp_m, grp_ok, res, C, C_s, N, M, act);
    }
    return;
  }

  /* Standard out_mode == 0 (f32) or 1 (f16) coalesced epilogue */
#pragma clang loop unroll(disable)
  for (u32 bm = 0u; bm < 4u; bm++) {
    const u32 gm = m0 + wm + (bm << 4u) + rl;
    if (gm >= M) continue;
    const float bv = (bm < 2u) ? (bm == 0u ? bv0 : bv1) : (bm == 2u ? bv2 : bv3);
    const vis_q4_f8 c0 = (bm < 2u) ? (bm == 0u ? f00 : f01) : (bm == 2u ? f02 : f03);
    const vis_q4_f8 c1 = (bm < 2u) ? (bm == 0u ? f10 : f11) : (bm == 2u ? f12 : f13);
#pragma clang loop unroll(disable)
    for (u32 bn = 0u; bn < 2u; bn++) {
      vis_q4_i8_ep_store_16x16(bn == 0u ? c0 : c1, bv, n0 + wn + (bn << 4u), gm, hl, res, C, N, M, act, out_mode);
    }
  }
}

/* ============================================================================
 * Kernel 13: ie_vis_q4_gemm_i8_64x128_g11
 *   Small-N (<192) native gfx1151 Group-64 INT8 (iu8) WMMA GEMM.
 *   Geometry: BN=64, BM=128, BK=64, 2x-LDS = 24,576 B (2 WGs/CU), 4x2 waves (16 N x 64 M)
 *             -> every wave owns 1 exact 64-col group for zero-LDS fused out_mode==2!
 *   Grid: ((M + 127) / 128, (N + 63) / 64, 1), Block: (256, 1, 1)
 * ========================================================================== */
typedef struct {
  i8 a[64u * 64u];  /*  4,096 B: A_q[64, 64] XOR-swizzled */
  i8 w[128u * 64u]; /*  8,192 B: W_q[128, 64] XOR-swizzled */
} vis_q4_i8_gemm64_lds_t;

static LDS vis_q4_i8_gemm64_lds_t vis_q4_i8_gemm64_lds[2] __attribute__((aligned(16)));
_Static_assert(sizeof(vis_q4_i8_gemm64_lds) == 24576u, "vis_q4_i8_gemm64_lds must be 24,576 B (2 WGs/CU)");

static inline __attribute__((always_inline)) void vis_q4_i8_mma64_all(
    vis_q4_f8 *f0, vis_q4_f8 *f1, vis_q4_f8 *f2, vis_q4_f8 *f3,
    u32 row_a, u32 row_w, u32 swz, u32 hl, u32 buf,
    float as_lane, float ws0, float ws1, float ws2, float ws3) {
  vis_q4_i8 c0 = (vis_q4_i8)(0), c1 = (vis_q4_i8)(0);
  vis_q4_i8 c2 = (vis_q4_i8)(0), c3 = (vis_q4_i8)(0);
  const VIS_Q4_LDSP i8 *la_base = vis_q4_i8_gemm64_lds[buf].a + row_a;
  const VIS_Q4_LDSP i8 *lw_base = vis_q4_i8_gemm64_lds[buf].w + row_w;
#if defined(__GFX11__) || defined(IE_CPU_SIM)
#pragma unroll
  for (u32 ks = 0u; ks < 4u; ks++) {
    const u32 c_off = (ks ^ swz) << 4u;
    const vis_q4_i4 a0 = *(const VIS_Q4_LDSP vis_q4_i4 *)(la_base + c_off);
    const vis_q4_i4 w0 = *(const VIS_Q4_LDSP vis_q4_i4 *)(lw_base + c_off);
    const vis_q4_i4 w1 = *(const VIS_Q4_LDSP vis_q4_i4 *)(lw_base + c_off + 1024u);
    const vis_q4_i4 w2 = *(const VIS_Q4_LDSP vis_q4_i4 *)(lw_base + c_off + 2048u);
    const vis_q4_i4 w3 = *(const VIS_Q4_LDSP vis_q4_i4 *)(lw_base + c_off + 3072u);
    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w0, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w1, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w2, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, w3, c3, false);
    vis_q4_sched_bar();
  }
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
    const float as_ev = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)((e << 1u) + 0u)));
    const float as_od = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)((e << 1u) + 1u)));
    const float as_e = hl ? as_od : as_ev;
    (*f0)[e] = __builtin_fmaf((float)c0[e], as_e * ws0, (*f0)[e]);
    (*f1)[e] = __builtin_fmaf((float)c1[e], as_e * ws1, (*f1)[e]);
    (*f2)[e] = __builtin_fmaf((float)c2[e], as_e * ws2, (*f2)[e]);
    (*f3)[e] = __builtin_fmaf((float)c3[e], as_e * ws3, (*f3)[e]);
  }
#else
#pragma unroll
  for (u32 ks = 0u; ks < 4u; ks++) {
    const u32 c_off = ((ks ^ swz) << 4u) + (hl << 3u);
    const vis_q4_i2 a0 = *(const VIS_Q4_LDSP vis_q4_i2 *)(la_base + c_off);
    const vis_q4_i2 w0 = *(const VIS_Q4_LDSP vis_q4_i2 *)(lw_base + c_off);
    const vis_q4_i2 w1 = *(const VIS_Q4_LDSP vis_q4_i2 *)(lw_base + c_off + 1024u);
    const vis_q4_i2 w2 = *(const VIS_Q4_LDSP vis_q4_i2 *)(lw_base + c_off + 2048u);
    const vis_q4_i2 w3 = *(const VIS_Q4_LDSP vis_q4_i2 *)(lw_base + c_off + 3072u);
    c0 = IE_WMMA_IU8(true, a0, true, w0, c0, false);
    c1 = IE_WMMA_IU8(true, a0, true, w1, c1, false);
    c2 = IE_WMMA_IU8(true, a0, true, w2, c2, false);
    c3 = IE_WMMA_IU8(true, a0, true, w3, c3, false);
    vis_q4_sched_bar();
  }
#pragma unroll
  for (u32 e = 0u; e < 8u; e++) {
    const float as_lo = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)e));
    const float as_hi = I2F(__builtin_amdgcn_readlane(F2I(as_lane), (int)(8u + e)));
    const float as_e = hl ? as_hi : as_lo;
    (*f0)[e] = __builtin_fmaf((float)c0[e], as_e * ws0, (*f0)[e]);
    (*f1)[e] = __builtin_fmaf((float)c1[e], as_e * ws1, (*f1)[e]);
    (*f2)[e] = __builtin_fmaf((float)c2[e], as_e * ws2, (*f2)[e]);
    (*f3)[e] = __builtin_fmaf((float)c3[e], as_e * ws3, (*f3)[e]);
  }
#endif
#if defined(__AMDGCN__)
  __asm__ volatile("" : "+v"(*f0), "+v"(*f1), "+v"(*f2), "+v"(*f3) :: "memory");
#endif
  vis_q4_sched_bar();
}

KERNEL ie_vis_q4_gemm_i8_64x128_g11(
    const G i8 *A_q, const G float *A_s, const G i8 *W_q, const G float *W_s,
    const G float *bias, const G float *res, G void *C, G float *C_s,
    u32 N, u32 M, u32 K, u32 act, u32 out_mode) {
  if (N == 0u || M == 0u || K == 0u || (K & 15u) != 0u) return;

  const u32 m0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_x() << 7u));
  const u32 n0 = (u32)__builtin_amdgcn_readfirstlane((int)(wgid_y() << 6u));
  if (m0 >= M || n0 >= N) return;

  const u32 t = tid();
  const u32 w = (u32)__builtin_amdgcn_readfirstlane((int)(t >> 5u));
  const u32 l = vis_q4_lane_pin();
  const u32 rl = l & 15u, hl = l >> 4u;
  const u32 wn = (w >> 1u) << 4u; /* 4 N-strips of 16: 0, 16, 32, 48 */
  const u32 wm = (w & 1u) << 6u;  /* 2 M-strips of 64: 0, 64 */

  const u32 ra = t >> 2u, ca16 = t & 3u, ca = ca16 << 4u;
  const u32 gn_a = n0 + ra;
  const u32 gm_w0 = m0 + ra, gm_w1 = m0 + ra + 64u;
  const G i8 *a_row  = A_q + (vis_r14_u64)(gn_a < N ? gn_a : 0u) * (vis_r14_u64)K + ca;
  const G i8 *w0_row = W_q + (vis_r14_u64)(gm_w0 < M ? gm_w0 : 0u) * (vis_r14_u64)K + ca;
  const G i8 *w1_row = W_q + (vis_r14_u64)(gm_w1 < M ? gm_w1 : 0u) * (vis_r14_u64)K + ca;

  const u32 l0_off = vis_q4_i8_lds_off(ra, ca16);
  const u32 row_a = (wn + rl) << 6u;
  const u32 row_w = (wm + rl) << 6u;
  const u32 swz = (rl >> 1u) & 3u;

  const u32 gn_as = n0 + wn + rl;
  const u32 gn_as_c = (gn_as < N) ? gn_as : 0u;
  const u32 gm0 = m0 + wm + rl;
  const u32 gm0_c = (gm0 < M) ? gm0 : 0u;
  const u32 gm1_c = (gm0 + 16u < M) ? (gm0 + 16u) : 0u;
  const u32 gm2_c = (gm0 + 32u < M) ? (gm0 + 32u) : 0u;
  const u32 gm3_c = (gm0 + 48u < M) ? (gm0 + 48u) : 0u;

  vis_q4_f8 f0 = (vis_q4_f8)(0.0f), f1 = (vis_q4_f8)(0.0f);
  vis_q4_f8 f2 = (vis_q4_f8)(0.0f), f3 = (vis_q4_f8)(0.0f);

  const u32 n_blk = (K + 63u) >> 6u;
  {
    vis_q4_u4 pa = (vis_q4_u4)(0u), pw0 = (vis_q4_u4)(0u), pw1 = (vis_q4_u4)(0u);
    if (K >= 64u || ca < K) {
      pa  = vis_q4_ld_u4_a4(a_row);
      pw0 = vis_q4_ld_u4_a4(w0_row);
      pw1 = vis_q4_ld_u4_a4(w1_row);
    }
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm64_lds[0].a + l0_off) = pa;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm64_lds[0].w + l0_off) = pw0;
    *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm64_lds[0].w + l0_off + 4096u) = pw1;
    lbarrier();
  }

#pragma clang loop unroll(disable)
  for (u32 kb = 0u; kb < n_blk; kb++) {
    const u32 cur = kb & 1u;
    const u32 nxt = cur ^ 1u;
    const vis_r14_u64 ws_base = (vis_r14_u64)kb * (vis_r14_u64)M;
    const float as_lane = A_s[(vis_r14_u64)kb * (vis_r14_u64)N + (vis_r14_u64)gn_as_c];
    const float ws0 = W_s[ws_base + gm0_c];
    const float ws1 = W_s[ws_base + gm1_c];
    const float ws2 = W_s[ws_base + gm2_c];
    const float ws3 = W_s[ws_base + gm3_c];

    const int has_next = (kb + 1u < n_blk);
    vis_q4_u4 pa = (vis_q4_u4)(0u), pw0 = (vis_q4_u4)(0u), pw1 = (vis_q4_u4)(0u);
    if (has_next) {
      const u32 kn = (kb + 1u) << 6u;
      if (kn + 64u <= K) {
        pa  = vis_q4_ld_u4_a4(a_row + kn);
        pw0 = vis_q4_ld_u4_a4(w0_row + kn);
        pw1 = vis_q4_ld_u4_a4(w1_row + kn);
      } else if (ca < (K - kn)) {
        pa  = vis_q4_ld_u4_a4(a_row + kn);
        pw0 = vis_q4_ld_u4_a4(w0_row + kn);
        pw1 = vis_q4_ld_u4_a4(w1_row + kn);
      }
    }

    vis_q4_i8_mma64_all(&f0, &f1, &f2, &f3, row_a, row_w, swz, hl, cur, as_lane, ws0, ws1, ws2, ws3);

    if (has_next) {
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm64_lds[nxt].a + l0_off) = pa;
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm64_lds[nxt].w + l0_off) = pw0;
      *(VIS_Q4_LDSP vis_q4_u4 *)(vis_q4_i8_gemm64_lds[nxt].w + l0_off + 4096u) = pw1;
      lbarrier();
    }
  }

  const u32 gm1 = gm0 + 16u, gm2 = gm0 + 32u, gm3 = gm0 + 48u;
  const int g0_ok = (gm0 < M), g1_ok = (gm1 < M), g2_ok = (gm2 < M), g3_ok = (gm3 < M);

  const float bv0 = (bias && g0_ok) ? bias[gm0] : 0.0f;
  const float bv1 = (bias && g1_ok) ? bias[gm1] : 0.0f;
  const float bv2 = (bias && g2_ok) ? bias[gm2] : 0.0f;
  const float bv3 = (bias && g3_ok) ? bias[gm3] : 0.0f;

  if (out_mode == 2u) {
    const u32 grp_m = (m0 + wm) >> 6u;
    const int grp_ok = ((m0 + wm) < M);
    vis_q4_i8_ep_mode2_16x64(f0, f1, f2, f3, bv0, bv1, bv2, bv3,
        n0 + wn, gm0, gm1, gm2, gm3, g0_ok, g1_ok, g2_ok, g3_ok,
        rl, hl, grp_m, grp_ok, res, C, C_s, N, M, act);
    return;
  }

#pragma clang loop unroll(disable)
  for (u32 bm = 0u; bm < 4u; bm++) {
    const u32 gm = m0 + wm + (bm << 4u) + rl;
    if (gm >= M) continue;
    const float bv = (bm < 2u) ? (bm == 0u ? bv0 : bv1) : (bm == 2u ? bv2 : bv3);
    const vis_q4_f8 val = (bm < 2u) ? (bm == 0u ? f0 : f1) : (bm == 2u ? f2 : f3);
    vis_q4_i8_ep_store_16x16(val, bv, n0 + wn, gm, hl, res, C, N, M, act, out_mode);
  }
}

#undef VIS_Q4_LOG2E
#undef VIS_Q4_LDSP
