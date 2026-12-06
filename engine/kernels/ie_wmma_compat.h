/* ie_wmma_compat.h -- the kernels' WMMA calls on RDNA4 (gfx12) and RDNA3/3.5 (gfx11).
 *
 * The kernels are written for the gfx12 register layout of a wave32 16x16x16 WMMA:
 *   A, B: lane l holds row (A) or column (B) l & 15, K elements 8h .. 8h + 7 with h = l >> 4 (8 per lane, no copies);
 *   C, D: lane l holds column l & 15, rows 8h .. 8h + 7.
 * gfx11 wants every lane to hold all 16 K elements of its row/column (lanes l and l + 16 identical) and keeps C/D with
 * row 2e + h in element e. On gfx11 these wrappers trade the missing halves between the two half-waves with
 * v_permlanex16 (identity selects: lane l reads lane l ^ 16), run the gfx11 instruction and put the result back in
 * the gfx12 layout, so the kernels' indexing stays as written. The swaps cost 8-16 extra lane moves per WMMA; native
 * gfx11 tiles are the fast path for prefill. On gfx12 the macros are the plain builtins.
 * On gfx11 the header also pins every lane shuffle (permlane, DPP, ds_bpermute, ds_swizzle) to the place the source
 * writes it: see IE_PIN_V. */
#ifndef IE_WMMA_COMPAT_H
#define IE_WMMA_COMPAT_H

#ifndef IE_WMMA_FN
#define IE_WMMA_FN static inline __attribute__((always_inline))
#endif

/* Wait for this wave's LDS operations: gfx12 has a counter of its own, gfx11 counts them in lgkmcnt (with scalar
 * memory and messages, so the gfx11 wait can only be longer). */
#if defined(__GFX12__)
#define IE_ASM_WAIT_DS "s_wait_dscnt 0x0"
#else
#define IE_ASM_WAIT_DS "s_waitcnt lgkmcnt(0)"
#endif

#if defined(__GFX12__)

#define IE_WMMA_F16(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12((a), (b), (c))
#define IE_WMMA_BF16(a, b, c) __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12((a), (b), (c))
#define IE_WMMA_IU8(sa, a, sb, b, c, cl) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12((sa), (a), (sb), (b), (c), (cl))

#elif defined(__GFX11__)

/* Lane shuffles run where the source puts them. ROCm 7.1's gfx11 backend sinks v_permlanex16 into the branch that
 * uses its result: in ie_attn_long, `ls += xrow(ls); if (hl == 0) al_red[1][..] = ls;` ran the shuffle with lanes
 * 16..31 off, so lanes 0..15 got their own value back and the softmax sums came out doubled. An empty volatile asm on
 * the result keeps each shuffle ahead of any branch. The function-like macros do not expand inside their own
 * expansion, so the inner names are the builtins. (readfirstlane/readlane are left alone: their results live in
 * SGPRs, and readlane ignores the exec mask.) */
#define IE_PIN_V(x)                         \
  ({                                        \
    __typeof__(x) ie_pin_v_ = (x);          \
    __asm__ volatile("" : "+v"(ie_pin_v_)); \
    ie_pin_v_;                              \
  })
#define __builtin_amdgcn_permlanex16(...) IE_PIN_V(__builtin_amdgcn_permlanex16(__VA_ARGS__))
#define __builtin_amdgcn_permlane16(...) IE_PIN_V(__builtin_amdgcn_permlane16(__VA_ARGS__))
#define __builtin_amdgcn_update_dpp(...) IE_PIN_V(__builtin_amdgcn_update_dpp(__VA_ARGS__))
#define __builtin_amdgcn_mov_dpp(...) IE_PIN_V(__builtin_amdgcn_mov_dpp(__VA_ARGS__))
#define __builtin_amdgcn_ds_bpermute(...) IE_PIN_V(__builtin_amdgcn_ds_bpermute(__VA_ARGS__))
#define __builtin_amdgcn_ds_swizzle(...) IE_PIN_V(__builtin_amdgcn_ds_swizzle(__VA_ARGS__))

typedef _Float16 iwc_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 iwc_h16 __attribute__((ext_vector_type(16)));
typedef __bf16 iwc_bf8 __attribute__((ext_vector_type(8)));
typedef short iwc_s16 __attribute__((ext_vector_type(16)));
typedef float iwc_f8 __attribute__((ext_vector_type(8)));
typedef int iwc_i2 __attribute__((ext_vector_type(2)));
typedef int iwc_i4 __attribute__((ext_vector_type(4)));
typedef int iwc_i8 __attribute__((ext_vector_type(8)));
typedef unsigned int iwc_u2 __attribute__((ext_vector_type(2)));
typedef unsigned int iwc_u4 __attribute__((ext_vector_type(4)));
typedef unsigned int iwc_u8 __attribute__((ext_vector_type(8)));

IE_WMMA_FN unsigned int iwc_xhalf(unsigned int v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
IE_WMMA_FN int iwc_hi_half(void) { return __builtin_amdgcn_mbcnt_lo(~0u, 0u) >= 16u; }

/* 8 halves (4 dwords) of K in the gfx12 layout -> 16 halves (8 dwords) of K in the gfx11 layout */
IE_WMMA_FN iwc_u8 iwc_ab4(iwc_u4 v) {
  iwc_u4 o;
  o.x = iwc_xhalf(v.x), o.y = iwc_xhalf(v.y), o.z = iwc_xhalf(v.z), o.w = iwc_xhalf(v.w);
  const int hi = iwc_hi_half();
  const iwc_u4 lo4 = hi ? o : v, hi4 = hi ? v : o; /* K 0..7 then K 8..15 */
  iwc_u8 r;
  r.s0 = lo4.x, r.s1 = lo4.y, r.s2 = lo4.z, r.s3 = lo4.w;
  r.s4 = hi4.x, r.s5 = hi4.y, r.s6 = hi4.z, r.s7 = hi4.w;
  return r;
}
/* 8 bytes (2 dwords) of K -> 16 bytes (4 dwords) */
IE_WMMA_FN iwc_i4 iwc_ab2(iwc_i2 v) {
  const iwc_u2 u = __builtin_bit_cast(iwc_u2, v);
  iwc_u2 o;
  o.x = iwc_xhalf(u.x), o.y = iwc_xhalf(u.y);
  const int hi = iwc_hi_half();
  const iwc_u2 lo2 = hi ? o : u, hi2 = hi ? u : o;
  iwc_u4 r;
  r.x = lo2.x, r.y = lo2.y, r.z = hi2.x, r.w = hi2.y;
  return __builtin_bit_cast(iwc_i4, r);
}
/* C/D, 8 dwords: gfx12 rows 8h + e -> gfx11 rows 2e + h. Lane h = 0 sends its odd elements, lane h = 1 its even ones. */
IE_WMMA_FN iwc_u8 iwc_c12to11(iwc_u8 x) {
  const int hi = iwc_hi_half();
  unsigned int r0 = iwc_xhalf(hi ? x.s0 : x.s1), r1 = iwc_xhalf(hi ? x.s2 : x.s3);
  unsigned int r2 = iwc_xhalf(hi ? x.s4 : x.s5), r3 = iwc_xhalf(hi ? x.s6 : x.s7);
  iwc_u8 y;
  if (!hi) {
    y.s0 = x.s0, y.s1 = x.s2, y.s2 = x.s4, y.s3 = x.s6;
    y.s4 = r0, y.s5 = r1, y.s6 = r2, y.s7 = r3;
  } else {
    y.s0 = r0, y.s1 = r1, y.s2 = r2, y.s3 = r3;
    y.s4 = x.s1, y.s5 = x.s3, y.s6 = x.s5, y.s7 = x.s7;
  }
  return y;
}
/* C/D, 8 dwords: gfx11 rows 2e + h -> gfx12 rows 8h + e */
IE_WMMA_FN iwc_u8 iwc_c11to12(iwc_u8 y) {
  const int hi = iwc_hi_half();
  unsigned int r0 = iwc_xhalf(hi ? y.s0 : y.s4), r1 = iwc_xhalf(hi ? y.s1 : y.s5);
  unsigned int r2 = iwc_xhalf(hi ? y.s2 : y.s6), r3 = iwc_xhalf(hi ? y.s3 : y.s7);
  iwc_u8 x;
  if (!hi) {
    x.s0 = y.s0, x.s1 = r0, x.s2 = y.s1, x.s3 = r1, x.s4 = y.s2, x.s5 = r2, x.s6 = y.s3, x.s7 = r3;
  } else {
    x.s0 = r0, x.s1 = y.s4, x.s2 = r1, x.s3 = y.s5, x.s4 = r2, x.s5 = y.s6, x.s6 = r3, x.s7 = y.s7;
  }
  return x;
}

IE_WMMA_FN iwc_f8 iwc_wmma_f16(iwc_h8 a, iwc_h8 b, iwc_f8 c) {
  const iwc_h16 a16 = __builtin_bit_cast(iwc_h16, iwc_ab4(__builtin_bit_cast(iwc_u4, a)));
  const iwc_h16 b16 = __builtin_bit_cast(iwc_h16, iwc_ab4(__builtin_bit_cast(iwc_u4, b)));
  const iwc_f8 c11 = __builtin_bit_cast(iwc_f8, iwc_c12to11(__builtin_bit_cast(iwc_u8, c)));
  const iwc_f8 d11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a16, b16, c11);
  return __builtin_bit_cast(iwc_f8, iwc_c11to12(__builtin_bit_cast(iwc_u8, d11)));
}
IE_WMMA_FN iwc_f8 iwc_wmma_bf16(iwc_bf8 a, iwc_bf8 b, iwc_f8 c) {
  const iwc_s16 a16 = __builtin_bit_cast(iwc_s16, iwc_ab4(__builtin_bit_cast(iwc_u4, a)));
  const iwc_s16 b16 = __builtin_bit_cast(iwc_s16, iwc_ab4(__builtin_bit_cast(iwc_u4, b)));
  const iwc_f8 c11 = __builtin_bit_cast(iwc_f8, iwc_c12to11(__builtin_bit_cast(iwc_u8, c)));
  const iwc_f8 d11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a16, b16, c11);
  return __builtin_bit_cast(iwc_f8, iwc_c11to12(__builtin_bit_cast(iwc_u8, d11)));
}
/* signed x signed, no clamp: the only form the kernels use */
IE_WMMA_FN iwc_i8 iwc_wmma_iu8_ss(iwc_i2 a, iwc_i2 b, iwc_i8 c) {
  const iwc_i8 c11 = __builtin_bit_cast(iwc_i8, iwc_c12to11(__builtin_bit_cast(iwc_u8, c)));
  const iwc_i8 d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(1, iwc_ab2(a), 1, iwc_ab2(b), c11, 0);
  return __builtin_bit_cast(iwc_i8, iwc_c11to12(__builtin_bit_cast(iwc_u8, d11)));
}

#define IE_WMMA_F16(a, b, c) iwc_wmma_f16((a), (b), (c))
#define IE_WMMA_BF16(a, b, c) iwc_wmma_bf16((a), (b), (c))
#define IE_WMMA_IU8(sa, a, sb, b, c, cl) iwc_wmma_iu8_ss((a), (b), (c))

#elif defined(__amdgcn_processor__)
#error "ie_wmma_compat.h: build for gfx11 or gfx12 (GPU_ARCH)"
#else /* the host pass of a HIP test parses the device bodies but never runs them */
#define IE_WMMA_F16(a, b, c) (c)
#define IE_WMMA_BF16(a, b, c) (c)
#define IE_WMMA_IU8(sa, a, sb, b, c, cl) (c)
#endif

#endif
